from __future__ import annotations

import gc
import hashlib
import io
import json
import logging
import random
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

logger = logging.getLogger("rawchunks.video.flux")

KLEIN_STEPS = 8
KLEIN_MIN_STEPS = 4
KLEIN_MAX_STEPS = 16
KLEIN_SHIFT = 16.0
REF_CACHE_MAX_ITEMS = 64
VAE_ATTN_QUERY_CHUNK = 4096
LARGE_IMAGE_PIXEL_THRESHOLD = 1_200_000
JPEG_QUALITY = 95
MIN_DIM = 64
MAX_DIM = 4096
DIM_STEP = 16


def encode_pil_image(pil_img: Any, *, format: Literal["jpeg", "png"] = "jpeg") -> bytes:
    if format not in ("jpeg", "png"):
        raise ValueError(f"format must be 'jpeg' or 'png', got {format!r}")
    buf = io.BytesIO()
    if format == "png":
        pil_img.save(buf, format="PNG")
    else:
        pil_img.save(buf, format="JPEG", quality=JPEG_QUALITY, subsampling=0)
    return buf.getvalue()


def validate_dimensions(
    width: int,
    height: int,
    *,
    min_side: int = MIN_DIM,
    max_side: int = MAX_DIM,
    step: int = DIM_STEP,
) -> None:
    if width < min_side or width > max_side or height < min_side or height > max_side:
        raise ValueError(f"width and height must be in [{min_side}, {max_side}], got {width}x{height}")
    if width % step != 0 or height % step != 0:
        raise ValueError(f"width and height must be multiples of {step}, got {width}x{height}")


def _is_valid_bbox_id(value: str) -> bool:
    return bool(value) and value[0].isascii() and value[0].isalpha() and all(
        ch.isascii() and (ch.isalnum() or ch == "_") for ch in value
    )


def _parse_bbox_origin(origin: str) -> int | None:
    """Validate `from` origin ('target' or 'ref_image_<i>') without regex; returns ref index or None for target."""
    if origin == "target":
        return None
    prefix = "ref_image_"
    if origin.startswith(prefix):
        suffix = origin[len(prefix) :]
        if suffix and suffix.isascii() and suffix.isdigit():
            return int(suffix)
    raise ValueError(f"bbox origin must be 'target' or 'ref_image_<i>', got {origin!r}")


def _normalize_box_coords(box: Any, *, field_name: str) -> list[int] | None:
    """Validate and normalize a [y_min, x_min, y_max, x_max] box onto BFL's 0-1000 integer canvas.
    Accepts either 0-1 normalized floats (BFL CLI format) or 0-1000 integer/float grid coordinates."""
    if box is None:
        return None
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"{field_name} must be a 4-element [y_min, x_min, y_max, x_max] list, got {box!r}")
    vals: list[float] = []
    for v in box:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or abs(v) == float("inf"):
            raise ValueError(f"{field_name} contains non-finite coordinate: {box!r}")
        vals.append(float(v))
    if max(vals) <= 1.0:
        if min(vals) < 0.0:
            raise ValueError(f"{field_name} normalized coordinates must be in [0, 1], got {box!r}")
        coords = [round(v * 1000.0) for v in vals]
    else:
        coords = [round(v) for v in vals]
    y1, x1, y2, x2 = coords
    if y1 < 0 or x1 < 0 or y2 <= y1 or x2 <= x1 or y2 > 1000 or x2 > 1000:
        raise ValueError(f"{field_name} out of 0-1000 bounds or inverted: {coords!r}")
    return coords


def normalize_bboxes(bboxes: Sequence[dict[str, Any]], *, num_refs: int = 0) -> list[dict[str, Any]]:
    """Normalize optional bounding-box annotations into BFL's exact 0-1000 DiT schema."""
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(bboxes):
        if not isinstance(raw, dict):
            raise ValueError(f"bbox[{idx}] must be an object")
        raw_id = raw.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError(f"bbox[{idx}].id is required and must be a non-empty string")
        row_id = raw_id.strip()
        if not _is_valid_bbox_id(row_id):
            raise ValueError(f"bbox[{idx}].id must start with ASCII letter and use [A-Za-z0-9_], got {row_id!r}")
        if row_id in seen_ids:
            raise ValueError(f"bbox[{idx}].id duplicates earlier id {row_id!r}")
        seen_ids.add(row_id)
        desc = str(raw.get("desc") or "").strip()

        if "bbox" in raw and raw["bbox"] is not None:
            if num_refs > 0:
                raise ValueError(
                    f"bbox[{idx}] uses T2I 'bbox' field with {num_refs} references; supply 'from', 'src_bbox', and 'tgt_bbox'"
                )
            box = _normalize_box_coords(raw["bbox"], field_name=f"bbox[{idx}].bbox")
            rows.append({"id": row_id, "bbox": box, "desc": desc})
            continue

        src_box = _normalize_box_coords(raw.get("src_bbox"), field_name=f"bbox[{idx}].src_bbox")
        tgt_box = _normalize_box_coords(raw.get("tgt_bbox"), field_name=f"bbox[{idx}].tgt_bbox")
        if src_box is None and tgt_box is None:
            raise ValueError(f"bbox[{idx}] requires either 'bbox' or at least one of 'src_bbox'/'tgt_bbox'")

        raw_origin = raw.get("from")
        if not isinstance(raw_origin, str) or not raw_origin.strip():
            raise ValueError(f"bbox[{idx}].from is required and must be 'target' or 'ref_image_<i>'")
        origin = raw_origin.strip()
        ref_idx = _parse_bbox_origin(origin)
        if ref_idx is not None and ref_idx >= num_refs:
            raise ValueError(f"bbox[{idx}].from={origin!r} exceeds provided refs count ({num_refs})")
        # Upstream flux3/bbox.py:114 invariant: `from="target"` must have src_bbox=None,
        # and `from="ref_image_<i>"` must have non-null src_bbox.
        if (origin == "target") == (src_box is not None):
            raise ValueError(
                f"bbox[{idx}] invalid origin/src_bbox pair: from={origin!r} with src_bbox={src_box!r}"
            )

        rows.append(
            {
                "id": row_id,
                "from": origin,
                "src_bbox": src_box,
                "tgt_bbox": tgt_box,
                "desc": desc,
            }
        )
    return rows


def format_bbox_prompt(
    prompt: str,
    bboxes: Sequence[dict[str, Any]] | None,
    *,
    num_refs: int = 0,
) -> str:
    """Attach normalized 0-1000 bounding-box JSON rows using BFL's `flux3.bbox` contract."""
    clean = prompt.strip()
    if not bboxes:
        return clean
    rows = normalize_bboxes(bboxes, num_refs=num_refs)
    from flux3 import bbox as flux_bbox

    if flux_bbox.detect(clean) is not None:
        return flux_bbox.reconcile(clean, rows)
    return f"{clean} {json.dumps(rows, ensure_ascii=False)}"


class RefLatentCache:
    """Bounded SHA-256 LRU cache of VAE-encoded reference latents stored in CPU RAM (zero VRAM growth).
    Keyed by `(sha256_hex, mode_tag)` where `mode_tag` distinguishes `"single_edit"` (1-ref edit, 4 MP reflect-pad)
    vs `"multi"` (multi-ref or 1-ref compose, <=1 MP 16px-aligned) so shared Bible refs encode ONCE across batches."""

    def __init__(self, max_items: int = REF_CACHE_MAX_ITEMS) -> None:
        self._max_items = max(1, int(max_items))
        self._lock = threading.Lock()
        self._items: OrderedDict[tuple[str, str], tuple[Tensor, Tensor]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[str, str]) -> tuple[Tensor, Tensor] | None:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return entry

    def put(self, key: tuple[str, str], tokens_bf16_cpu: Tensor, ids_fp32_cpu: Tensor) -> None:
        with self._lock:
            self._items.pop(key, None)
            self._items[key] = (tokens_bf16_cpu, ids_fp32_cpu)
            while len(self._items) > self._max_items:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


def _memory_efficient_vae_attn_forward(self: Any, x: Tensor) -> Tensor:
    """Drop-in exact FP32 AttnBlock forward preventing 2K/4K O(L^2) attention memory spikes.
    Uses PyTorch memory-efficient SDPA on CUDA and exact query chunking when L > 4096."""
    h = self.norm(x)
    b, c, height, width = h.shape
    seq_len = height * width
    q = self.q(h).reshape(b, c, seq_len).permute(0, 2, 1).unsqueeze(1).contiguous()
    k = self.k(h).reshape(b, c, seq_len).permute(0, 2, 1).unsqueeze(1).contiguous()
    v = self.v(h).reshape(b, c, seq_len).permute(0, 2, 1).unsqueeze(1).contiguous()
    del h

    backends = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH] if q.is_cuda else [SDPBackend.MATH]
    with sdpa_kernel(backends):
        if seq_len <= VAE_ATTN_QUERY_CHUNK:
            attn_out = F.scaled_dot_product_attention(q, k, v)
        else:
            attn_out = torch.empty_like(q)
            for start in range(0, seq_len, VAE_ATTN_QUERY_CHUNK):
                end = min(seq_len, start + VAE_ATTN_QUERY_CHUNK)
                attn_out[:, :, start:end, :] = F.scaled_dot_product_attention(q[:, :, start:end, :], k, v)
    del q, k, v
    projected = self.proj_out(attn_out.squeeze(1).permute(0, 2, 1).reshape(b, c, height, width))
    del attn_out
    return x + projected


def _install_memory_efficient_vae_attention(autoencoder: nn.Module) -> int:
    """Patch every `flux3.autoencoder.AttnBlock` on `autoencoder` with memory-efficient FP32 SDPA."""
    from types import MethodType

    from flux3.autoencoder import AttnBlock

    patched = 0
    for module in autoencoder.modules():
        if isinstance(module, AttnBlock):
            module.forward = MethodType(_memory_efficient_vae_attn_forward, module)
            patched += 1
    return patched


class _SingleSampleBlock(nn.Module):
    """Pure-tensor single-sample wrapper around a `flux3.dit.Block` for dynamic `torch.compile` +
    `SDPBackend.CUDNN_ATTENTION` with zero Python-list shape guards across resolutions and ref counts."""

    def __init__(self, block: nn.Module, layernorm_mod_fn: Callable[[Tensor, Tensor, Tensor], Tensor]) -> None:
        super().__init__()
        self.block = block
        self._layernorm_mod = layernorm_mod_fn

    def forward(self, x: Tensor, freqs: Tensor, shift: Tensor, scale: Tensor, gate: Tensor) -> Tensor:
        blk = self.block
        x_mod = self._layernorm_mod(x, scale, shift)
        seq_len = x_mod.shape[0]
        heads = blk.heads
        q = blk.q_proj(x_mod).reshape(1, seq_len, heads, -1).transpose(1, 2)
        k = blk.k_proj(x_mod).reshape(1, seq_len, heads, -1).transpose(1, 2)
        q, k = blk.norm(q, k, freqs)
        v = blk.v_proj(x_mod).reshape(1, seq_len, heads, -1).transpose(1, 2)
        backend = SDPBackend.CUDNN_ATTENTION if q.is_cuda else SDPBackend.MATH
        with sdpa_kernel(backend):
            chunk = F.scaled_dot_product_attention(q, k, v.to(q.dtype))
        attn = chunk[0].transpose(0, 1).reshape(seq_len, q.shape[1] * q.shape[3])
        gate_in, up = blk.mlp_in(x_mod).chunk(2, dim=-1)
        return x + gate * (blk.attn_out(attn) + blk.mlp_out(F.silu(gate_in) * up))


def _compile_dit_blocks(dit: nn.Module) -> int:
    """Attach `torch.compile(dynamic=True)` single-sample forward paths to every `flux3.dit.Block`
    in-place (sharing exact BF16 weight tensors with zero extra VRAM)."""
    from types import MethodType

    from flux3.dit import Block, layernorm_modulation

    compiled_count = 0
    for module in dit.modules():
        if not isinstance(module, Block):
            continue
        orig_forward = module.forward
        compiled_single = torch.compile(_SingleSampleBlock(module, layernorm_modulation), dynamic=True)

        def _dispatch(
            self_blk: Block,
            x: Tensor,
            freqs: Tensor,
            bounds: list[tuple[int, int]],
            mod: tuple[Tensor, Tensor, Tensor],
            *,
            _compiled: Any = compiled_single,
            _orig: Any = orig_forward,
        ) -> Tensor:
            if len(bounds) == 1:
                start, end = bounds[0]
                if start == 0 and end == x.shape[0] and end > 0:
                    shift, scale, gate = mod
                    return _compiled(x, freqs, shift, scale, gate)
                if start == end:
                    # Empty phantom mode token (e.g. `image_cond` in 0-ref T2I): skip attention verbatim.
                    shift, scale, gate = mod
                    x_mod = layernorm_modulation(x, scale, shift)
                    gate_in, up = self_blk.mlp_in(x_mod).chunk(2, dim=-1)
                    return x + gate * self_blk.mlp_out(F.silu(gate_in) * up)
            return _orig(x, freqs, bounds, mod)

        module.forward = MethodType(_dispatch, module)
        compiled_count += 1
    return compiled_count


class Klein:
    """Native unquantized BF16 FLUX 3 Image Klein (distilled 4-16 step flow map, default 8 steps, shift=16.0, no CFG).
    - DiT: `model.safetensors` (10.335 GiB BF16, SSIM = 1.000)
    - Text Encoder: `Qwen3-VL-4B-Instruct` (8.266 GiB BF16)
    - Autoencoder: `ae.safetensors` (`AutoEncoder`, 0.313 GiB FP32 w/ memory-efficient SDPA)
    - Bounded SHA-256 LRU `RefLatentCache` (max 64 entries) preserving BFL's exact native ref preprocessing."""

    def __init__(
        self,
        models_dir: str | Path,
        *,
        device: str | torch.device = "cuda",
        punch_fn: Callable[[Path, Callable[[str], bool]], None] | None = None,
        compile_dit: bool = True,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.device = torch.device(device)
        self._punch_fn = punch_fn
        self._compile_dit = bool(compile_dit)
        self.ref_cache = RefLatentCache(max_items=REF_CACHE_MAX_ITEMS)
        self.dit: Any = None
        self.text_encoder: Any = None
        self.autoencoder: Any = None
        self.ready = False
        self.load_ms: int | None = None

    def load(self) -> None:
        if self.ready:
            return
        t0 = time.monotonic()
        model_path = self.models_dir / "model.safetensors"
        ae_path = self.models_dir / "ae.safetensors"
        te_dir = self.models_dir / "text_encoder"

        if not model_path.exists():
            raise RuntimeError(f"Missing FLUX 3 Image Klein BF16 DiT: {model_path}")
        if not ae_path.exists():
            raise RuntimeError(f"Missing FLUX 3 Image Klein autoencoder: {ae_path}")
        if not te_dir.is_dir():
            raise RuntimeError(f"Missing FLUX 3 Image Klein text_encoder directory: {te_dir}")

        from flux3.autoencoder import AutoEncoder
        from flux3.checkpoint import is_flow_map, load_checkpoint
        from flux3.dit import DiT
        from flux3.text_encoder import TextEncoder

        if not is_flow_map(str(model_path)):
            raise RuntimeError(f"Expected distilled flow-map FLUX 3 Image Klein checkpoint at {model_path}")

        device_str = str(self.device)
        with torch.device("meta"):
            dit = DiT(flow_map=True)
        self.dit = load_checkpoint(dit, str(model_path), device_str, torch.bfloat16)
        self.text_encoder = TextEncoder(str(te_dir), device=device_str)
        self.autoencoder = load_checkpoint(AutoEncoder(), str(ae_path), device_str, torch.float32)
        patched_vae = _install_memory_efficient_vae_attention(self.autoencoder)

        # Reclaim ~18.9 GiB of tmpfs RAM once all BF16/FP32 weights are resident in GPU VRAM.
        gc.collect()
        if self._punch_fn is not None:
            punch_targets = [model_path, ae_path, *sorted(te_dir.glob("*.safetensors"))]
            for sf in punch_targets:
                self._punch_fn(sf, lambda _k: False)

        compiled_blocks = _compile_dit_blocks(self.dit) if self._compile_dit else 0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.load_ms = int((time.monotonic() - t0) * 1000)
        self.ready = True
        vram_msg = ""
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(self.device)
            vram_msg = f" vram={(total_b - free_b) / 1e9:.2f}/{total_b / 1e9:.2f} GB"
        logger.info(
            "FLUX 3 Image Klein BF16 loaded in %.2fs (compiled_blocks=%d, vae_attn_patched=%d%s)",
            self.load_ms / 1000.0,
            compiled_blocks,
            patched_vae,
            vram_msg,
        )

    @torch.inference_mode()
    def warmup(self) -> None:
        """Warm `torch.compile(dynamic=True)` kernels for both I2I (1 ref) and T2I (0 ref) on production
        1360x768 (1K native) and 1920x1088 (2K hero) shapes in 1 step so all 43 DiT blocks compile during boot
        and get captured in Mega-Cache."""
        if not self.ready:
            raise RuntimeError("Klein.warmup() called before Klein.load()")
        t0 = time.monotonic()
        from flux3.autoencoder import latent_ids, latent_shape
        from flux3.dit import IN_CHANNELS
        from flux3.pipeline import pack, scaled_ids
        from flux3.sampling import denoise_flow_map, timesteps

        text_cond = self.text_encoder.encode("Full-color outdoor photograph of a quiet coastal road under overcast daylight.")
        h, w = latent_shape(768, 1360)
        ids = latent_ids(h, w, self.device)
        s_ids = scaled_ids(ids)
        schedule = timesteps(1, KLEIN_SHIFT)

        # Pass 1: 1-ref I2I at 1360x768 compiles image, image_cond, text, and single blocks
        ref_h, ref_w = latent_shape(512, 512)
        ref_tokens = torch.zeros((ref_h * ref_w, IN_CHANNELS["image_cond"]), device=self.device, dtype=torch.bfloat16)
        ref_ids = scaled_ids(latent_ids(ref_h, ref_w, self.device))
        ref_ids[:, 3] = -1.0
        noise_i2i = torch.zeros((h * w, IN_CHANNELS["image"]), device=self.device, dtype=torch.float32)
        packed_i2i = pack([[text_cond, (ref_tokens, ref_ids), (noise_i2i, s_ids)]])
        _ = denoise_flow_map(self.dit, packed_i2i, schedule)

        # Pass 2: 0-ref T2I at 1360x768 exercises phantom image_cond skip path
        noise_t2i = torch.zeros((h * w, IN_CHANNELS["image"]), device=self.device, dtype=torch.float32)
        packed_t2i = pack([[text_cond, None, (noise_t2i, s_ids)]])
        _ = denoise_flow_map(self.dit, packed_t2i, schedule)

        # Pass 3: 0-ref T2I at 1920x1088 (2K hero plate bucket) ensures dynamic kernels stay warm for 2K
        h_2k, w_2k = latent_shape(1088, 1920)
        s_ids_2k = scaled_ids(latent_ids(h_2k, w_2k, self.device))
        noise_2k = torch.zeros((h_2k * w_2k, IN_CHANNELS["image"]), device=self.device, dtype=torch.float32)
        packed_2k = pack([[text_cond, None, (noise_2k, s_ids_2k)]])
        _ = denoise_flow_map(self.dit, packed_2k, schedule)

        del text_cond, ref_tokens, ref_ids, noise_i2i, packed_i2i, noise_t2i, packed_t2i, s_ids_2k, noise_2k, packed_2k
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        logger.info("FLUX 3 Image Klein BF16 compile warmup DONE in %.2fs", time.monotonic() - t0)

    def _encode_refs(
        self,
        refs: Sequence[bytes],
        *,
        mode: Literal["compose", "edit"] = "compose",
    ) -> tuple[Tensor, Tensor] | None:
        if not refs:
            return None
        if mode not in ("compose", "edit"):
            raise ValueError(f"mode must be 'compose' or 'edit', got {mode!r}")
        from flux3.pipeline import (
            MAX_REFERENCES,
            prepare_multi_reference,
            prepare_reference,
            scaled_ids,
            to_tensor,
        )

        if len(refs) > MAX_REFERENCES:
            raise ValueError(f"At most {MAX_REFERENCES} reference images are supported, got {len(refs)}")

        use_single_edit = len(refs) == 1 and mode == "edit"
        mode_tag = "single_edit" if use_single_edit else "multi"
        tokens_list: list[Tensor] = []
        ids_list: list[Tensor] = []

        for index, raw in enumerate(refs):
            key = (hashlib.sha256(raw).hexdigest(), mode_tag)
            cached = self.ref_cache.get(key)
            if cached is not None:
                tok_cpu, id_cpu = cached
                tok = tok_cpu.to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
                rid = id_cpu.to(device=self.device, dtype=torch.float32, non_blocking=True).clone()
            else:
                with Image.open(io.BytesIO(raw)) as opened:
                    if use_single_edit:
                        prepared, _crop = prepare_reference(opened)
                    else:
                        prepared = prepare_multi_reference(opened)
                tensor_img = to_tensor(prepared).to(self.device)
                enc_tok, enc_id = self.autoencoder.encode(tensor_img)
                del tensor_img
                tok = enc_tok.to(torch.bfloat16)
                base_id = scaled_ids(enc_id)
                base_id[:, 3] = 0.0
                self.ref_cache.put(
                    key,
                    tok.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                    base_id.detach().to(device="cpu", dtype=torch.float32).contiguous(),
                )
                rid = base_id.clone()

            rid[:, 3] = -(1 + index)
            tokens_list.append(tok)
            ids_list.append(rid)

        return torch.cat(tokens_list, dim=0), torch.cat(ids_list, dim=0)

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        width: int,
        height: int,
        refs: Sequence[bytes] = (),
        bboxes: list[dict[str, Any]] | None = None,
        seed: int | None = None,
        mode: Literal["compose", "edit"] = "compose",
        steps: int | None = None,
        format: Literal["jpeg", "png"] = "jpeg",
    ) -> tuple[bytes, int, int, int]:
        """Generate an image using native BF16 FLUX 3 Image Klein (4-16 step flow map, shift=16.0, no CFG).
        Returns `(image_bytes, seed, width, height)`."""
        if not self.ready:
            raise RuntimeError("FLUX 3 Image Klein model is not loaded")
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if mode not in ("compose", "edit"):
            raise ValueError(f"mode must be 'compose' or 'edit', got {mode!r}")
        if format not in ("jpeg", "png"):
            raise ValueError(f"format must be 'jpeg' or 'png', got {format!r}")
        if steps is None:
            resolved_steps = KLEIN_STEPS
        else:
            if isinstance(steps, bool) or not isinstance(steps, int):
                raise ValueError(f"steps must be an integer in [{KLEIN_MIN_STEPS}, {KLEIN_MAX_STEPS}], got {steps!r}")
            if steps < KLEIN_MIN_STEPS or steps > KLEIN_MAX_STEPS:
                raise ValueError(f"steps must be in [{KLEIN_MIN_STEPS}, {KLEIN_MAX_STEPS}], got {steps!r}")
            resolved_steps = steps

        from flux3.autoencoder import DOWNSAMPLING_RATIO, latent_ids, latent_shape
        from flux3.dit import IN_CHANNELS
        from flux3.pipeline import MAX_REFERENCES, MAX_SIDE, MIN_SIDE, pack, scaled_ids, to_pil
        from flux3.sampling import denoise_flow_map, timesteps

        validate_dimensions(width, height, min_side=MIN_SIDE, max_side=MAX_SIDE, step=DOWNSAMPLING_RATIO)
        if len(refs) > MAX_REFERENCES:
            raise ValueError(f"At most {MAX_REFERENCES} reference images are supported, got {len(refs)}")

        caption = format_bbox_prompt(prompt, bboxes, num_refs=len(refs))
        resolved_seed = int(seed) if seed is not None else random.randint(1, 2_147_483_647)

        cond = self._encode_refs(refs, mode=mode)
        h, w = latent_shape(height, width)
        noise = torch.randn((h * w, IN_CHANNELS["image"]), generator=torch.Generator().manual_seed(resolved_seed))
        noise = noise.to(torch.bfloat16).float().to(self.device)
        ids = latent_ids(h, w, self.device)
        image = (noise, scaled_ids(ids))

        schedule = timesteps(resolved_steps, KLEIN_SHIFT)
        text_cond = self.text_encoder.encode(caption)
        packed = pack([[text_cond, cond, image]])
        tokens = denoise_flow_map(self.dit, packed, schedule)
        decoded = self.autoencoder.decode(tokens, ids)
        pil_img = to_pil(decoded)
        del text_cond, cond, packed, tokens, decoded
        if width * height > LARGE_IMAGE_PIXEL_THRESHOLD and torch.cuda.is_available():
            torch.cuda.empty_cache()

        return encode_pil_image(pil_img, format=format), resolved_seed, pil_img.width, pil_img.height
