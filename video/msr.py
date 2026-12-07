from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file

from ltx_core.components.patchifiers import get_pixel_coords
from ltx_core.conditioning import ConditioningItem
from ltx_core.conditioning.mask_utils import extend_keyframes_mask, update_attention_mask
from ltx_core.tools import VideoLatentTools
from ltx_core.types import DenoiseMask, LatentState, VideoLatentShape

import config


def split_msr_visual_safetensors(raw_path: Path, visual_out: Path) -> dict[str, torch.Tensor]:
    """Split LiconStudio MSR V2 safetensors into strictly visual-only LoRA (960 tensors, 0 audio)
    and CPU float32 Fourier-MLP `reference_slot_embedding` state dict (5 tensors)."""
    slot_state: dict[str, torch.Tensor] = {}
    visual_tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, str] = {}
    with safe_open(str(raw_path), framework="pt", device="cpu") as f:
        raw_meta = f.metadata() or {}
        meta = {str(k): str(v) for k, v in raw_meta.items() if "audio" not in str(k).lower()}
        for key in f.keys():
            if key.startswith(config.MSR_SLOT_PREFIX):
                sub = key[len(config.MSR_SLOT_PREFIX) :]
                slot_state[sub] = f.get_tensor(key).detach().cpu().to(torch.float32).contiguous()
                continue
            low = key.lower()
            if "audio" in low or "reference_slot_embedding" in low:
                continue
            visual_tensors[key] = f.get_tensor(key).detach().cpu().contiguous()

    missing = [k for k in config.MSR_REQUIRED_SLOT_KEYS if k not in slot_state]
    if missing:
        raise RuntimeError(f"MSR V2 checkpoint missing reference_slot_embedding tensors: {missing}")
    if not visual_tensors:
        raise RuntimeError("MSR V2 visual-only split produced zero LoRA tensors")

    if not visual_out.exists():
        tmp_out = visual_out.with_name(visual_out.name + ".part")
        visual_out.parent.mkdir(parents=True, exist_ok=True)
        safetensors_save_file(visual_tensors, str(tmp_out), metadata=meta)
        os.replace(tmp_out, visual_out)
    return slot_state


def msr_slot_embedding(
    slot_id: int,
    slot_state: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    scaled = torch.tensor(float(slot_id) / 16.0, device=device, dtype=torch.float32)
    freqs = slot_state["frequencies"].to(device=device, dtype=torch.float32)
    phases = scaled * freqs
    features = torch.cat((scaled.reshape(1), torch.sin(phases), torch.cos(phases)), dim=-1)
    hidden = F.silu(
        F.linear(
            features,
            slot_state["net.0.weight"].to(device=device, dtype=torch.float32),
            slot_state["net.0.bias"].to(device=device, dtype=torch.float32),
        )
    )
    emb = F.linear(
        hidden,
        slot_state["net.2.weight"].to(device=device, dtype=torch.float32),
        slot_state["net.2.bias"].to(device=device, dtype=torch.float32),
    )
    return emb.to(dtype=dtype)


def order_ref_guides(
    ref_guides: Sequence[tuple[Path, float, str | None]],
) -> list[tuple[Path, float, str | None]]:
    subjects = [g for g in ref_guides if (g[2] or "").lower() != "world"]
    worlds = [g for g in ref_guides if (g[2] or "").lower() == "world"]
    return [*subjects, *worlds][:4]


def _aspect_family(width: int, height: int) -> str:
    ratio = width / max(1, height)
    if ratio >= 1.25:
        return "landscape"
    if ratio <= 0.8:
        return "portrait"
    return "square"


def _bilinear_cover_crop(img_bchw: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    src_h, src_w = int(img_bchw.shape[-2]), int(img_bchw.shape[-1])
    if src_h == target_h and src_w == target_w:
        return img_bchw
    scale = max(target_w / max(1, src_w), target_h / max(1, src_h))
    new_h = max(target_h, int(round(src_h * scale)))
    new_w = max(target_w, int(round(src_w * scale)))
    resized = F.interpolate(img_bchw, size=(new_h, new_w), mode="bilinear", align_corners=False)
    top = max(0, (new_h - target_h) // 2)
    left = max(0, (new_w - target_w) // 2)
    return resized[:, :, top : top + target_h, left : left + target_w].contiguous()


def resize_msr_image(
    img_bchw_01: torch.Tensor,
    target_h: int,
    target_w: int,
    is_background: bool,
) -> torch.Tensor:
    """Exact LiconStudio ComfyUI-LTX2.5-MSR `_resize_reference` in `[0, 1]` `[1, 3, H, W]`:
    - `world` (`is_background=True`): bilinear cover + center-crop.
    - `character` / `prop` / `style`: preserve full aspect ratio with pure white (`1.0`) padding
      whenever aspect family differs or source is smaller; cover + center-crop only when same family and larger.
    """
    if is_background:
        return _bilinear_cover_crop(img_bchw_01, target_h, target_w)

    src_h, src_w = int(img_bchw_01.shape[-2]), int(img_bchw_01.shape[-1])
    if src_h == target_h and src_w == target_w:
        return img_bchw_01

    same_family = _aspect_family(src_w, src_h) == _aspect_family(target_w, target_h)
    source_is_smaller = src_w <= target_w and src_h <= target_h
    if same_family and not source_is_smaller:
        return _bilinear_cover_crop(img_bchw_01, target_h, target_w)

    scale = min(target_w / max(1, src_w), target_h / max(1, src_h))
    resized_w = max(1, min(target_w, int(round(src_w * scale))))
    resized_h = max(1, min(target_h, int(round(src_h * scale))))
    resized = F.interpolate(img_bchw_01, size=(resized_h, resized_w), mode="bilinear", align_corners=False)
    canvas = torch.ones((1, 3, target_h, target_w), dtype=img_bchw_01.dtype, device=img_bchw_01.device)
    left = (target_w - resized_w) // 2
    top = (target_h - resized_h) // 2
    canvas[:, :, top : top + resized_h, left : left + resized_w] = resized
    return canvas


def load_msr_rgb_01(path: Path) -> torch.Tensor:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


class VideoConditionByMsrSlot(ConditioningItem):
    """LiconStudio MSR V2 visual reference slot conditioning for `ltx-core`:
    Clean `denoise_mask=0.0`, `attention_mask=None` (100% FlashAttention/cuDNN SDPA),
    learned Fourier-MLP slot embeddings, and exact MSR negative temporal RoPE offsets `-(K - slot_idx)`."""

    def __init__(self, ref_latent: torch.Tensor, frame_offset: int) -> None:
        self.ref_latent = ref_latent
        self.frame_offset = int(frame_offset)

    def apply_to(self, latent_state: LatentState, latent_tools: VideoLatentTools) -> LatentState:
        tokens = latent_tools.patchifier.patchify(self.ref_latent)
        latent_coords = latent_tools.patchifier.get_patch_grid_bounds(
            output_shape=VideoLatentShape.from_torch_shape(self.ref_latent.shape),
            device=self.ref_latent.device,
        )
        positions = get_pixel_coords(
            latent_coords=latent_coords,
            scale_factors=latent_tools.scale_factors,
            causal_fix=True,
        )
        positions[:, 0, ...] += self.frame_offset
        positions = positions.to(dtype=torch.float32)
        positions[:, 0, ...] /= latent_tools.fps

        denoise_mask = torch.zeros(size=(*tokens.shape[:2], 1), device="cpu", dtype=self.ref_latent.dtype)
        new_attention_mask = update_attention_mask(
            latent_state=latent_state,
            attention_mask=None,
            num_noisy_tokens=latent_tools.target_shape.token_count(),
            num_new_tokens=tokens.shape[1],
            batch_size=tokens.shape[0],
            device=self.ref_latent.device,
            dtype=self.ref_latent.dtype,
        )
        return LatentState(
            latent=torch.cat([latent_state.latent, torch.zeros_like(tokens)], dim=1),
            denoise_mask=DenoiseMask(torch.cat([latent_state.denoise_mask.tensor, denoise_mask], dim=1)),
            positions=torch.cat([latent_state.positions, positions], dim=2),
            clean_latent=torch.cat([latent_state.clean_latent, tokens], dim=1),
            attention_mask=new_attention_mask,
            keyframes_mask=extend_keyframes_mask(latent_state, tokens.shape[1], marked=False),
            generated_keyframe_layout=latent_state.generated_keyframe_layout,
            generated_keyframes=latent_state.generated_keyframes,
            frozen=latent_state.frozen,
        )
