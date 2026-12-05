from __future__ import annotations

import base64
import gc
import hashlib
import logging
import mmap
import os
import subprocess
import time
import wave
import zlib
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load as safetensors_load
from safetensors.torch import save_file as safetensors_save_file

from ltx_core.allocator_trim_strategy import AllocatorTrimStrategy
from ltx_core.color.yuv import yuv420p_bt709_converter_
from ltx_core.components.guiders import MultiModalGuider, MultiModalGuiderParams
from ltx_core.components.noisers import GaussianNoiser
from ltx_core.components.patchifiers import get_pixel_coords
from ltx_core.components.schedulers import LTX2Scheduler
from ltx_core.conditioning import (
    ConditioningItem,
    VideoConditionByLatentIndex,
)
from ltx_core.conditioning.mask_utils import extend_keyframes_mask, update_attention_mask
from ltx_core.conditioning.types.noise_mask_cond import TemporalRegionMask
from ltx_core.loader import (
    LTXV_LORA_COMFY_RENAMING_MAP,
    LoraPathStrengthAndSDOps,
)
from ltx_core.loader.distributed_builders import SequenceParallelBuilder
from ltx_core.loader.placement import NO_RETENTION, Placement, RetentionPolicy
from ltx_core.loader.registry import ModelRegistry
from ltx_core.loader.simple_builder import SimpleBuilder
from ltx_core.model.audio_vae import encode_audio as vae_encode_audio
from ltx_core.model.transformer import LTXV_MODEL_COMFY_RENAMING_MAP, LTXModelConfigurator
from ltx_core.model.transformer.compiling import CompilationConfig
from ltx_core.model.transformer.cudagraph_capture import CudaGraphRunner
from ltx_core.model.video_vae import AUTO_TILING
from ltx_core.model.video_vae.transformer import DiffVAEMode
from ltx_core.multigpu.transformer.attention import AttentionManager
from ltx_core.quantization.blockwise import build_fp8_policy
from ltx_core.quantization.nvfp4 import build_nvfp4_prequant_policy
from ltx_core.tiling import DimensionTilingConfig, TileCountConfig, balanced_tile_split
from ltx_core.tools import VideoLatentTools
from ltx_core.types import Audio, AudioLatentShape, DenoiseMask, LatentState, VideoLatentShape, VideoPixelShape
from ltx_pipelines.chunks import (
    Chunk,
    ChunkConfig,
    PlaybackSegment,
    SequentialVideoFrameSource,
    decode_chunks,
    denoise_chunks,
    generate_uniform_chunks,
    replace_chunks_audio,
    replace_video_conditionings,
    spatially_upsample_chunks,
)
from ltx_pipelines.chunks.conditionings import (
    OutOfClipGuideRepeat,
    image_conditionings_for_chunk,
    reference_video_conditionings_for_chunk,
)
from ltx_pipelines.distilled import (
    ANCESTRAL_NOISE_SEED_OFFSET,
    ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET,
    ancestral_sampler_kwargs,
    should_use_ancestral_sampler,
)
from ltx_pipelines.ic_lora import (
    ICLoraStageConfig,
    _load_mask_video,
)
from ltx_pipelines.iclora_utils import (
    read_lora_reference_downscale_factor,
    read_lora_reference_temporal_scale_factor,
)
from ltx_pipelines.multigpu.runner import MGPURunner, RunnerError
from ltx_pipelines.multigpu.vae_builders import DistributedDecoderBuilder
from ltx_pipelines.retake import (
    audio_latent_from_file,
    create_initial_audio_latent,
    video_latent_from_file,
)
from ltx_pipelines.utils.blocks import (
    AudioConditioner,
    AudioDecoder,
    DiffusionStage,
    ImageConditioner,
    VideoDecoder,
    VideoUpsampler,
)
from ltx_pipelines.utils.constants import (
    DISTILLED_SIGMA_VALUES,
    DISTILLED_SIGMAS,
    STAGE_2_DISTILLED_SIGMAS,
)
from ltx_pipelines.utils.denoisers import GuidedDenoiser, SimpleDenoiser
from ltx_pipelines.utils.helpers import (
    ensure_tiling_config,
    get_device,
    snap_frames_to_grid,
)
from ltx_pipelines.utils.media_io import (
    AudioInput,
    decode_audio_from_file,
    decode_video_from_file,
    get_videostream_metadata,
)
from ltx_pipelines.utils.samplers import (
    gradient_estimating_euler_denoising_loop,
    res2s_audio_video_denoising_loop,
)
from ltx_pipelines.utils.tiled_diffusion import FixedSizeSpatialTiling, diffusion_stage_with_tiling
from ltx_pipelines.utils.types import (
    EncodedAudio,
    ImageConditioningInput,
    LoadedImageConditioning,
    ModalitySpec,
    VideoAudio,
)

logger = logging.getLogger("rawchunks.video.runner")

MSR_REF_FRAMES_STAGE1 = max(1, int(os.environ.get("LTX_MSR_REF_FRAMES_S1", "1")))
MSR_REF_FRAMES_STAGE2 = 1
MSR_SLOT_PREFIX = "diffusion_model.reference_slot_embedding."
MSR_REQUIRED_SLOT_KEYS = ("frequencies", "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias")
DISTILLED_LORA_S1_HQ = 0.30
DISTILLED_LORA_S1_DRAFT = 0.40
DISTILLED_LORA_S2 = 0.50
SR_WEIGHTS_MAIN = Path(os.environ.get("SR_WEIGHTS_MAIN", "/app/weights/realesr-general-x4v3.pth"))
SR_WEIGHTS_WDN = Path(os.environ.get("SR_WEIGHTS_WDN", "/app/weights/realesr-general-wdn-x4v3.pth"))
DEFAULT_SAMPLER = os.environ.get("LTX_DEFAULT_SAMPLER", "euler_ancestral").strip().lower()
LTX_PRECISION = os.environ.get("LTX_PRECISION", "nvfp4").strip().lower()
MEGACACHE_PATH = os.environ.get("LTX_MEGACACHE_PATH", "").strip()
EXPORT_MEGACACHE_PATH = os.environ.get("LTX_EXPORT_MEGACACHE_PATH", "").strip()
WARMUP_FRAMES_RAW = os.environ.get("LTX_WARMUP_FRAMES", "49,81,105,113,129,137,153").strip()
WARMUP_REFS = max(1, min(4, int(os.environ.get("LTX_WARMUP_REFS", "2"))))
SP_MAX_TOKENS = 131072
CUDAGRAPH_MAX_VIDEO_TOKENS = max(16384, int(os.environ.get("LTX_CUDAGRAPH_MAX_VIDEO_TOKENS", "49152")))
CUDAGRAPH_MAX_AUDIO_TOKENS = max(512, int(os.environ.get("LTX_CUDAGRAPH_MAX_AUDIO_TOKENS", "1024")))
CUDAGRAPH_TRIM_FREE_BYTES = max(0, int(os.environ.get("LTX_CUDAGRAPH_TRIM_FREE_BYTES", str(52_000_000_000))))
MSR_CACHE_MAX_ITEMS = 64
DRIVER_RANK = 0
_LOADED_MEGACACHE_BYTES = 0

TIER_DIMENSIONS: dict[str, tuple[int, int]] = {
    "draft": (1024, 576),
    "standard": (1280, 704),
    "hd": (1920, 1088),
    "cinema": (1920, 1088),
}


class GenerationCancelledError(RuntimeError):
    """Raised on single-GPU path when cooperative cancellation triggers."""


class _CancelFlag:
    """Zero-overhead 1-byte `/dev/shm` mmap cancellation flag shared between parent HTTP server and GPU ranks."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None

    def _open(self) -> mmap.mmap:
        if self._mm is None:
            self._fd = os.open(self.path, os.O_RDWR)
            self._mm = mmap.mmap(self._fd, 1)
        return self._mm

    def is_set(self) -> bool:
        try:
            return self._open()[0] != 0
        except Exception:
            return False

    def set(self) -> None:
        self._open()[0] = 1

    def clear(self) -> None:
        self._open()[0] = 0

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


def create_cancel_flag_file(path: str) -> _CancelFlag:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.write(b"\x00")
    return _CancelFlag(str(p))


def _release_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def get_loaded_megacache_bytes() -> int:
    return _LOADED_MEGACACHE_BYTES


def export_megacache(export_path: str | Path | None = None) -> tuple[Path, int] | None:
    raw = str(export_path) if export_path is not None else os.environ.get("LTX_EXPORT_MEGACACHE_PATH", EXPORT_MEGACACHE_PATH).strip()
    if not raw or not hasattr(torch.compiler, "save_cache_artifacts"):
        return None
    try:
        res = torch.compiler.save_cache_artifacts()
        if res is None:
            return None
        artifact_bytes, _info = res
        out = Path(raw)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        tmp.write_bytes(artifact_bytes)
        os.replace(tmp, out)
        logger.info("exported PyTorch Mega-Cache -> %s (%.2f MB)", out, len(artifact_bytes) / 1e6)
        return out, len(artifact_bytes)
    except Exception as exc:
        logger.warning("PyTorch Mega-Cache export failed: %s", exc)
        return None


def decode_embeds_b64(
    payload_b64: str, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    raw = zlib.decompress(base64.b64decode(payload_b64))
    tensors = safetensors_load(raw)
    return (
        tensors["video_encoding"].to(device=device, dtype=dtype),
        tensors["audio_encoding"].to(device=device, dtype=dtype),
    )


def _conditioning_fps(playback_fps: float) -> float:
    return 60.0 if playback_fps > 30.0 else playback_fps


def _default_generated_keyframes(total_frames: int, stride: int = 24) -> list[int]:
    if total_frames <= stride:
        return [total_frames - 1]
    pts = list(range(stride, total_frames - 1, stride))
    if not pts or pts[-1] != total_frames - 1:
        pts.append(total_frames - 1)
    return pts


def _trim_decoded_segments(
    segments: Iterator[PlaybackSegment],
    drop_frames: int,
    fps: float,
) -> Iterator[PlaybackSegment]:
    remaining_video = max(0, drop_frames)
    remaining_audio_sec = remaining_video / fps if remaining_video > 0 else 0.0
    for seg in segments:
        vid = seg.video
        aud = seg.audio
        if remaining_video > 0:
            n = int(vid.shape[0])
            if n <= remaining_video:
                remaining_video -= n
                continue
            vid = vid[remaining_video:]
            if aud is not None and remaining_audio_sec > 0.0:
                drop_samples = int(round(remaining_audio_sec * aud.sampling_rate))
                if drop_samples < aud.waveform.shape[-1]:
                    aud = Audio(waveform=aud.waveform[..., drop_samples:], sampling_rate=aud.sampling_rate)
            remaining_video = 0
            remaining_audio_sec = 0.0
        yield PlaybackSegment(video=vid, audio=aud)


def _trim_audio_prefix(source: Audio, drop_frames: int, fps: float) -> Audio:
    if drop_frames <= 0:
        return source
    drop_samples = int(round((drop_frames / fps) * source.sampling_rate))
    if drop_samples <= 0 or drop_samples >= source.waveform.shape[-1]:
        return source
    return Audio(waveform=source.waveform[..., drop_samples:], sampling_rate=source.sampling_rate)


def _encode_carry_pixels(
    image_conditioner: ImageConditioner,
    carry_rgb: torch.Tensor,
    target_height: int,
    target_width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    x = carry_rgb.to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
    if x.shape[-2] != target_height or x.shape[-1] != target_width:
        x = F.interpolate(x, size=(target_height, target_width), mode="bilinear", align_corners=False)
    x = (x / 127.5) - 1.0
    video_bcthw = x.permute(1, 0, 2, 3).unsqueeze(0).to(device=device, dtype=dtype).contiguous()
    return image_conditioner(lambda enc: enc(video_bcthw))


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
            if key.startswith(MSR_SLOT_PREFIX):
                sub = key[len(MSR_SLOT_PREFIX) :]
                slot_state[sub] = f.get_tensor(key).detach().cpu().to(torch.float32).contiguous()
                continue
            low = key.lower()
            if "audio" in low or "reference_slot_embedding" in low:
                continue
            visual_tensors[key] = f.get_tensor(key).detach().cpu().contiguous()

    missing = [k for k in MSR_REQUIRED_SLOT_KEYS if k not in slot_state]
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


def _msr_slot_embedding(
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


def _order_ref_guides(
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


def _resize_msr_image(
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


def _load_msr_rgb_01(path: Path) -> torch.Tensor:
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


class _ResidentBuilder(SimpleBuilder):
    """Single-GPU builder backed by CUDA-cached clean weights + shared `active_weights`
    that guarantees stable GPU weight storage across builds, unlocking `CudaGraphRunner(capture=True)`."""

    @property
    def keeps_gpu_resident_weights(self) -> bool:
        return True


class _CancellableDenoiser:
    """Wraps any LTX-2.5 denoiser (`SimpleDenoiser` / `GuidedDenoiser`) and checks cooperative
    cancellation synchronously before every diffusion step (<0.02ms broadcast overhead)."""

    def __init__(self, inner: Any, check_cancelled: Callable[[], None]) -> None:
        self._inner = inner
        self._check_cancelled = check_cancelled

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._check_cancelled()
        return self._inner(*args, **kwargs)


def _write_audio_wav(audio: Audio, wav_path: Path) -> None:
    wf = audio.waveform.detach().to(device="cpu", dtype=torch.float32)
    if wf.ndim == 1:
        wf = wf.unsqueeze(0)
    elif wf.ndim == 3:
        wf = wf.squeeze(0)
    channels = int(wf.shape[0])
    pcm = (wf.clamp(-1.0, 1.0).transpose(0, 1).contiguous().numpy() * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(int(audio.sampling_rate))
        w.writeframes(pcm.tobytes())


def _encode_segments_nvenc(
    segments: Iterator[PlaybackSegment],
    *,
    fps: float,
    out_path: Path,
    source_audio: Audio | None = None,
    collect_carry_frames: bool = False,
) -> torch.Tensor | None:
    """Hardware-accelerated Blackwell `h264_nvenc` MP4 writer (~0.10s for 97-145f 1080p vs ~3s CPU libx264).
    Converts float RGB `[0, 1]` `(F, H, W, 3)` directly to ITU-R BT.709 `yuv420p` on GPU via
    `ltx_core.color.yuv.yuv420p_bt709_converter_`."""
    collected_frames: list[torch.Tensor] = []
    collected_audio: list[torch.Tensor] = []
    audio_sr: int | None = None
    width = 0
    height = 0

    proc: subprocess.Popen[bytes] | None = None
    audio_wav_path: Path | None = None
    video_only_path = out_path.with_name(out_path.stem + ".nvenc_v.mp4")

    if source_audio is not None:
        audio_wav_path = out_path.with_name(out_path.stem + ".aud.wav")
        _write_audio_wav(source_audio, audio_wav_path)

    try:
        for seg in segments:
            raw_vid = seg.video.detach()
            if raw_vid.shape[0] == 0:
                continue

            height = int(raw_vid.shape[1])
            width = int(raw_vid.shape[2])

            if collect_carry_frames:
                if raw_vid.dtype == torch.uint8:
                    rgb_u8 = raw_vid.to("cpu", non_blocking=False).contiguous()
                else:
                    rgb_u8 = (
                        raw_vid.float()
                        .clamp(0.0, 1.0)
                        .mul_(255.0)
                        .round_()
                        .to(torch.uint8)
                        .to("cpu", non_blocking=False)
                        .contiguous()
                    )
                collected_frames.append(rgb_u8)

            if raw_vid.dtype == torch.uint8:
                vid_chw = raw_vid.movedim(-1, -3).to(dtype=torch.float32).div_(255.0).contiguous()
            else:
                vid_chw = raw_vid.movedim(-1, -3).clamp(0.0, 1.0).contiguous()
            i420 = yuv420p_bt709_converter_(vid_chw).to("cpu", non_blocking=False).contiguous()

            if source_audio is None and seg.audio is not None:
                aw = seg.audio.waveform.detach().to("cpu", dtype=torch.float32)
                if aw.ndim == 1:
                    aw = aw.unsqueeze(0)
                elif aw.ndim == 3:
                    aw = aw.squeeze(0)
                collected_audio.append(aw)
                audio_sr = int(seg.audio.sampling_rate)

            if proc is None:
                target_out = str(out_path if audio_wav_path is not None else video_only_path)
                cmd = [
                    "ffmpeg",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "yuv420p",
                    "-s",
                    f"{width}x{height}",
                    "-r",
                    f"{fps:.6f}",
                    "-i",
                    "pipe:0",
                ]
                if audio_wav_path is not None:
                    cmd += ["-i", str(audio_wav_path)]
                cmd += [
                    "-c:v",
                    "h264_nvenc",
                    "-preset",
                    "p4",
                    "-tune",
                    "hq",
                    "-rc",
                    "vbr",
                    "-cq",
                    "19",
                    "-pix_fmt",
                    "yuv420p",
                    "-colorspace",
                    "bt709",
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                    "-color_range",
                    "tv",
                    "-movflags",
                    "+faststart",
                ]
                if audio_wav_path is not None:
                    cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
                else:
                    cmd += ["-an"]
                cmd.append(target_out)
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

            assert proc.stdin is not None
            proc.stdin.write(i420.numpy().tobytes())

        if proc is None:
            raise RuntimeError("Video decode yielded zero frames")

        assert proc.stdin is not None
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait(timeout=60)
        if rc != 0:
            raise RuntimeError(f"h264_nvenc encode failed (rc={rc}): {stderr[-300:]}")

        if audio_wav_path is None:
            if collected_audio and audio_sr:
                gen_wav = out_path.with_name(out_path.stem + ".gen_aud.wav")
                merged = torch.cat(collected_audio, dim=-1)
                _write_audio_wav(Audio(waveform=merged, sampling_rate=audio_sr), gen_wav)
                mux = subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-i",
                        str(video_only_path),
                        "-i",
                        str(gen_wav),
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        "-shortest",
                        "-movflags",
                        "+faststart",
                        str(out_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                gen_wav.unlink(missing_ok=True)
                video_only_path.unlink(missing_ok=True)
                if mux.returncode != 0:
                    raise RuntimeError(f"audio mux failed: {mux.stderr[-300:]}")
            else:
                os.replace(video_only_path, out_path)

        return torch.cat(collected_frames, dim=0) if collected_frames else None
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        if audio_wav_path is not None:
            audio_wav_path.unlink(missing_ok=True)
        video_only_path.unlink(missing_ok=True)


def _decode_carry_mp4(path: Path, expected_frames: int) -> torch.Tensor:
    frames = list(decode_video_from_file(str(path), device=torch.device("cpu")))
    if not frames:
        raise ValueError("carry_video contains no decodable frames")
    vid = torch.cat(frames, dim=0)
    target = 25 if expected_frames >= 25 else 17
    if vid.shape[0] >= target:
        return vid[-target:].contiguous()
    pad_count = target - int(vid.shape[0])
    pad = vid[:1].repeat(pad_count, 1, 1, 1)
    return torch.cat([pad, vid], dim=0).contiguous()


def _build_image_bindings(
    *,
    start_img: Path | None,
    start_strength: float,
    end_img: Path | None,
    end_frame_idx: int | None,
    end_strength: float,
    total_frames: int,
    carry_frames: int,
) -> tuple[list[ImageConditioningInput], list[ImageConditioningInput]]:
    """Consistent Stage-1 and Stage-2 image bindings (zero Frame-0 strength jump)."""
    s1: list[ImageConditioningInput] = []
    s2: list[ImageConditioningInput] = []
    if start_img is not None and carry_frames == 0:
        s1.append(ImageConditioningInput.replace(str(start_img), 0, start_strength))
        s2.append(ImageConditioningInput.replace(str(start_img), 0, start_strength))
    if end_img is not None:
        raw_end = (end_frame_idx if end_frame_idx is not None else (total_frames - carry_frames - 1)) + carry_frames
        clamped_end = max(carry_frames + 1, min(total_frames - 1, raw_end))
        s1.append(ImageConditioningInput.guide(str(end_img), clamped_end, end_strength))
    return s1, s2


class _SRVGGNetCompact(nn.Module):
    """Deterministic pixel-space 4x CNN super-resolution network (zero diffusion, zero hallucination)."""

    def __init__(self, num_in_ch: int = 3, num_out_ch: int = 3, num_feat: int = 64, num_conv: int = 32, upscale: int = 4) -> None:
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


class _SuperResUpscaler:
    """Real zero-hallucination Blackwell GPU video super-resolution upscaler (1080p / 4K).
    Preserves 100% of original faces, expressions, timing, and film grain via 80/20 sharp+wdn
    SRVGGNetCompact weights blended 65/35 with antialiased Lanczos, piped straight to h264_nvenc."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._model: nn.Module | None = None

    def _ensure_model(self) -> nn.Module:
        if self._model is not None:
            return self._model
        if not SR_WEIGHTS_MAIN.exists() or not SR_WEIGHTS_WDN.exists():
            raise RuntimeError(f"Super-resolution weights missing: {SR_WEIGHTS_MAIN}")
        sd_main = torch.load(str(SR_WEIGHTS_MAIN), map_location="cpu", weights_only=True)["params"]
        sd_wdn = torch.load(str(SR_WEIGHTS_WDN), map_location="cpu", weights_only=True)["params"]
        blended = {k: 0.80 * sd_main[k] + 0.20 * sd_wdn[k] for k in sd_main}
        model = _SRVGGNetCompact().to(device=self.device, dtype=torch.float16).eval()
        model.load_state_dict(blended, strict=True)
        self._model = torch.compile(model, dynamic=True)
        return self._model

    @torch.inference_mode()
    def upscale_video(
        self,
        *,
        src_path: Path,
        out_path: Path,
        target_width: int,
        target_height: int,
        fps: float,
        check_cancelled: Callable[[], None],
    ) -> int:
        model = self._ensure_model()
        probe_audio = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(src_path)],
            capture_output=True,
            text=True,
        )
        has_audio = "audio" in probe_audio.stdout

        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s",
            f"{target_width}x{target_height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "pipe:0",
        ]
        if has_audio:
            cmd += ["-i", str(src_path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest"]
        else:
            cmd += ["-map", "0:v:0", "-an"]
        cmd += [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-tune",
            "hq",
            "-rc",
            "vbr",
            "-cq",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
            str(out_path),
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        total_frames = 0
        batch_size = 4 if target_width >= 3840 else 8
        pending_buf: list[torch.Tensor] = []

        def _flush_batch(batch_frames: torch.Tensor) -> None:
            nonlocal total_frames
            check_cancelled()
            inp = batch_frames.permute(0, 3, 1, 2).to(device=self.device, dtype=torch.float16) / 255.0
            sr_4x = model(inp).clamp(0.0, 1.0)
            sr_out = F.interpolate(sr_4x, size=(target_height, target_width), mode="bicubic", align_corners=False, antialias=True)
            base_out = F.interpolate(inp, size=(target_height, target_width), mode="bicubic", align_corners=False, antialias=True)
            # 65% neural super-res + 35% antialiased original preserves natural film grain without waxy smoothing
            blended = (0.65 * sr_out + 0.35 * base_out).clamp_(0.0, 1.0).float()
            i420 = yuv420p_bt709_converter_(blended).cpu().contiguous()
            assert proc.stdin is not None
            proc.stdin.write(i420.numpy().tobytes())
            total_frames += int(batch_frames.shape[0])

        try:
            for chunk in decode_video_from_file(str(src_path), device=torch.device("cpu")):
                if chunk.ndim != 4 or chunk.shape[0] == 0:
                    continue
                pending_buf.append(chunk)
                merged = torch.cat(pending_buf, dim=0) if len(pending_buf) > 1 else pending_buf[0]
                offset = 0
                while merged.shape[0] - offset >= batch_size:
                    _flush_batch(merged[offset : offset + batch_size])
                    offset += batch_size
                pending_buf = [merged[offset:]] if offset < merged.shape[0] else []

            if pending_buf:
                rem = torch.cat(pending_buf, dim=0) if len(pending_buf) > 1 else pending_buf[0]
                if rem.shape[0] > 0:
                    _flush_batch(rem)

            assert proc.stdin is not None
            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
            rc = proc.wait(timeout=120)
            if rc != 0:
                raise RuntimeError(f"Super-resolution encode failed (rc={rc}): {stderr[-300:]}")
            if total_frames == 0:
                raise RuntimeError("Super-resolution decoded zero frames")
            return total_frames
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            _release_cuda_cache()


class _LtxWorkerCore:
    """Unified Blackwell inference core shared 1:1 by Multi-GPU (`LtxSpRunner`) and Single-GPU (`SingleGpuRunner`):
    - Primary single-copy GPU-resident Distilled LTX-2.5 22B backbone (`nvfp4` 18.7 GB native Blackwell cuBLASLt FP4
      with all 593 sensitive layers in full BF16; or `fp8` / `bf16`), clean & LoRA weights pinned in CPU RAM
      (saves 21+ GB VRAM, PCIe5 DMA LoRA swap in ~120ms, 0ms reuse on consecutive same-LoRA stanza shots).
    - Official LTX-2.5 2-stage Distilled schedule: 8 Stage-1 Euler ancestral steps (`CFG=1`, batch=1) + 2x Latent
      Spatial Upsample + 3 Stage-2 Euler ancestral steps (`11` total passes vs `26-32` Guided Dev passes).
    - Unified LiconStudio MSR V2 with LRU reference-latent caching (encodes each ref ONCE per song/stanza).
    - `CudaGraphRunner(capture=True)` + `ltx_kernels_inductor` + PyTorch 2.13 Mega-Cache + `DiffVAEMode.COMBINED_COMPILE`.
    - All `/edit` modes (`retake`, `clean_plate`, `day_to_night`, `refine`) share the SAME resident distilled
      backbone (0 extra VRAM); optional lazy CPU-pinned `hq_dev` stage only when explicitly requested.
    """

    def __init__(
        self,
        *,
        device: torch.device,
        models_dir: str,
        dev_path: str,
        distilled_path: str,
        distilled_nvfp4_path: str,
        diff_vae_path: str,
        conv_vae_path: str,
        audio_vae_path: str,
        spatial_upsampler_path: str,
        duration_head_path: str,
        lora_paths: dict[str, str],
        msr_visual_path: str,
        msr_raw_path: str,
        precision: str,
        compile_backend: str,
        use_cudagraph: bool,
        diffvae_mode: str,
        cancel_flag_path: str,
        neg_embeds_b64: str | None = None,
        transformer_group: dist.ProcessGroup | None = None,
        vae_group: dist.ProcessGroup | None = None,
        vae_queue: Any = None,
    ) -> None:
        self.device = device
        self.dtype = torch.bfloat16
        self.models_dir = Path(models_dir)
        self.dev_path = Path(dev_path)
        self.distilled_path = Path(distilled_path)
        self.distilled_nvfp4_path = Path(distilled_nvfp4_path)
        self.diff_vae_path = Path(diff_vae_path)
        self.conv_vae_path = Path(conv_vae_path)
        self.audio_vae_path = Path(audio_vae_path)
        self.spatial_upsampler_path = Path(spatial_upsampler_path)
        self.duration_head_path = Path(duration_head_path)
        self.lora_paths = {k: Path(v) for k, v in lora_paths.items()}
        self.msr_visual_path = Path(msr_visual_path)
        self.msr_raw_path = Path(msr_raw_path)
        self.precision = (precision or LTX_PRECISION).strip().lower()

        self.transformer_group = transformer_group
        self.vae_group = vae_group
        self.vae_queue = vae_queue
        self.world_size = dist.get_world_size(transformer_group) if transformer_group is not None else 1
        self.rank = dist.get_rank(transformer_group) if transformer_group is not None else 0
        self.is_driver = self.rank == DRIVER_RANK

        self.cancel_flag = _CancelFlag(cancel_flag_path)
        self.scheduler = LTX2Scheduler()
        self.diffvae_mode = self._parse_diffvae_mode(diffvae_mode)

        # Load pre-baked PyTorch 2.13 sm_120 Mega-Cache before compiling (cuts cold compile 53s -> <2s)
        self._load_megacache()

        # Keep clean & LoRA states in CPU pinned host RAM (180 GiB host RAM -> 0 GB idle clean VRAM duplication!),
        # while holding ONE stable GPU allocation in `self._active_weights` for CudaGraphRunner(capture=True).
        cpu_pinned = Placement(torch.device("cpu"), pin_memory=torch.cuda.is_available())
        self.registry = ModelRegistry(
            cache_models=True,
            cache_metadata=True,
            placement_policy=RetentionPolicy(clean=cpu_pinned, active=NO_RETENTION, lora=cpu_pinned),
        )
        self._hq_dev_registry: ModelRegistry | None = None

        self._active_weights: dict[str, torch.Tensor] = {}
        self._hq_dev_active_weights: dict[str, torch.Tensor] = {}
        self._msr_latent_cache: OrderedDict[tuple[str, int, int, int, bool], torch.Tensor] = OrderedDict()
        self._neg_v_ctx: torch.Tensor | None = None
        self._neg_a_ctx: torch.Tensor | None = None
        self._msr_slot_state: dict[str, torch.Tensor] = split_msr_visual_safetensors(
            self.msr_raw_path, self.msr_visual_path
        )

        self.compile_backend = compile_backend
        self.use_cudagraph = bool(use_cudagraph)
        self.compilation_config: CompilationConfig | None = None
        if compile_backend and compile_backend.lower() != "none":
            self.compilation_config = CompilationConfig(
                backend=compile_backend,
                capture=bool(use_cudagraph),
                seq_dim_dynamic=True,
                recompile_perturbed_block=False,
                max_video_tokens=CUDAGRAPH_MAX_VIDEO_TOKENS if use_cudagraph else 0,
                max_audio_tokens=CUDAGRAPH_MAX_AUDIO_TOKENS if use_cudagraph else 0,
            )

        if neg_embeds_b64:
            self._neg_v_ctx, self._neg_a_ctx = decode_embeds_b64(neg_embeds_b64, self.device, self.dtype)

        # AttentionManager (only when world_size >= 2)
        self.attn_mgr: AttentionManager | None = None
        if self.world_size >= 2 and self.transformer_group is not None:
            self.attn_mgr = AttentionManager(
                max_tokens=SP_MAX_TOKENS,
                num_heads=32,
                head_dim=128,
                tensor_dtype=self.dtype,
                group=self.transformer_group,
            )
            self.attn_mgr.all2all_timeout_seconds = 60.0

        # Resolve primary Distilled LTX-2.5 22B backbone & Blackwell quantization policy
        if self.precision == "nvfp4":
            self.primary_path = self.distilled_nvfp4_path
            primary_policy = build_nvfp4_prequant_policy(str(self.distilled_nvfp4_path))
        elif self.precision == "fp8":
            self.primary_path = self.distilled_path
            primary_policy = build_fp8_policy()
        elif self.precision == "bf16":
            self.primary_path = self.distilled_path
            primary_policy = None
        else:
            raise ValueError(f"Unsupported LTX_PRECISION={self.precision!r}; expected nvfp4, fp8, or bf16")

        self.use_ancestral = should_use_ancestral_sampler(str(self.primary_path))
        base_cls = SimpleBuilder if self.world_size >= 2 else _ResidentBuilder
        base_builder = base_cls(
            LTXModelConfigurator,
            (self.primary_path,),
            (LTXV_MODEL_COMFY_RENAMING_MAP,),
            (),
            registry=self.registry,
        )
        if self.attn_mgr is not None:
            dist_builder: Any = SequenceParallelBuilder(
                base=base_builder,
                attention_manager=self.attn_mgr,
                dst=self._active_weights,
            )
        else:
            dist_builder = base_builder

        self.distilled_stage = DiffusionStage(
            dist_builder,
            self.dtype,
            self.device,
            quantization=primary_policy,
            compilation_config=self.compilation_config,
            alloc_trim_strategy=AllocatorTrimStrategy.DEFER,
            active_weights=None if self.attn_mgr is not None else self._active_weights,
        )

        # Lazy CPU-pinned Dev stage strictly when a caller explicitly passes hq_dev=True (0 GB idle VRAM)
        self.hq_dev_stage: DiffusionStage | None = None
        self._sr_upscaler = _SuperResUpscaler(self.device)

        # GPU-resident VAEs & Spatial Upsampler
        self.image_cond_diff = ImageConditioner(
            str(self.diff_vae_path),
            self.dtype,
            self.device,
            registry=self.registry,
            alloc_trim_strategy=AllocatorTrimStrategy.DEFER,
        )
        self.audio_conditioner = AudioConditioner(
            str(self.audio_vae_path),
            self.dtype,
            self.device,
            registry=self.registry,
            alloc_trim_strategy=AllocatorTrimStrategy.DEFER,
        )
        self.upsampler = VideoUpsampler(
            str(self.diff_vae_path),
            str(self.spatial_upsampler_path),
            self.dtype,
            self.device,
            registry=self.registry,
            alloc_trim_strategy=AllocatorTrimStrategy.DEFER,
        )
        raw_video_decoder_diff = VideoDecoder(
            str(self.diff_vae_path),
            self.dtype,
            self.device,
            registry=self.registry,
            alloc_trim_strategy=AllocatorTrimStrategy.DEFER,
            diffvae_optimization=self.diffvae_mode,
        )
        if self.world_size >= 2 and self.vae_group is not None and self.vae_queue is not None:
            vae_h, vae_w = balanced_tile_split(dist.get_world_size(self.vae_group))
            self._dist_vae_tiling = TileCountConfig(
                height=DimensionTilingConfig(num_tiles=vae_h, overlap=4),
                width=DimensionTilingConfig(num_tiles=vae_w, overlap=4),
            )
            self.video_decoder_diff = raw_video_decoder_diff.with_builder(
                DistributedDecoderBuilder(
                    inner=raw_video_decoder_diff._decoder_builder,
                    queue=self.vae_queue,
                    vae_group=self.vae_group,
                    vae_tiling=self._dist_vae_tiling,
                    driver_rank=DRIVER_RANK,
                    registry=self.registry,
                    num_temporal_batches=1,
                )
            )
        else:
            self._dist_vae_tiling = None
            self.video_decoder_diff = raw_video_decoder_diff

        self.video_decoder_diff_chunked: VideoDecoder | None = None
        self.video_decoder_diff_eager: VideoDecoder | None = None
        self.image_cond_conv: ImageConditioner | None = None
        self.video_decoder_conv: VideoDecoder | None = None
        self.audio_decoder = AudioDecoder(
            str(self.audio_vae_path),
            self.dtype,
            self.device,
            registry=self.registry,
            alloc_trim_strategy=AllocatorTrimStrategy.DEFER,
        )

        # Load primary distilled transformer into single GPU active allocation once at startup
        t_dit = time.monotonic()
        _ = self.distilled_stage._build_transformer()
        _release_cuda_cache()
        free_b, total_b = torch.cuda.mem_get_info(self.device)
        logger.info(
            "rank[%d/%d] distilled_%s GPU-resident in %.2fs (vram=%.2f/%.2f GB, backend=%s, cudagraph=%s, diffvae=%s, ancestral=%s, msr_s1=%df)",
            self.rank,
            self.world_size,
            self.precision,
            time.monotonic() - t_dit,
            (total_b - free_b) / 1e9,
            total_b / 1e9,
            compile_backend,
            use_cudagraph,
            self.diffvae_mode.value,
            self.use_ancestral,
            MSR_REF_FRAMES_STAGE1,
        )

        # Startup TorchDynamo/Inductor + CudaGraph + DiffVAE warmup BEFORE /ready=200
        self._startup_compile_warmup()

    @staticmethod
    def _load_megacache() -> None:
        global _LOADED_MEGACACHE_BYTES
        mc_path = os.environ.get("LTX_MEGACACHE_PATH", MEGACACHE_PATH).strip()
        if not mc_path:
            return
        p = Path(mc_path)
        if not p.exists() or not hasattr(torch.compiler, "load_cache_artifacts"):
            return
        t0 = time.monotonic()
        try:
            blob = p.read_bytes()
            torch.compiler.load_cache_artifacts(blob)
            _LOADED_MEGACACHE_BYTES = len(blob)
            logger.info("loaded PyTorch Mega-Cache %s (%.2f MB) in %.2fs", p.name, len(blob) / 1e6, time.monotonic() - t0)
        except Exception as exc:
            logger.warning("PyTorch Mega-Cache load skipped (%s): %s", p, exc)

    @staticmethod
    def _save_megacache() -> tuple[Path, int] | None:
        return export_megacache()

    @staticmethod
    def _parse_diffvae_mode(raw: str) -> DiffVAEMode:
        low = raw.strip().lower()
        if low == "combined_compile":
            return DiffVAEMode.COMBINED_COMPILE
        if low == "chunked_compile":
            return DiffVAEMode.CHUNKED_COMPILE
        if low == "chunked_eager":
            return DiffVAEMode.CHUNKED_EAGER
        raise ValueError(
            f"Unsupported LTX_DIFFVAE_MODE={raw!r} on sm_120 (0 TMEM); expected combined_compile, chunked_compile, or chunked_eager"
        )

    @staticmethod
    def _parse_warmup_frames() -> tuple[int, ...]:
        raw = os.environ.get("LTX_WARMUP_FRAMES", WARMUP_FRAMES_RAW).strip()
        parsed: list[int] = []
        for tok in raw.split(","):
            tok = tok.strip()
            if tok.isdigit():
                val = snap_frames_to_grid(max(49, min(361, int(tok))))
                if val not in parsed:
                    parsed.append(val)
        return tuple(parsed) if parsed else (49, 81, 105, 113, 129, 137, 153)

    def _reset_cudagraph_captures(self) -> int:
        """Clear all per-shape CUDA Graph captures across cached transformer shells and reset
        `CudaGraphRunner._shared_pool = None` before releasing CUDA cache so PyTorch's caching
        allocator never retains a dead private pool handle (which would assert `use_count > 0`
        on the next capture). Preserves all compiled TorchInductor kernels in Mega-Cache."""
        if not self.use_cudagraph or not torch.cuda.is_available():
            return 0
        runners: dict[int, CudaGraphRunner] = {}
        shells = getattr(self.registry, "_shells", None)
        if isinstance(shells, dict):
            for entry in list(shells.values()):
                shell = getattr(entry, "shell", None)
                runner = getattr(shell, "_process_transformer_blocks", None)
                if isinstance(runner, CudaGraphRunner):
                    runners[id(runner)] = runner
        wrapper = getattr(self.distilled_stage, "_model_wrapper", None)
        if wrapper is not None:
            model = getattr(wrapper, "model", None)
            runner = getattr(model, "_process_transformer_blocks", None)
            if isinstance(runner, CudaGraphRunner):
                runners[id(runner)] = runner

        evicted = 0
        for runner in runners.values():
            captures = getattr(runner, "_captures", None)
            if isinstance(captures, dict) and captures:
                evicted += len(captures)
                captures.clear()

        if evicted > 0 or CudaGraphRunner._shared_pool is not None:
            CudaGraphRunner._shared_pool = None
            _release_cuda_cache()
            free_b, total_b = torch.cuda.mem_get_info(self.device)
            logger.info(
                "rank[%d/%d] reset %d CUDA Graph capture(s) + shared graph pool (free=%.2f/%.2f GB)",
                self.rank,
                self.world_size,
                evicted,
                free_b / 1e9,
                total_b / 1e9,
            )
        return evicted

    @torch.inference_mode()
    def _startup_compile_warmup(self) -> None:
        if not self.compilation_config and self.diffvae_mode == DiffVAEMode.CHUNKED_EAGER:
            return
        t0 = time.monotonic()
        try:
            pos_v = torch.zeros((1, 1024, 3840), device=self.device, dtype=self.dtype)
            pos_a = torch.zeros((1, 1024, 3840), device=self.device, dtype=self.dtype)

            fps = 24.0
            gen = torch.Generator(device=self.device).manual_seed(42)
            noiser = GaussianNoiser(generator=gen)
            warmup_loras = (LoraPathStrengthAndSDOps(str(self.msr_visual_path), 0.85, LTXV_LORA_COMFY_RENAMING_MAP),)
            sigmas_s1 = torch.tensor([1.0, 0.0], dtype=torch.float32, device=self.device)
            sigmas_s2 = torch.tensor([0.725, 0.0], dtype=torch.float32, device=self.device)
            num_refs = WARMUP_REFS

            # Phase 1: Compile all 3 live `(use_msr, freeze_audio)` TorchInductor paths on a single
            # compact 49f shape (`seq_dim_dynamic=True` generalizes across all shot durations) so live
            # shots never incur +17-19s runtime GatedAttentionPass/SDPASelectPass recompilations.
            # Ends on `(True, True)` so MSR LoRA weights remain active in GPU memory for first live shot.
            warmup_modes: tuple[tuple[bool, bool], ...] = (
                (False, False),
                (True, False),
                (True, True),
            )
            if self.compilation_config is not None:
                dit_wf = 49
                target_s1 = VideoPixelShape(batch=1, frames=dit_wf, height=352, width=640, fps=fps)
                chunk_cfg_dit = ChunkConfig(chunk_pixel_frames=dit_wf, next_video_carry_frames=0)
                warmup_audio_lat = torch.zeros(
                    (1, 8, AudioLatentShape.from_duration(batch=1, duration=dit_wf / fps).frames + 1, 16),
                    device=self.device,
                    dtype=self.dtype,
                )
                ref_t_lat = max(1, (MSR_REF_FRAMES_STAGE1 - 1) // 8 + 1)
                warmup_ref_s1 = torch.zeros((1, 128, ref_t_lat, 11, 20), device=self.device, dtype=self.dtype)
                warmup_ref_s2 = torch.zeros((1, 128, 1, 22, 40), device=self.device, dtype=self.dtype)

                for use_msr, freeze_audio in warmup_modes:
                    mode_loras = warmup_loras if use_msr else ()
                    chunks = list(
                        generate_uniform_chunks(
                            target=target_s1,
                            context=VideoAudio(video=pos_v, audio=pos_a),
                            device=self.device,
                            dtype=self.dtype,
                            config=chunk_cfg_dit,
                            video_scale_factors=self.distilled_stage.video_scale_factors,
                            audio_latent=warmup_audio_lat if freeze_audio else None,
                            generated_keyframes=0,
                        )
                    )
                    if use_msr:
                        chunks = list(
                            replace_video_conditionings(
                                iter(chunks),
                                lambda _c, r=warmup_ref_s1, n=num_refs: [
                                    VideoConditionByMsrSlot(ref_latent=r, frame_offset=-(n - i)) for i in range(n)
                                ],
                            )
                        )
                    loop_s1 = (
                        ancestral_sampler_kwargs(42, self.dtype, ANCESTRAL_NOISE_SEED_OFFSET)["loop"]
                        if self.use_ancestral
                        else None
                    )
                    chunks = list(
                        denoise_chunks(
                            iter(chunks),
                            self.distilled_stage.with_loras(mode_loras),
                            sigmas=sigmas_s1,
                            noiser=noiser,
                            fps=fps,
                            noise_scale=1.0,
                            audio_noise_scale=0.0 if freeze_audio else None,
                            loop=loop_s1,
                            max_batch_size=1,
                            denoiser=SimpleDenoiser(),
                            freeze_audio=freeze_audio,
                        )
                    )
                    chunks = list(spatially_upsample_chunks(iter(chunks), self.upsampler))
                    if use_msr:
                        chunks = list(
                            replace_video_conditionings(
                                iter(chunks),
                                lambda _c, r=warmup_ref_s2, n=num_refs: [
                                    VideoConditionByMsrSlot(ref_latent=r, frame_offset=-(n - i)) for i in range(n)
                                ],
                            )
                        )
                    loop_s2 = (
                        ancestral_sampler_kwargs(42, self.dtype, ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET)["loop"]
                        if self.use_ancestral
                        else None
                    )
                    s2_chunks = list(
                        denoise_chunks(
                            iter(chunks),
                            self.distilled_stage.with_loras(mode_loras),
                            sigmas=sigmas_s2,
                            noiser=noiser,
                            fps=fps,
                            noise_scale=None,
                            audio_noise_scale=0.0 if freeze_audio else None,
                            loop=loop_s2,
                            max_batch_size=1,
                            denoiser=SimpleDenoiser(),
                            freeze_audio=freeze_audio,
                        )
                    )
                    del chunks, s2_chunks

                del warmup_audio_lat, warmup_ref_s1, warmup_ref_s2
                _release_cuda_cache()
                if torch.cuda.is_available() and CUDAGRAPH_TRIM_FREE_BYTES > 0:
                    free_b, _ = torch.cuda.mem_get_info(self.device)
                    if free_b < CUDAGRAPH_TRIM_FREE_BYTES + 4_000_000_000:
                        # Reset temporary 49f warmup CUDA Graph pool on low-headroom workers (Anchor)
                        # so DiffVAE warmup & live shots keep full untiled 704x1280 headroom (>54 GB free).
                        self._reset_cudagraph_captures()

            # Phase 2: Warm DiffVAE `COMBINED_COMPILE` / `CHUNKED_COMPILE` across all live shot frame
            # buckets (`49..153f`) directly from zero latents (0 extra DiT CUDA Graph VRAM) so 153f
            # shots never incur +11.7s runtime DiffVAE compilation.
            warmup_frame_list = (
                self._parse_warmup_frames()
                if self.diffvae_mode in {DiffVAEMode.COMBINED_COMPILE, DiffVAEMode.CHUNKED_COMPILE}
                else ()
            )
            for wf in warmup_frame_list:
                target_vae = VideoPixelShape(batch=1, frames=wf, height=704, width=1280, fps=fps)
                diff_chunks = list(
                    generate_uniform_chunks(
                        target=target_vae,
                        context=VideoAudio(video=pos_v, audio=pos_a),
                        device=self.device,
                        dtype=self.dtype,
                        config=ChunkConfig(chunk_pixel_frames=wf, next_video_carry_frames=0),
                        video_scale_factors=self.distilled_stage.video_scale_factors,
                        audio_latent=None,
                        generated_keyframes=0,
                    )
                )
                active_dec, tiling_cfg = self._resolve_decode_tiling(
                    self.video_decoder_diff,
                    target_vae,
                    keyframes=False,
                )
                for _ in decode_chunks(
                    iter(diff_chunks),
                    active_dec,
                    None,
                    fps=fps,
                    tiling_config=tiling_cfg,
                    generator=gen,
                    dtype=self.dtype,
                    keyframes=False,
                ):
                    pass
                del diff_chunks

            if self.is_driver:
                self._save_megacache()
            _release_cuda_cache()
            free_b, total_b = torch.cuda.mem_get_info(self.device)
            logger.info(
                "rank[%d/%d] startup Distilled+%s warmup (modes=%d, frames=%s, refs=%d) DONE in %.2fs (vram=%.2f/%.2f GB)",
                self.rank,
                self.world_size,
                self.diffvae_mode.value,
                len(warmup_modes) if self.compilation_config is not None else 0,
                warmup_frame_list,
                num_refs,
                time.monotonic() - t0,
                (total_b - free_b) / 1e9,
                total_b / 1e9,
            )
        except Exception:
            logger.warning("rank[%d/%d] startup warmup skipped due to error", self.rank, self.world_size, exc_info=True)
            _release_cuda_cache()

    def check_cancelled(self) -> None:
        if self.world_size >= 2 and self.transformer_group is not None:
            val = 1 if (self.rank == DRIVER_RANK and self.cancel_flag.is_set()) else 0
            t = torch.tensor([val], dtype=torch.int32, device=self.device)
            dist.broadcast(t, src=DRIVER_RANK, group=self.transformer_group)
            if int(t.item()) != 0:
                raise RunnerError("cancelled")
        elif self.cancel_flag.is_set():
            raise GenerationCancelledError("cancelled")

    def _ensure_hq_dev_stage(self) -> DiffusionStage:
        """Lazy CPU-pinned Dev backbone strictly for explicit `hq_dev=True` guided requests (0 GB idle VRAM)."""
        if self.hq_dev_stage is not None:
            return self.hq_dev_stage
        if not self.dev_path.exists():
            raise RuntimeError(f"Missing dev transformer checkpoint for hq_dev: {self.dev_path}")
        t0 = time.monotonic()
        fp8_policy = build_fp8_policy()
        cpu_pinned = Placement(torch.device("cpu"), pin_memory=torch.cuda.is_available())
        self._hq_dev_registry = ModelRegistry(
            cache_models=True,
            cache_metadata=True,
            placement_policy=RetentionPolicy(clean=cpu_pinned, active=NO_RETENTION, lora=cpu_pinned),
        )
        base_dev_builder = SimpleBuilder(
            LTXModelConfigurator,
            (self.dev_path,),
            (LTXV_MODEL_COMFY_RENAMING_MAP,),
            (),
            registry=self._hq_dev_registry,
        )
        if self.attn_mgr is not None:
            dev_builder: Any = SequenceParallelBuilder(
                base=base_dev_builder,
                attention_manager=self.attn_mgr,
                dst=self._hq_dev_active_weights,
            )
        else:
            dev_builder = base_dev_builder

        dev_compile = (
            CompilationConfig(
                backend=self.compile_backend,
                capture=False,
                seq_dim_dynamic=True,
                recompile_perturbed_block=False,
            )
            if self.compile_backend and self.compile_backend.lower() != "none"
            else None
        )
        self.hq_dev_stage = DiffusionStage(
            dev_builder,
            self.dtype,
            self.device,
            quantization=fp8_policy,
            compilation_config=dev_compile,
            alloc_trim_strategy=AllocatorTrimStrategy.TRIM,
            active_weights=None,
        )
        logger.info(
            "rank[%d/%d] lazy hq_dev stage configured (CPU-pinned, 0 GiB idle VRAM) in %.2fs",
            self.rank,
            self.world_size,
            time.monotonic() - t0,
        )
        return self.hq_dev_stage

    def _get_or_encode_msr_latent(
        self,
        video_encoder: Any,
        path: Path,
        sha16: str,
        h_px: int,
        w_px: int,
        msr_ref_frames: int,
        is_bg: bool,
    ) -> torch.Tensor:
        key = (sha16, h_px, w_px, msr_ref_frames, is_bg)
        cached = self._msr_latent_cache.get(key)
        if cached is not None:
            self._msr_latent_cache.move_to_end(key)
            return cached.to(device=self.device, dtype=self.dtype)

        rgb_01 = _load_msr_rgb_01(path)
        resized_01 = _resize_msr_image(
            rgb_01.to(device=self.device, dtype=torch.float32),
            h_px,
            w_px,
            is_background=is_bg,
        )
        still_bcthw = (resized_01 * 2.0 - 1.0).unsqueeze(2).to(dtype=self.dtype)
        ref_clip = (
            still_bcthw
            if msr_ref_frames <= 1
            else still_bcthw.repeat(1, 1, msr_ref_frames, 1, 1).contiguous()
        )
        ref_lat = video_encoder(ref_clip).detach()
        self._msr_latent_cache[key] = ref_lat.to(device="cpu", dtype=self.dtype).contiguous()
        while len(self._msr_latent_cache) > MSR_CACHE_MAX_ITEMS:
            self._msr_latent_cache.popitem(last=False)
        return ref_lat

    def _ensure_conv_vae(self) -> tuple[ImageConditioner, VideoDecoder]:
        if self.image_cond_conv is None:
            self.image_cond_conv = ImageConditioner(
                str(self.conv_vae_path),
                self.dtype,
                self.device,
                registry=self.registry,
                alloc_trim_strategy=AllocatorTrimStrategy.DEFER,
            )
        if self.video_decoder_conv is None:
            self.video_decoder_conv = VideoDecoder(
                str(self.conv_vae_path),
                self.dtype,
                self.device,
                registry=self.registry,
                alloc_trim_strategy=AllocatorTrimStrategy.DEFER,
                diffvae_optimization=DiffVAEMode.CHUNKED_EAGER,
            )
        return self.image_cond_conv, self.video_decoder_conv

    def _encode_source_audio(self, audio_input: AudioInput, duration: float) -> EncodedAudio:
        decoded = decode_audio_from_file(audio_input.path, self.device, audio_input.start_time, duration)
        if decoded is None:
            raise ValueError("Input audio file contains no decodable audio stream")
        latent = self.audio_conditioner(lambda enc: vae_encode_audio(decoded, enc, None))
        frames = AudioLatentShape.from_duration(batch=1, duration=duration).frames + 1
        return EncodedAudio(
            latent=latent[:, :, :frames],
            source=Audio(waveform=decoded.waveform.squeeze(0), sampling_rate=decoded.sampling_rate),
        )

    def _ensure_diff_chunked_decoder(self) -> VideoDecoder:
        if self.video_decoder_diff_chunked is None:
            self.video_decoder_diff_chunked = VideoDecoder(
                str(self.diff_vae_path),
                self.dtype,
                self.device,
                registry=self.registry,
                alloc_trim_strategy=AllocatorTrimStrategy.DEFER,
                diffvae_optimization=DiffVAEMode.CHUNKED_COMPILE,
            )
        return self.video_decoder_diff_chunked

    def _resolve_decode_tiling(
        self,
        vid_dec: VideoDecoder,
        video_shape: VideoPixelShape,
        *,
        keyframes: bool,
    ) -> tuple[VideoDecoder, Any]:
        if self.world_size >= 2 and vid_dec is self.video_decoder_diff:
            return vid_dec, None
        # For 1080p+ keyframe-aware DiffVAE decode, `CHUNKED_COMPILE` drops `coef_keyframes` 15 -> 5
        # (3x lower peak DiffVAE VRAM) while staying compiled on NATTEN; 720p stays on `COMBINED_COMPILE`.
        if (
            keyframes
            and (video_shape.width * video_shape.height >= 1920 * 1080)
            and vid_dec is self.video_decoder_diff
            and vid_dec.diffvae_optimization == DiffVAEMode.COMBINED_COMPILE
        ):
            vid_dec = self._ensure_diff_chunked_decoder()
        _release_cuda_cache()
        if (
            self.use_cudagraph
            and CUDAGRAPH_TRIM_FREE_BYTES > 0
            and torch.cuda.is_available()
            and vid_dec is self.video_decoder_diff
        ):
            free_b, _ = torch.cuda.mem_get_info(self.device)
            if free_b < CUDAGRAPH_TRIM_FREE_BYTES:
                self._reset_cudagraph_captures()
        try:
            tiling_cfg = ensure_tiling_config(
                AUTO_TILING,
                vae_checkpoint_path=vid_dec.checkpoint_path,
                video_shape=video_shape,
                diffvae_optimization=vid_dec.diffvae_optimization,
                device=self.device,
                keyframes=keyframes,
                vae_dtype=self.dtype,
            )
            return vid_dec, tiling_cfg
        except ValueError:
            if vid_dec.diffvae_optimization == DiffVAEMode.CHUNKED_EAGER or str(vid_dec.checkpoint_path) != str(self.diff_vae_path):
                raise
            if self.video_decoder_diff_eager is None:
                self.video_decoder_diff_eager = VideoDecoder(
                    str(self.diff_vae_path),
                    self.dtype,
                    self.device,
                    registry=self.registry,
                    alloc_trim_strategy=AllocatorTrimStrategy.DEFER,
                    diffvae_optimization=DiffVAEMode.CHUNKED_EAGER,
                )
            _release_cuda_cache()
            tiling_cfg = ensure_tiling_config(
                AUTO_TILING,
                vae_checkpoint_path=self.video_decoder_diff_eager.checkpoint_path,
                video_shape=video_shape,
                diffvae_optimization=self.video_decoder_diff_eager.diffvae_optimization,
                device=self.device,
                keyframes=keyframes,
                vae_dtype=self.dtype,
            )
            return self.video_decoder_diff_eager, tiling_cfg

    @torch.inference_mode()
    def run_av_pipeline(
        self,
        *,
        video_context: torch.Tensor,
        audio_context: torch.Tensor,
        seed: int,
        width: int,
        height: int,
        num_frames: int,
        fps: float,
        stage1_images: list[ImageConditioningInput],
        stage2_images: list[ImageConditioningInput],
        has_start_img: bool = False,
        tier: Literal["draft", "standard", "hd", "cinema"] = "standard",
        sampler: str | None = None,
        num_steps: int | None = None,
        hq_dev: bool = False,
        lip_sync: bool = False,
        ref_guides: Sequence[tuple[Path, float, str | None]] = (),
        neg_video_context: torch.Tensor | None = None,
        neg_audio_context: torch.Tensor | None = None,
        audio_input: AudioInput | None = None,
        conv_vae: bool = False,
        single_stage: bool = False,
        use_generated_keyframes: bool = False,
        lora_key: str | None = None,
        video_conditioning: list[tuple[str, float]] | None = None,
        conditioning_attention_strength: float = 1.0,
        conditioning_attention_mask: torch.Tensor | None = None,
        stage_2_ic_lora: bool = False,
        tiled_4k: bool = False,
        carry_rgb: torch.Tensor | None = None,
        collect_carry_frames: bool = False,
        out_path: Path,
    ) -> torch.Tensor | None:
        self.check_cancelled()
        cond_fps = _conditioning_fps(fps)
        carry_frames = int(carry_rgb.shape[0]) if carry_rgb is not None and carry_rgb.shape[0] > 0 else 0
        total_frames = snap_frames_to_grid(carry_frames + num_frames)
        total_clip_sec = total_frames / fps

        if conv_vae and self.conv_vae_path.exists():
            img_cond, vid_dec = self._ensure_conv_vae()
        else:
            conv_vae = False
            img_cond, vid_dec = self.image_cond_diff, self.video_decoder_diff

        loaded_s1 = img_cond.load_conditionings(stage1_images)
        loaded_s2 = img_cond.load_conditionings(stage2_images)

        # Resolve ordered reference paths + content hashes for zero-reencode LRU MSR latent caching
        ordered_refs = _order_ref_guides(ref_guides)
        msr_ref_entries: list[tuple[Path, str, str | None]] = [
            (p, hashlib.sha256(p.read_bytes()).hexdigest()[:16], role) for (p, _strength, role) in ordered_refs
        ]

        encoded_audio: EncodedAudio | None = (
            self._encode_source_audio(audio_input, duration=total_clip_sec) if audio_input is not None else None
        )
        keep_source_audio = encoded_audio is not None

        vcond = video_conditioning or []
        is_edit_or_upscale = bool(lora_key or vcond or tiled_4k)
        use_guided_dev = bool(hq_dev and not is_edit_or_upscale and self.dev_path.exists())

        use_msr = bool(msr_ref_entries and not is_edit_or_upscale)
        # Unified MSR LoRA strength across Stage 1 & Stage 2 eliminates 1.0s/shot double NVFP4 LoRA rebuild
        # and keeps consecutive stanza shots on 0ms cached GPU weights.
        msr_strength = 0.85 if (has_start_img or carry_frames > 0) else 0.90
        msr_visual_lora_s1: LoraPathStrengthAndSDOps | None = (
            LoraPathStrengthAndSDOps(str(self.msr_visual_path), msr_strength, LTXV_LORA_COMFY_RENAMING_MAP)
            if use_msr
            else None
        )
        msr_visual_lora_s2 = msr_visual_lora_s1
        distilled_lora_s1 = (
            LoraPathStrengthAndSDOps(
                str(self.lora_paths["distilled"]),
                DISTILLED_LORA_S1_DRAFT if tier == "draft" else DISTILLED_LORA_S1_HQ,
                LTXV_LORA_COMFY_RENAMING_MAP,
            )
            if use_guided_dev
            else None
        )
        distilled_lora_s2 = (
            LoraPathStrengthAndSDOps(
                str(self.lora_paths["distilled"]),
                DISTILLED_LORA_S2,
                LTXV_LORA_COMFY_RENAMING_MAP,
            )
            if use_guided_dev
            else None
        )

        task_ic_lora: LoraPathStrengthAndSDOps | None = None
        ref_downscale = 1
        ref_temporal_scale = 1
        if lora_key:
            lp = self.lora_paths[lora_key]
            task_ic_lora = LoraPathStrengthAndSDOps(str(lp), 1.0, LTXV_LORA_COMFY_RENAMING_MAP)
            ref_downscale = read_lora_reference_downscale_factor(str(lp))
            ref_temporal_scale = read_lora_reference_temporal_scale_factor(str(lp))

        frame_sources: dict[str, SequentialVideoFrameSource] = {
            path: SequentialVideoFrameSource(path, self.device) for path, _ in vcond
        }

        if tiled_4k:
            tiling_4k = FixedSizeSpatialTiling(height=1088, width=1920, height_overlap=256, width_overlap=480)
            active_stages: tuple[ICLoraStageConfig, ...] = (
                ICLoraStageConfig(
                    resolution_divisor=1,
                    apply_ic_lora=bool(task_ic_lora),
                    sigmas=tuple(DISTILLED_SIGMA_VALUES),
                    tiling=tiling_4k,
                ),
            )
        elif single_stage:
            active_stages = (
                ICLoraStageConfig(
                    resolution_divisor=1,
                    apply_ic_lora=bool(task_ic_lora),
                    sigmas=tuple(DISTILLED_SIGMA_VALUES),
                ),
            )
        else:
            s2_sigmas = tuple(STAGE_2_DISTILLED_SIGMAS.tolist())
            active_stages = (
                ICLoraStageConfig(
                    resolution_divisor=2,
                    apply_ic_lora=bool(task_ic_lora),
                    sigmas=tuple(DISTILLED_SIGMA_VALUES),
                ),
                ICLoraStageConfig(
                    resolution_divisor=1,
                    apply_ic_lora=bool(task_ic_lora) and stage_2_ic_lora,
                    sigmas=s2_sigmas,
                ),
            )

        carry_latent_by_divisor: dict[int, torch.Tensor] = {}
        if carry_rgb is not None and carry_frames > 0:
            for st_cfg in active_stages:
                div = st_cfg.resolution_divisor
                if div not in carry_latent_by_divisor:
                    carry_latent_by_divisor[div] = _encode_carry_pixels(
                        img_cond, carry_rgb, height // div, width // div, self.device, self.dtype
                    )

        use_kf = bool(
            use_generated_keyframes
            and not conv_vae
            and not single_stage
            and not vcond
            and carry_frames == 0
            and self.distilled_stage.supports_generated_keyframes
        )
        kf_indices: list[int] | int = _default_generated_keyframes(total_frames) if use_kf else 0

        chunk_cfg = ChunkConfig(chunk_pixel_frames=total_frames, next_video_carry_frames=0)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        noiser = GaussianNoiser(generator=generator)

        stage_1_div = active_stages[0].resolution_divisor
        target = VideoPixelShape(
            batch=1,
            frames=total_frames,
            height=height // stage_1_div,
            width=width // stage_1_div,
            fps=cond_fps,
        )

        chunks_list: list[Chunk] = list(
            generate_uniform_chunks(
                target=target,
                context=VideoAudio(video=video_context, audio=audio_context),
                device=self.device,
                dtype=self.dtype,
                config=chunk_cfg,
                video_scale_factors=self.distilled_stage.video_scale_factors,
                audio_latent=encoded_audio.latent if encoded_audio is not None else None,
                generated_keyframes=kf_indices,
            )
        )

        def _make_conds(
            imgs: Sequence[LoadedImageConditioning],
            st_cfg: ICLoraStageConfig,
            carry_lat: torch.Tensor | None,
            *,
            stage_use_msr: bool,
            msr_ref_frames: int,
        ):
            def _factory(chunk: Chunk) -> list[ConditioningItem]:
                items: list[ConditioningItem] = []
                if carry_lat is not None:
                    items.append(VideoConditionByLatentIndex(latent=carry_lat, strength=1.0, latent_idx=0))

                def _encode(video_encoder) -> list[ConditioningItem]:
                    out: list[ConditioningItem] = []
                    h_px = int(chunk.video.shape[-2] * self.distilled_stage.video_scale_factors.height)
                    w_px = int(chunk.video.shape[-1] * self.distilled_stage.video_scale_factors.width)
                    if imgs:
                        out.extend(
                            image_conditionings_for_chunk(
                                chunk,
                                images=imgs,
                                num_frames=total_frames,
                                video_encoder=video_encoder,
                                out_of_clip_guides=OutOfClipGuideRepeat.PER_CHUNK,
                            )
                        )
                    if stage_use_msr and msr_ref_entries:
                        num_slots = len(msr_ref_entries)
                        for slot_idx, (ref_path, ref_sha, role) in enumerate(msr_ref_entries):
                            slot_id = slot_idx + 1
                            is_bg = (role or "").lower() == "world"
                            ref_lat = self._get_or_encode_msr_latent(
                                video_encoder,
                                ref_path,
                                ref_sha,
                                h_px,
                                w_px,
                                msr_ref_frames,
                                is_bg,
                            )
                            slot_emb = _msr_slot_embedding(slot_id, self._msr_slot_state, ref_lat.device, ref_lat.dtype)
                            ref_lat = ref_lat + slot_emb.view(1, -1, 1, 1, 1)
                            frame_offset = -(num_slots - slot_idx)
                            out.append(VideoConditionByMsrSlot(ref_latent=ref_lat, frame_offset=frame_offset))
                    if vcond and st_cfg.apply_ic_lora:
                        out.extend(
                            reference_video_conditionings_for_chunk(
                                chunk,
                                video_conditioning=vcond,
                                video_encoder=video_encoder,
                                frame_sources=frame_sources,
                                downscale_factor=ref_downscale,
                                reference_temporal_scale_factor=ref_temporal_scale,
                                conditioning_attention_strength=conditioning_attention_strength,
                                conditioning_attention_mask=conditioning_attention_mask,
                            )
                        )
                    return out

                needs_enc = bool(imgs or (stage_use_msr and msr_ref_entries) or (vcond and st_cfg.apply_ic_lora))
                if needs_enc:
                    items.extend(img_cond(_encode))
                return items

            return _factory

        neg_v = neg_video_context if neg_video_context is not None else self._neg_v_ctx
        neg_a = neg_audio_context if neg_audio_context is not None else self._neg_a_ctx
        if neg_v is None:
            neg_v = torch.zeros_like(video_context)
        if neg_a is None:
            neg_a = torch.zeros_like(audio_context)

        chosen_sampler = (sampler or DEFAULT_SAMPLER).strip().lower()
        use_res2s = chosen_sampler == "res_2s"

        try:
            for stage_idx, st_cfg in enumerate(active_stages):
                self.check_cancelled()
                is_stage_1 = stage_idx == 0

                if not is_stage_1 and active_stages[stage_idx - 1].resolution_divisor > st_cfg.resolution_divisor:
                    chunks_list = list(spatially_upsample_chunks(iter(chunks_list), self.upsampler))

                stage_imgs = loaded_s1 if is_stage_1 else loaded_s2
                carry_lat = carry_latent_by_divisor.get(st_cfg.resolution_divisor)
                stage_use_msr = use_msr
                stage_msr_frames = MSR_REF_FRAMES_STAGE1 if is_stage_1 else MSR_REF_FRAMES_STAGE2

                chunks_list = list(
                    replace_video_conditionings(
                        iter(chunks_list),
                        _make_conds(
                            stage_imgs,
                            st_cfg,
                            carry_lat,
                            stage_use_msr=stage_use_msr,
                            msr_ref_frames=stage_msr_frames,
                        ),
                    )
                )

                stage_loras: list[LoraPathStrengthAndSDOps] = []
                denoiser: Any = SimpleDenoiser()
                loop_fn: Any = None
                sigmas: torch.Tensor
                base_stage: DiffusionStage = self.distilled_stage
                stage_max_batch = 1

                if is_edit_or_upscale:
                    if st_cfg.apply_ic_lora and task_ic_lora is not None:
                        stage_loras.append(task_ic_lora)
                    sigmas = torch.tensor(st_cfg.sigmas, dtype=torch.float32, device=self.device)
                    if self.use_ancestral:
                        offset = ANCESTRAL_NOISE_SEED_OFFSET if is_stage_1 else ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET
                        loop_fn = ancestral_sampler_kwargs(seed, self.dtype, offset)["loop"]
                elif use_guided_dev:
                    base_stage = self._ensure_hq_dev_stage()
                    if is_stage_1:
                        if distilled_lora_s1 is not None:
                            stage_loras.append(distilled_lora_s1)
                        if stage_use_msr and msr_visual_lora_s1 is not None:
                            stage_loras.append(msr_visual_lora_s1)
                        if num_steps is not None and num_steps >= 6:
                            steps = int(num_steps)
                        elif use_res2s:
                            steps = 6 if tier == "draft" else 8
                        else:
                            steps = 9 if tier == "draft" else 11
                        s1_shape = VideoLatentShape.from_pixel_shape(
                            target, scale_factors=base_stage.video_scale_factors
                        )
                        sigmas = self.scheduler.execute(
                            latent=torch.empty(s1_shape.to_torch_shape()), steps=steps
                        ).to(dtype=torch.float32, device=self.device)
                        if use_res2s:
                            loop_fn = partial(res2s_audio_video_denoising_loop, noise_seed=seed, eta=0.5)
                        else:
                            loop_fn = partial(gradient_estimating_euler_denoising_loop, ge_gamma=2.0)
                        active_skip = 0 if use_res2s else 1
                        use_mod_guidance = bool(lip_sync and keep_source_audio)
                        v_params = MultiModalGuiderParams(
                            cfg_scale=2.5 if tier == "draft" else (2.75 if stage_use_msr else 3.0),
                            stg_scale=0.75 if tier == "draft" else 1.0,
                            stg_blocks=[28],
                            rescale_scale=0.45 if use_res2s else 0.65,
                            modality_scale=3.0 if use_mod_guidance else 1.0,
                            skip_step=active_skip,
                        )
                        a_params = MultiModalGuiderParams(
                            cfg_scale=1.0 if keep_source_audio else 7.0,
                            stg_scale=0.0 if keep_source_audio else 1.0,
                            stg_blocks=[] if keep_source_audio else [28],
                            rescale_scale=0.0 if keep_source_audio else 0.7,
                            modality_scale=1.0 if keep_source_audio else 3.0,
                            skip_step=active_skip,
                        )
                        denoiser = GuidedDenoiser(
                            video_guider=MultiModalGuider(params=v_params, negative_context=neg_v),
                            audio_guider=MultiModalGuider(
                                params=a_params, negative_context=None if keep_source_audio else neg_a
                            ),
                        )
                        stage_max_batch = 4
                    else:
                        if distilled_lora_s2 is not None:
                            stage_loras.append(distilled_lora_s2)
                        if stage_use_msr and msr_visual_lora_s2 is not None:
                            stage_loras.append(msr_visual_lora_s2)
                        sigmas = STAGE_2_DISTILLED_SIGMAS.to(dtype=torch.float32, device=self.device)
                elif is_stage_1:
                    # Official LTX-2.5 Distilled Stage 1 (8 Euler ancestral steps, CFG=1, batch=1) + MSR V2
                    if stage_use_msr and msr_visual_lora_s1 is not None:
                        stage_loras.append(msr_visual_lora_s1)
                    sigmas = DISTILLED_SIGMAS.to(dtype=torch.float32, device=self.device)
                    if self.use_ancestral:
                        loop_fn = ancestral_sampler_kwargs(seed, self.dtype, ANCESTRAL_NOISE_SEED_OFFSET)["loop"]
                else:
                    # Official LTX-2.5 Distilled Stage 2 (3 Euler ancestral steps, 2x spatial refine) + MSR V2
                    if stage_use_msr and msr_visual_lora_s2 is not None:
                        stage_loras.append(msr_visual_lora_s2)
                    sigmas = STAGE_2_DISTILLED_SIGMAS.to(dtype=torch.float32, device=self.device)
                    if self.use_ancestral:
                        loop_fn = ancestral_sampler_kwargs(seed, self.dtype, ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET)["loop"]

                stage_mod = diffusion_stage_with_tiling(
                    base_stage.with_loras(tuple(stage_loras)),
                    st_cfg.tiling,
                )

                cancellable_denoiser = _CancellableDenoiser(denoiser, self.check_cancelled)
                chunks_list = list(
                    denoise_chunks(
                        iter(chunks_list),
                        stage_mod,
                        sigmas=sigmas,
                        noiser=noiser,
                        fps=cond_fps,
                        noise_scale=1.0 if is_stage_1 else None,
                        audio_noise_scale=0.0 if keep_source_audio else None,
                        loop=loop_fn,
                        max_batch_size=stage_max_batch,
                        denoiser=cancellable_denoiser,
                        freeze_audio=keep_source_audio,
                    )
                )

            self.check_cancelled()

            # On multi-GPU ConvVAE (544p), only driver decodes (<0.3s) since ConvVAE is not distributed
            if conv_vae and self.world_size >= 2 and not self.is_driver:
                return None

            active_dec, tiling_cfg = self._resolve_decode_tiling(
                vid_dec,
                VideoPixelShape(batch=1, frames=total_frames, height=height, width=width, fps=fps),
                keyframes=use_kf,
            )
            decoded_iter = decode_chunks(
                iter(chunks_list),
                active_dec,
                None if (keep_source_audio or not self.is_driver) else self.audio_decoder,
                fps=fps,
                tiling_config=tiling_cfg,
                generator=generator,
                dtype=self.dtype,
                keyframes=use_kf,
            )
            if not self.is_driver:
                for _ in decoded_iter:
                    pass
                return None

            if carry_frames > 0:
                decoded_iter = _trim_decoded_segments(decoded_iter, carry_frames, fps)
            trimmed_source: Audio | None = None
            if keep_source_audio and encoded_audio is not None:
                trimmed_source = _trim_audio_prefix(encoded_audio.source, carry_frames, fps)
                decoded_iter = replace_chunks_audio(decoded_iter, trimmed_source, fps)

            return _encode_segments_nvenc(
                decoded_iter,
                fps=fps,
                out_path=out_path,
                source_audio=trimmed_source,
                collect_carry_frames=collect_carry_frames,
            )
        finally:
            for src in frame_sources.values():
                src.close()
            _release_cuda_cache()

    def execute_stanza_job(
        self,
        job: dict[str, Any],
        *,
        shot_gpu_guard: Callable[[], Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Execute 1 or more shots (single-shot `/generate` or chained `/generate-stanza`),
        acquiring/releasing `shot_gpu_guard` around EACH individual shot so high-priority `/encode`
        and `/image` work never waits behind multi-shot stanzas while keeping carry pixels in CPU RAM."""
        tier = job["tier"]
        fps = float(job["fps"])
        width, height = TIER_DIMENSIONS[tier]
        neg_b64 = job.get("neg_prompt_embeds_b64")
        shared_refs = {k: Path(v) for k, v in (job.get("shared_refs") or {}).items()}
        shots = job["shots"]

        prev_frames: torch.Tensor | None = None
        prev_cut_idx: int | None = None

        for idx, sh in enumerate(shots):
            self.check_cancelled()
            shot_id = str(sh["shot_id"])
            seed = int(sh["seed"])
            num_frames = snap_frames_to_grid(int(sh["num_frames"]))
            lip_sync = bool(sh.get("lip_sync", False))
            hq_dev = bool(sh.get("hq_dev", False))
            sampler = sh.get("sampler")
            num_steps = sh.get("num_steps")
            out_path = Path(sh["out_path"])

            start_img = Path(sh["start_img"]) if sh.get("start_img") else None
            end_img = Path(sh["end_img"]) if sh.get("end_img") else None
            ref_guides: list[tuple[Path, float, str | None]] = []
            for rg in sh.get("ref_guides") or []:
                rp = shared_refs.get(rg["ref_id"]) if rg.get("ref_id") else (Path(rg["path"]) if rg.get("path") else None)
                if rp is not None and rp.exists():
                    ref_guides.append((rp, float(rg.get("strength", 0.65)), rg.get("role")))

            carry_rgb: torch.Tensor | None = None
            carry_frames = 0
            if sh.get("carry_mp4") and start_img is None:
                carry_rgb = _decode_carry_mp4(Path(sh["carry_mp4"]), int(sh.get("carry_frames", 17)))
                carry_frames = int(carry_rgb.shape[0])
            elif sh.get("carry_from_prev") and start_img is None:
                if self.is_driver and prev_frames is not None and prev_frames.shape[0] > 0:
                    want = 25 if int(sh.get("carry_frames", 17)) >= 25 else 17
                    end_exc = min(
                        int(prev_frames.shape[0]),
                        prev_cut_idx if prev_cut_idx is not None else int(prev_frames.shape[0]),
                    )
                    end_exc = max(1, end_exc)
                    raw_tail = prev_frames[max(0, end_exc - want) : end_exc]
                    if raw_tail.shape[0] < want:
                        pad = raw_tail[:1].repeat(want - int(raw_tail.shape[0]), 1, 1, 1)
                        carry_rgb = torch.cat([pad, raw_tail], dim=0).contiguous()
                    else:
                        carry_rgb = raw_tail.contiguous()
                    carry_frames = int(carry_rgb.shape[0])

            next_needs_carry = idx + 1 < len(shots) and bool(shots[idx + 1].get("carry_from_prev"))

            if self.is_driver:
                yield {"type": "started", "shot_id": shot_id}

            guard_cm = shot_gpu_guard() if shot_gpu_guard is not None else nullcontext()
            with guard_cm:
                t0 = time.monotonic()
                self.check_cancelled()
                if (
                    sh.get("carry_from_prev")
                    and start_img is None
                    and self.world_size >= 2
                    and self.transformer_group is not None
                ):
                    meta_t = torch.tensor([carry_frames], dtype=torch.int32, device=self.device)
                    dist.broadcast(meta_t, src=DRIVER_RANK, group=self.transformer_group)
                    carry_frames = int(meta_t.item())
                    if carry_frames > 0:
                        if self.is_driver and carry_rgb is not None:
                            buf = carry_rgb.to(device=self.device, dtype=torch.uint8).contiguous()
                        else:
                            buf = torch.empty((carry_frames, height, width, 3), dtype=torch.uint8, device=self.device)
                        dist.broadcast(buf, src=DRIVER_RANK, group=self.transformer_group)
                        carry_rgb = buf.to("cpu")

                total_frames = snap_frames_to_grid(carry_frames + num_frames)
                audio_input = (
                    AudioInput(Path(sh["audio_path"]), start_time=float(sh.get("audio_start_sec", 0.0)))
                    if sh.get("audio_path")
                    else None
                )
                s1_imgs, s2_imgs = _build_image_bindings(
                    start_img=start_img,
                    start_strength=float(sh.get("start_strength", 0.85)),
                    end_img=end_img,
                    end_frame_idx=sh.get("end_frame_idx"),
                    end_strength=float(sh.get("end_strength", 0.75)),
                    total_frames=total_frames,
                    carry_frames=carry_frames,
                )

                neg_v, neg_a = (
                    decode_embeds_b64(neg_b64, self.device, self.dtype) if neg_b64 else (self._neg_v_ctx, self._neg_a_ctx)
                )
                video_ctx, audio_ctx = decode_embeds_b64(sh["prompt_embeds_b64"], self.device, self.dtype)
                try:
                    decoded_frames = self.run_av_pipeline(
                        video_context=video_ctx,
                        audio_context=audio_ctx,
                        seed=seed,
                        width=width,
                        height=height,
                        num_frames=num_frames,
                        fps=fps,
                        stage1_images=s1_imgs,
                        stage2_images=s2_imgs,
                        has_start_img=(start_img is not None and carry_frames == 0),
                        tier=tier,
                        sampler=sampler,
                        num_steps=num_steps,
                        hq_dev=hq_dev,
                        lip_sync=lip_sync,
                        ref_guides=ref_guides,
                        neg_video_context=neg_v,
                        neg_audio_context=neg_a,
                        audio_input=audio_input,
                        conv_vae=(tier == "draft"),
                        single_stage=False,
                        use_generated_keyframes=bool(sh.get("use_generated_keyframes", False)),
                        carry_rgb=carry_rgb,
                        collect_carry_frames=next_needs_carry,
                        out_path=out_path,
                    )
                finally:
                    del video_ctx, audio_ctx
                    if neg_b64:
                        del neg_v, neg_a
                elapsed_ms = int((time.monotonic() - t0) * 1000)

            if self.is_driver:
                prev_frames = decoded_frames
                prev_cut_idx = (
                    int(sh["exact_cut_frame_idx"])
                    if sh.get("exact_cut_frame_idx") is not None
                    else (int(decoded_frames.shape[0]) if decoded_frames is not None else num_frames)
                )
                yield {
                    "type": "shot",
                    "shot_id": shot_id,
                    "seed": seed,
                    "frames": num_frames,
                    "carry_frames": carry_frames,
                    "render_ms": elapsed_ms,
                    "out_path": str(out_path),
                    "width": width,
                    "height": height,
                }

        if self.is_driver:
            yield {"type": "done", "count": len(shots)}

    def execute_edit_job(self, job: dict[str, Any]) -> Iterator[dict[str, Any]]:
        self.check_cancelled()
        t0 = time.monotonic()
        edit_kind = job["edit_kind"]
        tier = job["tier"]
        width, height = TIER_DIMENSIONS[tier]
        num_frames = int(job["num_frames"])
        fps = float(job["fps"])
        seed = int(job["seed"])
        out_path = Path(job["out_path"])

        if edit_kind == "retake":
            video_ctx, audio_ctx = decode_embeds_b64(job["prompt_embeds_b64"], self.device, self.dtype)
            output_shape = get_videostream_metadata(job["src_raw"], fps=fps)
            generator = torch.Generator(device=self.device).manual_seed(seed)
            noiser = GaussianNoiser(generator=generator)
            st = float(job["start_time"])
            et = float(job["end_time"])
            regen_audio = bool(job.get("regenerate_audio", False))

            initial_video_latent = self.image_cond_diff(
                lambda enc: video_latent_from_file(
                    video_encoder=enc,
                    file_path=job["src_raw"],
                    output_shape=output_shape,
                    dtype=self.dtype,
                    device=self.device,
                    color_space=None,
                )
            )
            initial_audio_latent = self.audio_conditioner(
                lambda enc: audio_latent_from_file(
                    audio_encoder=enc,
                    file_path=job["src_raw"],
                    output_shape=output_shape,
                    dtype=self.dtype,
                    device=self.device,
                )
            )
            scratch_audio = initial_audio_latent is None
            if scratch_audio:
                initial_audio_latent = create_initial_audio_latent(
                    initial_video_latent,
                    fps=output_shape.fps,
                    video_scale_factors=self.distilled_stage.video_scale_factors,
                )

            video_spec = ModalitySpec(
                latent=initial_video_latent,
                conditioning_fps=output_shape.fps,
                context=video_ctx,
                conditionings=[TemporalRegionMask(start_time=st, end_time=et, fps=output_shape.fps)],
                frozen=False,
            )
            audio_spec = ModalitySpec(
                latent=initial_audio_latent,
                conditioning_fps=output_shape.fps,
                context=audio_ctx,
                conditionings=[TemporalRegionMask(start_time=st, end_time=et, fps=output_shape.fps)]
                if (not scratch_audio and regen_audio)
                else [],
                frozen=not scratch_audio and not regen_audio,
            )

            # Official LTX-2.5 Distilled Retake (8 Euler ancestral steps, CFG=1, GPU-resident, 0 extra VRAM)
            sigmas = DISTILLED_SIGMAS.to(dtype=torch.float32, device=self.device)
            loop_fn = (
                ancestral_sampler_kwargs(seed, self.dtype, ANCESTRAL_NOISE_SEED_OFFSET)["loop"]
                if self.use_ancestral
                else None
            )
            video_state, audio_state = self.distilled_stage(
                denoiser=_CancellableDenoiser(SimpleDenoiser(), self.check_cancelled),
                sigmas=sigmas,
                noiser=noiser,
                modalities=VideoAudio(video=video_spec, audio=audio_spec),
                loop=loop_fn,
                max_batch_size=1,
            )
            self.check_cancelled()

            active_dec, tiling_cfg = self._resolve_decode_tiling(
                self.video_decoder_diff,
                VideoPixelShape(
                    batch=1,
                    frames=output_shape.frames,
                    height=output_shape.height,
                    width=output_shape.width,
                    fps=output_shape.fps,
                ),
                keyframes=False,
            )
            decoded_video = active_dec(video_state.latent, tiling_cfg, generator, dtype=self.dtype)
            if not self.is_driver:
                for _ in decoded_video:
                    pass
            else:
                decoded_audio = self.audio_decoder(audio_state.latent)
                segs = (PlaybackSegment(video=chunk, audio=None) for chunk in decoded_video)
                _encode_segments_nvenc(segs, fps=float(output_shape.fps), out_path=out_path, source_audio=decoded_audio)
        else:
            if edit_kind not in self.lora_paths:
                raise ValueError(
                    f"Unsupported LTX-2.5 edit_kind={edit_kind!r}; supported kinds are 'retake' and {sorted(k for k in self.lora_paths if k not in {'distilled', 'msr'})}"
                )
            video_ctx, audio_ctx = decode_embeds_b64(job["prompt_embeds_b64"], self.device, self.dtype)
            audio_input = AudioInput(Path(job["audio_path"]), start_time=0.0) if job.get("audio_path") else None
            mask_tensor = (
                _load_mask_video(job["mask_mp4"], height // 2, width // 2, num_frames)
                if job.get("mask_mp4")
                else None
            )
            self.run_av_pipeline(
                video_context=video_ctx,
                audio_context=audio_ctx,
                seed=seed,
                width=width,
                height=height,
                num_frames=num_frames,
                fps=fps,
                stage1_images=[],
                stage2_images=[],
                tier=tier,
                audio_input=audio_input,
                conv_vae=(tier == "draft"),
                single_stage=(tier == "draft"),
                lora_key=edit_kind,
                video_conditioning=[(job["norm_src"], float(job.get("conditioning_strength", 1.0)))],
                conditioning_attention_strength=float(job.get("conditioning_strength", 1.0)),
                conditioning_attention_mask=mask_tensor,
                out_path=out_path,
            )

        if self.is_driver:
            yield {
                "type": "done",
                "render_ms": int((time.monotonic() - t0) * 1000),
                "out_path": str(out_path),
                "width": width,
                "height": height,
                "frames": num_frames,
                "seed": seed,
            }

    def execute_upscale_job(self, job: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Real zero-hallucination deterministic pixel-space neural super-resolution (1080p / 4K).
        Strictly preserves 100% of original faces, expressions, hands, motion, and audio."""
        self.check_cancelled()
        t0 = time.monotonic()
        is_4k = job["target"] == "4k"
        width, height = (3840, 2160) if is_4k else (1920, 1080)
        fps = float(job["fps"])
        seed = int(job["seed"])
        out_path = Path(job["out_path"])
        src_path = Path(job["src_path"])

        if not self.is_driver:
            return

        total_frames = self._sr_upscaler.upscale_video(
            src_path=src_path,
            out_path=out_path,
            target_width=width,
            target_height=height,
            fps=fps,
            check_cancelled=self.check_cancelled,
        )
        yield {
            "type": "done",
            "render_ms": int((time.monotonic() - t0) * 1000),
            "out_path": str(out_path),
            "width": width,
            "height": height,
            "frames": total_frames,
            "seed": seed,
        }


class LtxSpRunner(MGPURunner):
    """Multi-GPU Sequence-Parallel Blackwell runner spawned by `MGPUController` (1 rank per GPU)."""

    _core: _LtxWorkerCore

    @torch.inference_mode()
    def setup(
        self,
        *,
        models_dir: str,
        dev_path: str,
        distilled_path: str,
        distilled_nvfp4_path: str,
        diff_vae_path: str,
        conv_vae_path: str,
        audio_vae_path: str,
        spatial_upsampler_path: str,
        duration_head_path: str,
        lora_paths: dict[str, str],
        msr_visual_path: str,
        msr_raw_path: str,
        precision: str,
        compile_backend: str,
        use_cudagraph: bool,
        diffvae_mode: str,
        cancel_flag_path: str,
        neg_embeds_b64: str | None,
        vae_queue: Any,
    ) -> None:
        self._core = _LtxWorkerCore(
            device=get_device(),
            models_dir=models_dir,
            dev_path=dev_path,
            distilled_path=distilled_path,
            distilled_nvfp4_path=distilled_nvfp4_path,
            diff_vae_path=diff_vae_path,
            conv_vae_path=conv_vae_path,
            audio_vae_path=audio_vae_path,
            spatial_upsampler_path=spatial_upsampler_path,
            duration_head_path=duration_head_path,
            lora_paths=lora_paths,
            msr_visual_path=msr_visual_path,
            msr_raw_path=msr_raw_path,
            precision=precision,
            compile_backend=compile_backend,
            use_cudagraph=use_cudagraph,
            diffvae_mode=diffvae_mode,
            cancel_flag_path=cancel_flag_path,
            neg_embeds_b64=neg_embeds_b64,
            transformer_group=self.groups.transformer_group,
            vae_group=self.groups.vae_group,
            vae_queue=vae_queue,
        )

    @torch.inference_mode()
    def __call__(self, *, kind: str, job: dict[str, Any]) -> Iterator[dict[str, Any] | None]:
        if kind == "stanza":
            gen = self._core.execute_stanza_job(job)
        elif kind == "edit":
            gen = self._core.execute_edit_job(job)
        elif kind == "upscale":
            gen = self._core.execute_upscale_job(job)
        else:
            raise RunnerError(f"Unknown job kind: {kind}")

        yielded = False
        for item in gen:
            yielded = True
            yield item
        if not yielded:
            yield None


class SingleGpuRunner:
    """Single-GPU resident Blackwell runner using the exact same `_LtxWorkerCore` as `LtxSpRunner`."""

    def __init__(self, **setup_kwargs: Any) -> None:
        setup_kwargs.pop("vae_queue", None)
        self._core = _LtxWorkerCore(device=get_device(), **setup_kwargs)

    def stream(
        self,
        *,
        kind: str,
        job: dict[str, Any],
        shot_gpu_guard: Callable[[], Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        if kind == "stanza":
            return self._core.execute_stanza_job(job, shot_gpu_guard=shot_gpu_guard)
        if kind == "edit":
            return self._core.execute_edit_job(job)
        if kind == "upscale":
            return self._core.execute_upscale_job(job)
        raise ValueError(f"Unknown job kind: {kind}")
