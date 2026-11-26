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
INPAINT_STAGE_2_SIGMAS = (0.725, 0.4219, 0.0)
DISTILLED_LORA_S1_HQ = 0.30
DISTILLED_LORA_S1_DRAFT = 0.40
DISTILLED_LORA_S2 = 0.50
SR_WEIGHTS_MAIN = Path(os.environ.get("SR_WEIGHTS_MAIN", "/app/weights/realesr-general-x4v3.pth"))
SR_WEIGHTS_WDN = Path(os.environ.get("SR_WEIGHTS_WDN", "/app/weights/realesr-general-wdn-x4v3.pth"))
DEFAULT_SAMPLER = os.environ.get("LTX_DEFAULT_SAMPLER", "euler_ancestral").strip().lower()
LTX_PRECISION = os.environ.get("LTX_PRECISION", "nvfp4").strip().lower()
MEGACACHE_PATH = os.environ.get("LTX_MEGACACHE_PATH", "").strip()
EXPORT_MEGACACHE_PATH = os.environ.get("LTX_EXPORT_MEGACACHE_PATH", "").strip()
SP_MAX_TOKENS = 131072
CUDAGRAPH_MAX_VIDEO_TOKENS = max(16384, int(os.environ.get("LTX_CUDAGRAPH_MAX_VIDEO_TOKENS", "49152")))
CUDAGRAPH_MAX_AUDIO_TOKENS = max(512, int(os.environ.get("LTX_CUDAGRAPH_MAX_AUDIO_TOKENS", "1024")))
MSR_CACHE_MAX_ITEMS = 64
DRIVER_RANK = 0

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


def decode_embeds_b64(
    payload_b64: str, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    raw = zlib.decompress(base64.b64decode(payload_b64))
    tensors = safetensors_load(raw)
    return (
        tensors["video_encoding"].to(device=device, dtype=dtype),
        tensors["audio_encoding"].to(device=device, dtype=dtype),
    )
