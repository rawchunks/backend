from __future__ import annotations

import os
from pathlib import Path

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/tmp/ltx-2.5"))
GCS_BUCKET = os.environ.get("GCS_BUCKET", "rawchunks-ltx-rapid-b").strip()
GCS_PREFIX = os.environ.get("GCS_PREFIX", "ltx-2.5").strip().strip("/")
GCS_TRANSPORT = os.environ.get("GCS_TRANSPORT", "grpc").strip().lower()
GCS_WORKERS = max(4, min(64, int(os.environ.get("GCS_WORKERS", "32"))))
GCS_CHUNK_BYTES = max(8, int(os.environ.get("GCS_CHUNK_MB", "32"))) * 1024 * 1024

API_KEY = os.environ.get("ACESTEP_API_KEY", "").strip()
WORKER_ROLE = os.environ.get("WORKER_ROLE", "all").strip().lower()  # "all" | "render"
LTX_PRECISION = os.environ.get("LTX_PRECISION", "nvfp4").strip().lower()  # "nvfp4" | "fp8" | "bf16"
COMPILE_BACKEND = os.environ.get("LTX_COMPILE_BACKEND", "ltx_kernels_inductor").strip()
USE_CUDAGRAPH = os.environ.get("LTX_CUDAGRAPH", "1").strip().lower() not in {"0", "false", "no"}
DIFFVAE_MODE_RAW = os.environ.get("LTX_DIFFVAE_MODE", "combined_compile").strip().lower()
DEFAULT_SAMPLER = os.environ.get("LTX_DEFAULT_SAMPLER", "euler_ancestral").strip().lower()
ENCODE_MICRO_BATCH = max(1, min(16, int(os.environ.get("LTX_ENCODE_MICRO_BATCH", "8"))))

ANCHOR_INTERNAL_URL = os.environ.get("ANCHOR_INTERNAL_URL", "http://video-anchor-internal:8080").strip().rstrip("/")
BURST_HEADLESS_HOST = os.environ.get("BURST_HEADLESS_HOST", "").strip()
KLEIN_BURST_HEADLESS_HOST = os.environ.get("KLEIN_BURST_HEADLESS_HOST", "").strip() or BURST_HEADLESS_HOST
BURST_PORT = int(os.environ.get("BURST_PORT", "8080"))
BURST_DEPLOYMENT = os.environ.get("BURST_DEPLOYMENT", "").strip()
BURST_NAMESPACE = os.environ.get("BURST_NAMESPACE", "video").strip()
BURST_COOLDOWN_SEC = max(30.0, float(os.environ.get("BURST_COOLDOWN_SEC", "180")))
MIN_BURST_REPLICAS = max(0, int(os.environ.get("MIN_BURST_REPLICAS", "2")))
MAX_BURST_REPLICAS = max(MIN_BURST_REPLICAS, int(os.environ.get("MAX_BURST_REPLICAS", "6")))

KLEIN_ENABLED = os.environ.get("KLEIN_ENABLED", "false").strip().lower() in {"1", "true", "yes"}
KLEIN_GCS_PREFIX = os.environ.get("KLEIN_GCS_PREFIX", "flux-3-image-klein").strip().strip("/")
KLEIN_MODELS_DIR = Path(os.environ.get("KLEIN_MODELS_DIR", str(MODELS_DIR / "flux-3-image-klein")))
KLEIN_COMPILE = os.environ.get("KLEIN_COMPILE", "1").strip().lower() not in {"0", "false", "no"}
KLEIN_CORE_FILES: tuple[str, ...] = ("model.safetensors", "config.json", "ae.safetensors")
KLEIN_TE_PREFIX = "text_encoder"
KLEIN_TE_SKIP = {"LICENSE", "README.md", "NOTICE.md", ".gitattributes"}

MEGACACHE_UPLOAD = os.environ.get("LTX_MEGACACHE_UPLOAD", "1").strip().lower() not in {"0", "false", "no"}
MEGACACHE_PATH = os.environ.get("LTX_MEGACACHE_PATH", "").strip()
EXPORT_MEGACACHE_PATH = os.environ.get("LTX_EXPORT_MEGACACHE_PATH", "").strip()
_DEFAULT_MEGACACHE_REL = "cache/ltx_sm120_klein_megacache.bin" if KLEIN_ENABLED else "cache/ltx_sm120_megacache.bin"
_DEFAULT_MEGACACHE_LOCAL = (
    "/tmp/ltx-2.5-cache/ltx_sm120_klein_megacache.bin"
    if KLEIN_ENABLED
    else "/tmp/ltx-2.5-cache/ltx_sm120_megacache.bin"
)
MEGACACHE_REL = os.environ.get("LTX_MEGACACHE_REL", _DEFAULT_MEGACACHE_REL).strip()
MEGACACHE_LOCAL_PATH = Path(os.environ.get("LTX_MEGACACHE_PATH", _DEFAULT_MEGACACHE_LOCAL))

ALLOWED_FPS = {24.0, 25.0, 48.0, 50.0}
CANCEL_FLAG_PATH = "/dev/shm/ltx_cancel_flag"
MAX_INPUT_BYTES = 256 * 1024 * 1024

GPU_PRIO_ENCODE = 0
GPU_PRIO_IMAGE = 1
GPU_PRIO_VIDEO = 2
GPU_VIDEO_AGING_SEC = max(1.0, float(os.environ.get("LTX_GPU_VIDEO_AGING_SEC", "8.0")))

MSR_REF_FRAMES_STAGE1 = max(1, int(os.environ.get("LTX_MSR_REF_FRAMES_S1", "1")))
MSR_REF_FRAMES_STAGE2 = 1
MSR_SLOT_PREFIX = "diffusion_model.reference_slot_embedding."
MSR_REQUIRED_SLOT_KEYS = ("frequencies", "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias")
MSR_CACHE_MAX_ITEMS = 64

DISTILLED_LORA_S1_HQ = 0.30
DISTILLED_LORA_S1_DRAFT = 0.40
DISTILLED_LORA_S2 = 0.50

SR_WEIGHTS_MAIN = Path(os.environ.get("SR_WEIGHTS_MAIN", "/app/weights/realesr-general-x4v3.pth"))
SR_WEIGHTS_WDN = Path(os.environ.get("SR_WEIGHTS_WDN", "/app/weights/realesr-general-wdn-x4v3.pth"))

WARMUP_FRAMES_RAW = os.environ.get("LTX_WARMUP_FRAMES", "49,81,105,113,129,137,153").strip()
WARMUP_ASPECTS_RAW = os.environ.get("LTX_WARMUP_ASPECTS", "16:9").strip()
WARMUP_REFS = max(1, min(4, int(os.environ.get("LTX_WARMUP_REFS", "2"))))
CUDAGRAPH_WARMUP_SHAPES_RAW = os.environ.get("LTX_CUDAGRAPH_WARMUP_SHAPES", "137:1,129:2,113:2").strip()
SP_MAX_TOKENS = 131072
CUDAGRAPH_MAX_VIDEO_TOKENS = max(16384, int(os.environ.get("LTX_CUDAGRAPH_MAX_VIDEO_TOKENS", "49152")))
CUDAGRAPH_MAX_AUDIO_TOKENS = max(512, int(os.environ.get("LTX_CUDAGRAPH_MAX_AUDIO_TOKENS", "1024")))
CUDAGRAPH_TRIM_FREE_BYTES = max(0, int(os.environ.get("LTX_CUDAGRAPH_TRIM_FREE_BYTES", str(52_000_000_000))))
CUDAGRAPH_PRECAPTURE_MIN_FREE_BYTES = max(
    CUDAGRAPH_TRIM_FREE_BYTES,
    int(os.environ.get("LTX_CUDAGRAPH_PRECAPTURE_MIN_FREE_BYTES", str(53_350_000_000))),
)
DRIVER_RANK = 0

VIDEO_DIM_STEP = 64
VIDEO_MIN_DIM = 64
VIDEO_SPATIAL_SCALE = 32
VIDEO_TEMPORAL_SCALE = 8

TIER_DIMENSIONS: dict[str, tuple[int, int]] = {
    "draft": (1024, 576),
    "standard": (1280, 704),
    "hd": (1920, 1088),
    "cinema": (1920, 1088),
}

ASPECT_DIMENSIONS: dict[str, dict[str, tuple[int, int]]] = {
    "16:9": TIER_DIMENSIONS,
    "9:16": {
        "draft": (576, 1024),
        "standard": (704, 1280),
        "hd": (1088, 1920),
        "cinema": (1088, 1920),
    },
    "1:1": {
        "draft": (768, 768),
        "standard": (896, 896),
        "hd": (1024, 1024),
        "cinema": (1024, 1024),
    },
    "4:5": {
        "draft": (640, 832),
        "standard": (768, 960),
        "hd": (896, 1152),
        "cinema": (896, 1152),
    },
}


def parse_warmup_aspects(raw: str | None = None) -> tuple[str, ...]:
    source = WARMUP_ASPECTS_RAW if raw is None else raw.strip()
    parsed: list[str] = []
    for tok in source.split(","):
        aspect = tok.strip()
        if aspect in ASPECT_DIMENSIONS and aspect not in parsed:
            parsed.append(aspect)
    return tuple(parsed) if parsed else ("16:9",)


def parse_cudagraph_warmup_shapes(raw: str | None = None) -> tuple[tuple[int, int], ...]:
    source = CUDAGRAPH_WARMUP_SHAPES_RAW if raw is None else raw.strip()
    if not source:
        return ()
    parsed: list[tuple[int, int]] = []
    for tok in source.split(","):
        item = tok.strip()
        if ":" not in item:
            continue
        f_str, r_str = item.split(":", 1)
        f_str = f_str.strip()
        r_str = r_str.strip()
        if not (f_str.isdigit() and r_str.isdigit()):
            continue
        wf = ((max(49, min(361, int(f_str))) - 1) // VIDEO_TEMPORAL_SCALE) * VIDEO_TEMPORAL_SCALE + 1
        n_refs = max(0, min(4, int(r_str)))
        pair = (wf, n_refs)
        if pair not in parsed:
            parsed.append(pair)
    return tuple(parsed)


def video_token_count(width: int, height: int, num_frames: int) -> int:
    snapped = ((max(1, int(num_frames)) - 1) // VIDEO_TEMPORAL_SCALE) * VIDEO_TEMPORAL_SCALE + 1
    t_lat = (snapped - 1) // VIDEO_TEMPORAL_SCALE + 1
    return t_lat * (int(width) // VIDEO_SPATIAL_SCALE) * (int(height) // VIDEO_SPATIAL_SCALE)


def resolve_dimensions(
    tier: str,
    *,
    aspect: str | None = None,
    width: int | None = None,
    height: int | None = None,
    num_frames: int = 121,
) -> tuple[int, int]:
    if width is None and height is None:
        if aspect is None:
            if tier not in TIER_DIMENSIONS:
                raise ValueError(f"Unknown tier {tier!r}")
            return TIER_DIMENSIONS[tier]
        aspect_table = ASPECT_DIMENSIONS.get(aspect)
        if aspect_table is None:
            raise ValueError(f"Unsupported aspect {aspect!r}; expected one of {tuple(ASPECT_DIMENSIONS)}")
        if tier not in aspect_table:
            raise ValueError(f"Unknown tier {tier!r}")
        return aspect_table[tier]

    if width is None or height is None:
        raise ValueError("width and height must both be specified together")
    if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int):
        raise ValueError(f"width and height must be integers, got {width!r}x{height!r}")
    if width < VIDEO_MIN_DIM or height < VIDEO_MIN_DIM:
        raise ValueError(f"width and height must be >= {VIDEO_MIN_DIM}, got {width}x{height}")
    if width % VIDEO_DIM_STEP != 0 or height % VIDEO_DIM_STEP != 0:
        raise ValueError(f"width and height must be multiples of {VIDEO_DIM_STEP}, got {width}x{height}")
    tokens = video_token_count(width, height, num_frames)
    if tokens > CUDAGRAPH_MAX_VIDEO_TOKENS:
        raise ValueError(
            f"Requested {width}x{height} @ {num_frames}f requires {tokens} video tokens, "
            f"exceeding CUDAGRAPH_MAX_VIDEO_TOKENS={CUDAGRAPH_MAX_VIDEO_TOKENS}"
        )
    return width, height

REL_TRANSFORMER_DEV = "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors"
REL_TRANSFORMER_DISTILLED = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
REL_TRANSFORMER_DISTILLED_NVFP4 = "diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors"
REL_TEXT_ENCODER = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
REL_DIFF_VAE = "vae/ltx-2.5-video-vae-bf16.safetensors"
REL_CONV_VAE = "vae/ltx-2.5-video-vae-conv-bf16.safetensors"
REL_AUDIO_VAE = "vae/ltx-2.5-audio-vae-bf16.safetensors"
REL_SPATIAL_UPSAMPLER = "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
REL_DURATION_HEAD = "model_patches/ltx-2.5-duration-head-bf16.safetensors"

LORA_RELS: dict[str, str] = {
    "distilled": "loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
    "msr": "loras/ltx-2.5-licon-msr-v2.safetensors",
    "refine": "loras/ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors",
    "clean_plate": "loras/ltx-2.5-22b-ic-lora-clean-plate-1.0.safetensors",
    "day_to_night": "loras/ltx-2.5-22b-ic-lora-day-to-night-0.9.safetensors",
    "layout": "loras/ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors",
    "alpha": "loras/ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors",
    "ingredients": "loras/ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors",
}

DEV_TRANSFORMER_PATH = MODELS_DIR / REL_TRANSFORMER_DEV
DISTILLED_TRANSFORMER_PATH = MODELS_DIR / REL_TRANSFORMER_DISTILLED
DISTILLED_NVFP4_PATH = MODELS_DIR / REL_TRANSFORMER_DISTILLED_NVFP4
TEXT_ENCODER_PATH = MODELS_DIR / REL_TEXT_ENCODER
DIFF_VAE_PATH = MODELS_DIR / REL_DIFF_VAE
CONV_VAE_PATH = MODELS_DIR / REL_CONV_VAE
AUDIO_VAE_PATH = MODELS_DIR / REL_AUDIO_VAE
SPATIAL_UPSAMPLER_PATH = MODELS_DIR / REL_SPATIAL_UPSAMPLER
DURATION_HEAD_PATH = MODELS_DIR / REL_DURATION_HEAD
LORAS: dict[str, Path] = {k: MODELS_DIR / rel for k, rel in LORA_RELS.items()}
MSR_VISUAL_PATH = Path("/tmp/ltx-2.5-cache/ltx-2.5-licon-msr-v2-visual.safetensors")
