"""Lean per-phase model loading for ACE-Step adapter training."""

from __future__ import annotations

import gc
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def _is_flash_attention_available(device: str) -> bool:
    """Use Flash Attention on Ampere/Hopper (8.x-9.x); use PyTorch SDPA on Blackwell (>=12.0)."""
    if not device.startswith("cuda"):
        return False
    try:
        dev_idx = int(device.split(":")[1]) if ":" in device else 0
        props = torch.cuda.get_device_properties(dev_idx)
        if props.major < 8 or props.major >= 12:
            logger.info(
                "[INFO] Flash Attention skipped: GPU compute capability %d.%d uses SDPA",
                props.major,
                props.minor,
            )
            return False
    except Exception:
        return False
    try:
        import flash_attn  # noqa: F401
        return True
    except ImportError:
        return False


_VARIANT_DIR = {
    "turbo": "acestep-v15-turbo",
    "base": "acestep-v15-base",
    "sft": "acestep-v15-sft",
    "xl_turbo": "acestep-v15-xl-turbo",
    "xl_base": "acestep-v15-xl-base",
    "xl_sft": "acestep-v15-xl-sft",
}


def _resolve_model_dir(checkpoint_dir: str | Path, variant: str) -> Path:
    subdir = _VARIANT_DIR.get(variant)
    if subdir is not None:
        p = Path(checkpoint_dir) / subdir
        if p.is_dir():
            return p
    p = Path(checkpoint_dir) / variant
    if p.is_dir():
        return p
    raise FileNotFoundError(
        f"Model directory not found: tried {_VARIANT_DIR.get(variant, variant)!r} "
        f"and {variant!r} under {checkpoint_dir}"
    )


def _resolve_dtype(precision: str, device_type: str = "cuda") -> torch.dtype:
    mapping = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    return mapping.get(precision, torch.bfloat16 if device_type == "cuda" else torch.float32)


def load_decoder_for_training(
    checkpoint_dir: str | Path,
    variant: str = "xl_sft",
    device: str = "cpu",
    precision: str = "bf16",
) -> Any:
    """Load AceStepConditionGenerationModel with all params frozen for adapter injection."""
    from transformers import AutoModel

    model_dir = _resolve_model_dir(checkpoint_dir, variant)
    dtype = _resolve_dtype(precision)

    attn_candidates = []
    if _is_flash_attention_available(device):
        attn_candidates.append("flash_attention_2")
    attn_candidates.extend(["sdpa", "eager"])

    model = None
    last_err: Optional[Exception] = None
    for attn_impl in attn_candidates:
        try:
            model = AutoModel.from_pretrained(
                str(model_dir),
                trust_remote_code=True,
                attn_implementation=attn_impl,
                dtype=dtype,
            )
            logger.info("[OK] Model loaded from %s with attn_implementation=%s", model_dir, attn_impl)
            break
        except Exception as exc:
            last_err = exc
            logger.warning("[WARN] Failed loading %s with attn_implementation=%s: %s", model_dir, attn_impl, exc)

    if model is None:
        raise RuntimeError(f"Failed to load model from {model_dir}: {last_err}") from last_err

    for param in model.parameters():
        param.requires_grad = False

    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model


def load_encoder_for_preprocessing(
    checkpoint_dir: str | Path,
    variant: str = "xl_sft",
    device: str = "cpu",
    precision: str = "bf16",
) -> Any:
    """Discard the decoder on CPU before moving exact condition encoders to GPU."""
    model = load_decoder_for_training(checkpoint_dir, variant, "cpu", precision)
    if not hasattr(model, "decoder"):
        raise RuntimeError("Exact checkpoint has no decoder to isolate from preprocessing")
    model.decoder = None
    gc.collect()
    model = model.to(device=device, dtype=_resolve_dtype(precision))
    model.eval()
    return model


def resolve_vae_checkpoint_path(
    checkpoint_dir: str | Path,
    vae_checkpoint: Optional[str] = None,
) -> Path:
    """Resolve VAE checkpoint directory honoring explicit override or ACESTEP_VAE_CHECKPOINT (e.g. scragvae)."""
    raw = (
        vae_checkpoint
        if vae_checkpoint is not None
        else (os.getenv("ACESTEP_VAE_CHECKPOINT") or "")
    ).strip()
    if not raw or raw.lower() == "official":
        return Path(checkpoint_dir) / "vae"
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    return Path(checkpoint_dir) / raw


def load_vae(
    checkpoint_dir: str | Path,
    device: str = "cpu",
    precision: str = "bf16",
    vae_checkpoint: Optional[str] = None,
) -> Any:
    from diffusers.models import AutoencoderOobleck

    vae_path = resolve_vae_checkpoint_path(checkpoint_dir, vae_checkpoint=vae_checkpoint)
    if not vae_path.is_dir():
        raise FileNotFoundError(f"VAE directory not found: {vae_path}")
    vae = AutoencoderOobleck.from_pretrained(str(vae_path))
    vae = vae.to(device=device, dtype=_resolve_dtype(precision))
    vae.eval()
    return vae


def load_text_encoder(
    checkpoint_dir: str | Path,
    device: str = "cpu",
    precision: str = "bf16",
) -> Tuple[Any, Any]:
    from transformers import AutoModel, AutoTokenizer

    text_path = Path(checkpoint_dir) / "Qwen3-Embedding-0.6B"
    if not text_path.is_dir():
        raise FileNotFoundError(f"Text encoder directory not found: {text_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(text_path))
    text_enc = AutoModel.from_pretrained(str(text_path))
    text_enc = text_enc.to(device=device, dtype=_resolve_dtype(precision))
    text_enc.eval()
    return tokenizer, text_enc


def load_silence_latent(
    checkpoint_dir: str | Path,
    device: str = "cpu",
    precision: str = "bf16",
    variant: str = "xl_sft",
) -> torch.Tensor:
    model_dir = _resolve_model_dir(checkpoint_dir, variant)
    sl_path = model_dir / "silence_latent.pt"
    if not sl_path.is_file():
        raise FileNotFoundError(f"silence_latent.pt not found in {model_dir}")
    tensor = torch.load(str(sl_path), map_location="cpu", weights_only=True)
    if tensor.dim() == 3 and tensor.shape[1] == 64 and tensor.shape[2] != 64:
        tensor = tensor.transpose(1, 2).contiguous()
    return tensor.to(device=device, dtype=_resolve_dtype(precision))


def unload_models(*models: Any) -> None:
    for item in models:
        if item is None:
            continue
        if isinstance(item, dict):
            for v in item.values():
                if hasattr(v, "to") and hasattr(v, "parameters"):
                    try:
                        v.to("cpu")
                    except Exception:
                        pass
            item.clear()
        elif hasattr(item, "to") and hasattr(item, "parameters"):
            try:
                item.to("cpu")
            except Exception:
                pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
