"""HSVC v4.1 vocal swapper (MIT SwiftF0 + LRU warm RAM cache + Rust dsp remix + AudioSeal LAST).

Runs strictly on its own lock & CUDA stream inside Cloud Run `acestep` without
touching core ACE-Step DiT slots. Supports both trained per-voice checkpoints
(`/v1/voice/swap`) and Phase 2B zero-shot `HSVCReferenceEncoder` (`/v1/voice/instant`)
wired cleanly via `HSVC_BASE_GCS` and `HSVC_REF_ENC_GCS`.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import sys
from threading import RLock
import time
from typing import Any, Iterator, Literal, Optional, Union
import urllib.parse

from fastapi import Depends, Header, HTTPException, Request
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import torch
import torch.nn.functional as F

from acestep.audio_utils import resample_audio

from acestep.api.adapters import _R2_HOST_BUCKETS
from acestep.api.gpu import _cancellable_lock, run_gpu
from acestep.api.http.cancel import (
    JobCancelledError,
    cancel_context,
    check_active_job_cancelled,
    clear_cancelled,
    is_cancelled,
)
from acestep.api.http.clean import (
    SWIFTF0_FMIN,
    compute_f0_stats,
    default_swiftf0_model_path,
    extract_swiftf0_100hz,
    get_swiftf0_pool,
)
from acestep.api.http import separate as separate_http
from acestep.api.http.separate import _load_stereo_tensor, _local_source, _write_stem_audio
from acestep.api.http.watermark import is_watermark_enabled, watermark_batch, watermark_waveform
from acestep.api.jobs.durable import QueueFull
from acestep.api.media import audio_cache_enabled, cache_audio_files, fetch_cached_url
from acestep.api.net import DownloadError, download_url, public_url
from acestep.api.worker_runtime import run_job_http_wait

MAX_MODEL_BYTES = 256 * 1024 * 1024
DEFAULT_LRU_MODELS = 16
DEFAULT_HSVC_BASE_GCS = "gs://rawchunks-acestep-us-central1/hsvc-clean/checkpoints/latest/"
DEFAULT_HSVC_REF_ENC_GCS = "gs://rawchunks-acestep-us-central1/hsvc-clean/ref_enc/latest/ref_enc.pth"
SPEECH_IQR_THRESHOLD_ST = 4.0
SPEECH_SINGING_OFFSET_ST = 4.5
VIBE_SVC_FMAX_HZ = 2000.0
VIBE_SVC_MIN_RATE_HZ = 3.5
VIBE_SVC_MAX_RATE_HZ = 8.5
VIBE_SVC_DEFAULT_RATE_HZ = 5.5


def _gaussian_smooth_1d(values: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-phase edge-replicated Gaussian smoother separating slow melody (<3 Hz) from vibrato."""
    x = np.asarray(values, dtype=np.float64)
    if x.size <= 2 or sigma <= 0.1:
        return x.copy()
    radius = max(1, int(math.ceil(3.0 * sigma)))
    grid = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= float(np.sum(kernel))
    padded = np.pad(x, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def correct_vocal_fry_f0(
    f0_100hz: np.ndarray,
    *,
    frame_rate_hz: float = 100.0,
    max_dip_sec: float = 0.85,
) -> np.ndarray:
    """VibE-SVC2 (arXiv:2606.17126) subharmonic vocal-fry & octave-jump F0 contour repair.

    Repairs downward subharmonic octave/sub-third dips (f0/2, f0/3) and isolated upward octave
    doublings (2*f0) within contiguous voiced regions while leaving legitimate melodic intervals
    and unvoiced frames (0.0) untouched.
    """
    arr = np.asarray(f0_100hz, dtype=np.float64).copy()
    n = int(arr.size)
    if n < 3:
        return arr.astype(np.float32)

    voiced = np.isfinite(arr) & (arr >= SWIFTF0_FMIN)
    if not bool(np.any(voiced)):
        return np.where(voiced, arr, 0.0).astype(np.float32)

    max_dip_frames = max(2, int(round(max_dip_sec * frame_rate_hz)))

    # Process each contiguous voiced phrase independently so cross-silence rests never mix anchors.
    idx = 0
    while idx < n:
        if not voiced[idx]:
            idx += 1
            continue
        seg_end = idx
        while seg_end < n and voiced[seg_end]:
            seg_end += 1
        seg = arr[idx:seg_end].copy()
        seg_len = seg.size
        if seg_len >= 5:
            # Estimate phrase register from upper-quartile voiced frames (robust against <35% fry frames).
            phrase_anchor = float(np.percentile(seg, 70.0))
            log_seg = np.log2(np.maximum(seg, 1.0))

            # Pass 1: repair bounded interior subharmonic drops (f/2, f/3) and octave doublings (2*f).
            i = 1
            while i < seg_len - 1:
                prev_hz = seg[i - 1]
                cur_hz = seg[i]
                ratio_down = prev_hz / max(cur_hz, 1e-6)
                factor: Optional[float] = None
                for cand in (2.0, 3.0):
                    if abs(1200.0 * math.log2(max(ratio_down / cand, 1e-6))) <= 140.0:
                        factor = cand
                        break
                if factor is None:
                    ratio_up = cur_hz / max(prev_hz, 1e-6)
                    if abs(1200.0 * math.log2(max(ratio_up / 2.0, 1e-6))) <= 140.0:
                        factor = 0.5
                if factor is None:
                    i += 1
                    continue

                j = i
                while j < seg_len and (j - i) < max_dip_frames:
                    ref_prev = seg[i - 1] if j == i else seg[j - 1] * factor
                    if abs(1200.0 * math.log2(max((seg[j] * factor) / max(ref_prev, 1e-6), 1e-6))) > 150.0:
                        break
                    j += 1
                if j > i and j < seg_len:
                    ret_err = abs(1200.0 * math.log2(max(seg[j] / max(seg[j - 1] * factor, 1e-6), 1e-6)))
                    anc_err = abs(1200.0 * math.log2(max(seg[j] / max(seg[i - 1], 1e-6), 1e-6)))
                    if ret_err <= 140.0 and anc_err <= 180.0:
                        seg[i:j] *= factor
                        i = j + 1
                        continue
                i += 1

            # Pass 2: repair phrase-onset / phrase-tail vocal fry sitting an octave below phrase anchor.
            edge_cap = min(max_dip_frames // 2, seg_len // 3)
            if edge_cap >= 1 and phrase_anchor >= SWIFTF0_FMIN * 1.8:
                k = 0
                while k < edge_cap:
                    ratio = phrase_anchor / max(seg[k], 1e-6)
                    if abs(1200.0 * math.log2(max(ratio / 2.0, 1e-6))) <= 150.0:
                        seg[k] *= 2.0
                        k += 1
                    else:
                        break
                k = seg_len - 1
                while k >= seg_len - edge_cap:
                    ratio = phrase_anchor / max(seg[k], 1e-6)
                    if abs(1200.0 * math.log2(max(ratio / 2.0, 1e-6))) <= 150.0:
                        seg[k] *= 2.0
                        k -= 1
                    else:
                        break
            _ = log_seg
            arr[idx:seg_end] = np.clip(seg, SWIFTF0_FMIN, VIBE_SVC_FMAX_HZ)
        idx = seg_end

    arr[~voiced] = 0.0
    return np.ascontiguousarray(arr, dtype=np.float32)


def _resolve_fry_strength(fry_correction: Optional[float]) -> float:
    """Normalize continuous [0.0, 1.0] vocal-fry repair strength (defaults to 0.0 when omitted)."""
    if fry_correction is None:
        return 0.0
    if isinstance(fry_correction, bool):
        raise TypeError("fry_correction must be a numeric strength in [0.0, 1.0], not bool")
    val = float(fry_correction)
    if not math.isfinite(val):
        return 0.0
    return max(0.0, min(1.0, val))


def apply_vibe_svc_f0_controls(
    f0_100hz: np.ndarray,
    *,
    vibrato_rate: Optional[float] = None,
    vibrato_depth: Optional[float] = None,
    fry_correction: Optional[float] = 0.0,
    frame_rate_hz: float = 100.0,
) -> np.ndarray:
    """Apply VibE-SVC2 (arXiv:2606.17126) vocal-fry repair and independent vibrato rate/extent synthesis.

    Decomposes each voiced contour into a smooth melody contour (< 3 Hz) plus periodic vibrato,
    allowing independent control over ``vibrato_rate`` (Hz) and ``vibrato_depth`` (cents) without
    distorting the underlying sung melody. Supports continuous ``fry_correction`` in ``[0.0, 1.0]``
    (log-Hz/semitone blend; defaults to ``0.0`` = disabled).
    """
    f0 = np.asarray(f0_100hz, dtype=np.float32).reshape(-1).copy()
    fry_strength = _resolve_fry_strength(fry_correction)
    if fry_strength > 0.0:
        repaired = correct_vocal_fry_f0(f0, frame_rate_hz=frame_rate_hz)
        if fry_strength >= 0.999:
            f0 = repaired
        else:
            both_voiced = (f0 > 0.0) & (repaired > 0.0)
            blended = f0.copy()
            if bool(np.any(both_voiced)):
                log_raw = np.log(f0[both_voiced].astype(np.float64))
                log_rep = np.log(repaired[both_voiced].astype(np.float64))
                blended[both_voiced] = np.exp(
                    log_raw * (1.0 - fry_strength) + log_rep * fry_strength
                ).astype(np.float32)
            f0 = blended

    if vibrato_rate is None and vibrato_depth is None:
        return f0

    out = f0.astype(np.float64, copy=True)
    n = int(out.size)
    voiced = np.isfinite(out) & (out >= SWIFTF0_FMIN)
    if not bool(np.any(voiced)):
        return np.zeros(n, dtype=np.float32)

    sigma_frames = float(frame_rate_hz) / (2.0 * math.pi * 2.2)
    fade_in_frames = max(1, int(round(0.12 * frame_rate_hz)))
    fade_out_frames = max(1, int(round(0.08 * frame_rate_hz)))

    idx = 0
    while idx < n:
        if not voiced[idx]:
            idx += 1
            continue
        seg_end = idx
        while seg_end < n and voiced[seg_end]:
            seg_end += 1
        seg = out[idx:seg_end]
        seg_len = int(seg.size)
        if seg_len >= 8:
            cents = 1200.0 * np.log2(np.maximum(seg, SWIFTF0_FMIN))
            melody_base = _gaussian_smooth_1d(cents, sigma_frames)
            src_vib = cents - melody_base

            # Estimate source vibrato rate & extent if only one of (rate, depth) is specified.
            if vibrato_depth is not None:
                target_depth = max(0.0, float(vibrato_depth))
            else:
                target_depth = float(math.sqrt(2.0) * np.std(src_vib))

            if vibrato_rate is not None and float(vibrato_rate) > 0.0:
                target_rate = float(vibrato_rate)
            else:
                spec = np.abs(np.fft.rfft(src_vib * np.hanning(seg_len)))
                freqs = np.fft.rfftfreq(seg_len, d=1.0 / float(frame_rate_hz))
                vib_band = (freqs >= VIBE_SVC_MIN_RATE_HZ) & (freqs <= VIBE_SVC_MAX_RATE_HZ)
                if bool(np.any(vib_band)) and float(np.max(spec[vib_band])) > 1e-3:
                    band_freqs = freqs[vib_band]
                    target_rate = float(band_freqs[int(np.argmax(spec[vib_band]))])
                else:
                    target_rate = VIBE_SVC_DEFAULT_RATE_HZ

            if target_depth <= 1e-3:
                cents_new = melody_base
            else:
                env = np.ones(seg_len, dtype=np.float64)
                fi = min(fade_in_frames, seg_len // 3)
                fo = min(fade_out_frames, seg_len // 3)
                if fi > 1:
                    t_in = np.linspace(0.0, 1.0, fi, dtype=np.float64)
                    env[:fi] = 0.5 * (1.0 - np.cos(math.pi * t_in))
                if fo > 1:
                    t_out = np.linspace(0.0, 1.0, fo, dtype=np.float64)
                    env[-fo:] *= 0.5 * (1.0 + np.cos(math.pi * t_out))
                t_sec = np.arange(seg_len, dtype=np.float64) / float(frame_rate_hz)
                vib_mod = target_depth * env * np.sin(2.0 * math.pi * target_rate * t_sec)
                cents_new = melody_base + vib_mod

            out[idx:seg_end] = np.clip(np.power(2.0, cents_new / 1200.0), SWIFTF0_FMIN, VIBE_SVC_FMAX_HZ)
        idx = seg_end

    out[~voiced] = 0.0
    return np.ascontiguousarray(out, dtype=np.float32)

_SWAP_LOCK = RLock()
_SWAP_STREAM_LOCK = RLock()
_SWAPPER_INIT_LOCK = RLock()
_MODEL_DIGEST_LOCKS_GUARD = RLock()
_MODEL_DIGEST_LOCKS: dict[str, list[Any]] = {}
_SWAPPER: Optional["Swapper"] = None
_SWAP_STREAM: Any = None


@contextlib.contextmanager
def _model_digest_lock(digest_key: str) -> Iterator[None]:
    """Per-model-digest refcounted lock serializing R2 download/torch.load without blocking _SWAP_LOCK."""
    with _MODEL_DIGEST_LOCKS_GUARD:
        entry = _MODEL_DIGEST_LOCKS.get(digest_key)
        if entry is None:
            entry = [RLock(), 0]
            _MODEL_DIGEST_LOCKS[digest_key] = entry
        entry[1] += 1
        lock: RLock = entry[0]
    try:
        with _cancellable_lock(lock, poll_sec=0.1):
            yield
    finally:
        with _MODEL_DIGEST_LOCKS_GUARD:
            cur = _MODEL_DIGEST_LOCKS.get(digest_key)
            if cur is entry:
                cur[1] -= 1
                if cur[1] <= 0:
                    _MODEL_DIGEST_LOCKS.pop(digest_key, None)


def _select_preferred_checkpoint(candidates: list[Path], *, exclude_suffix: str = "") -> Optional[Path]:
    """Prefer native `*_fp16.pth` weights when staged alongside FP32 checkpoints."""
    valid = [
        p
        for p in sorted(candidates)
        if p.is_file() and (not exclude_suffix or not p.name.endswith(exclude_suffix))
    ]
    if not valid:
        return None
    fp16_hit = next((p for p in valid if p.name.endswith("_fp16.pth")), None)
    return fp16_hit if fp16_hit is not None else valid[0]


def _resolve_hsvc_amp_dtype(device: str) -> torch.dtype:
    """Resolve Tensor Core autocast dtype for HSVC inference (BF16 on Blackwell/Ampere+, FP16 fallback on CUDA)."""
    if str(device).startswith("cuda") and torch.cuda.is_available():
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def _load_hsvc_module(
    model: Any,
    state_dict: dict[str, Any],
    *,
    device: str,
    strict: bool = True,
) -> Any:
    """Load HSVCGenerator / HSVCReferenceEncoder onto GPU cleanly for CUDA AMP inference.

    Disk checkpoints (`*_fp16.pth`) and CPU RAM `_lru` state dicts stay compact in FP16, while
    active GPU weights (~110 MiB on 96 GB VRAM) stay FP32 so `LinearFIRVocoder` / `LayerNorm` /
    FiLM layers inside `torch.amp.autocast(enabled=False)` never hit Float-vs-Half mismatches,
    and outer Tensor Core layers run natively in BF16/FP16 via `_autocast_for_module` (matching
    `hsvc/vc/train.py:1120` verbatim).
    """
    amp_dtype = _resolve_hsvc_amp_dtype(device)
    if not hasattr(model, "named_buffers"):
        model.load_state_dict(state_dict, strict=strict)
        if hasattr(model, "to"):
            model = model.to(device)
        if hasattr(model, "eval"):
            model = model.eval()
        try:
            setattr(model, "_hsvc_compute_dtype", amp_dtype)
        except Exception:
            pass
        return model

    buf_map = dict(model.named_buffers())
    cast_sd: dict[str, Any] = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            if k in buf_map:
                cast_sd[k] = v.to(dtype=buf_map[k].dtype)
            else:
                cast_sd[k] = v.float()
        else:
            cast_sd[k] = v

    model.load_state_dict(cast_sd, strict=strict)
    model = model.to(device).eval()
    setattr(model, "_hsvc_compute_dtype", amp_dtype)
    return model


def _autocast_for_module(model: Any, device: str):
    dt = getattr(model, "_hsvc_compute_dtype", None) or _resolve_hsvc_amp_dtype(device)
    if (
        dt in (torch.float16, torch.bfloat16)
        and str(device).startswith("cuda")
        and torch.cuda.is_available()
        and hasattr(torch, "amp")
        and hasattr(torch.amp, "autocast")
    ):
        return torch.amp.autocast("cuda", dtype=dt)
    return contextlib.nullcontext()


def _get_swap_stream() -> Any:
    global _SWAP_STREAM
    if (
        torch.cuda.is_available()
        and hasattr(torch.cuda, "Stream")
        and hasattr(torch.cuda, "stream")
    ):
        if _SWAP_STREAM is None:
            with _SWAP_STREAM_LOCK:
                if _SWAP_STREAM is None:
                    _SWAP_STREAM = torch.cuda.Stream()
        return _SWAP_STREAM
    return None


def _wait_current_stream(stream: Any) -> None:
    """Order *stream* strictly after the caller's current CUDA stream (zero cross-stream read races)."""
    if (
        stream is not None
        and hasattr(stream, "wait_stream")
        and hasattr(torch.cuda, "current_stream")
    ):
        stream.wait_stream(torch.cuda.current_stream())


def default_hsvc_cache_dir() -> Path:
    explicit = os.getenv("HSVC_CACHE_DIR", "").strip()
    if explicit:
        return Path(explicit)
    for env_key in ("ACESTEP_CHECKPOINTS_DIR", "CHECKPOINTS_DIR"):
        root = os.getenv(env_key, "").strip()
        if root:
            return Path(root) / "voice" / "hsvc-cache"
    return Path("/checkpoints/voice/hsvc-cache")


def is_hsvc_staged() -> bool:
    """Lock-free zero-allocation check reporting whether clean HSVC base weights are staged/loaded."""
    if _SWAPPER is not None:
        return True
    base_dir = default_voice_root() / "hsvc-base"
    return bool(
        base_dir.is_dir()
        and any(p.is_file() and not p.name.endswith("_d.pth") for p in base_dir.rglob("*.pth"))
    )


def is_oneshot_staged() -> bool:
    """Lock-free zero-allocation check reporting whether clean HSVC base + ref_enc.pth are staged/loaded."""
    swapper = _SWAPPER
    if swapper is not None:
        return bool(swapper.oneshot_ready)
    voice_root = default_voice_root()
    ref_dir = voice_root / "ref_enc"
    base_dir = voice_root / "hsvc-base"
    has_ref = ref_dir.is_dir() and any(p.is_file() for p in ref_dir.rglob("*.pth"))
    has_base = base_dir.is_dir() and any(
        p.is_file() and not p.name.endswith("_d.pth") for p in base_dir.rglob("*.pth")
    )
    return bool(has_ref and has_base)


def default_voice_root() -> Path:
    for env_key in ("ACESTEP_CHECKPOINTS_DIR", "CHECKPOINTS_DIR"):
        root = os.getenv(env_key, "").strip()
        if root:
            return Path(root) / "voice"
    return Path("/checkpoints/voice")


def _model_disk_cache_dir() -> Path:
    base = Path(os.getenv("ACESTEP_TMPDIR", "/tmp/acestep")) / "hsvc_models"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_sha256_hex(value: Optional[str]) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _trusted_r2_hosts() -> set[str]:
    """Return canonical trusted Cloudflare R2 / Rawchunks CDN hosts for voice model & FAISS assets."""
    hosts = {h.lower().rstrip(".") for h in _R2_HOST_BUCKETS.keys()}
    hosts.add("cdn.rawchunks.space")
    acct = (os.getenv("CF_ACCOUNT_ID") or "").strip().lower()
    if len(acct) == 32 and all(ch in "0123456789abcdef" for ch in acct):
        hosts.add(f"{acct}.r2.cloudflarestorage.com")
    return hosts


def validate_r2_asset_url(asset_url: str) -> tuple[urllib.parse.SplitResult, list[str]]:
    """Enforce HTTPS + trusted R2/CDN host allowlist + public DNS resolution (blocks SSRF)."""
    parsed = urllib.parse.urlsplit(asset_url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise DownloadError(400, "Voice artifact URL must use HTTPS without embedded credentials")
    host = parsed.hostname.lower().rstrip(".")
    if host not in _trusted_r2_hosts():
        raise DownloadError(403, f"Voice artifact host '{host}' is not in the trusted R2/CDN allowlist")
    return public_url(asset_url)


def _verify_local_sha256_manifest(artifact_path: Path) -> str:
    """Verify a locally staged checkpoint against its required sibling `sha256.json` manifest."""
    manifest_path = artifact_path.parent / "sha256.json"
    if not manifest_path.is_file():
        raise ValueError(
            f"Required sha256.json digest manifest missing for {artifact_path.name} in {artifact_path.parent}"
        )
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed sha256.json manifest at {manifest_path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"Invalid sha256.json manifest format at {manifest_path}")
    files_map = doc.get("files")
    if isinstance(files_map, dict) and artifact_path.name in files_map:
        entry = files_map[artifact_path.name]
    else:
        entry = doc.get(artifact_path.name)
    raw_expected = entry.get("sha256") if isinstance(entry, dict) else entry
    expected = raw_expected.strip().lower() if isinstance(raw_expected, str) else None
    if not _is_valid_sha256_hex(expected):
        raise ValueError(
            f"Valid 64-hex SHA-256 digest missing for {artifact_path.name} in {manifest_path}"
        )
    actual = _sha256_file(artifact_path).lower()
    if not hmac.compare_digest(actual, expected):
        raise ValueError(
            f"SHA-256 digest mismatch for {artifact_path.name}: expected {expected}, got {actual}"
        )
    return actual


def _safe_load_hsvc_package(local_pth: Path) -> dict[str, Any]:
    """Load a SHA-256-verified HSVC checkpoint safely without untrusted pickle execution."""
    if local_pth.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        return {"weight": load_file(str(local_pth), device="cpu")}
    allowed_globals: list[Any] = []
    try:
        from hsvc.vc.model import HSVCConfig

        allowed_globals.append(HSVCConfig)
    except Exception:
        pass
    try:
        from hsvc.vc.speaker_encoder import HSVCReferenceEncoderConfig

        allowed_globals.append(HSVCReferenceEncoderConfig)
    except Exception:
        pass
    safe_ctx = (
        torch.serialization.safe_globals(allowed_globals)
        if (
            allowed_globals
            and hasattr(torch, "serialization")
            and hasattr(torch.serialization, "safe_globals")
        )
        else contextlib.nullcontext()
    )
    with safe_ctx:
        pkg = torch.load(str(local_pth), map_location="cpu", weights_only=True)
    if not isinstance(pkg, dict):
        raise ValueError("Invalid HSVC checkpoint package format")
    return pkg


def _download_verified_asset(
    url: str,
    *,
    expected_digest: Optional[str],
    suffix: str,
    require_digest: bool = True,
) -> Path:
    validate_r2_asset_url(url)
    if require_digest and not _is_valid_sha256_hex(expected_digest):
        raise ValueError(f"Verified 64-hex SHA-256 digest is required for {suffix} asset")
    cache_dir = _model_disk_cache_dir()
    key = expected_digest or hashlib.sha256(url.encode("utf-8")).hexdigest()
    target = cache_dir / f"{key}{suffix}"
    if target.is_file() and target.stat().st_size > 0:
        if expected_digest is None or _sha256_file(target) == expected_digest:
            return target
        target.unlink(missing_ok=True)
    tmp = cache_dir / f".{key}.{os.getpid()}.{time.time_ns()}{suffix}.part"
    download_url(
        url,
        tmp,
        max_bytes=MAX_MODEL_BYTES,
        require_audio_mime=False,
        require_nonempty=True,
    )
    try:
        if expected_digest is not None:
            actual = _sha256_file(tmp)
            if actual != expected_digest:
                raise ValueError(f"Asset digest mismatch for {suffix}: expected {expected_digest}, got {actual}")
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


@dataclass
class _CachedVoice:
    config_json: str
    state_dict: dict[str, torch.Tensor]
    speaker_map: dict[str, int]
    index_key: Optional[str] = None
    faiss_index: Any = None
    faiss_feats: Optional[np.ndarray] = None


class Swapper:
    """Warm HSVC v4.1 voice conversion engine with SwiftF0, LRU RAM model swap, and optional ref_enc."""

    def __init__(
        self,
        *,
        device: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        max_cached_models: int = DEFAULT_LRU_MODELS,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_hsvc_cache_dir()
        self.max_cached_models = max(1, int(max_cached_models))

        self._swift_session = None
        swift_path = default_swiftf0_model_path()
        get_swiftf0_pool(model_path=swift_path)
        contentvec_dir = self.cache_dir / "embedders" / "contentvec"
        if not contentvec_dir.is_dir():
            raise FileNotFoundError(
                f"ContentVec embedder missing at {contentvec_dir} (expected staged from GCS)"
            )
        from hsvc.hub import load_embedder

        self.contentvec = load_embedder(str(contentvec_dir)).to(self.device).eval()

        self._model: Any = None
        self._active_config_json: Optional[str] = None
        self._active_cache_key: Optional[str] = None
        self._lru_lock = RLock()
        self._lru: OrderedDict[str, _CachedVoice] = OrderedDict()

        self._base_model: Any = None
        self.ref_encoder: Any = None
        self._try_load_oneshot_artifacts()

    def _try_load_oneshot_artifacts(self) -> None:
        """Load optional commercial-clean HSVC base + ref_enc (prefer *_fp16.pth) via SHA-256 + weights_only=True."""
        voice_root = default_voice_root()
        ref_dir = voice_root / "ref_enc"
        ref_candidates = sorted(ref_dir.rglob("*.pth")) if ref_dir.is_dir() else []
        ref_path = _select_preferred_checkpoint(ref_candidates)
        base_dir = voice_root / "hsvc-base"
        base_candidates = sorted(base_dir.rglob("*.pth")) if base_dir.is_dir() else []
        base_gen = _select_preferred_checkpoint(base_candidates, exclude_suffix="_d.pth")
        if ref_path is not None and base_gen is not None:
            _verify_local_sha256_manifest(base_gen)
            _verify_local_sha256_manifest(ref_path)

            from hsvc.vc.model import HSVCConfig, HSVCGenerator
            from hsvc.vc.speaker_encoder import HSVCReferenceEncoder, HSVCReferenceEncoderConfig

            base_pkg = _safe_load_hsvc_package(base_gen)
            base_cfg_raw = base_pkg.get("config") or {}
            if hasattr(base_cfg_raw, "to_dict"):
                base_cfg_raw = base_cfg_raw.to_dict()
            base_cfg = (
                HSVCConfig.from_dict(base_cfg_raw)
                if hasattr(HSVCConfig, "from_dict")
                else HSVCConfig(**base_cfg_raw)
            )
            base_sd_raw = base_pkg.get("weight") or base_pkg.get("model") or base_pkg.get("state_dict")
            if not isinstance(base_sd_raw, dict):
                raise ValueError(f"Invalid HSVC base checkpoint package: {base_gen}")
            self._base_model = _load_hsvc_module(
                HSVCGenerator(base_cfg),
                base_sd_raw,
                device=self.device,
                strict=True,
            )

            ref_pkg = _safe_load_hsvc_package(ref_path)
            ref_cfg_raw = ref_pkg.get("config") or {}
            if hasattr(ref_cfg_raw, "to_dict"):
                ref_cfg_raw = ref_cfg_raw.to_dict()
            ref_cfg = (
                HSVCReferenceEncoderConfig.from_dict(ref_cfg_raw)
                if hasattr(HSVCReferenceEncoderConfig, "from_dict")
                else HSVCReferenceEncoderConfig(**ref_cfg_raw)
            )
            ref_sd_raw = ref_pkg.get("model") or ref_pkg.get("weight") or ref_pkg.get("state_dict")
            if not isinstance(ref_sd_raw, dict):
                raise ValueError(f"Invalid HSVC reference encoder checkpoint package: {ref_path}")
            self.ref_encoder = _load_hsvc_module(
                HSVCReferenceEncoder(ref_cfg),
                ref_sd_raw,
                device=self.device,
                strict=True,
            )

    @property
    def oneshot_ready(self) -> bool:
        return self._base_model is not None and self.ref_encoder is not None

    def _get_lru_lock(self) -> RLock:
        lock = getattr(self, "_lru_lock", None)
        if lock is None:
            lock = RLock()
            self._lru_lock = lock
        return lock

    def _load_voice_entry(
        self,
        model_url: str,
        model_digest: Optional[str],
        index_url: Optional[str],
        index_digest: Optional[str],
    ) -> tuple[str, _CachedVoice]:
        """Download, verify SHA-256, torch.load, and read FAISS index OUTSIDE _SWAP_LOCK (per-digest lock only)."""
        if not _is_valid_sha256_hex(model_digest):
            raise ValueError("Verified 64-hex SHA-256 model_digest is required")
        if index_url and not _is_valid_sha256_hex(index_digest):
            raise ValueError("Verified 64-hex SHA-256 index_digest is required when index_url is provided")
        cache_key = model_digest
        index_key = index_digest if index_url else None
        lru_lock = self._get_lru_lock()
        with lru_lock:
            entry = self._lru.get(cache_key)
            if entry is not None and (not index_key or entry.index_key == index_key):
                self._lru.move_to_end(cache_key)
                return cache_key, entry

        with _model_digest_lock(cache_key):
            with lru_lock:
                entry = self._lru.get(cache_key)
            if entry is not None:
                if index_key and entry.index_key != index_key:
                    self._attach_faiss_index(entry, index_url, index_digest, index_key)
                with lru_lock:
                    self._lru.move_to_end(cache_key)
                return cache_key, entry

            suffix = ".safetensors" if model_url.split("?", 1)[0].lower().endswith(".safetensors") else ".pth"
            local_pth = _download_verified_asset(
                model_url,
                expected_digest=model_digest,
                suffix=suffix,
                require_digest=True,
            )
            pkg = _safe_load_hsvc_package(local_pth)

            cfg_dict = pkg.get("config") or {}
            if hasattr(cfg_dict, "to_dict"):
                cfg_dict = cfg_dict.to_dict()
            state_dict = pkg.get("weight") or pkg.get("model") or pkg.get("state_dict") or pkg
            speaker_map = dict(pkg.get("speaker_map") or {"speaker": 0})
            entry = _CachedVoice(
                config_json=json.dumps(cfg_dict, sort_keys=True),
                state_dict=state_dict,
                speaker_map=speaker_map,
            )
            if index_url:
                self._attach_faiss_index(entry, index_url, index_digest, index_key)

            with lru_lock:
                self._lru[cache_key] = entry
                self._lru.move_to_end(cache_key)
                while len(self._lru) > self.max_cached_models:
                    self._lru.popitem(last=False)
            return cache_key, entry

    @staticmethod
    def _attach_faiss_index(
        entry: _CachedVoice,
        index_url: Optional[str],
        index_digest: Optional[str],
        index_key: Optional[str],
    ) -> None:
        if not index_url:
            return
        local_idx = _download_verified_asset(
            index_url,
            expected_digest=index_digest,
            suffix=".index",
            require_digest=True,
        )
        import faiss

        idx = faiss.read_index(str(local_idx))
        entry.faiss_index = idx
        entry.faiss_feats = idx.reconstruct_n(0, idx.ntotal)
        entry.index_key = index_key

    def _activate_entry(self, cache_key: str, entry: _CachedVoice) -> Any:
        """Activate a cached voice into GPU VRAM (~9.74 ms warm swap when config matches)."""
        if self._active_cache_key == cache_key and self._model is not None:
            return self._model
        if self._model is not None and self._active_config_json == entry.config_json:
            _load_hsvc_module(self._model, entry.state_dict, device=self.device, strict=False)
            self._active_cache_key = cache_key
            return self._model

        from hsvc.vc.model import HSVCConfig, HSVCGenerator

        cfg_data = json.loads(entry.config_json)
        cfg = HSVCConfig.from_dict(cfg_data) if hasattr(HSVCConfig, "from_dict") else HSVCConfig(**cfg_data)
        model = _load_hsvc_module(
            HSVCGenerator(cfg),
            entry.state_dict,
            device=self.device,
            strict=False,
        )
        self._model = model
        self._active_config_json = entry.config_json
        self._active_cache_key = cache_key
        return model

    @staticmethod
    def _apply_index_retrieval(
        c50: np.ndarray,
        faiss_index: Any,
        faiss_feats: Optional[np.ndarray],
        index_rate: float,
        k: int = 8,
    ) -> np.ndarray:
        if faiss_index is None or faiss_feats is None or index_rate <= 0.0:
            return c50
        npy = np.ascontiguousarray(c50, dtype=np.float32)
        score, ix = faiss_index.search(npy, k=min(k, faiss_index.ntotal))
        weight = np.square(1.0 / np.maximum(score, 1e-6))
        weight /= np.sum(weight, axis=1, keepdims=True)
        retrieved = np.sum(faiss_feats[ix] * np.expand_dims(weight, axis=2), axis=1)
        return (index_rate * retrieved + (1.0 - index_rate) * npy).astype(np.float32)

    _CONTENTVEC_STRIDE = 320  # 20 ms @ 16 kHz (50 Hz)

    @torch.inference_mode()
    def _extract_contentvec_50hz(
        self,
        wav_16k: np.ndarray,
        *,
        chunk_frames: int = 1500,
        pad_frames: int = 100,
    ) -> np.ndarray:
        """Extract 50 Hz ContentVec embeddings in O(T) stride-aligned windows under BF16 on CUDA."""
        wav = np.ascontiguousarray(wav_16k, dtype=np.float32).reshape(-1)
        total_samples = int(wav.shape[0])
        stride = self._CONTENTVEC_STRIDE
        chunk_frames = max(1, int(chunk_frames))
        pad_frames = max(0, int(pad_frames))
        chunk_samples = chunk_frames * stride
        pad_samples = pad_frames * stride
        single_pass_limit = (chunk_frames + pad_frames) * stride
        use_cuda_bf16 = str(self.device).startswith("cuda") and torch.cuda.is_available()

        def _forward_chunk(chunk_wav: np.ndarray) -> np.ndarray:
            chunk_t = torch.from_numpy(np.ascontiguousarray(chunk_wav, dtype=np.float32)).to(self.device).unsqueeze(0)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if use_cuda_bf16
                else contextlib.nullcontext()
            )
            with amp_ctx:
                out = self.contentvec(chunk_t)
            hidden = out["last_hidden_state"] if isinstance(out, dict) else out.last_hidden_state
            return hidden[0].float().cpu().numpy()

        if total_samples <= single_pass_limit:
            return _forward_chunk(wav)

        parts: list[np.ndarray] = []
        core_start = 0
        while core_start < total_samples:
            core_end = min(total_samples, core_start + chunk_samples)
            input_start = max(0, core_start - pad_samples)
            input_end = min(total_samples, core_end + pad_samples)
            left_pad_frames = (core_start - input_start) // stride
            chunk_out = _forward_chunk(wav[input_start:input_end])
            if core_end >= total_samples:
                trimmed = chunk_out[left_pad_frames:]
            else:
                core_frames = (core_end - core_start) // stride
                trimmed = chunk_out[left_pad_frames : left_pad_frames + core_frames]
            if trimmed.shape[0] > 0:
                parts.append(trimmed)
            core_start = core_end

        if not parts:
            return _forward_chunk(wav)
        return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)

    @torch.inference_mode()
    def _extract_features_swiftf0(
        self,
        audio_mono: np.ndarray,
        orig_sr: int,
        target_sr: int,
        hop_in: int,
        *,
        index_rate: float = 0.0,
        faiss_index: Any = None,
        faiss_feats: Optional[np.ndarray] = None,
        return_v4: bool = True,
    ) -> dict[str, Any]:
        from hsvc.audio import clean_hsvc_controls, compute_energy_100hz_torch
        from hsvc.vc.prepare import apply_zero_phase_highpass
        from hsvc.vocoder.aperiodicity import compute_aperiodicity_tension_100hz

        wav_sr = (
            resample_audio(audio_mono.astype(np.float32), orig_sr, target_sr, axis=-1)
            if orig_sr != target_sr
            else audio_mono.astype(np.float32)
        )
        n_frames = len(wav_sr) // hop_in
        if n_frames <= 0:
            raise ValueError("Input vocal audio is too short (<10 ms)")
        wav_sr = np.ascontiguousarray(wav_sr[: n_frames * hop_in], dtype=np.float32)
        wav_16k = resample_audio(wav_sr, target_sr, 16000, axis=-1)

        f0_np, vuv_np = extract_swiftf0_100hz(wav_16k, n_frames, session=self._swift_session)
        voiced_vals = f0_np[f0_np >= SWIFTF0_FMIN]
        source_f0_hz = round(float(np.median(voiced_vals)), 2) if voiced_vals.size > 0 else None

        c50_raw = self._extract_contentvec_50hz(wav_16k)
        c50 = c50_raw
        if index_rate > 0.0 and faiss_index is not None:
            c50 = self._apply_index_retrieval(c50_raw, faiss_index, faiss_feats, index_rate=index_rate)
        c50_t = torch.from_numpy(c50).T.unsqueeze(0)
        content = F.interpolate(c50_t, size=n_frames, mode="linear", align_corners=False)[0].T.numpy()

        wav_ctrl = apply_zero_phase_highpass(wav_sr, target_sr, cutoff_hz=45.0) if return_v4 else wav_sr
        wav_ctrl_t = torch.from_numpy(wav_ctrl).to(self.device).unsqueeze(0)
        e_t, hf_t = compute_energy_100hz_torch(wav_ctrl_t, target_sr, n_frames)
        f0_t = torch.from_numpy(f0_np).to(self.device).unsqueeze(0)
        vuv_t = torch.from_numpy(vuv_np).to(self.device).unsqueeze(0)
        f0_t, vuv_t, e_t, hf_t, voice_floor_db = clean_hsvc_controls(f0_t, vuv_t, e_t, hf_t)

        if index_rate > 0.0 and faiss_index is not None:
            c50_raw_t = torch.from_numpy(c50_raw).T.unsqueeze(0)
            content_raw = F.interpolate(c50_raw_t, size=n_frames, mode="linear", align_corners=False)[0].T.numpy()
            unv_keep = torch.sigmoid((e_t - (voice_floor_db + 6.0)) / 3.0)
            keep_mask = torch.where(f0_t > 1.0, torch.ones_like(unv_keep), unv_keep)[0].cpu().numpy()[:, None]
            content = (content * keep_mask + content_raw * (1.0 - keep_mask)).astype(np.float32)

        aper_t = None
        tension_t = None
        if return_v4:
            aper_t, tension_t = compute_aperiodicity_tension_100hz(wav_ctrl_t, target_sr, f0_t, n_frames)

        return {
            "content_t": torch.from_numpy(content).to(self.device).unsqueeze(0),
            "f0_t": f0_t,
            "vuv_t": vuv_t,
            "energy_t": e_t,
            "hf_t": hf_t,
            "aper_t": aper_t,
            "tension_t": tension_t,
            "source_f0_hz": source_f0_hz,
            "n_samples": len(wav_sr),
        }

    @staticmethod
    def resolve_pitch_shift(
        pitch: Union[Literal["auto"], float, int],
        source_f0_hz: Optional[float],
        target_f0_hz: Optional[float],
        *,
        target_f0_iqr_st: Optional[float] = None,
    ) -> float:
        """Resolve pitch shift in semitones.

        - Explicit numeric ``pitch`` is honored verbatim (clamped to ``[-12, +12]``).
        - ``"auto"`` snaps strictly to musical octaves (``-12.0``, ``0.0``, ``+12.0``) so
          swapped vocals NEVER clash out-of-key against an unshifted instrumental.
        - Speech recordings (``target_f0_iqr_st < 4.0`` st) sit ~4.5 semitones below a
          speaker's singing center; we compensate before octave selection so same-gender
          speech-to-singing stays at ``0 st`` while cross-gender swaps snap a clean octave.
        """
        if isinstance(pitch, str):
            if pitch.strip().lower() == "auto":
                if (
                    source_f0_hz is not None
                    and target_f0_hz is not None
                    and source_f0_hz >= SWIFTF0_FMIN
                    and target_f0_hz >= SWIFTF0_FMIN
                ):
                    if target_f0_iqr_st is not None:
                        eff_target = (
                            float(target_f0_hz) * (2.0 ** (SPEECH_SINGING_OFFSET_ST / 12.0))
                            if float(target_f0_iqr_st) < SPEECH_IQR_THRESHOLD_ST
                            else float(target_f0_hz)
                        )
                        raw_st = 12.0 * math.log2(eff_target / float(source_f0_hz))
                        if raw_st <= -7.5:
                            return -12.0
                        if raw_st >= 7.5:
                            return 12.0
                        return 0.0
                    raw_st = 12.0 * math.log2(float(target_f0_hz) / float(source_f0_hz))
                    if raw_st <= -10.5:
                        return -12.0
                    if raw_st >= 8.0:
                        return 12.0
                    return 0.0
                return 0.0
            pitch = float(pitch)
        return round(max(-12.0, min(12.0, float(pitch))), 2)

    @torch.inference_mode()
    def _synthesize(
        self,
        model: Any,
        feats: dict[str, Any],
        *,
        pitch_shift_st: float,
        speaker_id: int = 0,
        ref_timbre: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        vibrato_rate: Optional[float] = None,
        vibrato_depth: Optional[float] = None,
        fry_correction: Optional[float] = 0.0,
    ) -> np.ndarray:
        f0_raw = feats["f0_t"].detach().float().cpu().numpy()
        if f0_raw.ndim == 2:
            f0_proc = np.stack(
                [
                    apply_vibe_svc_f0_controls(
                        f0_raw[b],
                        vibrato_rate=vibrato_rate,
                        vibrato_depth=vibrato_depth,
                        fry_correction=fry_correction,
                    )
                    for b in range(f0_raw.shape[0])
                ],
                axis=0,
            )
        else:
            f0_proc = apply_vibe_svc_f0_controls(
                f0_raw,
                vibrato_rate=vibrato_rate,
                vibrato_depth=vibrato_depth,
                fry_correction=fry_correction,
            )
        f0_t = torch.from_numpy(f0_proc).to(device=feats["f0_t"].device, dtype=feats["f0_t"].dtype)
        if abs(pitch_shift_st) > 1e-4:
            scale = 2.0 ** (pitch_shift_st / 12.0)
            f0_t = torch.where(f0_t > 1.0, f0_t * scale, f0_t)

        sid = torch.tensor([int(speaker_id)], dtype=torch.long, device=self.device)
        kwargs: dict[str, Any] = {}
        if feats["aper_t"] is not None:
            kwargs["aperiodicity"] = feats["aper_t"]
        if feats["tension_t"] is not None:
            kwargs["tension"] = feats["tension_t"]
        if ref_timbre is not None:
            kwargs["ref_timbre"] = ref_timbre

        with _autocast_for_module(model, self.device):
            out = model(
                feats["content_t"],
                f0_t,
                feats["vuv_t"],
                feats["energy_t"],
                feats["hf_t"],
                sid,
                **kwargs,
            )
        if isinstance(out, tuple):
            out = out[0]
        wav_out = out.squeeze().float().cpu().numpy()
        return np.ascontiguousarray(np.clip(wav_out, -1.0, 1.0), dtype=np.float32)

    @staticmethod
    def _broadcast_ref_timbre(ref_timbre: Any, batch_size: int) -> Any:
        """Broadcast a single encoded speaker reference embedding across a batch of takes."""
        if ref_timbre is None or batch_size <= 1:
            return ref_timbre
        if isinstance(ref_timbre, torch.Tensor):
            if ref_timbre.ndim == 0 or int(ref_timbre.shape[0]) == batch_size:
                return ref_timbre
            return ref_timbre.expand(batch_size, *ref_timbre.shape[1:]).contiguous()
        if isinstance(ref_timbre, tuple):
            return tuple(Swapper._broadcast_ref_timbre(x, batch_size) for x in ref_timbre)
        if isinstance(ref_timbre, list):
            return [Swapper._broadcast_ref_timbre(x, batch_size) for x in ref_timbre]
        return ref_timbre

    @staticmethod
    def _pad_time_tensor(t: torch.Tensor, target_len: int, pad_value: float = 0.0) -> torch.Tensor:
        cur_len = int(t.shape[1])
        if cur_len >= target_len:
            return t[:, :target_len]
        pad_shape = (int(t.shape[0]), target_len - cur_len, *t.shape[2:])
        pad_t = torch.full(pad_shape, float(pad_value), device=t.device, dtype=t.dtype)
        return torch.cat([t, pad_t], dim=1)

    @torch.inference_mode()
    def _synthesize_batch(
        self,
        model: Any,
        feats_list: list[dict[str, Any]],
        *,
        pitch_shifts_st: list[float],
        speaker_id: int = 0,
        ref_timbre: Optional[Any] = None,
        vibrato_rates: Optional[list[Optional[float]]] = None,
        vibrato_depths: Optional[list[Optional[float]]] = None,
        fry_corrections: Optional[list[Optional[float]]] = None,
    ) -> list[np.ndarray]:
        """Run ONE batched HSVC forward pass across up to 2 paired takes, sharing speaker embeddings."""
        bsz = len(feats_list)
        if bsz == 0:
            return []
        if bsz == 1:
            single = self._synthesize(
                model,
                feats_list[0],
                pitch_shift_st=float(pitch_shifts_st[0]),
                speaker_id=speaker_id,
                ref_timbre=ref_timbre,
                vibrato_rate=vibrato_rates[0] if vibrato_rates else None,
                vibrato_depth=vibrato_depths[0] if vibrato_depths else None,
                fry_correction=fry_corrections[0] if fry_corrections else 0.0,
            )
            return [single]

        max_frames = max(int(f["f0_t"].shape[1]) for f in feats_list)
        content_parts: list[torch.Tensor] = []
        f0_parts: list[torch.Tensor] = []
        vuv_parts: list[torch.Tensor] = []
        energy_parts: list[torch.Tensor] = []
        hf_parts: list[torch.Tensor] = []
        has_aper = all(f.get("aper_t") is not None for f in feats_list)
        has_tension = all(f.get("tension_t") is not None for f in feats_list)
        aper_parts: list[torch.Tensor] = []
        tension_parts: list[torch.Tensor] = []

        for idx, feats in enumerate(feats_list):
            f0_raw = feats["f0_t"].detach().float().cpu().numpy().reshape(-1)
            f0_proc = apply_vibe_svc_f0_controls(
                f0_raw,
                vibrato_rate=vibrato_rates[idx] if vibrato_rates else None,
                vibrato_depth=vibrato_depths[idx] if vibrato_depths else None,
                fry_correction=fry_corrections[idx] if fry_corrections else 0.0,
            )
            f0_t = torch.from_numpy(f0_proc).to(device=feats["f0_t"].device, dtype=feats["f0_t"].dtype).unsqueeze(0)
            shift_st = float(pitch_shifts_st[idx])
            if abs(shift_st) > 1e-4:
                scale = 2.0 ** (shift_st / 12.0)
                f0_t = torch.where(f0_t > 1.0, f0_t * scale, f0_t)

            e_pad = float(feats["energy_t"].min().item()) if feats["energy_t"].numel() > 0 else 0.0
            hf_pad = float(feats["hf_t"].min().item()) if feats["hf_t"].numel() > 0 else 0.0
            content_parts.append(self._pad_time_tensor(feats["content_t"], max_frames, 0.0))
            f0_parts.append(self._pad_time_tensor(f0_t, max_frames, 0.0))
            vuv_parts.append(self._pad_time_tensor(feats["vuv_t"], max_frames, 0.0))
            energy_parts.append(self._pad_time_tensor(feats["energy_t"], max_frames, e_pad))
            hf_parts.append(self._pad_time_tensor(feats["hf_t"], max_frames, hf_pad))
            if has_aper:
                aper_parts.append(self._pad_time_tensor(feats["aper_t"], max_frames, 0.0))
            if has_tension:
                tension_parts.append(self._pad_time_tensor(feats["tension_t"], max_frames, 0.0))

        sid = torch.full((bsz,), int(speaker_id), dtype=torch.long, device=self.device)
        kwargs: dict[str, Any] = {}
        if has_aper:
            kwargs["aperiodicity"] = torch.cat(aper_parts, dim=0)
        if has_tension:
            kwargs["tension"] = torch.cat(tension_parts, dim=0)
        if ref_timbre is not None:
            kwargs["ref_timbre"] = self._broadcast_ref_timbre(ref_timbre, bsz)

        with _autocast_for_module(model, self.device):
            out = model(
                torch.cat(content_parts, dim=0),
                torch.cat(f0_parts, dim=0),
                torch.cat(vuv_parts, dim=0),
                torch.cat(energy_parts, dim=0),
                torch.cat(hf_parts, dim=0),
                sid,
                **kwargs,
            )
        if isinstance(out, tuple):
            out = out[0]
        out_cpu = out.float().cpu().numpy()
        results: list[np.ndarray] = []
        for idx, feats in enumerate(feats_list):
            wav_i = out_cpu[idx].reshape(-1)
            orig_n = int(feats.get("n_samples") or wav_i.shape[0])
            if wav_i.shape[0] > orig_n:
                wav_i = wav_i[:orig_n]
            results.append(np.ascontiguousarray(np.clip(wav_i, -1.0, 1.0), dtype=np.float32))
        return results

    def convert_batch(
        self,
        leads_mono: list[np.ndarray],
        sample_rate: int,
        *,
        model_url: str,
        model_digest: Optional[str] = None,
        index_url: Optional[str] = None,
        index_digest: Optional[str] = None,
        target_f0_hz: Optional[float] = None,
        target_f0_iqr_st: Optional[float] = None,
        pitches: list[Union[Literal["auto"], float, int]],
        resemblance: float = 0.30,
        vibrato_rates: list[Optional[float]],
        vibrato_depths: list[Optional[float]],
        fry_corrections: Optional[list[Optional[float]]] = None,
    ) -> list[tuple[np.ndarray, dict[str, Any]]]:
        """Batch-convert up to 2 paired takes using ONE shared trained HSVC model load & GPU forward pass."""
        eff_fry = (
            [_resolve_fry_strength(v) for v in fry_corrections]
            if fry_corrections is not None
            else [0.0] * len(leads_mono)
        )
        cache_key, entry = self._load_voice_entry(model_url, model_digest, index_url, index_digest)
        stream = _get_swap_stream() if self.device == "cuda" else None
        with _cancellable_lock(_SWAP_LOCK, poll_sec=0.25):
            model = self._activate_entry(cache_key, entry)
            target_sr = int(model.config.sample_rate)
            hop_in = int(model.config.hop_in)
            speaker_id = int(next(iter(entry.speaker_map.values()), 0))
            index_rate = max(0.0, min(1.0, float(resemblance)))

            def _run() -> tuple[list[np.ndarray], list[float], list[Optional[float]]]:
                feats_list: list[dict[str, Any]] = []
                shifts: list[float] = []
                src_f0s: list[Optional[float]] = []
                for idx, lead_mono in enumerate(leads_mono):
                    feats = self._extract_features_swiftf0(
                        lead_mono,
                        sample_rate,
                        target_sr,
                        hop_in,
                        index_rate=index_rate,
                        faiss_index=entry.faiss_index,
                        faiss_feats=entry.faiss_feats,
                        return_v4=True,
                    )
                    shift = self.resolve_pitch_shift(
                        pitches[idx],
                        feats["source_f0_hz"],
                        target_f0_hz,
                        target_f0_iqr_st=target_f0_iqr_st,
                    )
                    feats_list.append(feats)
                    shifts.append(shift)
                    src_f0s.append(feats["source_f0_hz"])
                wavs = self._synthesize_batch(
                    model,
                    feats_list,
                    pitch_shifts_st=shifts,
                    speaker_id=speaker_id,
                    vibrato_rates=vibrato_rates,
                    vibrato_depths=vibrato_depths,
                    fry_corrections=eff_fry,
                )
                return wavs, shifts, src_f0s

            if stream is not None:
                _wait_current_stream(stream)
                with torch.cuda.stream(stream):
                    wavs_out, shifts_st, src_f0s = _run()
                stream.synchronize()
            else:
                wavs_out, shifts_st, src_f0s = _run()

        paired_out: list[tuple[np.ndarray, dict[str, Any]]] = []
        for idx, wav_out in enumerate(wavs_out):
            if target_sr != 48000:
                wav_out = resample_audio(wav_out, target_sr, 48000, axis=-1)
            paired_out.append(
                (
                    wav_out,
                    {
                        "pitch_shift_st": shifts_st[idx],
                        "source_f0_hz": src_f0s[idx],
                        "target_f0_hz": target_f0_hz,
                        "target_f0_iqr_st": target_f0_iqr_st,
                        "vibrato_rate": vibrato_rates[idx],
                        "vibrato_depth": vibrato_depths[idx],
                        "fry_correction": eff_fry[idx],
                    },
                )
            )
        return paired_out

    def convert_oneshot_batch(
        self,
        leads_mono: list[np.ndarray],
        sample_rate: int,
        ref_mono: np.ndarray,
        ref_sr: int,
        *,
        target_f0_hz: Optional[float] = None,
        target_f0_iqr_st: Optional[float] = None,
        pitches: list[Union[Literal["auto"], float, int]],
        vibrato_rates: list[Optional[float]],
        vibrato_depths: list[Optional[float]],
        fry_corrections: Optional[list[Optional[float]]] = None,
    ) -> list[tuple[np.ndarray, dict[str, Any]]]:
        """Batch-convert up to 2 paired takes sharing ONE HSVCReferenceEncoder embedding + ONE batched GPU pass."""
        if not self.oneshot_ready:
            raise RuntimeError(
                "One-shot HSVCReferenceEncoder (ref_enc.pth) is not staged yet; "
                "waiting for commercial-clean HSVC base + ref_enc training to finish."
            )
        eff_fry = (
            [_resolve_fry_strength(v) for v in fry_corrections]
            if fry_corrections is not None
            else [0.0] * len(leads_mono)
        )
        eff_target_f0 = target_f0_hz
        eff_target_iqr = target_f0_iqr_st
        if eff_target_f0 is None or eff_target_iqr is None:
            ref_med, ref_iqr = compute_f0_stats(ref_mono, ref_sr, session=self._swift_session)
            if eff_target_f0 is None:
                eff_target_f0 = ref_med
            if eff_target_iqr is None:
                eff_target_iqr = ref_iqr
        stream = _get_swap_stream() if self.device == "cuda" else None
        with _cancellable_lock(_SWAP_LOCK, poll_sec=0.25), torch.inference_mode():
            model = self._base_model
            target_sr = int(model.config.sample_rate)
            hop_in = int(model.config.hop_in)

            def _run() -> tuple[list[np.ndarray], list[float], list[Optional[float]]]:
                with _autocast_for_module(self.ref_encoder, self.device):
                    ref_timbre = self.ref_encoder.encode_audio(ref_mono.astype(np.float32), ref_sr)
                feats_list: list[dict[str, Any]] = []
                shifts: list[float] = []
                src_f0s: list[Optional[float]] = []
                for idx, lead_mono in enumerate(leads_mono):
                    feats = self._extract_features_swiftf0(
                        lead_mono,
                        sample_rate,
                        target_sr,
                        hop_in,
                        index_rate=0.0,
                        return_v4=True,
                    )
                    shift = self.resolve_pitch_shift(
                        pitches[idx],
                        feats["source_f0_hz"],
                        eff_target_f0,
                        target_f0_iqr_st=eff_target_iqr,
                    )
                    feats_list.append(feats)
                    shifts.append(shift)
                    src_f0s.append(feats["source_f0_hz"])
                wavs = self._synthesize_batch(
                    model,
                    feats_list,
                    pitch_shifts_st=shifts,
                    ref_timbre=ref_timbre,
                    vibrato_rates=vibrato_rates,
                    vibrato_depths=vibrato_depths,
                    fry_corrections=eff_fry,
                )
                return wavs, shifts, src_f0s

            if stream is not None:
                _wait_current_stream(stream)
                with torch.cuda.stream(stream):
                    wavs_out, shifts_st, src_f0s = _run()
                stream.synchronize()
            else:
                wavs_out, shifts_st, src_f0s = _run()

        paired_out: list[tuple[np.ndarray, dict[str, Any]]] = []
        for idx, wav_out in enumerate(wavs_out):
            if target_sr != 48000:
                wav_out = resample_audio(wav_out, target_sr, 48000, axis=-1)
            paired_out.append(
                (
                    wav_out,
                    {
                        "pitch_shift_st": shifts_st[idx],
                        "source_f0_hz": src_f0s[idx],
                        "target_f0_hz": eff_target_f0,
                        "target_f0_iqr_st": eff_target_iqr,
                        "vibrato_rate": vibrato_rates[idx],
                        "vibrato_depth": vibrato_depths[idx],
                        "fry_correction": eff_fry[idx],
                    },
                )
            )
        return paired_out

    def convert(
        self,
        lead_mono: np.ndarray,
        sample_rate: int,
        *,
        model_url: str,
        model_digest: Optional[str] = None,
        index_url: Optional[str] = None,
        index_digest: Optional[str] = None,
        target_f0_hz: Optional[float] = None,
        target_f0_iqr_st: Optional[float] = None,
        pitch: Union[Literal["auto"], float, int] = "auto",
        resemblance: float = 0.30,
        vibrato_rate: Optional[float] = None,
        vibrato_depth: Optional[float] = None,
        fry_correction: Optional[float] = 0.0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Convert mono lead vocal using a trained HSVC v4.1 voice checkpoint."""
        eff_fry = _resolve_fry_strength(fry_correction)
        # Download R2 .pth/.index + SHA-256 + torch.load + FAISS read OUTSIDE _SWAP_LOCK
        cache_key, entry = self._load_voice_entry(model_url, model_digest, index_url, index_digest)
        stream = _get_swap_stream() if self.device == "cuda" else None
        with _cancellable_lock(_SWAP_LOCK, poll_sec=0.25):
            model = self._activate_entry(cache_key, entry)
            target_sr = int(model.config.sample_rate)
            hop_in = int(model.config.hop_in)
            speaker_id = int(next(iter(entry.speaker_map.values()), 0))
            index_rate = max(0.0, min(1.0, float(resemblance)))

            def _run() -> tuple[np.ndarray, float, Optional[float]]:
                feats = self._extract_features_swiftf0(
                    lead_mono,
                    sample_rate,
                    target_sr,
                    hop_in,
                    index_rate=index_rate,
                    faiss_index=entry.faiss_index,
                    faiss_feats=entry.faiss_feats,
                    return_v4=True,
                )
                shift = self.resolve_pitch_shift(
                    pitch,
                    feats["source_f0_hz"],
                    target_f0_hz,
                    target_f0_iqr_st=target_f0_iqr_st,
                )
                out_wav = self._synthesize(
                    model,
                    feats,
                    pitch_shift_st=shift,
                    speaker_id=speaker_id,
                    vibrato_rate=vibrato_rate,
                    vibrato_depth=vibrato_depth,
                    fry_correction=eff_fry,
                )
                return out_wav, shift, feats["source_f0_hz"]

            if stream is not None:
                _wait_current_stream(stream)
                with torch.cuda.stream(stream):
                    wav_out, shift_st, src_f0 = _run()
                stream.synchronize()
            else:
                wav_out, shift_st, src_f0 = _run()

        if target_sr != 48000:
            wav_out = resample_audio(wav_out, target_sr, 48000, axis=-1)
        return wav_out, {
            "pitch_shift_st": shift_st,
            "source_f0_hz": src_f0,
            "target_f0_hz": target_f0_hz,
            "target_f0_iqr_st": target_f0_iqr_st,
            "vibrato_rate": vibrato_rate,
            "vibrato_depth": vibrato_depth,
            "fry_correction": eff_fry,
        }

    def convert_oneshot(
        self,
        lead_mono: np.ndarray,
        sample_rate: int,
        ref_mono: np.ndarray,
        ref_sr: int,
        *,
        target_f0_hz: Optional[float] = None,
        target_f0_iqr_st: Optional[float] = None,
        pitch: Union[Literal["auto"], float, int] = "auto",
        vibrato_rate: Optional[float] = None,
        vibrato_depth: Optional[float] = None,
        fry_correction: Optional[float] = 0.0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Phase 2B zero-shot one-shot conversion using clean HSVC base + HSVCReferenceEncoder."""
        if not self.oneshot_ready:
            raise RuntimeError(
                "One-shot HSVCReferenceEncoder (ref_enc.pth) is not staged yet; "
                "waiting for commercial-clean HSVC base + ref_enc training to finish."
            )
        eff_fry = _resolve_fry_strength(fry_correction)
        eff_target_f0 = target_f0_hz
        eff_target_iqr = target_f0_iqr_st
        if eff_target_f0 is None or eff_target_iqr is None:
            ref_med, ref_iqr = compute_f0_stats(ref_mono, ref_sr, session=self._swift_session)
            if eff_target_f0 is None:
                eff_target_f0 = ref_med
            if eff_target_iqr is None:
                eff_target_iqr = ref_iqr
        stream = _get_swap_stream() if self.device == "cuda" else None
        with _cancellable_lock(_SWAP_LOCK, poll_sec=0.25), torch.inference_mode():
            model = self._base_model
            target_sr = int(model.config.sample_rate)
            hop_in = int(model.config.hop_in)

            def _run() -> tuple[np.ndarray, float, Optional[float]]:
                with _autocast_for_module(self.ref_encoder, self.device):
                    ref_timbre = self.ref_encoder.encode_audio(ref_mono.astype(np.float32), ref_sr)
                feats = self._extract_features_swiftf0(
                    lead_mono,
                    sample_rate,
                    target_sr,
                    hop_in,
                    index_rate=0.0,
                    return_v4=True,
                )
                shift = self.resolve_pitch_shift(
                    pitch,
                    feats["source_f0_hz"],
                    eff_target_f0,
                    target_f0_iqr_st=eff_target_iqr,
                )
                out_wav = self._synthesize(
                    model,
                    feats,
                    pitch_shift_st=shift,
                    ref_timbre=ref_timbre,
                    vibrato_rate=vibrato_rate,
                    vibrato_depth=vibrato_depth,
                    fry_correction=eff_fry,
                )
                return out_wav, shift, feats["source_f0_hz"]

            if stream is not None:
                _wait_current_stream(stream)
                with torch.cuda.stream(stream):
                    wav_out, shift_st, src_f0 = _run()
                stream.synchronize()
            else:
                wav_out, shift_st, src_f0 = _run()

        if target_sr != 48000:
            wav_out = resample_audio(wav_out, target_sr, 48000, axis=-1)
        return wav_out, {
            "pitch_shift_st": shift_st,
            "source_f0_hz": src_f0,
            "target_f0_hz": eff_target_f0,
            "target_f0_iqr_st": eff_target_iqr,
            "vibrato_rate": vibrato_rate,
            "vibrato_depth": vibrato_depth,
            "fry_correction": eff_fry,
        }


def get_swapper() -> Swapper:
    global _SWAPPER
    existing = _SWAPPER
    if existing is not None:
        return existing
    with _cancellable_lock(_SWAPPER_INIT_LOCK, poll_sec=0.25):
        if _SWAPPER is None:
            _SWAPPER = Swapper()
        return _SWAPPER


def _align_stereo_length(arr: np.ndarray, target_len: int) -> np.ndarray:
    if arr.shape[-1] == target_len:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.shape[-1] > target_len:
        return np.ascontiguousarray(arr[:, :target_len], dtype=np.float32)
    return np.ascontiguousarray(np.pad(arr, ((0, 0), (0, target_len - arr.shape[-1])), mode="constant"), dtype=np.float32)


def _load_stereo_48k(path: Path) -> np.ndarray:
    wav_t, sr = _load_stereo_tensor(path)
    arr = wav_t.numpy()
    if sr != 48000:
        arr = resample_audio(arr, sr, 48000, axis=-1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _remix_with_dsp(
    swapped_lead: np.ndarray,
    *,
    backing: Optional[np.ndarray],
    instrumental: Optional[np.ndarray],
    ref_lead: np.ndarray,
    blend: float,
    space: str,
    sample_rate: int = 48000,
) -> tuple[np.ndarray, dict[str, Any]]:
    import dsp

    mixed, metrics = dsp.remix_vocal_swap(
        swapped_lead,
        backing=backing,
        instrumental=instrumental,
        ref_lead=ref_lead,
        blend=float(blend),
        space_preset=str(space),
        sample_rate=int(sample_rate),
    )
    return np.ascontiguousarray(mixed, dtype=np.float32), dict(metrics or {})


def _apply_final_watermark(master_stereo: np.ndarray, watermark_code: Optional[int]) -> tuple[np.ndarray, bool]:
    """Apply AudioSeal 16-bit watermark LAST on the final 48 kHz stereo master."""
    if watermark_code is None and not is_watermark_enabled():
        return master_stereo, False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.from_numpy(master_stereo).to(device=dev, dtype=torch.float32)
    wm = watermark_waveform(t, sample_rate=48000, code=watermark_code)
    return np.ascontiguousarray(wm.cpu().numpy(), dtype=np.float32), True


class SwapItemRequest(BaseModel):
    """Single paired take entry inside a batched (max 2) `/v1/voice/{swap,instant}` request."""

    src_audio_path: Optional[str] = None
    vocal_audio_path: Optional[str] = None
    backing_audio_path: Optional[str] = None
    instrumental_audio_path: Optional[str] = None
    pitch: Optional[Union[Literal["auto"], float, int]] = None
    blend: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    keep_harmonies: Optional[bool] = None
    space: Optional[Literal["off", "front", "wide", "close"]] = None
    vibrato_rate: Optional[float] = Field(default=None, ge=0.0, le=12.0, alias="vibratoRate")
    vibrato_depth: Optional[float] = Field(default=None, ge=0.0, le=150.0, alias="vibratoDepth")
    fry_correction: Optional[float] = Field(default=None, ge=0.0, le=1.0, alias="fryCorrection")
    watermark_code: Optional[int] = Field(default=None, ge=0, le=0xFFFF)
    return_stems: Optional[bool] = None

    model_config = ConfigDict(populate_by_name=True)

    @field_validator("fry_correction", mode="before")
    @classmethod
    def _reject_bool_fry_correction(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("fry_correction must be a numeric float in [0.0, 1.0], not boolean")
        return value


class SwapRequest(BaseModel):
    src_audio_path: Optional[str] = None
    vocal_audio_path: Optional[str] = None
    backing_audio_path: Optional[str] = None
    instrumental_audio_path: Optional[str] = None
    items: Optional[list[SwapItemRequest]] = Field(default=None, min_length=1, max_length=2)
    model_url: str
    model_digest: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    index_url: Optional[str] = None
    index_digest: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    target_f0_hz: Optional[float] = Field(default=None, gt=20.0, lt=2500.0)
    target_f0_iqr_st: Optional[float] = Field(default=None, ge=0.0, le=48.0)
    pitch: Union[Literal["auto"], float, int] = "auto"
    resemblance: float = Field(default=0.30, ge=0.0, le=1.0)
    blend: float = Field(default=1.0, ge=0.0, le=1.0)
    keep_harmonies: bool = True
    space: Literal["off", "front", "wide", "close"] = "off"
    vibrato_rate: Optional[float] = Field(default=None, ge=0.0, le=12.0, alias="vibratoRate")
    vibrato_depth: Optional[float] = Field(default=None, ge=0.0, le=150.0, alias="vibratoDepth")
    fry_correction: float = Field(default=0.0, ge=0.0, le=1.0, alias="fryCorrection")
    audio_format: Optional[Literal["wav", "wav32", "flac", "mp3"]] = "wav"
    watermark_code: Optional[int] = Field(default=None, ge=0, le=0xFFFF)
    return_stems: bool = False
    wait: bool = True

    model_config = ConfigDict(populate_by_name=True)

    @field_validator("fry_correction", mode="before")
    @classmethod
    def _reject_bool_fry_correction(cls, value: Any) -> Any:
        if value is None:
            return 0.0
        if isinstance(value, bool):
            raise ValueError("fry_correction must be a numeric float in [0.0, 1.0], not boolean")
        return value

    @model_validator(mode="after")
    def _require_index_digest_when_index_url_set(self) -> "SwapRequest":
        if self.index_url and not self.index_digest:
            raise ValueError("index_digest (64-hex SHA-256) is required whenever index_url is provided")
        return self


class InstantSwapRequest(BaseModel):
    src_audio_path: Optional[str] = None
    vocal_audio_path: Optional[str] = None
    backing_audio_path: Optional[str] = None
    instrumental_audio_path: Optional[str] = None
    items: Optional[list[SwapItemRequest]] = Field(default=None, min_length=1, max_length=2)
    ref_audio_path: str
    target_f0_hz: Optional[float] = Field(default=None, gt=20.0, lt=2500.0)
    target_f0_iqr_st: Optional[float] = Field(default=None, ge=0.0, le=48.0)
    pitch: Union[Literal["auto"], float, int] = "auto"
    blend: float = Field(default=1.0, ge=0.0, le=1.0)
    keep_harmonies: bool = True
    space: Literal["off", "front", "wide", "close"] = "off"
    vibrato_rate: Optional[float] = Field(default=None, ge=0.0, le=12.0, alias="vibratoRate")
    vibrato_depth: Optional[float] = Field(default=None, ge=0.0, le=150.0, alias="vibratoDepth")
    fry_correction: float = Field(default=0.0, ge=0.0, le=1.0, alias="fryCorrection")
    audio_format: Optional[Literal["wav", "wav32", "flac", "mp3"]] = "wav"
    watermark_code: Optional[int] = Field(default=None, ge=0, le=0xFFFF)
    return_stems: bool = False
    wait: bool = True

    model_config = ConfigDict(populate_by_name=True)

    @field_validator("fry_correction", mode="before")
    @classmethod
    def _reject_bool_fry_correction(cls, value: Any) -> Any:
        if value is None:
            return 0.0
        if isinstance(value, bool):
            raise ValueError("fry_correction must be a numeric float in [0.0, 1.0], not boolean")
        return value


def _execute_swap_sync(
    temp_dir: Path,
    resolved_sources: dict[str, Path],
    job_id: str,
    req: dict[str, Any],
    *,
    oneshot: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    t_sep = 0.0

    backing_stem: Optional[np.ndarray] = None
    inst_stem: Optional[np.ndarray] = None
    if "vocal" in resolved_sources:
        orig_lead = _load_stereo_48k(resolved_sources["vocal"])
        if "backing" in resolved_sources:
            backing_stem = _load_stereo_48k(resolved_sources["backing"])
        if "instrumental" in resolved_sources:
            inst_stem = _load_stereo_48k(resolved_sources["instrumental"])
    else:
        # Gate vocal/instrumental separation through clean-room / readiness enforcement (sanitized HTTP 503).
        separate_http._assert_model_ready(separate_http.resolve_vocal_isolation_model())
        t1 = time.monotonic()
        iso_paths: list[Path] = []
        try:
            try:
                iso_res = separate_http.execute_vocal_isolation(
                    temp_dir,
                    resolved_sources["src"],
                    f"{job_id}_sep",
                    need_instrumental=True,
                    audio_format="wav",
                )
            except FileNotFoundError as exc:
                print(f"[Swap] Vocal separation checkpoint unavailable: {exc}", flush=True)
                raise HTTPException(503, "This separation mode is temporarily unavailable") from exc
            iso_paths = [Path(p) for p in (iso_res.get("audio_paths") or [])]
            vocals_path = next((p for p in iso_paths if "vocals" in p.name.lower()), None)
            inst_path = next((p for p in iso_paths if "instrumental" in p.name.lower()), None)
            if vocals_path is None or not vocals_path.is_file():
                raise RuntimeError("Vocal separation did not produce a vocals stem")
            orig_lead = _load_stereo_48k(vocals_path)
            if inst_path is not None and inst_path.is_file():
                inst_stem = _load_stereo_48k(inst_path)
            else:
                mix_48k = _load_stereo_48k(resolved_sources["src"])
                mix_48k = _align_stereo_length(mix_48k, int(orig_lead.shape[-1]))
                inst_stem = np.ascontiguousarray(mix_48k - orig_lead, dtype=np.float32)
            backing_stem = None
        finally:
            for iso_path in iso_paths:
                try:
                    iso_path.unlink(missing_ok=True)
                except OSError as exc:
                    print(f"[Swap] Failed to remove temp separation stem {iso_path}: {exc}", flush=True)
        t_sep = time.monotonic() - t1

    check_active_job_cancelled()
    n_samples = int(orig_lead.shape[-1])
    if backing_stem is not None:
        backing_stem = _align_stereo_length(backing_stem, n_samples)
    if inst_stem is not None:
        inst_stem = _align_stereo_length(inst_stem, n_samples)

    lead_mono = orig_lead.mean(axis=0).astype(np.float32, copy=False)
    t2 = time.monotonic()
    swapper = get_swapper()
    vibrato_rate = req.get("vibrato_rate") if req.get("vibrato_rate") is not None else req.get("vibratoRate")
    vibrato_depth = req.get("vibrato_depth") if req.get("vibrato_depth") is not None else req.get("vibratoDepth")
    fry_raw = req.get("fry_correction") if req.get("fry_correction") is not None else req.get("fryCorrection", 0.0)
    fry_correction = _resolve_fry_strength(fry_raw)
    if oneshot:
        ref_stereo = _load_stereo_48k(resolved_sources["ref"])
        swapped_mono, conv_meta = swapper.convert_oneshot(
            lead_mono,
            48000,
            ref_stereo.mean(axis=0),
            48000,
            target_f0_hz=req.get("target_f0_hz"),
            target_f0_iqr_st=req.get("target_f0_iqr_st"),
            pitch=req.get("pitch", "auto"),
            vibrato_rate=float(vibrato_rate) if vibrato_rate is not None else None,
            vibrato_depth=float(vibrato_depth) if vibrato_depth is not None else None,
            fry_correction=fry_correction,
        )
    else:
        swapped_mono, conv_meta = swapper.convert(
            lead_mono,
            48000,
            model_url=str(req["model_url"]),
            model_digest=req.get("model_digest"),
            index_url=req.get("index_url"),
            index_digest=req.get("index_digest"),
            target_f0_hz=req.get("target_f0_hz"),
            target_f0_iqr_st=req.get("target_f0_iqr_st"),
            pitch=req.get("pitch", "auto"),
            resemblance=float(req.get("resemblance", 0.30)),
            vibrato_rate=float(vibrato_rate) if vibrato_rate is not None else None,
            vibrato_depth=float(vibrato_depth) if vibrato_depth is not None else None,
            fry_correction=fry_correction,
        )
    t_conv = time.monotonic() - t2
    check_active_job_cancelled()

    swapped_stereo = _align_stereo_length(np.stack([swapped_mono, swapped_mono], axis=0), n_samples)
    keep_harmonies = bool(req.get("keep_harmonies", True))
    blend = float(req.get("blend", 1.0))
    space = str(req.get("space") or "off")

    t3 = time.monotonic()
    master_stereo, dsp_metrics = _remix_with_dsp(
        swapped_stereo,
        backing=backing_stem if keep_harmonies else None,
        instrumental=inst_stem,
        ref_lead=orig_lead,
        blend=blend,
        space=space,
        sample_rate=48000,
    )
    t_remix = time.monotonic() - t3
    check_active_job_cancelled()

    # AudioSeal 16-bit watermark MUST be applied LAST on final remixed master
    t4 = time.monotonic()
    master_stereo, watermarked = _apply_final_watermark(master_stereo, req.get("watermark_code"))
    t_wm = time.monotonic() - t4

    audio_format = str(req.get("audio_format") or "wav")
    master_path = _write_stem_audio(temp_dir / f"{job_id}_master.wav", master_stereo.T, 48000, audio_format)
    vocal_path = _write_stem_audio(temp_dir / f"{job_id}_vocals.wav", swapped_stereo.T, 48000, audio_format)
    master_url = "/v1/audio?" + urllib.parse.urlencode({"path": str(master_path)})
    vocal_url = "/v1/audio?" + urllib.parse.urlencode({"path": str(vocal_path)})

    audio_paths = [str(master_path), str(vocal_path)]
    stems_out: dict[str, str] = {"master": master_url, "vocals": vocal_url}

    if bool(req.get("return_stems", False)):
        if backing_stem is not None:
            bp = _write_stem_audio(temp_dir / f"{job_id}_backing.wav", backing_stem.T, 48000, audio_format)
            audio_paths.append(str(bp))
            stems_out["backing"] = "/v1/audio?" + urllib.parse.urlencode({"path": str(bp)})
        if inst_stem is not None:
            ip = _write_stem_audio(temp_dir / f"{job_id}_instrumental.wav", inst_stem.T, 48000, audio_format)
            audio_paths.append(str(ip))
            stems_out["instrumental"] = "/v1/audio?" + urllib.parse.urlencode({"path": str(ip)})

    total = time.monotonic() - t0
    return {
        "task_id": job_id,
        "status": "ready",
        "audio_url": master_url,
        "vocal_url": vocal_url,
        "stems": stems_out,
        "audio_paths": audio_paths,
        "metas": {
            "pitch_shift_st": conv_meta["pitch_shift_st"],
            "source_f0_hz": conv_meta["source_f0_hz"],
            "target_f0_hz": conv_meta["target_f0_hz"],
            "target_f0_iqr_st": conv_meta.get("target_f0_iqr_st"),
            "resemblance": float(req.get("resemblance", 0.30)),
            "blend": blend,
            "keep_harmonies": keep_harmonies,
            "space": space,
            "vibrato_rate": conv_meta.get("vibrato_rate"),
            "vibrato_depth": conv_meta.get("vibrato_depth"),
            "fry_correction": conv_meta.get("fry_correction", 0.0),
            "watermarked": watermarked,
            "dsp": dsp_metrics,
            "timings_sec": {
                "separate": round(t_sep, 3),
                "convert": round(t_conv, 3),
                "remix": round(t_remix, 3),
                "watermark": round(t_wm, 3),
                "total": round(total, 3),
            },
        },
    }


def _load_item_stems(
    temp_dir: Path,
    item_sources: dict[str, Path],
    sep_job_id: str,
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], float]:
    """Load or separate lead/backing/instrumental 48 kHz stereo stems for one swap item."""
    t_sep = 0.0
    backing_stem: Optional[np.ndarray] = None
    inst_stem: Optional[np.ndarray] = None
    if "vocal" in item_sources:
        orig_lead = _load_stereo_48k(item_sources["vocal"])
        if "backing" in item_sources:
            backing_stem = _load_stereo_48k(item_sources["backing"])
        if "instrumental" in item_sources:
            inst_stem = _load_stereo_48k(item_sources["instrumental"])
    else:
        separate_http._assert_model_ready(separate_http.resolve_vocal_isolation_model())
        t1 = time.monotonic()
        iso_paths: list[Path] = []
        try:
            try:
                iso_res = separate_http.execute_vocal_isolation(
                    temp_dir,
                    item_sources["src"],
                    sep_job_id,
                    need_instrumental=True,
                    audio_format="wav",
                )
            except FileNotFoundError as exc:
                print(f"[Swap] Vocal separation checkpoint unavailable: {exc}", flush=True)
                raise HTTPException(503, "This separation mode is temporarily unavailable") from exc
            iso_paths = [Path(p) for p in (iso_res.get("audio_paths") or [])]
            vocals_path = next((p for p in iso_paths if "vocals" in p.name.lower()), None)
            inst_path = next((p for p in iso_paths if "instrumental" in p.name.lower()), None)
            if vocals_path is None or not vocals_path.is_file():
                raise RuntimeError("Vocal separation did not produce a vocals stem")
            orig_lead = _load_stereo_48k(vocals_path)
            if inst_path is not None and inst_path.is_file():
                inst_stem = _load_stereo_48k(inst_path)
            else:
                mix_48k = _load_stereo_48k(item_sources["src"])
                mix_48k = _align_stereo_length(mix_48k, int(orig_lead.shape[-1]))
                inst_stem = np.ascontiguousarray(mix_48k - orig_lead, dtype=np.float32)
            backing_stem = None
        finally:
            for iso_path in iso_paths:
                try:
                    iso_path.unlink(missing_ok=True)
                except OSError as exc:
                    print(f"[Swap] Failed to remove temp separation stem {iso_path}: {exc}", flush=True)
        t_sep = time.monotonic() - t1

    n_samples = int(orig_lead.shape[-1])
    if backing_stem is not None:
        backing_stem = _align_stereo_length(backing_stem, n_samples)
    if inst_stem is not None:
        inst_stem = _align_stereo_length(inst_stem, n_samples)
    return orig_lead, backing_stem, inst_stem, t_sep


def _merge_item_req(top_req: dict[str, Any], item_req: dict[str, Any]) -> dict[str, Any]:
    merged = dict(top_req)
    for key in (
        "src_audio_path",
        "vocal_audio_path",
        "backing_audio_path",
        "instrumental_audio_path",
        "pitch",
        "blend",
        "keep_harmonies",
        "space",
        "watermark_code",
        "return_stems",
    ):
        if key in item_req and item_req[key] is not None:
            merged[key] = item_req[key]
    for snake_key, camel_key in (
        ("vibrato_rate", "vibratoRate"),
        ("vibrato_depth", "vibratoDepth"),
        ("fry_correction", "fryCorrection"),
    ):
        if camel_key in item_req and item_req[camel_key] is not None:
            merged[snake_key] = item_req[camel_key]
            merged.pop(camel_key, None)
        if snake_key in item_req and item_req[snake_key] is not None:
            merged[snake_key] = item_req[snake_key]
            merged.pop(camel_key, None)
    return merged


def _execute_swap_batch_sync(
    temp_dir: Path,
    item_sources_list: list[dict[str, Path]],
    shared_ref_path: Optional[Path],
    job_id: str,
    req: dict[str, Any],
    *,
    oneshot: bool = False,
) -> dict[str, Any]:
    """Execute a batched (1..2 paired takes) voice swap sharing speaker encoding + batched HSVC pass."""
    t0 = time.monotonic()
    raw_items = list(req.get("items") or [])
    merged_items = [_merge_item_req(req, item) for item in raw_items]
    n_items = len(merged_items)

    orig_leads: list[np.ndarray] = []
    backing_stems: list[Optional[np.ndarray]] = []
    inst_stems: list[Optional[np.ndarray]] = []
    t_sep = 0.0
    for idx in range(n_items):
        check_active_job_cancelled()
        lead_i, back_i, inst_i, sep_i = _load_item_stems(
            temp_dir,
            item_sources_list[idx],
            f"{job_id}_item{idx}_sep",
        )
        orig_leads.append(lead_i)
        backing_stems.append(back_i)
        inst_stems.append(inst_i)
        t_sep += sep_i

    check_active_job_cancelled()
    leads_mono = [lead.mean(axis=0).astype(np.float32, copy=False) for lead in orig_leads]
    pitches = [m.get("pitch", "auto") for m in merged_items]
    vibrato_rates = [
        float(m["vibrato_rate"])
        if m.get("vibrato_rate") is not None
        else (float(m["vibratoRate"]) if m.get("vibratoRate") is not None else None)
        for m in merged_items
    ]
    vibrato_depths = [
        float(m["vibrato_depth"])
        if m.get("vibrato_depth") is not None
        else (float(m["vibratoDepth"]) if m.get("vibratoDepth") is not None else None)
        for m in merged_items
    ]
    fry_corrections = [
        _resolve_fry_strength(
            m.get("fry_correction") if m.get("fry_correction") is not None else m.get("fryCorrection", 0.0)
        )
        for m in merged_items
    ]

    t2 = time.monotonic()
    swapper = get_swapper()
    if oneshot:
        if shared_ref_path is None:
            raise RuntimeError("ref_audio_path is required for instant voice swap")
        ref_stereo = _load_stereo_48k(shared_ref_path)
        conv_results = swapper.convert_oneshot_batch(
            leads_mono,
            48000,
            ref_stereo.mean(axis=0),
            48000,
            target_f0_hz=req.get("target_f0_hz"),
            target_f0_iqr_st=req.get("target_f0_iqr_st"),
            pitches=pitches,
            vibrato_rates=vibrato_rates,
            vibrato_depths=vibrato_depths,
            fry_corrections=fry_corrections,
        )
    else:
        conv_results = swapper.convert_batch(
            leads_mono,
            48000,
            model_url=str(req["model_url"]),
            model_digest=req.get("model_digest"),
            index_url=req.get("index_url"),
            index_digest=req.get("index_digest"),
            target_f0_hz=req.get("target_f0_hz"),
            target_f0_iqr_st=req.get("target_f0_iqr_st"),
            pitches=pitches,
            resemblance=float(req.get("resemblance", 0.30)),
            vibrato_rates=vibrato_rates,
            vibrato_depths=vibrato_depths,
            fry_corrections=fry_corrections,
        )
    t_conv = time.monotonic() - t2
    check_active_job_cancelled()

    swapped_stereos = [
        _align_stereo_length(np.stack([wav_m, wav_m], axis=0), int(orig_leads[idx].shape[-1]))
        for idx, (wav_m, _meta) in enumerate(conv_results)
    ]

    t3 = time.monotonic()

    def _remix_one(idx: int) -> tuple[np.ndarray, dict[str, Any]]:
        m = merged_items[idx]
        keep_h = bool(m.get("keep_harmonies", True))
        return _remix_with_dsp(
            swapped_stereos[idx],
            backing=backing_stems[idx] if keep_h else None,
            instrumental=inst_stems[idx],
            ref_lead=orig_leads[idx],
            blend=float(m.get("blend", 1.0)),
            space=str(m.get("space") or "off"),
            sample_rate=48000,
        )

    if n_items > 1:
        with ThreadPoolExecutor(max_workers=n_items) as remix_pool:
            remix_out = list(remix_pool.map(_remix_one, range(n_items)))
    else:
        remix_out = [_remix_one(0)]
    t_remix = time.monotonic() - t3
    check_active_job_cancelled()

    # AudioSeal 16-bit watermark applied LAST (single GPU batch pass when lengths & codes match).
    t4 = time.monotonic()
    masters = [r[0] for r in remix_out]
    dsp_metrics_list = [r[1] for r in remix_out]
    wm_codes = [m.get("watermark_code") for m in merged_items]
    watermarked_flags: list[bool] = [False] * n_items
    same_len = n_items > 1 and len({int(m.shape[-1]) for m in masters}) == 1
    same_code = len(set(wm_codes)) == 1
    if same_len and same_code and (wm_codes[0] is not None or is_watermark_enabled()):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        batch_t = torch.from_numpy(np.stack(masters, axis=0)).to(device=dev, dtype=torch.float32)
        wm_t = watermark_batch(batch_t, sample_rate=48000, code=wm_codes[0]).cpu().numpy()
        masters = [np.ascontiguousarray(wm_t[idx], dtype=np.float32) for idx in range(n_items)]
        watermarked_flags = [True] * n_items
    else:
        for idx in range(n_items):
            masters[idx], watermarked_flags[idx] = _apply_final_watermark(masters[idx], wm_codes[idx])
    t_wm = time.monotonic() - t4

    audio_format = str(req.get("audio_format") or "wav")
    all_audio_paths: list[str] = []
    items_payload: list[dict[str, Any]] = []
    item_metas_list: list[dict[str, Any]] = []
    for idx in range(n_items):
        m = merged_items[idx]
        _wav_m, conv_meta = conv_results[idx]
        prefix = f"{job_id}_item{idx}"
        master_path = _write_stem_audio(temp_dir / f"{prefix}_master.wav", masters[idx].T, 48000, audio_format)
        vocal_path = _write_stem_audio(temp_dir / f"{prefix}_vocals.wav", swapped_stereos[idx].T, 48000, audio_format)
        master_url = "/v1/audio?" + urllib.parse.urlencode({"path": str(master_path)})
        vocal_url = "/v1/audio?" + urllib.parse.urlencode({"path": str(vocal_path)})
        item_paths = [str(master_path), str(vocal_path)]
        stems_out: dict[str, str] = {"master": master_url, "vocals": vocal_url}
        if bool(m.get("return_stems", False)):
            if backing_stems[idx] is not None:
                bp = _write_stem_audio(temp_dir / f"{prefix}_backing.wav", backing_stems[idx].T, 48000, audio_format)
                item_paths.append(str(bp))
                stems_out["backing"] = "/v1/audio?" + urllib.parse.urlencode({"path": str(bp)})
            if inst_stems[idx] is not None:
                ip = _write_stem_audio(temp_dir / f"{prefix}_instrumental.wav", inst_stems[idx].T, 48000, audio_format)
                item_paths.append(str(ip))
                stems_out["instrumental"] = "/v1/audio?" + urllib.parse.urlencode({"path": str(ip)})
        all_audio_paths.extend(item_paths)
        item_meta = {
            "index": idx,
            "pitch_shift_st": conv_meta["pitch_shift_st"],
            "source_f0_hz": conv_meta["source_f0_hz"],
            "target_f0_hz": conv_meta["target_f0_hz"],
            "target_f0_iqr_st": conv_meta.get("target_f0_iqr_st"),
            "resemblance": float(req.get("resemblance", 0.30)),
            "blend": float(m.get("blend", 1.0)),
            "keep_harmonies": bool(m.get("keep_harmonies", True)),
            "space": str(m.get("space") or "off"),
            "vibrato_rate": conv_meta.get("vibrato_rate"),
            "vibrato_depth": conv_meta.get("vibrato_depth"),
            "fry_correction": conv_meta.get("fry_correction", 0.0),
            "watermarked": watermarked_flags[idx],
            "dsp": dsp_metrics_list[idx],
        }
        item_metas_list.append(item_meta)
        items_payload.append(
            {
                "index": idx,
                "audio_url": master_url,
                "vocal_url": vocal_url,
                "stems": stems_out,
                "audio_paths": item_paths,
                "metas": item_meta,
            }
        )

    total = time.monotonic() - t0
    first = items_payload[0]
    return {
        "task_id": job_id,
        "status": "ready",
        "items": items_payload,
        "audio_url": first["audio_url"],
        "vocal_url": first["vocal_url"],
        "stems": first["stems"],
        "audio_paths": all_audio_paths,
        "metas": {
            "batched": True,
            "batch_size": n_items,
            "items": item_metas_list,
            "timings_sec": {
                "separate": round(t_sep, 3),
                "convert": round(t_conv, 3),
                "remix": round(t_remix, 3),
                "watermark": round(t_wm, 3),
                "total": round(total, 3),
            },
        },
    }


async def execute_swap_job(state: Any, store: Any, job_id: str, req: dict[str, Any], *, oneshot: bool = False) -> None:
    await asyncio.to_thread(store.mark_running, job_id)
    temp_dir = Path(state.temp_audio_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    remote_temps: list[Path] = []
    try:
        if await asyncio.to_thread(is_cancelled, store, job_id):
            raise JobCancelledError("Cancelled by user")

        async def _resolve_one_source(raw_src: str, tag: str) -> Path:
            src = str(raw_src)
            if urllib.parse.urlsplit(src).scheme in ("http", "https"):
                tmp = temp_dir / f"{job_id}_swap_{tag}.audio"
                remote_temps.append(tmp)
                return await asyncio.to_thread(fetch_cached_url, src, temp_target=tmp, max_files=16)
            return await asyncio.to_thread(_local_source, src, temp_dir, store)

        raw_items = req.get("items")
        if isinstance(raw_items, list) and len(raw_items) > 0:
            item_sources_list: list[dict[str, Path]] = [{} for _ in raw_items]
            shared_ref_path: Optional[Path] = None
            fetch_coros = []
            fetch_targets: list[tuple[Optional[int], str]] = []
            if req.get("ref_audio_path"):
                fetch_coros.append(_resolve_one_source(str(req["ref_audio_path"]), "ref"))
                fetch_targets.append((None, "ref"))
            for idx, item in enumerate(raw_items):
                for key, field_name in (
                    ("src", "src_audio_path"),
                    ("vocal", "vocal_audio_path"),
                    ("backing", "backing_audio_path"),
                    ("instrumental", "instrumental_audio_path"),
                ):
                    raw_val = item.get(field_name) if isinstance(item, dict) else None
                    if raw_val:
                        fetch_coros.append(_resolve_one_source(str(raw_val), f"item{idx}_{key}"))
                        fetch_targets.append((idx, key))
            resolved_list = await asyncio.gather(*fetch_coros) if fetch_coros else []
            for (item_idx, key), resolved_p in zip(fetch_targets, resolved_list):
                if item_idx is None:
                    shared_ref_path = resolved_p
                else:
                    item_sources_list[item_idx][key] = resolved_p

            if await asyncio.to_thread(is_cancelled, store, job_id):
                raise JobCancelledError("Cancelled by user")

            def _run_batch_cancellable() -> dict[str, Any]:
                with cancel_context(store, job_id):
                    return _execute_swap_batch_sync(
                        temp_dir,
                        item_sources_list,
                        shared_ref_path,
                        job_id,
                        req,
                        oneshot=oneshot,
                    )

            result = await run_gpu(state, _run_batch_cancellable, shared=True)
        else:
            field_map = {
                "src": req.get("src_audio_path"),
                "vocal": req.get("vocal_audio_path"),
                "backing": req.get("backing_audio_path"),
                "instrumental": req.get("instrumental_audio_path"),
                "ref": req.get("ref_audio_path"),
            }
            resolved_sources: dict[str, Path] = {}
            for key, raw_src in field_map.items():
                if not raw_src:
                    continue
                resolved_sources[key] = await _resolve_one_source(str(raw_src), key)

            if await asyncio.to_thread(is_cancelled, store, job_id):
                raise JobCancelledError("Cancelled by user")

            def _run_cancellable() -> dict[str, Any]:
                with cancel_context(store, job_id):
                    return _execute_swap_sync(temp_dir, resolved_sources, job_id, req, oneshot=oneshot)

            result = await run_gpu(state, _run_cancellable, shared=True)
        if await asyncio.to_thread(is_cancelled, store, job_id):
            raise JobCancelledError("Cancelled by user")
        if audio_cache_enabled():
            audio_paths = result.get("audio_paths") or []
            if audio_paths:
                await asyncio.to_thread(cache_audio_files, store, audio_paths, max_workers=4)
        await asyncio.to_thread(store.mark_succeeded, job_id, result)
    except JobCancelledError:
        await asyncio.to_thread(store.mark_failed, job_id, "Cancelled by user")
    except asyncio.CancelledError:
        if await asyncio.to_thread(is_cancelled, store, job_id):
            await asyncio.to_thread(store.mark_failed, job_id, "Cancelled by user")
        else:
            print(
                f"[Swap] Task {job_id} interrupted by asyncio.CancelledError without user cancellation",
                file=sys.stderr,
                flush=True,
            )
        raise
    except Exception as exc:
        err_msg = str(exc).strip() or type(exc).__name__
        print(
            f"[Swap] Job {job_id} failed: {type(exc).__name__}: {err_msg}",
            file=sys.stderr,
            flush=True,
        )
        await asyncio.to_thread(store.mark_failed, job_id, err_msg)
        raise
    finally:
        clear_cancelled(job_id)
        for tmp in remote_temps:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass


async def _validate_audio_ref(src: Optional[str], temp_dir: Path, store: Any) -> None:
    if not src:
        return
    if urllib.parse.urlsplit(src).scheme not in ("http", "https"):
        await asyncio.to_thread(_local_source, src, temp_dir, store)
    else:
        try:
            await asyncio.to_thread(public_url, src)
        except DownloadError as exc:
            raise HTTPException(exc.status_code, exc.detail) from exc


def register_swap_route(app: Any, verify_api_key: Any, wrap_response: Any, store: Any) -> None:
    @app.post("/voice/swap")
    @app.post("/v1/voice/swap")
    async def swap_endpoint(
        req: SwapRequest,
        request: Request,
        idempotency_key: Optional[str] = Header(None),
        _: None = Depends(verify_api_key),
    ):
        temp_dir = Path(request.app.state.temp_audio_dir)
        needs_sep = False
        if req.items:
            for item in req.items:
                if not item.src_audio_path and not item.vocal_audio_path:
                    raise HTTPException(400, "Each batch item requires src_audio_path or vocal_audio_path")
                for ref in (item.src_audio_path, item.vocal_audio_path, item.backing_audio_path, item.instrumental_audio_path):
                    await _validate_audio_ref(ref, temp_dir, store)
                if not item.vocal_audio_path:
                    needs_sep = True
        else:
            if not req.src_audio_path and not req.vocal_audio_path:
                raise HTTPException(400, "src_audio_path or vocal_audio_path is required")
            for ref in (req.src_audio_path, req.vocal_audio_path, req.backing_audio_path, req.instrumental_audio_path):
                await _validate_audio_ref(ref, temp_dir, store)
            needs_sep = not bool(req.vocal_audio_path)
        for asset_url in (req.model_url, req.index_url):
            if asset_url:
                try:
                    await asyncio.to_thread(validate_r2_asset_url, asset_url)
                except DownloadError as exc:
                    raise HTTPException(exc.status_code, exc.detail) from exc
        if needs_sep:
            separate_http._assert_model_ready(separate_http.resolve_vocal_isolation_model())
        try:
            record, _ = await asyncio.to_thread(
                app.state.job_queue.admit,
                req,
                kind="voice_swap",
                job_id=idempotency_key,
            )
        except QueueFull as exc:
            raise HTTPException(429, "Server busy: queue is full") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if not req.wait:
            return wrap_response({"task_id": record.job_id, "status": record.status})
        wait_timeout = float(
            os.environ.get("ACESTEP_SWAP_WAIT_TIMEOUT_SEC")
            or os.environ.get("ACESTEP_ISOLATE_WAIT_TIMEOUT_SEC")
            or "180.0"
        )
        waited, timed_out = await run_job_http_wait(app.state, store, record.job_id, wait_timeout)
        if timed_out:
            cur = waited or record
            return wrap_response({"task_id": record.job_id, "status": cur.status})
        record = waited or record
        if record.status == "failed":
            raise HTTPException(500, f"Voice swap failed: {record.error}")
        return wrap_response(record.result)

    @app.post("/voice/instant")
    @app.post("/v1/voice/instant")
    async def instant_swap_endpoint(
        req: InstantSwapRequest,
        request: Request,
        idempotency_key: Optional[str] = Header(None),
        _: None = Depends(verify_api_key),
    ):
        temp_dir = Path(request.app.state.temp_audio_dir)
        await _validate_audio_ref(req.ref_audio_path, temp_dir, store)
        needs_sep = False
        if req.items:
            for item in req.items:
                if not item.src_audio_path and not item.vocal_audio_path:
                    raise HTTPException(400, "Each batch item requires src_audio_path or vocal_audio_path")
                for ref in (item.src_audio_path, item.vocal_audio_path, item.backing_audio_path, item.instrumental_audio_path):
                    await _validate_audio_ref(ref, temp_dir, store)
                if not item.vocal_audio_path:
                    needs_sep = True
        else:
            if not req.src_audio_path and not req.vocal_audio_path:
                raise HTTPException(400, "src_audio_path or vocal_audio_path is required")
            for ref in (
                req.src_audio_path,
                req.vocal_audio_path,
                req.backing_audio_path,
                req.instrumental_audio_path,
            ):
                await _validate_audio_ref(ref, temp_dir, store)
            needs_sep = not bool(req.vocal_audio_path)
        try:
            swapper = await asyncio.to_thread(get_swapper)
        except FileNotFoundError as exc:
            raise HTTPException(503, str(exc)) from exc
        if not swapper.oneshot_ready:
            raise HTTPException(503, "One-shot voice encoder (ref_enc.pth) is not ready yet")
        if needs_sep:
            separate_http._assert_model_ready(separate_http.resolve_vocal_isolation_model())
        try:
            record, _ = await asyncio.to_thread(
                app.state.job_queue.admit,
                req,
                kind="voice_instant",
                job_id=idempotency_key,
            )
        except QueueFull as exc:
            raise HTTPException(429, "Server busy: queue is full") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if not req.wait:
            return wrap_response({"task_id": record.job_id, "status": record.status})
        wait_timeout = float(
            os.environ.get("ACESTEP_SWAP_WAIT_TIMEOUT_SEC")
            or os.environ.get("ACESTEP_ISOLATE_WAIT_TIMEOUT_SEC")
            or "180.0"
        )
        waited, timed_out = await run_job_http_wait(app.state, store, record.job_id, wait_timeout)
        if timed_out:
            cur = waited or record
            return wrap_response({"task_id": record.job_id, "status": cur.status})
        record = waited or record
        if record.status == "failed":
            raise HTTPException(500, f"Instant voice swap failed: {record.error}")
        return wrap_response(record.result)
