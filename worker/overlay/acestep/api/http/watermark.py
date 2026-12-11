"""MIT Meta AudioSeal 0.2.1 48 kHz stereo residual watermarking on GPU.

AudioSeal 0.2+ does not resample internally and operates strictly on 16 kHz
mono waveforms (``channels: 1``). To preserve 100% of 8-24 kHz musical highs
while embedding resiliently in 0-8 kHz:

1. Downsample each channel ``[C, T]`` at ``sample_rate`` -> 16 kHz ``[C, 1, T_16k]``.
2. Run ``AudioSealWM.get_watermark(x_16k, message=msg_bits)`` under
   ``torch.inference_mode()`` on GPU (chunked above 60s to cap peak VRAM).
3. Upsample ONLY the residual ``wm_16k`` back to ``sample_rate`` and align to
   exact length ``T``.
4. Return ``(wav + wm_sr).clamp(-1.0, 1.0)``.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import math
import os
from pathlib import Path
from threading import RLock
from typing import Any, Iterator, Optional, Sequence

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

WATERMARK_SAMPLE_RATE = 16_000
WATERMARK_NBITS = 16
PLATFORM_PREFIX = 0b1010
PAYLOAD_BITS = 12
PAYLOAD_MASK = (1 << PAYLOAD_BITS) - 1
CODE_MASK = (1 << WATERMARK_NBITS) - 1

GENERATOR_CARD = "audioseal_wm_16bits"
DETECTOR_CARD = "audioseal_detector_16bits"
GENERATOR_CHECKPOINT = "generator_base.pth"
DETECTOR_CHECKPOINT = "detector_base.pth"

DEFAULT_CHUNK_SECONDS = 60
DEFAULT_CHUNK_SAMPLES_16K = DEFAULT_CHUNK_SECONDS * WATERMARK_SAMPLE_RATE
CHUNK_OVERLAP_SAMPLES_16K = 8_000  # 0.5s at 16 kHz; exact multiple of SEANet hop 320

_GENERATOR_LOCK = RLock()
_DETECTOR_LOCK = RLock()
_WATERMARK_STREAM: Any = None
_generator: Any = None
_detector: Any = None


def _get_watermark_stream() -> Any:
    """Return a dedicated non-blocking CUDA stream for AudioSeal watermarking."""
    global _WATERMARK_STREAM
    if (
        torch is not None
        and torch.cuda.is_available()
        and hasattr(torch.cuda, "Stream")
        and hasattr(torch.cuda, "stream")
    ):
        if _WATERMARK_STREAM is None:
            with _GENERATOR_LOCK:
                if _WATERMARK_STREAM is None:
                    _WATERMARK_STREAM = torch.cuda.Stream()
        return _WATERMARK_STREAM
    return None


def _wait_current_stream(stream: Any) -> None:
    """Order *stream* strictly after the caller's current CUDA stream (zero cross-stream read races)."""
    if (
        stream is not None
        and torch is not None
        and hasattr(stream, "wait_stream")
        and hasattr(torch.cuda, "current_stream")
    ):
        stream.wait_stream(torch.cuda.current_stream())

_ACTIVE_CODE: ContextVar[Optional[int]] = ContextVar("acestep_watermark_code", default=None)
_ACTIVE_ENABLED: ContextVar[Optional[bool]] = ContextVar("acestep_watermark_enabled", default=None)


def _validate_int_range(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer between {lo} and {hi}")
    if value < lo or value > hi:
        raise ValueError(f"{name} must be between {lo} and {hi}, got {value}")
    return value


def pack_code(code: Optional[int] = None, *, prefix: int = PLATFORM_PREFIX) -> int:
    """Resolve an optional 12-bit or 16-bit integer into a 16-bit watermark code.

    - ``None`` -> ``(prefix << 12)`` (default ``0xA000``, top 4 bits ``0b1010``).
    - ``0..4095`` (12-bit) -> ``(prefix << 12) | code``.
    - ``4096..65535`` (explicit 16-bit with top 4 flag bits) -> preserved verbatim.
    """
    pfx = _validate_int_range(prefix, "prefix", 0, 0xF)
    if code is None:
        return pfx << PAYLOAD_BITS
    val = _validate_int_range(code, "watermark_code", 0, CODE_MASK)
    if val <= PAYLOAD_MASK:
        return (pfx << PAYLOAD_BITS) | val
    return val


def unpack_code(code: int) -> tuple[int, int]:
    """Split a 16-bit watermark code into ``(top_4_bit_prefix, low_12_bit_payload)``."""
    val = _validate_int_range(code, "watermark_code", 0, CODE_MASK)
    return (val >> PAYLOAD_BITS) & 0xF, val & PAYLOAD_MASK


def code_to_bits(code: int) -> list[int]:
    """Encode a 16-bit integer into an MSB-first list of 16 binary ints ``[0|1]``."""
    val = _validate_int_range(code, "watermark_code", 0, CODE_MASK)
    return [(val >> (WATERMARK_NBITS - 1 - i)) & 1 for i in range(WATERMARK_NBITS)]


def bits_to_code(bits: Sequence[int]) -> int:
    """Decode an MSB-first sequence of 16 binary ints ``[0|1]`` into a 16-bit integer."""
    if len(bits) != WATERMARK_NBITS:
        raise ValueError(f"Expected exactly {WATERMARK_NBITS} bits, got {len(bits)}")
    result = 0
    for idx, bit in enumerate(bits):
        if isinstance(bit, bool) or not isinstance(bit, int) or bit not in (0, 1):
            raise ValueError(f"Bit at index {idx} must be 0 or 1, got {bit!r}")
        result = (result << 1) | bit
    return result


def is_watermark_enabled() -> bool:
    """Return whether watermarking is active for the current context / process."""
    override = _ACTIVE_ENABLED.get()
    if override is not None:
        return bool(override)
    raw = os.getenv("ACESTEP_WATERMARK_ENABLED", "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


@contextmanager
def watermark_context(
    code: Optional[int] = None,
    *,
    enabled: Optional[bool] = None,
) -> Iterator[None]:
    """Bind per-request watermark code and enablement flag for generation execution."""
    resolved = pack_code(code) if code is not None else None
    code_token = _ACTIVE_CODE.set(resolved)
    enabled_token = _ACTIVE_ENABLED.set(enabled)
    try:
        yield
    finally:
        _ACTIVE_CODE.reset(code_token)
        _ACTIVE_ENABLED.reset(enabled_token)


def _resolve_checkpoint(filename: str, card: str) -> str:
    """Prefer a pre-staged local checkpoint under checkpoints or AUDIOSEAL_CACHE_DIR if present."""
    for env_key in ("ACESTEP_CHECKPOINTS_DIR", "CHECKPOINTS_DIR", "AUDIOSEAL_CACHE_DIR"):
        root = os.getenv(env_key, "").strip()
        if not root:
            continue
        candidate = Path(root) / "audioseal" / filename
        if candidate.is_file() and candidate.stat().st_size > 0:
            return str(candidate)
    return card


def _require_torch() -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is required for AudioSeal watermarking")
    return torch


def _resolve_device(device: Optional[Any] = None) -> Any:
    t = _require_torch()
    if device is not None:
        return device
    return "cuda" if t.cuda.is_available() else "cpu"


def _module_device(model: Any, fallback: Any) -> Any:
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        first = next(iter(params_fn()), None)
        if first is not None and hasattr(first, "device"):
            return first.device
    return fallback


def get_generator(device: Optional[Any] = None) -> Any:
    """Return a lazy GPU-resident singleton for AudioSeal 16-bit generator (MIT)."""
    global _generator
    with _GENERATOR_LOCK:
        if _generator is None:
            from audioseal import AudioSeal

            target = _resolve_device(device)
            source = _resolve_checkpoint(GENERATOR_CHECKPOINT, GENERATOR_CARD)
            model = AudioSeal.load_generator(source, nbits=WATERMARK_NBITS)
            model = model.to(target)
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)
            _generator = model
        return _generator


def get_detector(device: Optional[Any] = None) -> Any:
    """Return a lazy GPU-resident singleton for AudioSeal 16-bit detector (MIT)."""
    global _detector
    with _DETECTOR_LOCK:
        if _detector is None:
            from audioseal import AudioSeal

            target = _resolve_device(device)
            source = _resolve_checkpoint(DETECTOR_CHECKPOINT, DETECTOR_CARD)
            model = AudioSeal.load_detector(source, nbits=WATERMARK_NBITS)
            model = model.to(target)
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)
            _detector = model
        return _detector


def reset_singletons() -> None:
    """Release cached generator/detector singletons (used by tests and cleanup)."""
    global _generator, _detector
    with _GENERATOR_LOCK:
        _generator = None
    with _DETECTOR_LOCK:
        _detector = None


def _align_length(tensor: Any, target_len: int) -> Any:
    """Trim or right-zero-pad the last dimension of ``tensor`` to ``target_len``."""
    cur_len = int(tensor.shape[-1])
    if cur_len == target_len:
        return tensor
    if cur_len > target_len:
        return tensor[..., :target_len]
    t = _require_torch()
    pad = target_len - cur_len
    nn_mod = getattr(t, "nn", None)
    functional = getattr(nn_mod, "functional", None) if nn_mod is not None else None
    if functional is not None and hasattr(functional, "pad"):
        return functional.pad(tensor, (0, pad))
    pad_shape = (*tensor.shape[:-1], pad)
    zeros = t.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
    return t.cat([tensor, zeros], dim=-1)


def _resample(wav: Any, orig_sr: int, new_sr: int) -> Any:
    """Resample ``[C, T]`` waveform tensor between ``orig_sr`` and ``new_sr``."""
    if orig_sr == new_sr:
        return wav
    try:
        import torchaudio

        return torchaudio.functional.resample(wav, orig_sr, new_sr)
    except ImportError:
        from scipy.signal import resample_poly

        t = _require_torch()
        g = math.gcd(orig_sr, new_sr)
        up = new_sr // g
        down = orig_sr // g
        arr = wav.detach().cpu().numpy()
        resampled = resample_poly(arr, up, down, axis=-1).astype("float32", copy=False)
        return t.from_numpy(resampled).to(device=wav.device, dtype=wav.dtype)


def _infer_residual_16k(
    generator: Any,
    x_16k: Any,
    msg_bits: Any,
    *,
    max_chunk_samples: int = DEFAULT_CHUNK_SAMPLES_16K,
    overlap_samples: int = CHUNK_OVERLAP_SAMPLES_16K,
) -> Any:
    """Compute 16 kHz residual watermark ``[C, T_16k]``, chunking long tracks cleanly."""
    t = _require_torch()
    total_len = int(x_16k.shape[-1])
    if max_chunk_samples <= 0 or total_len <= max_chunk_samples:
        wm = generator.get_watermark(x_16k.unsqueeze(1), message=msg_bits)
        return _align_length(wm.squeeze(1), total_len)

    ov = max(0, min(int(overlap_samples), max_chunk_samples // 4))
    step = max(1, max_chunk_samples - ov)
    out = t.zeros_like(x_16k)
    start = 0
    while start < total_len:
        end = min(total_len, start + max_chunk_samples)
        seg_len = end - start
        wm_seg = generator.get_watermark(
            x_16k[:, start:end].unsqueeze(1),
            message=msg_bits,
        )
        wm_seg = _align_length(wm_seg.squeeze(1), seg_len)
        if start == 0 or ov == 0:
            out[:, start:end] = wm_seg
        else:
            fade_len = min(ov, seg_len)
            ramp = t.linspace(0.0, 1.0, fade_len, device=wm_seg.device, dtype=wm_seg.dtype)
            fade_in = 0.5 * (1.0 - t.cos(ramp * math.pi))
            out[:, start : start + fade_len] = (
                out[:, start : start + fade_len] * (1.0 - fade_in) + wm_seg[:, :fade_len] * fade_in
            )
            if seg_len > fade_len:
                out[:, start + fade_len : end] = wm_seg[:, fade_len:]
        if end >= total_len:
            break
        start += step
    return out


def watermark_waveform(
    wav: Any,
    sample_rate: int = 48_000,
    *,
    code: Optional[int] = None,
    generator: Optional[Any] = None,
    alpha: float = 1.0,
    max_chunk_samples: int = DEFAULT_CHUNK_SAMPLES_16K,
    overlap_samples: int = CHUNK_OVERLAP_SAMPLES_16K,
) -> Any:
    """Embed a 16-bit AudioSeal residual watermark into a mono ``[T]`` or ``[C, T]`` tensor.

    Preserves 100% of audio above 8 kHz by resampling ONLY the 16 kHz watermark
    residual back to ``sample_rate`` and adding it to the original waveform.
    """
    t = _require_torch()
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive integer, got {sample_rate!r}")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError(f"alpha must be a finite non-negative number, got {alpha!r}")

    if wav.ndim == 1:
        squeeze_mono = True
        work = wav.unsqueeze(0)
    elif wav.ndim == 2:
        squeeze_mono = False
        work = wav
    else:
        raise ValueError(f"Expected 1D [T] or 2D [C, T] audio tensor, got shape {tuple(wav.shape)}")

    channels = int(work.shape[0])
    orig_len = int(work.shape[1])
    if channels == 0 or orig_len == 0:
        return wav.clone()

    resolved_code = pack_code(code)
    bits = code_to_bits(resolved_code)
    orig_device = work.device
    orig_dtype = work.dtype

    use_singleton = generator is None
    gen = get_generator() if use_singleton else generator
    model_device = _module_device(gen, orig_device)

    is_cuda_model = (
        t.cuda.is_available()
        and (
            getattr(model_device, "type", None) == "cuda"
            or (isinstance(model_device, str) and model_device.startswith("cuda"))
        )
    )
    wm_stream = _get_watermark_stream() if is_cuda_model else None
    stream_ctx = t.cuda.stream(wm_stream) if wm_stream is not None else nullcontext()

    with t.inference_mode():
        work_f32 = work.float()
        x_16k = _resample(work_f32, sample_rate, WATERMARK_SAMPLE_RATE)
        if int(x_16k.shape[-1]) == 0:
            return wav.clone()

        if use_singleton:
            with _GENERATOR_LOCK:
                _wait_current_stream(wm_stream)
                with stream_ctx:
                    x_16k_dev = (
                        x_16k.to(device=model_device, dtype=t.float32, non_blocking=True)
                        if wm_stream is not None
                        else x_16k.to(device=model_device, dtype=t.float32)
                    )
                    msg_bits = (
                        t.tensor(bits, dtype=t.int64, device=model_device)
                        .unsqueeze(0)
                        .expand(channels, WATERMARK_NBITS)
                        .contiguous()
                    )
                    wm_16k = _infer_residual_16k(
                        gen,
                        x_16k_dev,
                        msg_bits,
                        max_chunk_samples=max_chunk_samples,
                        overlap_samples=overlap_samples,
                    )
                    wm_16k = wm_16k.to(device=orig_device, dtype=t.float32)
                if wm_stream is not None:
                    wm_stream.synchronize()
        else:
            _wait_current_stream(wm_stream)
            with stream_ctx:
                x_16k_dev = (
                    x_16k.to(device=model_device, dtype=t.float32, non_blocking=True)
                    if wm_stream is not None
                    else x_16k.to(device=model_device, dtype=t.float32)
                )
                msg_bits = (
                    t.tensor(bits, dtype=t.int64, device=model_device)
                    .unsqueeze(0)
                    .expand(channels, WATERMARK_NBITS)
                    .contiguous()
                )
                wm_16k = _infer_residual_16k(
                    gen,
                    x_16k_dev,
                    msg_bits,
                    max_chunk_samples=max_chunk_samples,
                    overlap_samples=overlap_samples,
                )
                wm_16k = wm_16k.to(device=orig_device, dtype=t.float32)
            if wm_stream is not None:
                wm_stream.synchronize()

        wm_sr = _resample(wm_16k, WATERMARK_SAMPLE_RATE, sample_rate)
        wm_sr = _align_length(wm_sr, orig_len)
        if alpha != 1.0:
            wm_sr = wm_sr * float(alpha)

        watermarked = (work_f32 + wm_sr).clamp(-1.0, 1.0)
        if orig_dtype != t.float32:
            watermarked = watermarked.to(orig_dtype)
        if squeeze_mono:
            watermarked = watermarked.squeeze(0)
        return watermarked


def watermark_batch(
    wavs: Any,
    sample_rate: int = 48_000,
    *,
    code: Optional[int] = None,
    generator: Optional[Any] = None,
    alpha: float = 1.0,
) -> Any:
    """Watermark a ``[T]``, ``[C, T]``, or batched ``[B, C, T]`` audio tensor."""
    t = _require_torch()
    if wavs.ndim in (1, 2):
        return watermark_waveform(
            wavs,
            sample_rate=sample_rate,
            code=code,
            generator=generator,
            alpha=alpha,
        )
    if wavs.ndim != 3:
        raise ValueError(f"Expected 1D, 2D, or 3D audio tensor, got shape {tuple(wavs.shape)}")
    batch_size = int(wavs.shape[0])
    if batch_size == 0:
        return wavs.clone()
    items = [
        watermark_waveform(
            wavs[idx],
            sample_rate=sample_rate,
            code=code,
            generator=generator,
            alpha=alpha,
        )
        for idx in range(batch_size)
    ]
    return t.stack(items, dim=0)


def apply_active_watermark(wavs: Any, sample_rate: int = 48_000) -> Any:
    """Apply the active request's watermark context (no-op when explicitly disabled)."""
    if not is_watermark_enabled():
        return wavs
    return watermark_batch(wavs, sample_rate=sample_rate, code=_ACTIVE_CODE.get())


def detect_watermark(
    wav: Any,
    sample_rate: int = 48_000,
    *,
    detector: Optional[Any] = None,
    sample_sec: Optional[float] = 8.0,
    message_threshold: float = 0.5,
    detection_threshold: float = 0.5,
) -> dict[str, Any]:
    """Detect AudioSeal watermark probability and decode 16-bit code from audio tensor."""
    t = _require_torch()
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive integer, got {sample_rate!r}")

    wav_f32 = wav.float()
    if wav_f32.ndim == 1:
        mono = wav_f32.unsqueeze(0)
    elif wav_f32.ndim == 2:
        mono = wav_f32.mean(dim=0, keepdim=True)
    elif wav_f32.ndim == 3:
        if int(wav_f32.shape[0]) == 0:
            return {"detected": False, "probability": 0.0, "bits": [], "code": None}
        mono = wav_f32[0].mean(dim=0, keepdim=True)
    else:
        raise ValueError(f"Expected 1D, 2D, or 3D audio tensor, got shape {tuple(wav.shape)}")

    if int(mono.shape[-1]) == 0:
        return {"detected": False, "probability": 0.0, "bits": [], "code": None}

    if sample_sec is not None and sample_sec > 0:
        max_samples = max(1, int(round(float(sample_sec) * sample_rate)))
        if int(mono.shape[-1]) > max_samples:
            mono = mono[:, :max_samples]

    use_singleton = detector is None
    det = get_detector() if use_singleton else detector
    model_device = _module_device(det, mono.device)

    with t.inference_mode():
        x_16k = _resample(mono, sample_rate, WATERMARK_SAMPLE_RATE)
        x_16k_dev = x_16k.unsqueeze(0).to(device=model_device, dtype=t.float32)  # [1, 1, T_16k]
        if use_singleton:
            with _DETECTOR_LOCK:
                prob_tensor, msg_tensor = det.detect_watermark(
                    x_16k_dev,
                    message_threshold=message_threshold,
                    detection_threshold=detection_threshold,
                )
        else:
            prob_tensor, msg_tensor = det.detect_watermark(
                x_16k_dev,
                message_threshold=message_threshold,
                detection_threshold=detection_threshold,
            )

    prob = (
        float(prob_tensor)
        if isinstance(prob_tensor, (int, float))
        else float(prob_tensor.reshape(-1)[0].item())
    )
    raw_bits = [int(b) for b in msg_tensor.reshape(-1)[:WATERMARK_NBITS].tolist()]
    code = bits_to_code(raw_bits) if len(raw_bits) == WATERMARK_NBITS else None
    return {
        "detected": prob >= detection_threshold,
        "probability": prob,
        "bits": raw_bits,
        "code": code,
    }
