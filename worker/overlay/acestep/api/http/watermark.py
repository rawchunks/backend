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
from dataclasses import dataclass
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
PIPELINE_CHUNK_MAX_SAMPLES_16K = 65 * WATERMARK_SAMPLE_RATE
CHUNK_OVERLAP_SAMPLES_16K = 8_000  # 0.5s at 16 kHz; exact multiple of SEANet hop 320

_GENERATOR_LOCK = RLock()
_DETECTOR_LOCK = RLock()
_RESAMPLER_LOCK = RLock()
_RESAMPLER_CACHE: dict[tuple[int, int, str, str], Any] = {}
_WATERMARK_STREAM: Any = None
_generator: Any = None
_detector: Any = None


@dataclass
class _ChunkWatermarkPipeline:
    """Per-decode state coordinating async AudioSeal overlap with chunked VAE decode."""

    sample_rate: int = 48_000
    code: Optional[int] = None
    alpha: float = 1.0
    applied: bool = False


_ACTIVE_CHUNK_PIPELINE: ContextVar[Optional[_ChunkWatermarkPipeline]] = ContextVar(
    "acestep_chunk_watermark_pipeline",
    default=None,
)


def _is_cuda_device(device: Any) -> bool:
    if torch is None or not torch.cuda.is_available():
        return False
    return getattr(device, "type", None) == "cuda" or (
        isinstance(device, str) and device.startswith("cuda")
    )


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


@contextmanager
def chunk_watermark_pipeline_context(
    sample_rate: int = 48_000,
    *,
    code: Optional[int] = None,
    alpha: float = 1.0,
) -> Iterator[_ChunkWatermarkPipeline]:
    """Enable async chunk-by-chunk AudioSeal pipelining during tiled GPU VAE decode."""
    resolved_code = _ACTIVE_CODE.get() if code is None else pack_code(code)
    state = _ChunkWatermarkPipeline(
        sample_rate=int(sample_rate),
        code=resolved_code,
        alpha=float(alpha),
        applied=False,
    )
    token = _ACTIVE_CHUNK_PIPELINE.set(state)
    try:
        yield state
    finally:
        _ACTIVE_CHUNK_PIPELINE.reset(token)


def get_active_chunk_watermark_pipeline() -> Optional[_ChunkWatermarkPipeline]:
    """Return active chunk watermark pipeline state when enabled in this context."""
    state = _ACTIVE_CHUNK_PIPELINE.get()
    if state is None or not is_watermark_enabled():
        return None
    return state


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
    """Release cached generator/detector/resampler singletons (used by tests and cleanup)."""
    global _generator, _detector
    with _GENERATOR_LOCK:
        _generator = None
    with _DETECTOR_LOCK:
        _detector = None
    with _RESAMPLER_LOCK:
        _RESAMPLER_CACHE.clear()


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


def _get_cached_resampler(torchaudio_mod: Any, orig_sr: int, new_sr: int, device: Any, dtype: Any) -> Any:
    """Cache GPU-resident Kaiser-sinc Resample modules to avoid per-chunk filter rebuilds."""
    transforms_mod = getattr(torchaudio_mod, "transforms", None)
    resample_cls = getattr(transforms_mod, "Resample", None) if transforms_mod is not None else None
    if resample_cls is None:
        return None
    key = (int(orig_sr), int(new_sr), str(device), str(dtype))
    cached = _RESAMPLER_CACHE.get(key)
    if cached is not None:
        return cached
    with _RESAMPLER_LOCK:
        cached = _RESAMPLER_CACHE.get(key)
        if cached is not None:
            return cached
        resampler = resample_cls(orig_freq=int(orig_sr), new_freq=int(new_sr), dtype=dtype)
        resampler = resampler.to(device=device)
        resampler.eval()
        _RESAMPLER_CACHE[key] = resampler
        return resampler


def _resample(wav: Any, orig_sr: int, new_sr: int) -> Any:
    """Resample ``[C, T]`` waveform tensor between ``orig_sr`` and ``new_sr``."""
    if orig_sr == new_sr:
        return wav
    try:
        import torchaudio

        resampler = _get_cached_resampler(torchaudio, orig_sr, new_sr, wav.device, wav.dtype)
        if resampler is not None:
            return resampler(wav)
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

    is_cuda_model = _is_cuda_device(model_device)
    is_cuda_input = _is_cuda_device(orig_device)
    wm_stream = _get_watermark_stream() if is_cuda_model else None
    stream_ctx = t.cuda.stream(wm_stream) if wm_stream is not None else nullcontext()

    def _run_on_stream(work_f32: Any) -> Any:
        caller_stream = (
            t.cuda.current_stream()
            if wm_stream is not None and hasattr(t.cuda, "current_stream")
            else None
        )
        if wm_stream is not None and caller_stream is not None:
            wm_stream.wait_stream(caller_stream)
            if is_cuda_input and hasattr(work_f32, "record_stream"):
                work_f32.record_stream(wm_stream)
        with stream_ctx:
            work_dev = (
                work_f32.to(device=model_device, dtype=t.float32, non_blocking=True)
                if wm_stream is not None
                else work_f32.to(device=model_device, dtype=t.float32)
            )
            x_16k_dev = _resample(work_dev, sample_rate, WATERMARK_SAMPLE_RATE)
            if int(x_16k_dev.shape[-1]) == 0:
                return wav.clone()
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
            wm_sr_dev = _resample(wm_16k, WATERMARK_SAMPLE_RATE, sample_rate)
            wm_sr_dev = _align_length(wm_sr_dev, orig_len)
            if alpha != 1.0:
                wm_sr_dev = wm_sr_dev * float(alpha)
            watermarked_dev = (work_dev + wm_sr_dev).clamp(-1.0, 1.0)
            if orig_dtype != t.float32:
                watermarked_dev = watermarked_dev.to(orig_dtype)
            out_t = (
                watermarked_dev
                if is_cuda_input and str(model_device) == str(orig_device)
                else watermarked_dev.to(device=orig_device)
            )
            done_event = None
            if wm_stream is not None and hasattr(t.cuda, "Event"):
                done_event = t.cuda.Event()
                done_event.record(wm_stream)
        if wm_stream is not None:
            if is_cuda_input and done_event is not None and caller_stream is not None:
                caller_stream.wait_event(done_event)
                if hasattr(out_t, "record_stream"):
                    out_t.record_stream(caller_stream)
            elif done_event is not None:
                done_event.synchronize()
            else:
                wm_stream.synchronize()
        return out_t

    with t.inference_mode():
        work_f32 = work.float()
        if wm_stream is not None:
            if use_singleton:
                with _GENERATOR_LOCK:
                    watermarked = _run_on_stream(work_f32)
            else:
                watermarked = _run_on_stream(work_f32)
            if squeeze_mono and watermarked.ndim == 2:
                watermarked = watermarked.squeeze(0)
            return watermarked

        x_16k = _resample(work_f32, sample_rate, WATERMARK_SAMPLE_RATE)
        if int(x_16k.shape[-1]) == 0:
            return wav.clone()
        if use_singleton:
            with _GENERATOR_LOCK:
                x_16k_dev = x_16k.to(device=model_device, dtype=t.float32)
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
        else:
            x_16k_dev = x_16k.to(device=model_device, dtype=t.float32)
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


def launch_chunk_watermark_async(
    wav_chunk: Any,
    sample_rate: int = 48_000,
    *,
    trim_start: int = 0,
    trim_end: Optional[int] = None,
    code: Optional[int] = None,
    alpha: float = 1.0,
    clamp: bool = False,
) -> tuple[Any, Any]:
    """Enqueue AudioSeal residual watermarking for one decoded ``[B, C, T_win]`` VAE chunk on ``_WATERMARK_STREAM``.

    Returns ``(watermarked_core_gpu, done_event)`` without synchronizing the host CPU so
    the caller's CUDA stream can immediately decode the next VAE chunk in parallel.
    """
    t = _require_torch()
    if wav_chunk.ndim != 3:
        raise ValueError(f"Expected 3D [B, C, T] chunk tensor, got shape {tuple(wav_chunk.shape)}")
    bsz, channels, orig_len = (int(wav_chunk.shape[0]), int(wav_chunk.shape[1]), int(wav_chunk.shape[2]))
    end_idx = orig_len if trim_end is None else min(orig_len, int(trim_end))
    start_idx = max(0, min(end_idx, int(trim_start)))
    core_len = end_idx - start_idx
    if bsz == 0 or channels == 0 or core_len <= 0:
        return wav_chunk[:, :, start_idx:end_idx], None

    resolved_code = pack_code(code)
    bits = code_to_bits(resolved_code)
    orig_device = wav_chunk.device
    orig_dtype = wav_chunk.dtype
    gen = get_generator()
    model_device = _module_device(gen, orig_device)
    wm_stream = _get_watermark_stream()
    if wm_stream is None or not _is_cuda_device(orig_device):
        # Non-CUDA fallback: run synchronously and return trimmed core.
        full_wm = watermark_batch(wav_chunk, sample_rate=sample_rate, code=resolved_code, generator=gen, alpha=alpha)
        return full_wm[:, :, start_idx:end_idx], None

    caller_stream = t.cuda.current_stream()
    with t.inference_mode():
        with _GENERATOR_LOCK:
            wm_stream.wait_stream(caller_stream)
            if hasattr(wav_chunk, "record_stream"):
                wav_chunk.record_stream(wm_stream)
            with t.cuda.stream(wm_stream):
                flat = wav_chunk.reshape(bsz * channels, orig_len).to(
                    device=model_device, dtype=t.float32, non_blocking=True
                )
                x_16k = _resample(flat, sample_rate, WATERMARK_SAMPLE_RATE)
                if int(x_16k.shape[-1]) == 0:
                    core_out = wav_chunk[:, :, start_idx:end_idx]
                else:
                    msg_bits = (
                        t.tensor(bits, dtype=t.int64, device=model_device)
                        .unsqueeze(0)
                        .expand(bsz * channels, WATERMARK_NBITS)
                        .contiguous()
                    )
                    wm_16k = _infer_residual_16k(
                        gen,
                        x_16k,
                        msg_bits,
                        max_chunk_samples=PIPELINE_CHUNK_MAX_SAMPLES_16K,
                        overlap_samples=CHUNK_OVERLAP_SAMPLES_16K,
                    )
                    wm_sr = _align_length(_resample(wm_16k, WATERMARK_SAMPLE_RATE, sample_rate), orig_len)
                    if alpha != 1.0:
                        wm_sr = wm_sr * float(alpha)
                    core_flat = flat[:, start_idx:end_idx] + wm_sr[:, start_idx:end_idx]
                    if clamp:
                        core_flat = core_flat.clamp(-1.0, 1.0)
                    core_out = core_flat.reshape(bsz, channels, core_len)
                    if orig_dtype != t.float32:
                        core_out = core_out.to(orig_dtype)
                    if str(model_device) != str(orig_device):
                        core_out = core_out.to(device=orig_device, non_blocking=True)
                done_event = t.cuda.Event()
                done_event.record(wm_stream)
    return core_out, done_event


def finish_chunk_watermark_async(chunks_and_events: Sequence[tuple[Any, Any]]) -> Any:
    """Order the caller's CUDA stream after all async watermark chunks and concatenate them."""
    t = _require_torch()
    if not chunks_and_events:
        raise ValueError("finish_chunk_watermark_async requires at least one chunk")
    caller_stream = (
        t.cuda.current_stream()
        if t.cuda.is_available() and hasattr(t.cuda, "current_stream")
        else None
    )
    cores: list[Any] = []
    last_event = None
    for core, event in chunks_and_events:
        cores.append(core)
        if event is not None:
            last_event = event
    if caller_stream is not None:
        if last_event is not None:
            caller_stream.wait_event(last_event)
        for core in cores:
            if hasattr(core, "record_stream"):
                core.record_stream(caller_stream)
    return cores[0] if len(cores) == 1 else t.cat(cores, dim=-1)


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
    channels = int(wavs.shape[1])
    orig_len = int(wavs.shape[2])
    if batch_size == 0 or channels == 0 or orig_len == 0:
        return wavs.clone()
    # Vectorize [B, C, T] -> [B*C, T] on real PyTorch tensors so multi-take batches
    # run in a single fused AudioSeal + resample GPU pass on _WATERMARK_STREAM.
    tensor_cls = getattr(t, "Tensor", None)
    if tensor_cls is not None and isinstance(wavs, tensor_cls):
        flat = wavs.reshape(batch_size * channels, orig_len)
        wm_flat = watermark_waveform(
            flat,
            sample_rate=sample_rate,
            code=code,
            generator=generator,
            alpha=alpha,
        )
        return wm_flat.reshape(batch_size, channels, orig_len)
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
