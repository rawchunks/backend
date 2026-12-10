"""Self-hosted ML voice verification and watermark detection microservice.

Models (100% commercial-safe MIT / Apache-2.0 / Clean-Room):
  - Silero VAD v6.3 ONNX (MIT)
  - Speaker encoder: clean-room redimnet2_clean.onnx + tidyvoice_nap_192.npy (or PalabraAI/redimnet2 b6-vox2-lm ONNX, 192-d, 16 kHz)
  - lab260/Spectra-AASIST3 ONNX (Apache-2.0)
  - Meta audioseal 0.2.1 detector (MIT, 16-bit)
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import json
import logging
import math
import os
import tempfile
import wave
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import miniaudio
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from scipy.io import wavfile
from scipy.ndimage import median_filter
from scipy.signal import resample_poly, stft

log = logging.getLogger("verify")

SR_TARGET = 16000
ENCODER_DEFAULT = "redimnet2-b6-vox2-lm"
ENCODER_CLEAN = "redimnet2-clean"
ENCODER_VARIANT_DEFAULT = "b6-vox2-lm"
ENCODER_VARIANT_CLEAN = "clean"
CLEAN_ENCODER_FILENAME = "redimnet2_clean.onnx"
CLEAN_NAP_FILENAME = "tidyvoice_nap_192.npy"
EMBED_DIM = 192
MAX_AUDIO_BYTES = 250 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
MAX_CONCURRENT_INFERENCE = 2
_ZERO_BLOCK = b"\x00" * (1024 * 1024)

VAD_WINDOW_SAMPLES = 512
VAD_CONTEXT_SAMPLES = 64
VAD_DEFAULT_THRESHOLD = 0.40
VAD_DEFAULT_MIN_SPEECH_MS = 250
VAD_DEFAULT_MIN_SILENCE_MS = 300
VAD_DEFAULT_SPEECH_PAD_MS = 30

SPECTRA_PREEMPH_COEFF = 0.97
SPECTRA_WINDOW_SAMPLES = 64600

WATERMARK_BITS = 16
MAX_EMBED_WINDOWS = 16
MAX_EMBED_BATCH = 4

DEFAULT_COSINE_PASS = 0.50
DEFAULT_COSINE_BORDERLINE = 0.35
DEFAULT_UAS_PASS = 2.50
DEFAULT_UAS_BORDERLINE = 1.50
DEFAULT_SPOOF_THRESHOLD = 0.50
DEFAULT_ISOLATION_THRESHOLD = 0.25


class VadRunner(Protocol):
    def frame_probabilities(self, audio: np.ndarray, sr: int = SR_TARGET) -> list[float]: ...


class EncoderRunner(Protocol):
    def embed(self, windows: list[np.ndarray]) -> np.ndarray: ...


class SpoofRunner(Protocol):
    def score_bonafide(self, audio: np.ndarray) -> float: ...


class WatermarkRunner(Protocol):
    def detect(self, audio: np.ndarray, threshold: float = 0.5) -> tuple[float, list[int]]: ...


@dataclass
class ModelRegistry:
    vad: VadRunner | None = None
    encoder: EncoderRunner | None = None
    spoof: SpoofRunner | None = None
    watermark: WatermarkRunner | None = None
    encoder_name: str = ENCODER_DEFAULT
    encoder_variant: str = ENCODER_VARIANT_DEFAULT
    commercial_clean: bool = False
    dim: int = EMBED_DIM
    nap_matrix: np.ndarray | None = None

    def status(self) -> dict[str, bool]:
        return {
            "vad": self.vad is not None,
            "encoder": self.encoder is not None,
            "spoof": self.spoof is not None,
            "watermark": self.watermark is not None,
        }

    def ready(self) -> bool:
        return all(self.status().values())


ORTHOGONAL_GATES: tuple[str, str, str] = ("watermark", "antispoof", "speaker")


def zero_array(arr: np.ndarray | None) -> None:
    if arr is None:
        return
    if isinstance(arr, np.ndarray) and arr.flags.writeable:
        arr.fill(0)


def _zero_arrays(items: list[np.ndarray | None]) -> None:
    for arr in items:
        zero_array(arr)


def _round4(value: float) -> float:
    return round(float(value), 4)


def _round3(value: float) -> float:
    return round(float(value), 3)


def _positive_finite(name: str, value: float, *, minimum: float = 0.0, maximum: float | None = None) -> float:
    val = float(value)
    if not math.isfinite(val) or val < minimum or (maximum is not None and val > maximum):
        raise HTTPException(status_code=400, detail=f"Invalid parameter: {name}")
    return val


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / max(norm, 1e-12)).astype(np.float32, copy=True)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32, copy=True)


def load_nap_matrix(
    path: Path | str | None = None,
    *,
    models_dir: Path | None = None,
) -> np.ndarray | None:
    """Load optional TidyVoice 2026 Nuisance Attribute Projection (192x192) matrix from VERIFY_MODELS_DIR."""
    if path is not None:
        p = Path(str(path))
    else:
        base_dir = models_dir if models_dir is not None else Path(os.getenv("VERIFY_MODELS_DIR") or "/app/models")
        candidates = (
            base_dir / "tidyvoice_nap_192.npy",
            base_dir / "nap_matrix.npy",
            base_dir / "nap_matrix.json",
        )
        p = next((c for c in candidates if c.is_file()), None)
        if p is None:
            return None
    if not p.is_file():
        return None
    if p.suffix.lower() == ".npy":
        matrix = np.asarray(np.load(str(p), allow_pickle=False), dtype=np.float32)
    elif p.suffix.lower() == ".json":
        parsed = json.loads(p.read_text(encoding="utf-8"))
        matrix = np.asarray(parsed, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported NAP matrix format: {p.suffix}")
    if matrix.shape != (EMBED_DIM, EMBED_DIM) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"NAP matrix must be finite ({EMBED_DIM}, {EMBED_DIM}), got {matrix.shape}")
    return np.ascontiguousarray(matrix, dtype=np.float32)


def apply_nap_projection(vectors: np.ndarray, nap_matrix: np.ndarray | None) -> np.ndarray:
    """Apply optional TidyVoice 2026 NAP linear subspace projection and re-normalize to unit sphere."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    if nap_matrix is None:
        return l2_normalize(arr)
    proj_mat = np.asarray(nap_matrix, dtype=np.float32)
    if proj_mat.shape != (EMBED_DIM, EMBED_DIM):
        raise ValueError(f"Expected NAP matrix shape ({EMBED_DIM}, {EMBED_DIM}), got {proj_mat.shape}")
    if arr.ndim == 1:
        projected = proj_mat @ arr
    else:
        projected = arr @ proj_mat.T
    return l2_normalize(projected)


def peak_normalize(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    peak = float(np.max(np.abs(arr)))
    if not math.isfinite(peak) or peak <= 1e-6:
        return arr.copy()
    return (arr * (target_peak / peak)).astype(np.float32, copy=True)


def preemphasis(audio: np.ndarray, coeff: float = SPECTRA_PREEMPH_COEFF) -> np.ndarray:
    """Exact preemphasis matching lab260/Spectra-AASIST3 (y[0]=x[0]; y[i]=x[i]-0.97*x[i-1])."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    y = x.copy()
    if y.shape[0] > 1:
        y[1:] = x[1:] - coeff * x[:-1]
    return y


def pad_fixed(audio: np.ndarray, target_len: int = SPECTRA_WINDOW_SAMPLES) -> np.ndarray:
    """Deterministic first-64,600 sample window; tile-repeat when shorter."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = int(x.shape[0])
    if n == 0:
        return np.zeros(target_len, dtype=np.float32)
    if n >= target_len:
        return x[:target_len].copy()
    reps = target_len // n + 1
    return np.tile(x, reps)[:target_len].astype(np.float32, copy=True)


def sigmoid(value: float) -> float:
    clamped = max(-60.0, min(60.0, float(value)))
    return 1.0 / (1.0 + math.exp(-clamped))


def bits_to_code(bits: list[int]) -> int:
    """Reconstruct MSB-first 16-bit integer matching worker-watermark bit packing."""
    if len(bits) != WATERMARK_BITS:
        raise ValueError(f"Expected {WATERMARK_BITS} watermark bits, got {len(bits)}")
    code = 0
    for bit in bits:
        code = (code << 1) | (int(bit) & 1)
    return code


def _resample_to_16k(mono: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR_TARGET:
        return np.ascontiguousarray(mono, dtype=np.float32)
    divisor = math.gcd(SR_TARGET, sr)
    up = SR_TARGET // divisor
    down = sr // divisor
    return np.ascontiguousarray(resample_poly(mono, up, down), dtype=np.float32)


def _secure_unlink(path: Path | str | None) -> None:
    if path is None:
        return
    p = str(path)
    try:
        size = os.path.getsize(p)
        if size > 0:
            with open(p, "r+b") as handle:
                remaining = size
                while remaining > 0:
                    step = min(remaining, len(_ZERO_BLOCK))
                    handle.write(_ZERO_BLOCK[:step])
                    remaining -= step
                handle.flush()
    except OSError as exc:
        log.debug("zero_unlink overwrite skipped for %s: %s", p, exc)
    try:
        os.unlink(p)
    except OSError as exc:
        log.debug("zero_unlink remove skipped for %s: %s", p, exc)


def _pcm_int_to_float32(raw_frames: bytes, channels: int, sampwidth: int) -> np.ndarray:
    frame_bytes = channels * sampwidth
    usable = (len(raw_frames) // frame_bytes) * frame_bytes
    if usable <= 0:
        raise ValueError("Empty audio stream")
    view = memoryview(raw_frames)[:usable]
    if sampwidth == 1:
        raw = np.frombuffer(view, dtype=np.uint8).reshape(-1, channels)
        return ((raw.astype(np.float32) - 128.0) / 128.0).astype(np.float32, copy=False)
    if sampwidth == 2:
        raw = np.frombuffer(view, dtype="<i2").reshape(-1, channels)
        return (raw.astype(np.float32) / 32768.0).astype(np.float32, copy=False)
    if sampwidth == 3:
        raw = np.frombuffer(view, dtype=np.uint8).reshape(-1, channels, 3)
        padded = np.zeros((raw.shape[0], channels, 4), dtype=np.uint8)
        pcm32: np.ndarray | None = None
        try:
            padded[:, :, 1:4] = raw
            pcm32 = padded.view("<i4").reshape(-1, channels) >> 8
            return (pcm32.astype(np.float32) / 8388608.0).astype(np.float32, copy=False)
        finally:
            _zero_arrays([padded, pcm32])
    if sampwidth == 4:
        raw = np.frombuffer(view, dtype="<i4").reshape(-1, channels)
        return (raw.astype(np.float32) / 2147483648.0).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported WAV sample width: {sampwidth}")


def _wavfile_array_to_float32(arr: np.ndarray, max_frames: int | None) -> np.ndarray:
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim != 2 or arr.shape[1] <= 0:
        raise ValueError("Unsupported WAV channel layout")
    if max_frames is not None and arr.shape[0] > max_frames:
        arr = arr[:max_frames]
    if arr.shape[0] == 0:
        raise ValueError("Empty audio stream")
    if arr.dtype == np.uint8:
        return ((arr.astype(np.float32) - 128.0) / 128.0).astype(np.float32, copy=False)
    if arr.dtype == np.int16:
        return (arr.astype(np.float32) / 32768.0).astype(np.float32, copy=False)
    if arr.dtype == np.int32:
        return (arr.astype(np.float32) / 2147483648.0).astype(np.float32, copy=False)
    if np.issubdtype(arr.dtype, np.floating):
        return arr.astype(np.float32, copy=True)
    raise ValueError(f"Unsupported WAV dtype: {arr.dtype}")


def _read_wav_float32(
    source: bytes | bytearray | memoryview | os.PathLike[str] | str,
    max_sec: float | None = None,
) -> tuple[np.ndarray, int]:
    is_bytes = isinstance(source, (bytes, bytearray, memoryview))
    if is_bytes and len(source) == 0:
        raise ValueError("Empty audio file")

    try:
        wave_input: Any = io.BytesIO(source) if is_bytes else str(source)
        with wave.open(wave_input, "rb") as wf:
            sr = int(wf.getframerate())
            channels = int(wf.getnchannels())
            sampwidth = int(wf.getsampwidth())
            total_frames = int(wf.getnframes())
            if sr <= 0 or channels <= 0:
                raise ValueError("Empty audio stream")
            frames_to_read = (
                max(1, int(math.ceil(max_sec * sr)))
                if max_sec is not None
                else total_frames
            )
            if frames_to_read <= 0:
                raise ValueError("Empty audio stream")
            raw_frames = wf.readframes(frames_to_read)
        audio = _pcm_int_to_float32(raw_frames, channels, sampwidth)
        return audio, sr
    except wave.Error as exc:
        log.debug("stdlib wave decode fell through to scipy wavfile: %s", exc)
    except EOFError as exc:
        raise ValueError("Truncated or corrupt WAV audio") from exc

    raw_data: np.ndarray | None = None
    try:
        scipy_input: Any = io.BytesIO(source) if is_bytes else str(source)
        sr_raw, raw_data = wavfile.read(scipy_input)
        sr = int(sr_raw)
        if sr <= 0:
            raise ValueError("Empty audio stream")
        max_frames = max(1, int(math.ceil(max_sec * sr))) if max_sec is not None else None
        audio = _wavfile_array_to_float32(raw_data, max_frames)
        return audio, sr
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Unsupported or corrupt WAV audio: {exc}") from exc
    finally:
        zero_array(raw_data)


def _peek_header(
    source: bytes | bytearray | memoryview | os.PathLike[str] | str,
    size: int = 12,
) -> bytes:
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source[:size])
    try:
        with open(os.fspath(source), "rb") as handle:
            return handle.read(size)
    except OSError as exc:
        raise ValueError(f"Unable to read audio file: {exc}") from exc


def _read_miniaudio_float32(
    source: bytes | bytearray | memoryview | os.PathLike[str] | str,
    max_sec: float | None = None,
) -> tuple[np.ndarray, int]:
    """Stream-decode FLAC, MP3, OGG Vorbis, or WAV at native rate via MIT miniaudio."""
    ffi = miniaudio.ffi
    lib = miniaudio.lib
    is_bytes = isinstance(source, (bytes, bytearray, memoryview))
    raw_bytes: bytes | None = None
    decoder = ffi.new("ma_decoder *")
    cfg = lib.ma_decoder_config_init(miniaudio.SampleFormat.FLOAT32.value, 0, 0)

    if is_bytes:
        raw_bytes = source if isinstance(source, bytes) else bytes(source)
        if not raw_bytes:
            raise ValueError("Empty audio file")
        rc = lib.ma_decoder_init_memory(raw_bytes, len(raw_bytes), ffi.addressof(cfg), decoder)
    else:
        path_bytes = os.fsencode(os.fspath(source))
        rc = lib.ma_decoder_init_file(path_bytes, ffi.addressof(cfg), decoder)

    if rc != lib.MA_SUCCESS:
        raise ValueError("Unsupported or corrupt audio file")

    chunk_frames = 4096
    scratch: np.ndarray | None = None
    chunks: list[np.ndarray] = []
    try:
        sr = int(decoder.outputSampleRate)
        channels = int(decoder.outputChannels)
        if sr <= 0 or channels <= 0:
            raise ValueError("Empty audio stream")
        max_frames = max(1, int(math.ceil(max_sec * sr))) if max_sec is not None else None
        scratch = np.empty((chunk_frames, channels), dtype=np.float32)
        buf_ptr = ffi.cast("void *", ffi.from_buffer(scratch))
        frames_read = ffi.new("ma_uint64 *")
        total_frames = 0

        while True:
            if max_frames is not None:
                remaining = max_frames - total_frames
                if remaining <= 0:
                    break
                want = min(chunk_frames, remaining)
            else:
                want = chunk_frames

            res = lib.ma_decoder_read_pcm_frames(decoder, buf_ptr, want, frames_read)
            n_read = int(frames_read[0])
            if res == lib.MA_SUCCESS:
                if n_read <= 0:
                    break
                chunks.append(scratch[:n_read].copy())
                total_frames += n_read
            elif res == lib.MA_AT_END:
                if n_read > 0:
                    chunks.append(scratch[:n_read].copy())
                    total_frames += n_read
                break
            else:
                raise ValueError("Corrupt or truncated audio stream")

        if not chunks or total_frames <= 0:
            raise ValueError("Empty audio stream")
        if len(chunks) == 1:
            return chunks.pop(), sr
        return np.concatenate(chunks, axis=0), sr
    finally:
        lib.ma_decoder_uninit(decoder)
        zero_array(scratch)
        if chunks:
            _zero_arrays(chunks)
        del raw_bytes


def _read_audio_float32(
    source: bytes | bytearray | memoryview | os.PathLike[str] | str,
    max_sec: float | None = None,
) -> tuple[np.ndarray, int]:
    header = _peek_header(source, 12)
    if not header:
        raise ValueError("Empty audio file")
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return _read_wav_float32(source, max_sec=max_sec)
    return _read_miniaudio_float32(source, max_sec=max_sec)


def decode_audio_16k_mono(
    source: bytes | bytearray | memoryview | os.PathLike[str] | str,
    max_sec: float | None = None,
) -> np.ndarray:
    """Decode WAV, FLAC, MP3, or OGG Vorbis bytes or file path to writable 16 kHz mono float32 waveform."""
    audio, sr = _read_audio_float32(source, max_sec=max_sec)
    mono: np.ndarray | None = None
    try:
        mono = audio.mean(axis=1, dtype=np.float32)
    finally:
        zero_array(audio)

    if max_sec is not None:
        limit = max(1, int(math.ceil(max_sec * sr)))
        if mono.shape[0] > limit:
            trimmed = mono[:limit].copy()
            zero_array(mono)
            mono = trimmed

    if sr == SR_TARGET:
        resampled = np.ascontiguousarray(mono, dtype=np.float32)
        if resampled is not mono:
            zero_array(mono)
    else:
        resampled = _resample_to_16k(mono, sr)
        zero_array(mono)

    if max_sec is not None:
        max_samples = max(1, int(math.ceil(max_sec * SR_TARGET)))
        if resampled.shape[0] > max_samples:
            trimmed = resampled[:max_samples].copy()
            zero_array(resampled)
            resampled = trimmed

    if resampled.size == 0 or not np.all(np.isfinite(resampled)):
        zero_array(resampled)
        raise ValueError("Decoded audio contains invalid samples")
    return resampled


def extract_speech_segments(
    probs: list[float],
    total_samples: int,
    *,
    sampling_rate: int = SR_TARGET,
    threshold: float = VAD_DEFAULT_THRESHOLD,
    min_speech_duration_ms: int = VAD_DEFAULT_MIN_SPEECH_MS,
    min_silence_duration_ms: int = VAD_DEFAULT_MIN_SILENCE_MS,
    speech_pad_ms: int = VAD_DEFAULT_SPEECH_PAD_MS,
) -> list[tuple[int, int]]:
    """Silero VAD v6.3 hysteresis speech segment extraction."""
    if not probs or total_samples <= 0:
        return []

    window = VAD_WINDOW_SAMPLES
    neg_threshold = max(threshold - 0.15, 0.01)
    min_speech_samples = int(round(sampling_rate * min_speech_duration_ms / 1000.0))
    min_silence_samples = int(round(sampling_rate * min_silence_duration_ms / 1000.0))
    speech_pad_samples = int(round(sampling_rate * speech_pad_ms / 1000.0))

    triggered = False
    temp_end = 0
    current_start = 0
    raw_segments: list[tuple[int, int]] = []

    for idx, prob in enumerate(probs):
        cur_sample = idx * window
        if prob >= threshold and temp_end:
            temp_end = 0
        if prob >= threshold and not triggered:
            triggered = True
            current_start = cur_sample
            continue
        if prob < neg_threshold and triggered:
            if not temp_end:
                temp_end = cur_sample
            if cur_sample - temp_end >= min_silence_samples:
                if temp_end - current_start >= min_speech_samples:
                    raw_segments.append((current_start, temp_end))
                triggered = False
                temp_end = 0

    if triggered:
        end_sample = temp_end if temp_end > current_start else total_samples
        if end_sample - current_start >= min_speech_samples:
            raw_segments.append((current_start, min(end_sample, total_samples)))

    if not raw_segments:
        return []

    padded: list[tuple[int, int]] = []
    for start, end in raw_segments:
        p_start = max(0, start - speech_pad_samples)
        p_end = min(total_samples, end + speech_pad_samples)
        if padded and p_start <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], p_end))
        else:
            padded.append((p_start, p_end))
    return padded


def collect_active_audio(audio: np.ndarray, segments: list[tuple[int, int]]) -> np.ndarray:
    if not segments:
        return np.zeros(0, dtype=np.float32)
    pieces = [audio[s:e] for s, e in segments if e > s]
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(pieces).astype(np.float32, copy=True)


def compute_accompaniment_ratio(audio: np.ndarray, sr: int = SR_TARGET) -> float:
    """Measure non-vocal accompaniment energy using out-of-band power, flatness, and HPR."""
    if audio.size < 1024:
        return 0.0

    freqs, _, zxx = stft(audio, fs=sr, window="hann", nperseg=1024, noverlap=768, boundary=None)
    mag = np.abs(zxx).astype(np.float32)
    if mag.shape[1] == 0:
        return 0.0

    power = mag * mag
    frame_energy = power.sum(axis=0)
    peak_energy = float(np.max(frame_energy))
    if not math.isfinite(peak_energy) or peak_energy <= 1e-10:
        return 0.0

    active_mask = frame_energy >= peak_energy * 1e-4
    active_mag = mag[:, active_mask]
    active_pow = power[:, active_mask]
    if active_pow.shape[1] == 0:
        return 0.0

    band_all = freqs >= 20.0
    total_pow = float(np.sum(active_pow[band_all]))
    if total_pow <= 1e-12:
        return 0.0

    sub_band = (freqs >= 20.0) & (freqs < 100.0)
    high_band = freqs > 4500.0
    sub_ratio = float(np.sum(active_pow[sub_band])) / total_pow
    high_ratio = float(np.sum(active_pow[high_band])) / total_pow
    out_band_ratio = min(1.0, sub_ratio + high_ratio)

    spec_band = (freqs >= 20.0) & (freqs <= 7600.0)
    band_pow = np.maximum(active_pow[spec_band], 1e-12)
    geo_mean = np.exp(np.mean(np.log(band_pow), axis=0))
    arith_mean = np.mean(band_pow, axis=0)
    flatness = float(np.median(geo_mean / np.maximum(arith_mean, 1e-12)))

    n_frames = active_mag.shape[1]
    perc_outside = 0.0
    if n_frames >= 5:
        t_win = min(17, n_frames if n_frames % 2 == 1 else n_frames - 1)
        t_win = max(3, t_win)
        h_mag = median_filter(active_mag, size=(1, t_win))
        p_mag = median_filter(active_mag, size=(17, 1))
        h_pow = h_mag * h_mag
        p_pow = p_mag * p_mag
        outside_vocal = (freqs < 110.0) | (freqs > 4200.0)
        denom = float(np.sum(h_pow[band_all]) + np.sum(p_pow[band_all]))
        if denom > 1e-12:
            perc_outside = float(np.sum(p_pow[outside_vocal & band_all])) / denom

    combined = max(
        out_band_ratio,
        0.65 * out_band_ratio + 0.35 * min(1.0, flatness * 1.5 + perc_outside * 0.8),
    )
    return float(np.clip(combined, 0.0, 1.0))


def slice_windows(
    audio: np.ndarray,
    *,
    sr: int = SR_TARGET,
    window_sec: float = 4.0,
    hop_sec: float = 2.0,
    max_windows: int = MAX_EMBED_WINDOWS,
) -> list[np.ndarray]:
    if audio.size == 0:
        return []
    win = max(int(round(window_sec * sr)), sr // 2)
    hop = max(int(round(hop_sec * sr)), sr // 4)
    n = int(audio.shape[0])
    if n <= win:
        return [audio.copy()]

    starts = list(range(0, n - win + 1, hop))
    tail_start = n - win
    if tail_start - starts[-1] >= hop // 2:
        starts.append(tail_start)

    if len(starts) > max_windows:
        picks = np.linspace(0, len(starts) - 1, max_windows).round().astype(int)
        starts = [starts[int(i)] for i in dict.fromkeys(picks.tolist())]

    return [audio[s : s + win].copy() for s in starts]


def score_speaker(
    live_embeddings: np.ndarray,
    ref_embeddings: np.ndarray,
    cohort_embeddings: np.ndarray | None = None,
    *,
    top_k_cohort: int = 200,
    nap_matrix: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute multi-window cross-similarity with optional NAP projection and UAS-Norm calibration."""
    live_norm = apply_nap_projection(live_embeddings, nap_matrix)
    ref_norm = apply_nap_projection(ref_embeddings, nap_matrix)
    sim_matrix: np.ndarray | None = None
    ref_cohort_sim: np.ndarray | None = None
    live_cohort_sim: np.ndarray | None = None
    cohort_norm: np.ndarray | None = None
    try:
        sim_matrix = live_norm @ ref_norm.T
        per_window_best = np.max(sim_matrix, axis=1)
        top_count = min(int(per_window_best.shape[0]), 2)
        top_scores = np.sort(per_window_best)[-top_count:]
        raw_cosine = float(np.mean(top_scores))

        if cohort_embeddings is None or cohort_embeddings.shape[0] < 2:
            return raw_cosine, raw_cosine

        cohort_norm = apply_nap_projection(cohort_embeddings, nap_matrix)
        top_t = min(int(cohort_norm.shape[0]), top_k_cohort)

        ref_cohort_sim = np.max(ref_norm @ cohort_norm.T, axis=0)
        live_cohort_sim = np.max(live_norm @ cohort_norm.T, axis=0)

        ref_top = np.sort(ref_cohort_sim)[-top_t:]
        live_top = np.sort(live_cohort_sim)[-top_t:]

        mu_r = float(np.mean(ref_top))
        sd_r = max(float(np.std(ref_top)), 1e-6)
        mu_l = float(np.mean(live_top))
        sd_l = max(float(np.std(live_top)), 1e-6)

        z_r = (raw_cosine - mu_r) / sd_r
        z_l = (raw_cosine - mu_l) / sd_l

        inv_var_r = 1.0 / (sd_r * sd_r)
        inv_var_l = 1.0 / (sd_l * sd_l)
        w_r = float(np.clip(inv_var_r / (inv_var_r + inv_var_l), 0.25, 0.75))
        w_l = 1.0 - w_r
        uas_score = float(w_r * z_r + w_l * z_l)
        return uas_score, raw_cosine
    finally:
        _zero_arrays([live_norm, ref_norm, sim_matrix, cohort_norm, ref_cohort_sim, live_cohort_sim])
