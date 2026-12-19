"""Self-hosted ML voice verification and watermark detection microservice.

Models (100% commercial-safe MIT / Apache-2.0 / Clean-Room):
  - Silero VAD v6.3 ONNX (MIT)
  - Speaker encoder: clean-room redimnet2_clean.onnx + tidyvoice_nap_192.npy (192-d, 16 kHz)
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
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.io import wavfile
from scipy.ndimage import median_filter
from scipy.signal import resample_poly, stft
from scipy.spatial.distance import pdist, squareform

log = logging.getLogger("verify")

SR_TARGET = 16000
ENCODER_DEFAULT = "redimnet2-clean"
ENCODER_VARIANT_DEFAULT = "clean"
CLEAN_ENCODER_FILENAME = "redimnet2_clean.onnx"
CLEAN_NAP_FILENAME = "tidyvoice_nap_192.npy"
GENDER_CENTROIDS_FILENAME = "gender.json"
EMBED_DIM = 192
MAX_AUDIO_BYTES = 250 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
MAX_CONCURRENT_INFERENCE = 2
MAX_VOCAL_LINES = 160
VOCAL_LINE_MIN_SAMPLES = SR_TARGET // 2
VOCAL_LINE_MAX_SAMPLES = SR_TARGET * 6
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
    commercial_clean: bool = True
    dim: int = EMBED_DIM
    nap_matrix: np.ndarray | None = None
    gender_centroids: tuple[np.ndarray, np.ndarray] | None = None

    def status(self) -> dict[str, bool]:
        return {
            "vad": self.vad is not None,
            "encoder": self.encoder is not None,
            "spoof": self.spoof is not None,
            "watermark": self.watermark is not None,
        }

    def ready(self) -> bool:
        return (
            all(self.status().values())
            and bool(self.commercial_clean)
            and self.nap_matrix is not None
        )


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


def load_gender_centroids(path: Path | str | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Load verified 2-vector (male, female) 192-d unit reference centroids for redimnet2-clean + NAP."""
    p = Path(str(path)) if path is not None else (Path(__file__).resolve().parent / GENDER_CENTROIDS_FILENAME)
    if not p.is_file():
        return None
    parsed = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("gender.json must be a JSON object")
    male = np.asarray(parsed.get("male"), dtype=np.float32).reshape(-1)
    female = np.asarray(parsed.get("female"), dtype=np.float32).reshape(-1)
    if male.shape != (EMBED_DIM,) or female.shape != (EMBED_DIM,):
        raise ValueError(f"gender.json vectors must have shape ({EMBED_DIM},), got {male.shape} and {female.shape}")
    if not np.all(np.isfinite(male)) or not np.all(np.isfinite(female)):
        raise ValueError("gender.json vectors must be finite")
    if float(np.linalg.norm(male)) <= 1e-6 or float(np.linalg.norm(female)) <= 1e-6:
        raise ValueError("gender.json vectors must have non-zero norm")
    return l2_normalize(male), l2_normalize(female)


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


def parse_embeddings_json(raw: str, *, field_name: str, allow_empty: bool = False) -> np.ndarray:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON in {field_name}") from exc

    if not isinstance(parsed, list):
        raise HTTPException(status_code=400, detail=f"{field_name} must be a list of vectors")
    if len(parsed) == 0:
        if allow_empty:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        raise HTTPException(status_code=400, detail=f"{field_name} must not be empty")

    for row in parsed:
        if not isinstance(row, list) or len(row) != EMBED_DIM:
            raise HTTPException(status_code=400, detail=f"Each vector in {field_name} must have length {EMBED_DIM}")

    matrix = np.asarray(parsed, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != EMBED_DIM or not np.all(np.isfinite(matrix)):
        zero_array(matrix)
        raise HTTPException(status_code=400, detail=f"{field_name} contains non-finite values")
    return matrix


class SileroVadOnnx:
    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def frame_probabilities(self, audio: np.ndarray, sr: int = SR_TARGET) -> list[float]:
        if sr != SR_TARGET:
            raise ValueError(f"Silero VAD expects {SR_TARGET} Hz audio, got {sr}")
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return []

        remainder = x.size % VAD_WINDOW_SAMPLES
        if remainder:
            padded = np.pad(x, (0, VAD_WINDOW_SAMPLES - remainder), mode="constant")
        else:
            padded = x.copy()

        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, VAD_CONTEXT_SAMPLES), dtype=np.float32)
        sr_arr = np.array(SR_TARGET, dtype=np.int64)
        probs: list[float] = []
        try:
            for offset in range(0, padded.size, VAD_WINDOW_SAMPLES):
                chunk = padded[offset : offset + VAD_WINDOW_SAMPLES].reshape(1, VAD_WINDOW_SAMPLES)
                inp = np.concatenate([context, chunk], axis=1)
                out, state = self._session.run(None, {"input": inp, "state": state, "sr": sr_arr})
                context = inp[:, -VAD_CONTEXT_SAMPLES:]
                probs.append(float(np.asarray(out).reshape(-1)[0]))
            return probs
        finally:
            _zero_arrays([padded, state, context])


class ReDimNet2Onnx:
    def __init__(self, model_path: Path, threads: int = 2) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        input_meta = self._session.get_inputs()[0]
        self._input_name = input_meta.name
        input_shape = getattr(input_meta, "shape", None)
        if input_shape is not None and len(input_shape) != 2:
            raise ValueError(
                f"Speaker ONNX '{model_path.name}' input '{self._input_name}' must accept 2D raw 16 kHz PCM [batch, samples], "
                f"got rank {len(input_shape)} ({input_shape})"
            )

    def embed(self, windows: list[np.ndarray]) -> np.ndarray:
        if not windows:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)

        lengths = {int(w.shape[0]) for w in windows}
        if len(lengths) == 1:
            chunks: list[np.ndarray] = []
            for start in range(0, len(windows), MAX_EMBED_BATCH):
                sub = windows[start : start + MAX_EMBED_BATCH]
                batch = np.stack([np.asarray(w, dtype=np.float32).reshape(-1) for w in sub], axis=0)
                try:
                    raw = np.asarray(self._session.run(None, {self._input_name: batch})[0], dtype=np.float32)
                    if raw.ndim != 2 or raw.shape != (len(sub), EMBED_DIM) or not np.all(np.isfinite(raw)):
                        raise RuntimeError(
                            f"Invalid speaker ONNX output shape: expected {(len(sub), EMBED_DIM)}, got {raw.shape}"
                        )
                    chunks.append(raw)
                finally:
                    zero_array(batch)
            return l2_normalize(np.concatenate(chunks, axis=0))

        rows: list[np.ndarray] = []
        for win in windows:
            item = np.asarray(win, dtype=np.float32).reshape(1, -1)
            try:
                out = np.asarray(self._session.run(None, {self._input_name: item})[0], dtype=np.float32)
                if out.ndim != 2 or out.shape != (1, EMBED_DIM) or not np.all(np.isfinite(out)):
                    raise RuntimeError(
                        f"Invalid speaker ONNX output shape: expected {(1, EMBED_DIM)}, got {out.shape}"
                    )
                rows.append(out.reshape(EMBED_DIM))
            finally:
                zero_array(item)
        return l2_normalize(np.stack(rows, axis=0))


class SpectraAasist3Onnx:
    def __init__(self, model_path: Path, threads: int = 2) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        input_meta = self._session.get_inputs()[0]
        self._input_name = input_meta.name
        input_shape = getattr(input_meta, "shape", None)
        if input_shape is not None and len(input_shape) != 2:
            raise ValueError(
                f"Spectra-AASIST3 ONNX '{model_path.name}' input '{self._input_name}' must accept 2D raw 16 kHz PCM [batch, samples], "
                f"got rank {len(input_shape)} ({input_shape})"
            )

    def score_bonafide(self, audio: np.ndarray) -> float:
        emph = preemphasis(audio, SPECTRA_PREEMPH_COEFF)
        window = pad_fixed(emph, SPECTRA_WINDOW_SAMPLES).reshape(1, SPECTRA_WINDOW_SAMPLES)
        try:
            logits = np.asarray(self._session.run(None, {self._input_name: window})[0], dtype=np.float32)
            if logits.ndim == 2 and logits.shape[1] >= 2:
                return sigmoid(float(logits[0, 1] - logits[0, 0]))
            return sigmoid(float(logits.reshape(-1)[0]))
        finally:
            _zero_arrays([emph, window])


class AudioSealDetectorRunner:
    def __init__(self, model_path: Path, threads: int = 2) -> None:
        import torch
        from export import load_audioseal_detector_offline

        torch.set_num_threads(threads)
        self._torch = torch
        self._model = load_audioseal_detector_offline(model_path)

    def detect(self, audio: np.ndarray, threshold: float = 0.5) -> tuple[float, list[int]]:
        x = np.ascontiguousarray(audio, dtype=np.float32).reshape(1, 1, -1)
        tensor = self._torch.from_numpy(x)
        try:
            with self._torch.inference_mode():
                prob_t, msg_t = self._model.detect_watermark(
                    tensor,
                    sample_rate=SR_TARGET,
                    detection_threshold=threshold,
                )
            prob = float(prob_t.reshape(-1)[0].item())
            raw_bits = [int(b) & 1 for b in msg_t.reshape(-1).tolist()[:WATERMARK_BITS]]
            if len(raw_bits) != WATERMARK_BITS:
                raise RuntimeError(f"Expected {WATERMARK_BITS} bits from AudioSeal, got {len(raw_bits)}")
            return prob, raw_bits
        finally:
            tensor.zero_()
            zero_array(x)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _validate_sha256_hex(expected_sha256: str) -> str:
    want = str(expected_sha256).strip().lower()
    if len(want) != 64 or any(ch not in "0123456789abcdef" for ch in want):
        raise ValueError(f"Expected 64-character hex SHA-256 digest, got {expected_sha256!r}")
    return want


def _safe_model_filename(raw_name: Any, *, label: str) -> str:
    if not isinstance(raw_name, str) or not raw_name or Path(raw_name).name != raw_name or raw_name in (".", ".."):
        raise ValueError(f"Invalid filename for {label}: {raw_name!r}")
    return raw_name


def verify_manifest_digests(models_dir: Path) -> dict[str, Any]:
    """Fail-closed SHA-256 and clean-room verification of all artifacts declared in manifest.json."""
    manifest_path = models_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing verification models manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed manifest.json: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("manifest.json must be a JSON object")

    if manifest.get("variant") != ENCODER_VARIANT_DEFAULT:
        raise ValueError(
            f"manifest.json must declare variant '{ENCODER_VARIANT_DEFAULT}', got {manifest.get('variant')!r}"
        )
    if manifest.get("commercial_clean") is not True:
        raise ValueError("manifest.json must declare commercial_clean: true")
    raw_encoder_name = manifest.get("encoder")
    if raw_encoder_name is not None and raw_encoder_name != ENCODER_DEFAULT:
        raise ValueError(
            f"manifest.json must declare encoder '{ENCODER_DEFAULT}', got {raw_encoder_name!r}"
        )

    models_map = manifest.get("models")
    if not isinstance(models_map, dict) or not models_map:
        raise ValueError("manifest.json missing non-empty models map")

    enc_entry = models_map.get("encoder")
    if not isinstance(enc_entry, dict) or enc_entry.get("file") != CLEAN_ENCODER_FILENAME:
        raise ValueError(f"Clean manifest.json must declare encoder file {CLEAN_ENCODER_FILENAME}")
    if enc_entry.get("commercial_clean") is not True:
        raise ValueError("Clean manifest.json encoder entry must declare commercial_clean: true")
    if enc_entry.get("encoder") is not None and enc_entry.get("encoder") != ENCODER_DEFAULT:
        raise ValueError(
            f"Clean manifest.json encoder entry must declare encoder '{ENCODER_DEFAULT}', got {enc_entry.get('encoder')!r}"
        )

    nap_entry = models_map.get("nap")
    if not isinstance(nap_entry, dict) or nap_entry.get("file") != CLEAN_NAP_FILENAME:
        raise ValueError(f"Clean manifest.json must declare nap file {CLEAN_NAP_FILENAME}")
    if nap_entry.get("commercial_clean") is not True:
        raise ValueError("Clean manifest.json nap entry must declare commercial_clean: true")

    for model_key, entry in models_map.items():
        if not isinstance(entry, dict):
            raise ValueError(f"manifest.json entry '{model_key}' must be a JSON object")
        fname = _safe_model_filename(entry.get("file"), label=f"manifest model '{model_key}'")
        raw_sha = entry.get("sha256")
        if not isinstance(raw_sha, str):
            raise ValueError(f"manifest.json entry '{model_key}' missing sha256 string")
        expected_sha = _validate_sha256_hex(raw_sha)
        artifact = models_dir / fname
        if not artifact.is_file():
            raise FileNotFoundError(f"Missing manifest model '{model_key}' ({fname})")
        actual_sha = _sha256_file(artifact)
        if not hmac.compare_digest(actual_sha, expected_sha):
            raise ValueError(
                f"SHA-256 mismatch for manifest model '{model_key}' ({fname}): "
                f"expected {expected_sha}, got {actual_sha}"
            )

    return manifest


def load_registry(models_dir: Path) -> ModelRegistry:
    threads = max(1, int(os.getenv("ORT_NUM_THREADS") or os.getenv("OMP_NUM_THREADS") or "2"))
    manifest = verify_manifest_digests(models_dir)
    models_map = manifest["models"]

    encoder_path = models_dir / models_map["encoder"]["file"]
    nap_path = models_dir / models_map["nap"]["file"]
    nap_matrix = load_nap_matrix(nap_path)
    if nap_matrix is None:
        raise RuntimeError(f"Failed to load verified NAP matrix: {nap_path.name}")
    encoder = ReDimNet2Onnx(encoder_path, threads=threads)

    vad = (
        SileroVadOnnx(models_dir / models_map["vad"]["file"])
        if "vad" in models_map
        else None
    )
    spoof = (
        SpectraAasist3Onnx(models_dir / models_map["spoof"]["file"], threads=threads)
        if "spoof" in models_map
        else None
    )
    watermark = (
        AudioSealDetectorRunner(models_dir / models_map["watermark"]["file"], threads=threads)
        if "watermark" in models_map
        else None
    )

    return ModelRegistry(
        vad=vad,
        encoder=encoder,
        spoof=spoof,
        watermark=watermark,
        encoder_name=ENCODER_DEFAULT,
        encoder_variant=ENCODER_VARIANT_DEFAULT,
        commercial_clean=True,
        dim=EMBED_DIM,
        nap_matrix=nap_matrix,
        gender_centroids=load_gender_centroids(),
    )


def _require_auth(authorization: str | None = Header(default=None)) -> None:
    expected = (os.getenv("ACESTEP_API_KEY") or "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="Verify authentication key is not configured")
    auth = (authorization or "").strip()
    if not auth.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Unauthorized")
    token = auth[7:].strip()
    if not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="Unauthorized")


async def _stream_upload_to_temp(
    upload: UploadFile,
    *,
    max_bytes: int | None = None,
) -> Path:
    limit = MAX_AUDIO_BYTES if max_bytes is None else max_bytes
    tmp_dir = os.getenv("TMPDIR") or "/tmp"
    os.makedirs(tmp_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix="verify-", suffix=".audio", dir=tmp_dir)
    total = 0
    keep = False
    try:
        with os.fdopen(fd, "wb") as handle:
            while True:
                chunk = await upload.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise HTTPException(status_code=413, detail="Audio payload exceeds limit")
                await asyncio.to_thread(handle.write, chunk)
            await asyncio.to_thread(handle.flush)
        if total == 0:
            raise HTTPException(status_code=400, detail="Empty audio file")
        keep = True
        return Path(tmp_path)
    finally:
        if not keep:
            await asyncio.to_thread(_secure_unlink, tmp_path)


def _run_embed(
    registry: ModelRegistry,
    source: bytes | bytearray | memoryview | os.PathLike[str] | str,
    *,
    window_sec: float,
    hop_sec: float,
    min_active_sec: float,
    vad_threshold: float,
    min_silence_ms: int,
    isolation_threshold: float,
) -> dict[str, Any]:
    if (
        registry.vad is None
        or registry.encoder is None
        or registry.nap_matrix is None
        or not registry.commercial_clean
    ):
        raise RuntimeError("Required clean-room verification models and NAP matrix are not loaded")

    audio: np.ndarray | None = None
    active: np.ndarray | None = None
    normalized: np.ndarray | None = None
    windows: list[np.ndarray] = []
    emb_matrix: np.ndarray | None = None
    try:
        audio = decode_audio_16k_mono(source)
        total_sec = float(audio.shape[0]) / float(SR_TARGET)
        probs = registry.vad.frame_probabilities(audio, sr=SR_TARGET)
        segments = extract_speech_segments(
            probs,
            int(audio.shape[0]),
            sampling_rate=SR_TARGET,
            threshold=vad_threshold,
            min_silence_duration_ms=min_silence_ms,
        )
        active = collect_active_audio(audio, segments)
        active_sec = float(active.shape[0]) / float(SR_TARGET)
        accompaniment_ratio = compute_accompaniment_ratio(audio, sr=SR_TARGET)
        needs_isolation = accompaniment_ratio >= isolation_threshold

        embeddings_out: list[list[float]] = []
        if active_sec >= min_active_sec and active.size > 0:
            normalized = peak_normalize(active)
            windows = slice_windows(normalized, sr=SR_TARGET, window_sec=window_sec, hop_sec=hop_sec)
            raw_matrix = registry.encoder.embed(windows)
            try:
                if raw_matrix.shape[1] != registry.dim:
                    raise RuntimeError(f"Expected {registry.dim}-d embeddings, got {raw_matrix.shape}")
                emb_matrix = apply_nap_projection(raw_matrix, registry.nap_matrix)
                embeddings_out = emb_matrix.astype(np.float32).tolist()
            finally:
                if raw_matrix is not emb_matrix:
                    zero_array(raw_matrix)

        return {
            "active_sec": _round3(active_sec),
            "total_sec": _round3(total_sec),
            "needs_isolation": bool(needs_isolation),
            "accompaniment_ratio": _round4(accompaniment_ratio),
            "encoder": registry.encoder_name,
            "embeddings": embeddings_out,
        }
    finally:
        _zero_arrays([audio, active, normalized, emb_matrix, *windows])


def evaluate_watermark_gate(
    watermark: WatermarkRunner,
    audio: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Gate 1 (Orthogonal): AudioSeal watermark detection only; never coupled to spoof or speaker."""
    probability, bits = watermark.detect(audio, threshold=threshold)
    code = bits_to_code(bits)
    return {
        "detected": bool(probability >= threshold),
        "probability": _round4(probability),
        "bits": bits,
        "code": code,
    }


def evaluate_antispoof_gate(
    spoof: SpoofRunner,
    active_normalized: np.ndarray,
    *,
    spoof_threshold: float = DEFAULT_SPOOF_THRESHOLD,
) -> dict[str, Any]:
    """Gate 2 (Orthogonal): Spectra-AASIST3 anti-spoof only; never conditioned on watermark output."""
    spoof_score = float(spoof.score_bonafide(active_normalized))
    return {
        "spoof_score": _round4(spoof_score),
        "bona_fide": bool(spoof_score >= spoof_threshold),
    }


def evaluate_speaker_gate(
    encoder: EncoderRunner,
    active_normalized: np.ndarray,
    ref_embeddings: np.ndarray,
    cohort_embeddings: np.ndarray | None,
    *,
    window_sec: float,
    hop_sec: float,
    pass_threshold: float,
    borderline_threshold: float,
    nap_matrix: np.ndarray | None = None,
) -> dict[str, Any]:
    """Gate 3 (Orthogonal): ReDimNet2 + optional TidyVoice NAP + UAS-Norm speaker match only."""
    windows: list[np.ndarray] = []
    live_embeddings: np.ndarray | None = None
    try:
        windows = slice_windows(active_normalized, sr=SR_TARGET, window_sec=window_sec, hop_sec=hop_sec)
        live_embeddings = encoder.embed(windows)
        speaker_score, raw_cosine = score_speaker(
            live_embeddings,
            ref_embeddings,
            cohort_embeddings,
            nap_matrix=nap_matrix,
        )
        if speaker_score >= pass_threshold:
            speaker_band = "pass"
        elif speaker_score >= borderline_threshold:
            speaker_band = "borderline"
        else:
            speaker_band = "fail"
        return {
            "speaker_score": _round4(speaker_score),
            "raw_cosine": _round4(raw_cosine),
            "band": speaker_band,
            "nap_applied": bool(nap_matrix is not None),
        }
    finally:
        _zero_arrays([live_embeddings, *windows])


def _run_liveness(
    registry: ModelRegistry,
    source: bytes | bytearray | memoryview | os.PathLike[str] | str,
    ref_embeddings: np.ndarray,
    cohort_embeddings: np.ndarray | None,
    *,
    pass_threshold: float,
    borderline_threshold: float,
    spoof_threshold: float,
    min_active_sec: float,
    window_sec: float,
    hop_sec: float,
    vad_threshold: float,
    min_silence_ms: int,
) -> dict[str, Any]:
    if (
        registry.vad is None
        or registry.encoder is None
        or registry.spoof is None
        or registry.nap_matrix is None
        or not registry.commercial_clean
    ):
        raise RuntimeError("Required clean-room liveness models and NAP matrix are not loaded")

    audio: np.ndarray | None = None
    active: np.ndarray | None = None
    normalized: np.ndarray | None = None
    try:
        audio = decode_audio_16k_mono(source)
        probs = registry.vad.frame_probabilities(audio, sr=SR_TARGET)
        segments = extract_speech_segments(
            probs,
            int(audio.shape[0]),
            sampling_rate=SR_TARGET,
            threshold=vad_threshold,
            min_silence_duration_ms=min_silence_ms,
        )
        active = collect_active_audio(audio, segments)
        active_sec = float(active.shape[0]) / float(SR_TARGET)

        if active_sec < min_active_sec or active.size == 0:
            return {
                "active_sec": _round3(active_sec),
                "spoof_score": 0.0,
                "bona_fide": False,
                "speaker_score": 0.0,
                "raw_cosine": 0.0,
                "band": "fail",
            }

        normalized = peak_normalize(active)
        antispoof = evaluate_antispoof_gate(registry.spoof, normalized, spoof_threshold=spoof_threshold)
        speaker = evaluate_speaker_gate(
            registry.encoder,
            normalized,
            ref_embeddings,
            cohort_embeddings,
            window_sec=window_sec,
            hop_sec=hop_sec,
            pass_threshold=pass_threshold,
            borderline_threshold=borderline_threshold,
            nap_matrix=registry.nap_matrix,
        )

        band = "fail" if not antispoof["bona_fide"] else speaker["band"]

        return {
            "active_sec": _round3(active_sec),
            "spoof_score": antispoof["spoof_score"],
            "bona_fide": antispoof["bona_fide"],
            "speaker_score": speaker["speaker_score"],
            "raw_cosine": speaker["raw_cosine"],
            "band": band,
        }
    finally:
        _zero_arrays([audio, active, normalized, ref_embeddings, cohort_embeddings])


def _run_watermark_detect(
    registry: ModelRegistry,
    source: bytes | bytearray | memoryview | os.PathLike[str] | str,
    *,
    sample_sec: float,
    threshold: float,
) -> dict[str, Any]:
    if registry.watermark is None:
        raise RuntimeError("Watermark detector model is not loaded")

    audio: np.ndarray | None = None
    try:
        audio = decode_audio_16k_mono(source, max_sec=sample_sec)
        return evaluate_watermark_gate(registry.watermark, audio, threshold=threshold)
    finally:
        zero_array(audio)


def _run_orthogonal_gates(
    registry: ModelRegistry,
    source: bytes | bytearray | memoryview | os.PathLike[str] | str,
    ref_embeddings: np.ndarray,
    cohort_embeddings: np.ndarray | None,
    *,
    pass_threshold: float,
    borderline_threshold: float,
    spoof_threshold: float,
    watermark_threshold: float,
    watermark_sample_sec: float,
    min_active_sec: float,
    window_sec: float,
    hop_sec: float,
    vad_threshold: float,
    min_silence_ms: int,
) -> dict[str, Any]:
    """Evaluate Watermark, Anti-Spoof, and Speaker gates strictly independently (no Watermark Shortcut)."""
    if (
        registry.vad is None
        or registry.encoder is None
        or registry.spoof is None
        or registry.watermark is None
        or registry.nap_matrix is None
        or not registry.commercial_clean
    ):
        raise RuntimeError("All 3 orthogonal clean-room verification models and NAP matrix are required")

    audio: np.ndarray | None = None
    wm_audio: np.ndarray | None = None
    active: np.ndarray | None = None
    normalized: np.ndarray | None = None
    try:
        audio = decode_audio_16k_mono(source)
        max_wm_samples = max(1, int(math.ceil(watermark_sample_sec * SR_TARGET)))
        wm_audio = audio[:max_wm_samples].copy()
        watermark_res = evaluate_watermark_gate(
            registry.watermark,
            wm_audio,
            threshold=watermark_threshold,
        )

        probs = registry.vad.frame_probabilities(audio, sr=SR_TARGET)
        segments = extract_speech_segments(
            probs,
            int(audio.shape[0]),
            sampling_rate=SR_TARGET,
            threshold=vad_threshold,
            min_silence_duration_ms=min_silence_ms,
        )
        active = collect_active_audio(audio, segments)
        active_sec = float(active.shape[0]) / float(SR_TARGET)

        if active_sec < min_active_sec or active.size == 0:
            antispoof_res = {"spoof_score": 0.0, "bona_fide": False}
            speaker_res = {
                "speaker_score": 0.0,
                "raw_cosine": 0.0,
                "band": "fail",
                "nap_applied": bool(registry.nap_matrix is not None),
            }
        else:
            normalized = peak_normalize(active)
            # Gates 2 and 3 ALWAYS execute regardless of Gate 1 (watermark) result.
            antispoof_res = evaluate_antispoof_gate(
                registry.spoof,
                normalized,
                spoof_threshold=spoof_threshold,
            )
            speaker_res = evaluate_speaker_gate(
                registry.encoder,
                normalized,
                ref_embeddings,
                cohort_embeddings,
                window_sec=window_sec,
                hop_sec=hop_sec,
                pass_threshold=pass_threshold,
                borderline_threshold=borderline_threshold,
                nap_matrix=registry.nap_matrix,
            )

        passed = (
            (not watermark_res["detected"])
            and bool(antispoof_res["bona_fide"])
            and speaker_res["band"] == "pass"
        )
        return {
            "active_sec": _round3(active_sec),
            "orthogonal_gates": list(ORTHOGONAL_GATES),
            "watermark": watermark_res,
            "antispoof": antispoof_res,
            "speaker": speaker_res,
            "passed": bool(passed),
        }
    finally:
        _zero_arrays([audio, wm_audio, active, normalized, ref_embeddings, cohort_embeddings])


def phase_safe_mono(audio: np.ndarray, sr: int) -> np.ndarray:
    """Collapse stereo audio to mono without comb-filter cancellation on wide/phase-inverted vocals."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.shape[1] == 1:
        return np.ascontiguousarray(arr[:, 0], dtype=np.float32)
    left = arr[:, 0]
    right = arr[:, 1]
    n = int(left.shape[0])
    out = np.empty(n, dtype=np.float32)
    step = max(256, int(sr))
    for i in range(0, n, step):
        l_seg = left[i : i + step]
        r_seg = right[i : i + step]
        l_pow = float(np.mean(l_seg.astype(np.float64) ** 2))
        r_pow = float(np.mean(r_seg.astype(np.float64) ** 2))
        denom = math.sqrt(l_pow * r_pow + 1e-15)
        corr = float(np.mean(l_seg.astype(np.float64) * r_seg.astype(np.float64)) / denom) if denom > 1e-12 else 1.0
        if corr >= 0.25:
            out[i : i + step] = 0.5 * (l_seg + r_seg)
        else:
            out[i : i + step] = l_seg if l_pow >= r_pow else r_seg
    return out


def stereo_span_metrics(audio: np.ndarray, sr: int, start_sec: float, end_sec: float) -> tuple[float, float, float]:
    """Compute (phase_safe_rms_db, mid_side_db, inter_channel_r_lr) for one time span."""
    i0 = max(0, int(round(start_sec * sr)))
    i1 = min(int(audio.shape[0]), int(round(end_sec * sr)))
    seg = audio[i0:i1]
    if seg.shape[0] < 64:
        return -60.0, -60.0, 1.0
    if seg.ndim == 1 or seg.shape[1] < 2:
        mono = seg.reshape(-1).astype(np.float64)
        rms = math.sqrt(float(np.mean(mono * mono)) + 1e-12)
        return 20.0 * math.log10(max(rms, 1e-7)), -60.0, 1.0
    left = seg[:, 0].astype(np.float64)
    right = seg[:, 1].astype(np.float64)
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    rms_m = math.sqrt(float(np.mean(mid * mid)) + 1e-12)
    rms_s = math.sqrt(float(np.mean(side * side)) + 1e-12)
    rms_l = math.sqrt(float(np.mean(left * left)) + 1e-12)
    rms_r = math.sqrt(float(np.mean(right * right)) + 1e-12)
    rms_eff = max(rms_m, 0.5 * (rms_l + rms_r))
    rms_db = 20.0 * math.log10(max(rms_eff, 1e-7))
    ms_db = 20.0 * math.log10(rms_s / rms_m)
    denom = math.sqrt(float(np.mean(left * left) * np.mean(right * right)) + 1e-15)
    r_lr = float(np.mean(left * right) / denom) if denom > 1e-12 else 1.0
    return rms_db, ms_db, max(-1.0, min(1.0, r_lr))


def _pad_vocal_window(
    seg: np.ndarray,
    min_len: int = VOCAL_LINE_MIN_SAMPLES,
    max_len: int = VOCAL_LINE_MAX_SAMPLES,
) -> np.ndarray:
    """Peak-normalize one 16 kHz mono vocal span, preserving native duration within [min_len, max_len]."""
    x = np.asarray(seg, dtype=np.float32).reshape(-1)
    n = int(x.shape[0])
    if n == 0:
        return np.zeros(min_len, dtype=np.float32)
    peak = float(np.max(np.abs(x)))
    norm = (x * (0.95 / peak)).astype(np.float32, copy=True) if (math.isfinite(peak) and peak > 1e-6) else x.copy()
    if n > max_len:
        mid = (n - max_len) // 2
        return np.ascontiguousarray(norm[mid : mid + max_len], dtype=np.float32)
    if n < min_len:
        reps = min_len // n + 1
        return np.ascontiguousarray(np.tile(norm, reps)[:min_len], dtype=np.float32)
    return np.ascontiguousarray(norm, dtype=np.float32)


def _cosine_silhouette(dist_mat: np.ndarray, labels: np.ndarray) -> float:
    """Exact mean cosine silhouette score for binary cluster labels without sklearn."""
    n = int(labels.shape[0])
    if n < 3:
        return 0.0
    scores: list[float] = []
    for i in range(n):
        same = (labels == labels[i])
        same[i] = False
        other = (labels != labels[i])
        if not np.any(same) or not np.any(other):
            scores.append(0.0)
            continue
        a_i = float(np.mean(dist_mat[i, same]))
        b_i = float(np.mean(dist_mat[i, other]))
        denom = max(a_i, b_i)
        scores.append((b_i - a_i) / denom if denom > 1e-12 else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def _score_gender(vec: np.ndarray, male_ref: np.ndarray, female_ref: np.ndarray) -> tuple[str, float, float]:
    """Return (gender, signed_female_minus_male_margin, confidence_0_to_1)."""
    cos_m = float(np.dot(vec, male_ref))
    cos_f = float(np.dot(vec, female_ref))
    margin = cos_f - cos_m
    gender = "female" if margin > 0.0 else "male"
    conf = sigmoid(abs(margin) * 10.0)
    return gender, margin, conf


def _cluster_foreground_vocalists(
    embs: np.ndarray,
    is_foreground: np.ndarray,
    male_ref: np.ndarray,
    female_ref: np.ndarray,
) -> tuple[int, np.ndarray, list[np.ndarray]]:
    """Cluster foreground NAP embeddings into 1 (solo) or 2 (duet) vocalists using average-linkage cosine hierarchy."""
    fg_idx = np.flatnonzero(is_foreground)
    if fg_idx.size == 0:
        cent = l2_normalize(np.mean(embs, axis=0))
        return 1, np.zeros(embs.shape[0], dtype=np.int32), [cent]

    if fg_idx.size < 6:
        cent = l2_normalize(np.mean(embs[fg_idx], axis=0))
        return 1, np.zeros(embs.shape[0], dtype=np.int32), [cent]

    fg_embs = embs[fg_idx]
    cond_dist = np.clip(pdist(fg_embs, metric="cosine"), 0.0, 2.0)
    if cond_dist.size > 0 and np.all(np.isfinite(cond_dist)):
        Z = linkage(cond_dist, method="average")
        labels = fcluster(Z, t=2, criterion="maxclust") - 1
        n0 = int(np.sum(labels == 0))
        n1 = int(np.sum(labels == 1))
        min_support = max(3, int(round(0.20 * fg_idx.size)))
        if min(n0, n1) >= min_support:
            dist_mat = squareform(cond_dist)
            sil = _cosine_silhouette(dist_mat, labels)
            c0 = l2_normalize(np.mean(fg_embs[labels == 0], axis=0))
            c1 = l2_normalize(np.mean(fg_embs[labels == 1], axis=0))
            inter_cos = float(np.dot(c0, c1))
            _, d0, _ = _score_gender(c0, male_ref, female_ref)
            _, d1, _ = _score_gender(c1, male_ref, female_ref)
            opposite_gender = (d0 * d1 < 0.0) and min(abs(d0), abs(d1)) >= 0.08
            if (opposite_gender and inter_cos <= 0.48) or (
                not opposite_gender and sil >= 0.42 and inter_cos <= 0.48
            ):
                assign = np.where((embs @ c0) >= (embs @ c1), 0, 1).astype(np.int32)
                centroids = [c0, c1]
                if int(np.sum(assign[fg_idx] == 1)) > int(np.sum(assign[fg_idx] == 0)):
                    assign = 1 - assign
                    centroids = [c1, c0]
                return 2, assign, centroids

    # Opposite-gender coherent stanza check: detects a guest/stanza of the opposite gender even
    # when the dominant singer spans 2 distinct vocal styles (e.g., whispered verse + belted chorus).
    fg_margins = (fg_embs @ female_ref) - (fg_embs @ male_ref)
    pos = np.flatnonzero(fg_margins >= 0.08)
    neg = np.flatnonzero(fg_margins <= -0.08)
    if pos.size >= 3 and neg.size >= 3:
        c_pos = l2_normalize(np.mean(fg_embs[pos], axis=0))
        c_neg = l2_normalize(np.mean(fg_embs[neg], axis=0))
        _, m_pos, _ = _score_gender(c_pos, male_ref, female_ref)
        _, m_neg, _ = _score_gender(c_neg, male_ref, female_ref)
        min_grp = fg_embs[pos] if pos.size <= neg.size else fg_embs[neg]
        n_m = int(min_grp.shape[0])
        sim_m = min_grp @ min_grp.T
        intra_cos = float((np.sum(sim_m) - n_m) / max(1, n_m * (n_m - 1)))
        inter_cos = float(np.dot(c_pos, c_neg))
        if m_pos >= 0.12 and m_neg <= -0.12 and intra_cos >= 0.55 and (intra_cos - inter_cos) >= 0.15:
            assign = np.where((embs @ c_pos) >= (embs @ c_neg), 0, 1).astype(np.int32)
            centroids = [c_pos, c_neg]
            if int(np.sum(assign[fg_idx] == 1)) > int(np.sum(assign[fg_idx] == 0)):
                assign = 1 - assign
                centroids = [c_neg, c_pos]
            return 2, assign, centroids

    cent = l2_normalize(np.mean(fg_embs, axis=0))
    return 1, np.zeros(embs.shape[0], dtype=np.int32), [cent]


def _parse_vocal_lines_json(raw: str | None) -> list[dict[str, Any]]:
    if raw is None or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid lines JSON") from exc
    if not isinstance(parsed, list):
        raise ValueError("lines must be a JSON array")
    if len(parsed) > MAX_VOCAL_LINES:
        raise ValueError(f"lines exceeds maximum count ({MAX_VOCAL_LINES})")
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise ValueError(f"lines[{idx}] must be an object")
        try:
            start_sec = float(item.get("startSec", item.get("start", 0.0)))
            end_sec = float(item.get("endSec", item.get("end", 0.0)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"lines[{idx}] has non-numeric timestamps") from exc
        if not math.isfinite(start_sec) or not math.isfinite(end_sec) or start_sec < 0.0 or end_sec < start_sec:
            raise ValueError(f"lines[{idx}] has invalid timestamps")
        out.append(
            {
                "index": int(item.get("index", idx)),
                "startSec": start_sec,
                "endSec": end_sec,
                "isParenthetical": bool(item.get("isParenthetical", False)),
            }
        )
    return out


def _run_vocal_analyze(
    registry: ModelRegistry,
    source: bytes | bytearray | memoryview | os.PathLike[str] | str,
    lines: list[dict[str, Any]],
) -> dict[str, Any]:
    if (
        registry.vad is None
        or registry.encoder is None
        or registry.nap_matrix is None
        or not registry.commercial_clean
    ):
        raise RuntimeError("Required clean-room verification models and NAP matrix are not loaded")

    centroids = registry.gender_centroids or load_gender_centroids()
    if centroids is None:
        raise RuntimeError("Gender reference centroids are not loaded")
    male_ref, female_ref = centroids

    raw_audio: np.ndarray | None = None
    mono_native: np.ndarray | None = None
    wav16: np.ndarray | None = None
    windows: list[np.ndarray] = []
    embs_raw: np.ndarray | None = None
    embs_nap: np.ndarray | None = None
    try:
        raw_audio, sr = _read_audio_float32(source)
        if raw_audio.size == 0 or sr <= 0:
            raise ValueError("Empty audio stream")
        total_sec = float(raw_audio.shape[0]) / float(sr)
        mono_native = phase_safe_mono(raw_audio, sr)
        wav16 = _resample_to_16k(mono_native, sr)
        if wav16.size == 0 or not np.all(np.isfinite(wav16)):
            raise ValueError("Decoded audio contains invalid samples")

        probs = registry.vad.frame_probabilities(wav16, sr=SR_TARGET)
        segments = extract_speech_segments(probs, int(wav16.shape[0]), sampling_rate=SR_TARGET)
        active_samples = sum(max(0, e - s) for s, e in segments)
        active_sec = float(active_samples) / float(SR_TARGET)

        if active_sec < 0.5:
            return {
                "encoder": registry.encoder_name,
                "nap_applied": True,
                "active_sec": _round3(active_sec),
                "total_sec": _round3(total_sec),
                "mode": "instrumental",
                "vocalists": [],
                "lines": [],
            }

        # When caller provides no lyric lines, slice active VAD segments into up to 16 x 3.0s windows.
        spans = list(lines)
        if not spans:
            win_s = 3.0
            for s_smp, e_smp in segments:
                t_cur = float(s_smp) / float(SR_TARGET)
                t_end = float(e_smp) / float(SR_TARGET)
                while t_cur + 0.6 <= t_end and len(spans) < 16:
                    spans.append(
                        {
                            "index": len(spans),
                            "startSec": round(t_cur, 3),
                            "endSec": round(min(t_end, t_cur + win_s), 3),
                            "isParenthetical": False,
                        }
                    )
                    t_cur += win_s
                if len(spans) >= 16:
                    break

        active_span_meta: list[tuple[int, dict[str, Any], tuple[float, float, float]]] = []
        for pos, sp in enumerate(spans):
            s_sec = float(sp["startSec"])
            e_sec = float(sp["endSec"])
            if e_sec - s_sec < 0.25:
                continue
            i0 = max(0, int(round(s_sec * SR_TARGET)))
            i1 = min(int(wav16.shape[0]), int(round(e_sec * SR_TARGET)))
            seg16 = wav16[i0:i1]
            if seg16.size < int(0.1 * SR_TARGET):
                continue
            rms16 = float(np.sqrt(np.mean(seg16.astype(np.float64) ** 2)))
            if rms16 < 0.008:
                continue
            windows.append(_pad_vocal_window(seg16))
            active_span_meta.append((pos, sp, stereo_span_metrics(raw_audio, sr, s_sec, e_sec)))

        if not windows:
            return {
                "encoder": registry.encoder_name,
                "nap_applied": True,
                "active_sec": _round3(active_sec),
                "total_sec": _round3(total_sec),
                "mode": "instrumental",
                "vocalists": [],
                "lines": [],
            }

        embs_raw = registry.encoder.embed(windows)
        embs_nap = apply_nap_projection(embs_raw, registry.nap_matrix)

        rms_vals = np.array([m[2][0] for m in active_span_meta], dtype=np.float64)
        ms_vals = np.array([m[2][1] for m in active_span_meta], dtype=np.float64)
        med_rms = float(np.median(rms_vals))
        base_ms = float(np.percentile(ms_vals, 25))

        is_fg = np.array(
            [
                (not bool(m[1]["isParenthetical"])) and ((m[2][0] - med_rms) > -3.0)
                for m in active_span_meta
            ],
            dtype=bool,
        )

        k_singers, assign, cluster_centroids = _cluster_foreground_vocalists(
            embs_nap,
            is_fg,
            male_ref,
            female_ref,
        )

        # Compute per-vocalist dry solo lead centroid (driest 40% of that singer's foreground lines).
        lead_centroids: list[np.ndarray] = []
        for cid in range(k_singers):
            c_fg = np.flatnonzero((assign == cid) & is_fg)
            if c_fg.size == 0:
                c_fg = np.flatnonzero(assign == cid)
            if c_fg.size == 0:
                lead_centroids.append(cluster_centroids[cid])
                continue
            order = c_fg[np.argsort(ms_vals[c_fg])]
            keep = order[: max(2, int(math.ceil(order.size * 0.4)))]
            lead_centroids.append(l2_normalize(np.mean(embs_nap[keep], axis=0)))

        vocalists_out: list[dict[str, Any]] = []
        for cid in range(k_singers):
            vid = f"v{cid + 1}"
            gender, margin, conf = _score_gender(cluster_centroids[cid], male_ref, female_ref)
            fg_count = int(np.sum((assign == cid) & is_fg))
            total_count = int(np.sum(assign == cid))
            vocalists_out.append(
                {
                    "id": vid,
                    "gender": gender,
                    "genderMargin": _round4(margin),
                    "confidence": _round4(conf),
                    "lineCount": total_count,
                    "foregroundLineCount": fg_count,
                    "isPrimary": cid == 0,
                }
            )

        lines_out: list[dict[str, Any]] = []
        for i, (_pos, sp, (rms_db, ms_db, r_lr)) in enumerate(active_span_meta):
            cid = int(assign[i])
            emb = embs_nap[i]
            line_gender, line_margin, _ = _score_gender(emb, male_ref, female_ref)
            cos_lead = float(np.dot(emb, lead_centroids[cid]))
            lines_out.append(
                {
                    "index": int(sp["index"]),
                    "startSec": _round3(float(sp["startSec"])),
                    "endSec": _round3(float(sp["endSec"])),
                    "vocalistId": f"v{cid + 1}",
                    "gender": vocalists_out[cid]["gender"],
                    "lineGender": line_gender,
                    "genderMargin": _round4(line_margin),
                    "cosToLead": _round4(cos_lead),
                    "rmsDb": _round3(rms_db),
                    "relRmsDb": _round3(rms_db - med_rms),
                    "msDb": _round3(ms_db),
                    "deltaMsDb": _round3(ms_db - base_ms),
                    "rLr": _round4(r_lr),
                }
            )

        return {
            "encoder": registry.encoder_name,
            "nap_applied": True,
            "active_sec": _round3(active_sec),
            "total_sec": _round3(total_sec),
            "mode": "duet" if k_singers >= 2 else "solo",
            "vocalists": vocalists_out,
            "lines": lines_out if lines else [],
        }
    finally:
        _zero_arrays([raw_audio, mono_native, wav16, embs_raw, embs_nap, *windows])


def create_app(registry: ModelRegistry | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if registry is not None:
            application.state.models = registry
        else:
            models_dir = Path(os.getenv("VERIFY_MODELS_DIR") or "/app/models")
            application.state.models = await asyncio.to_thread(load_registry, models_dir)
        yield

    application = FastAPI(title="verify", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    inference_semaphore = asyncio.Semaphore(MAX_CONCURRENT_INFERENCE)
    application.state.inference_semaphore = inference_semaphore

    @application.get("/health")
    async def health():
        models: ModelRegistry = getattr(application.state, "models", ModelRegistry())
        ready = models.ready()
        payload = {
            "ok": ready,
            "models": models.status(),
            "encoder": models.encoder_name,
            "encoder_variant": models.encoder_variant,
            "commercial_clean": bool(models.commercial_clean),
            "nap_applied": bool(models.nap_matrix is not None),
            "dim": models.dim,
        }
        return JSONResponse(status_code=200 if ready else 503, content=payload)

    @application.post("/embed", dependencies=[Depends(_require_auth)])
    async def embed(
        file: UploadFile = File(...),
        window_sec: float = Form(4.0),
        hop_sec: float = Form(2.0),
        min_active_sec: float = Form(4.0),
        vad_threshold: float = Form(VAD_DEFAULT_THRESHOLD),
        min_silence_ms: int = Form(VAD_DEFAULT_MIN_SILENCE_MS),
        isolation_threshold: float = Form(DEFAULT_ISOLATION_THRESHOLD),
    ):
        w_sec = _positive_finite("window_sec", window_sec, minimum=0.5, maximum=30.0)
        h_sec = _positive_finite("hop_sec", hop_sec, minimum=0.25, maximum=30.0)
        m_sec = _positive_finite("min_active_sec", min_active_sec, minimum=0.0, maximum=120.0)
        v_thr = _positive_finite("vad_threshold", vad_threshold, minimum=0.01, maximum=0.99)
        iso_thr = _positive_finite("isolation_threshold", isolation_threshold, minimum=0.01, maximum=0.99)
        if min_silence_ms < 50 or min_silence_ms > 5000:
            raise HTTPException(status_code=400, detail="Invalid parameter: min_silence_ms")

        models: ModelRegistry = application.state.models
        if (
            models.vad is None
            or models.encoder is None
            or models.nap_matrix is None
            or not models.commercial_clean
        ):
            raise HTTPException(status_code=503, detail="Verification models unavailable")

        tmp_path = await _stream_upload_to_temp(file)
        try:
            async with inference_semaphore:
                return await asyncio.to_thread(
                    _run_embed,
                    models,
                    tmp_path,
                    window_sec=w_sec,
                    hop_sec=h_sec,
                    min_active_sec=m_sec,
                    vad_threshold=v_thr,
                    min_silence_ms=min_silence_ms,
                    isolation_threshold=iso_thr,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            await asyncio.to_thread(_secure_unlink, tmp_path)

    @application.post("/liveness", dependencies=[Depends(_require_auth)])
    async def liveness(
        file: UploadFile = File(...),
        reference_embeddings: str = Form(...),
        cohort_embeddings: str | None = Form(None),
        pass_threshold: float | None = Form(None),
        borderline_threshold: float | None = Form(None),
        spoof_threshold: float = Form(DEFAULT_SPOOF_THRESHOLD),
        min_active_sec: float = Form(2.0),
        window_sec: float = Form(4.0),
        hop_sec: float = Form(2.0),
        vad_threshold: float = Form(VAD_DEFAULT_THRESHOLD),
        min_silence_ms: int = Form(VAD_DEFAULT_MIN_SILENCE_MS),
    ):
        s_thr = _positive_finite("spoof_threshold", spoof_threshold, minimum=0.0, maximum=1.0)
        m_sec = _positive_finite("min_active_sec", min_active_sec, minimum=0.0, maximum=60.0)
        w_sec = _positive_finite("window_sec", window_sec, minimum=0.5, maximum=30.0)
        h_sec = _positive_finite("hop_sec", hop_sec, minimum=0.25, maximum=30.0)
        v_thr = _positive_finite("vad_threshold", vad_threshold, minimum=0.01, maximum=0.99)
        if min_silence_ms < 50 or min_silence_ms > 5000:
            raise HTTPException(status_code=400, detail="Invalid parameter: min_silence_ms")

        ref_matrix = parse_embeddings_json(reference_embeddings, field_name="reference_embeddings", allow_empty=False)
        cohort_matrix: np.ndarray | None = None
        if cohort_embeddings is not None and cohort_embeddings.strip():
            parsed_cohort = parse_embeddings_json(cohort_embeddings, field_name="cohort_embeddings", allow_empty=True)
            if parsed_cohort.shape[0] >= 2:
                cohort_matrix = parsed_cohort
            else:
                zero_array(parsed_cohort)

        use_uas = cohort_matrix is not None
        eff_pass = (
            float(pass_threshold)
            if pass_threshold is not None
            else (DEFAULT_UAS_PASS if use_uas else DEFAULT_COSINE_PASS)
        )
        eff_border = (
            float(borderline_threshold)
            if borderline_threshold is not None
            else (DEFAULT_UAS_BORDERLINE if use_uas else DEFAULT_COSINE_BORDERLINE)
        )
        if not math.isfinite(eff_pass) or not math.isfinite(eff_border) or eff_border > eff_pass:
            _zero_arrays([ref_matrix, cohort_matrix])
            raise HTTPException(status_code=400, detail="Invalid pass_threshold / borderline_threshold")

        models: ModelRegistry = application.state.models
        if (
            models.vad is None
            or models.encoder is None
            or models.spoof is None
            or models.nap_matrix is None
            or not models.commercial_clean
        ):
            _zero_arrays([ref_matrix, cohort_matrix])
            raise HTTPException(status_code=503, detail="Liveness models unavailable")

        tmp_path: Path | None = None
        try:
            tmp_path = await _stream_upload_to_temp(file)
            async with inference_semaphore:
                return await asyncio.to_thread(
                    _run_liveness,
                    models,
                    tmp_path,
                    ref_matrix,
                    cohort_matrix,
                    pass_threshold=eff_pass,
                    borderline_threshold=eff_border,
                    spoof_threshold=s_thr,
                    min_active_sec=m_sec,
                    window_sec=w_sec,
                    hop_sec=h_sec,
                    vad_threshold=v_thr,
                    min_silence_ms=min_silence_ms,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            _zero_arrays([ref_matrix, cohort_matrix])
            if tmp_path is not None:
                await asyncio.to_thread(_secure_unlink, tmp_path)

    @application.post("/watermark/detect", dependencies=[Depends(_require_auth)])
    async def watermark_detect(
        file: UploadFile = File(...),
        sample_sec: float = Form(8.0),
        threshold: float = Form(0.50),
    ):
        s_sec = _positive_finite("sample_sec", sample_sec, minimum=0.5, maximum=60.0)
        thr = _positive_finite("threshold", threshold, minimum=0.0, maximum=1.0)

        models: ModelRegistry = application.state.models
        if models.watermark is None:
            raise HTTPException(status_code=503, detail="Watermark detector unavailable")

        tmp_path = await _stream_upload_to_temp(file)
        try:
            async with inference_semaphore:
                return await asyncio.to_thread(
                    _run_watermark_detect,
                    models,
                    tmp_path,
                    sample_sec=s_sec,
                    threshold=thr,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            await asyncio.to_thread(_secure_unlink, tmp_path)

    @application.post("/verify/orthogonal", dependencies=[Depends(_require_auth)])
    async def verify_orthogonal(
        file: UploadFile = File(...),
        reference_embeddings: str = Form(...),
        cohort_embeddings: str | None = Form(None),
        pass_threshold: float | None = Form(None),
        borderline_threshold: float | None = Form(None),
        spoof_threshold: float = Form(DEFAULT_SPOOF_THRESHOLD),
        watermark_threshold: float = Form(0.50),
        watermark_sample_sec: float = Form(8.0),
        min_active_sec: float = Form(2.0),
        window_sec: float = Form(4.0),
        hop_sec: float = Form(2.0),
        vad_threshold: float = Form(VAD_DEFAULT_THRESHOLD),
        min_silence_ms: int = Form(VAD_DEFAULT_MIN_SILENCE_MS),
    ):
        s_thr = _positive_finite("spoof_threshold", spoof_threshold, minimum=0.0, maximum=1.0)
        wm_thr = _positive_finite("watermark_threshold", watermark_threshold, minimum=0.0, maximum=1.0)
        wm_sec = _positive_finite("watermark_sample_sec", watermark_sample_sec, minimum=0.5, maximum=60.0)
        m_sec = _positive_finite("min_active_sec", min_active_sec, minimum=0.0, maximum=60.0)
        w_sec = _positive_finite("window_sec", window_sec, minimum=0.5, maximum=30.0)
        h_sec = _positive_finite("hop_sec", hop_sec, minimum=0.25, maximum=30.0)
        v_thr = _positive_finite("vad_threshold", vad_threshold, minimum=0.01, maximum=0.99)
        if min_silence_ms < 50 or min_silence_ms > 5000:
            raise HTTPException(status_code=400, detail="Invalid parameter: min_silence_ms")

        ref_matrix = parse_embeddings_json(reference_embeddings, field_name="reference_embeddings", allow_empty=False)
        cohort_matrix: np.ndarray | None = None
        if cohort_embeddings is not None and cohort_embeddings.strip():
            parsed_cohort = parse_embeddings_json(cohort_embeddings, field_name="cohort_embeddings", allow_empty=True)
            if parsed_cohort.shape[0] >= 2:
                cohort_matrix = parsed_cohort
            else:
                zero_array(parsed_cohort)

        use_uas = cohort_matrix is not None
        eff_pass = (
            float(pass_threshold)
            if pass_threshold is not None
            else (DEFAULT_UAS_PASS if use_uas else DEFAULT_COSINE_PASS)
        )
        eff_border = (
            float(borderline_threshold)
            if borderline_threshold is not None
            else (DEFAULT_UAS_BORDERLINE if use_uas else DEFAULT_COSINE_BORDERLINE)
        )
        if not math.isfinite(eff_pass) or not math.isfinite(eff_border) or eff_border > eff_pass:
            _zero_arrays([ref_matrix, cohort_matrix])
            raise HTTPException(status_code=400, detail="Invalid pass_threshold / borderline_threshold")

        models: ModelRegistry = application.state.models
        if (
            models.vad is None
            or models.encoder is None
            or models.spoof is None
            or models.watermark is None
            or models.nap_matrix is None
            or not models.commercial_clean
        ):
            _zero_arrays([ref_matrix, cohort_matrix])
            raise HTTPException(status_code=503, detail="Orthogonal verification models unavailable")

        tmp_path: Path | None = None
        try:
            tmp_path = await _stream_upload_to_temp(file)
            async with inference_semaphore:
                return await asyncio.to_thread(
                    _run_orthogonal_gates,
                    models,
                    tmp_path,
                    ref_matrix,
                    cohort_matrix,
                    pass_threshold=eff_pass,
                    borderline_threshold=eff_border,
                    spoof_threshold=s_thr,
                    watermark_threshold=wm_thr,
                    watermark_sample_sec=wm_sec,
                    min_active_sec=m_sec,
                    window_sec=w_sec,
                    hop_sec=h_sec,
                    vad_threshold=v_thr,
                    min_silence_ms=min_silence_ms,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            _zero_arrays([ref_matrix, cohort_matrix])
            if tmp_path is not None:
                await asyncio.to_thread(_secure_unlink, tmp_path)

    @application.post("/vocal/analyze", dependencies=[Depends(_require_auth)])
    async def vocal_analyze(
        file: UploadFile = File(...),
        lines: str | None = Form(None),
    ):
        try:
            parsed_lines = _parse_vocal_lines_json(lines)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        models: ModelRegistry = application.state.models
        if (
            models.vad is None
            or models.encoder is None
            or models.nap_matrix is None
            or not models.commercial_clean
            or (models.gender_centroids is None and load_gender_centroids() is None)
        ):
            raise HTTPException(status_code=503, detail="Verification models unavailable")

        tmp_path = await _stream_upload_to_temp(file)
        try:
            async with inference_semaphore:
                return await asyncio.to_thread(
                    _run_vocal_analyze,
                    models,
                    tmp_path,
                    parsed_lines,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            await asyncio.to_thread(_secure_unlink, tmp_path)

    return application


app = create_app()
