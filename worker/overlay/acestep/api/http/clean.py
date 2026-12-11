"""Inworld Voice Isolator (Apache-2.0, 64M offline) vocal pre-cleaning & SwiftF0 pitch stats.

Loads weights strictly from GCS-staged local storage (zero runtime HuggingFace requests)
and executes on an isolated lock & CUDA stream alongside frozen ACE-Step models.
"""
from __future__ import annotations

import asyncio
import contextlib
import math
import os
from pathlib import Path
import queue
import sys
from threading import RLock
import time
from typing import Any, Iterator, Literal, Optional
import urllib.parse

from fastapi import Depends, Header, HTTPException, Request
import numpy as np
from pydantic import BaseModel, Field
import torch
from acestep.audio_utils import resample_audio

from acestep.api.gpu import _cancellable_lock, run_gpu
from acestep.api.http.cancel import (
    JobCancelledError,
    cancel_context,
    check_active_job_cancelled,
    clear_cancelled,
    is_cancelled,
)
from acestep.api.http import separate as separate_http
from acestep.api.http.separate import _load_stereo_tensor, _local_source, _write_stem_audio
from acestep.api.jobs.durable import QueueFull
from acestep.api.media import audio_cache_enabled, cache_audio_files, fetch_cached_url
from acestep.api.net import DownloadError, public_url
from acestep.api.worker_runtime import run_job_http_wait

SWIFTF0_SR = 16000
SWIFTF0_HOP = 256
SWIFTF0_FRAME_PERIOD = SWIFTF0_HOP / float(SWIFTF0_SR)
SWIFTF0_FMIN = 46.875
SWIFTF0_FMAX = 2093.75
SWIFTF0_WINDOW_FRAMES = 3000
SWIFTF0_LEFT_FRAMES = 8
SWIFTF0_LOOKAHEAD_FRAMES = 4
SWIFTF0_SILENCE_PEAK = 1e-4

SWIFTF0_POOL_SIZE = 4

_CLEAN_LOCK = RLock()
_CLEAN_STREAM_LOCK = RLock()
_SWIFTF0_LOCK = RLock()
_INWORLD_ISOLATOR: Any = None
_INWORLD_MODEL_KEY: Optional[tuple[str, str]] = None
_SWIFTF0_SESSION: Any = None
_SWIFTF0_POOL: Optional[queue.Queue[Any]] = None
_SWIFTF0_KEY: Optional[str] = None
_CLEAN_STREAM: Any = None


def default_inworld_model_path() -> Path:
    explicit = os.getenv("ACESTEP_INWORLD_MODEL", "").strip()
    if explicit:
        return Path(explicit)
    for env_key in ("ACESTEP_CHECKPOINTS_DIR", "CHECKPOINTS_DIR"):
        root = os.getenv(env_key, "").strip()
        if root:
            return Path(root) / "voice" / "inworld-voice-isolator" / "denoiser.safetensors"
    return Path("/checkpoints/voice/inworld-voice-isolator/denoiser.safetensors")


def default_swiftf0_model_path() -> Path:
    explicit = os.getenv("ACESTEP_SWIFTF0_MODEL", "").strip()
    if explicit:
        return Path(explicit)
    for env_key in ("ACESTEP_CHECKPOINTS_DIR", "CHECKPOINTS_DIR"):
        root = os.getenv(env_key, "").strip()
        if root:
            p1 = Path(root) / "voice" / "hsvc-cache" / "predictors" / "swift.onnx"
            if p1.is_file():
                return p1
            return Path(root) / "voice" / "swiftf0" / "swift.onnx"
    return Path("/checkpoints/voice/hsvc-cache/predictors/swift.onnx")


def _get_clean_stream() -> Any:
    global _CLEAN_STREAM
    if (
        torch.cuda.is_available()
        and hasattr(torch.cuda, "Stream")
        and hasattr(torch.cuda, "stream")
    ):
        if _CLEAN_STREAM is None:
            with _CLEAN_STREAM_LOCK:
                if _CLEAN_STREAM is None:
                    _CLEAN_STREAM = torch.cuda.Stream()
        return _CLEAN_STREAM
    return None


def _wait_current_stream(stream: Any) -> None:
    """Order *stream* strictly after the caller's current CUDA stream (zero cross-stream read races)."""
    if (
        stream is not None
        and hasattr(stream, "wait_stream")
        and hasattr(torch.cuda, "current_stream")
    ):
        stream.wait_stream(torch.cuda.current_stream())


def _resolve_swiftf0_pool_size(pool_size: Optional[int] = None) -> int:
    if pool_size is not None:
        return max(1, min(16, int(pool_size)))
    raw = os.getenv("ACESTEP_SWIFTF0_POOL_SIZE", "").strip()
    if raw:
        try:
            return max(1, min(16, int(raw)))
        except ValueError:
            pass
    return SWIFTF0_POOL_SIZE


def _build_swiftf0_session(resolved: Path) -> Any:
    if not resolved.is_file():
        raise FileNotFoundError(
            f"SwiftF0 ONNX weights missing at {resolved} (expected staged from GCS)"
        )
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(resolved), sess_options=opts, providers=["CPUExecutionProvider"])


def get_swiftf0_pool(model_path: Optional[Path] = None, *, pool_size: Optional[int] = None) -> queue.Queue[Any]:
    """Return a cached 4-session queue.Queue pool of MIT SwiftF0 ONNX Runtime sessions."""
    global _SWIFTF0_POOL, _SWIFTF0_SESSION, _SWIFTF0_KEY
    resolved = Path(model_path) if model_path is not None else default_swiftf0_model_path()
    size = _resolve_swiftf0_pool_size(pool_size)
    key = f"{resolved.resolve()}:{size}"
    if _SWIFTF0_POOL is not None and _SWIFTF0_KEY == key:
        return _SWIFTF0_POOL
    with _cancellable_lock(_SWIFTF0_LOCK, poll_sec=0.05):
        if _SWIFTF0_POOL is not None and _SWIFTF0_KEY == key:
            return _SWIFTF0_POOL
        pool: queue.Queue[Any] = queue.Queue(maxsize=size)
        first_sess: Any = None
        for _ in range(size):
            sess = _build_swiftf0_session(resolved)
            if first_sess is None:
                first_sess = sess
            pool.put(sess)
        _SWIFTF0_POOL = pool
        _SWIFTF0_SESSION = first_sess
        _SWIFTF0_KEY = key
        return pool


def get_swiftf0_session(model_path: Optional[Path] = None) -> Any:
    """Return a cached ONNX Runtime InferenceSession for MIT SwiftF0 v0.3.0 (backed by the session pool)."""
    get_swiftf0_pool(model_path=model_path)
    return _SWIFTF0_SESSION


@contextlib.contextmanager
def _checkout_swiftf0_session(model_path: Optional[Path] = None) -> Iterator[Any]:
    """Check out one dedicated SwiftF0 session from the pool with <50 ms cancellation polling."""
    pool = get_swiftf0_pool(model_path=model_path)
    check_active_job_cancelled()
    while True:
        try:
            sess = pool.get(timeout=0.05)
            break
        except queue.Empty:
            check_active_job_cancelled()
    try:
        check_active_job_cancelled()
        yield sess
    finally:
        pool.put(sess)


def _repair_subharmonics(pitch: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """Repair isolated octave/subharmonic dips bounded by confident upper-register anchors."""
    corrected = pitch.copy()
    n = len(pitch)
    i = 1
    while i < n - 1:
        if not np.isfinite(pitch[i - 1 : i + 1]).all() or np.any(pitch[i - 1 : i + 1] <= 0):
            i += 1
            continue
        if conf[i - 1] < 0.5 or not (0.3 <= conf[i] < 0.95):
            i += 1
            continue
        ratio = pitch[i - 1] / pitch[i]
        factor = min((2.0, 3.0), key=lambda v: abs(np.log2(max(ratio / v, 1e-6))))
        if abs(1200.0 * np.log2(max(ratio / factor, 1e-6))) > 100.0:
            i += 1
            continue
        j = i
        while j < n and (j - i) * SWIFTF0_FRAME_PERIOD < 1.0:
            if not np.isfinite(pitch[j]) or pitch[j] <= 0 or not (0.3 <= conf[j] < 0.95):
                break
            prev = pitch[i - 1] if j == i else pitch[j - 1] * factor
            if abs(1200.0 * np.log2(max((pitch[j] * factor) / prev, 1e-6))) > 100.0:
                break
            j += 1
        if j > i and j < n and np.isfinite(pitch[j]) and pitch[j] > 0 and conf[j] >= 0.5:
            ret_err = abs(1200.0 * np.log2(max(pitch[j] / (pitch[j - 1] * factor), 1e-6)))
            anc_err = abs(1200.0 * np.log2(max(pitch[j] / pitch[i - 1], 1e-6)))
            if ret_err <= 100.0 and anc_err <= 150.0:
                corrected[i:j] *= factor
                i = j + 1
                continue
        i += 1
    return corrected


def extract_swiftf0_100hz(
    wav_16k: np.ndarray,
    n_frames: int,
    *,
    f0_min: float = 50.0,
    f0_max: float = 2000.0,
    threshold: float = 0.5,
    session: Any = None,
    model_path: Optional[Path] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned 100 Hz ``(f0_100hz, vuv_conf)`` from a 16 kHz mono float32 waveform."""
    wav = np.ascontiguousarray(wav_16k, dtype=np.float32).reshape(-1)
    if wav.size == 0 or n_frames <= 0:
        return np.zeros(max(0, n_frames), dtype=np.float32), np.zeros(max(0, n_frames), dtype=np.float32)

    fmin = max(SWIFTF0_FMIN, float(f0_min))
    fmax = min(SWIFTF0_FMAX, float(f0_max))
    if fmax <= fmin:
        fmin, fmax = SWIFTF0_FMIN, SWIFTF0_FMAX

    n = max(1, len(wav) // SWIFTF0_HOP)
    p_parts: list[np.ndarray] = []
    c_parts: list[np.ndarray] = []

    def _run_windows(sess: Any) -> None:
        for start in range(0, n, SWIFTF0_WINDOW_FRAMES):
            check_active_job_cancelled()
            end = min(start + SWIFTF0_WINDOW_FRAMES, n)
            left = max(0, start - SWIFTF0_LEFT_FRAMES)
            window = (
                wav[left * SWIFTF0_HOP : (end + SWIFTF0_LOOKAHEAD_FRAMES) * SWIFTF0_HOP]
                if end < n
                else wav[left * SWIFTF0_HOP :]
            )
            pitch_out, conf_out = sess.run(
                ["pitch", "confidence"],
                {
                    "audio": window[None, :].astype(np.float32, copy=False),
                    "fmin": np.asarray(fmin, dtype=np.float32),
                    "fmax": np.asarray(fmax, dtype=np.float32),
                },
            )
            pw = np.asarray(pitch_out[0], dtype=np.float64)
            cw = np.asarray(conf_out[0], dtype=np.float64)
            nw = len(cw)
            if nw > 0 and len(window) >= nw * SWIFTF0_HOP:
                hops = window[: nw * SWIFTF0_HOP].reshape(nw, SWIFTF0_HOP)
                cw[np.abs(hops).max(axis=1) < SWIFTF0_SILENCE_PEAK] = 0.0
            p_parts.append(pw[start - left : end - left])
            c_parts.append(cw[start - left : end - left])

    if session is not None:
        _run_windows(session)
    else:
        with _checkout_swiftf0_session(model_path=model_path) as pooled_sess:
            _run_windows(pooled_sess)

    pitch = np.concatenate(p_parts) if p_parts else np.zeros(1, dtype=np.float64)
    conf = np.concatenate(c_parts) if c_parts else np.zeros(1, dtype=np.float64)
    pitch = _repair_subharmonics(pitch, conf)

    src_t = np.arange(len(pitch), dtype=np.float64) * SWIFTF0_FRAME_PERIOD
    dst_t = np.arange(n_frames, dtype=np.float64) * 0.01
    vuv_100 = np.interp(dst_t, src_t, np.clip(conf, 0.0, 1.0)).astype(np.float32)

    voiced_src = (conf >= threshold) & (pitch >= fmin) & (pitch <= fmax)
    f0_100 = np.zeros(n_frames, dtype=np.float32)
    if np.any(voiced_src):
        idx_nearest = np.clip(np.round(dst_t / SWIFTF0_FRAME_PERIOD).astype(int), 0, len(pitch) - 1)
        v_dst = voiced_src[idx_nearest] & (vuv_100 >= threshold)
        if np.any(v_dst):
            log_p = np.log2(np.maximum(pitch[voiced_src], 1.0))
            log_interp = np.interp(dst_t[v_dst], src_t[voiced_src], log_p)
            f0_100[v_dst] = np.power(2.0, log_interp).astype(np.float32)
    return f0_100, vuv_100


def compute_f0_stats(
    audio_mono: np.ndarray,
    sample_rate: int,
    *,
    session: Any = None,
    model_path: Optional[Path] = None,
) -> tuple[Optional[float], Optional[float]]:
    """Compute voiced ``(median_f0_hz, f0_iqr_st)`` using MIT SwiftF0.

    ``f0_iqr_st`` is the interquartile pitch span in semitones (``12 * log2(p75 / p25)``),
    cleanly distinguishing narrow-range conversational speech (typically < 4 st) from
    melodic singing (typically 5–14+ st).
    """
    mono = np.asarray(audio_mono, dtype=np.float32).reshape(-1)
    if mono.size == 0 or sample_rate <= 0:
        return None, None
    wav_16k = (
        resample_audio(mono, sample_rate, SWIFTF0_SR, axis=-1)
        if sample_rate != SWIFTF0_SR
        else mono
    )
    n_frames = max(1, int(round(len(wav_16k) / float(SWIFTF0_SR) * 100.0)))
    f0, _ = extract_swiftf0_100hz(wav_16k, n_frames, session=session, model_path=model_path)
    voiced = f0[f0 >= SWIFTF0_FMIN]
    if voiced.size == 0:
        return None, None
    median_hz = round(float(np.median(voiced)), 2)
    iqr_st: Optional[float] = None
    if voiced.size >= 4:
        p25, p75 = np.percentile(voiced, [25.0, 75.0])
        if p25 > 0.0 and p75 >= p25:
            iqr_st = round(float(12.0 * math.log2(float(p75) / float(p25))), 2)
    return median_hz, iqr_st


def compute_median_f0_hz(
    audio_mono: np.ndarray,
    sample_rate: int,
    *,
    session: Any = None,
    model_path: Optional[Path] = None,
) -> Optional[float]:
    """Compute median voiced singing/speech F0 in Hz using MIT SwiftF0."""
    median_hz, _ = compute_f0_stats(audio_mono, sample_rate, session=session, model_path=model_path)
    return median_hz


def get_inworld_isolator(model_path: Optional[Path] = None, device: Optional[str] = None) -> Any:
    """Return cached Inworld VoiceIsolator loaded strictly from local GCS-staged safetensors."""
    global _INWORLD_ISOLATOR, _INWORLD_MODEL_KEY
    resolved = Path(model_path) if model_path is not None else default_inworld_model_path()
    resolved_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (str(resolved.resolve()), resolved_dev)
    with _cancellable_lock(_CLEAN_LOCK, poll_sec=0.05):
        if _INWORLD_ISOLATOR is not None and _INWORLD_MODEL_KEY == key:
            return _INWORLD_ISOLATOR
        if not resolved.is_file():
            raise FileNotFoundError(
                f"Inworld Voice Isolator weights missing at {resolved} (expected staged from GCS)"
            )
        from inworld.voice_isolation import VoiceIsolator

        isolator = VoiceIsolator(str(resolved), device=resolved_dev, mode="offline")
        _INWORLD_ISOLATOR = isolator
        _INWORLD_MODEL_KEY = key
        return isolator


def warmup_inworld_isolator(
    model_path: Optional[Path] = None,
    *,
    swift_path: Optional[Path] = None,
    device: Optional[str] = None,
) -> Any:
    """Warm-load Inworld VoiceIsolator + 4-session SwiftF0 pool and run a 1s CUDA warmup pass."""
    iso = get_inworld_isolator(model_path=model_path, device=device)
    t_grid = np.arange(48000, dtype=np.float32) / 48000.0
    dummy_1s = (0.1 * np.sin(2.0 * np.pi * 220.0 * t_grid)).astype(np.float32)
    _ = denoise_vocal(dummy_1s, 48000, isolator=iso)
    swift_resolved = Path(swift_path) if swift_path is not None else default_swiftf0_model_path()
    if swift_resolved.is_file():
        get_swiftf0_pool(model_path=swift_resolved)
        _ = compute_f0_stats(dummy_1s, 48000, model_path=swift_resolved)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return iso


def denoise_vocal(
    audio_mono: np.ndarray,
    sample_rate: int,
    *,
    isolator: Any = None,
    model_path: Optional[Path] = None,
) -> np.ndarray:
    """Denoise mono vocal audio at 48 kHz using Inworld Voice Isolator (64M offline)."""
    mono = np.ascontiguousarray(audio_mono, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return mono
    iso = isolator if isolator is not None else get_inworld_isolator(model_path=model_path)
    stream = _get_clean_stream() if getattr(iso, "device", None) and iso.device.type == "cuda" else None
    with _cancellable_lock(_CLEAN_LOCK, poll_sec=0.05), torch.inference_mode():
        if stream is not None:
            _wait_current_stream(stream)
            with torch.cuda.stream(stream):
                cleaned = iso.isolate(mono, sample_rate, output_sample_rate=48000)
            stream.synchronize()
        else:
            cleaned = iso.isolate(mono, sample_rate, output_sample_rate=48000)
    out = np.asarray(cleaned, dtype=np.float32).reshape(-1)
    return np.ascontiguousarray(np.clip(out, -1.0, 1.0), dtype=np.float32)


def select_best_active_window(
    audio: np.ndarray,
    sample_rate: int,
    max_duration_sec: float,
) -> np.ndarray:
    """Pick the highest-energy contiguous window of length ``<= max_duration_sec`` with 25ms edge fades."""
    max_samples = max(1, int(round(float(max_duration_sec) * sample_rate)))
    n_samples = int(audio.shape[-1])
    if n_samples <= max_samples:
        return audio

    mono = audio.mean(axis=0) if audio.ndim == 2 else audio
    hop = max(1, int(round(0.1 * sample_rate)))  # 100 ms frames
    n_frames = n_samples // hop
    win_frames = max(1, min(n_frames, max_samples // hop))
    if n_frames > win_frames:
        blocks = mono[: n_frames * hop].reshape(n_frames, hop)
        rms = np.sqrt(np.mean(blocks * blocks, axis=1, dtype=np.float32))
        active = (rms >= max(0.01, float(np.percentile(rms, 60)) * 0.25)).astype(np.float32)
        score = active + np.clip(rms / max(float(np.percentile(rms, 95)), 1e-4), 0.0, 1.0) * 0.35
        cs = np.cumsum(np.pad(score, (1, 0), mode="constant"), dtype=np.float64)
        best_frame = int(np.argmax(cs[win_frames:] - cs[:-win_frames]))
        start = min(best_frame * hop, n_samples - max_samples)
    else:
        start = 0

    sliced = np.array(audio[..., start : start + max_samples], dtype=np.float32, copy=True)
    fade = min(int(round(0.025 * sample_rate)), sliced.shape[-1] // 8)
    if fade > 1:
        t = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        fade_in = 0.5 * (1.0 - np.cos(np.pi * t))
        fade_out = 0.5 * (1.0 + np.cos(np.pi * t))
        sliced[..., :fade] *= fade_in
        sliced[..., -fade:] *= fade_out
    return np.ascontiguousarray(sliced, dtype=np.float32)


class CleanRequest(BaseModel):
    src_audio_path: str
    denoise: bool = True
    isolate_lead: bool = False
    max_duration_sec: Optional[float] = Field(default=None, gt=0.5, le=360.0)
    audio_format: Optional[Literal["wav", "wav32", "flac", "mp3"]] = "wav"
    wait: bool = True


def _execute_clean(
    temp_dir: Path,
    source: Path,
    job_id: str,
    *,
    denoise: bool = True,
    isolate_lead: bool = False,
    max_duration_sec: Optional[float] = None,
    audio_format: str = "wav",
) -> dict[str, Any]:
    t0 = time.monotonic()
    t_iso = 0.0
    t_den = 0.0
    if isolate_lead:
        # Gate singing vocal extraction through clean-room / readiness enforcement (sanitized HTTP 503).
        separate_http._assert_model_ready(separate_http.resolve_vocal_isolation_model())
        t1 = time.monotonic()
        iso_paths: list[Path] = []
        try:
            try:
                iso_res = separate_http.execute_vocal_isolation(
                    temp_dir,
                    source,
                    f"{job_id}_iso",
                    need_instrumental=False,
                    audio_format="wav",
                )
            except FileNotFoundError as exc:
                print(f"[Clean] Vocal isolation checkpoint unavailable: {exc}", flush=True)
                raise HTTPException(503, "This separation mode is temporarily unavailable") from exc
            iso_paths = [Path(p) for p in (iso_res.get("audio_paths") or [])]
            vocals_path = next(
                (p for p in iso_paths if "vocals" in p.name.lower()),
                iso_paths[0] if iso_paths else None,
            )
            if vocals_path is None or not vocals_path.is_file():
                raise RuntimeError("Vocal isolation did not produce a vocals stem")
            wav_t, sr = _load_stereo_tensor(vocals_path)
            stereo = wav_t.numpy()
            check_active_job_cancelled()
            mono_iso = stereo.mean(axis=0).astype(np.float32, copy=False)
            if sr != 48000:
                mono_48k = resample_audio(mono_iso, sr, 48000, axis=-1)
            else:
                mono_48k = np.ascontiguousarray(mono_iso, dtype=np.float32)
        finally:
            for iso_path in iso_paths:
                try:
                    iso_path.unlink(missing_ok=True)
                except OSError as exc:
                    print(f"[Clean] Failed to remove temp isolation stem {iso_path}: {exc}", flush=True)
        t_iso = time.monotonic() - t1
    else:
        wav_t, sr = _load_stereo_tensor(source)
        stereo = wav_t.numpy()
        check_active_job_cancelled()
        mono_in = stereo.mean(axis=0).astype(np.float32, copy=False)
        if sr != 48000:
            mono_48k = resample_audio(mono_in, sr, 48000, axis=-1)
        else:
            mono_48k = np.ascontiguousarray(mono_in, dtype=np.float32)

    check_active_job_cancelled()
    if denoise:
        t2 = time.monotonic()
        mono_48k = denoise_vocal(mono_48k, 48000)
        t_den = time.monotonic() - t2

    check_active_job_cancelled()
    if max_duration_sec is not None:
        mono_48k = select_best_active_window(mono_48k, 48000, float(max_duration_sec))

    median_f0_hz: Optional[float] = None
    f0_iqr_st: Optional[float] = None
    try:
        median_f0_hz, f0_iqr_st = compute_f0_stats(mono_48k, 48000)
    except FileNotFoundError:
        median_f0_hz, f0_iqr_st = None, None

    stereo_out = np.stack([mono_48k, mono_48k], axis=1)  # [T, 2]
    out_path = _write_stem_audio(temp_dir / f"{job_id}_clean.wav", stereo_out, 48000, audio_format or "wav")
    audio_url = "/v1/audio?" + urllib.parse.urlencode({"path": str(out_path)})
    total = time.monotonic() - t0
    return {
        "task_id": job_id,
        "status": "ready",
        "audio_url": audio_url,
        "audio_paths": [str(out_path)],
        "metas": {
            "duration_sec": round(len(mono_48k) / 48000.0, 3),
            "median_f0_hz": median_f0_hz,
            "f0_iqr_st": f0_iqr_st,
            "denoised": bool(denoise),
            "isolated": bool(isolate_lead),
            "timings_sec": {
                "isolate": round(t_iso, 3),
                "denoise": round(t_den, 3),
                "total": round(total, 3),
            },
        },
    }


async def execute_clean_job(state: Any, store: Any, job_id: str, req: dict[str, Any]) -> None:
    await asyncio.to_thread(store.mark_running, job_id)
    temp_dir = Path(state.temp_audio_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    src = str(req["src_audio_path"])
    remote = urllib.parse.urlsplit(src).scheme in ("http", "https")
    input_path = temp_dir / f"{job_id}_clean_input.audio"
    try:
        if await asyncio.to_thread(is_cancelled, store, job_id):
            raise JobCancelledError("Cancelled by user")
        if remote:
            source = await asyncio.to_thread(fetch_cached_url, src, temp_target=input_path, max_files=16)
        else:
            source = await asyncio.to_thread(_local_source, src, temp_dir, store)
        if await asyncio.to_thread(is_cancelled, store, job_id):
            raise JobCancelledError("Cancelled by user")

        def _run_cancellable() -> dict[str, Any]:
            with cancel_context(store, job_id):
                return _execute_clean(
                    temp_dir,
                    source,
                    job_id,
                    denoise=bool(req.get("denoise", True)),
                    isolate_lead=bool(req.get("isolate_lead", False)),
                    max_duration_sec=req.get("max_duration_sec"),
                    audio_format=str(req.get("audio_format") or "wav"),
                )

        result = await run_gpu(state, _run_cancellable, shared=True)
        if await asyncio.to_thread(is_cancelled, store, job_id):
            raise JobCancelledError("Cancelled by user")
        if audio_cache_enabled():
            audio_paths = result.get("audio_paths") or []
            if audio_paths:
                await asyncio.to_thread(cache_audio_files, store, audio_paths, max_workers=2)
        await asyncio.to_thread(store.mark_succeeded, job_id, result)
    except JobCancelledError:
        await asyncio.to_thread(store.mark_failed, job_id, "Cancelled by user")
    except asyncio.CancelledError:
        if await asyncio.to_thread(is_cancelled, store, job_id):
            await asyncio.to_thread(store.mark_failed, job_id, "Cancelled by user")
        else:
            print(
                f"[Clean] Task {job_id} interrupted by asyncio.CancelledError without user cancellation",
                file=sys.stderr,
                flush=True,
            )
        raise
    except Exception as exc:
        err_msg = str(exc).strip() or type(exc).__name__
        print(
            f"[Clean] Job {job_id} failed: {type(exc).__name__}: {err_msg}",
            file=sys.stderr,
            flush=True,
        )
        await asyncio.to_thread(store.mark_failed, job_id, err_msg)
        raise
    finally:
        clear_cancelled(job_id)
        if remote:
            try:
                input_path.unlink(missing_ok=True)
            except OSError as exc:
                print(f"[Clean] Failed to remove temp input {input_path}: {exc}", flush=True)


def register_clean_route(app: Any, verify_api_key: Any, wrap_response: Any, store: Any) -> None:
    @app.post("/voice/clean")
    @app.post("/v1/voice/clean")
    async def clean_endpoint(
        req: CleanRequest,
        request: Request,
        idempotency_key: Optional[str] = Header(None),
        _: None = Depends(verify_api_key),
    ):
        if not req.src_audio_path:
            raise HTTPException(400, "src_audio_path is required")
        src = req.src_audio_path
        if urllib.parse.urlsplit(src).scheme not in ("http", "https"):
            await asyncio.to_thread(_local_source, src, Path(request.app.state.temp_audio_dir), store)
        else:
            try:
                await asyncio.to_thread(public_url, src)
            except DownloadError as exc:
                raise HTTPException(exc.status_code, exc.detail) from exc
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(500, f"Voice clean failed: {exc}") from exc
        if req.isolate_lead:
            separate_http._assert_model_ready(separate_http.resolve_vocal_isolation_model())
        try:
            record, _ = await asyncio.to_thread(
                app.state.job_queue.admit,
                req,
                kind="voice_clean",
                job_id=idempotency_key,
            )
        except QueueFull as exc:
            raise HTTPException(429, "Server busy: queue is full") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if not req.wait:
            return wrap_response({"task_id": record.job_id, "status": record.status})
        wait_timeout = float(
            os.environ.get("ACESTEP_CLEAN_WAIT_TIMEOUT_SEC")
            or os.environ.get("ACESTEP_ISOLATE_WAIT_TIMEOUT_SEC")
            or "90.0"
        )
        waited, timed_out = await run_job_http_wait(app.state, store, record.job_id, wait_timeout)
        if timed_out:
            cur = waited or record
            return wrap_response({"task_id": record.job_id, "status": cur.status})
        record = waited or record
        if record.status == "failed":
            raise HTTPException(500, f"Voice clean failed: {record.error}")
        return wrap_response(record.result)
