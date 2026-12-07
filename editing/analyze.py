"""Librosa 1.0.1 musical analysis worker supporting isolated ASGI HTTP and local stdio."""
from __future__ import annotations

import asyncio
import base64
import hmac
import json
import math
import os
import sys
import tempfile
import traceback
import numpy as np
import librosa


def _install_numba_cache_guard() -> None:
    """Serialize shared Numba cache compilation across processes and rebuild mismatched gufunc wrappers.

    Numba caches @guvectorize kernels and their C wrappers (guf-*.nbc) as two separate
    files keyed only by signature, while embedding a process-local counter in the LLVM
    mangled symbol name. Concurrent processes sharing NUMBA_CACHE_DIR can interleave
    writes so the cached wrapper lacks the kernel's mangled symbol, causing
    get_pointer_to_function() to return 0 and NumPy to SIGSEGV at 0x0.
    """
    try:
        from numba.core import config as numba_config
        from numba.core.compiler_lock import global_compiler_lock
        from numba.np.ufunc import gufunc as numba_gufunc
        from numba.np.ufunc import wrappers as numba_wrappers
    except ImportError:
        return

    if getattr(global_compiler_lock, "_cache_guarded", False):
        return

    try:
        import fcntl
    except ImportError:
        fcntl = None  # type: ignore[assignment]

    if fcntl is not None:
        orig_acquire = global_compiler_lock.acquire
        orig_release = global_compiler_lock.release
        flock_depth = 0
        flock_fd: int | None = None

        def _lock_path() -> str:
            cache_dir = numba_config.CACHE_DIR or os.environ.get("NUMBA_CACHE_DIR") or ""
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
                return os.path.join(cache_dir, ".compile.lock")
            return os.path.join(tempfile.gettempdir(), "numba-compile.lock")

        def _acquire() -> None:
            nonlocal flock_depth, flock_fd
            orig_acquire()
            if flock_depth == 0:
                fd: int | None = None
                try:
                    fd = os.open(_lock_path(), os.O_CREAT | os.O_RDWR, 0o600)
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    flock_fd = fd
                except OSError:
                    if fd is not None:
                        os.close(fd)
                    flock_fd = None
                except BaseException:
                    if fd is not None:
                        os.close(fd)
                    orig_release()
                    raise
            flock_depth += 1

        def _release() -> None:
            nonlocal flock_depth, flock_fd
            try:
                if flock_depth > 0:
                    flock_depth -= 1
                if flock_depth == 0 and flock_fd is not None:
                    fd = flock_fd
                    flock_fd = None
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    finally:
                        os.close(fd)
            finally:
                orig_release()

        global_compiler_lock.acquire = _acquire
        global_compiler_lock.release = _release

    orig_compile_wrapper = numba_wrappers._GufuncWrapper._compile_wrapper

    def _safe_compile_wrapper(self, wrapper_name):
        wrapperlib = orig_compile_wrapper(self, wrapper_name)
        if not self.is_parfors and wrapperlib.get_pointer_to_function(wrapper_name) == 0:
            wrapperlib = self.context.codegen().create_library(str(self))
            wrapperlib.enable_object_caching()
            self._build_wrapper(wrapperlib, wrapper_name)
            self.cache.save_overload(self.cres.signature, wrapperlib)
        return wrapperlib

    orig_gufunc_call = numba_gufunc.GUFunc.__call__
    find_loop = numba_gufunc.ufunc_find_matching_loop

    def _locked_gufunc_call(self, *args, **kwargs):
        if not self._frozen and self.is_dynamic:
            call_args = args + (kwargs["out"],) if "out" in kwargs else args
            if self._num_args_match(*call_args):
                ewise = self._get_ewise_dtypes(call_args)
                if not (self.ufunc and find_loop(self.ufunc, ewise)):
                    with global_compiler_lock:
                        ewise = self._get_ewise_dtypes(call_args)
                        if not (self.ufunc and find_loop(self.ufunc, ewise)):
                            if self.find_ewise_function(ewise) == (None, None):
                                self.add(self._get_function_type(*call_args))
                            self.build_ufunc()
        return orig_gufunc_call(self, *args, **kwargs)

    numba_wrappers._GufuncWrapper._compile_wrapper = _safe_compile_wrapper
    numba_gufunc.GUFunc.__call__ = _locked_gufunc_call
    global_compiler_lock._cache_guarded = True


_install_numba_cache_guard()

_SR_TARGET = 22050
_N_FFT = 2048
_HOP_LENGTH = 512


def round3(val: float) -> float:
    return round(float(val), 3)


def _compute_peaks(y: np.ndarray, sr: int, start_sec: float, end_sec: float, bins: int = 64) -> list[float]:
    n = len(y)
    if n == 0 or sr <= 0:
        return [0.0] * bins
    s_idx = max(0, min(n - 1, int(round(start_sec * sr))))
    e_idx = max(s_idx + 1, min(n, int(round(end_sec * sr))))
    seg = np.abs(y[s_idx:e_idx])
    seg_len = len(seg)
    if seg_len == 0:
        return [0.0] * bins
    raw = np.zeros(bins, dtype=np.float32)
    for i in range(bins):
        b0 = (i * seg_len) // bins
        b1 = max(b0 + 1, ((i + 1) * seg_len) // bins)
        chunk = seg[b0:b1]
        if len(chunk) > 0:
            rms_v = float(np.sqrt(np.mean(chunk * chunk)))
            p95_v = float(np.percentile(chunk, 95))
            raw[i] = 0.45 * rms_v + 0.55 * p95_v
    top = float(np.max(raw))
    if top <= 1e-6:
        return [0.08] * bins
    norm = np.clip(raw / top, 0.06, 1.0)
    return [round3(v) for v in norm]


def _load_audio(path: str, meter: int) -> tuple[np.ndarray, int, float, int]:
    y, sr = librosa.load(path, sr=_SR_TARGET, mono=True, dtype=np.float32)
    duration_sec = float(len(y) / sr) if len(y) > 0 else 0.0
    if duration_sec <= 0.0:
        raise ValueError("Empty audio buffer")
    return y, sr, duration_sec, max(2, min(7, int(meter or 4)))


def _extract_spectral_beats(y: np.ndarray, sr: int, hint_bpm: float | None) -> dict:
    S = np.abs(librosa.stft(y, n_fft=_N_FFT, hop_length=_HOP_LENGTH)).astype(np.float32)
    S_pow = S ** 2
    M_db = librosa.power_to_db(librosa.feature.melspectrogram(S=S_pow, sr=sr), ref=np.max)
    n_frames = int(S.shape[1])

    onset_env = librosa.onset.onset_strength(S=M_db, sr=sr, hop_length=_HOP_LENGTH)
    p98_onset = float(np.percentile(onset_env, 98)) if len(onset_env) > 0 else 1.0
    if p98_onset <= 1e-6:
        p98_onset = 1.0
    onset_norm = np.clip(onset_env / p98_onset, 0.0, 1.0)

    start_bpm = float(hint_bpm) if (hint_bpm is not None and 45.0 <= float(hint_bpm) <= 240.0) else 120.0
    tempo_raw, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=_HOP_LENGTH,
        start_bpm=start_bpm,
        trim=False,
    )
    detected_bpm = float(np.atleast_1d(tempo_raw)[0]) if np.size(tempo_raw) > 0 else start_bpm
    if not np.isfinite(detected_bpm) or detected_bpm < 45.0 or detected_bpm > 240.0:
        detected_bpm = start_bpm
    bpm = round(float(hint_bpm), 2) if (hint_bpm is not None and 45.0 <= float(hint_bpm) <= 240.0) else round(detected_bpm, 2)

    beat_frames = np.asarray(beat_frames, dtype=int)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=_HOP_LENGTH) if len(beat_frames) > 0 else np.array([], dtype=np.float32)

    rms = librosa.feature.rms(S=S)[0]
    flatness = librosa.feature.spectral_flatness(S=S)[0]
    chroma = librosa.feature.chroma_stft(S=S_pow, sr=sr)

    return {
        "S": S,
        "M_db": M_db,
        "n_frames": n_frames,
        "onset_env": onset_env,
        "onset_norm": onset_norm,
        "bpm": bpm,
        "beat_frames": beat_frames,
        "beat_times": beat_times,
        "rms": rms,
        "flatness": flatness,
        "chroma": chroma,
    }


def _build_bar_starts(
    beat_times: np.ndarray,
    meter: int,
    duration_sec: float,
    bpm: float,
    *,
    min_bars: int,
    clamp_period: bool,
) -> list[float]:
    bar_starts: list[float] = [0.0]
    for i in range(0, len(beat_times), meter):
        t = float(beat_times[i])
        if t - bar_starts[-1] >= 0.35 and duration_sec - t >= 0.2:
            bar_starts.append(t)
    if len(bar_starts) < min_bars:
        bar_period = (60.0 / bpm) * meter
        if clamp_period:
            bar_period = max(1.0, min(4.0, bar_period))
        bar_starts = [0.0]
        t = bar_period
        while t < duration_sec - 0.2:
            bar_starts.append(t)
            t += bar_period
    return bar_starts


def _append_agglomerative_segments(
    segments: list[float],
    synced: np.ndarray,
    fixed_beats: np.ndarray,
    n_frames: int,
    sr: int,
    duration_sec: float,
) -> None:
    k = max(2, min(10, int(round(duration_sec / 20.0))))
    k = min(k, int(synced.shape[1]))
    if k < 2:
        return
    bound_idx = librosa.segment.agglomerative(synced, k=k)
    bound_frames = np.clip(fixed_beats[bound_idx], 0, n_frames - 1)
    bound_times = librosa.frames_to_time(bound_frames, sr=sr, hop_length=_HOP_LENGTH)
    for bt in bound_times:
        val = round3(bt)
        if val > segments[-1] + 0.5 and duration_sec - val >= 1.0:
            segments.append(val)


def analyze_highlight(
    path: str,
    target_sec: float = 18.0,
    min_sec: float = 15.0,
    max_sec: float = 20.0,
    hint_bpm: float | None = None,
    meter: int = 4,
    lyrics_cues: list[dict] | None = None,
    peak_bins: int = 64,
) -> dict:
    y, sr, duration_sec, meter = _load_audio(path, meter)
    peak_bins = max(16, min(256, int(peak_bins or 64)))

    if duration_sec <= 5.0:
        peaks = _compute_peaks(y, sr, 0.0, duration_sec, peak_bins)
        return {
            "startSec": 0.0,
            "endSec": round3(duration_sec),
            "durationSec": round3(duration_sec),
            "bpm": round(float(hint_bpm), 2) if (hint_bpm and 45.0 <= float(hint_bpm) <= 240.0) else 120.0,
            "score": 1.0,
            "peaks": peaks,
        }

    if duration_sec < 36.0:
        fixed_len = max(5.0, min(float(target_sec), float(math.floor(duration_sec * 0.5))))
    else:
        fixed_len = max(15.0, min(20.0, float(target_sec)))

    core = _extract_spectral_beats(y, sr, hint_bpm)
    S = core["S"]
    M_db = core["M_db"]
    n_frames = core["n_frames"]
    onset_norm = core["onset_norm"]
    bpm = core["bpm"]
    beat_frames = core["beat_frames"]
    beat_times = core["beat_times"]
    rms = core["rms"]
    flatness = core["flatness"]
    chroma = core["chroma"]

    p98_rms = float(np.percentile(rms, 98)) if len(rms) > 0 else 1.0
    if p98_rms <= 1e-6:
        p98_rms = 1.0
    rms_norm = np.clip(rms / p98_rms, 0.0, 1.0)
    tonality = np.clip(1.0 - flatness, 0.0, 1.0)

    contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    contrast_mean = np.mean(contrast, axis=0)
    c_lo = float(np.percentile(contrast_mean, 5)) if len(contrast_mean) > 0 else 0.0
    c_hi = float(np.percentile(contrast_mean, 95)) if len(contrast_mean) > 0 else 1.0
    contrast_norm = np.clip((contrast_mean - c_lo) / max(1e-6, c_hi - c_lo), 0.0, 1.0)

    mfcc = librosa.feature.mfcc(S=M_db, n_mfcc=13)
    bar_starts = _build_bar_starts(beat_times, meter, duration_sec, bpm, min_bars=4, clamp_period=True)

    segments: list[float] = [0.0]
    frame_recurrence = np.zeros(n_frames, dtype=np.float32)

    if len(beat_frames) >= 6:
        valid_beats = beat_frames[(beat_frames > 1) & (beat_frames < n_frames - 1)]
        if len(valid_beats) >= 6:
            fixed_beats = librosa.util.fix_frames(valid_beats, x_min=0, x_max=n_frames)
            feat = np.vstack([chroma * 1.4, mfcc * 0.7])
            mean = np.mean(feat, axis=1, keepdims=True)
            std = np.std(feat, axis=1, keepdims=True) + 1e-6
            feat_z = (feat - mean) / std
            synced = librosa.util.sync(feat_z, fixed_beats, aggregate=np.mean)
            n_beats_sync = int(synced.shape[1])

            if n_beats_sync >= 8:
                R = librosa.segment.recurrence_matrix(
                    synced,
                    mode="affinity",
                    sym=True,
                    width=max(3, meter),
                    self=False,
                )
                min_lag = max(meter * 2, int(round(12.0 * bpm / 60.0)))
                beat_rec = np.zeros(n_beats_sync, dtype=np.float32)
                diag_len = max(2, min(meter * 2, n_beats_sync // 4))
                for i in range(n_beats_sync):
                    best_off = 0.0
                    for j in range(n_beats_sync):
                        if abs(i - j) < min_lag:
                            continue
                        span = min(diag_len, n_beats_sync - i, n_beats_sync - j)
                        if span <= 0:
                            continue
                        val = float(np.mean([R[i + k, j + k] for k in range(span)]))
                        if val > best_off:
                            best_off = val
                    beat_rec[i] = best_off
                rec_max = float(np.max(beat_rec))
                if rec_max > 1e-6:
                    beat_rec = beat_rec / rec_max
                for idx in range(n_beats_sync):
                    f0 = int(fixed_beats[idx])
                    f1 = int(fixed_beats[idx + 1]) if idx + 1 < len(fixed_beats) else n_frames
                    frame_recurrence[max(0, f0):min(n_frames, f1)] = beat_rec[idx]

            _append_agglomerative_segments(segments, synced, fixed_beats, n_frames, sr, duration_sec)

    chorus_times: list[float] = []
    line_spans: list[tuple[float, float]] = []
    if isinstance(lyrics_cues, list):
        for cue in lyrics_cues:
            if not isinstance(cue, dict):
                continue
            kind = str(cue.get("kind") or "").lower()
            s_val = cue.get("start")
            e_val = cue.get("end")
            if isinstance(s_val, (int, float)) and math.isfinite(s_val):
                if kind == "chorus":
                    chorus_times.append(float(s_val))
                elif kind == "line":
                    end_f = float(e_val) if isinstance(e_val, (int, float)) and math.isfinite(e_val) else float(s_val)
                    line_spans.append((float(s_val), max(float(s_val), end_f)))

    safe_min_start = duration_sec * 0.06 if duration_sec >= 36.0 else 0.0
    safe_max_end = duration_sec * 0.94 if duration_sec >= 36.0 else duration_sec
    if safe_max_end - safe_min_start < fixed_len:
        safe_min_start = 0.0
        safe_max_end = duration_sec

    candidates: list[tuple[float, float]] = []
    for s_sec in bar_starts:
        if s_sec < safe_min_start - 0.05:
            continue
        if s_sec + fixed_len > safe_max_end + 0.05:
            continue
        e_sec = min(duration_sec, s_sec + fixed_len)
        if e_sec - s_sec >= fixed_len - 0.05:
            candidates.append((s_sec, e_sec))

    if not candidates:
        s_fallback = max(0.0, min(max(0.0, duration_sec - fixed_len), (duration_sec - fixed_len) * 0.35))
        candidates.append((s_fallback, min(duration_sec, s_fallback + fixed_len)))

    best_score = -1e9
    best_start = candidates[0][0]
    best_end = candidates[0][1]

    for s_sec, e_sec in candidates:
        f0 = max(0, min(n_frames - 1, int(librosa.time_to_frames(s_sec, sr=sr, hop_length=_HOP_LENGTH))))
        f1 = max(f0 + 1, min(n_frames, int(librosa.time_to_frames(e_sec, sr=sr, hop_length=_HOP_LENGTH))))
        f_lead = max(f0 + 1, min(f1, int(librosa.time_to_frames(min(e_sec, s_sec + 1.5), sr=sr, hop_length=_HOP_LENGTH))))
        f_prev = max(0, int(librosa.time_to_frames(max(0.0, s_sec - 3.0), sr=sr, hop_length=_HOP_LENGTH)))

        win_rms = rms_norm[f0:f1]
        mean_rms = float(np.mean(win_rms))
        lead_rms = float(np.mean(rms_norm[f0:f_lead]))
        active_ratio = float(np.mean(win_rms >= 0.25))
        energy_score = 0.65 * mean_rms + 0.35 * active_ratio
        if lead_rms < 0.20:
            energy_score -= (0.20 - lead_rms) * 1.5

        rec_score = float(np.mean(frame_recurrence[f0:f1]))
        onset_score = float(np.mean(onset_norm[f0:f1]))
        harm_score = float(np.mean(contrast_norm[f0:f1] * tonality[f0:f1]))
        engage_score = 0.50 * onset_score + 0.50 * harm_score

        seg_align = 1.0 if any(abs(seg - s_sec) <= 0.85 for seg in segments if seg > 0.5) else 0.0
        prev_rms = float(np.mean(rms_norm[f_prev:f0])) if f0 > f_prev else mean_rms
        step_up = max(0.0, min(1.0, (mean_rms - prev_rms) * 2.5))
        struct_score = 0.55 * seg_align + 0.45 * step_up

        lyric_bonus = 0.0
        if chorus_times and any(abs(ct - s_sec) <= 1.2 for ct in chorus_times):
            lyric_bonus += 0.16
        if line_spans:
            if any(abs(ls - s_sec) <= 0.6 for ls, _ in line_spans):
                lyric_bonus += 0.05
            elif any(ls + 0.12 < s_sec < le - 0.12 for ls, le in line_spans):
                lyric_bonus -= 0.07

        total = (
            0.32 * rec_score
            + 0.28 * energy_score
            + 0.20 * engage_score
            + 0.20 * struct_score
            + lyric_bonus
        )
        if total > best_score:
            best_score = total
            best_start = s_sec
            best_end = e_sec

    if line_spans:
        for ls, le in line_spans:
            if ls + 0.12 < best_start < le - 0.12 and (best_start - ls) <= 0.75 and ls >= safe_min_start:
                best_start = ls
                best_end = min(duration_sec, best_start + fixed_len)
                break

    best_start = max(0.0, min(max(0.0, round3(duration_sec - fixed_len)), round3(best_start)))
    best_end = min(round3(duration_sec), round3(best_start + fixed_len))
    peaks = _compute_peaks(y, sr, best_start, best_end, peak_bins)

    return {
        "startSec": best_start,
        "endSec": best_end,
        "durationSec": round3(best_end - best_start),
        "bpm": bpm,
        "score": round3(best_score),
        "peaks": peaks,
    }


_KEY_NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float32)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float32)
_KS_RAW = np.stack([np.roll(_KS_MAJOR, i) for i in range(12)] + [np.roll(_KS_MINOR, i) for i in range(12)])
_KS_TEMPLATES = (_KS_RAW - _KS_RAW.mean(axis=1, keepdims=True)) / (_KS_RAW.std(axis=1, keepdims=True) + 1e-8)


def estimate_key_from_chroma(chroma: np.ndarray) -> tuple[str | None, float]:
    """Krumhansl-Schmuckler key estimation reusing already-computed 12-bin chroma (<0.2 ms)."""
    if chroma is None or chroma.ndim != 2 or chroma.shape[0] != 12 or chroma.shape[1] == 0:
        return None, 0.0
    c_mean = np.mean(chroma, axis=1, dtype=np.float32)
    std = float(np.std(c_mean))
    if not np.isfinite(std) or std <= 1e-6:
        return None, 0.0
    c_z = (c_mean - float(np.mean(c_mean))) / std
    scores = (_KS_TEMPLATES @ c_z) / 12.0
    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    if not np.isfinite(best_score) or best_score < 0.45:
        return None, round3(max(0.0, best_score)) if np.isfinite(best_score) else 0.0
    note = _KEY_NOTES[best_idx % 12]
    mode = "major" if best_idx < 12 else "minor"
    return f"{note} {mode}", round3(best_score)


def analyze_file(path: str, hint_bpm: float | None = None, meter: int = 4) -> dict:
    y, sr, duration_sec, meter = _load_audio(path, meter)
    core = _extract_spectral_beats(y, sr, hint_bpm)
    S = core["S"]
    M_db = core["M_db"]
    n_frames = core["n_frames"]
    onset_env = core["onset_env"]
    onset_norm = core["onset_norm"]
    bpm = core["bpm"]
    beat_frames = core["beat_frames"]
    beat_times = core["beat_times"]
    rms = core["rms"]
    flatness = core["flatness"]
    chroma = core["chroma"]

    pulse_bpm = round(bpm / 2.0, 1) if bpm >= 155.0 else bpm

    beats = []
    for idx, (bf, bt) in enumerate(zip(beat_frames, beat_times)):
        f_idx = max(0, min(len(onset_norm) - 1, int(bf)))
        beats.append({
            "index": idx,
            "bar": idx // meter,
            "beatInBar": idx % meter,
            "t": round3(bt),
            "strength": round3(onset_norm[f_idx]),
        })

    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=_HOP_LENGTH,
        backtrack=True,
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=_HOP_LENGTH) if len(onset_frames) > 0 else np.array([], dtype=np.float32)
    hits = []
    for of, ot in zip(onset_frames, onset_times):
        f_idx = max(0, min(len(onset_norm) - 1, int(of)))
        hits.append({
            "t": round3(ot),
            "strength": round3(onset_norm[f_idx]),
        })

    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]

    bar_starts = _build_bar_starts(beat_times, meter, duration_sec, bpm, min_bars=2, clamp_period=False)
    bar_edges = bar_starts + [duration_sec]

    raw_bars = []
    for idx in range(len(bar_edges) - 1):
        s_sec = bar_edges[idx]
        e_sec = bar_edges[idx + 1]
        f0 = max(0, min(n_frames - 1, int(librosa.time_to_frames(s_sec, sr=sr, hop_length=_HOP_LENGTH))))
        f1 = max(f0 + 1, min(n_frames, int(librosa.time_to_frames(e_sec, sr=sr, hop_length=_HOP_LENGTH))))
        c_vec = np.mean(chroma[:, f0:f1], axis=1)
        c_norm = float(np.linalg.norm(c_vec))
        if c_norm > 1e-6:
            c_vec = c_vec / c_norm
        raw_bars.append({
            "index": idx,
            "startSec": round3(s_sec),
            "endSec": round3(e_sec),
            "energy": float(np.mean(rms[f0:f1])),
            "centroidHz": round(float(np.mean(centroid[f0:f1])), 1),
            "bandwidthHz": round(float(np.mean(bandwidth[f0:f1])), 1),
            "flatness": round(float(np.mean(flatness[f0:f1])), 4),
            "chroma": [round3(v) for v in c_vec],
        })

    max_e = max((b["energy"] for b in raw_bars), default=1.0)
    if max_e <= 1e-6:
        max_e = 1.0
    for b in raw_bars:
        b["energy"] = round3(min(1.0, max(0.0, b["energy"] / max_e)))

    segments: list[float] = [0.0]
    if len(beat_frames) >= 4:
        valid_beats = beat_frames[(beat_frames > 2) & (beat_frames < n_frames - 2)]
        if len(valid_beats) >= 3:
            fixed_beats = librosa.util.fix_frames(valid_beats, x_min=0, x_max=n_frames)
            mfcc = librosa.feature.mfcc(S=M_db, n_mfcc=13)
            feat = np.vstack([mfcc, chroma])
            mean = np.mean(feat, axis=1, keepdims=True)
            std = np.std(feat, axis=1, keepdims=True) + 1e-6
            feat_z = (feat - mean) / std
            synced = librosa.util.sync(feat_z, fixed_beats, aggregate=np.mean)
            _append_agglomerative_segments(segments, synced, fixed_beats, n_frames, sr, duration_sec)

    key_scale, key_confidence = estimate_key_from_chroma(chroma)

    return {
        "bpm": bpm,
        "pulseBpm": pulse_bpm,
        "meter": meter,
        "keyScale": key_scale,
        "keyConfidence": key_confidence,
        "durationSec": round3(duration_sec),
        "beats": beats,
        "bars": raw_bars,
        "hits": hits,
        "segments": segments,
    }


def _dispatch(mode: str, path: str, options: dict) -> dict:
    if mode == "highlight":
        return analyze_highlight(
            path=path,
            target_sec=float(options.get("targetSec") or 18.0),
            min_sec=float(options.get("minSec") or 15.0),
            max_sec=float(options.get("maxSec") or 20.0),
            hint_bpm=options.get("bpm"),
            meter=int(options.get("meter") or 4),
            lyrics_cues=options.get("lyricsCues"),
            peak_bins=int(options.get("peakBins") or 64),
        )
    return analyze_file(
        path=path,
        hint_bpm=options.get("bpm"),
        meter=int(options.get("meter") or 4),
    )


def _run_payload(mode: str, audio_bytes: bytes, options: dict) -> dict:
    fd, tmp_path = tempfile.mkstemp(prefix="analyze-", suffix=".wav")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(audio_bytes)
        return _dispatch(mode, tmp_path, options)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


async def _send_json(send, status: int, body: dict) -> None:
    payload = json.dumps(body).encode("utf-8")
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(payload)).encode("ascii")),
        ],
    })
    await send({"type": "http.response.body", "body": payload})


def _authorized(headers: dict[bytes, bytes]) -> bool:
    expected = (os.getenv("ACESTEP_API_KEY") or "").strip()
    if not expected:
        return True
    auth = headers.get(b"authorization", b"").decode("utf-8", errors="ignore").strip()
    if not auth.lower().startswith("bearer "):
        return False
    token = auth[7:].strip()
    return hmac.compare_digest(token, expected)


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            msg = await receive()
            if msg["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif msg["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
        return
    if scope["type"] != "http":
        return

    method = scope.get("method", "GET").upper()
    path = scope.get("path", "/")
    headers = {k.lower(): v for k, v in scope.get("headers", [])}

    if method == "GET" and path == "/health":
        await _send_json(send, 200, {"ok": True, "service": "analyze"})
        return

    if not _authorized(headers):
        await _send_json(send, 401, {"error": "Unauthorized"})
        return

    if method != "POST" or path not in ("/rhythm", "/highlight"):
        await _send_json(send, 404, {"error": "Not found"})
        return

    chunks: list[bytes] = []
    while True:
        msg = await receive()
        body = msg.get("body", b"")
        if body:
            chunks.append(body)
        if not msg.get("more_body", False):
            break
    audio_bytes = b"".join(chunks)
    if not audio_bytes:
        await _send_json(send, 400, {"error": "Empty audio body"})
        return

    options: dict = {}
    raw_opts = headers.get(b"x-analyze-options")
    if raw_opts:
        try:
            options = json.loads(base64.b64decode(raw_opts).decode("utf-8"))
            if not isinstance(options, dict):
                options = {}
        except Exception:
            await _send_json(send, 400, {"error": "Invalid x-analyze-options header"})
            return

    mode = "highlight" if path == "/highlight" else "rhythm"
    try:
        result = await asyncio.to_thread(_run_payload, mode, audio_bytes, options)
        await _send_json(send, 200, result)
    except Exception as exc:
        await _send_json(send, 500, {"error": f"{type(exc).__name__}: {exc}"})


def main() -> None:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        req_id = None
        try:
            payload = json.loads(raw)
            req_id = payload.get("id")
            mode = "highlight" if payload.get("mode") == "highlight" else "rhythm"
            result = _dispatch(mode, str(payload["path"]), payload)
            sys.stdout.write(json.dumps({"id": req_id, "ok": True, "result": result}) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({
                "id": req_id,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc(limit=3),
            }) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
