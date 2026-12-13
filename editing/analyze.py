"""Musical analysis worker supporting clean-room ONNX models, isolated ASGI HTTP, and local stdio."""
from __future__ import annotations

import asyncio
import base64
from collections import Counter
from functools import lru_cache
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import traceback
from typing import Any, Mapping, Sequence
import wave
import numpy as np
from scipy.io import wavfile
from scipy.signal import decimate, firwin, resample_poly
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

DEFAULT_MODELS_DIR = "/app/models"
SKEY_MODEL_FILENAME = "skey-clean.onnx"
BEAT_MODEL_FILENAME = "beat-live.onnx"

SKEY_SAMPLE_RATE = 22050
SKEY_HOP = 2048
SKEY_BINS_PER_OCTAVE = 36
SKEY_CQT_OCTAVES = 6
SKEY_CQT_BINS = SKEY_BINS_PER_OCTAVE * SKEY_CQT_OCTAVES
SKEY_C1_HZ = 32.70319566257483
SKEY_KEY_NAMES: tuple[str, ...] = (
    "C major", "C# major", "D major", "Eb major", "E major", "F major",
    "F# major", "G major", "Ab major", "A major", "Bb major", "B major",
    "C minor", "C# minor", "D minor", "Eb minor", "E minor", "F minor",
    "F# minor", "G minor", "Ab minor", "A minor", "Bb minor", "B minor",
)

BEAT_SAMPLE_RATE = 22050
BEAT_N_FFT = 2048
BEAT_HOP = 441
BEAT_FPS = BEAT_SAMPLE_RATE / float(BEAT_HOP)
BEAT_N_MELS = 128
BEAT_MAX_CONTEXT_FRAMES = 1500
BEAT_LABEL_SHIFT_FRAMES = 2
BEAT_METERS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 12)
_MAX_BEAT_METER = max(BEAT_METERS)
_TIME_SIGNATURE_BY_METER: dict[int, str] = {
    2: "2/4",
    3: "3/4",
    4: "4/4",
    5: "5/4",
    6: "6/8",
    7: "7/8",
    8: "8/8",
    9: "9/8",
    12: "12/8",
}

_CQT_OCTAVE_KERNEL_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
_BEAT_MEL_FB_CACHE: dict[tuple[int, int, int], np.ndarray] = {}
_MODEL_SESSION_CACHE: dict[tuple[str, str], tuple[tuple[int, int, tuple[Any, ...]], Any]] = {}


def _clamp_meter(meter: int | None) -> int:
    return max(2, min(_MAX_BEAT_METER, int(meter or 4)))


def _format_time_signature(meter: int) -> str:
    m = _clamp_meter(meter)
    return _TIME_SIGNATURE_BY_METER.get(m, f"{m}/4")


def _is_hex64(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value.lower())
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _extract_sha256_entry(sha_doc: Mapping[str, Any], filename: str) -> str | None:
    files_map = sha_doc.get("files")
    if isinstance(files_map, Mapping) and filename in files_map:
        entry = files_map[filename]
    elif filename in sha_doc:
        entry = sha_doc[filename]
    else:
        models_map = sha_doc.get("models")
        if isinstance(models_map, Mapping) and filename in models_map:
            entry = models_map[filename]
        else:
            entry = None
    if isinstance(entry, Mapping):
        cand = entry.get("sha256")
        return cand.strip().lower() if isinstance(cand, str) else None
    if isinstance(entry, str):
        return entry.strip().lower()
    return None


def _resolve_models_dir(models_dir: Path | str | None = None) -> Path:
    if models_dir is not None:
        return Path(models_dir)
    raw = (os.getenv("ANALYZE_MODELS_DIR") or DEFAULT_MODELS_DIR).strip()
    return Path(raw or DEFAULT_MODELS_DIR)


def _ort_num_threads() -> int:
    raw = (os.getenv("ORT_NUM_THREADS") or "1").strip()
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid ORT_NUM_THREADS value: {raw!r}") from exc
    return max(1, parsed)


def verify_model_sha256(
    model_path: Path | str,
    *,
    expected_sha256: str | None = None,
    env_var: str | None = None,
) -> tuple[bool, str]:
    """Verify ONNX artifact SHA-256 against configured env digest or sibling sha256.json (fail closed)."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {path}")

    actual = _sha256_file(path)
    configured = expected_sha256.strip().lower() if isinstance(expected_sha256, str) and expected_sha256.strip() else None
    if configured is None and env_var:
        raw_env = (os.getenv(env_var) or "").strip().lower()
        if raw_env:
            configured = raw_env

    if configured is not None:
        if not _is_hex64(configured):
            raise ValueError(f"Invalid configured SHA-256 digest for {path.name}")
        if not hmac.compare_digest(actual, configured):
            raise ValueError(
                f"SHA-256 mismatch for {path.name}: expected {configured[:12]}, got {actual[:12]}"
            )
        return True, actual

    sidecar = path.parent / f"{path.stem}.sha256.json"
    shared = path.parent / "sha256.json"
    manifest_path = sidecar if sidecar.is_file() else (shared if shared.is_file() else None)
    if manifest_path is None:
        return False, actual

    try:
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse SHA-256 manifest {manifest_path.name}: {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Invalid SHA-256 manifest {manifest_path.name}: expected JSON object")

    expected = _extract_sha256_entry(parsed, path.name)
    if not _is_hex64(expected):
        raise ValueError(f"SHA-256 manifest {manifest_path.name} missing valid digest for {path.name}")
    assert expected is not None
    if not hmac.compare_digest(actual, expected):
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: expected {expected[:12]}, got {actual[:12]}"
        )
    return True, actual


def _manifest_stat_signature(model_path: Path, env_var: str | None) -> tuple[Any, ...]:
    sidecar = model_path.parent / f"{model_path.stem}.sha256.json"
    shared = model_path.parent / "sha256.json"
    env_digest = (os.getenv(env_var) or "").strip().lower() if env_var else ""
    sig: list[Any] = [env_digest, _ort_num_threads()]
    for cand in (sidecar, shared):
        if cand.is_file():
            st = cand.stat()
            sig.append((cand.name, st.st_mtime_ns, st.st_size))
        else:
            sig.append((cand.name, None, None))
    return tuple(sig)


def _create_ort_session(
    model_path: Path,
    *,
    expected_sha256: str | None = None,
    env_var: str | None = None,
) -> Any:
    verify_model_sha256(model_path, expected_sha256=expected_sha256, env_var=env_var)
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = _ort_num_threads()
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def reset_model_cache() -> None:
    _MODEL_SESSION_CACHE.clear()


def _get_model_session(
    filename: str,
    *,
    models_dir: Path | str | None = None,
    env_var: str | None = None,
) -> Any | None:
    base_dir = _resolve_models_dir(models_dir)
    model_path = base_dir / filename
    cache_key = (str(base_dir.resolve()) if base_dir.exists() else str(base_dir), filename)
    if not model_path.is_file():
        _MODEL_SESSION_CACHE.pop(cache_key, None)
        return None
    st = model_path.stat()
    fingerprint = (st.st_mtime_ns, st.st_size, _manifest_stat_signature(model_path, env_var))
    cached = _MODEL_SESSION_CACHE.get(cache_key)
    if cached is not None and cached[0] == fingerprint:
        return cached[1]
    session = _create_ort_session(model_path, env_var=env_var)
    _MODEL_SESSION_CACHE[cache_key] = (fingerprint, session)
    return session


def get_model_readiness(models_dir: Path | str | None = None) -> dict[str, bool]:
    """Verify and report readiness of clean-room ONNX sessions from ANALYZE_MODELS_DIR."""
    skey_sess = _get_model_session(SKEY_MODEL_FILENAME, models_dir=models_dir, env_var="SKEY_MODEL_SHA256")
    beat_sess = _get_model_session(BEAT_MODEL_FILENAME, models_dir=models_dir, env_var="BEAT_MODEL_SHA256")
    return {
        "skey_clean": skey_sess is not None,
        "beat_this_live": beat_sess is not None,
    }


def require_model_readiness(models_dir: Path | str | None = None) -> dict[str, bool]:
    """Require BOTH clean-room ONNX sessions to be present and SHA-256 verified (fail closed)."""
    models = get_model_readiness(models_dir=models_dir)
    missing = [name for name, ready in models.items() if not ready]
    if missing:
        raise RuntimeError(f"Required ONNX models unavailable: {', '.join(missing)}")
    return models


def _require_model_session(
    filename: str,
    *,
    models_dir: Path | str | None = None,
    env_var: str | None = None,
) -> Any:
    """Load a required clean-room ONNX session or fail closed with RuntimeError."""
    try:
        session = _get_model_session(filename, models_dir=models_dir, env_var=env_var)
    except Exception as exc:
        raise RuntimeError(f"Required ONNX model '{filename}' unavailable") from exc
    if session is None:
        raise RuntimeError(f"Required ONNX model '{filename}' unavailable")
    return session


@lru_cache(maxsize=64)
def _get_polyphase_fir(max_rate: int) -> np.ndarray:
    half_len = 64 * int(max_rate)
    return firwin(2 * half_len + 1, 0.95 / float(max_rate), window=("kaiser", 12.0))


def _resample_audio_polyphase(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    src_i, dst_i = int(src_sr), int(dst_sr)
    arr = np.ascontiguousarray(audio, dtype=np.float32)
    if src_i == dst_i or arr.size == 0:
        return arr
    g = math.gcd(src_i, dst_i)
    up, down = dst_i // g, src_i // g
    max_rate = max(up, down)
    if max_rate <= 256:
        out = resample_poly(arr, up, down, window=_get_polyphase_fir(max_rate))
    else:
        out = resample_poly(arr, up, down, window=("kaiser", 12.0))
    return np.ascontiguousarray(out, dtype=np.float32)


def _get_top_octave_cqt_basis(sr: int = SKEY_SAMPLE_RATE, n_fft: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    key = (int(sr), int(n_fft))
    if key in _CQT_OCTAVE_KERNEL_CACHE:
        return _CQT_OCTAVE_KERNEL_CACHE[key]
    q = 1.0 / (2.0 ** (1.0 / float(SKEY_BINS_PER_OCTAVE)) - 1.0)
    f_c6 = SKEY_C1_HZ * (2.0 ** (SKEY_CQT_OCTAVES - 1))
    cos_rows = np.zeros((SKEY_BINS_PER_OCTAVE, n_fft), dtype=np.float32)
    sin_rows = np.zeros((SKEY_BINS_PER_OCTAVE, n_fft), dtype=np.float32)
    for b in range(SKEY_BINS_PER_OCTAVE):
        fk = f_c6 * (2.0 ** (b / float(SKEY_BINS_PER_OCTAVE)))
        nk = min(n_fft, max(16, int(math.ceil(q * float(sr) / fk))))
        start = (n_fft - nk) // 2
        n = np.arange(nk, dtype=np.float64) - 0.5 * (nk - 1)
        win = np.hanning(nk)
        win = win / max(float(np.sum(win)), 1e-8)
        phase = 2.0 * np.pi * fk * n / float(sr)
        cos_rows[b, start : start + nk] = (win * np.cos(phase)).astype(np.float32)
        sin_rows[b, start : start + nk] = (-win * np.sin(phase)).astype(np.float32)
    _CQT_OCTAVE_KERNEL_CACHE[key] = (cos_rows, sin_rows)
    return cos_rows, sin_rows


def compute_cqt216(mono: np.ndarray, sr: int = SKEY_SAMPLE_RATE) -> np.ndarray:
    """Bit-exact 6-octave 216-bin Constant-Q Transform (`[216, T]`, C1..B6, 36 bins/octave)."""
    arr = np.asarray(mono, dtype=np.float32).reshape(-1)
    if sr != SKEY_SAMPLE_RATE:
        arr = _resample_audio_polyphase(arr, sr, SKEY_SAMPLE_RATE)
    n_fft = 2048
    hop = SKEY_HOP
    min_len = n_fft * (2 ** (SKEY_CQT_OCTAVES - 1))
    if arr.size < min_len:
        arr = np.pad(arr, (0, min_len - arr.size), mode="constant")
    n_frames = max(1, (arr.size - n_fft) // hop + 1)
    cos_b, sin_b = _get_top_octave_cqt_basis(SKEY_SAMPLE_RATE, n_fft)

    cqt = np.zeros((SKEY_CQT_BINS, n_frames), dtype=np.float32)
    cur = arr.astype(np.float64, copy=False)
    cur_hop = hop
    for oct_down in range(SKEY_CQT_OCTAVES):
        oct_idx = (SKEY_CQT_OCTAVES - 1) - oct_down
        need = (n_frames - 1) * cur_hop + n_fft
        sig = np.pad(cur, (0, need - cur.size), mode="constant") if cur.size < need else cur
        frames = np.lib.stride_tricks.sliding_window_view(sig, n_fft)[::cur_hop][:n_frames].astype(np.float32)
        re = frames @ cos_b.T
        im = frames @ sin_b.T
        mag = np.sqrt(re * re + im * im + 1e-12)
        cqt[oct_idx * SKEY_BINS_PER_OCTAVE : (oct_idx + 1) * SKEY_BINS_PER_OCTAVE, :] = mag.T
        if oct_down < SKEY_CQT_OCTAVES - 1:
            cur = decimate(cur, 2, ftype="fir", zero_phase=True)
            cur_hop = max(1, cur_hop // 2)

    out = np.log1p(100.0 * cqt)
    rms = np.sqrt(np.mean(out * out, axis=0, keepdims=True)) + 1e-6
    return np.ascontiguousarray(out / rms, dtype=np.float32)


def compute_chroma36(mono: np.ndarray, sr: int = SKEY_SAMPLE_RATE) -> np.ndarray:
    """36-bin high-resolution chroma folded cleanly from the 6-octave 216-bin CQT (`[36, T]`)."""
    cqt216 = compute_cqt216(mono, sr)
    chroma = cqt216.reshape(SKEY_CQT_OCTAVES, SKEY_BINS_PER_OCTAVE, -1).mean(axis=0)
    chroma = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-6)
    return np.ascontiguousarray(chroma, dtype=np.float32)


def predict_key_onnx(y: np.ndarray, sr: int, session: Any) -> tuple[str, float]:
    """Run clean-room `skey-clean.onnx` inference and return `(keyScale, keyConfidence)`."""
    inp = session.get_inputs()[0]
    inp_shape = getattr(inp, "shape", None)
    use_chroma36 = inp.name == "chroma36" or (
        isinstance(inp_shape, (list, tuple)) and len(inp_shape) >= 2 and inp_shape[1] == SKEY_BINS_PER_OCTAVE
    )
    feat = compute_chroma36(y, sr) if use_chroma36 else compute_cqt216(y, sr)
    raw = session.run(None, {inp.name: np.ascontiguousarray(feat[None, :, :], dtype=np.float32)})
    logits = np.asarray(raw[0], dtype=np.float32).reshape(-1)
    if logits.size != len(SKEY_KEY_NAMES) or not np.all(np.isfinite(logits)):
        raise ValueError(f"Invalid skey-clean output shape {logits.shape}")
    shifted = logits - float(np.max(logits))
    exp_vals = np.exp(shifted)
    probs = exp_vals / float(np.sum(exp_vals))
    best_idx = int(np.argmax(probs))
    return SKEY_KEY_NAMES[best_idx], round3(float(probs[best_idx]))


def build_beat_mel_filterbank(
    sr: int = BEAT_SAMPLE_RATE,
    n_fft: int = BEAT_N_FFT,
    n_mels: int = BEAT_N_MELS,
    f_min: float = 30.0,
    f_max: float = 11000.0,
) -> np.ndarray:
    """Bit-exact Slaney area-normalized 128-bin mel filterbank at `n_fft=2048`."""
    key = (int(sr), int(n_fft), int(n_mels))
    if key in _BEAT_MEL_FB_CACHE:
        return _BEAT_MEL_FB_CACHE[key]
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    hi_hz = min(float(f_max), float(sr) * 0.5)
    lo_mel = 2595.0 * np.log10(1.0 + max(0.0, float(f_min)) / 700.0)
    hi_mel = 2595.0 * np.log10(1.0 + hi_hz / 700.0)
    mel_pts = np.linspace(lo_mel, hi_mel, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for m in range(n_mels):
        lo, c, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - lo) / max(c - lo, 1e-6)
        dn = (hi - freqs) / max(hi - c, 1e-6)
        w = np.maximum(0.0, np.minimum(up, dn))
        if float(w.sum()) <= 0.0:
            nearest = int(np.argmin(np.abs(freqs - c)))
            w[nearest] = 1.0
        w = w * (2.0 / max(hi - lo, 1e-6))
        fb[m] = w.astype(np.float32)
    _BEAT_MEL_FB_CACHE[key] = fb
    return fb


def compute_beat_log_mel(mono: np.ndarray, sr: int = BEAT_SAMPLE_RATE) -> np.ndarray:
    """Bit-exact centered Slaney 128-mel spectrogram at 50 Hz (`n_fft=2048, hop=441 @ 22.05 kHz`)."""
    arr = np.asarray(mono, dtype=np.float32).reshape(-1)
    if sr != BEAT_SAMPLE_RATE:
        arr = _resample_audio_polyphase(arr, sr, BEAT_SAMPLE_RATE)
    half_win = BEAT_N_FFT // 2
    padded = np.pad(arr, (half_win, half_win), mode="constant")
    win = np.hanning(BEAT_N_FFT).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(padded, BEAT_N_FFT)[::BEAT_HOP] * win
    mag2 = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).astype(np.float32)
    fb = build_beat_mel_filterbank(BEAT_SAMPLE_RATE, BEAT_N_FFT, BEAT_N_MELS)
    mel = mag2 @ fb.T
    return np.log1p(1000.0 * np.maximum(mel, 0.0)).astype(np.float32)


def _causal_overlap_add_chunks(
    mel: np.ndarray,
    run_chunk: Any,
    *,
    window_frames: int = BEAT_MAX_CONTEXT_FRAMES,
    hop_frames: int | None = None,
) -> np.ndarray:
    """Bounded 30 s causal sliding-window overlap-add over `[T, 128]` -> `[T, 2]`."""
    mel_np = np.asarray(mel, dtype=np.float32)
    total_frames = int(mel_np.shape[0])
    win = max(16, int(window_frames))
    hop = max(1, min(win - 1, (win // 2) if hop_frames is None else int(hop_frames)))
    if total_frames <= win:
        return np.asarray(run_chunk(mel_np), dtype=np.float32)

    starts: list[int] = []
    pos = 0
    while pos + win < total_frames:
        starts.append(pos)
        pos += hop
    tail_start = max(0, total_frames - win)
    if not starts or starts[-1] != tail_start:
        starts.append(tail_start)

    out = np.zeros((total_frames, 2), dtype=np.float32)
    max_fade = max(1, (win - hop) // 2)
    prev_end = 0
    for s0 in starts:
        e0 = min(total_frames, s0 + win)
        chunk_out = np.asarray(run_chunk(mel_np[s0:e0]), dtype=np.float32)
        if prev_end == 0:
            out[s0:e0] = chunk_out
            prev_end = e0
            continue
        ov = prev_end - s0
        if ov > 0:
            cf = max(1, min(ov // 2, max_fade)) if ov >= 2 else 1
            alpha = (0.5 * (1.0 - np.cos(np.pi * (np.arange(cf, dtype=np.float32) + 0.5) / float(cf))))[:, None]
            fade_dst_start = prev_end - cf
            fade_src_start = ov - cf
            out[fade_dst_start:prev_end] = (
                (1.0 - alpha) * out[fade_dst_start:prev_end] + alpha * chunk_out[fade_src_start:ov]
            )
        if e0 > prev_end:
            out[prev_end:e0] = chunk_out[ov:]
        prev_end = e0
    return out


def _extract_beat_downbeat_logits(session: Any, outputs: Sequence[Any]) -> np.ndarray:
    """Normalize single `[1, T, 2]` or dual `(beat_logits, downbeat_logits)` ONNX outputs into `[T, 2]`."""
    if len(outputs) == 1:
        arr = np.asarray(outputs[0], dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[2] == 2:
            return arr[0]
        if arr.ndim == 2 and arr.shape[1] == 2:
            return arr
        raise ValueError(f"Unexpected beat-live single output shape {arr.shape}")
    if len(outputs) >= 2:
        names = [meta.name for meta in session.get_outputs()]
        by_name = {name: np.asarray(val, dtype=np.float32) for name, val in zip(names, outputs)}
        beat_arr = by_name.get("beat_logits", np.asarray(outputs[0], dtype=np.float32)).reshape(-1)
        db_arr = by_name.get("downbeat_logits", np.asarray(outputs[1], dtype=np.float32)).reshape(-1)
        if beat_arr.size != db_arr.size:
            raise ValueError(f"Mismatched beat/downbeat output lengths: {beat_arr.size} vs {db_arr.size}")
        return np.stack([beat_arr, db_arr], axis=-1).astype(np.float32, copy=False)
    raise ValueError("beat-live ONNX session produced no outputs")


def infer_beat_onnx_chunked(
    session: Any,
    mel: np.ndarray,
    *,
    window_frames: int = BEAT_MAX_CONTEXT_FRAMES,
    hop_frames: int | None = None,
) -> np.ndarray:
    """Run bounded 30 s causal overlap-add ONNXRuntime inference returning framewise probabilities `[T, 2]`."""
    input_name = session.get_inputs()[0].name

    def _run(chunk_mel: np.ndarray) -> np.ndarray:
        raw = session.run(None, {input_name: np.ascontiguousarray(chunk_mel[None, :, :], dtype=np.float32)})
        logits = _extract_beat_downbeat_logits(session, raw)
        return (1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))).astype(np.float32, copy=False)

    return _causal_overlap_add_chunks(mel, _run, window_frames=window_frames, hop_frames=hop_frames)


def _decode_peak_centers(
    probs: np.ndarray,
    *,
    fps: float = BEAT_FPS,
    threshold: float = 0.50,
    min_gap_sec: float = 0.20,
    nms_radius_frames: int = 3,
) -> list[tuple[float, float]]:
    """True `±nms_radius_frames` local-maximum peak picker with plateau centering and score-ordered NMS."""
    p = np.asarray(probs, dtype=np.float32).reshape(-1)
    n = int(p.size)
    if n == 0:
        return []
    r = max(1, int(nms_radius_frames))
    padded = np.pad(p, (r, r), mode="constant", constant_values=-np.inf)
    win_max = np.lib.stride_tricks.sliding_window_view(padded, 2 * r + 1).max(axis=1)
    is_peak = (p >= float(threshold)) & (p >= win_max)
    peak_indices = np.flatnonzero(is_peak)
    if peak_indices.size == 0:
        return []

    candidates: list[tuple[float, float]] = []
    run_start = int(peak_indices[0])
    run_prev = run_start
    for raw_idx in peak_indices[1:]:
        idx = int(raw_idx)
        if idx == run_prev + 1:
            run_prev = idx
        else:
            candidates.append((0.5 * float(run_start + run_prev), float(p[run_start])))
            run_start = idx
            run_prev = idx
    candidates.append((0.5 * float(run_start + run_prev), float(p[run_start])))

    min_gap = float(max(1, int(round(float(min_gap_sec) * float(fps)))))
    accepted: list[tuple[float, float]] = []
    for center, prob in sorted(candidates, key=lambda item: (-item[1], item[0])):
        if all(abs(center - prev_c) >= min_gap for prev_c, _ in accepted):
            accepted.append((center, prob))
    accepted.sort(key=lambda item: item[0])
    return accepted


def _build_bar_phase_hmm(
    meters: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact row-stochastic `(log_init, log_trans, is_downbeat_state, state_meters)` for meter-phase Viterbi."""
    clean_meters = tuple(dict.fromkeys(int(m) for m in meters if int(m) >= 2))
    if not clean_meters:
        raise ValueError("meters must contain at least one integer >= 2")
    state_meta: list[tuple[int, int]] = []
    meter_to_start: dict[int, int] = {}
    for m in clean_meters:
        meter_to_start[m] = len(state_meta)
        for pos in range(m):
            state_meta.append((m, pos))
    n_states = len(state_meta)
    is_db = np.asarray([pos == 0 for _m, pos in state_meta], dtype=bool)
    state_meters = np.asarray([m for m, _pos in state_meta], dtype=np.int32)

    p_per_meter = 1.0 / float(len(clean_meters))
    init_p = np.zeros(n_states, dtype=np.float64)
    for s_idx, (m, _pos) in enumerate(state_meta):
        init_p[s_idx] = p_per_meter / float(m)

    trans = np.zeros((n_states, n_states), dtype=np.float64)
    p_slip = 0.003
    p_switch = 0.015
    for s_idx, (m, pos) in enumerate(state_meta):
        base = meter_to_start[m]
        nxt = base + ((pos + 1) % m)
        used = 0.0
        if pos > 0:
            trans[s_idx, s_idx] += p_slip
            used += p_slip
        skip_pos = (pos + 2) % m
        skip_dst = base + skip_pos
        if not (pos == 0 and skip_pos == 0) and skip_dst != nxt and skip_dst != s_idx:
            trans[s_idx, skip_dst] += p_slip
            used += p_slip
        if pos == m - 1:
            for m2 in clean_meters:
                if m2 != m:
                    trans[s_idx, meter_to_start[m2]] += p_switch
                    used += p_switch
        trans[s_idx, nxt] += max(1e-6, 1.0 - used)

    neg_inf = -1e9
    log_init = np.where(init_p > 0.0, np.log(np.maximum(init_p, 1e-30)), neg_inf)
    log_trans = np.where(trans > 0.0, np.log(np.maximum(trans, 1e-30)), neg_inf)
    return log_init, log_trans, is_db, state_meters


def decode_beats_and_downbeats(
    beat_probs: np.ndarray,
    downbeat_probs: np.ndarray,
    *,
    fps: float = BEAT_FPS,
    beat_threshold: float = 0.50,
    downbeat_threshold: float = 0.35,
    min_beat_gap_sec: float = 0.20,
    nms_radius_frames: int = 3,
    beat_lock_radius_frames: int = 1,
    label_shift_frames: int = BEAT_LABEL_SHIFT_FRAMES,
    meters: Sequence[int] = BEAT_METERS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int | None]:
    """Decode calibrated beats via `±3`-frame local-max NMS and lock downbeats via meter-phase Viterbi DP."""
    bp = np.asarray(beat_probs, dtype=np.float32).reshape(-1)
    dp_arr = np.asarray(downbeat_probs, dtype=np.float32).reshape(-1)
    peaks = _decode_peak_centers(
        bp,
        fps=fps,
        threshold=beat_threshold,
        min_gap_sec=min_beat_gap_sec,
        nms_radius_frames=nms_radius_frames,
    )
    if not peaks:
        empty_f = np.zeros((0,), dtype=np.float64)
        return empty_f, empty_f, empty_f, np.zeros((0,), dtype=bool), None

    shift = float(int(label_shift_frames))
    inv_fps = 1.0 / float(fps)
    beat_times = np.asarray([max(0.0, (center - shift) * inv_fps) for center, _ in peaks], dtype=np.float64)
    beat_strengths = np.asarray([max(0.0, min(1.0, prob)) for _, prob in peaks], dtype=np.float64)
    n_db = int(dp_arr.size)
    if n_db == 0:
        return beat_times, np.zeros((0,), dtype=np.float64), beat_strengths, np.zeros((len(peaks),), dtype=bool), None

    lock_r = max(0, int(beat_lock_radius_frames))
    sync_probs = np.empty(len(peaks), dtype=np.float64)
    for idx, (center, _) in enumerate(peaks):
        lo = max(0, int(math.floor(center)) - lock_r)
        hi = min(n_db - 1, int(math.ceil(center)) + lock_r)
        sync_probs[idx] = float(np.max(dp_arr[lo : hi + 1])) if lo <= hi else 0.0

    if float(np.max(sync_probs)) < 0.05:
        return beat_times, np.zeros((0,), dtype=np.float64), beat_strengths, np.zeros((len(peaks),), dtype=bool), None

    eps = 1e-6
    p_clamped = np.clip(sync_probs, eps, 1.0 - eps)
    thr_clamped = min(1.0 - eps, max(eps, float(downbeat_threshold)))
    if abs(thr_clamped - 0.5) > 1e-9:
        z = np.log(p_clamped / (1.0 - p_clamped)) - math.log(thr_clamped / (1.0 - thr_clamped))
        p_eff = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    else:
        p_eff = p_clamped
    log_p = np.log(np.clip(p_eff, eps, 1.0 - eps))
    log_1mp = np.log(np.clip(1.0 - p_eff, eps, 1.0 - eps))

    log_init, log_trans, is_db, state_meters = _build_bar_phase_hmm(meters)
    n_beats = len(peaks)
    n_states = int(log_init.size)
    dp_table = np.empty((n_beats, n_states), dtype=np.float64)
    backptr = np.zeros((n_beats, n_states), dtype=np.int32)

    dp_table[0] = log_init + np.where(is_db, log_p[0], log_1mp[0])
    state_arange = np.arange(n_states)
    for k in range(1, n_beats):
        scores = dp_table[k - 1][:, None] + log_trans
        best_prev = np.argmax(scores, axis=0)
        dp_table[k] = scores[best_prev, state_arange] + np.where(is_db, log_p[k], log_1mp[k])
        backptr[k] = best_prev

    states = np.empty(n_beats, dtype=np.int32)
    states[n_beats - 1] = int(np.argmax(dp_table[n_beats - 1]))
    for k in range(n_beats - 2, -1, -1):
        states[k] = backptr[k + 1, states[k + 1]]

    is_downbeat_beat = is_db[states]
    downbeat_times = beat_times[is_downbeat_beat]
    active_meters = [int(state_meters[s]) for s in states if int(state_meters[s]) > 0]
    inferred_meter = Counter(active_meters).most_common(1)[0][0] if active_meters else None
    return beat_times, downbeat_times, beat_strengths, is_downbeat_beat, inferred_meter


def predict_beats_onnx(
    y: np.ndarray,
    sr: int,
    session: Any,
    *,
    hint_bpm: float | None = None,
    meter: int = 4,
    window_frames: int = BEAT_MAX_CONTEXT_FRAMES,
) -> dict[str, Any]:
    """Run clean-room `beat-live.onnx` chunked inference and decode beats, downbeats, BPM, and meter."""
    mel = compute_beat_log_mel(y, sr)
    probs = infer_beat_onnx_chunked(session, mel, window_frames=window_frames)
    beat_times, downbeat_times, beat_strengths, is_downbeat_beat, inferred_meter = decode_beats_and_downbeats(
        probs[:, 0],
        probs[:, 1],
    )
    start_bpm = float(hint_bpm) if (hint_bpm is not None and 45.0 <= float(hint_bpm) <= 240.0) else 120.0
    detected_bpm = start_bpm
    if beat_times.size >= 2:
        diffs = np.diff(beat_times)
        valid_diffs = diffs[(diffs > 0.20) & (diffs < 1.50)]
        if valid_diffs.size > 0:
            med_ibi = float(np.median(valid_diffs))
            cand_bpm = 60.0 / med_ibi
            if np.isfinite(cand_bpm) and 45.0 <= cand_bpm <= 240.0:
                detected_bpm = cand_bpm
    bpm = round(float(hint_bpm), 2) if (hint_bpm is not None and 45.0 <= float(hint_bpm) <= 240.0) else round(detected_bpm, 2)
    resolved_meter = (
        _clamp_meter(inferred_meter)
        if (inferred_meter is not None and downbeat_times.size >= 2)
        else _clamp_meter(meter)
    )
    return {
        "beat_times": beat_times.astype(np.float32, copy=False),
        "downbeat_times": downbeat_times.astype(np.float32, copy=False),
        "beat_strengths": beat_strengths.astype(np.float32, copy=False),
        "is_downbeat": is_downbeat_beat,
        "bpm": bpm,
        "meter": resolved_meter,
        "time_signature": _format_time_signature(resolved_meter),
    }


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


def _decode_pcm_frames(raw_frames: bytes, channels: int, sampwidth: int) -> np.ndarray:
    frame_bytes = channels * sampwidth
    usable = (len(raw_frames) // frame_bytes) * frame_bytes
    if usable <= 0:
        raise ValueError("Empty audio buffer")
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
        padded[:, :, 1:4] = raw
        pcm32 = padded.view("<i4").reshape(-1, channels) >> 8
        return (pcm32.astype(np.float32) / 8388608.0).astype(np.float32, copy=False)
    if sampwidth == 4:
        raw = np.frombuffer(view, dtype="<i4").reshape(-1, channels)
        return (raw.astype(np.float32) / 2147483648.0).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported WAV sample width: {sampwidth}")


def _read_wav_mono(path: str) -> tuple[np.ndarray, int]:
    try:
        with wave.open(path, "rb") as wf:
            sr = int(wf.getframerate())
            channels = int(wf.getnchannels())
            sampwidth = int(wf.getsampwidth())
            total_frames = int(wf.getnframes())
            if sr <= 0 or channels <= 0 or total_frames <= 0:
                raise ValueError("Empty audio buffer")
            raw_frames = wf.readframes(total_frames)
        audio = _decode_pcm_frames(raw_frames, channels, sampwidth)
        return audio.mean(axis=1, dtype=np.float32), sr
    except wave.Error:
        pass
    except EOFError as exc:
        raise ValueError("Truncated or corrupt WAV audio") from exc

    sr_raw, data = wavfile.read(path)
    sr = int(sr_raw)
    if sr <= 0 or data.size == 0:
        raise ValueError("Empty audio buffer")
    if data.ndim == 1:
        data = data[:, None]
    elif data.ndim != 2 or data.shape[1] <= 0:
        raise ValueError("Unsupported WAV channel layout")
    if data.dtype == np.uint8:
        audio = (data.astype(np.float32) - 128.0) / 128.0
    elif data.dtype == np.int16:
        audio = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        audio = data.astype(np.float32) / 2147483648.0
    elif np.issubdtype(data.dtype, np.floating):
        audio = data.astype(np.float32, copy=False)
    else:
        raise ValueError(f"Unsupported WAV dtype: {data.dtype}")
    return audio.mean(axis=1, dtype=np.float32), sr


def _load_audio(path: str, meter: int) -> tuple[np.ndarray, int, float, int]:
    mono, sr = _read_wav_mono(path)
    if sr == _SR_TARGET:
        y = np.ascontiguousarray(mono, dtype=np.float32)
    else:
        divisor = math.gcd(_SR_TARGET, sr)
        y = np.ascontiguousarray(resample_poly(mono, _SR_TARGET // divisor, sr // divisor), dtype=np.float32)
    if y.size == 0 or not np.all(np.isfinite(y)):
        raise ValueError("Empty audio buffer")
    duration_sec = float(len(y) / _SR_TARGET)
    if duration_sec <= 0.0:
        raise ValueError("Empty audio buffer")
    return y, _SR_TARGET, duration_sec, _clamp_meter(meter)


def _extract_features(
    y: np.ndarray,
    sr: int,
    hint_bpm: float | None,
    meter: int,
    beat_session: Any,
) -> dict:
    """Extract clean-room ONNX beats/downbeats plus Librosa structural spectral features (no beat fallback)."""
    if beat_session is None:
        raise RuntimeError(f"Required ONNX model '{BEAT_MODEL_FILENAME}' unavailable")

    S = np.abs(librosa.stft(y, n_fft=_N_FFT, hop_length=_HOP_LENGTH)).astype(np.float32)
    S_pow = S ** 2
    M_db = librosa.power_to_db(librosa.feature.melspectrogram(S=S_pow, sr=sr), ref=np.max)
    n_frames = int(S.shape[1])

    onset_env = librosa.onset.onset_strength(S=M_db, sr=sr, hop_length=_HOP_LENGTH)
    p98_onset = float(np.percentile(onset_env, 98)) if len(onset_env) > 0 else 1.0
    if p98_onset <= 1e-6:
        p98_onset = 1.0
    onset_norm = np.clip(onset_env / p98_onset, 0.0, 1.0)

    resolved_meter = _clamp_meter(meter)
    neural = predict_beats_onnx(y, sr, beat_session, hint_bpm=hint_bpm, meter=resolved_meter)
    bpm = neural["bpm"]
    resolved_meter = neural["meter"]
    beat_times = neural["beat_times"]
    downbeat_times = neural["downbeat_times"]
    is_downbeat = neural["is_downbeat"]
    beat_strengths = neural["beat_strengths"]
    if len(beat_times) > 0:
        raw_frames = librosa.time_to_frames(beat_times, sr=sr, hop_length=_HOP_LENGTH)
        beat_frames = np.clip(np.asarray(raw_frames, dtype=int), 0, max(0, n_frames - 1))
    else:
        beat_frames = np.array([], dtype=int)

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
        "meter": resolved_meter,
        "beat_frames": beat_frames,
        "beat_times": beat_times,
        "downbeat_times": downbeat_times,
        "is_downbeat": is_downbeat,
        "beat_strengths": beat_strengths,
        "rms": rms,
        "flatness": flatness,
        "chroma": chroma,
    }


def _extract_spectral_beats(
    y: np.ndarray,
    sr: int,
    hint_bpm: float | None,
    meter: int = 4,
    *,
    beat_session: Any | None = None,
) -> dict:
    S = np.abs(librosa.stft(y, n_fft=_N_FFT, hop_length=_HOP_LENGTH)).astype(np.float32)
    S_pow = S ** 2
    M_db = librosa.power_to_db(librosa.feature.melspectrogram(S=S_pow, sr=sr), ref=np.max)
    n_frames = int(S.shape[1])

    onset_env = librosa.onset.onset_strength(S=M_db, sr=sr, hop_length=_HOP_LENGTH)
    p98_onset = float(np.percentile(onset_env, 98)) if len(onset_env) > 0 else 1.0
    if p98_onset <= 1e-6:
        p98_onset = 1.0
    onset_norm = np.clip(onset_env / p98_onset, 0.0, 1.0)

    resolved_meter = max(2, min(7, int(meter or 4)))
    downbeat_times: np.ndarray | None = None
    is_downbeat: np.ndarray | None = None
    beat_strengths: np.ndarray | None = None

    if beat_session is not None:
        neural = predict_beats_onnx(y, sr, beat_session, hint_bpm=hint_bpm, meter=resolved_meter)
        bpm = neural["bpm"]
        resolved_meter = neural["meter"]
        beat_times = neural["beat_times"]
        downbeat_times = neural["downbeat_times"]
        is_downbeat = neural["is_downbeat"]
        beat_strengths = neural["beat_strengths"]
        if len(beat_times) > 0:
            raw_frames = librosa.time_to_frames(beat_times, sr=sr, hop_length=_HOP_LENGTH)
            beat_frames = np.clip(np.asarray(raw_frames, dtype=int), 0, max(0, n_frames - 1))
        else:
            beat_frames = np.array([], dtype=int)
    else:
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
        "meter": resolved_meter,
        "beat_frames": beat_frames,
        "beat_times": beat_times,
        "downbeat_times": downbeat_times,
        "is_downbeat": is_downbeat,
        "beat_strengths": beat_strengths,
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
    downbeat_times: np.ndarray | None = None,
) -> list[float]:
    bar_starts: list[float] = [0.0]
    if downbeat_times is not None and len(downbeat_times) > 0:
        for t_raw in downbeat_times:
            t = float(t_raw)
            if t - bar_starts[-1] >= 0.35 and duration_sec - t >= 0.2:
                bar_starts.append(t)
    else:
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

    beat_sess = _get_model_session(BEAT_MODEL_FILENAME, env_var="BEAT_MODEL_SHA256")
    core = _extract_spectral_beats(y, sr, hint_bpm, meter=meter, beat_session=beat_sess)
    S = core["S"]
    M_db = core["M_db"]
    n_frames = core["n_frames"]
    onset_norm = core["onset_norm"]
    bpm = core["bpm"]
    meter = core["meter"]
    beat_frames = core["beat_frames"]
    beat_times = core["beat_times"]
    downbeat_times = core["downbeat_times"]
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
    bar_starts = _build_bar_starts(
        beat_times,
        meter,
        duration_sec,
        bpm,
        min_bars=4,
        clamp_period=True,
        downbeat_times=downbeat_times,
    )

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
    beat_sess = _get_model_session(BEAT_MODEL_FILENAME, env_var="BEAT_MODEL_SHA256")
    skey_sess = _get_model_session(SKEY_MODEL_FILENAME, env_var="SKEY_MODEL_SHA256")
    core = _extract_spectral_beats(y, sr, hint_bpm, meter=meter, beat_session=beat_sess)
    S = core["S"]
    M_db = core["M_db"]
    n_frames = core["n_frames"]
    onset_env = core["onset_env"]
    onset_norm = core["onset_norm"]
    bpm = core["bpm"]
    meter = core["meter"]
    beat_frames = core["beat_frames"]
    beat_times = core["beat_times"]
    downbeat_times = core["downbeat_times"]
    is_downbeat = core["is_downbeat"]
    beat_strengths = core["beat_strengths"]
    rms = core["rms"]
    flatness = core["flatness"]
    chroma = core["chroma"]

    pulse_bpm = round(bpm / 2.0, 1) if bpm >= 155.0 else bpm

    beats = []
    if is_downbeat is not None and beat_strengths is not None and len(is_downbeat) == len(beat_times):
        has_db = bool(np.any(is_downbeat))
        bar_idx = -1 if (has_db and bool(is_downbeat[0])) else 0
        beat_in_bar = 0
        for idx, (bt, strength, is_db_flag) in enumerate(zip(beat_times, beat_strengths, is_downbeat)):
            if bool(is_db_flag):
                bar_idx += 1
                beat_in_bar = 0
            beats.append({
                "index": idx,
                "bar": bar_idx,
                "beatInBar": beat_in_bar,
                "t": round3(bt),
                "strength": round3(strength),
            })
            beat_in_bar += 1
    else:
        for idx, (bf, bt) in enumerate(zip(beat_frames, beat_times)):
            f_idx = max(0, min(len(onset_norm) - 1, int(bf)))
            beats.append({
                "index": idx,
                "bar": idx // meter,
                "beatInBar": idx % meter,
                "t": round3(bt),
                "strength": round3(onset_norm[f_idx]),
            })

    downbeats = (
        [round3(t) for t in downbeat_times]
        if downbeat_times is not None
        else [b["t"] for b in beats if b["beatInBar"] == 0]
    )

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

    bar_starts = _build_bar_starts(
        beat_times,
        meter,
        duration_sec,
        bpm,
        min_bars=2,
        clamp_period=False,
        downbeat_times=downbeat_times,
    )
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

    if skey_sess is not None:
        key_scale, key_confidence = predict_key_onnx(y, sr, skey_sess)
    else:
        key_scale, key_confidence = estimate_key_from_chroma(chroma)

    return {
        "bpm": bpm,
        "pulseBpm": pulse_bpm,
        "meter": meter,
        "timeSignature": _format_time_signature(meter),
        "keyScale": key_scale,
        "keyConfidence": key_confidence,
        "durationSec": round3(duration_sec),
        "beats": beats,
        "downbeats": downbeats,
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


MAX_ANALYZE_BYTES = 64 * 1024 * 1024


def _check_auth(headers: dict[bytes, bytes]) -> tuple[bool, int, str]:
    expected = (os.getenv("ACESTEP_API_KEY") or "").strip()
    if not expected:
        return False, 503, "Analysis service authentication key is not configured"
    auth = headers.get(b"authorization", b"").decode("utf-8", errors="ignore").strip()
    if not auth.lower().startswith("bearer "):
        return False, 401, "Unauthorized"
    token = auth[7:].strip()
    if not hmac.compare_digest(token, expected):
        return False, 401, "Unauthorized"
    return True, 200, ""


def _authorized(headers: dict[bytes, bytes]) -> bool:
    ok, _, _ = _check_auth(headers)
    return ok


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            msg = await receive()
            if msg["type"] == "lifespan.startup":
                try:
                    get_model_readiness()
                except Exception as exc:
                    await send({"type": "lifespan.startup.failed", "message": f"{type(exc).__name__}: {exc}"})
                    return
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
        try:
            models = get_model_readiness()
        except Exception as exc:
            await _send_json(
                send,
                503,
                {
                    "ok": False,
                    "status": "error",
                    "service": "analyze",
                    "error": f"{type(exc).__name__}: {exc}",
                    "models": {"skey_clean": False, "beat_this_live": False},
                },
            )
            return
        await _send_json(
            send,
            200,
            {
                "ok": True,
                "status": "ok",
                "service": "analyze",
                "models": models,
            },
        )
        return

    authed, auth_status, auth_error = _check_auth(headers)
    if not authed:
        await _send_json(send, auth_status, {"error": auth_error})
        return

    if method != "POST" or path not in ("/rhythm", "/highlight"):
        await _send_json(send, 404, {"error": "Not found"})
        return

    raw_length = headers.get(b"content-length")
    if raw_length is not None:
        try:
            declared = int(raw_length.decode("ascii").strip())
        except ValueError:
            await _send_json(send, 400, {"error": "Invalid content-length header"})
            return
        if declared > MAX_ANALYZE_BYTES:
            await _send_json(send, 413, {"error": "Audio payload exceeds maximum allowed size"})
            return

    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        msg = await receive()
        body = msg.get("body", b"")
        if body:
            total_bytes += len(body)
            if total_bytes > MAX_ANALYZE_BYTES:
                await _send_json(send, 413, {"error": "Audio payload exceeds maximum allowed size"})
                return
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
