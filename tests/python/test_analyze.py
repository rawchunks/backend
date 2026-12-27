"""CPU-runnable characterization tests for backend/editing/analyze.py.

Uses in-memory synthetic WAV audio (zero network calls, zero disk fixtures) and
stdlib unittest.TestCase so tests execute under both:
- `backend/.venv/bin/python -m unittest -v tests/python/test_analyze.py`
  (runs all tests including real librosa 1.0.1 + numpy DSP pipelines), and
- `backend/tests/.venv/bin/python -m pytest -v tests/python/test_analyze.py`
  (runs ASGI/auth/lifespan/round3/stdio tests and skips librosa DSP tests cleanly
  when numpy/librosa are absent from the test venv).
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
    from scipy import signal as _scipy_signal  # noqa: F401

    HAS_NUMPY_SCIPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY_SCIPY = False

try:
    import librosa  # noqa: F401

    HAS_LIBROSA = HAS_NUMPY_SCIPY
except ImportError:
    HAS_LIBROSA = False

try:
    import onnxruntime  # noqa: F401

    HAS_ONNX_RUNTIME = True
except ImportError:
    HAS_ONNX_RUNTIME = False

ANALYZE_PATH = Path(__file__).resolve().parents[2] / "editing" / "analyze.py"
EDITING_DOCKERFILE_PATH = Path(__file__).resolve().parents[2] / "editing" / "Dockerfile"
ANALYZE_K8S_PATH = Path(__file__).resolve().parents[2] / "k8s" / "analyze.yaml"


class _DummyArray:
    def __sub__(self, _other):
        return self

    def __truediv__(self, _other):
        return self

    def __add__(self, _other):
        return self

    def mean(self, **_kwargs):
        return self

    def std(self, **_kwargs):
        return self


def _load_analyze():
    if HAS_LIBROSA:
        spec = importlib.util.spec_from_file_location("tested_editing_analyze", ANALYZE_PATH)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module

    if HAS_NUMPY_SCIPY:
        prev_librosa = sys.modules.get("librosa")
        sys.modules["librosa"] = types.ModuleType("librosa")
        try:
            spec = importlib.util.spec_from_file_location("tested_editing_analyze_onnx", ANALYZE_PATH)
            module = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(module)
            return module
        finally:
            if prev_librosa is None:
                sys.modules.pop("librosa", None)
            else:
                sys.modules["librosa"] = prev_librosa

    fake_np = types.ModuleType("numpy")
    fake_np.float32 = float
    fake_np.ndarray = object
    fake_np.array = lambda *_a, **_kw: _DummyArray()
    fake_np.roll = lambda arr, *_a, **_kw: arr
    fake_np.stack = lambda *_a, **_kw: _DummyArray()
    fake_librosa = types.ModuleType("librosa")
    fake_scipy = types.ModuleType("scipy")
    fake_scipy_io = types.ModuleType("scipy.io")
    fake_scipy_io.wavfile = types.SimpleNamespace(read=lambda *_a, **_kw: (22050, _DummyArray()))
    fake_scipy_signal = types.ModuleType("scipy.signal")
    fake_scipy_signal.resample_poly = lambda arr, *_a, **_kw: arr
    fake_scipy_signal.decimate = lambda arr, *_a, **_kw: arr
    fake_scipy_signal.firwin = lambda *_a, **_kw: _DummyArray()
    fake_scipy.io = fake_scipy_io
    fake_scipy.signal = fake_scipy_signal

    prev_mods = {
        name: sys.modules.get(name)
        for name in ("numpy", "librosa", "scipy", "scipy.io", "scipy.signal")
    }
    sys.modules["numpy"] = fake_np
    sys.modules["librosa"] = fake_librosa
    sys.modules["scipy"] = fake_scipy
    sys.modules["scipy.io"] = fake_scipy_io
    sys.modules["scipy.signal"] = fake_scipy_signal
    try:
        spec = importlib.util.spec_from_file_location("tested_editing_analyze_stub", ANALYZE_PATH)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module
    finally:
        for name, prev in prev_mods.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


analyze = _load_analyze()


def _pcm16_wav_bytes(samples, sr: int = 22050) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _synthesize_musical_track(
    duration_sec: float,
    bpm: float = 120.0,
    sr: int = 22050,
    chord_freqs: tuple[float, ...] = (261.63, 329.63, 392.00, 523.25),  # C major
    loud_window: tuple[float, float] | None = None,
):
    """Synthesize a deterministic rhythmic + harmonic track with clear beat onsets."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)

    harmonic = np.zeros(n, dtype=np.float32)
    for idx, freq in enumerate(chord_freqs):
        amp = 0.22 / (idx + 1)
        harmonic += amp * np.sin(2.0 * np.pi * freq * t, dtype=np.float32)

    env = np.full(n, 0.35, dtype=np.float32)
    if loud_window is not None:
        s0 = max(0, min(n, int(round(loud_window[0] * sr))))
        s1 = max(s0, min(n, int(round(loud_window[1] * sr))))
        env[s0:s1] = 1.0
    else:
        env[:] = 0.85

    beat_period = 60.0 / bpm
    clicks = np.zeros(n, dtype=np.float32)
    pulse_len = int(0.06 * sr)
    pulse_t = np.arange(pulse_len, dtype=np.float32) / float(sr)
    pulse = np.exp(-pulse_t * 55.0) * (
        0.75 * np.sin(2.0 * np.pi * 110.0 * pulse_t)
        + 0.25 * np.sin(2.0 * np.pi * 1800.0 * pulse_t)
    )
    beat_t = 0.0
    beat_idx = 0
    while beat_t < duration_sec - 0.07:
        pos = int(round(beat_t * sr))
        accent = 1.0 if (beat_idx % 4 == 0) else 0.7
        end = min(n, pos + pulse_len)
        clicks[pos:end] += (accent * pulse[: end - pos]).astype(np.float32)
        beat_t += beat_period
        beat_idx += 1

    signal = (harmonic * env) + (clicks * (0.45 + 0.55 * env))
    peak = float(np.max(np.abs(signal))) if n > 0 else 1.0
    if peak > 1e-6:
        signal = (signal / peak) * 0.88
    return signal.astype(np.float32), _pcm16_wav_bytes(signal, sr=sr)


async def _asgi_request(
    method: str,
    path: str,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
    chunk_size: int | None = None,
) -> tuple[int, dict[str, str], bytes]:
    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    scope = {"type": "http", "method": method, "path": path, "headers": raw_headers}

    if chunk_size and body:
        chunks = [body[i : i + chunk_size] for i in range(0, len(body), chunk_size)]
    else:
        chunks = [body]
    idx = 0

    async def receive():
        nonlocal idx
        if idx < len(chunks):
            part = chunks[idx]
            idx += 1
            return {"type": "http.request", "body": part, "more_body": idx < len(chunks)}
        return {"type": "http.request", "body": b"", "more_body": False}

    status = 0
    resp_headers: dict[str, str] = {}
    out_chunks: list[bytes] = []

    async def send(event):
        nonlocal status
        if event["type"] == "http.response.start":
            status = int(event["status"])
            for k, v in event.get("headers", []):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif event["type"] == "http.response.body":
            out_chunks.append(event.get("body", b""))

    await analyze.app(scope, receive, send)
    return status, resp_headers, b"".join(out_chunks)


def _pb_varint(val: int) -> bytes:
    out = bytearray()
    v = int(val)
    if v < 0:
        v &= (1 << 64) - 1
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_bytes(field: int, data: bytes) -> bytes:
    return _pb_varint((field << 3) | 2) + _pb_varint(len(data)) + data


def _pb_str(field: int, text: str) -> bytes:
    return _pb_bytes(field, text.encode("utf-8"))


def _pb_int(field: int, val: int) -> bytes:
    return _pb_varint((field << 3) | 0) + _pb_varint(val)


def _pb_tensor(name: str, arr) -> bytes:
    contiguous = np.ascontiguousarray(arr)
    if contiguous.dtype == np.float32:
        elem_type = 1
    elif contiguous.dtype == np.int64:
        elem_type = 7
    else:
        raise ValueError(f"Unsupported test ONNX tensor dtype: {contiguous.dtype}")
    parts = [_pb_int(1, dim) for dim in contiguous.shape]
    parts.append(_pb_int(2, elem_type))
    parts.append(_pb_str(8, name))
    parts.append(_pb_bytes(9, contiguous.tobytes()))
    return b"".join(parts)


def _pb_value_info(name: str, elem_type: int, dims: list[int | str]) -> bytes:
    dim_msgs = [
        _pb_bytes(1, _pb_int(1, d) if isinstance(d, int) else _pb_str(2, str(d)))
        for d in dims
    ]
    tensor_type = _pb_int(1, elem_type) + _pb_bytes(2, b"".join(dim_msgs))
    return _pb_str(1, name) + _pb_bytes(2, _pb_bytes(1, tensor_type))


def _pb_attr_ints(name: str, vals: list[int]) -> bytes:
    return _pb_str(1, name) + b"".join(_pb_int(8, int(v)) for v in vals) + _pb_int(20, 7)


def _pb_attr_int(name: str, val: int) -> bytes:
    return _pb_str(1, name) + _pb_int(3, int(val)) + _pb_int(20, 2)


def _pb_node(op_type: str, inputs: list[str], outputs: list[str], attrs: list[bytes] | None = None) -> bytes:
    parts = [_pb_str(1, inp) for inp in inputs] + [_pb_str(2, out) for out in outputs]
    parts.append(_pb_str(4, op_type))
    if attrs:
        parts.extend(_pb_bytes(5, attr) for attr in attrs)
    return b"".join(parts)


def _pb_model(graph_bytes: bytes, *, opset: int = 17, ir_version: int = 8) -> bytes:
    opset_msg = _pb_str(1, "") + _pb_int(2, opset)
    return _pb_int(1, ir_version) + _pb_bytes(7, graph_bytes) + _pb_bytes(8, opset_msg)


def _write_synthetic_skey_onnx(path: Path, target_key_idx: int) -> str:
    """Build a valid opset-17 ONNX model accepting `cqt216 [B, 216, T]` -> `key_logits_24 [B, 24]`."""
    bias = np.full((1, 24), -2.5, dtype=np.float32)
    bias[0, int(target_key_idx)] = 4.0
    zero_w = np.zeros((216, 24), dtype=np.float32)
    nodes = [
        _pb_node("ReduceMean", ["cqt216"], ["pooled"], [_pb_attr_ints("axes", [2]), _pb_attr_int("keepdims", 0)]),
        _pb_node("MatMul", ["pooled", "w"], ["mm"]),
        _pb_node("Add", ["mm", "b"], ["key_logits_24"]),
    ]
    inits = [_pb_tensor("w", zero_w), _pb_tensor("b", bias)]
    inputs = [_pb_value_info("cqt216", 1, ["batch", 216, "frames"])]
    outputs = [_pb_value_info("key_logits_24", 1, ["batch", 24])]
    graph = (
        b"".join(_pb_bytes(1, n) for n in nodes)
        + _pb_str(2, "skey_clean_test")
        + b"".join(_pb_bytes(5, init) for init in inits)
        + b"".join(_pb_bytes(11, inp) for inp in inputs)
        + b"".join(_pb_bytes(12, out) for out in outputs)
    )
    path.write_bytes(_pb_model(graph))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_synthetic_beat_onnx(
    path: Path,
    *,
    dual_output: bool = False,
    beat_weight: float = 1.0,
    downbeat_weight: float = 1.0,
    beat_bias: float = -3.0,
    downbeat_bias: float = -4.0,
) -> str:
    """Build a valid opset-17 ONNX model accepting `log_mel [B, T, 128]` -> beat/downbeat logits."""
    w = np.zeros((128, 2), dtype=np.float32)
    w[0, 0] = float(beat_weight)
    w[1, 1] = float(downbeat_weight)
    b = np.array([float(beat_bias), float(downbeat_bias)], dtype=np.float32)

    nodes = [
        _pb_node("MatMul", ["log_mel", "w"], ["mm"]),
        _pb_node("Add", ["mm", "b"], ["beat_downbeat_logits"]),
    ]
    inits = [_pb_tensor("w", w), _pb_tensor("b", b)]
    if dual_output:
        inits.extend([
            _pb_tensor("idx0", np.array(0, dtype=np.int64)),
            _pb_tensor("idx1", np.array(1, dtype=np.int64)),
        ])
        nodes.extend([
            _pb_node("Gather", ["beat_downbeat_logits", "idx0"], ["beat_logits"], [_pb_attr_int("axis", 2)]),
            _pb_node("Gather", ["beat_downbeat_logits", "idx1"], ["downbeat_logits"], [_pb_attr_int("axis", 2)]),
        ])
        outputs = [
            _pb_value_info("beat_logits", 1, ["batch", "frames"]),
            _pb_value_info("downbeat_logits", 1, ["batch", "frames"]),
        ]
    else:
        outputs = [
            _pb_value_info("beat_downbeat_logits", 1, ["batch", "frames", 2]),
        ]

    inputs = [_pb_value_info("log_mel", 1, ["batch", "frames", 128])]
    graph = (
        b"".join(_pb_bytes(1, n) for n in nodes)
        + _pb_str(2, "beat_live_test")
        + b"".join(_pb_bytes(5, init) for init in inits)
        + b"".join(_pb_bytes(11, inp) for inp in inputs)
        + b"".join(_pb_bytes(12, out) for out in outputs)
    )
    path.write_bytes(_pb_model(graph))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_clean_models_bundle(
    models_dir: Path,
    *,
    target_key_idx: int = 0,
    dual_output: bool = False,
    beat_weight: float = 1.0,
    downbeat_weight: float = 0.0,
    beat_bias: float = -5.0,
    downbeat_bias: float = -8.0,
) -> dict[str, str]:
    models_dir.mkdir(parents=True, exist_ok=True)
    skey_path = models_dir / "skey-clean.onnx"
    beat_path = models_dir / "beat-live.onnx"
    skey_sha = _write_synthetic_skey_onnx(skey_path, target_key_idx=target_key_idx)
    beat_sha = _write_synthetic_beat_onnx(
        beat_path,
        dual_output=dual_output,
        beat_weight=beat_weight,
        downbeat_weight=downbeat_weight,
        beat_bias=beat_bias,
        downbeat_bias=downbeat_bias,
    )
    (models_dir / "sha256.json").write_text(
        json.dumps(
            {
                "commercial_clean": True,
                "files": {
                    "skey-clean.onnx": {"sha256": skey_sha, "bytes": skey_path.stat().st_size},
                    "beat-live.onnx": {"sha256": beat_sha, "bytes": beat_path.stat().st_size},
                },
            }
        ),
        encoding="utf-8",
    )
    return {"skey": skey_sha, "beat": beat_sha}


class TestPureHelpers(unittest.TestCase):
    def test_round3_handles_floats(self):
        self.assertEqual(analyze.round3(1.23456), 1.235)
        self.assertEqual(analyze.round3(-0.0004), 0.0)
        self.assertIsInstance(analyze.round3(2.5), float)
        if HAS_LIBROSA:
            self.assertEqual(analyze.round3(np.float32(3.14159)), 3.142)
            self.assertIsInstance(analyze.round3(np.float64(2.5)), float)

    @unittest.skipUnless(HAS_LIBROSA, "librosa/numpy required (run with backend/.venv/bin/python)")
    def test_compute_peaks_empty_and_silent(self):
        self.assertEqual(analyze._compute_peaks(np.array([], dtype=np.float32), 22050, 0.0, 1.0, bins=8), [0.0] * 8)
        self.assertEqual(analyze._compute_peaks(np.ones(100, dtype=np.float32), 0, 0.0, 1.0, bins=4), [0.0] * 4)
        silent = np.zeros(22050, dtype=np.float32)
        self.assertEqual(analyze._compute_peaks(silent, 22050, 0.0, 1.0, bins=16), [0.08] * 16)

    @unittest.skipUnless(HAS_LIBROSA, "librosa/numpy required (run with backend/.venv/bin/python)")
    def test_compute_peaks_normalizes_dynamic_envelope(self):
        sr = 22050
        quiet = 0.1 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr, dtype=np.float32) / sr)
        loud = 0.9 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr, dtype=np.float32) / sr)
        y = np.concatenate([quiet, loud]).astype(np.float32)
        peaks = analyze._compute_peaks(y, sr, 0.0, 2.0, bins=16)
        self.assertEqual(len(peaks), 16)
        self.assertTrue(all(0.06 <= v <= 1.0 for v in peaks))
        self.assertAlmostEqual(max(peaks), 1.0, places=3)
        self.assertLess(sum(peaks[:8]) / 8.0, sum(peaks[8:]) / 8.0)

    def test_zero_legacy_fallbacks_purged_and_9_meter_hmm_constants(self):
        for removed in ("_extract_spectral_beats", "estimate_key_from_chroma", "_KS_MAJOR", "_KS_MINOR"):
            self.assertFalse(hasattr(analyze, removed), f"Legacy symbol {removed} must be purged from analyze.py")
        src = ANALYZE_PATH.read_text(encoding="utf-8")
        for forbidden in ("_extract_spectral_beats", "estimate_key_from_chroma", "beat_track"):
            self.assertNotIn(forbidden, src, f"Legacy token {forbidden} must not exist in analyze.py")
        self.assertEqual(analyze.BEAT_METERS, (2, 3, 4, 5, 6, 7, 8, 9, 12))
        self.assertEqual(analyze._clamp_meter(1), 2)
        self.assertEqual(analyze._clamp_meter(9), 9)
        self.assertEqual(analyze._clamp_meter(16), 12)
        self.assertEqual(analyze._format_time_signature(9), "9/8")
        self.assertEqual(analyze._format_time_signature(12), "12/8")


@unittest.skipUnless(
    HAS_LIBROSA and HAS_ONNX_RUNTIME,
    "librosa/numpy/onnxruntime required (run with backend/.venv/bin/python)",
)
class TestAnalyzePipelines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="test-analyze-")
        root = Path(cls.tmpdir.name)
        cls.models_dir = root / "models"
        _write_clean_models_bundle(cls.models_dir, target_key_idx=0)  # C major + 120 BPM transient detector
        cls._prev_models_dir = os.environ.get("ANALYZE_MODELS_DIR")
        os.environ["ANALYZE_MODELS_DIR"] = str(cls.models_dir)
        analyze.reset_model_cache()

        _, cls.short_wav = _synthesize_musical_track(3.0, bpm=120.0)
        cls.short_path = str(root / "short.wav")
        Path(cls.short_path).write_bytes(cls.short_wav)

        _, cls.mid_wav = _synthesize_musical_track(24.0, bpm=120.0, loud_window=(8.0, 20.0))
        cls.mid_path = str(root / "mid.wav")
        Path(cls.mid_path).write_bytes(cls.mid_wav)

        _, cls.full_wav = _synthesize_musical_track(42.0, bpm=120.0, loud_window=(14.0, 34.0))
        cls.full_path = str(root / "full.wav")
        Path(cls.full_path).write_bytes(cls.full_wav)

        cls.empty_path = str(root / "empty.wav")
        Path(cls.empty_path).write_bytes(_pcm16_wav_bytes(np.array([], dtype=np.float32)))

    @classmethod
    def tearDownClass(cls):
        analyze.reset_model_cache()
        if cls._prev_models_dir is None:
            os.environ.pop("ANALYZE_MODELS_DIR", None)
        else:
            os.environ["ANALYZE_MODELS_DIR"] = cls._prev_models_dir
        cls.tmpdir.cleanup()

    def test_analyze_file_schema_invariants_and_determinism(self):
        first = analyze.analyze_file(self.mid_path, hint_bpm=120.0, meter=4)
        second = analyze.analyze_file(self.mid_path, hint_bpm=120.0, meter=4)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

        expected_keys = {
            "bpm",
            "pulseBpm",
            "meter",
            "timeSignature",
            "keyScale",
            "keyConfidence",
            "durationSec",
            "beats",
            "downbeats",
            "bars",
            "hits",
            "segments",
        }
        self.assertEqual(set(first.keys()), expected_keys)
        self.assertEqual(first["bpm"], 120.0)
        self.assertEqual(first["pulseBpm"], 120.0)
        self.assertEqual(first["meter"], 4)
        self.assertAlmostEqual(first["durationSec"], 24.0, delta=0.05)
        self.assertEqual(first["keyScale"], "C major")
        self.assertGreaterEqual(first["keyConfidence"], 0.45)

        beats = first["beats"]
        self.assertGreater(len(beats), 10)
        for i, b in enumerate(beats):
            self.assertEqual(set(b.keys()), {"index", "bar", "beatInBar", "t", "strength"})
            self.assertEqual(b["index"], i)
            self.assertEqual(b["bar"], i // 4)
            self.assertEqual(b["beatInBar"], i % 4)
            self.assertTrue(0.0 <= b["strength"] <= 1.0)
            if i > 0:
                self.assertGreater(b["t"], beats[i - 1]["t"])

        bars = first["bars"]
        self.assertGreaterEqual(len(bars), 4)
        self.assertEqual(bars[0]["startSec"], 0.0)
        self.assertAlmostEqual(bars[-1]["endSec"], first["durationSec"], delta=0.01)
        self.assertAlmostEqual(max(b["energy"] for b in bars), 1.0, places=3)
        for i, bar in enumerate(bars):
            self.assertEqual(
                set(bar.keys()),
                {"index", "startSec", "endSec", "energy", "centroidHz", "bandwidthHz", "flatness", "chroma"},
            )
            self.assertEqual(bar["index"], i)
            self.assertLess(bar["startSec"], bar["endSec"])
            self.assertTrue(0.0 <= bar["energy"] <= 1.0)
            self.assertEqual(len(bar["chroma"]), 12)
            if i > 0:
                self.assertAlmostEqual(bar["startSec"], bars[i - 1]["endSec"], places=3)

        self.assertGreater(len(first["hits"]), 5)
        for hit in first["hits"]:
            self.assertEqual(set(hit.keys()), {"t", "strength"})
            self.assertTrue(0.0 <= hit["strength"] <= 1.0)
        self.assertEqual(first["segments"][0], 0.0)
        for i in range(1, len(first["segments"])):
            self.assertGreater(first["segments"][i], first["segments"][i - 1] + 0.5)

    def test_analyze_file_pulse_bpm_and_meter_clamping_and_empty_error(self):
        fast = analyze.analyze_file(self.short_path, hint_bpm=174.0, meter=9)
        self.assertEqual(fast["bpm"], 174.0)
        self.assertEqual(fast["pulseBpm"], 87.0)
        self.assertEqual(fast["meter"], 9)
        self.assertEqual(fast["timeSignature"], "9/8")

        clamped_hi = analyze.analyze_file(self.short_path, hint_bpm=120.0, meter=16)
        self.assertEqual(clamped_hi["meter"], 12)
        self.assertEqual(clamped_hi["timeSignature"], "12/8")

        low_meter = analyze.analyze_file(self.short_path, hint_bpm=10.0, meter=1)
        self.assertEqual(low_meter["meter"], 2)
        self.assertEqual(low_meter["timeSignature"], "2/4")
        self.assertTrue(45.0 <= low_meter["bpm"] <= 240.0)

        auto_bpm = analyze.analyze_file(self.mid_path, hint_bpm=None, meter=4)
        self.assertTrue(115.0 <= auto_bpm["bpm"] <= 125.0)
        self.assertEqual(auto_bpm["keyScale"], "C major")

        with self.assertRaises(ValueError):
            analyze.analyze_file(self.empty_path)
        with self.assertRaises(ValueError):
            analyze.analyze_highlight(self.empty_path)

        # Fail-closed when clean-room ONNX models are absent (zero Librosa key/beat fallback)
        with tempfile.TemporaryDirectory(prefix="test-missing-onnx-") as empty_dir:
            with patch.dict(os.environ, {"ANALYZE_MODELS_DIR": empty_dir}, clear=False):
                analyze.reset_model_cache()
                with self.assertRaises(RuntimeError):
                    analyze.analyze_file(self.short_path)
                with self.assertRaises(RuntimeError):
                    analyze.analyze_highlight(self.short_path)
        analyze.reset_model_cache()

    def test_analyze_highlight_short_mid_and_full_tracks(self):
        short_res = analyze.analyze_highlight(self.short_path, hint_bpm=128.0, peak_bins=32)
        self.assertEqual(set(short_res.keys()), {"startSec", "endSec", "durationSec", "bpm", "score", "peaks"})
        self.assertEqual(short_res["startSec"], 0.0)
        self.assertAlmostEqual(short_res["endSec"], 3.0, delta=0.05)
        self.assertEqual(short_res["bpm"], 128.0)
        self.assertEqual(short_res["score"], 1.0)
        self.assertEqual(len(short_res["peaks"]), 32)

        mid_res = analyze.analyze_highlight(self.mid_path, target_sec=18.0, hint_bpm=120.0, peak_bins=8)
        self.assertAlmostEqual(mid_res["durationSec"], 12.0, delta=0.05)
        self.assertEqual(len(mid_res["peaks"]), 16)
        self.assertTrue(all(0.06 <= p <= 1.0 for p in mid_res["peaks"]))

        full_a = analyze.analyze_highlight(self.full_path, target_sec=18.0, hint_bpm=120.0, meter=4, peak_bins=64)
        full_b = analyze.analyze_highlight(self.full_path, target_sec=18.0, hint_bpm=120.0, meter=4, peak_bins=64)
        self.assertEqual(json.dumps(full_a, sort_keys=True), json.dumps(full_b, sort_keys=True))
        self.assertAlmostEqual(full_a["durationSec"], 18.0, delta=0.05)
        self.assertGreaterEqual(full_a["startSec"], 0.0)
        self.assertLessEqual(full_a["endSec"], 42.01)
        self.assertEqual(len(full_a["peaks"]), 64)
        overlap = max(0.0, min(full_a["endSec"], 34.0) - max(full_a["startSec"], 14.0))
        self.assertGreaterEqual(overlap, 12.0)

    def test_analyze_highlight_honors_lyric_cues(self):
        baseline = analyze.analyze_highlight(self.full_path, target_sec=18.0, hint_bpm=120.0, meter=4)
        cues = [
            {"kind": "chorus", "start": 16.0},
            {"kind": "line", "start": 15.6, "end": 18.2},
        ]
        with_cues = analyze.analyze_highlight(
            self.full_path, target_sec=18.0, hint_bpm=120.0, meter=4, lyrics_cues=cues
        )
        self.assertGreater(with_cues["score"], baseline["score"])
        self.assertAlmostEqual(with_cues["durationSec"], 18.0, delta=0.05)

    def test_concurrent_cold_cache_processes_never_corrupt_gufunc_cache(self):
        with tempfile.TemporaryDirectory(prefix="test-numba-race-") as cache_dir:
            env = {**os.environ, "NUMBA_CACHE_DIR": cache_dir, "ANALYZE_MODELS_DIR": str(self.models_dir)}
            procs = []
            payloads = [
                {"id": "r1", "path": self.mid_path, "bpm": 120, "meter": 4},
                {"id": "h1", "mode": "highlight", "path": self.mid_path, "bpm": 120, "peakBins": 16},
                {"id": "r2", "path": self.short_path, "bpm": 120, "meter": 4},
                {"id": "h2", "mode": "highlight", "path": self.short_path, "bpm": 120, "peakBins": 16},
            ]
            for payload in payloads:
                proc = subprocess.Popen(
                    [sys.executable, str(ANALYZE_PATH)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                )
                assert proc.stdin is not None
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.close()
                procs.append((payload["id"], proc))

            for req_id, proc in procs:
                stdout, stderr = proc.communicate(timeout=45)
                self.assertEqual(proc.returncode, 0, f"worker {req_id} crashed ({proc.returncode}): {stderr}")
                resp = json.loads(stdout.strip().splitlines()[-1])
                self.assertTrue(resp["ok"], f"worker {req_id} failed: {resp}")

            # Verify the populated cache reloads cleanly in a fresh process.
            verify = subprocess.run(
                [sys.executable, str(ANALYZE_PATH)],
                input=json.dumps({"id": "warm", "path": self.mid_path, "bpm": 120, "meter": 4}) + "\n",
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
                check=False,
            )
            self.assertEqual(verify.returncode, 0, f"warm reload crashed: {verify.stderr}")
            self.assertTrue(json.loads(verify.stdout.strip())["ok"])

    def test_poisoned_gufunc_wrapper_cache_self_heals_without_segfault(self):
        with tempfile.TemporaryDirectory(prefix="test-numba-poison-") as root:
            cache_a = str(Path(root) / "cache_a")
            cache_b = str(Path(root) / "cache_b")
            # Build cache_a normally, and cache_b after compiling an extra njit function
            # so utils._localmax receives a different process-local LLVM symbol counter.
            req = json.dumps({"id": "p", "path": self.short_path, "bpm": 120, "meter": 4}) + "\n"
            res_a = subprocess.run(
                [sys.executable, str(ANALYZE_PATH)],
                input=req,
                capture_output=True,
                text=True,
                env={**os.environ, "NUMBA_CACHE_DIR": cache_a, "ANALYZE_MODELS_DIR": str(self.models_dir)},
                timeout=45,
                check=False,
            )
            self.assertEqual(res_a.returncode, 0, res_a.stderr)

            shifted_script = (
                "import numba, importlib.util, sys\n"
                "@numba.njit\n"
                "def _shift(x): return x + 1\n"
                "_shift(1)\n"
                "spec = importlib.util.spec_from_file_location('a', sys.argv[1])\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                "mod.analyze_file(sys.argv[2], hint_bpm=120.0, meter=4)\n"
            )
            res_b = subprocess.run(
                [sys.executable, "-c", shifted_script, str(ANALYZE_PATH), self.short_path],
                capture_output=True,
                text=True,
                env={**os.environ, "NUMBA_CACHE_DIR": cache_b, "ANALYZE_MODELS_DIR": str(self.models_dir)},
                timeout=45,
                check=False,
            )
            self.assertEqual(res_b.returncode, 0, res_b.stderr)

            # Splice cache_b's guf-utils._localmax wrapper onto cache_a's kernel (exact SIGSEGV state).
            guf_files = list(Path(cache_b).rglob("guf-utils._localmax-*.nbc"))
            self.assertTrue(guf_files, "Expected cached guf-utils._localmax wrapper")
            for src in guf_files:
                rel = src.relative_to(cache_b)
                dst = Path(cache_a) / rel
                self.assertTrue(dst.exists(), f"Missing target cache entry {dst}")
                shutil.copy2(src, dst)

            # analyze.py must detect the missing symbol, rebuild the wrapper, and self-heal disk cache.
            healed = subprocess.run(
                [sys.executable, str(ANALYZE_PATH)],
                input=req,
                capture_output=True,
                text=True,
                env={**os.environ, "NUMBA_CACHE_DIR": cache_a, "ANALYZE_MODELS_DIR": str(self.models_dir)},
                timeout=30,
                check=False,
            )
            self.assertEqual(healed.returncode, 0, f"poisoned cache crashed: {healed.stderr}")
            self.assertTrue(json.loads(healed.stdout.strip())["ok"])

            # Verify raw librosa (without analyze.py's guard) now succeeds against the healed cache.
            raw_check = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import librosa, sys; y, sr = librosa.load(sys.argv[1], sr=22050, mono=True); "
                    "env = librosa.onset.onset_strength(y=y, sr=sr); "
                    "librosa.onset.onset_detect(onset_envelope=env, sr=sr, backtrack=True)",
                    self.short_path,
                ],
                capture_output=True,
                text=True,
                env={**os.environ, "NUMBA_CACHE_DIR": cache_a},
                timeout=30,
                check=False,
            )
            self.assertEqual(raw_check.returncode, 0, f"healed cache failed raw librosa: {raw_check.stderr}")


class TestAsgiAndStdio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="test-analyze-asgi-")
        cls.models_dir = Path(cls.tmpdir.name) / "models"
        if HAS_NUMPY_SCIPY and HAS_ONNX_RUNTIME:
            _write_clean_models_bundle(cls.models_dir, target_key_idx=0)
        if HAS_LIBROSA:
            _, cls.wav_bytes = _synthesize_musical_track(12.0, bpm=120.0, loud_window=(4.0, 10.0))
        else:
            cls.wav_bytes = b"RIFF0000WAVE"

    @classmethod
    def tearDownClass(cls):
        analyze.reset_model_cache()
        cls.tmpdir.cleanup()

    def tearDown(self):
        analyze.reset_model_cache()

    def test_lifespan_startup_and_shutdown(self):
        # 1. Fail closed when required ONNX models are absent
        with tempfile.TemporaryDirectory(prefix="test-lifespan-empty-") as empty_models:
            analyze.reset_model_cache()
            with patch.dict(os.environ, {"ANALYZE_MODELS_DIR": empty_models}, clear=False):
                events_fail = iter([{"type": "lifespan.startup"}])
                sent_fail: list[dict] = []

                async def receive_fail():
                    return next(events_fail)

                async def send_fail(ev):
                    sent_fail.append(ev)

                asyncio.run(analyze.app({"type": "lifespan"}, receive_fail, send_fail))
                self.assertEqual([e["type"] for e in sent_fail], ["lifespan.startup.failed"])

        # 2. Startup succeeds when BOTH clean-room ONNX models are verified and ready
        events = iter([{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}])
        sent: list[dict] = []

        async def receive():
            return next(events)

        async def send(ev):
            sent.append(ev)

        if HAS_NUMPY_SCIPY and HAS_ONNX_RUNTIME:
            with patch.dict(os.environ, {"ANALYZE_MODELS_DIR": str(self.models_dir)}, clear=False):
                analyze.reset_model_cache()
                asyncio.run(analyze.app({"type": "lifespan"}, receive, send))
        else:
            with patch.object(
                analyze,
                "require_model_readiness",
                return_value={"skey_clean": True, "beat_this_live": True},
            ):
                asyncio.run(analyze.app({"type": "lifespan"}, receive, send))
        self.assertEqual(
            [e["type"] for e in sent],
            ["lifespan.startup.complete", "lifespan.shutdown.complete"],
        )

    def test_health_and_bearer_auth_enforcement(self):
        # 1. Empty models dir fails closed with 503 on /health, /rhythm, and /highlight
        with tempfile.TemporaryDirectory(prefix="test-empty-models-") as empty_models:
            analyze.reset_model_cache()
            with patch.dict(
                os.environ,
                {"ACESTEP_API_KEY": "secret-token", "ANALYZE_MODELS_DIR": empty_models},
                clear=False,
            ):
                status, headers, body = asyncio.run(_asgi_request("GET", "/health"))
                self.assertEqual(status, 503)
                self.assertEqual(headers.get("content-type"), "application/json")
                self.assertEqual(
                    json.loads(body),
                    {
                        "ok": False,
                        "status": "error",
                        "service": "analyze",
                        "error": "Analysis models unavailable",
                        "models": {"skey_clean": False, "beat_this_live": False},
                    },
                )

                auth_h = {"authorization": "Bearer secret-token"}
                st_r503, _, err_r503 = asyncio.run(
                    _asgi_request("POST", "/rhythm", body=self.wav_bytes, headers=auth_h)
                )
                self.assertEqual(st_r503, 503)
                self.assertEqual(json.loads(err_r503), {"error": "Analysis models unavailable"})

                st_h503, _, err_h503 = asyncio.run(
                    _asgi_request("POST", "/highlight", body=self.wav_bytes, headers=auth_h)
                )
                self.assertEqual(st_h503, 503)
                self.assertEqual(json.loads(err_h503), {"error": "Analysis models unavailable"})

        # 2. Ready bundle returns 200 on /health and enforces Bearer auth on /rhythm
        env_patch = {"ACESTEP_API_KEY": "secret-token", "ANALYZE_MODELS_DIR": str(self.models_dir)}
        with patch.dict(os.environ, env_patch, clear=False):
            analyze.reset_model_cache()
            if HAS_NUMPY_SCIPY and HAS_ONNX_RUNTIME:
                status, headers, body = asyncio.run(_asgi_request("GET", "/health"))
            else:
                with patch.object(
                    analyze,
                    "get_model_readiness",
                    return_value={"skey_clean": True, "beat_this_live": True},
                ):
                    status, headers, body = asyncio.run(_asgi_request("GET", "/health"))
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("content-type"), "application/json")
            self.assertEqual(
                json.loads(body),
                {
                    "ok": True,
                    "status": "ok",
                    "service": "analyze",
                    "models": {"skey_clean": True, "beat_this_live": True},
                },
            )

            for bad_headers in [
                {},
                {"authorization": "Bearer wrong-token"},
                {"authorization": "Basic secret-token"},
            ]:
                st, _, err = asyncio.run(_asgi_request("POST", "/rhythm", body=self.wav_bytes, headers=bad_headers))
                self.assertEqual(st, 401)
                self.assertEqual(json.loads(err), {"error": "Unauthorized"})

            opts = base64.b64encode(json.dumps({"bpm": 120, "meter": 4}).encode()).decode("ascii")
            req_headers = {"authorization": "Bearer secret-token", "x-analyze-options": opts}
            if HAS_LIBROSA and HAS_ONNX_RUNTIME:
                st, _, raw = asyncio.run(
                    _asgi_request("POST", "/rhythm", body=self.wav_bytes, headers=req_headers, chunk_size=16384)
                )
                self.assertEqual(st, 200)
                parsed = json.loads(raw)
                self.assertEqual(parsed["bpm"], 120.0)
                self.assertEqual(parsed["meter"], 4)
                self.assertGreater(len(parsed["beats"]), 5)
                self.assertGreater(len(parsed["bars"]), 2)
            else:
                stub_result = {"bpm": 120.0, "meter": 4, "beats": [], "bars": []}
                with patch.object(analyze, "_run_payload", return_value=stub_result) as runner:
                    st, _, raw = asyncio.run(
                        _asgi_request("POST", "/rhythm", body=self.wav_bytes, headers=req_headers, chunk_size=4)
                    )
                self.assertEqual(st, 200)
                self.assertEqual(json.loads(raw), stub_result)
                runner.assert_called_once_with("rhythm", self.wav_bytes, {"bpm": 120, "meter": 4})

    def test_fail_closed_503_when_api_key_unset_and_413_body_limit(self):
        self.assertEqual(analyze.MAX_ANALYZE_BYTES, 64 * 1024 * 1024)
        for raw_key in (None, "", "   "):
            env_patch = {"ANALYZE_MODELS_DIR": str(self.models_dir)}
            if raw_key is not None:
                env_patch["ACESTEP_API_KEY"] = raw_key
            with patch.dict(os.environ, env_patch, clear=False):
                if raw_key is None:
                    os.environ.pop("ACESTEP_API_KEY", None)
                analyze.reset_model_cache()
                if HAS_NUMPY_SCIPY and HAS_ONNX_RUNTIME:
                    st_health, _, _ = asyncio.run(_asgi_request("GET", "/health"))
                else:
                    with patch.object(
                        analyze,
                        "get_model_readiness",
                        return_value={"skey_clean": True, "beat_this_live": True},
                    ):
                        st_health, _, _ = asyncio.run(_asgi_request("GET", "/health"))
                self.assertEqual(st_health, 200)
                st_rhythm, _, err_rhythm = asyncio.run(
                    _asgi_request("POST", "/rhythm", body=self.wav_bytes, headers={"authorization": "Bearer anything"})
                )
                self.assertEqual(st_rhythm, 503)
                self.assertIn("error", json.loads(err_rhythm))
                st_hi, _, _ = asyncio.run(_asgi_request("POST", "/highlight", body=self.wav_bytes))
                self.assertEqual(st_hi, 503)

        with patch.dict(
            os.environ,
            {"ACESTEP_API_KEY": "limit-key", "ANALYZE_MODELS_DIR": str(self.models_dir)},
            clear=False,
        ):
            auth_h = {"authorization": "Bearer limit-key"}
            st_cl, _, err_cl = asyncio.run(
                _asgi_request(
                    "POST",
                    "/rhythm",
                    body=b"tiny",
                    headers={**auth_h, "content-length": str(analyze.MAX_ANALYZE_BYTES + 1)},
                )
            )
            self.assertEqual(st_cl, 413)
            self.assertIn("exceeds", json.loads(err_cl)["error"])

            with patch.object(analyze, "MAX_ANALYZE_BYTES", 16), patch.object(
                analyze, "_run_payload", side_effect=AssertionError("Must reject oversize body before decoding")
            ):
                st_stream, _, err_stream = asyncio.run(
                    _asgi_request("POST", "/rhythm", body=b"x" * 24, headers=auth_h, chunk_size=5)
                )
                self.assertEqual(st_stream, 413)
                self.assertIn("exceeds", json.loads(err_stream)["error"])

    def test_highlight_route_and_error_responses(self):
        with patch.dict(
            os.environ,
            {"ACESTEP_API_KEY": "route-test-key", "ANALYZE_MODELS_DIR": str(self.models_dir)},
            clear=False,
        ):
            analyze.reset_model_cache()
            auth_headers = {"authorization": "Bearer route-test-key"}
            st_404_method, _, _ = asyncio.run(_asgi_request("GET", "/rhythm", headers=auth_headers))
            self.assertEqual(st_404_method, 404)
            st_404_path, _, _ = asyncio.run(_asgi_request("POST", "/unknown", body=self.wav_bytes, headers=auth_headers))
            self.assertEqual(st_404_path, 404)

            st_empty, _, err_empty = asyncio.run(_asgi_request("POST", "/rhythm", body=b"", headers=auth_headers))
            self.assertEqual(st_empty, 400)
            self.assertEqual(json.loads(err_empty), {"error": "Empty audio body"})

            st_bad_opts, _, err_opts = asyncio.run(
                _asgi_request(
                    "POST",
                    "/highlight",
                    body=self.wav_bytes,
                    headers={**auth_headers, "x-analyze-options": "!!!not-base64!!!"},
                )
            )
            self.assertEqual(st_bad_opts, 400)
            self.assertEqual(json.loads(err_opts), {"error": "Invalid x-analyze-options header"})

            opts = base64.b64encode(json.dumps({"targetSec": 18, "bpm": 120, "peakBins": 24}).encode()).decode("ascii")
            if HAS_LIBROSA and HAS_ONNX_RUNTIME:
                st_hi, _, raw_hi = asyncio.run(
                    _asgi_request(
                        "POST",
                        "/highlight",
                        body=self.wav_bytes,
                        headers={**auth_headers, "x-analyze-options": opts},
                    )
                )
                self.assertEqual(st_hi, 200)
                hi = json.loads(raw_hi)
                self.assertEqual(set(hi.keys()), {"startSec", "endSec", "durationSec", "bpm", "score", "peaks"})
                self.assertEqual(hi["bpm"], 120.0)
                self.assertEqual(len(hi["peaks"]), 24)

                st_err, _, raw_err = asyncio.run(
                    _asgi_request("POST", "/rhythm", body=b"not-a-valid-audio-stream", headers=auth_headers)
                )
                self.assertEqual(st_err, 500)
                self.assertIn("error", json.loads(raw_err))
            else:
                stub_hi = {"startSec": 0.0, "endSec": 12.0, "durationSec": 12.0, "bpm": 120.0, "score": 0.8, "peaks": [0.5] * 24}
                with patch.object(analyze, "_run_payload", return_value=stub_hi) as runner:
                    st_hi, _, raw_hi = asyncio.run(
                        _asgi_request(
                            "POST",
                            "/highlight",
                            body=self.wav_bytes,
                            headers={**auth_headers, "x-analyze-options": opts},
                        )
                    )
                self.assertEqual(st_hi, 200)
                self.assertEqual(json.loads(raw_hi), stub_hi)
                runner.assert_called_once_with("highlight", self.wav_bytes, {"targetSec": 18, "bpm": 120, "peakBins": 24})

                with patch.object(analyze, "_run_payload", side_effect=ValueError("corrupt")):
                    st_err, _, raw_err = asyncio.run(_asgi_request("POST", "/rhythm", body=b"bad", headers=auth_headers))
                self.assertEqual(st_err, 500)
                self.assertEqual(json.loads(raw_err), {"error": "ValueError: corrupt"})

    def test_stdio_main_handles_rhythm_highlight_and_errors(self):
        with tempfile.TemporaryDirectory(prefix="test-analyze-stdio-") as td:
            wav_path = str(Path(td) / "clip.wav")
            Path(wav_path).write_bytes(self.wav_bytes)
            lines = "\n".join(
                [
                    "",
                    json.dumps({"id": "r1", "path": wav_path, "bpm": 120, "meter": 4}),
                    json.dumps({"id": "h1", "mode": "highlight", "path": wav_path, "bpm": 120, "peakBins": 16}),
                    json.dumps({"id": "e1", "path": str(Path(td) / "missing.wav")}),
                ]
            ) + "\n"
            fake_in = io.StringIO(lines)
            fake_out = io.StringIO()
            if HAS_LIBROSA and HAS_ONNX_RUNTIME:
                with (
                    patch.dict(os.environ, {"ANALYZE_MODELS_DIR": str(self.models_dir)}, clear=False),
                    patch.object(analyze.sys, "stdin", fake_in),
                    patch.object(analyze.sys, "stdout", fake_out),
                ):
                    analyze.reset_model_cache()
                    analyze.main()
            else:
                def fake_file(path, **_kw):
                    if path.endswith("missing.wav"):
                        raise FileNotFoundError(path)
                    return {"bpm": 120.0}

                with (
                    patch.object(analyze, "analyze_file", side_effect=fake_file),
                    patch.object(analyze, "analyze_highlight", return_value={"peaks": [0.5] * 16}),
                    patch.object(analyze.sys, "stdin", fake_in),
                    patch.object(analyze.sys, "stdout", fake_out),
                ):
                    analyze.main()

            responses = [json.loads(line) for line in fake_out.getvalue().strip().splitlines()]
            self.assertEqual([r["id"] for r in responses], ["r1", "h1", "e1"])
            self.assertTrue(responses[0]["ok"])
            self.assertEqual(responses[0]["result"]["bpm"], 120.0)
            self.assertTrue(responses[1]["ok"])
            self.assertEqual(len(responses[1]["result"]["peaks"]), 16)
            self.assertFalse(responses[2]["ok"])
            self.assertIn("error", responses[2])
            self.assertIn("trace", responses[2])


class TestCleanRoomOnnxAndHardening(unittest.TestCase):
    def tearDown(self):
        analyze.reset_model_cache()

    @unittest.skipUnless(HAS_NUMPY_SCIPY, "numpy/scipy required")
    def test_skey_cqt216_shape_key_labels_and_resampling(self):
        self.assertEqual(len(analyze.SKEY_KEY_NAMES), 24)
        self.assertEqual(analyze.SKEY_KEY_NAMES[0], "C major")
        self.assertEqual(analyze.SKEY_KEY_NAMES[9], "A major")
        self.assertEqual(analyze.SKEY_KEY_NAMES[12], "C minor")
        self.assertEqual(analyze.SKEY_KEY_NAMES[21], "A minor")
        self.assertEqual(analyze.SKEY_KEY_NAMES[23], "B minor")

        sr = 22050
        t = np.arange(sr * 4, dtype=np.float32) / float(sr)
        wav = (0.4 * np.sin(2.0 * np.pi * 261.63 * t) + 0.3 * np.sin(2.0 * np.pi * 329.63 * t)).astype(np.float32)
        cqt = analyze.compute_cqt216(wav, sr)
        self.assertEqual(cqt.dtype, np.float32)
        self.assertEqual(cqt.shape[0], 216)
        self.assertEqual(cqt.shape[1], (wav.size - 2048) // 2048 + 1)
        self.assertTrue(np.all(np.isfinite(cqt)))
        frame_rms = np.sqrt(np.mean(cqt * cqt, axis=0))
        self.assertTrue(np.allclose(frame_rms, 1.0, atol=1e-3))

        # 48 kHz audio resamples cleanly into identical 216-bin representation
        t48 = np.arange(48000 * 3, dtype=np.float32) / 48000.0
        wav48 = (0.4 * np.sin(2.0 * np.pi * 440.0 * t48)).astype(np.float32)
        cqt48 = analyze.compute_cqt216(wav48, 48000)
        self.assertEqual(cqt48.shape[0], 216)
        self.assertGreaterEqual(cqt48.shape[1], 30)
        self.assertTrue(np.all(np.isfinite(cqt48)))

    @unittest.skipUnless(HAS_NUMPY_SCIPY and HAS_ONNX_RUNTIME, "numpy/scipy/onnx/onnxruntime required")
    def test_skey_onnx_inference_health_and_sha256_fail_closed(self):
        with tempfile.TemporaryDirectory(prefix="test-skey-onnx-") as td:
            mdir = Path(td)
            skey_path = mdir / "skey-clean.onnx"
            good_sha = _write_synthetic_skey_onnx(skey_path, target_key_idx=21)  # A minor
            sha_path = mdir / "sha256.json"
            sha_path.write_text(
                json.dumps(
                    {
                        "commercial_clean": True,
                        "model_id": "skey-clean",
                        "files": {
                            "skey-clean.onnx": {"sha256": good_sha, "bytes": skey_path.stat().st_size},
                        },
                    }
                ),
                encoding="utf-8",
            )

            with patch.dict(os.environ, {"ANALYZE_MODELS_DIR": str(mdir), "ORT_NUM_THREADS": "1"}, clear=False):
                analyze.reset_model_cache()
                verified, digest = analyze.verify_model_sha256(skey_path)
                self.assertTrue(verified)
                self.assertEqual(digest, good_sha)

                # Partial bundle (skey-clean.onnx present, beat-live.onnx absent) MUST fail closed with 503
                status, _, body = asyncio.run(_asgi_request("GET", "/health"))
                self.assertEqual(status, 503)
                parsed = json.loads(body)
                self.assertFalse(parsed["ok"])
                self.assertEqual(parsed["status"], "error")
                self.assertEqual(parsed["models"], {"skey_clean": True, "beat_this_live": False})

                events_partial = iter([{"type": "lifespan.startup"}])
                sent_partial: list[dict] = []

                async def receive_partial():
                    return next(events_partial)

                async def send_partial(ev):
                    sent_partial.append(ev)

                asyncio.run(analyze.app({"type": "lifespan"}, receive_partial, send_partial))
                self.assertEqual([e["type"] for e in sent_partial], ["lifespan.startup.failed"])

                sess = analyze._get_model_session("skey-clean.onnx")
                self.assertIsNotNone(sess)
                wav = np.zeros(22050 * 3, dtype=np.float32)
                key_scale, conf = analyze.predict_key_onnx(wav, 22050, sess)
                self.assertEqual(key_scale, "A minor")
                self.assertGreater(conf, 0.90)
                self.assertLessEqual(conf, 1.0)

                # Tamper with model bytes -> must fail closed everywhere (verify, readiness, /health, lifespan)
                raw = bytearray(skey_path.read_bytes())
                raw[-1] ^= 0xFF
                skey_path.write_bytes(bytes(raw))
                analyze.reset_model_cache()

                with self.assertRaises(ValueError) as ctx:
                    analyze.verify_model_sha256(skey_path)
                self.assertIn("SHA-256 mismatch", str(ctx.exception))

                # Missing SHA-256 manifest MUST fail closed with ValueError (BE-10)
                sha_path.unlink()
                with self.assertRaises(ValueError) as missing_ctx:
                    analyze.verify_model_sha256(skey_path)
                self.assertIn("Missing SHA-256 manifest", str(missing_ctx.exception))
                sha_path.write_text(
                    json.dumps(
                        {
                            "files": {
                                "skey-clean.onnx": {"sha256": good_sha, "bytes": skey_path.stat().st_size},
                            }
                        }
                    ),
                    encoding="utf-8",
                )

                with self.assertRaises(ValueError):
                    analyze.get_model_readiness()

                st_bad, _, bad_body = asyncio.run(_asgi_request("GET", "/health"))
                self.assertEqual(st_bad, 503)
                bad_json = json.loads(bad_body)
                self.assertEqual(bad_json["status"], "error")
                self.assertEqual(bad_json["models"], {"skey_clean": False, "beat_this_live": False})

                events = iter([{"type": "lifespan.startup"}])
                sent: list[dict] = []

                async def receive():
                    return next(events)

                async def send(ev):
                    sent.append(ev)

                asyncio.run(analyze.app({"type": "lifespan"}, receive, send))
                self.assertEqual([e["type"] for e in sent], ["lifespan.startup.failed"])

    @unittest.skipUnless(HAS_NUMPY_SCIPY, "numpy/scipy required")
    def test_beat_128mel_bounded_30s_chunking_and_viterbi_downbeat_decoding(self):
        sr = 22050
        t = np.arange(sr * 5, dtype=np.float32) / float(sr)
        wav = (0.5 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
        mel = analyze.compute_beat_log_mel(wav, sr)
        self.assertEqual(mel.dtype, np.float32)
        self.assertEqual(mel.shape[1], 128)
        self.assertEqual(mel.shape[0], (wav.size // 441) + 1)
        self.assertTrue(np.all(np.isfinite(mel)))
        self.assertGreaterEqual(float(np.min(mel)), 0.0)

        # Bounded 30s (1500-frame) sliding-window chunking over 75s (3750-frame) input
        long_mel = np.zeros((3750, 128), dtype=np.float32)
        seen_chunk_lengths: list[int] = []

        class _ChunkRecorderSession:
            def get_inputs(self):
                return [types.SimpleNamespace(name="log_mel")]

            def get_outputs(self):
                return [types.SimpleNamespace(name="beat_downbeat_logits")]

            def run(self, _outs, feeds):
                x = feeds["log_mel"]
                self.assert_shape = x.shape
                seen_chunk_lengths.append(int(x.shape[1]))
                return [np.zeros((1, x.shape[1], 2), dtype=np.float32)]

        probs = analyze.infer_beat_onnx_chunked(_ChunkRecorderSession(), long_mel)
        self.assertEqual(probs.shape, (3750, 2))
        self.assertGreaterEqual(len(seen_chunk_lengths), 4)
        self.assertTrue(all(16 <= n <= analyze.BEAT_MAX_CONTEXT_FRAMES for n in seen_chunk_lengths))

        # Local-maxima NMS + beat-synchronous meter-phase Viterbi decoding on 120 BPM 4/4 & 3/4
        for meter_expected, sig_expected in ((4, "4/4"), (3, "3/4")):
            total_frames = 1200  # 24s @ 50 Hz
            beat_probs = np.full(total_frames, 0.02, dtype=np.float32)
            db_probs = np.full(total_frames, 0.02, dtype=np.float32)
            true_beats: list[float] = []
            true_dbs: list[float] = []
            for k in range(44):
                center = 25 + k * 25  # exact 0.50s = 120 BPM
                # 3-frame plateau centered at `center` tests midpoint centering instead of rising-edge firing
                beat_probs[center - 1 : center + 2] = 0.94
                beat_probs[center - 2] = 0.62
                beat_probs[center + 2] = 0.62
                true_beats.append((center - analyze.BEAT_LABEL_SHIFT_FRAMES) / analyze.BEAT_FPS)
                if k % meter_expected == 0:
                    db_probs[center] = 0.93
                    true_dbs.append((center - analyze.BEAT_LABEL_SHIFT_FRAMES) / analyze.BEAT_FPS)

            # Inject spurious off-beat downbeat spike (between beats) & adjacent beat-2 double-downbeat spike
            db_probs[38] = 0.99  # off-beat orphan
            db_probs[25 + 25] = 0.85  # spurious beat-2 downbeat

            est_b, est_db, strengths, is_db_mask, inferred_m = analyze.decode_beats_and_downbeats(
                beat_probs,
                db_probs,
            )
            self.assertEqual(inferred_m, meter_expected)
            self.assertEqual(analyze._format_time_signature(inferred_m), sig_expected)
            self.assertEqual(len(est_b), len(true_beats))
            self.assertTrue(np.allclose(est_b, np.asarray(true_beats), atol=1e-6))
            self.assertEqual(len(est_db), len(true_dbs))
            self.assertTrue(np.allclose(est_db, np.asarray(true_dbs), atol=1e-6))
            self.assertEqual(int(np.sum(is_db_mask)), len(est_db))
            self.assertTrue(np.all((strengths >= 0.5) & (strengths <= 1.0)))
            # Every decoded downbeat must lie strictly on a decoded beat (zero off-beat orphans)
            for db_t in est_db:
                self.assertTrue(any(abs(db_t - b_t) < 1e-9 for b_t in est_b))

        # 56-state no-NONE row-stochastic HMM (2/4, 3/4, 4/4, 5/4, 6/8, 7/8, 8/8, 9/8, 12/8),
        # calibrated downbeat_threshold=0.35, uncertain p_db=0.42 recovery, and < 0.05 silence guard
        self.assertEqual(analyze.BEAT_METERS, (2, 3, 4, 5, 6, 7, 8, 9, 12))
        log_init, log_trans, is_db, state_meters = analyze._build_bar_phase_hmm(analyze.BEAT_METERS)
        self.assertEqual(log_init.shape, (56,))
        self.assertEqual(log_trans.shape, (56, 56))
        self.assertEqual(int(np.sum(is_db)), 9)
        expected_state_meters = [m for m in (2, 3, 4, 5, 6, 7, 8, 9, 12) for _ in range(m)]
        self.assertEqual(state_meters.tolist(), expected_state_meters)
        self.assertTrue(np.allclose(np.exp(log_init).sum(), 1.0, atol=1e-12))
        row_sums = np.where(log_trans > -1e8, np.exp(log_trans), 0.0).sum(axis=1)
        self.assertTrue(np.allclose(row_sums, 1.0, atol=1e-12))

        all_meter_cases = (
            (2, "2/4", 0.85),
            (3, "3/4", 0.85),
            (4, "4/4", 0.42),
            (5, "5/4", 0.85),
            (6, "6/8", 0.85),
            (7, "7/8", 0.85),
            (8, "8/8", 0.85),
            (9, "9/8", 0.85),
            (12, "12/8", 0.85),
        )
        for meter_expected, sig_expected, db_peak in all_meter_cases:
            n_beats_m = meter_expected * 8
            total_f = (n_beats_m + 3) * 25
            bp_m = np.full(total_f, 0.02, dtype=np.float32)
            dp_m = np.full(total_f, 0.03, dtype=np.float32)
            expected_dbs_m: list[float] = []
            for k in range(n_beats_m):
                center = 25 + k * 25
                bp_m[center] = 0.92
                if k % meter_expected == 0:
                    dp_m[center] = db_peak
                    expected_dbs_m.append((center - analyze.BEAT_LABEL_SHIFT_FRAMES) / analyze.BEAT_FPS)
            est_b_m, est_db_m, _, mask_m, inferred_m2 = analyze.decode_beats_and_downbeats(bp_m, dp_m)
            self.assertEqual(inferred_m2, meter_expected)
            self.assertEqual(analyze._format_time_signature(inferred_m2), sig_expected)
            self.assertEqual(len(est_b_m), n_beats_m)
            self.assertEqual(len(est_db_m), len(expected_dbs_m))
            self.assertTrue(np.allclose(est_db_m, np.asarray(expected_dbs_m), atol=1e-6))
            self.assertEqual(int(np.sum(mask_m)), len(expected_dbs_m))

        # Mid-song meter switch (6 bars of 4/4 followed by 6 bars of 3/4) tracks every downbeat accurately
        switch_bars = [4] * 6 + [3] * 6
        n_switch_beats = sum(switch_bars)
        bp_sw = np.full((n_switch_beats + 3) * 25, 0.02, dtype=np.float32)
        dp_sw = np.full((n_switch_beats + 3) * 25, 0.03, dtype=np.float32)
        expected_sw_dbs: list[float] = []
        beat_cursor = 0
        for bar_len in switch_bars:
            for pos in range(bar_len):
                center = 25 + beat_cursor * 25
                bp_sw[center] = 0.93
                if pos == 0:
                    dp_sw[center] = 0.88
                    expected_sw_dbs.append((center - analyze.BEAT_LABEL_SHIFT_FRAMES) / analyze.BEAT_FPS)
                beat_cursor += 1
        est_b_sw, est_db_sw, _, _, _ = analyze.decode_beats_and_downbeats(bp_sw, dp_sw)
        self.assertEqual(len(est_b_sw), n_switch_beats)
        self.assertEqual(len(est_db_sw), len(expected_sw_dbs))
        self.assertTrue(np.allclose(est_db_sw, np.asarray(expected_sw_dbs), atol=1e-6))

        # Explicit silence/arhythmic guard: max(sync_probs) < 0.05 returns 0 downbeats & inferred_meter=None
        silent_dp = np.full(bp_m.size, 0.049, dtype=np.float32)
        est_b_s, est_db_s, _, mask_s, meter_s = analyze.decode_beats_and_downbeats(bp_m, silent_dp)
        self.assertEqual(len(est_b_s), n_beats_m)
        self.assertEqual(len(est_db_s), 0)
        self.assertFalse(bool(np.any(mask_s)))
        self.assertIsNone(meter_s)

    @unittest.skipUnless(HAS_NUMPY_SCIPY and HAS_ONNX_RUNTIME, "numpy/scipy/onnx/onnxruntime required")
    def test_beat_live_real_onnx_single_and_dual_outputs_and_health(self):
        for dual in (False, True):
            with tempfile.TemporaryDirectory(prefix="test-beat-onnx-") as td:
                mdir = Path(td)
                skey_path = mdir / "skey-clean.onnx"
                beat_path = mdir / "beat-live.onnx"
                skey_sha = _write_synthetic_skey_onnx(skey_path, target_key_idx=0)
                beat_sha = _write_synthetic_beat_onnx(beat_path, dual_output=dual)
                (mdir / "sha256.json").write_text(
                    json.dumps(
                        {
                            "commercial_clean": True,
                            "files": {
                                "skey-clean.onnx": {"sha256": skey_sha},
                                "beat-live.onnx": {"sha256": beat_sha},
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                with patch.dict(os.environ, {"ANALYZE_MODELS_DIR": str(mdir), "ORT_NUM_THREADS": "1"}, clear=False):
                    analyze.reset_model_cache()
                    st, _, raw = asyncio.run(_asgi_request("GET", "/health"))
                    self.assertEqual(st, 200)
                    self.assertEqual(
                        json.loads(raw)["models"],
                        {"skey_clean": True, "beat_this_live": True},
                    )
                    sess = analyze._get_model_session("beat-live.onnx")
                    self.assertIsNotNone(sess)
                    wav = np.zeros(22050 * 4, dtype=np.float32)
                    pred = analyze.predict_beats_onnx(wav, 22050, sess, hint_bpm=120.0, meter=4)
                    self.assertEqual(pred["bpm"], 120.0)
                    self.assertEqual(pred["time_signature"], "4/4")

                    # Removing skey-clean.onnx while beat-live.onnx stays present MUST fail closed with 503
                    skey_path.unlink()
                    analyze.reset_model_cache()
                    st_half, _, raw_half = asyncio.run(_asgi_request("GET", "/health"))
                    self.assertEqual(st_half, 503)
                    self.assertEqual(
                        json.loads(raw_half)["models"],
                        {"skey_clean": False, "beat_this_live": True},
                    )

    def test_dockerfile_and_k8s_analyze_hardening_contracts(self):
        dockerfile = EDITING_DOCKERFILE_PATH.read_text(encoding="utf-8")
        self.assertIn("FROM python:3.13-slim@sha256:", dockerfile)
        self.assertIn("onnxruntime==1.32.0", dockerfile)
        self.assertIn("--workers 1", dockerfile)
        self.assertNotIn("--workers 2", dockerfile)
        self.assertNotIn("--workers 4", dockerfile)
        self.assertIn("ORT_NUM_THREADS=2", dockerfile)
        self.assertIn("ANALYZE_PARALLEL_WORKERS=2", dockerfile)
        self.assertIn("ANALYZE_MODELS_DIR=/app/models", dockerfile)
        self.assertIn('sf = lazy.load(\\"soundfile\\")', dockerfile)
        self.assertIn('soxr = lazy.load(\\"soxr\\")', dockerfile)
        self.assertNotIn("ffmpeg", dockerfile.lower())
        self.assertNotIn("libsndfile", dockerfile.lower())
        self.assertIn("/app/models", dockerfile)

        k8s_text = ANALYZE_K8S_PATH.read_text(encoding="utf-8")
        self.assertIn("replicas: 2", k8s_text)
        self.assertIn("kind: PodDisruptionBudget", k8s_text)
        self.assertIn("minAvailable: 1", k8s_text)
        self.assertIn("kind: HorizontalPodAutoscaler", k8s_text)
        self.assertIn("minReplicas: 2", k8s_text)
        self.assertIn("maxReplicas: 6", k8s_text)
        self.assertIn("averageUtilization: 70", k8s_text)

    @unittest.skipUnless(HAS_NUMPY_SCIPY and HAS_ONNX_RUNTIME, "requires numpy/scipy and onnxruntime")
    def test_parallel_beat_chunking_bit_exact_and_cpu_arena_enabled(self):
        with tempfile.TemporaryDirectory(prefix="analyze-par-") as tmp:
            mdir = Path(tmp)
            model_path = mdir / "beat-live.onnx"
            beat_sha = _write_synthetic_beat_onnx(model_path, dual_output=False)
            (mdir / "sha256.json").write_text(
                json.dumps({"files": {"beat-live.onnx": {"sha256": beat_sha}}}),
                encoding="utf-8",
            )
            seen_arena: list[bool] = []
            orig_sess = onnxruntime.InferenceSession

            def _capture_sess(path_str, *args, **kwargs):
                opts = kwargs.get("sess_options")
                if opts is not None:
                    seen_arena.append(bool(opts.enable_cpu_mem_arena))
                return orig_sess(path_str, *args, **kwargs)

            with patch.object(onnxruntime, "InferenceSession", side_effect=_capture_sess):
                sess = analyze._create_ort_session(model_path)
            self.assertEqual(seen_arena, [True])

            rng = np.random.default_rng(7)
            mel = rng.standard_normal((2400, 128), dtype=np.float32)
            with patch.dict(os.environ, {"ANALYZE_PARALLEL_WORKERS": "1"}, clear=False):
                seq = analyze.infer_beat_onnx_chunked(sess, mel, window_frames=1000, hop_frames=500)
            with patch.dict(os.environ, {"ANALYZE_PARALLEL_WORKERS": "2"}, clear=False):
                par = analyze.infer_beat_onnx_chunked(sess, mel, window_frames=1000, hop_frames=500)
            self.assertEqual(seq.shape, par.shape)
            self.assertEqual(float(np.max(np.abs(seq - par))), 0.0)


if __name__ == "__main__":
    unittest.main()
