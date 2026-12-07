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
    import librosa  # noqa: F401
    import numpy as np

    HAS_LIBROSA = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_LIBROSA = False

ANALYZE_PATH = Path(__file__).resolve().parents[2] / "editing" / "analyze.py"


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

    fake_np = types.ModuleType("numpy")
    fake_np.float32 = float
    fake_np.ndarray = object
    fake_np.array = lambda *_a, **_kw: _DummyArray()
    fake_np.roll = lambda arr, *_a, **_kw: arr
    fake_np.stack = lambda *_a, **_kw: _DummyArray()
    fake_librosa = types.ModuleType("librosa")

    prev_np = sys.modules.get("numpy")
    prev_librosa = sys.modules.get("librosa")
    sys.modules["numpy"] = fake_np
    sys.modules["librosa"] = fake_librosa
    try:
        spec = importlib.util.spec_from_file_location("tested_editing_analyze_stub", ANALYZE_PATH)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module
    finally:
        if prev_np is None:
            sys.modules.pop("numpy", None)
        else:
            sys.modules["numpy"] = prev_np
        if prev_librosa is None:
            sys.modules.pop("librosa", None)
        else:
            sys.modules["librosa"] = prev_librosa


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

    @unittest.skipUnless(HAS_LIBROSA, "librosa/numpy required (run with backend/.venv/bin/python)")
    def test_estimate_key_from_chroma_invalid_and_flat_inputs(self):
        self.assertEqual(analyze.estimate_key_from_chroma(None), (None, 0.0))
        self.assertEqual(analyze.estimate_key_from_chroma(np.zeros((12, 0), dtype=np.float32)), (None, 0.0))
        self.assertEqual(analyze.estimate_key_from_chroma(np.zeros((10, 5), dtype=np.float32)), (None, 0.0))
        self.assertEqual(analyze.estimate_key_from_chroma(np.ones((12, 10), dtype=np.float32)), (None, 0.0))

    @unittest.skipUnless(HAS_LIBROSA, "librosa/numpy required (run with backend/.venv/bin/python)")
    def test_estimate_key_from_chroma_identifies_major_and_minor_templates(self):
        c_maj_chroma = np.repeat(analyze._KS_MAJOR[:, None], 20, axis=1)
        key, conf = analyze.estimate_key_from_chroma(c_maj_chroma)
        self.assertEqual(key, "C major")
        self.assertGreaterEqual(conf, 0.99)

        a_min_chroma = np.repeat(np.roll(analyze._KS_MINOR, 9)[:, None], 20, axis=1)
        key_min, conf_min = analyze.estimate_key_from_chroma(a_min_chroma)
        self.assertEqual(key_min, "A minor")
        self.assertGreaterEqual(conf_min, 0.99)

        ambiguous = np.array([1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0], dtype=np.float32)[:, None]
        key_weak, conf_weak = analyze.estimate_key_from_chroma(ambiguous)
        self.assertIsNone(key_weak)
        self.assertLess(conf_weak, 0.45)


@unittest.skipUnless(HAS_LIBROSA, "librosa/numpy required (run with backend/.venv/bin/python)")
class TestAnalyzePipelines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="test-analyze-")
        root = Path(cls.tmpdir.name)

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
        cls.tmpdir.cleanup()

    def test_analyze_file_schema_invariants_and_determinism(self):
        first = analyze.analyze_file(self.mid_path, hint_bpm=120.0, meter=4)
        second = analyze.analyze_file(self.mid_path, hint_bpm=120.0, meter=4)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

        expected_keys = {
            "bpm",
            "pulseBpm",
            "meter",
            "keyScale",
            "keyConfidence",
            "durationSec",
            "beats",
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
        self.assertEqual(fast["meter"], 7)

        low_meter = analyze.analyze_file(self.short_path, hint_bpm=10.0, meter=1)
        self.assertEqual(low_meter["meter"], 2)
        self.assertTrue(45.0 <= low_meter["bpm"] <= 240.0)

        auto_bpm = analyze.analyze_file(self.mid_path, hint_bpm=None, meter=4)
        self.assertTrue(115.0 <= auto_bpm["bpm"] <= 125.0)
        self.assertEqual(auto_bpm["keyScale"], "C major")

        with self.assertRaises(ValueError):
            analyze.analyze_file(self.empty_path)
        with self.assertRaises(ValueError):
            analyze.analyze_highlight(self.empty_path)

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
            env = {**os.environ, "NUMBA_CACHE_DIR": cache_dir}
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
            # so beat.__trim_beats receives a different process-local LLVM symbol counter.
            req = json.dumps({"id": "p", "path": self.short_path, "bpm": 120, "meter": 4}) + "\n"
            res_a = subprocess.run(
                [sys.executable, str(ANALYZE_PATH)],
                input=req,
                capture_output=True,
                text=True,
                env={**os.environ, "NUMBA_CACHE_DIR": cache_a},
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
                env={**os.environ, "NUMBA_CACHE_DIR": cache_b},
                timeout=45,
                check=False,
            )
            self.assertEqual(res_b.returncode, 0, res_b.stderr)

            # Splice cache_b's guf-beat.__trim_beats wrapper onto cache_a's kernel (exact SIGSEGV state).
            guf_files = list(Path(cache_b).rglob("guf-beat.__trim_beats-*.nbc"))
            self.assertTrue(guf_files, "Expected cached guf-beat.__trim_beats wrapper")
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
                env={**os.environ, "NUMBA_CACHE_DIR": cache_a},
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
                    "import librosa, sys; y, sr = librosa.load(sys.argv[1], sr=22050, mono=True); librosa.beat.beat_track(y=y, sr=sr, trim=False)",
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
        if HAS_LIBROSA:
            _, cls.wav_bytes = _synthesize_musical_track(12.0, bpm=120.0, loud_window=(4.0, 10.0))
        else:
            cls.wav_bytes = b"RIFF0000WAVE"

    def test_lifespan_startup_and_shutdown(self):
        events = iter([{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}])
        sent: list[dict] = []

        async def receive():
            return next(events)

        async def send(ev):
            sent.append(ev)

        asyncio.run(analyze.app({"type": "lifespan"}, receive, send))
        self.assertEqual(
            [e["type"] for e in sent],
            ["lifespan.startup.complete", "lifespan.shutdown.complete"],
        )

    def test_health_and_bearer_auth_enforcement(self):
        with patch.dict(os.environ, {"ACESTEP_API_KEY": "secret-token"}, clear=False):
            status, headers, body = asyncio.run(_asgi_request("GET", "/health"))
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("content-type"), "application/json")
            self.assertEqual(json.loads(body), {"ok": True, "service": "analyze"})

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
            if HAS_LIBROSA:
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

    def test_highlight_route_and_error_responses(self):
        with patch.dict(os.environ, {"ACESTEP_API_KEY": ""}, clear=False):
            st_404_method, _, _ = asyncio.run(_asgi_request("GET", "/rhythm"))
            self.assertEqual(st_404_method, 404)
            st_404_path, _, _ = asyncio.run(_asgi_request("POST", "/unknown", body=self.wav_bytes))
            self.assertEqual(st_404_path, 404)

            st_empty, _, err_empty = asyncio.run(_asgi_request("POST", "/rhythm", body=b""))
            self.assertEqual(st_empty, 400)
            self.assertEqual(json.loads(err_empty), {"error": "Empty audio body"})

            st_bad_opts, _, err_opts = asyncio.run(
                _asgi_request(
                    "POST",
                    "/highlight",
                    body=self.wav_bytes,
                    headers={"x-analyze-options": "!!!not-base64!!!"},
                )
            )
            self.assertEqual(st_bad_opts, 400)
            self.assertEqual(json.loads(err_opts), {"error": "Invalid x-analyze-options header"})

            opts = base64.b64encode(json.dumps({"targetSec": 18, "bpm": 120, "peakBins": 24}).encode()).decode("ascii")
            if HAS_LIBROSA:
                st_hi, _, raw_hi = asyncio.run(
                    _asgi_request("POST", "/highlight", body=self.wav_bytes, headers={"x-analyze-options": opts})
                )
                self.assertEqual(st_hi, 200)
                hi = json.loads(raw_hi)
                self.assertEqual(set(hi.keys()), {"startSec", "endSec", "durationSec", "bpm", "score", "peaks"})
                self.assertEqual(hi["bpm"], 120.0)
                self.assertEqual(len(hi["peaks"]), 24)

                st_err, _, raw_err = asyncio.run(_asgi_request("POST", "/rhythm", body=b"not-a-valid-audio-stream"))
                self.assertEqual(st_err, 500)
                self.assertIn("error", json.loads(raw_err))
            else:
                stub_hi = {"startSec": 0.0, "endSec": 12.0, "durationSec": 12.0, "bpm": 120.0, "score": 0.8, "peaks": [0.5] * 24}
                with patch.object(analyze, "_run_payload", return_value=stub_hi) as runner:
                    st_hi, _, raw_hi = asyncio.run(
                        _asgi_request("POST", "/highlight", body=self.wav_bytes, headers={"x-analyze-options": opts})
                    )
                self.assertEqual(st_hi, 200)
                self.assertEqual(json.loads(raw_hi), stub_hi)
                runner.assert_called_once_with("highlight", self.wav_bytes, {"targetSec": 18, "bpm": 120, "peakBins": 24})

                with patch.object(analyze, "_run_payload", side_effect=ValueError("corrupt")):
                    st_err, _, raw_err = asyncio.run(_asgi_request("POST", "/rhythm", body=b"bad"))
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
            if HAS_LIBROSA:
                with patch.object(analyze.sys, "stdin", fake_in), patch.object(analyze.sys, "stdout", fake_out):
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


if __name__ == "__main__":
    unittest.main()
