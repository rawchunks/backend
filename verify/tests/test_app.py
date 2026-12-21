"""Offline pytest suite for backend/verify/app.py and backend/verify/export.py."""
from __future__ import annotations

import asyncio
import io
import json
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.io import wavfile

VERIFY_DIR = Path(__file__).resolve().parents[1]
if str(VERIFY_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFY_DIR))

import app as verify_app  # noqa: E402
import export as verify_export  # noqa: E402

TEST_API_KEY = "test-verify-secret-key"
TEST_AUTH_HEADERS = {"Authorization": f"Bearer {TEST_API_KEY}"}


def _enable_auth(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    monkeypatch.setenv("ACESTEP_API_KEY", TEST_API_KEY)
    return dict(TEST_AUTH_HEADERS)


def _wav24_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0)
    scaled = np.round(clipped * 8388607.0).astype("<i4")
    raw = scaled.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(3)
        wf.setframerate(sr)
        wf.writeframes(raw)
    return buf.getvalue()


def _wav_float32_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    wavfile.write(buf, sr, np.asarray(samples, dtype=np.float32))
    return buf.getvalue()


def _wav_bytes(samples: np.ndarray, sr: int = 16000, channels: int = 1) -> bytes:
    arr = np.asarray(samples, dtype=np.float32)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _dry_vocal_signal(duration_sec: float, sr: int = 16000, f0: float = 220.0) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sr)), dtype=np.float32) / float(sr)
    vibrato = 1.0 + 0.015 * np.sin(2.0 * np.pi * 5.5 * t)
    phase = 2.0 * np.pi * np.cumsum(f0 * vibrato) / float(sr)
    signal = (
        0.55 * np.sin(phase)
        + 0.25 * np.sin(2.0 * phase)
        + 0.12 * np.sin(3.0 * phase)
        + 0.05 * np.sin(5.0 * phase)
    )
    return (signal * 0.6).astype(np.float32)


def _accompanied_mix_signal(duration_sec: float, sr: int = 16000) -> np.ndarray:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(7)
    vocal = _dry_vocal_signal(duration_sec, sr=sr, f0=261.63) * 0.35
    sub_bass = 0.55 * np.sin(2.0 * np.pi * 55.0 * t) + 0.35 * np.sin(2.0 * np.pi * 75.0 * t)
    hi_hat = 0.35 * np.sin(2.0 * np.pi * 6200.0 * t) * (0.5 + 0.5 * np.sign(np.sin(2.0 * np.pi * 8.0 * t)))
    noise = rng.normal(0.0, 0.18, size=n).astype(np.float32)
    mix = vocal + sub_bass + hi_hat + noise
    peak = float(np.max(np.abs(mix)))
    return (mix / max(peak, 1e-6) * 0.9).astype(np.float32)


def _unit_vec(seed: int, dim: int = verify_app.EMBED_DIM) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    return vec / np.linalg.norm(vec)


class _StubVad:
    """Energy-based deterministic VAD stub mimicking Silero 512-sample frame probabilities."""

    def __init__(self, rms_threshold: float = 0.02) -> None:
        self.rms_threshold = rms_threshold
        self.calls = 0

    def frame_probabilities(self, audio: np.ndarray, sr: int = 16000) -> list[float]:
        assert sr == 16000
        self.calls += 1
        win = verify_app.VAD_WINDOW_SAMPLES
        probs: list[float] = []
        for offset in range(0, int(audio.shape[0]), win):
            chunk = audio[offset : offset + win]
            rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
            probs.append(0.92 if rms >= self.rms_threshold else 0.02)
        return probs


class _StubEncoder:
    """Deterministic 192-d speaker encoder stub keyed by dominant frequency or fixed vector."""

    def __init__(self, fixed: np.ndarray | None = None) -> None:
        self.fixed = fixed
        self.seen_lengths: list[int] = []

    def embed(self, windows: list[np.ndarray]) -> np.ndarray:
        rows: list[np.ndarray] = []
        for w in windows:
            self.seen_lengths.append(int(w.shape[0]))
            if self.fixed is not None:
                rows.append(self.fixed.copy())
            else:
                vec = _unit_vec(int(round(float(np.mean(np.abs(w))) * 1000)) + 11)
                rows.append(vec)
        return verify_app.l2_normalize(np.stack(rows, axis=0))


class _StubSpoof:
    def __init__(self, score: float = 0.95) -> None:
        self.score = score
        self.last_input: np.ndarray | None = None

    def score_bonafide(self, audio: np.ndarray) -> float:
        emph = verify_app.preemphasis(audio, verify_app.SPECTRA_PREEMPH_COEFF)
        win = verify_app.pad_fixed(emph, verify_app.SPECTRA_WINDOW_SAMPLES)
        assert win.shape == (verify_app.SPECTRA_WINDOW_SAMPLES,)
        self.last_input = win.copy()
        return self.score


class _StubWatermark:
    def __init__(self, prob: float = 0.97, code: int = 0xA123) -> None:
        self.prob = prob
        self.code = code
        self.last_samples = 0

    def detect(self, audio: np.ndarray, threshold: float = 0.5) -> tuple[float, list[int]]:
        self.last_samples = int(audio.shape[0])
        bits = [(self.code >> (15 - i)) & 1 for i in range(16)]
        return self.prob, bits


_DEFAULT_NAP: Any = object()


def _identity_nap() -> np.ndarray:
    return np.eye(verify_app.EMBED_DIM, dtype=np.float32)


def _build_client(
    *,
    vad: Any = None,
    encoder: Any = None,
    spoof: Any = None,
    watermark: Any = None,
    nap_matrix: Any = _DEFAULT_NAP,
    commercial_clean: bool = True,
) -> TestClient:
    registry = verify_app.ModelRegistry(
        vad=vad if vad is not None else _StubVad(),
        encoder=encoder if encoder is not None else _StubEncoder(_unit_vec(1)),
        spoof=spoof if spoof is not None else _StubSpoof(0.95),
        watermark=watermark if watermark is not None else _StubWatermark(0.97, 0xA123),
        encoder_name="redimnet2-clean",
        encoder_variant="clean",
        commercial_clean=commercial_clean,
        dim=192,
        nap_matrix=_identity_nap() if nap_matrix is _DEFAULT_NAP else nap_matrix,
    )
    application = verify_app.create_app(registry=registry)
    return TestClient(application)


# ---------------------------------------------------------------------------
# Health & Auth Tests
# ---------------------------------------------------------------------------


def test_health_ready_without_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ACESTEP_API_KEY", "secret-token-123")
    with _build_client() as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body == {
            "ok": True,
            "models": {"vad": True, "encoder": True, "spoof": True, "watermark": True},
            "encoder": "redimnet2-clean",
            "encoder_variant": "clean",
            "commercial_clean": True,
            "nap_applied": True,
            "dim": 192,
        }
        raw_text = res.text
        for forbidden_leak in ("/app/", ".onnx", ".npy", ".pth"):
            assert forbidden_leak not in raw_text


def test_health_unready_returns_503() -> None:
    registry = verify_app.ModelRegistry(vad=_StubVad(), encoder=None, spoof=None, watermark=None)
    application = verify_app.create_app(registry=registry)
    with TestClient(application) as client:
        res = client.get("/health")
        assert res.status_code == 503
        body = res.json()
        assert body["ok"] is False
        assert body["models"] == {"vad": True, "encoder": False, "spoof": False, "watermark": False}
        assert body["nap_applied"] is False


def test_missing_nap_or_non_clean_registry_fails_closed_on_health_and_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = _enable_auth(monkeypatch)
    wav = _wav_bytes(_dry_vocal_signal(5.0))
    ref_json = json.dumps([_unit_vec(1).tolist()])

    for kw in ({"nap_matrix": None}, {"commercial_clean": False}):
        with _build_client(**kw) as client:
            health = client.get("/health")
            assert health.status_code == 503
            h_body = health.json()
            assert h_body["ok"] is False
            if kw.get("nap_matrix") is None and "nap_matrix" in kw:
                assert h_body["nap_applied"] is False
            if kw.get("commercial_clean") is False:
                assert h_body["commercial_clean"] is False

            assert client.post(
                "/embed",
                headers=headers,
                files={"file": ("v.wav", wav, "audio/wav")},
            ).status_code == 503
            assert client.post(
                "/liveness",
                headers=headers,
                files={"file": ("v.wav", wav, "audio/wav")},
                data={"reference_embeddings": ref_json},
            ).status_code == 503
            assert client.post(
                "/verify/orthogonal",
                headers=headers,
                files={"file": ("v.wav", wav, "audio/wav")},
                data={"reference_embeddings": ref_json},
            ).status_code == 503


def test_auth_enforced_with_constant_time_bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ACESTEP_API_KEY", "super-secret-key")
    wav = _wav_bytes(_dry_vocal_signal(5.0))
    with _build_client() as client:
        res_missing = client.post("/embed", files={"file": ("v.wav", wav, "audio/wav")})
        assert res_missing.status_code == 401

        res_wrong = client.post(
            "/embed",
            headers={"Authorization": "Bearer wrong-key"},
            files={"file": ("v.wav", wav, "audio/wav")},
        )
        assert res_wrong.status_code == 401

        res_ok = client.post(
            "/embed",
            headers={"Authorization": "Bearer super-secret-key"},
            files={"file": ("v.wav", wav, "audio/wav")},
        )
        assert res_ok.status_code == 200


def test_auth_fails_closed_with_503_when_api_key_unset_or_blank(monkeypatch: pytest.MonkeyPatch) -> None:
    wav = _wav_bytes(_dry_vocal_signal(3.0))
    live_vec = _unit_vec(1)
    for raw_key in (None, "", "   "):
        if raw_key is None:
            monkeypatch.delenv("ACESTEP_API_KEY", raising=False)
        else:
            monkeypatch.setenv("ACESTEP_API_KEY", raw_key)
        with _build_client() as client:
            assert client.post("/embed", files={"file": ("v.wav", wav, "audio/wav")}).status_code == 503
            assert client.post(
                "/liveness",
                files={"file": ("v.wav", wav, "audio/wav")},
                data={"reference_embeddings": json.dumps([live_vec.tolist()])},
            ).status_code == 503
            assert client.post(
                "/watermark/detect",
                files={"file": ("v.wav", wav, "audio/wav")},
            ).status_code == 503


# ---------------------------------------------------------------------------
# DSP & Preprocessing Unit Tests
# ---------------------------------------------------------------------------


def test_spectra_preemphasis_and_pad_fixed_exact_contract() -> None:
    x = np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float32)
    y = verify_app.preemphasis(x, 0.97)
    assert y[0] == x[0]
    assert np.allclose(y[1:], x[1:] - 0.97 * x[:-1])

    short = np.arange(1000, dtype=np.float32)
    tiled = verify_app.pad_fixed(short, 64600)
    assert tiled.shape == (64600,)
    assert np.array_equal(tiled[:1000], short)
    assert np.array_equal(tiled[1000:2000], short)

    long_x = np.arange(100000, dtype=np.float32)
    trunc = verify_app.pad_fixed(long_x, 64600)
    assert trunc.shape == (64600,)
    assert np.array_equal(trunc, long_x[:64600])


def test_silero_vad_hysteresis_segments_and_silence_gap() -> None:
    # 512 samples = 32ms per frame at 16 kHz.
    # 20 speech frames (~640ms), 15 silence frames (~480ms > 300ms), 20 speech frames (~640ms).
    probs = [0.05] * 5 + [0.85] * 20 + [0.05] * 15 + [0.85] * 20 + [0.05] * 5
    total = len(probs) * 512
    segs = verify_app.extract_speech_segments(
        probs,
        total,
        threshold=0.40,
        min_speech_duration_ms=250,
        min_silence_duration_ms=300,
        speech_pad_ms=30,
    )
    assert len(segs) == 2
    assert segs[0][1] < segs[1][0]


def test_accompaniment_ratio_separates_dry_vocal_from_mix() -> None:
    dry = _dry_vocal_signal(5.0)
    mix = _accompanied_mix_signal(5.0)
    dry_ratio = verify_app.compute_accompaniment_ratio(dry)
    mix_ratio = verify_app.compute_accompaniment_ratio(mix)
    assert dry_ratio < 0.15
    assert mix_ratio > 0.30


def test_decode_audio_stereo_48k_resamples_to_16k_mono() -> None:
    left = _dry_vocal_signal(2.0, sr=48000)
    right = _dry_vocal_signal(2.0, sr=48000, f0=330.0)
    stereo = np.stack([left, right], axis=1)
    wav = _wav_bytes(stereo, sr=48000, channels=2)
    decoded = verify_app.decode_audio_16k_mono(wav)
    assert decoded.ndim == 1
    assert decoded.dtype == np.float32
    assert abs(decoded.shape[0] - 32000) <= 64
    assert decoded.flags.writeable
    assert float(np.sqrt(np.mean(decoded * decoded))) > 0.1


def test_decode_audio_16k_mono_preserves_signal_energy() -> None:
    src = _dry_vocal_signal(2.0, sr=16000)
    wav = _wav_bytes(src, sr=16000, channels=1)
    decoded = verify_app.decode_audio_16k_mono(wav)
    assert decoded.shape == src.shape
    assert decoded.flags.writeable
    assert np.allclose(decoded, src, atol=1e-3)


def test_zero_soundfile_wav_decoding_supports_pcm24_float32_and_rejects_corrupt() -> None:
    assert not hasattr(verify_app, "sf")
    assert not hasattr(verify_app, "subprocess")

    src = _dry_vocal_signal(1.5, sr=16000)
    decoded_24 = verify_app.decode_audio_16k_mono(_wav24_bytes(src, sr=16000))
    assert decoded_24.shape == src.shape
    assert decoded_24.dtype == np.float32
    assert np.allclose(decoded_24, src, atol=1e-4)

    decoded_f32 = verify_app.decode_audio_16k_mono(_wav_float32_bytes(src, sr=48000), max_sec=0.5)
    assert decoded_f32.dtype == np.float32
    assert abs(decoded_f32.shape[0] - 8000) <= 32

    with pytest.raises(ValueError):
        verify_app.decode_audio_16k_mono(b"not-a-valid-wav-payload")


def test_bits_to_code_matches_msb_first_contract() -> None:
    # Matches worker-watermark: bits[i] = (code >> (15 - i)) & 1, top 4 bits 0b1010 (0xA000)
    expected_code = 0xA02A  # 0b1010_0000_0010_1010 = 41002
    bits = [(expected_code >> (15 - i)) & 1 for i in range(16)]
    assert bits[:4] == [1, 0, 1, 0]
    assert verify_app.bits_to_code(bits) == expected_code


def test_silero_vad_onnx_wrapper_passes_64_sample_context_and_state() -> None:
    recorded_inputs: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []

    class _FakeOrtSession:
        def run(self, _outputs, feeds):
            recorded_inputs.append(
                (tuple(feeds["input"].shape), tuple(feeds["state"].shape), int(feeds["sr"]))
            )
            return [np.array([[0.8]], dtype=np.float32), feeds["state"]]

    vad = object.__new__(verify_app.SileroVadOnnx)
    vad._session = _FakeOrtSession()  # type: ignore[attr-defined]
    probs = vad.frame_probabilities(np.ones(1024, dtype=np.float32), sr=16000)
    assert len(probs) == 2
    assert all(shape == (1, 576) and state_shape == (2, 1, 128) and sr == 16000 for shape, state_shape, sr in recorded_inputs)


# ---------------------------------------------------------------------------
# Endpoint Tests: /embed, /liveness, /watermark/detect
# ---------------------------------------------------------------------------


def test_embed_dry_vocal_returns_unit_192d_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _enable_auth(monkeypatch)
    # 6.0s dry vocal surrounded by 1.0s silence on each end -> active_sec ~6.0s -> 2 windows (4s, hop 2s)
    silence = np.zeros(16000, dtype=np.float32)
    vocal = _dry_vocal_signal(6.0)
    wav = _wav_bytes(np.concatenate([silence, vocal, silence]))
    encoder = _StubEncoder(_unit_vec(10))

    with _build_client(encoder=encoder) as client:
        res = client.post(
            "/embed",
            headers=headers,
            files={"file": ("acapella.wav", wav, "audio/wav")},
            data={"window_sec": "4.0", "hop_sec": "2.0", "min_active_sec": "4.0"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["encoder"] == "redimnet2-clean"
        assert body["needs_isolation"] is False
        assert 5.5 <= body["active_sec"] <= 6.5
        assert 7.9 <= body["total_sec"] <= 8.1
        assert len(body["embeddings"]) >= 2
        for emb in body["embeddings"]:
            assert len(emb) == 192
            norm = float(np.linalg.norm(np.asarray(emb, dtype=np.float32)))
            assert abs(norm - 1.0) < 1e-4


def test_embed_accompanied_track_flags_needs_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _enable_auth(monkeypatch)
    wav = _wav_bytes(_accompanied_mix_signal(5.0))
    with _build_client() as client:
        res = client.post("/embed", headers=headers, files={"file": ("mix.wav", wav, "audio/wav")})
        assert res.status_code == 200
        body = res.json()
        assert body["needs_isolation"] is True
        assert body["accompaniment_ratio"] >= 0.25


def test_embed_short_active_vocal_returns_empty_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _enable_auth(monkeypatch)
    wav = _wav_bytes(_dry_vocal_signal(1.5))
    with _build_client() as client:
        res = client.post(
            "/embed",
            headers=headers,
            files={"file": ("short.wav", wav, "audio/wav")},
            data={"min_active_sec": "4.0"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["active_sec"] < 4.0
        assert body["embeddings"] == []


def test_liveness_pass_borderline_fail_and_spoof_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _enable_auth(monkeypatch)
    live_vec = _unit_vec(100)
    orth_vec = _unit_vec(200)
    orth_vec = orth_vec - float(np.dot(orth_vec, live_vec)) * live_vec
    orth_vec = orth_vec / np.linalg.norm(orth_vec)

    # Exact cosine 0.42 between live_vec and borderline_vec
    borderline_vec = 0.42 * live_vec + np.sqrt(1.0 - 0.42 * 0.42) * orth_vec
    borderline_vec = borderline_vec / np.linalg.norm(borderline_vec)

    wav = _wav_bytes(_dry_vocal_signal(5.0))

    # 1. Bona fide + same speaker -> pass
    with _build_client(encoder=_StubEncoder(live_vec), spoof=_StubSpoof(0.94)) as client:
        res = client.post(
            "/liveness",
            headers=headers,
            files={"file": ("live.wav", wav, "audio/wav")},
            data={
                "reference_embeddings": json.dumps([live_vec.tolist()]),
                "pass_threshold": "0.55",
                "borderline_threshold": "0.35",
                "spoof_threshold": "0.50",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["bona_fide"] is True
        assert body["spoof_score"] == pytest.approx(0.94, abs=1e-3)
        assert body["raw_cosine"] == pytest.approx(1.0, abs=1e-3)
        assert body["speaker_score"] == pytest.approx(1.0, abs=1e-3)
        assert body["band"] == "pass"

    # 2. Bona fide + borderline cosine -> borderline
    with _build_client(encoder=_StubEncoder(live_vec), spoof=_StubSpoof(0.88)) as client:
        res = client.post(
            "/liveness",
            headers=headers,
            files={"file": ("live.wav", wav, "audio/wav")},
            data={
                "reference_embeddings": json.dumps([borderline_vec.tolist()]),
                "pass_threshold": "0.55",
                "borderline_threshold": "0.35",
                "spoof_threshold": "0.50",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["bona_fide"] is True
        assert body["raw_cosine"] == pytest.approx(0.42, abs=1e-3)
        assert body["band"] == "borderline"

    # 3. Spoof detected even with identical speaker vector -> fail!
    with _build_client(encoder=_StubEncoder(live_vec), spoof=_StubSpoof(0.12)) as client:
        res = client.post(
            "/liveness",
            headers=headers,
            files={"file": ("spoof.wav", wav, "audio/wav")},
            data={
                "reference_embeddings": json.dumps([live_vec.tolist()]),
                "spoof_threshold": "0.50",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["bona_fide"] is False
        assert body["band"] == "fail"


def test_liveness_uas_norm_calibration_with_cohort(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _enable_auth(monkeypatch)
    live_vec = _unit_vec(1)
    # Build 20 impostor cohort vectors weakly correlated with live_vec
    cohort = [_unit_vec(1000 + i).tolist() for i in range(20)]
    wav = _wav_bytes(_dry_vocal_signal(5.0))

    with _build_client(encoder=_StubEncoder(live_vec), spoof=_StubSpoof(0.96)) as client:
        res = client.post(
            "/liveness",
            headers=headers,
            files={"file": ("live.wav", wav, "audio/wav")},
            data={
                "reference_embeddings": json.dumps([live_vec.tolist()]),
                "cohort_embeddings": json.dumps(cohort),
                "pass_threshold": "2.5",
                "borderline_threshold": "1.5",
                "spoof_threshold": "0.5",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["bona_fide"] is True
        assert body["raw_cosine"] == pytest.approx(1.0, abs=1e-3)
        assert body["speaker_score"] > 5.0  # Strong z-score above impostor cohort
        assert body["band"] == "pass"


def test_liveness_rejects_silent_audio_and_zeroes_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_auth(monkeypatch)
    silent = np.zeros(16000 * 5, dtype=np.float32)
    wav = _wav_bytes(silent)

    # Verify _run_liveness zeroes caller-supplied ref_embeddings in-place
    ref = np.stack([_unit_vec(5)], axis=0)
    cohort = np.stack([_unit_vec(6), _unit_vec(7)], axis=0)
    registry = verify_app.ModelRegistry(
        vad=_StubVad(),
        encoder=_StubEncoder(_unit_vec(5)),
        spoof=_StubSpoof(0.99),
        watermark=_StubWatermark(),
        nap_matrix=_identity_nap(),
    )
    out = verify_app._run_liveness(
        registry,
        wav,
        ref,
        cohort,
        pass_threshold=2.5,
        borderline_threshold=1.5,
        spoof_threshold=0.5,
        min_active_sec=2.0,
        window_sec=4.0,
        hop_sec=2.0,
        vad_threshold=0.40,
        min_silence_ms=300,
    )
    assert out["band"] == "fail"
    assert out["active_sec"] == 0.0
    assert np.all(ref == 0.0)
    assert np.all(cohort == 0.0)


def test_liveness_validates_bad_reference_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _enable_auth(monkeypatch)
    wav = _wav_bytes(_dry_vocal_signal(3.0))
    with _build_client() as client:
        res_empty = client.post(
            "/liveness",
            headers=headers,
            files={"file": ("live.wav", wav, "audio/wav")},
            data={"reference_embeddings": "[]"},
        )
        assert res_empty.status_code == 400

        res_dim = client.post(
            "/liveness",
            headers=headers,
            files={"file": ("live.wav", wav, "audio/wav")},
            data={"reference_embeddings": json.dumps([[0.1] * 64])},
        )
        assert res_dim.status_code == 400


def test_watermark_detect_truncates_to_sample_sec_and_reconstructs_code(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _enable_auth(monkeypatch)
    wm_stub = _StubWatermark(prob=0.985, code=0xA4F9)
    wav = _wav_bytes(_dry_vocal_signal(15.0))

    with _build_client(watermark=wm_stub) as client:
        res = client.post(
            "/watermark/detect",
            headers=headers,
            files={"file": ("track.wav", wav, "audio/wav")},
            data={"sample_sec": "8.0", "threshold": "0.5"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["detected"] is True
        assert body["probability"] == pytest.approx(0.985, abs=1e-3)
        assert len(body["bits"]) == 16
        assert body["code"] == 0xA4F9
        assert wm_stub.last_samples == 8 * 16000


def test_watermark_detect_below_threshold_returns_detected_false(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _enable_auth(monkeypatch)
    wm_stub = _StubWatermark(prob=0.12, code=0x0000)
    wav = _wav_bytes(_dry_vocal_signal(4.0))

    with _build_client(watermark=wm_stub) as client:
        res = client.post(
            "/watermark/detect",
            headers=headers,
            files={"file": ("clean.wav", wav, "audio/wav")},
            data={"sample_sec": "8.0", "threshold": "0.5"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["detected"] is False
        assert body["probability"] == pytest.approx(0.12, abs=1e-3)
        assert body["code"] == 0


def test_inference_semaphore_caps_concurrency_at_two(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_auth(monkeypatch)
    lock = threading.Lock()
    active = 0
    peak = 0

    class _SlowWatermark(_StubWatermark):
        def detect(self, audio: np.ndarray, threshold: float = 0.5) -> tuple[float, list[int]]:
            nonlocal active, peak
            with lock:
                active += 1
                if active > peak:
                    peak = active
            try:
                time.sleep(0.08)
                return super().detect(audio, threshold=threshold)
            finally:
                with lock:
                    active -= 1

    registry = verify_app.ModelRegistry(
        vad=_StubVad(),
        encoder=_StubEncoder(_unit_vec(1)),
        spoof=_StubSpoof(0.95),
        watermark=_SlowWatermark(),
        nap_matrix=_identity_nap(),
    )
    application = verify_app.create_app(registry=registry)
    assert isinstance(application.state.inference_semaphore, asyncio.Semaphore)
    assert verify_app.MAX_CONCURRENT_INFERENCE == 2
    assert application.state.inference_semaphore._value == 2

    wav = _wav_bytes(_dry_vocal_signal(2.0))

    async def _run_burst() -> list[int]:
        import httpx

        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            tasks = [
                client.post(
                    "/watermark/detect",
                    headers=TEST_AUTH_HEADERS,
                    files={"file": (f"t{i}.wav", wav, "audio/wav")},
                )
                for i in range(4)
            ]
            responses = await asyncio.gather(*tasks)
            return [r.status_code for r in responses]

    # Attach registry directly since ASGITransport does not trigger lifespan automatically
    application.state.models = registry
    statuses = asyncio.run(_run_burst())
    assert statuses == [200, 200, 200, 200]
    assert peak == 2


def test_streamed_upload_enforces_limit_and_cleans_temp_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    headers = _enable_auth(monkeypatch)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    wav = _wav_bytes(_dry_vocal_signal(2.0))

    with _build_client() as client:
        res_ok = client.post(
            "/watermark/detect",
            headers=headers,
            files={"file": ("clean.wav", wav, "audio/wav")},
        )
        assert res_ok.status_code == 200
        assert list(tmp_path.glob("verify-*")) == []

        monkeypatch.setattr(verify_app, "MAX_AUDIO_BYTES", 1024)
        res_big = client.post(
            "/watermark/detect",
            headers=headers,
            files={"file": ("big.wav", wav, "audio/wav")},
        )
        assert res_big.status_code == 413
        assert list(tmp_path.glob("verify-*")) == []


# ---------------------------------------------------------------------------
# Export Script Commercial-License & URL Contract Tests
# ---------------------------------------------------------------------------


def test_export_allows_only_commercial_safe_urls_and_blocks_nc_artifacts() -> None:
    assert not hasattr(verify_export, "ALLOWED_REDIMNET2_VARIANTS")
    assert not hasattr(verify_export, "REDIMNET2_REPO_URL")
    assert not hasattr(verify_export, "REDIMNET2_COMMIT")
    assert not hasattr(verify_export, "export_redimnet2")
    assert verify_export.CLEAN_VARIANT == "clean"
    assert verify_export.CLEAN_ENCODER_NAME == "redimnet2-clean"
    assert verify_export.ENCODER_DIM == 192
    assert set(verify_export.PINNED_MODEL_SHA256) == {"vad", "encoder", "spoof", "watermark", "nap"}
    assert (
        verify_export.PINNED_MODEL_SHA256["encoder"]
        == verify_export.REDIMNET2_CLEAN_SHA256
        == "08d75248cf1d58cbbe9b4c3628c0bac758aac579903f632bb759280ae3b86135"
    )
    assert (
        verify_export.PINNED_MODEL_SHA256["nap"]
        == verify_export.TIDYVOICE_NAP_SHA256
        == "065e9a2eac93c90a6639e3dc4e2c1f0723ca06a84d91af3b6219066cc2574143"
    )
    for digest in verify_export.PINNED_MODEL_SHA256.values():
        assert len(digest) == 64
        int(digest, 16)

    for url, digest in (
        (verify_export.SPECTRA_ONNX_URL, verify_export.SPECTRA_ONNX_SHA256),
        (verify_export.AUDIOSEAL_DETECTOR_URL, verify_export.AUDIOSEAL_DETECTOR_SHA256),
    ):
        verify_export.assert_commercial_safe_url(url)
        assert "/resolve/main/" not in url
        assert "/resolve/master/" not in url
        assert len(digest) == 64
        int(digest, 16)

    assert len(verify_export.SILERO_VAD_SHA256) == 64
    int(verify_export.SILERO_VAD_SHA256, 16)

    forbidden_urls = [
        "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b6-vox2-lm.pt",
        "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b3-vox2-lm.pt",
        "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b6-vb2+vox2+cnc2_v0-lm.pt",
        "https://example.com/voxceleb2/speaker.pt",
        "https://example.com/tidyvoicex/nap.npy",
        "https://huggingface.co/diarizeapp/redimnet2-b6-multi-onnx/resolve/main/model.onnx",
        "https://huggingface.co/lab260/redimnet2-plus/resolve/main/model.pt",
        "https://huggingface.co/lab260/AASIST3/resolve/main/model.safetensors",
        "https://huggingface.co/JYP2024/Wedefense_ASV2025_WavLM_Base_Pruning/resolve/main/model.pt",
        "https://huggingface.co/lab260/Spectra-AASIST3/resolve/main/spectra-aasist3.onnx",
        "https://huggingface.co/facebook/audioseal/resolve/main/detector_base.pth",
        "http://insecure.example.com/model.onnx",
    ]
    for bad_url in forbidden_urls:
        with pytest.raises(ValueError):
            verify_export.assert_commercial_safe_url(bad_url)


def test_export_download_file_verifies_sha256_and_fails_closed_on_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import hashlib

    payload = b"rawchunks-verified-model-payload"
    good_sha = hashlib.sha256(payload).hexdigest()
    bad_sha = "0" * 64

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()
            return False

    monkeypatch.setattr(verify_export.urllib.request, "urlopen", lambda _req, timeout=300: _FakeResp(payload))

    pinned_url = f"https://huggingface.co/facebook/audioseal/resolve/{verify_export.AUDIOSEAL_COMMIT}/detector_base.pth"
    ok_dest = tmp_path / "good.pth"
    out = verify_export.download_file(pinned_url, ok_dest, expected_sha256=good_sha)
    assert out == ok_dest
    assert ok_dest.read_bytes() == payload

    bad_dest = tmp_path / "tampered.pth"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_export.download_file(pinned_url, bad_dest, expected_sha256=bad_sha)
    assert not bad_dest.exists()
    assert not bad_dest.with_suffix(".pth.part").exists()

    with pytest.raises(ValueError, match="64-character hex"):
        verify_export.download_file(pinned_url, bad_dest, expected_sha256="not-a-hash")


def test_decode_flac_and_mp3_bytes_files_and_endpoints_with_max_sec(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import dsp

    headers = _enable_auth(monkeypatch)
    sr = 48000
    left = _dry_vocal_signal(6.0, sr=sr, f0=220.0)
    right = _dry_vocal_signal(6.0, sr=sr, f0=220.0)
    stereo = np.stack([left, right], axis=0)
    flac_bytes = dsp.encode_flac(stereo, sr)
    mp3_bytes = dsp.encode_mp3(stereo, sr, 192)

    # 1. In-memory and file-path decoding (regardless of temp suffix), plus max_sec truncation
    for ext, payload, mime in (
        ("flac", flac_bytes, "audio/flac"),
        ("mp3", mp3_bytes, "audio/mpeg"),
    ):
        decoded_mem = verify_app.decode_audio_16k_mono(payload)
        assert decoded_mem.ndim == 1
        assert decoded_mem.dtype == np.float32
        assert decoded_mem.flags.writeable
        assert abs(decoded_mem.shape[0] - 6 * 16000) <= 1024
        assert float(np.sqrt(np.mean(decoded_mem * decoded_mem))) > 0.1

        decoded_trunc = verify_app.decode_audio_16k_mono(payload, max_sec=1.5)
        assert abs(decoded_trunc.shape[0] - int(1.5 * 16000)) <= 64

        # File path with arbitrary extension still decodes cleanly by container magic bytes
        disk_path = tmp_path / f"upload-{ext}.audio"
        disk_path.write_bytes(payload)
        decoded_file = verify_app.decode_audio_16k_mono(disk_path, max_sec=2.0)
        assert abs(decoded_file.shape[0] - 2 * 16000) <= 64

        # Live endpoint roundtrip (/embed and /watermark/detect)
        wm_stub = _StubWatermark(prob=0.96, code=0xA7B1)
        with _build_client(watermark=wm_stub) as client:
            res_emb = client.post(
                "/embed",
                headers=headers,
                files={"file": (f"vocal.{ext}", payload, mime)},
                data={"window_sec": "4.0", "hop_sec": "2.0", "min_active_sec": "4.0"},
            )
            assert res_emb.status_code == 200, f"{ext} /embed failed: {res_emb.text}"
            body = res_emb.json()
            assert body["active_sec"] >= 4.0
            assert len(body["embeddings"]) >= 1

            res_wm = client.post(
                "/watermark/detect",
                headers=headers,
                files={"file": (f"vocal.{ext}", payload, mime)},
                data={"sample_sec": "2.0", "threshold": "0.5"},
            )
            assert res_wm.status_code == 200, f"{ext} /watermark/detect failed: {res_wm.text}"
            assert res_wm.json()["detected"] is True
            assert res_wm.json()["code"] == 0xA7B1
            assert abs(wm_stub.last_samples - 2 * 16000) <= 64


def test_redimnet2_embed_micro_batches_and_matches_single_pass() -> None:
    batch_sizes: list[int] = []
    seen_inputs: list[np.ndarray] = []

    class _FakeSession:
        def run(self, _outputs: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            arr = feed["audio"]
            batch_sizes.append(int(arr.shape[0]))
            seen_inputs.append(arr)
            # Linear deterministic projection from audio stats -> 192-d vector
            means = np.mean(arr, axis=1, keepdims=True)
            stds = np.std(arr, axis=1, keepdims=True)
            idx = np.arange(1, verify_app.EMBED_DIM + 1, dtype=np.float32)[None, :]
            out = np.sin(means * idx + stds * 0.5).astype(np.float32)
            return [out]

    runner = object.__new__(verify_app.ReDimNet2Onnx)
    runner._session = _FakeSession()
    runner._input_name = "audio"

    rng = np.random.default_rng(42)
    windows = [rng.normal(0.0, 0.25, size=64000).astype(np.float32) for _ in range(14)]
    batched = runner.embed(windows)

    assert verify_app.MAX_EMBED_BATCH == 4
    assert batch_sizes == [4, 4, 4, 2]
    assert batched.shape == (14, verify_app.EMBED_DIM)
    # Verify buffers were zeroed after inference
    for buf in seen_inputs:
        assert np.all(buf == 0.0)
    # Verify exact L2-normalized parity with 1-by-1 embeddings
    singles = np.stack([runner.embed([w])[0] for w in windows], axis=0)
    np.testing.assert_allclose(batched, singles, atol=1e-6)
    norms = np.linalg.norm(batched, axis=1)
    np.testing.assert_allclose(norms, np.ones(14, dtype=np.float32), atol=1e-5)


def test_tidyvoice_nap_projection_removes_nuisance_subspace_and_preserves_unit_norm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    headers = _enable_auth(monkeypatch)
    # Build orthogonal projection P = I - u u^T removing language-nuisance axis u = e_0
    u = np.zeros((verify_app.EMBED_DIM, 1), dtype=np.float32)
    u[0, 0] = 1.0
    nap = (np.eye(verify_app.EMBED_DIM, dtype=np.float32) - (u @ u.T)).astype(np.float32)

    npy_path = tmp_path / "tidyvoice_nap.npy"
    np.save(str(npy_path), nap)
    loaded_npy = verify_app.load_nap_matrix(npy_path)
    assert loaded_npy is not None
    assert loaded_npy.shape == (192, 192)

    json_path = tmp_path / "tidyvoice_nap.json"
    json_path.write_text(json.dumps(nap.tolist()), encoding="utf-8")
    loaded_json = verify_app.load_nap_matrix(json_path)
    assert loaded_json is not None
    np.testing.assert_allclose(loaded_npy, loaded_json, atol=1e-6)

    # Same speaker speaking two languages differing strongly along nuisance axis e_0
    base = np.zeros(verify_app.EMBED_DIM, dtype=np.float32)
    base[1] = 1.0
    lang_a = np.zeros(verify_app.EMBED_DIM, dtype=np.float32)
    lang_a[0] = 0.90
    lang_a[1] = 0.43589
    lang_a /= np.linalg.norm(lang_a)

    lang_b = np.zeros(verify_app.EMBED_DIM, dtype=np.float32)
    lang_b[0] = -0.90
    lang_b[1] = 0.43589
    lang_b /= np.linalg.norm(lang_b)

    raw_no_nap, _ = verify_app.score_speaker(lang_a[None, :], lang_b[None, :], nap_matrix=None)
    assert raw_no_nap < 0.0  # Cross-lingual false rejection without NAP

    score_with_nap, cosine_with_nap = verify_app.score_speaker(lang_a[None, :], lang_b[None, :], nap_matrix=loaded_npy)
    assert score_with_nap == pytest.approx(1.0, abs=1e-4)
    assert cosine_with_nap == pytest.approx(1.0, abs=1e-4)

    # Verify /embed applies registry.nap_matrix and zeroes out nuisance component while preserving unit norm
    registry = verify_app.ModelRegistry(
        vad=_StubVad(),
        encoder=_StubEncoder(lang_a),
        spoof=_StubSpoof(0.95),
        watermark=_StubWatermark(0.05, 0),
        nap_matrix=loaded_npy,
    )
    wav = _wav_bytes(_dry_vocal_signal(5.0))
    with TestClient(verify_app.create_app(registry=registry)) as client:
        res = client.post("/embed", headers=headers, files={"file": ("v.wav", wav, "audio/wav")})
        assert res.status_code == 200
        emb = np.asarray(res.json()["embeddings"][0], dtype=np.float32)
        assert abs(float(emb[0])) < 1e-5
        assert abs(float(np.linalg.norm(emb)) - 1.0) < 1e-4


def test_orthogonal_three_gates_never_shortcut_antispoof_on_watermark_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = _enable_auth(monkeypatch)
    live_vec = _unit_vec(77)
    wav = _wav_bytes(_dry_vocal_signal(5.0))

    # Case 1: Unwatermarked spoofed audio MUST STILL run Spectra-AASIST3 and fail (no Watermark Shortcut!)
    spoof_stub = _StubSpoof(0.08)
    wm_clean = _StubWatermark(prob=0.04, code=0)
    with _build_client(encoder=_StubEncoder(live_vec), spoof=spoof_stub, watermark=wm_clean) as client:
        res = client.post(
            "/verify/orthogonal",
            headers=headers,
            files={"file": ("spoof-unwatermarked.wav", wav, "audio/wav")},
            data={"reference_embeddings": json.dumps([live_vec.tolist()])},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["orthogonal_gates"] == ["watermark", "antispoof", "speaker"]
        assert body["watermark"]["detected"] is False
        assert spoof_stub.last_input is not None
        assert body["antispoof"]["bona_fide"] is False
        assert body["speaker"]["band"] == "pass"
        assert body["passed"] is False

    # Case 2: Watermarked audio STILL runs Spectra-AASIST3 & ReDimNet2 independently and fails overall passed
    spoof_bona = _StubSpoof(0.96)
    wm_hit = _StubWatermark(prob=0.98, code=0xA321)
    with _build_client(encoder=_StubEncoder(live_vec), spoof=spoof_bona, watermark=wm_hit) as client:
        res = client.post(
            "/verify/orthogonal",
            headers=headers,
            files={"file": ("wm.wav", wav, "audio/wav")},
            data={"reference_embeddings": json.dumps([live_vec.tolist()])},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["watermark"]["detected"] is True
        assert body["watermark"]["code"] == 0xA321
        assert spoof_bona.last_input is not None
        assert body["antispoof"]["bona_fide"] is True
        assert body["speaker"]["band"] == "pass"
        assert body["passed"] is False

    # Case 3: Clean unwatermarked bona-fide matching speaker passes all 3 independent gates
    with _build_client(encoder=_StubEncoder(live_vec), spoof=_StubSpoof(0.95), watermark=_StubWatermark(0.02, 0)) as client:
        res = client.post(
            "/verify/orthogonal",
            headers=headers,
            files={"file": ("clean.wav", wav, "audio/wav")},
            data={"reference_embeddings": json.dumps([live_vec.tolist()])},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["passed"] is True
        assert body["watermark"]["detected"] is False
        assert body["antispoof"]["bona_fide"] is True
        assert body["speaker"]["band"] == "pass"


def test_unauthenticated_requests_return_401_strictly_before_422_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_auth(monkeypatch)
    with _build_client() as client:
        for path in ("/embed", "/liveness", "/watermark/detect", "/verify/orthogonal"):
            res = client.post(path)
            assert res.status_code == 401, f"{path} returned {res.status_code} instead of 401 before 422 validation"
            bad_tok = client.post(path, headers={"Authorization": "Bearer wrong-token"})
            assert bad_tok.status_code == 401, f"{path} with bad token returned {bad_tok.status_code}"


def test_redimnet2_and_spectra_aasist3_onnx_rank_errors_and_clean_encoder_loading(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """#486 guard: ReDimNet2Onnx MUST keep 'Speaker ONNX', ONLY SpectraAasist3Onnx uses 'Spectra-AASIST3 ONNX', and load_registry prefers redimnet2_clean.onnx."""
    import sys
    import types

    class _Bad3DSession:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="audio", shape=[1, 72, 100])]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.SessionOptions = lambda: types.SimpleNamespace(intra_op_num_threads=1, inter_op_num_threads=1)
    fake_ort.InferenceSession = _Bad3DSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    with pytest.raises(ValueError) as speaker_err:
        verify_app.ReDimNet2Onnx(tmp_path / "redimnet2.onnx", threads=1)
    assert "Speaker ONNX" in str(speaker_err.value)
    assert "Spectra-AASIST3 ONNX" not in str(speaker_err.value)

    with pytest.raises(ValueError) as spoof_err:
        verify_app.SpectraAasist3Onnx(tmp_path / "spectra-aasist3.onnx", threads=1)
    assert "Spectra-AASIST3 ONNX" in str(spoof_err.value)
    assert "Speaker ONNX" not in str(spoof_err.value)

    import hashlib

    loaded_names: list[str] = []

    class _Good2DSession:
        def __init__(self, model_path: str, *_a: Any, **_kw: Any) -> None:
            loaded_names.append(Path(model_path).name)

        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="audio", shape=["batch", "samples"])]

    fake_ort.InferenceSession = _Good2DSession
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    # Legacy redimnet2.onnx without clean-room manifest.json MUST fail closed
    (models_dir / "redimnet2.onnx").write_bytes(b"legacy-vox2")
    with pytest.raises(FileNotFoundError):
        verify_app.load_registry(models_dir)

    # Legacy manifest declaring b6-vox2-lm / redimnet2.onnx MUST fail closed
    (models_dir / "manifest.json").write_text(
        json.dumps(
            {
                "encoder": "redimnet2-b6-vox2-lm",
                "variant": "b6-vox2-lm",
                "commercial_clean": False,
                "dim": 192,
                "models": {
                    "encoder": {
                        "file": "redimnet2.onnx",
                        "sha256": hashlib.sha256(b"legacy-vox2").hexdigest(),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        verify_app.load_registry(models_dir)

    # Clean-room manifest missing NAP MUST fail closed
    clean_onnx = models_dir / "redimnet2_clean.onnx"
    clean_onnx.write_bytes(b"clean-onnx")
    (models_dir / "manifest.json").write_text(
        json.dumps(
            {
                "encoder": "redimnet2-clean",
                "variant": "clean",
                "commercial_clean": True,
                "dim": 192,
                "models": {
                    "encoder": {
                        "file": "redimnet2_clean.onnx",
                        "encoder": "redimnet2-clean",
                        "commercial_clean": True,
                        "sha256": hashlib.sha256(clean_onnx.read_bytes()).hexdigest(),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="tidyvoice_nap_192.npy"):
        verify_app.load_registry(models_dir)

    # Complete clean-room manifest with verified ONNX + NAP loads redimnet2_clean.onnx cleanly
    nap_path = models_dir / "tidyvoice_nap_192.npy"
    np.save(str(nap_path), _identity_nap())
    (models_dir / "manifest.json").write_text(
        json.dumps(
            {
                "encoder": "redimnet2-clean",
                "variant": "clean",
                "commercial_clean": True,
                "dim": 192,
                "models": {
                    "encoder": {
                        "file": "redimnet2_clean.onnx",
                        "encoder": "redimnet2-clean",
                        "commercial_clean": True,
                        "sha256": hashlib.sha256(clean_onnx.read_bytes()).hexdigest(),
                    },
                    "nap": {
                        "file": "tidyvoice_nap_192.npy",
                        "commercial_clean": True,
                        "sha256": hashlib.sha256(nap_path.read_bytes()).hexdigest(),
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    reg_clean = verify_app.load_registry(models_dir)
    assert reg_clean.encoder is not None
    assert reg_clean.encoder_name == "redimnet2-clean"
    assert reg_clean.encoder_variant == "clean"
    assert reg_clean.commercial_clean is True
    assert reg_clean.nap_matrix is not None
    assert loaded_names[-1] == "redimnet2_clean.onnx"


# ---------------------------------------------------------------------------
# Clean-Room Speaker + NAP Export, Startup Verification & K8s Hardening Tests
# ---------------------------------------------------------------------------


def _build_real_clean_speaker_bundle(bundle_dir: Path) -> tuple[Any, Any, Path, Path, np.ndarray]:
    """Export a real opset-17 speaker.ReDimNet ONNX + orthogonal float32 NAP matrix + sha256.json."""
    import importlib.util

    retrain_dir = VERIFY_DIR.parent / "worker" / "retrain"
    inserted = str(retrain_dir) not in sys.path
    if inserted:
        sys.path.insert(0, str(retrain_dir))
    try:
        spec = importlib.util.spec_from_file_location("retrain_speaker_verify_test", retrain_dir / "speaker.py")
        assert spec is not None and spec.loader is not None
        spk_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(spk_mod)
    finally:
        if inserted and str(retrain_dir) in sys.path:
            sys.path.remove(str(retrain_dir))

    bundle_dir.mkdir(parents=True, exist_ok=True)
    model = spk_mod.ReDimNet().eval()
    frontend = spk_mod.MelFrontend().eval()
    onnx_path = bundle_dir / "redimnet2_clean.onnx"
    spk_mod.export_redimnet_onnx(model, onnx_path, frontend=frontend)

    # Orthogonal NAP projection P = I - u u^T removing axis e_0
    u = np.zeros((verify_app.EMBED_DIM, 1), dtype=np.float32)
    u[0, 0] = 1.0
    nap_matrix = np.ascontiguousarray(
        np.eye(verify_app.EMBED_DIM, dtype=np.float32) - (u @ u.T),
        dtype=np.float32,
    )
    nap_path = bundle_dir / "tidyvoice_nap_192.npy"
    np.save(str(nap_path), nap_matrix)

    onnx_sha = verify_export.sha256_file(onnx_path)
    nap_sha = verify_export.sha256_file(nap_path)
    sha_doc = {
        "commercial_clean": True,
        "model_id": "redimnet2-clean",
        "training_data_audit": "librispeech:CC-BY-4.0+vctk:CC-BY-4.0+vocalset:CC-BY-4.0",
        "files": {
            "redimnet2_clean.onnx": {"sha256": onnx_sha, "bytes": onnx_path.stat().st_size},
            "tidyvoice_nap_192.npy": {"sha256": nap_sha, "bytes": nap_path.stat().st_size},
        },
        "weights_manifest_entry": {
            "model_id": "redimnet2-clean",
            "gcs_prefix": "gs://rawchunks-acestep-us-central1/cleanroom/speaker/latest/redimnet2_clean.safetensors",
            "weight_license": "RawChunks-CleanRoom-Commercial",
            "commercial_clean": True,
        },
    }
    (bundle_dir / "sha256.json").write_text(json.dumps(sha_doc, indent=2), encoding="utf-8")
    return spk_mod, spk_mod.WaveformEncoder(model, frontend=frontend).eval(), onnx_path, nap_path, nap_matrix


def test_export_clean_variant_verifies_sha256_writes_manifest_and_fails_closed_on_tamper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import hashlib

    bundle_dir = tmp_path / "clean-models"
    _spk_mod, _wrapper, onnx_src, nap_src, _nap = _build_real_clean_speaker_bundle(bundle_dir)

    # Stub the 3 non-speaker exporters with deterministic local files & matching pins
    def _fake_export(filename: str, payload: bytes, license_name: str):
        digest = hashlib.sha256(payload).hexdigest()

        def _fn(models_dir: Path) -> dict[str, Any]:
            dest = models_dir / filename
            dest.write_bytes(payload)
            return {
                "file": filename,
                "source": f"local:{filename}",
                "license": license_name,
                "bytes": len(payload),
                "sha256": digest,
            }

        return _fn, digest

    vad_fn, vad_sha = _fake_export("silero_vad.onnx", b"silero-vad-clean-test", "MIT")
    spoof_fn, spoof_sha = _fake_export("spectra-aasist3.onnx", b"spectra-clean-test", "Apache-2.0")
    wm_fn, wm_sha = _fake_export("audioseal_detector.pth", b"audioseal-clean-test", "MIT")
    syn_onnx_sha = verify_export.sha256_file(onnx_src)
    syn_nap_sha = verify_export.sha256_file(nap_src)

    # 0. Pinned SHA-256 enforcement: unpinned synthetic bundle fails closed on ONNX pin, then on NAP pin
    out_unpinned_onnx = tmp_path / "out-unpinned-onnx"
    with pytest.raises(ValueError, match="Pinned SHA-256 mismatch"):
        verify_export.export_clean_speaker(out_unpinned_onnx, bundle_dir)
    assert not (out_unpinned_onnx / "redimnet2_clean.onnx").exists()
    assert not (out_unpinned_onnx / "tidyvoice_nap_192.npy").exists()

    with monkeypatch.context() as mp:
        mp.setattr(verify_export, "REDIMNET2_CLEAN_SHA256", syn_onnx_sha)
        out_unpinned_nap = tmp_path / "out-unpinned-nap"
        with pytest.raises(ValueError, match="Pinned SHA-256 mismatch"):
            verify_export.export_clean_speaker(out_unpinned_nap, bundle_dir)
        assert not (out_unpinned_nap / "redimnet2_clean.onnx").exists()
        assert not (out_unpinned_nap / "tidyvoice_nap_192.npy").exists()

    monkeypatch.setattr(verify_export, "export_silero_vad", vad_fn)
    monkeypatch.setattr(verify_export, "export_spectra_aasist3", spoof_fn)
    monkeypatch.setattr(verify_export, "export_audioseal_detector", wm_fn)
    monkeypatch.setattr(verify_export, "REDIMNET2_CLEAN_SHA256", syn_onnx_sha)
    monkeypatch.setattr(verify_export, "TIDYVOICE_NAP_SHA256", syn_nap_sha)
    monkeypatch.setattr(
        verify_export,
        "PINNED_MODEL_SHA256",
        {
            "vad": vad_sha,
            "encoder": syn_onnx_sha,
            "spoof": spoof_sha,
            "watermark": wm_sha,
            "nap": syn_nap_sha,
        },
    )

    # 1. Missing --clean-speaker-dir fails closed
    with pytest.raises(ValueError, match="--clean-speaker-dir is required"):
        verify_export.export_all(tmp_path / "missing-dir", clean_speaker_dir=None)  # type: ignore[arg-type]

    # 2. Valid clean-room export succeeds via CLI main() (no --variant arg) and writes verified manifest.json
    models_dir = tmp_path / "exported-models"
    monkeypatch.setattr(
        sys,
        "argv",
        ["export.py", str(models_dir), "--clean-speaker-dir", str(bundle_dir)],
    )
    verify_export.main()

    manifest = verify_export.verify_models_manifest(models_dir)
    assert manifest["encoder"] == "redimnet2-clean"
    assert manifest["variant"] == "clean"
    assert manifest["commercial_clean"] is True
    assert manifest["dim"] == 192
    assert set(manifest["models"]) == {"vad", "encoder", "spoof", "watermark", "nap"}
    assert manifest["models"]["encoder"]["file"] == "redimnet2_clean.onnx"
    assert manifest["models"]["encoder"]["commercial_clean"] is True
    assert manifest["models"]["encoder"]["sha256"] == syn_onnx_sha
    assert manifest["models"]["nap"]["file"] == "tidyvoice_nap_192.npy"
    assert manifest["models"]["nap"]["commercial_clean"] is True
    assert manifest["models"]["nap"]["sha256"] == syn_nap_sha

    # 2b. verify_models_manifest fails closed on pinned SHA-256 mismatch for encoder or nap
    with monkeypatch.context() as mp:
        mp.setattr(
            verify_export,
            "PINNED_MODEL_SHA256",
            {**verify_export.PINNED_MODEL_SHA256, "encoder": "0" * 64},
        )
        with pytest.raises(ValueError, match="Pinned SHA-256 mismatch"):
            verify_export.verify_models_manifest(models_dir)
        # Disabling pinned check still verifies file digests against manifest.json
        verify_export.verify_models_manifest(models_dir, verify_pinned_sha256=False)

    with monkeypatch.context() as mp:
        mp.setattr(
            verify_export,
            "PINNED_MODEL_SHA256",
            {**verify_export.PINNED_MODEL_SHA256, "nap": "1" * 64},
        )
        with pytest.raises(ValueError, match="Pinned SHA-256 mismatch"):
            verify_export.verify_models_manifest(models_dir)

    # 3. Post-export tampering fails closed in verify_models_manifest
    nap_exported = models_dir / "tidyvoice_nap_192.npy"
    orig_nap_bytes = nap_exported.read_bytes()
    nap_exported.write_bytes(orig_nap_bytes[:-1] + bytes([orig_nap_bytes[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_export.verify_models_manifest(models_dir)
    nap_exported.write_bytes(orig_nap_bytes)
    verify_export.verify_models_manifest(models_dir)

    # 4. Tampered ONNX source digest fails closed and leaves zero staged clean files
    tampered_dir = tmp_path / "tampered-onnx"
    tampered_dir.mkdir()
    orig_onnx_bytes = onnx_src.read_bytes()
    (tampered_dir / "redimnet2_clean.onnx").write_bytes(orig_onnx_bytes[:-1] + bytes([orig_onnx_bytes[-1] ^ 0x01]))
    (tampered_dir / "tidyvoice_nap_192.npy").write_bytes(nap_src.read_bytes())
    (tampered_dir / "sha256.json").write_text((bundle_dir / "sha256.json").read_text(encoding="utf-8"), encoding="utf-8")

    out_bad_onnx = tmp_path / "out-bad-onnx"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_export.export_clean_speaker(out_bad_onnx, tampered_dir)
    assert not (out_bad_onnx / "redimnet2_clean.onnx").exists()
    assert not (out_bad_onnx / "tidyvoice_nap_192.npy").exists()

    # 5. Tampered NAP source digest fails closed and cleans up staged ONNX too
    tampered_nap_dir = tmp_path / "tampered-nap"
    tampered_nap_dir.mkdir()
    (tampered_nap_dir / "redimnet2_clean.onnx").write_bytes(orig_onnx_bytes)
    (tampered_nap_dir / "tidyvoice_nap_192.npy").write_bytes(orig_nap_bytes[:-1] + bytes([orig_nap_bytes[-1] ^ 0x01]))
    (tampered_nap_dir / "sha256.json").write_text((bundle_dir / "sha256.json").read_text(encoding="utf-8"), encoding="utf-8")

    out_bad_nap = tmp_path / "out-bad-nap"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_export.export_clean_speaker(out_bad_nap, tampered_nap_dir)
    assert not (out_bad_nap / "redimnet2_clean.onnx").exists()
    assert not (out_bad_nap / "tidyvoice_nap_192.npy").exists()

    # 6. commercial_clean: false in sha256.json fails closed
    non_clean_dir = tmp_path / "non-clean-flag"
    non_clean_dir.mkdir()
    (non_clean_dir / "redimnet2_clean.onnx").write_bytes(orig_onnx_bytes)
    (non_clean_dir / "tidyvoice_nap_192.npy").write_bytes(orig_nap_bytes)
    bad_doc = json.loads((bundle_dir / "sha256.json").read_text(encoding="utf-8"))
    bad_doc["commercial_clean"] = False
    (non_clean_dir / "sha256.json").write_text(json.dumps(bad_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="commercial_clean: true"):
        verify_export.export_clean_speaker(tmp_path / "out-non-clean", non_clean_dir)


def test_app_loads_clean_speaker_and_nap_verifies_parity_health_and_startup_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import torch

    headers = _enable_auth(monkeypatch)
    bundle_dir = tmp_path / "clean-source"
    _spk_mod, wrapper, _onnx_src, _nap_src, nap_matrix = _build_real_clean_speaker_bundle(bundle_dir)

    models_dir = tmp_path / "models"
    encoder_info, nap_info = verify_export.export_clean_speaker(
        models_dir,
        bundle_dir,
        verify_pinned_sha256=False,
    )
    manifest = {
        "encoder": "redimnet2-clean",
        "variant": "clean",
        "commercial_clean": True,
        "dim": 192,
        "models": {
            "encoder": encoder_info,
            "nap": nap_info,
        },
    }
    (models_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 1. load_registry verifies manifest SHA-256s and loads redimnet2_clean.onnx + tidyvoice_nap_192.npy
    reg = verify_app.load_registry(models_dir)
    assert reg.encoder is not None
    assert reg.encoder_name == "redimnet2-clean"
    assert reg.encoder_variant == "clean"
    assert reg.commercial_clean is True
    assert reg.nap_matrix is not None
    assert reg.nap_matrix.shape == (192, 192)
    assert reg.nap_matrix.dtype == np.float32
    np.testing.assert_allclose(reg.nap_matrix, nap_matrix, atol=1e-6)

    # 2. Exact preprocessing & NAP projection parity with worker/retrain/speaker.py
    rng = np.random.default_rng(123)
    wav_4s = (rng.standard_normal(64000).astype(np.float32)) * 0.15
    with torch.no_grad():
        pt_emb = wrapper(torch.from_numpy(wav_4s).unsqueeze(0)).cpu().numpy().astype(np.float32)
    ort_emb = reg.encoder.embed([wav_4s])
    assert ort_emb.shape == (1, 192)
    cos_parity = float(np.sum(pt_emb * ort_emb))
    assert cos_parity >= 0.9999, f"ONNX parity drift vs speaker.py: cos={cos_parity:.6f}"

    expected_nap = pt_emb @ nap_matrix.T
    expected_nap = expected_nap / np.maximum(np.linalg.norm(expected_nap, axis=1, keepdims=True), 1e-12)
    actual_nap = verify_app.apply_nap_projection(ort_emb, reg.nap_matrix)
    np.testing.assert_allclose(actual_nap, expected_nap, atol=1e-4)
    assert abs(float(actual_nap[0, 0])) < 1e-5
    assert abs(float(np.linalg.norm(actual_nap[0])) - 1.0) < 1e-5

    # 3. /health exposes clean telemetry without leaking internal paths, and /embed applies NAP
    reg.vad = _StubVad()
    reg.spoof = _StubSpoof(0.95)
    reg.watermark = _StubWatermark(0.02, 0)
    with TestClient(verify_app.create_app(registry=reg)) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        health_body = health_res.json()
        assert health_body == {
            "ok": True,
            "models": {"vad": True, "encoder": True, "spoof": True, "watermark": True},
            "encoder": "redimnet2-clean",
            "encoder_variant": "clean",
            "commercial_clean": True,
            "nap_applied": True,
            "dim": 192,
        }
        for leaked in (str(tmp_path), str(models_dir), "/app/", ".onnx", ".npy"):
            assert leaked not in health_res.text

        vocal_wav = _wav_bytes(_dry_vocal_signal(5.0))
        emb_res = client.post(
            "/embed",
            headers=headers,
            files={"file": ("clean-vocal.wav", vocal_wav, "audio/wav")},
        )
        assert emb_res.status_code == 200
        emb_body = emb_res.json()
        assert emb_body["encoder"] == "redimnet2-clean"
        assert len(emb_body["embeddings"]) >= 1
        vec = np.asarray(emb_body["embeddings"][0], dtype=np.float32)
        assert vec.shape == (192,)
        assert abs(float(vec[0])) < 1e-5
        assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4

    # 4. Startup fails closed on tampered ONNX or tampered NAP matrix
    onnx_file = models_dir / "redimnet2_clean.onnx"
    orig_onnx = onnx_file.read_bytes()
    onnx_file.write_bytes(orig_onnx[:-1] + bytes([orig_onnx[-1] ^ 0xFF]))
    monkeypatch.setenv("VERIFY_MODELS_DIR", str(models_dir))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        with TestClient(verify_app.create_app()):
            pass
    onnx_file.write_bytes(orig_onnx)

    nap_file = models_dir / "tidyvoice_nap_192.npy"
    orig_nap = nap_file.read_bytes()
    nap_file.write_bytes(orig_nap[:-1] + bytes([orig_nap[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_app.load_registry(models_dir)
    nap_file.write_bytes(orig_nap)


def test_k8s_verify_manifest_and_dockerfile_hardening_contracts() -> None:
    import yaml

    k8s_path = VERIFY_DIR.parent / "k8s" / "verify.yaml"
    docs = [doc for doc in yaml.safe_load_all(k8s_path.read_text(encoding="utf-8")) if doc]
    by_kind = {doc["kind"]: doc for doc in docs}

    assert set(by_kind) == {"Deployment", "Service", "PodDisruptionBudget", "HorizontalPodAutoscaler"}

    dep = by_kind["Deployment"]
    assert dep["metadata"]["name"] == "verify"
    assert dep["metadata"]["namespace"] == "rawchunks"
    assert dep["spec"]["replicas"] == 2
    assert dep["spec"]["strategy"]["type"] == "RollingUpdate"
    assert dep["spec"]["strategy"]["rollingUpdate"]["maxUnavailable"] == 0

    container = dep["spec"]["template"]["spec"]["containers"][0]
    assert container["resources"]["limits"]["cpu"] == "4"
    assert container["resources"]["limits"]["memory"] == "5Gi"
    assert container["resources"]["requests"]["cpu"] == "500m"
    assert container["resources"]["requests"]["memory"] == "2560Mi"

    env_names = [entry["name"] for entry in container["env"]]
    assert "NAP_MATRIX_PATH" not in env_names
    assert "VERIFY_MODELS_DIR" in env_names
    env_map = {entry["name"]: entry.get("value") for entry in container["env"]}
    assert env_map["VERIFY_MODELS_DIR"] == "/app/models"
    assert env_map["ORT_NUM_THREADS"] == "2"
    assert env_map["TORCH_NUM_THREADS"] == "2"

    pdb = by_kind["PodDisruptionBudget"]
    assert pdb["metadata"]["name"] == "verify"
    assert pdb["metadata"]["namespace"] == "rawchunks"
    assert pdb["spec"]["minAvailable"] == 1

    hpa = by_kind["HorizontalPodAutoscaler"]
    assert hpa["apiVersion"] == "autoscaling/v2"
    assert hpa["metadata"]["name"] == "verify"
    assert hpa["metadata"]["namespace"] == "rawchunks"
    assert hpa["spec"]["scaleTargetRef"] == {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "name": "verify",
    }
    assert hpa["spec"]["minReplicas"] == 2
    assert hpa["spec"]["maxReplicas"] == 6
    assert hpa["spec"]["metrics"] == [
        {
            "type": "Resource",
            "resource": {
                "name": "cpu",
                "target": {"type": "Utilization", "averageUtilization": 65},
            },
        }
    ]

    dockerfile = (VERIFY_DIR / "Dockerfile").read_text(encoding="utf-8")
    from_lines = [line.strip() for line in dockerfile.splitlines() if line.strip().startswith("FROM ")]
    assert len(from_lines) == 2
    for line in from_lines:
        assert "python:3.13-slim@sha256:" in line
    assert "COPY clean-models /build/clean-models" in dockerfile
    assert "python /build/export.py /app/models --clean-speaker-dir /build/clean-models" in dockerfile
    assert "export.verify_models_manifest(models_dir)" in dockerfile
    assert "export.PINNED_MODEL_SHA256" in dockerfile
    assert '"nap"' in dockerfile
    assert '"clean"' in dockerfile
    assert 'commercial_clean' in dockerfile

    # Zero-legacy VoxCeleb2 source checks across Dockerfile, export.py, and app.py
    apt_block = dockerfile.split("apt-get install", 1)[1].split("rm -rf", 1)[0]
    assert "git" not in apt_block.split()
    for forbidden_df in ("ARG REDIMNET2_VARIANT", "b6-vox2-lm", "b3-vox2-lm", "--variant"):
        assert forbidden_df not in dockerfile, f"Legacy token {forbidden_df!r} found in verify/Dockerfile"

    export_src = (VERIFY_DIR / "export.py").read_text(encoding="utf-8")
    for forbidden_exp in (
        "b6-vox2-lm",
        "b3-vox2-lm",
        "PalabraAI/redimnet2",
        "REDIMNET2_REPO_URL",
        "REDIMNET2_COMMIT",
        "ALLOWED_REDIMNET2_VARIANTS",
        "export_redimnet2",
        "git clone",
        "weights_only=False",
    ):
        assert forbidden_exp not in export_src, f"Legacy token {forbidden_exp!r} found in verify/export.py"

    app_src = (VERIFY_DIR / "app.py").read_text(encoding="utf-8")
    for forbidden_app in ("b6-vox2-lm", "b3-vox2-lm", "redimnet2.onnx"):
        assert forbidden_app not in app_src, f"Legacy token {forbidden_app!r} found in verify/app.py"


class _PerWindowStubEncoder:
    def __init__(self, vectors: list[np.ndarray]) -> None:
        self._vectors = [verify_app.l2_normalize(v) for v in vectors]

    def embed(self, windows: list[np.ndarray]) -> np.ndarray:
        rows = [self._vectors[i % len(self._vectors)] for i in range(len(windows))]
        return np.stack(rows, axis=0).astype(np.float32)


def test_gender_centroids_file_is_valid_unit_pair() -> None:
    centroids = verify_app.load_gender_centroids()
    assert centroids is not None
    male_ref, female_ref = centroids
    assert male_ref.shape == (verify_app.EMBED_DIM,)
    assert female_ref.shape == (verify_app.EMBED_DIM,)
    assert abs(float(np.linalg.norm(male_ref)) - 1.0) < 1e-4
    assert abs(float(np.linalg.norm(female_ref)) - 1.0) < 1e-4
    assert float(np.dot(male_ref, female_ref)) < 0.85


def test_phase_safe_mono_preserves_phase_inverted_stereo_energy() -> None:
    sr = 16000
    sig = _dry_vocal_signal(2.0, sr=sr, f0=310.0)
    inverted = np.stack([sig, -sig], axis=1)
    collapsed = verify_app.phase_safe_mono(inverted, sr)
    orig_rms = float(np.sqrt(np.mean(sig ** 2)))
    safe_rms = float(np.sqrt(np.mean(collapsed ** 2)))
    assert safe_rms >= orig_rms * 0.95


def test_vocal_analyze_solo_male_and_backing_exclusion(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _enable_auth(monkeypatch)
    male_ref, female_ref = verify_app.load_gender_centroids()
    # 6 foreground male lines + 2 recessed parenthetical backing lines pointing far from lead
    ortho_backing = verify_app.l2_normalize(_unit_vec(99) - float(np.dot(_unit_vec(99), male_ref)) * male_ref)
    vecs = [male_ref] * 6 + [ortho_backing, ortho_backing]
    registry = verify_app.ModelRegistry(
        vad=_StubVad(),
        encoder=_PerWindowStubEncoder(vecs),
        spoof=_StubSpoof(0.9),
        watermark=_StubWatermark(0.05),
        nap_matrix=np.eye(verify_app.EMBED_DIM, dtype=np.float32),
        gender_centroids=(male_ref, female_ref),
    )
    with TestClient(verify_app.create_app(registry)) as client:
        sr = 16000
        lead = _dry_vocal_signal(1.5, sr=sr, f0=220.0)
        back_l = _dry_vocal_signal(1.5, sr=sr, f0=330.0) * 0.3
        back_r = -back_l
        chunks = [np.stack([lead, lead], axis=1) for _ in range(6)] + [
            np.stack([back_l, back_r], axis=1) for _ in range(2)
        ]
        stereo = np.concatenate(chunks, axis=0)
        lines = [
            {"index": i, "startSec": i * 1.5, "endSec": (i + 1) * 1.5, "isParenthetical": i >= 6}
            for i in range(8)
        ]
        resp = client.post(
            "/vocal/analyze",
            headers=headers,
            files={"file": ("vocals.wav", _wav_bytes(stereo, sr=sr, channels=2), "audio/wav")},
            data={"lines": json.dumps(lines)},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "solo"
    assert len(body["vocalists"]) == 1
    assert body["vocalists"][0]["id"] == "v1"
    assert body["vocalists"][0]["gender"] == "male"
    assert len(body["lines"]) == 8
    assert body["lines"][0]["cosToLead"] > 0.9
    assert body["lines"][6]["cosToLead"] < 0.2
    assert body["lines"][6]["relRmsDb"] < -3.0


def test_vocal_analyze_detects_male_female_duet(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _enable_auth(monkeypatch)
    male_ref, female_ref = verify_app.load_gender_centroids()
    # Orthogonalize cleanly so inter_cos <= 0.48
    f_clean = verify_app.l2_normalize(female_ref - 0.35 * male_ref)
    m_clean = verify_app.l2_normalize(male_ref - 0.35 * female_ref)
    vecs = [m_clean] * 4 + [f_clean] * 4
    registry = verify_app.ModelRegistry(
        vad=_StubVad(),
        encoder=_PerWindowStubEncoder(vecs),
        spoof=_StubSpoof(0.9),
        watermark=_StubWatermark(0.05),
        nap_matrix=np.eye(verify_app.EMBED_DIM, dtype=np.float32),
        gender_centroids=(male_ref, female_ref),
    )
    with TestClient(verify_app.create_app(registry)) as client:
        sr = 16000
        wav = _dry_vocal_signal(12.0, sr=sr, f0=240.0)
        lines = [{"index": i, "startSec": i * 1.5, "endSec": (i + 1) * 1.5} for i in range(8)]
        resp = client.post(
            "/vocal/analyze",
            headers=headers,
            files={"file": ("vocals.wav", _wav_bytes(wav, sr=sr, channels=1), "audio/wav")},
            data={"lines": json.dumps(lines)},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "duet"
    assert len(body["vocalists"]) == 2
    assert sorted(v["gender"] for v in body["vocalists"]) == ["female", "male"]
    genders = [ln["gender"] for ln in body["lines"]]
    assert genders[:4] == ["male"] * 4
    assert genders[4:] == ["female"] * 4


def test_vocal_analyze_instrumental_returns_zero_vocalists(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _enable_auth(monkeypatch)
    male_ref, female_ref = verify_app.load_gender_centroids()
    registry = verify_app.ModelRegistry(
        vad=_StubVad(0.02),
        encoder=_PerWindowStubEncoder([male_ref]),
        spoof=_StubSpoof(0.9),
        watermark=_StubWatermark(0.05),
        nap_matrix=np.eye(verify_app.EMBED_DIM, dtype=np.float32),
        gender_centroids=(male_ref, female_ref),
    )
    with TestClient(verify_app.create_app(registry)) as client:
        wav = np.zeros(16000 * 4, dtype=np.float32)
        resp = client.post(
            "/vocal/analyze",
            headers=headers,
            files={"file": ("vocals.wav", _wav_bytes(wav, sr=16000, channels=1), "audio/wav")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "instrumental"
    assert body["vocalists"] == []
    assert body["lines"] == []


def test_vocal_analyze_rejects_invalid_lines_json(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _enable_auth(monkeypatch)
    male_ref, female_ref = verify_app.load_gender_centroids()
    registry = verify_app.ModelRegistry(
        vad=_StubVad(),
        encoder=_PerWindowStubEncoder([male_ref]),
        spoof=_StubSpoof(0.9),
        watermark=_StubWatermark(0.05),
        nap_matrix=np.eye(verify_app.EMBED_DIM, dtype=np.float32),
        gender_centroids=(male_ref, female_ref),
    )
    with TestClient(verify_app.create_app(registry)) as client:
        wav = _dry_vocal_signal(2.0, sr=16000)
        resp = client.post(
            "/vocal/analyze",
            headers=headers,
            files={"file": ("vocals.wav", _wav_bytes(wav, sr=16000, channels=1), "audio/wav")},
            data={"lines": "not-json"},
        )
    assert resp.status_code == 400


def test_vocal_analyze_detects_single_female_stanza_inside_two_style_male_song(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = _enable_auth(monkeypatch)
    male_ref, female_ref = verify_app.load_gender_centroids()
    # Orthogonal style axis: male whispered verse vs male belted chorus share high-pitch chorus axis with female stanza
    style_u = verify_app.l2_normalize(
        _unit_vec(77)
        - float(np.dot(_unit_vec(77), male_ref)) * male_ref
        - float(np.dot(_unit_vec(77), female_ref)) * female_ref
    )
    m_verse = verify_app.l2_normalize(male_ref - 0.30 * female_ref - 0.25 * style_u)
    m_belt = verify_app.l2_normalize(0.75 * (male_ref - 0.25 * female_ref) + 0.65 * style_u)
    f_stanza = verify_app.l2_normalize(0.75 * (female_ref - 0.25 * male_ref) + 0.65 * style_u)
    # 9 male verse + 3 female stanza + 3 male belted chorus -> k=2 hierarchical merges chorus styles,
    # opposite-gender coherent stanza check cleanly separates v1 (male) and v2 (female).
    vecs = [m_verse] * 9 + [f_stanza] * 3 + [m_belt] * 3
    registry = verify_app.ModelRegistry(
        vad=_StubVad(),
        encoder=_PerWindowStubEncoder(vecs),
        spoof=_StubSpoof(0.9),
        watermark=_StubWatermark(0.05),
        nap_matrix=np.eye(verify_app.EMBED_DIM, dtype=np.float32),
        gender_centroids=(male_ref, female_ref),
    )
    with TestClient(verify_app.create_app(registry)) as client:
        sr = 16000
        wav = _dry_vocal_signal(22.5, sr=sr, f0=220.0)
        lines = [{"index": i, "startSec": i * 1.5, "endSec": (i + 1) * 1.5} for i in range(15)]
        resp = client.post(
            "/vocal/analyze",
            headers=headers,
            files={"file": ("vocals.wav", _wav_bytes(wav, sr=sr, channels=1), "audio/wav")},
            data={"lines": json.dumps(lines)},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "duet"
    assert len(body["vocalists"]) == 2
    assert body["vocalists"][0]["gender"] == "male"
    assert body["vocalists"][0]["isPrimary"] is True
    assert body["vocalists"][1]["gender"] == "female"
    genders = [ln["gender"] for ln in body["lines"]]
    assert genders[:9] == ["male"] * 9
    assert genders[9:12] == ["female"] * 3
    assert genders[12:] == ["male"] * 3


def test_vocal_analyze_ignores_two_noisy_opposite_gender_outlier_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = _enable_auth(monkeypatch)
    male_ref, female_ref = verify_app.load_gender_centroids()
    m_lead = verify_app.l2_normalize(male_ref - 0.30 * female_ref)
    f_noise_a = verify_app.l2_normalize(female_ref + 0.5 * _unit_vec(11))
    f_noise_b = verify_app.l2_normalize(female_ref + 0.5 * _unit_vec(22))
    vecs = [m_lead] * 10 + [f_noise_a, f_noise_b]
    registry = verify_app.ModelRegistry(
        vad=_StubVad(),
        encoder=_PerWindowStubEncoder(vecs),
        spoof=_StubSpoof(0.9),
        watermark=_StubWatermark(0.05),
        nap_matrix=np.eye(verify_app.EMBED_DIM, dtype=np.float32),
        gender_centroids=(male_ref, female_ref),
    )
    with TestClient(verify_app.create_app(registry)) as client:
        sr = 16000
        wav = _dry_vocal_signal(18.0, sr=sr, f0=220.0)
        lines = [{"index": i, "startSec": i * 1.5, "endSec": (i + 1) * 1.5} for i in range(12)]
        resp = client.post(
            "/vocal/analyze",
            headers=headers,
            files={"file": ("vocals.wav", _wav_bytes(wav, sr=sr, channels=1), "audio/wav")},
            data={"lines": json.dumps(lines)},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "solo"
    assert len(body["vocalists"]) == 1
    assert body["vocalists"][0]["gender"] == "male"
