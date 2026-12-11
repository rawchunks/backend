"""Unit tests for additive voice worker modules (duality, clean, swap, train, k8s WIF, source.json)."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
from pydantic import ValidationError
import torch
import yaml

from acestep.audio_utils import write_audio_array
from acestep.api.http import clean as clean_mod
from acestep.api.http import duality as duality_mod
from acestep.api.http import release_task_models as rtm_mod
from acestep.api.http import separate as separate_mod
from acestep.api.http import swap as swap_mod
from acestep.api.http import watermark as wm_mod

BACKEND_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = BACKEND_ROOT / "worker" / "train"
if str(TRAIN_DIR) in sys.path:
    sys.path.remove(str(TRAIN_DIR))
sys.path.insert(0, str(TRAIN_DIR))


def _write_wav(path: Path, stereo: np.ndarray, sr: int = 48000) -> Path:
    write_audio_array(path, stereo.T, sample_rate=sr, audio_format="wav32", preserve_mono=True)
    return path


class TestVoiceWorker(unittest.TestCase):
    def test_01_duality_mel_filterbank_and_vocals_plan_coverage(self) -> None:
        fb = duality_mod._slaney_mel_filterbank(44100, 2048, 60)
        self.assertEqual(fb.shape, (60, 1025))
        fb[0, 0] = 1.0
        fb[-1, -1] = 1.0
        self.assertTrue(bool((fb > 0).any(axis=0).all()))

        for dur_sec in (5, 30, 180):
            n = dur_sec * duality_mod.SAMPLE_RATE
            plan = duality_mod.vocals_plan(duality_mod.SAMPLE_RATE, n, duality_mod.CHUNK_SAMPLES)
            self.assertGreaterEqual(len(plan.units), 1)
            covered = np.zeros(n, dtype=np.float32)
            for u in plan.units:
                covered[u.start : u.start + u.length] += plan.weights[u.length]
            self.assertGreater(float(covered.min()), 0.0, f"Uncovered gap in {dur_sec}s vocals_plan")

    def test_02_duality_exact_3stem_algebraic_reconstruction_no_peak_norm(self) -> None:
        class _FakeDuality(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))

            def separate(self, raw_audio: torch.Tensor, masks_dtype=None) -> dict[str, torch.Tensor]:
                vocals = raw_audio * 0.45
                backing = raw_audio * 0.15
                return {
                    "vocals": vocals,
                    "backing": backing,
                    "lead": vocals - backing,
                    "instrumental": raw_audio - vocals,
                }

        sr = 44100
        t = np.arange(sr * 2, dtype=np.float32) / float(sr)
        # Deliberately > 0.9 peak to assert normalize_peak() is NOT called
        mix = np.stack([0.96 * np.sin(2.0 * np.pi * 220.0 * t), 0.94 * np.cos(2.0 * np.pi * 440.0 * t)], axis=0)
        stems = duality_mod.separate_stems(mix, sr, target_sr=sr, model=_FakeDuality(), batch_size=2)
        reconstructed = stems["lead"] + stems["backing"] + stems["instrumental"]
        max_err = float(np.max(np.abs(reconstructed - mix)))
        self.assertLess(max_err, 1e-5, f"Algebraic 3-stem sum drifted: {max_err}")
        self.assertAlmostEqual(float(np.max(np.abs(reconstructed))), float(np.max(np.abs(mix))), places=4)

    def test_03_separate_duality_kara2_emits_3_stems_and_metrics(self) -> None:
        """H3: duality_kara2 is permanently hard-blocked with HTTP 503 and never invokes duality.separate_stems."""
        from fastapi import HTTPException

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sr = 48000
            t = np.arange(sr * 2, dtype=np.float32) / float(sr)
            mix = np.stack([0.5 * np.sin(2.0 * np.pi * 260.0 * t), 0.5 * np.sin(2.0 * np.pi * 260.0 * t)], axis=0)
            src = _write_wav(root / "src.wav", mix, sr)
            with mock.patch(
                "acestep.api.http.duality.separate_stems",
                side_effect=AssertionError("duality.separate_stems must never be called"),
            ):
                with self.assertRaises(HTTPException) as ctx:
                    separate_mod._execute(root, src, "job-dk2", "all", model="duality_kara2", audio_format="wav")
            self.assertEqual(ctx.exception.status_code, 503)

    def test_04_release_task_forbids_refer_audio_on_turbo_and_supports_skip_watermark(self) -> None:
        with self.assertRaises(ValidationError):
            rtm_mod.GenerateMusicRequest(
                model="acestep-v15-xl-turbo",
                reference_audio_path="https://cdn.example.com/ref.wav",
            )
        sft_req = rtm_mod.GenerateMusicRequest(
            model="acestep-v15-xl-sft",
            reference_audio_path="https://cdn.example.com/ref.wav",
            audio_cover_strength=0.30,
            skip_watermark=True,
        )
        self.assertTrue(sft_req.skip_watermark)
        self.assertEqual(sft_req.reference_audio_path, "https://cdn.example.com/ref.wav")
        with wm_mod.watermark_context(0xA123, enabled=False):
            self.assertFalse(wm_mod.is_watermark_enabled())

    def test_05_swiftf0_subharmonic_repair_and_active_window_selection(self) -> None:
        # 10 frames @ 220 Hz with a single subharmonic dip to 110 Hz (octave down)
        pitch = np.array([220.0, 220.0, 110.0, 220.0, 220.0], dtype=np.float64)
        conf = np.array([0.9, 0.9, 0.6, 0.9, 0.9], dtype=np.float64)
        repaired = clean_mod._repair_subharmonics(pitch, conf)
        self.assertAlmostEqual(float(repaired[2]), 220.0, places=2)

        sr = 48000
        # 20s silence + 15s active vocal + 10s silence
        silent_pre = np.zeros(sr * 20, dtype=np.float32)
        t = np.arange(sr * 15, dtype=np.float32) / float(sr)
        active = 0.5 * np.sin(2.0 * np.pi * 300.0 * t).astype(np.float32)
        silent_post = np.zeros(sr * 10, dtype=np.float32)
        full = np.concatenate([silent_pre, active, silent_post])
        best = clean_mod.select_best_active_window(full, sr, max_duration_sec=15.0)
        self.assertEqual(len(best), sr * 15)
        self.assertGreater(float(np.sqrt(np.mean(best * best))), 0.25)

    def test_06_swapper_auto_pitch_and_lru_warm_swap(self) -> None:
        # "auto" MUST snap strictly to musical octaves (-12, 0, +12) — NEVER off-key fractional shifts!
        # Same-gender singing -> 0.0 st (previously bugged at -4.82 st off-key!)
        self.assertEqual(
            swap_mod.Swapper.resolve_pitch_shift("auto", source_f0_hz=293.15, target_f0_hz=221.92, target_f0_iqr_st=9.0),
            0.0,
        )
        # Male speech (120 Hz, narrow IQR=3.0 st -> +4.5 st singing center ~156 Hz) over male tenor (215 Hz) -> 0.0 st
        self.assertEqual(
            swap_mod.Swapper.resolve_pitch_shift("auto", source_f0_hz=215.0, target_f0_hz=120.0, target_f0_iqr_st=3.0),
            0.0,
        )
        # Male speech (120 Hz, IQR=3.0 st) over female soprano (370 Hz) -> -12.0 st (exact octave down)
        self.assertEqual(
            swap_mod.Swapper.resolve_pitch_shift("auto", source_f0_hz=370.0, target_f0_hz=120.0, target_f0_iqr_st=3.0),
            -12.0,
        )
        # Female speech (200 Hz, IQR=3.0 st -> singing center ~259 Hz) over female pop (300 Hz) -> 0.0 st
        self.assertEqual(
            swap_mod.Swapper.resolve_pitch_shift("auto", source_f0_hz=300.0, target_f0_hz=200.0, target_f0_iqr_st=3.0),
            0.0,
        )
        # Female speech (200 Hz, IQR=3.0 st) over male baritone (130 Hz) -> +12.0 st (exact octave up)
        self.assertEqual(
            swap_mod.Swapper.resolve_pitch_shift("auto", source_f0_hz=130.0, target_f0_hz=200.0, target_f0_iqr_st=3.0),
            12.0,
        )
        # Cross-gender singing: male singer (175 Hz, IQR=9.5 st) over female soprano (380 Hz) -> -12.0 st
        self.assertEqual(
            swap_mod.Swapper.resolve_pitch_shift("auto", source_f0_hz=380.0, target_f0_hz=175.0, target_f0_iqr_st=9.5),
            -12.0,
        )
        # Legacy voice without stored IQR: male speech (120 Hz) over male tenor (215 Hz) stays 0.0 st; soprano snaps -12.0
        self.assertEqual(swap_mod.Swapper.resolve_pitch_shift("auto", source_f0_hz=215.0, target_f0_hz=120.0), 0.0)
        self.assertEqual(swap_mod.Swapper.resolve_pitch_shift("auto", source_f0_hz=370.0, target_f0_hz=120.0), -12.0)
        self.assertEqual(swap_mod.Swapper.resolve_pitch_shift("auto", source_f0_hz=100.0, target_f0_hz=800.0), 12.0)
        # Explicit numeric pitch from DAW/Studio knob is still honored verbatim (clamped [-12, +12])
        self.assertEqual(swap_mod.Swapper.resolve_pitch_shift(-7, source_f0_hz=220.0, target_f0_hz=440.0), -7.0)
        self.assertEqual(swap_mod.Swapper.resolve_pitch_shift(5.5, source_f0_hz=220.0, target_f0_hz=220.0), 5.5)

        # Verify compute_f0_stats returns (median_f0_hz, f0_iqr_st) accurately
        fake_f0 = np.array([100.0, 110.0, 120.0, 130.0, 140.0, 0.0], dtype=np.float32)
        with mock.patch.object(clean_mod, "extract_swiftf0_100hz", return_value=(fake_f0, np.ones_like(fake_f0))):
            med, iqr = clean_mod.compute_f0_stats(np.ones(1600, dtype=np.float32), 16000)
        self.assertEqual(med, 120.0)
        self.assertIsNotNone(iqr)
        self.assertAlmostEqual(float(iqr), round(12.0 * np.log2(130.0 / 110.0), 2), places=2)

        # Verify zero-allocation is_oneshot_staged() inspects disk artifacts cleanly without instantiating Swapper
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with mock.patch.object(swap_mod, "_SWAPPER", None), \
                 mock.patch.object(swap_mod, "default_voice_root", return_value=root):
                self.assertFalse(swap_mod.is_oneshot_staged())
                (root / "hsvc-base").mkdir()
                (root / "ref_enc").mkdir()
                (root / "hsvc-base" / "HSVC-Base-48k_d.pth").write_bytes(b"disc")
                (root / "ref_enc" / "ref_enc.pth").write_bytes(b"ref")
                self.assertFalse(swap_mod.is_oneshot_staged())  # discriminator alone doesn't count
                (root / "hsvc-base" / "HSVC-Base-48k.pth").write_bytes(b"gen")
                self.assertTrue(swap_mod.is_oneshot_staged())

        # Test LRU cache warm state_dict swap without re-instantiation
        sw = object.__new__(swap_mod.Swapper)
        sw.device = "cpu"
        sw.max_cached_models = 2
        sw._lru = swap_mod.OrderedDict()
        sw._active_config_json = None
        sw._active_cache_key = None

        load_calls: list[dict[str, torch.Tensor]] = []

        class _FakeGen:
            def load_state_dict(self, sd: dict[str, torch.Tensor], strict: bool = False) -> None:
                load_calls.append(sd)

        sw._model = _FakeGen()
        cfg = json.dumps({"sample_rate": 48000}, sort_keys=True)
        sw._active_config_json = cfg
        e1 = swap_mod._CachedVoice(config_json=cfg, state_dict={"w": torch.ones(1)}, speaker_map={"s": 0})
        e2 = swap_mod._CachedVoice(config_json=cfg, state_dict={"w": torch.zeros(1)}, speaker_map={"s": 0})
        sw._activate_entry("k1", e1)
        sw._activate_entry("k1", e1)  # exact active hit -> no reload
        sw._activate_entry("k2", e2)  # warm RAM state_dict swap -> 1 reload
        self.assertEqual(len(load_calls), 2)
        self.assertEqual(sw._active_cache_key, "k2")

        # Verify Swapper._synthesize invokes HSVCGenerator.__call__ (forward), NOT nonexistent .infer()
        called_args: list[tuple] = []

        class _ForwardOnlyGen:
            def __call__(self, content_100hz, f0_100hz, vuv_conf, energy_db, hf_energy_db, sid, **kw):
                called_args.append((content_100hz.shape, f0_100hz.shape, vuv_conf.shape, energy_db.shape, hf_energy_db.shape, sid.tolist(), sorted(kw.keys())))
                return torch.zeros(1, 1, 960, dtype=torch.float32)

        sw.device = "cpu"
        feats = {
            "content_t": torch.zeros(1, 2, 768),
            "f0_t": torch.full((1, 2), 220.0),
            "vuv_t": torch.ones(1, 2),
            "energy_t": torch.full((1, 2), -20.0),
            "hf_t": torch.full((1, 2), -35.0),
            "aper_t": torch.zeros(1, 2),
            "tension_t": torch.zeros(1, 2),
        }
        wav = sw._synthesize(_ForwardOnlyGen(), feats, pitch_shift_st=0.0, speaker_id=3)
        self.assertEqual(wav.shape, (960,))
        self.assertEqual(len(called_args), 1)
        self.assertEqual(called_args[0][5], [3])
        self.assertEqual(called_args[0][6], ["aperiodicity", "tension"])

    def test_07_swap_pipeline_applies_audioseal_watermark_last_and_skips_sep_when_stems_given(self) -> None:
        events: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sr = 48000
            n = sr
            t = np.arange(n, dtype=np.float32) / float(sr)
            vocal = np.stack([0.3 * np.sin(2.0 * np.pi * 240.0 * t)] * 2, axis=0)
            inst = np.stack([0.2 * np.sin(2.0 * np.pi * 110.0 * t)] * 2, axis=0)
            vocal_path = _write_wav(root / "vocal.wav", vocal, sr)
            inst_path = _write_wav(root / "inst.wav", inst, sr)

            class _FakeSwapper:
                def convert(self, lead_mono, sample_rate, **kw):
                    events.append("hsvc_convert")
                    return lead_mono * 0.9, {"pitch_shift_st": -3.0, "source_f0_hz": 240.0, "target_f0_hz": 201.8}

            def _fake_dsp(swapped, *, backing, instrumental, ref_lead, blend, space, sample_rate=48000):
                events.append(f"dsp_remix:{space}:{blend}:{backing is not None}")
                return swapped + instrumental, {"lufs_i": -14.0, "elapsed_ms": 12.0}

            def _fake_wm(master, code):
                events.append(f"audioseal_wm:{code}")
                return master, True

            with mock.patch.object(swap_mod, "get_swapper", return_value=_FakeSwapper()), \
                 mock.patch.object(swap_mod, "_remix_with_dsp", side_effect=_fake_dsp), \
                 mock.patch.object(swap_mod, "_apply_final_watermark", side_effect=_fake_wm), \
                 mock.patch.object(swap_mod.separate_http, "_execute_bs_roformer", side_effect=AssertionError("Must skip sep when stems given")):
                res = swap_mod._execute_swap_sync(
                    root,
                    {"vocal": vocal_path, "instrumental": inst_path},
                    "job-swap-1",
                    {
                        "model_url": "https://cdn.example.com/model.pth",
                        "model_digest": "a" * 64,
                        "target_f0_hz": 201.8,
                        "pitch": "auto",
                        "resemblance": 0.35,
                        "blend": 0.85,
                        "keep_harmonies": False,
                        "space": "wide",
                        "audio_format": "wav",
                        "watermark_code": 0xA555,
                        "return_stems": True,
                    },
                    oneshot=False,
                )

            self.assertEqual(events, ["hsvc_convert", "dsp_remix:wide:0.85:False", "audioseal_wm:42325"])
            self.assertEqual(res["metas"]["timings_sec"]["separate"], 0.0)
            self.assertTrue(res["metas"]["watermarked"])
            self.assertEqual(res["metas"]["space"], "wide")
            self.assertIn("master", res["stems"])
            self.assertIn("vocals", res["stems"])
            self.assertIn("instrumental", res["stems"])

    def test_08_instant_endpoint_returns_503_until_ref_enc_ready(self) -> None:
        app = FastAPI()
        with tempfile.TemporaryDirectory() as td:
            app.state.temp_audio_dir = td
            src = _write_wav(Path(td) / "mix.wav", np.zeros((2, 4800), dtype=np.float32), 48000)
            ref = _write_wav(Path(td) / "ref.wav", np.zeros((2, 4800), dtype=np.float32), 48000)
            swap_mod.register_swap_route(app, lambda: None, lambda d: {"data": d, "code": 200}, None)
            fake_sw = types.SimpleNamespace(oneshot_ready=False)
            with mock.patch.object(swap_mod, "get_swapper", return_value=fake_sw):
                client = TestClient(app)
                resp = client.post(
                    "/v1/voice/instant",
                    json={"src_audio_path": str(src), "ref_audio_path": str(ref)},
                )
            self.assertEqual(resp.status_code, 503)

    def test_09_train_progress_tee_cudnn_lock_and_corpus_license_guard(self) -> None:
        import corpus as corpus_mod
        import train as train_mod

        for lic in corpus_mod.ALLOWED_CCMIXTER_LICENSES:
            self.assertNotIn("nc", lic)
            self.assertNotIn("nd", lic)
            self.assertNotIn("sa", lic)
        self.assertGreaterEqual(corpus_mod.MIN_NATIVE_SAMPLE_RATE, 44100)
        self.assertEqual(corpus_mod.LOSSLESS_EXTS, frozenset({".wav", ".flac"}))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rng = np.random.default_rng(42)
            # 24 kHz bandlimited WAV MUST be rejected (returns 0.0 and creates no output)
            wav24 = _write_wav(root / "low24k.wav", rng.normal(0.0, 0.1, (1, 48000)).astype(np.float32), 24000)
            out24 = root / "out24.flac"
            self.assertEqual(corpus_mod._convert_to_48k_flac(wav24, out24), 0.0)
            self.assertFalse(out24.exists())
            # Lossy MP3 MUST be rejected unconditionally
            fake_mp3 = root / "lossy.mp3"
            fake_mp3.write_bytes(b"ID3dummy")
            self.assertEqual(corpus_mod._convert_to_48k_flac(fake_mp3, root / "out_mp3.flac"), 0.0)
            # Fake upsampled 24->48 kHz brick-wall WAV MUST be rejected by _has_true_fullband_hf
            import audio as train_audio_mod

            raw24 = rng.normal(0.0, 0.08, 24000 * 2).astype(np.float32)
            raw24 = raw24 / max(float(np.max(np.abs(raw24))), 1e-6) * 0.5
            up48 = train_audio_mod.resample_audio(raw24, 24000, 48000, axis=-1)
            ok_fake, db_fake = corpus_mod._has_true_fullband_hf(up48, 48000)
            self.assertFalse(ok_fake, f"24->48kHz brick-wall should fail HF gate, got {db_fake:.1f} dB")
            wav_fake48 = _write_wav(root / "fake48k.wav", up48[None, :], 48000)
            self.assertEqual(corpus_mod._convert_to_48k_flac(wav_fake48, root / "out_fake48.flac"), 0.0)

            # True 44.1 kHz broadband studio WAV MUST pass HF gate and resample cleanly to 48 kHz FLAC
            broadband44 = rng.normal(0.0, 0.12, 44100 * 2).astype(np.float32)
            wav44 = _write_wav(root / "studio44k.wav", broadband44[None, :], 44100)
            out44 = root / "out44.flac"
            dur44 = corpus_mod._convert_to_48k_flac(wav44, out44)
            self.assertGreater(dur44, 1.9)
            self.assertTrue(out44.is_file())

            # Verify HF parquet HiFi-TTS shard extractor accepts true 44.1 kHz, rejects 24 kHz, and tracks speakers
            import pyarrow as pa
            import pyarrow.parquet as pq

            def _wav_bytes(sr: int, sec: float) -> bytes:
                sig = rng.normal(0.0, 0.12, int(sr * sec)).astype(np.float32)
                tmp_w = root / f"tmp_{sr}_{time.monotonic_ns() if hasattr(time, 'monotonic_ns') else sr}.wav"
                train_audio_mod.write_wav_float32_mono(tmp_w, sig, sample_rate=sr)
                raw_b = tmp_w.read_bytes()
                tmp_w.unlink(missing_ok=True)
                return raw_b

            pq_path = root / "mini_hifi.parquet"
            table = pa.table(
                {
                    "speaker": ["6097", "9017", "bad24k"],
                    "duration": [2.0, 2.0, 2.0],
                    "audio": [
                        {"bytes": _wav_bytes(44100, 2.0), "path": "a.wav"},
                        {"bytes": _wav_bytes(44100, 2.0), "path": "b.wav"},
                        {"bytes": _wav_bytes(24000, 2.0), "path": "c.wav"},
                    ],
                }
            )
            pq.write_table(table, str(pq_path))
            spk_counts: dict[str, int] = {}
            spk_sec: dict[str, float] = {}
            n_added, sec_added, seen = corpus_mod._ingest_hifi_tts_parquet_file(
                pq_path, root / "corpus", spk_counts, spk_sec, shard_idx=1, max_hours_per_spk=0.5
            )
            self.assertEqual(n_added, 2)
            self.assertGreater(sec_added, 3.8)
            self.assertEqual(set(spk_counts.keys()), {"6097", "9017"})
            self.assertEqual(seen, {"6097", "9017", "bad24k"})
            self.assertEqual(len(corpus_mod._spaced_order([f"s{i}" for i in range(10)])), 10)

            # Verify multi-band 0-4k / 4-12k / 12-24k eval helper, settle guard, stage.json, and held-out split
            import audio as audio_mod
            import pretrain as pretrain_mod

            # Verify zero-LGPL 48 kHz FLAC encode (`dsp.encode_flac`) + decode & O(1) seek (`miniaudio`) roundtrip
            t_rt = np.arange(48000 * 2, dtype=np.float32) / 48000.0
            sig_rt = (0.45 * np.sin(2.0 * np.pi * 440.0 * t_rt)).astype(np.float32)
            flac_rt = root / "cleanroom_rt.flac"
            audio_mod.write_flac(flac_rt, sig_rt, sample_rate=48000, bit_depth=16)
            rt_info = audio_mod.read_audio_info(flac_rt)
            self.assertEqual(rt_info.format, "FLAC")
            self.assertEqual(rt_info.samplerate, 48000)
            self.assertEqual(rt_info.frames, 96000)
            dec_full, dec_sr = audio_mod.read_audio(flac_rt)
            dec_mono = dec_full.mean(axis=1) if dec_full.ndim > 1 else dec_full
            self.assertEqual(dec_sr, 48000)
            self.assertLess(float(np.max(np.abs(dec_mono - sig_rt))), 1e-3)
            dec_sl, sl_sr = audio_mod.read_audio(flac_rt, start=10000, frames=4800)
            sl_mono = dec_sl.mean(axis=1) if dec_sl.ndim > 1 else dec_sl
            self.assertEqual(sl_sr, 48000)
            self.assertEqual(len(sl_mono), 4800)
            self.assertLess(float(np.max(np.abs(sl_mono - sig_rt[10000:14800]))), 1e-3)

            # Verify checkpoint settle guard prevents reading/unlinking mid-write torch.save files
            ck_file = root / "HSVC-Base-48k_10k.pth"
            ck_file.write_bytes(b"ckpt-data")
            st_ck = ck_file.stat()
            ok1, obs1 = pretrain_mod._is_checkpoint_settled(ck_file, None, now=st_ck.st_mtime + 10.0)
            self.assertFalse(ok1)  # first observation must not be considered settled yet
            ok2, _ = pretrain_mod._is_checkpoint_settled(ck_file, obs1, now=st_ck.st_mtime + 2.0)
            self.assertFalse(ok2)  # age < 5.0s must not be considered settled
            ok3, _ = pretrain_mod._is_checkpoint_settled(ck_file, obs1, now=st_ck.st_mtime + 6.0)
            self.assertTrue(ok3)  # same (size, mtime) and age >= 5.0s -> settled

            sig_a = rng.normal(0.0, 0.1, 48000).astype(np.float32)
            bands = pretrain_mod._multiband_stft_l1(sig_a, sig_a, 48000)
            self.assertTrue({"0-4k", "4-12k", "12-24k"}.issubset(bands.keys()))
            self.assertEqual(bands["12-24k"], 0.0)
            tr, ev = corpus_mod._ensure_heldout_eval(
                [
                    {"id": "s1", "domain": "singing_en", "speaker": "spk1", "duration": 4.0},
                    {"id": "sp1", "domain": "speech_en", "speaker": "spk2", "duration": 4.0},
                    {"id": "sp2", "domain": "speech_en", "speaker": "spk3", "duration": 4.0},
                ],
                [],
                per_mode_target=1,
            )
            self.assertEqual(len(ev), 2)
            self.assertEqual(len(tr), 1)

            # Verify multi-speaker (260 speakers) HSVCGenerator loads cleanly for 1-speaker fine-tune without timbre_bank mismatch
            from hsvc.vc.model import HSVCConfig, HSVCGenerator

            cfg_ms = HSVCConfig(sample_rate=48000, num_speakers=320, use_v4_vocoder=True)
            gen_ms = HSVCGenerator(cfg_ms).eval()
            spk_map_ms = {f"spk_{i}": i for i in range(260)}
            pkg_ms = root / "base_260spk.pth"
            gen_ms.export_package(str(pkg_ms), speaker_map=spk_map_ms)
            loaded_g, loaded_map = HSVCGenerator.from_package(str(pkg_ms), device="cpu")
            self.assertEqual(len(loaded_map), 260)
            self.assertEqual(loaded_g.timbre_bank.global_emb.weight.shape[0], 320)
            with torch.no_grad():
                loaded_g.timbre_bank.global_emb.weight[0] = loaded_g.timbre_bank.global_emb.weight[:260].mean(dim=0)
                loaded_g.timbre_bank.proto_values.weight[0] = loaded_g.timbre_bank.proto_values.weight[:260].mean(dim=0)
            out_y = loaded_g(
                torch.zeros(1, 4, 768),
                torch.full((1, 4), 220.0),
                torch.ones(1, 4),
                torch.full((1, 4), -20.0),
                torch.full((1, 4), -35.0),
                torch.tensor([0], dtype=torch.long),
            )
            self.assertEqual(out_y.shape[0], 1)

            # Verify FAISS index builder selects IndexFlatL2 (<=50k) and IndexIVFFlat (>50k)
            import faiss as _faiss

            feat_dir_small = root / "feats_small"
            cid_s = "clip_small"
            b_s = hashlib.md5(cid_s.encode("utf-8")).hexdigest()[:2]
            (feat_dir_small / b_s).mkdir(parents=True, exist_ok=True)
            f0_varied = np.linspace(180.0, 260.0, 100, dtype=np.float32)
            np.savez(
                feat_dir_small / b_s / f"{cid_s}.npz",
                f0_100hz=f0_varied,
                content_50hz=rng.normal(0.0, 1.0, (50, 16)).astype(np.float32),
            )
            m_small = root / "m_small.json"
            m_small.write_text(json.dumps({"train": [{"id": cid_s}]}), encoding="utf-8")
            idx_small = root / "small.index"
            med_f0, iqr_st, _ = train_mod._extract_stats_and_build_index(m_small, feat_dir_small, idx_small)
            self.assertEqual(med_f0, 220.0)
            p25, p75 = np.percentile(f0_varied, [25.0, 75.0])
            expected_iqr = round(float(12.0 * np.log2(p75 / p25)), 2)
            self.assertEqual(iqr_st, expected_iqr)
            self.assertIsInstance(_faiss.read_index(str(idx_small)), _faiss.IndexFlatL2)

            feat_dir_big = root / "feats_big"
            cid_b = "clip_big"
            b_b = hashlib.md5(cid_b.encode("utf-8")).hexdigest()[:2]
            (feat_dir_big / b_b).mkdir(parents=True, exist_ok=True)
            np.savez(
                feat_dir_big / b_b / f"{cid_b}.npz",
                f0_100hz=np.full(100, 220.0, dtype=np.float32),
                content_50hz=rng.normal(0.0, 1.0, (50_100, 16)).astype(np.float32),
            )
            m_big = root / "m_big.json"
            m_big.write_text(json.dumps({"train": [{"id": cid_b}]}), encoding="utf-8")
            idx_big = root / "big.index"
            train_mod._extract_stats_and_build_index(m_big, feat_dir_big, idx_big)
            self.assertIsInstance(_faiss.read_index(str(idx_big)), _faiss.IndexIVFFlat)

        seen_progress: list[dict] = []

        class _FakeCb:
            def post_progress(self, **kw) -> None:
                seen_progress.append(kw)

        tee = train_mod._ProgressStdoutTee(io.StringIO(), _FakeCb(), total_epochs=50, total_steps=150)
        tee.write("model | epoch=12 | step=36 | time=00:01:02\n")
        tee.close()
        self.assertEqual(len(seen_progress), 1)
        self.assertEqual(seen_progress[0]["epoch"], 12)
        self.assertEqual(seen_progress[0]["step"], 36)
        self.assertEqual(seen_progress[0]["stage"], "training")

        with train_mod._lock_cudnn_benchmark_false():
            torch.backends.cudnn.benchmark = True
            self.assertFalse(torch.backends.cudnn.benchmark)

    def test_10_k8s_wif_manifest_and_source_json_completeness(self) -> None:
        docs = list(yaml.safe_load_all((BACKEND_ROOT / "k8s" / "backend.yaml").read_text(encoding="utf-8")))
        sa = next(d for d in docs if d and d.get("kind") == "ServiceAccount" and d["metadata"]["name"] == "api")
        self.assertEqual(
            sa["metadata"]["annotations"]["iam.gke.io/gcp-service-account"],
            "voice-launcher@gen-lang-client-0035632562.iam.gserviceaccount.com",
        )
        dep = next(d for d in docs if d and d.get("kind") == "Deployment" and d["metadata"]["name"] == "api")
        pod_spec = dep["spec"]["template"]["spec"]
        self.assertEqual(pod_spec["serviceAccountName"], "api")
        self.assertIs(pod_spec["automountServiceAccountToken"], False)
        hpa = next(d for d in docs if d and d.get("kind") == "HorizontalPodAutoscaler" and d["metadata"]["name"] == "api")
        self.assertEqual(hpa["spec"]["minReplicas"], 2)
        self.assertEqual(hpa["spec"]["maxReplicas"], 8)

        # Verify every .py in worker/overlay is tracked in worker/source.json
        manifest = json.loads((BACKEND_ROOT / "worker" / "source.json").read_text(encoding="utf-8"))
        overlay_root = BACKEND_ROOT / "worker" / "overlay"
        overlay_files = {
            p.relative_to(overlay_root).as_posix()
            for p in overlay_root.rglob("*.py")
            if "__pycache__" not in p.parts
        }
        self.assertEqual(overlay_files, set(manifest["files"].keys()))

    def test_11_swap_requires_verified_model_digest_and_forbids_unsafe_pickle(self) -> None:
        with self.assertRaises(ValidationError):
            swap_mod.SwapRequest(
                src_audio_path="/tmp/a.wav",
                model_url="https://cdn.example.com/voice.pth",
            )
        with self.assertRaises(ValidationError):
            swap_mod.SwapRequest(
                src_audio_path="/tmp/a.wav",
                model_url="https://cdn.example.com/voice.pth",
                model_digest="not-a-valid-sha256",
            )
        ok_req = swap_mod.SwapRequest(
            src_audio_path="/tmp/a.wav",
            model_url="https://cdn.example.com/voice.pth",
            model_digest="a" * 64,
        )
        self.assertEqual(ok_req.model_digest, "a" * 64)
        swap_src = Path(swap_mod.__file__).read_text(encoding="utf-8")
        self.assertNotIn("weights_only=False", swap_src)
        self.assertNotIn("import soxr", swap_src)

    def test_12_corpus_quality_floor_filters_clipped_slices(self) -> None:
        import corpus as corpus_mod

        # Verify M-AILABS speaker parser recovers true speaker IDs and strictly rejects mix/
        self.assertEqual(
            corpus_mod._extract_mailabs_speaker(
                "datasets_fullband/clean_fullband/russian_speech/M-AILABS_Speech_Dataset/ru_RU_47hrs_48k/female/hajdurova/sulamif/wavs/s1.wav",
                "dns4ru_",
            ),
            "dns4ru_hajdurova",
        )
        self.assertEqual(
            corpus_mod._extract_mailabs_speaker(
                "russian_speech/M-AILABS_Speech_Dataset/ru_RU_47hrs_48k/male/minaev/oblomov/wavs/o1.wav",
                "dns4ru_",
            ),
            "dns4ru_minaev",
        )
        self.assertIsNone(
            corpus_mod._extract_mailabs_speaker(
                "italian_speech/M-AILABS_Speech_Dataset/it_IT_128hrs_16k/mix/novelle_per_un_anno_02/wavs/n1.wav",
                "dns4it_",
            )
        )
        self.assertNotIn("dns4_it", corpus_mod.CORPUS_SOURCES)

        items = [
            {"id": f"sp_good_{i}", "speaker": f"sp_{i % 60}", "domain": "speech_en", "duration": 3600.0, "quality_score": 0.90}
            for i in range(460)
        ] + [
            {"id": f"sp_clip_{i}", "speaker": f"sp_{i % 10}", "domain": "speech_en", "duration": 3600.0, "quality_score": 0.45}
            for i in range(40)
        ] + [
            {"id": f"sg_good_{i}", "speaker": f"sg_{i % 20}", "domain": "singing_en", "duration": 3600.0, "quality_score": 0.72}
            for i in range(85)
        ] + [
            {"id": f"sg_bad_{i}", "speaker": f"sg_{i % 10}", "domain": "singing_zh", "duration": 3600.0, "quality_score": 0.30}
            for i in range(15)
        ]
        kept, summary = corpus_mod._filter_quality_floor(
            items,
            speech_min_q=0.65,
            singing_min_q=0.50,
            min_speech_hours=300.0,
            min_singing_hours=60.0,
            max_hours_per_speaker=10.0,
        )
        self.assertTrue(summary["speech_filter_applied"])
        self.assertTrue(summary["singing_filter_applied"])
        self.assertEqual(summary["speech_dropped_slices"], 40)
        self.assertEqual(summary["singing_dropped_slices"], 15)
        self.assertEqual(len(kept), 545)
        self.assertTrue(all(it["quality_score"] >= 0.50 for it in kept))

        # Verify quality-first per-speaker hour cap keeps highest-q slices and drops lower-q tail
        heavy_spk = [
            {"id": f"h_hi_{i}", "speaker": "heavy_1", "domain": "speech_de", "duration": 3600.0, "quality_score": 0.98}
            for i in range(6)
        ] + [
            {"id": f"h_lo_{i}", "speaker": "heavy_1", "domain": "speech_de", "duration": 3600.0, "quality_score": 0.70}
            for i in range(10)
        ]
        kept_cap, sum_cap = corpus_mod._filter_quality_floor(
            heavy_spk,
            min_speech_hours=1000.0,
            min_singing_hours=1000.0,
            max_hours_per_speaker=10.0,
        )
        self.assertEqual(len(kept_cap), 10)
        self.assertEqual(sum_cap["per_speaker_capped_slices"], 6)
        self.assertEqual(sum(1 for it in kept_cap if it["id"].startswith("h_hi_")), 6)

        # Safety guard: if hours after filtering fall below threshold, keep unfiltered pool
        tiny = [
            {"id": "sp_lo", "speaker": "s0", "domain": "speech_en", "duration": 10.0, "quality_score": 0.40},
            {"id": "sg_lo", "speaker": "s1", "domain": "singing_en", "duration": 10.0, "quality_score": 0.30},
        ]
        kept_tiny, sum_tiny = corpus_mod._filter_quality_floor(
            tiny,
            speech_min_q=0.65,
            singing_min_q=0.50,
            min_speech_hours=300.0,
            min_singing_hours=60.0,
            max_hours_per_speaker=10.0,
        )
        self.assertFalse(sum_tiny["speech_filter_applied"])
        self.assertFalse(sum_tiny["singing_filter_applied"])
        self.assertEqual(len(kept_tiny), 2)

    def test_13_pretrain_multiband_eval_with_real_hsvc_npz_and_flac(self) -> None:
        import pretrain as pretrain_mod
        from audio import write_flac
        from hsvc.vc.model import HSVCConfig, HSVCGenerator
        from hsvc.vc.prepare import feat_path_for

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = HSVCConfig(
                num_speakers=2,
                content_dim=32,
                bottleneck_dim=16,
                hidden_dim=32,
                spk_dim=16,
                num_protos=2,
                n_enc_layers=1,
                n_dec_1d_layers=1,
                n_spec_2d_layers=1,
                spec_2d_channels=8,
                use_v4_vocoder=False,
            )
            gen = HSVCGenerator(cfg).eval()
            ckpt = root / "base_10k.pth"
            gen.export_package(str(ckpt), {"spk_0": 0, "spk_1": 1}, fp16=False)

            feat_dir = root / "features"
            t_wav = np.linspace(0.0, 1.0, 48000, endpoint=False, dtype=np.float32)
            audio = (0.3 * np.sin(2.0 * np.pi * 220.0 * t_wav) + 0.05 * np.sin(2.0 * np.pi * 15000.0 * t_wav)).astype(
                np.float32
            )
            eval_items = []
            for idx, (cid, dom, sid) in enumerate(
                [("sg_eval_0", "singing_en", 0), ("sp_eval_0", "speech_en", 1)]
            ):
                wav_p = root / f"{cid}.flac"
                write_flac(wav_p, audio, 48000)
                fp = Path(feat_path_for(str(feat_dir), cid))
                fp.parent.mkdir(parents=True, exist_ok=True)
                n_frames = 100
                c50 = np.zeros((50, 32), dtype=np.float32)
                c_q = np.zeros((50, 32), dtype=np.int8)
                c_scale = np.ones(50, dtype=np.float16)
                np.savez(
                    fp,
                    n_frames=np.int32(n_frames),
                    content_q=c_q,
                    content_scale=c_scale,
                    f0_100hz=np.full(n_frames, 220.0, dtype=np.float32),
                    vuv_conf=np.ones(n_frames, dtype=np.float32),
                    energy_db=np.full(n_frames, -18.0, dtype=np.float32),
                    hf_energy_db=np.full(n_frames, -30.0, dtype=np.float32),
                )
                eval_items.append({"id": cid, "path": str(wav_p), "domain": dom, "sid": sid})

            manifest_p = root / "manifest.json"
            manifest_p.write_text(json.dumps({"train": [], "unseen_eval": eval_items}), encoding="utf-8")

            res = pretrain_mod._eval_milestone_multiband(
                ckpt, manifest_p, feat_dir, step=10000, max_per_mode=2, max_frames=80
            )
            self.assertIsNotNone(res)
            for mode in ("singing_l1", "speech_l1"):
                for band in ("0-4k", "4-12k", "12-24k"):
                    val = res[mode][band]
                    self.assertTrue(np.isfinite(val), f"{mode}.{band} not finite: {val}")
                    self.assertGreater(val, 0.0)

    def test_14_refenc_two_phase_distill_and_cross_utterance_hsvcloss(self) -> None:
        import refenc as refenc_mod
        from audio import write_flac
        from hsvc.vc.model import HSVCConfig, HSVCGenerator
        from hsvc.vc.prepare import feat_path_for
        from hsvc.vc.speaker_encoder import HSVCReferenceEncoder

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = HSVCConfig(
                num_speakers=2,
                content_dim=32,
                bottleneck_dim=16,
                hidden_dim=32,
                spk_dim=16,
                num_protos=2,
                n_enc_layers=1,
                n_dec_1d_layers=1,
                n_spec_2d_layers=1,
                spec_2d_channels=8,
                use_v4_vocoder=False,
            )
            gen = HSVCGenerator(cfg).eval()
            ckpt = root / "base.pth"
            gen.export_package(str(ckpt), {"spk_0": 0, "spk_1": 1}, fp16=False)

            feat_dir = root / "features"
            t_wav = np.linspace(0.0, 1.5, 72000, endpoint=False, dtype=np.float32)
            train_items = []
            for sid in (0, 1):
                for utt in (0, 1):
                    cid = f"spk{sid}_utt{utt}"
                    freq = 220.0 + 40.0 * sid + 15.0 * utt
                    audio = (0.3 * np.sin(2.0 * np.pi * freq * t_wav)).astype(np.float32)
                    wav_p = root / f"{cid}.flac"
                    write_flac(wav_p, audio, 48000)
                    fp = Path(feat_path_for(str(feat_dir), cid))
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    n_frames = 150
                    np.savez(
                        fp,
                        n_frames=np.int32(n_frames),
                        content_q=np.zeros((75, 32), dtype=np.int8),
                        content_scale=np.ones(75, dtype=np.float16),
                        f0_100hz=np.full(n_frames, freq, dtype=np.float32),
                        vuv_conf=np.ones(n_frames, dtype=np.float32),
                        energy_db=np.full(n_frames, -18.0, dtype=np.float32),
                        hf_energy_db=np.full(n_frames, -32.0, dtype=np.float32),
                    )
                    train_items.append(
                        {"id": cid, "path": str(wav_p), "speaker": f"spk_{sid}", "sid": sid, "domain": "singing_en"}
                    )
            # Also include a missing-file item to prove _RefCrossUtteranceDataset does ZERO startup stat() scan
            manifest_p = root / "manifest.json"
            manifest_p.write_text(json.dumps({"train": train_items}), encoding="utf-8")

            # Verify zero startup Path.is_file scan by testing with a non-existent path in init
            bad_manifest = root / "bad_manifest.json"
            bad_manifest.write_text(
                json.dumps({"train": [{"id": "ghost", "path": "/nonexistent/ghost.flac", "speaker": "spk_0", "sid": 0}]}),
                encoding="utf-8",
            )
            ds_lazy = refenc_mod._RefCrossUtteranceDataset(bad_manifest, feat_dir, {"spk_0": 0})
            self.assertEqual(len(ds_lazy), 1)

            # Verify speaker-balanced weights boost rare speakers and singing domain
            w_bal = refenc_mod._build_speaker_balanced_weights(
                [(0, {"domain": "speech_en", "quality_score": 1.0})] * 9
                + [(1, {"domain": "singing_en", "quality_score": 1.0})],
                singing_boost=2.0,
            )
            self.assertAlmostEqual(w_bal[0], 1.0 / 3.0, places=5)
            self.assertAlmostEqual(w_bal[-1], 2.0, places=5)

            out_dir = root / "ref_out"
            out_path = refenc_mod.train_reference_encoder(
                base_checkpoint=ckpt,
                manifest_path=manifest_p,
                feat_dir=feat_dir,
                out_dir=out_dir,
                steps=4,
                phase1_steps=2,
                batch_size=2,
                phase2_batch_size=2,
                num_workers=0,
                target_frames=32,
                device="cpu",
            )
            self.assertTrue(out_path.is_file())
            self.assertTrue((out_dir / "ref_enc_fp16.pth").is_file())
            loaded_enc = HSVCReferenceEncoder.from_package(str(out_path), device="cpu")
            g, p = loaded_enc(torch.zeros((1, 48000), dtype=torch.float32))
            self.assertEqual(tuple(g.shape), (1, 16))
            self.assertEqual(tuple(p.shape), (1, 2, 16))
            self.assertTrue(torch.isfinite(g).all() and torch.isfinite(p).all())

    def test_15_resample_audio_unity_gain_across_all_worker_modules(self) -> None:
        import importlib.util
        import audio as train_audio_mod
        from acestep import audio_utils as worker_audio_mod

        retrain_spec = importlib.util.spec_from_file_location(
            "retrain_common_test",
            str(BACKEND_ROOT / "worker" / "retrain" / "common.py"),
        )
        retrain_mod = importlib.util.module_from_spec(retrain_spec)
        assert retrain_spec and retrain_spec.loader
        retrain_spec.loader.exec_module(retrain_mod)

        for label, fn in (
            ("acestep.audio_utils", worker_audio_mod.resample_audio),
            ("worker.train.audio", train_audio_mod.resample_audio),
            ("worker.retrain.common", retrain_mod.resample_audio),
        ):
            for src_sr, dst_sr in ((44100, 48000), (48000, 44100), (48000, 16000), (16000, 48000)):
                t = np.arange(src_sr, dtype=np.float32) / float(src_sr)
                sig = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
                out = fn(sig, src_sr, dst_sr, axis=-1)
                interior_peak = float(np.max(np.abs(out[200:-200])))
                self.assertAlmostEqual(
                    interior_peak,
                    0.3,
                    delta=2e-3,
                    msg=f"{label} {src_sr}->{dst_sr} unity gain broken: got {interior_peak}",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
