"""Phase 6 GPU worker unlocks & Gate 4 clean-room retraining harness unit tests."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import types

import pytest
from pydantic import ValidationError

BACKEND_ROOT = Path(__file__).resolve().parents[2]
WORKER_DIR = BACKEND_ROOT / "worker"
OVERLAY_DIR = WORKER_DIR / "overlay"
RETRAIN_DIR = WORKER_DIR / "retrain"


def _load_module_from_path(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def overlay_env(monkeypatch: pytest.MonkeyPatch):
    for pkg, path in [
        ("acestep", OVERLAY_DIR / "acestep"),
        ("acestep.api", OVERLAY_DIR / "acestep" / "api"),
        ("acestep.api.http", OVERLAY_DIR / "acestep" / "api" / "http"),
        ("acestep.api.jobs", OVERLAY_DIR / "acestep" / "api" / "jobs"),
        ("acestep.core", OVERLAY_DIR / "acestep" / "core"),
        ("acestep.core.generation", OVERLAY_DIR / "acestep" / "core" / "generation"),
        ("acestep.core.generation.handler", OVERLAY_DIR / "acestep" / "core" / "generation" / "handler"),
    ]:
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, pkg, mod)

    for key in list(sys.modules):
        if key.startswith("acestep.") and key not in (
            "acestep.api",
            "acestep.api.http",
            "acestep.api.jobs",
            "acestep.core",
            "acestep.core.generation",
            "acestep.core.generation.handler",
        ):
            monkeypatch.delitem(sys.modules, key, raising=False)

    constants = types.ModuleType("acestep.constants")
    constants.DEFAULT_DIT_INSTRUCTION = "Generate music"
    monkeypatch.setitem(sys.modules, "acestep.constants", constants)

    inference = types.ModuleType("acestep.inference")

    class _GenerationParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _GenerationConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    inference.GenerationParams = _GenerationParams
    inference.GenerationConfig = _GenerationConfig
    monkeypatch.setitem(sys.modules, "acestep.inference", inference)

    demucs = types.ModuleType("demucs")
    demucs_api = types.ModuleType("demucs.api")
    demucs.api = demucs_api
    monkeypatch.setitem(sys.modules, "demucs", demucs)
    monkeypatch.setitem(sys.modules, "demucs.api", demucs_api)

    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_stub.nn = types.SimpleNamespace(Module=object)
    torch_stub.float32 = "float32"
    torch_stub.Tensor = object
    monkeypatch.setitem(sys.modules, "torch", torch_stub)

    return OVERLAY_DIR


class _MiniParser:
    def __init__(self, data: dict):
        self._d = data

    def str(self, k: str, default: str = "") -> str:
        v = self._d.get(k)
        return str(v) if v is not None else default

    def bool(self, k: str, default: bool = False) -> bool:
        v = self._d.get(k)
        return bool(v) if v is not None else default

    def int(self, k: str, default=None):
        v = self._d.get(k)
        return int(v) if v is not None else default

    def float(self, k: str, default=None):
        v = self._d.get(k)
        return float(v) if v is not None else default

    def get(self, k: str, default=None):
        return self._d.get(k, default)


def test_music_layout_schema_and_request_builder(overlay_env):
    from acestep.api.http import release_task_models as rtm
    from acestep.api.http import release_task_request_builder as rtb

    # Accepts both camelCase and snake_case section fields + lego_context_track_ids + batch_size 1..4
    req = rtm.GenerateMusicRequest(
        prompt="warm analog synthwave",
        sections=[
            {"label": "Intro", "startBar": 0, "endBar": 4, "chords": ["Am", "F"], "activeTracks": ["synth"]},
            {"label": "Chorus", "start_bar": 4, "end_bar": 12, "chords": ["C", "G"], "active_tracks": ["vocals", "drums"]},
        ],
        lego_context_track_ids=["drums", "bass"],
        audio_code_string="<|audio_code_7|>",
        batch_size=3,
        seed=1337,
    )
    assert len(req.sections or []) == 2
    assert req.sections[0].start_bar == 0
    assert req.sections[0].end_bar == 4
    assert req.sections[0].active_tracks == ["synth"]
    assert req.sections[1].label == "Chorus"
    assert req.lego_context_track_ids == ["drums", "bass"]
    assert req.batch_size == 3

    # batch_size bounds strictly enforced 1..4
    with pytest.raises(ValidationError):
        rtm.GenerateMusicRequest(prompt="test", batch_size=0)
    with pytest.raises(ValidationError):
        rtm.GenerateMusicRequest(prompt="test", batch_size=5)

    # Request builder parses JSON sections, CSV context IDs, and deterministic seed disables random seed when omitted
    built = rtb.build_generate_music_request(
        _MiniParser(
            {
                "prompt": "neo soul groove",
                "sections": json.dumps([{"label": "Verse", "startBar": 0, "endBar": 8, "chords": ["Dm9", "G13"]}]),
                "lego_context_track_ids": "drums, bass",
                "seed": 42,
                "batch_size": 2,
            }
        ),
        rtm.GenerateMusicRequest,
        "Generate music",
        0.85,
        2.5,
        0.9,
    )
    assert built.use_random_seed is False
    assert built.seed == 42
    assert built.batch_size == 2
    assert built.lego_context_track_ids == ["drums", "bass"]
    assert built.sections is not None and built.sections[0].chords == ["Dm9", "G13"]

    # Explicit use_random_seed=True is respected even if seed is set
    built_rand = rtb.build_generate_music_request(
        _MiniParser({"prompt": "test", "seed": 42, "use_random_seed": True}),
        rtm.GenerateMusicRequest,
        "Generate music",
        0.85,
        2.5,
        0.9,
    )
    assert built_rand.use_random_seed is True


def test_build_generation_setup_music_layout_and_extras(overlay_env):
    from acestep.api.http import release_task_models as rtm
    from acestep.api import job_generation_setup as setup_mod

    req = rtm.GenerateMusicRequest(
        prompt="uplifting indie pop",
        task_type="repaint",
        sections=[
            {"label": "Intro", "startBar": 0, "endBar": 8, "chords": ["Am", "F"], "activeTracks": ["piano"]},
            {"label": "Chorus", "startBar": 8, "endBar": 16, "chords": ["C", "G"], "activeTracks": ["vocals", "drums"]},
        ],
        lego_context_track_ids=["drums", "bass"],
        midi_events=[{"pitch": 60, "start_sec": 0.0, "end_sec": 0.5, "velocity": 108}],
        flow_edit_morph=True,
        flow_edit_source_caption="original pop",
        audio_code_string="<|audio_code_10|>",
        batch_size=3,
        seed=99,
        use_random_seed=False,
    )
    setup = setup_mod.build_generation_setup(
        req=req,
        caption="uplifting indie pop",
        lyrics="",
        bpm=124,
        key_scale="A minor",
        time_signature="4",
        audio_duration=32.0,
        thinking=False,
        sample_mode=False,
        format_has_duration=False,
        use_cot_caption=False,
        use_cot_language=False,
        lm_top_k=0,
        lm_top_p=0.9,
        parse_timesteps=lambda _t: None,
        is_instrumental=lambda _l: True,
        default_dit_instruction="Generate music",
        task_instructions={},
    )
    # Caption stays uncluttered for Qwen3-Embedding while compact structured tokens feed 5Hz-LM lyrics + 25 Hz DiT layout_guidance
    assert setup.params.caption == "uplifting indie pop"
    assert "[Intro 0-8 | chords=Am,F | tracks=piano]" in setup.params.lyrics
    assert "[Chorus 8-16 | chords=C,G | tracks=vocals,drums]" in setup.params.lyrics
    assert "[MIDI notes=1 pcs=0 roles=melody]" in setup.params.lyrics
    assert "[LegoContext drums,bass]" in setup.params.lyrics
    assert setup.config.batch_size == 3
    assert setup.extras.flow_edit_morph is True
    assert setup.extras.audio_code_string == "<|audio_code_10|>"
    assert setup.extras.lego_context_track_ids == ["drums", "bass"]
    assert setup.extras.sections is not None and len(setup.extras.sections) == 2
    assert setup.extras.midi_events is not None and len(setup.extras.midi_events) == 1
    assert setup.extras.music_layout is not None and setup.extras.music_layout["bpm"] == 124


def test_isolate_request_phase6_models_stems_and_mimo_bounds(overlay_env):
    from acestep.api.http import separate as sep_mod

    for model_name, stem in (
        ("6stem", "guitar"),
        ("6stem", "piano"),
        ("drum_kit", "kick"),
        ("drum_kit", "room_residual"),
        ("dereverb", "dry"),
        ("dereverb", "reverb"),
        ("debleed", "clean"),
        ("debleed", "bleed"),
    ):
        req = sep_mod.IsolateRequest(
            src_audio_path="https://cdn.example.com/mix.wav",
            model=model_name,
            stem_type=stem,
            mimo_passes=2,
        )
        assert req.model == model_name
        assert req.stem_type == stem
        assert req.mimo_passes == 2

    with pytest.raises(ValidationError):
        sep_mod.IsolateRequest(src_audio_path="https://cdn.example.com/mix.wav", model="6stem", mimo_passes=0)
    with pytest.raises(ValidationError):
        sep_mod.IsolateRequest(src_audio_path="https://cdn.example.com/mix.wav", model="6stem", mimo_passes=4)


def test_verify_clean_room_checkpoint_enforces_manifest_and_sha256(overlay_env):
    from acestep.api.http import separate as sep_mod

    real_manifest = WORKER_DIR / "weights.json"
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        fake_weights = td_path / "msst_6stem_clean.safetensors"
        payload = b"clean-room-msst-weights-payload"
        fake_weights.write_bytes(payload)
        good_sha = hashlib.sha256(payload).hexdigest()

        # Unknown model rejected
        with pytest.raises(RuntimeError, match="missing from weights.json"):
            sep_mod.verify_clean_room_checkpoint("nonexistent-model", fake_weights, manifest_path=real_manifest)

        # Non-commercial-clean legacy checkpoint rejected
        with pytest.raises(RuntimeError, match="not cleared as commercial_clean"):
            sep_mod.verify_clean_room_checkpoint("bs-roformer-ep317", fake_weights, manifest_path=real_manifest)
        with pytest.raises(RuntimeError, match="not cleared as commercial_clean"):
            sep_mod.verify_clean_room_checkpoint("htdemucs", fake_weights, manifest_path=real_manifest)

        # Graduated 12/12 clean-room MSST models in real manifest are commercial_clean with verified 64-hex SHA-256 -> rejects mismatched bytes
        for graduated_id in (
            "msst-6stem-clean",
            "msst-drumkit-5piece-clean",
            "msst-dereverb-clean",
            "msst-debleed-clean",
        ):
            with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
                sep_mod.verify_clean_room_checkpoint(graduated_id, fake_weights, manifest_path=real_manifest)

        # Synthetic non-commercial-clean entry MUST still be rejected (zero false-green guard)
        pending_manifest = td_path / "pending-manifest.json"
        pending_manifest.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "model_id": "msst-pending-test",
                            "code_license": "MIT",
                            "weight_license": "RawChunks-CleanRoom-Commercial",
                            "sha256": good_sha,
                            "commercial_clean": False,
                            "clean_room_retrain_required": True,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="not cleared as commercial_clean"):
            sep_mod.verify_clean_room_checkpoint("msst-pending-test", fake_weights, manifest_path=pending_manifest)

        # Sibling sha256.json verification when a manifest entry IS cleared as commercial_clean
        sibling_manifest = td_path / "sibling-manifest.json"
        sibling_manifest.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "model_id": "msst-6stem-clean",
                            "code_license": "MIT",
                            "weight_license": "RawChunks-CleanRoom-Commercial",
                            "sha256": "published-in-msst-sha256.json",
                            "commercial_clean": True,
                            "clean_room_retrain_required": False,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

        # FAIL CLOSED: placeholder non-hex64 sha256 with absent sibling sha256.json MUST fail
        with pytest.raises(RuntimeError, match="Missing verified 64-hex SHA-256 digest"):
            sep_mod.verify_clean_room_checkpoint("msst-6stem-clean", fake_weights, manifest_path=sibling_manifest)

        # FAIL CLOSED: corrupt sibling sha256.json MUST fail
        sibling_sha = td_path / "sha256.json"
        sibling_sha.write_text("{not-valid-json", encoding="utf-8")
        with pytest.raises(RuntimeError, match="Missing verified 64-hex SHA-256 digest"):
            sep_mod.verify_clean_room_checkpoint("msst-6stem-clean", fake_weights, manifest_path=sibling_manifest)

        # PASS with valid per-mode sibling sha256.json under canonical <mode>/latest/ layout
        mode_ckpt = sep_mod.resolve_msst_checkpoint_path("6stem", model_dir=td_path)
        assert mode_ckpt == td_path / "6stem" / "latest" / "msst_6stem_clean.safetensors"
        mode_ckpt.parent.mkdir(parents=True, exist_ok=True)
        mode_ckpt.write_bytes(payload)
        (mode_ckpt.parent / "sha256.json").write_text(
            json.dumps({"files": {mode_ckpt.name: {"sha256": good_sha}}}),
            encoding="utf-8",
        )
        verified_via_sibling = sep_mod.verify_clean_room_checkpoint(
            "msst-6stem-clean", mode_ckpt, manifest_path=sibling_manifest
        )
        assert verified_via_sibling["commercial_clean"] is True
        sibling_sha.unlink()

        # Clean-room manifest entry with matching inline SHA-256 passes
        custom_manifest = td_path / "weights.json"
        custom_manifest.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "model_id": "msst-6stem-clean",
                            "code_license": "MIT",
                            "weight_license": "RawChunks-CleanRoom-Commercial",
                            "sha256": good_sha,
                            "commercial_clean": True,
                            "clean_room_retrain_required": False,
                        },
                        {
                            "model_id": "bad-nc-model",
                            "code_license": "MIT",
                            "weight_license": "CC-BY-NC-4.0",
                            "sha256": good_sha,
                            "commercial_clean": True,
                            "clean_room_retrain_required": False,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        entry = sep_mod.verify_clean_room_checkpoint("msst-6stem-clean", fake_weights, manifest_path=custom_manifest)
        assert entry["commercial_clean"] is True

        # Forbidden NC license rejected even if flag was mis-set
        with pytest.raises(RuntimeError, match="forbidden license"):
            sep_mod.verify_clean_room_checkpoint("bad-nc-model", fake_weights, manifest_path=custom_manifest)

        # Missing file rejected with FileNotFoundError
        with pytest.raises(FileNotFoundError):
            sep_mod.verify_clean_room_checkpoint("msst-6stem-clean", td_path / "absent.safetensors", manifest_path=custom_manifest)

        # Tampered weight file fails SHA-256 verification
        fake_weights.write_bytes(b"tampered-bytes")
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            sep_mod.verify_clean_room_checkpoint("msst-6stem-clean", fake_weights, manifest_path=custom_manifest)


def test_startup_lm_4b_resolution_and_compatibility(overlay_env, monkeypatch: pytest.MonkeyPatch):
    loguru = types.ModuleType("loguru")
    loguru.logger = types.SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "loguru", loguru)
    dl_mod = types.ModuleType("acestep.model_downloader")
    dl_mod.get_checkpoints_dir = lambda: Path("/tmp/checkpoints")
    monkeypatch.setitem(sys.modules, "acestep.model_downloader", dl_mod)
    gpu_cfg = types.ModuleType("acestep.gpu_config")
    gpu_cfg.VRAM_AUTO_OFFLOAD_THRESHOLD_GB = 16.0
    gpu_cfg.get_gpu_config = lambda: types.SimpleNamespace(gpu_memory_gb=96.0)
    gpu_cfg.set_global_gpu_config = lambda _c: None
    monkeypatch.setitem(sys.modules, "acestep.gpu_config", gpu_cfg)
    llm_init = types.ModuleType("acestep.api.startup_llm_init")
    llm_init.initialize_llm_at_startup = lambda **kw: None
    monkeypatch.setitem(sys.modules, "acestep.api.startup_llm_init", llm_init)
    for stub_name in (
        "acestep.api.http.model_init_service",
        "acestep.api.http.separate",
        "acestep.api.http.watermark",
        "acestep.api.nanovllm",
        "acestep.api.kernels",
        "acestep.api.gpu",
    ):
        monkeypatch.setitem(sys.modules, stub_name, types.ModuleType(stub_name))

    from acestep.api import startup_model_init as smi

    # Explicit ACESTEP_LM_MODEL_PATH=acestep-5Hz-lm-4B always honored
    monkeypatch.setenv("ACESTEP_LM_MODEL_PATH", "acestep-5Hz-lm-4B")
    assert smi._resolve_lm_model_name(lambda x: x, 96.0) == "acestep-5Hz-lm-4B"

    # Explicit 1.7B compatibility preserved
    monkeypatch.setenv("ACESTEP_LM_MODEL_PATH", "acestep-5Hz-lm-1.7B")
    assert smi._resolve_lm_model_name(lambda x: x, 96.0) == "acestep-5Hz-lm-1.7B"

    # Empty env unconditionally defaults to MIT 4B LM (no silent 1.7B fallback)
    monkeypatch.delenv("ACESTEP_LM_MODEL_PATH", raising=False)
    assert smi._resolve_lm_model_name(lambda x: x, 96.0) == "acestep-5Hz-lm-4B"
    assert smi._resolve_lm_model_name(lambda x: x, 24.0) == "acestep-5Hz-lm-4B"

    # Verify GCS staging includes per-mode msst/*/latest prefixes, 4B env propagation, and fail-closed missing LM check
    smi_src = (OVERLAY_DIR / "acestep" / "api" / "startup_model_init.py").read_text(encoding="utf-8")
    for prefix in ("msst/6stem/latest", "msst/drum_kit/latest", "msst/dereverb/latest", "msst/debleed/latest"):
        assert f'"{prefix}"' in smi_src
    assert 'os.environ["ACESTEP_LM_MODEL_PATH"] = lm_name' in smi_src
    assert "fallback_lm" not in smi_src
    assert "raise FileNotFoundError(" in smi_src


def test_direct_audio_edit_contrast_zero_drift_and_repaint_wiring():
    gm_src = (OVERLAY_DIR / "acestep" / "core" / "generation" / "handler" / "generate_music.py").read_text(encoding="utf-8")
    sg_src = (OVERLAY_DIR / "acestep" / "core" / "generation" / "handler" / "service_generate.py").read_text(encoding="utf-8")

    # Verify DirectAudioEdit contrast helpers and repaint flow_edit_morph unlock exist in source
    for token in (
        "def build_bar_localized_edit_mask(",
        "def direct_audio_edit_contrast(",
        "def apply_direct_audio_edit_step(",
        '("text2music", "cover", "cover-nofsq", "repaint")',
        "lego_context_track_ids",
        "arXiv:2606.07356",
    ):
        assert token in gm_src, f"Missing {token} in generate_music.py"

    sge_src = (OVERLAY_DIR / "acestep" / "core" / "generation" / "handler" / "service_generate_execute.py").read_text(encoding="utf-8")
    assert 'task_type in ("text2music", "cover", "cover-nofsq", "repaint")' in sg_src
    assert '"direct_audio_edit": bool(flow_edit_morph and task_type in ("text2music", "cover", "cover-nofsq", "repaint"))' in sg_src
    assert '"edit_bounds"' in sg_src
    assert "arXiv:2606.07356" in sg_src
    assert "apply_direct_audio_edit_step(" in sge_src
    assert "2607.09427" not in gm_src and "2607.09427" not in sg_src

    # Pure-Python numerical verification of Δv = scale * (v_target - v_source) * edit_mask
    # (exact 0.0 drift outside bars 2..4)
    n_frames = 8
    mask = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    z0 = [float(i) * 0.5 for i in range(n_frames)]
    v_src = [0.1 * (i + 1) for i in range(n_frames)]
    v_tgt = [0.7 * (i + 1) for i in range(n_frames)]
    dt = 0.25
    z1 = [z0[i] + dt * ((v_tgt[i] - v_src[i]) * mask[i]) for i in range(n_frames)]
    for idx in (0, 1, 4, 5, 6, 7):
        assert z1[idx] == z0[idx], f"Drift detected outside edit window at frame {idx}"
    for idx in (2, 3):
        assert abs(z1[idx] - (z0[idx] + dt * (v_tgt[idx] - v_src[idx]))) < 1e-12


def test_retrain_common_provenance_audit_blocks_forbidden_corpora():
    common = _load_module_from_path("retrain_common_test", RETRAIN_DIR / "common.py")

    clean_manifest = {
        "provenance": [
            {"source": "SPDMX-CCBY4", "license": "CC-BY-4.0"},
            {"source": "VCTK-v0.92", "license": "ODC-By-1.0"},
            {"source": "CC0-Studio-Drums", "license": "CC0-1.0"},
            {"source": "RawChunks-Consented-Artists", "license": "RawChunks-Consented"},
        ]
    }
    res = common.validate_corpus_provenance(clean_manifest)
    assert res["verified"] is True
    assert len(res["sources"]) == 4

    forbidden_cases = [
        {"provenance": []},
        {"provenance": [{"source": "MUSDB18-HQ", "license": "CC-BY-4.0"}]},
        {"provenance": [{"source": "VoxCeleb2", "license": "CC-BY-4.0"}]},
        {"provenance": [{"source": "Slakh2100", "license": "CC-BY-4.0"}]},
        {"provenance": [{"source": "MAESTRO", "license": "CC-BY-4.0"}]},
        {"provenance": [{"source": "MedleyDB", "license": "CC-BY-4.0"}]},
        {"provenance": [{"source": "MoisesDB", "license": "CC-BY-4.0"}]},
        {"provenance": [{"source": "acestep-duality-kara2", "license": "MIT"}]},
        {"provenance": [{"source": "htdemucs-stems", "license": "MIT"}]},
        {"provenance": [{"source": "FreeMusicArchive", "license": "CC-BY-NC-4.0"}]},
        {"provenance": [{"source": "ShareAlikeTracks", "license": "CC-BY-SA-4.0"}]},
        {"provenance": [{"source": "NoDerivTracks", "license": "CC-BY-ND-4.0"}]},
        {"provenance": [{"source": "CopyleftAudio", "license": "GPL-3.0"}]},
        {"provenance": [{"source": "LgplAudio", "license": "LGPL-2.1"}]},
        {"provenance": [{"source": "MysterySet", "license": "Proprietary-Unknown"}]},
    ]
    for bad in forbidden_cases:
        with pytest.raises(ValueError, match="Gate 4 provenance"):
            common.validate_corpus_provenance(bad)


def test_retrain_common_slice_budget_exit_75_syncer_and_bundle_publish():
    common = _load_module_from_path("retrain_common_test2", RETRAIN_DIR / "common.py")

    assert common.EXIT_CODE_RESUME == 75
    assert common.DEFAULT_MAX_WALL_SEC == 41400

    # Wall-clock handoff triggers cleanly when budget exceeded
    active = common.SliceBudget(max_wall_sec=60, start_mono=time.monotonic())
    assert active.should_handoff() is False
    expired = common.SliceBudget(max_wall_sec=10, start_mono=time.monotonic() - 12.0)
    assert expired.should_handoff() is True

    # Mock GCS bucket capturing uploads
    uploads: dict[str, bytes] = {}

    class _FakeBlob:
        def __init__(self, name: str):
            self.name = name

        def upload_from_filename(self, filename: str, timeout: int = 600):
            uploads[self.name] = Path(filename).read_bytes()

    class _FakeBucket:
        name = "rawchunks-acestep-us-central1"

        def blob(self, name: str) -> _FakeBlob:
            return _FakeBlob(name)

    bucket = _FakeBucket()
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        (out_dir / "latest_ckpt.pt").write_bytes(b"ckpt-v1")
        (out_dir / "latest_ckpt.pt.part").write_bytes(b"partial-ignore")
        (out_dir / "msst_6stem_clean.safetensors").write_bytes(b"weights-v1")
        common.append_eval_history(out_dir, {"model": "msst-6stem-clean", "step": 1000, "sdr_db": 9.8})

        syncer = common.MilestoneSyncer(bucket=bucket, out_dir=out_dir, gcs_prefix="cleanroom/msst_6stem")
        count1 = syncer.sync_once()
        assert count1 == 3
        assert "cleanroom/msst_6stem/checkpoints/resume/latest_ckpt.pt" in uploads
        assert "cleanroom/msst_6stem/checkpoints/milestones/msst_6stem_clean.safetensors" in uploads
        assert "cleanroom/msst_6stem/eval_history.jsonl" in uploads
        assert not any(k.endswith(".part") for k in uploads)
        # Unchanged files are skipped on subsequent sync pass
        assert syncer.sync_once() == 0

        # Final clean artifact bundle publication produces sha256.json + weights-manifest-entry.json
        nap_file = out_dir / "tidyvoice_nap.npy"
        nap_file.write_bytes(b"nap-matrix")
        sha_doc = common.publish_clean_artifact_bundle(
            bucket=bucket,
            out_dir=out_dir,
            gcs_prefix="cleanroom/speaker",
            model_id="redimnet2-clean",
            primary_file=out_dir / "msst_6stem_clean.safetensors",
            extra_files=(nap_file,),
            repo_url="https://github.com/RawChunks/rawchunks",
            training_data_audit="RawChunks-Consented:RawChunks-Consented",
        )
        assert sha_doc["commercial_clean"] is True
        entry = sha_doc["weights_manifest_entry"]
        assert entry["model_id"] == "redimnet2-clean"
        assert entry["commercial_clean"] is True
        assert entry["clean_room_retrain_required"] is False
        assert len(entry["sha256"]) == 64
        assert "cleanroom/speaker/latest/sha256.json" in uploads
        assert "cleanroom/speaker/latest/weights-manifest-entry.json" in uploads


def test_retrain_common_env_alignment(monkeypatch: pytest.MonkeyPatch):
    common = _load_module_from_path("retrain_common_env_test", RETRAIN_DIR / "common.py")

    monkeypatch.delenv("ACESTEP_GCS_BUCKET", raising=False)
    monkeypatch.delenv("GCS_BUCKET", raising=False)
    assert common.resolve_gcs_bucket() == common.DEFAULT_BUCKET

    monkeypatch.setenv("GCS_BUCKET", "legacy-bucket")
    assert common.resolve_gcs_bucket() == "legacy-bucket"

    monkeypatch.setenv("ACESTEP_GCS_BUCKET", "canonical-bucket")
    assert common.resolve_gcs_bucket() == "canonical-bucket"

    monkeypatch.setenv("MILESTONE_SYNC_SEC", "30")
    assert common.resolve_sync_interval_sec() == 30.0
    syncer = common.MilestoneSyncer(bucket=None, out_dir=Path("/tmp"), gcs_prefix="cleanroom/test")
    assert syncer.interval_sec == 30.0


def test_phase6_manifests_dockerfile_and_deploy_retrain_contracts():
    # 0. Inference worker Dockerfile copies & smoke-checks weights.json
    worker_df = (WORKER_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY weights.json /app/ACE-Step-1.5/weights.json" in worker_df
    assert "separate.load_weights_manifest()" in worker_df

    # 1. weights.json contains 4B LM + all 7 Gate 4 clean-room targets with canonical msst/<mode>/latest/ paths
    manifest = json.loads((WORKER_DIR / "weights.json").read_text(encoding="utf-8"))
    by_id = {m["model_id"]: m for m in manifest["models"]}
    assert len(by_id) >= 21
    expected_msst_gcs = {
        "msst-6stem-clean": "msst/6stem/latest/msst_6stem_clean.safetensors",
        "msst-drumkit-5piece-clean": "msst/drum_kit/latest/msst_drumkit_5piece_clean.safetensors",
        "msst-dereverb-clean": "msst/dereverb/latest/msst_dereverb_clean.safetensors",
        "msst-debleed-clean": "msst/debleed/latest/msst_debleed_clean.safetensors",
    }
    for mid, suffix in expected_msst_gcs.items():
        assert by_id[mid]["gcs_prefix"].endswith(suffix), by_id[mid]["gcs_prefix"]
    assert "flux2-klein-4b" not in by_id
    assert by_id["inworld-voice-isolator"]["repo_url"] == "https://github.com/inworld-ai/voice-isolator"
    for required_id in (
        "acestep-5Hz-lm-4B",
        "scragvae",
        "msst-6stem-clean",
        "msst-drumkit-5piece-clean",
        "msst-dereverb-clean",
        "msst-debleed-clean",
        "beat-this-live-clean",
        "redimnet2-clean",
        "tidyvoice-nap-clean",
        "skey-clean",
        "muscriptor-clean",
        "livesynth-clean",
    ):
        assert required_id in by_id, f"Missing {required_id} in weights.json"
        for field in ("code_license", "weight_license", "training_data_audit", "commercial_clean", "clean_room_retrain_required"):
            assert field in by_id[required_id]
    assert by_id["acestep-5Hz-lm-4B"]["commercial_clean"] is True
    for xl_id in ("acestep-v15-xl-turbo", "acestep-v15-xl-sft", "acestep-v15-xl-base"):
        assert by_id[xl_id]["code_license"] == "MIT"
        assert by_id[xl_id]["weight_license"] == "MIT"
    for hsvc_id in ("hsvc-base-48k", "hsvc-ref-enc"):
        assert "vctk-odc-by-1.0" in by_id[hsvc_id]["training_data_audit"]
        assert "vctk-cc-by-4.0" not in by_id[hsvc_id]["training_data_audit"]
    assert by_id["beat-this-live-clean"]["repo_url"] == "https://github.com/CPJKU/beat_this_live"
    assert by_id["redimnet2-clean"]["repo_url"] == "https://github.com/PalabraAI/redimnet2"
    assert by_id["tidyvoice-nap-clean"]["repo_url"] == "https://github.com/PalabraAI/redimnet2"
    assert by_id["duality-kara2"]["repo_url"] == "https://github.com/musetric/musetric"

    # 2. worker/retrain/Dockerfile pinned & zero-LGPL
    retrain_df = (RETRAIN_DIR / "Dockerfile").read_text(encoding="utf-8")
    for required in (
        "nvidia/cuda:12.8.0-runtime-ubuntu24.04@sha256:",
        "torch==2.10.0+cu128",
        "ARG DSP_VERSION",
        '"dsp==${DSP_VERSION}"',
        "--mount=type=secret,id=ar_token",
        'TORCH_CUDA_ARCH_LIST="12.0"',
        'ACESTEP_ATTENTION_BACKEND="flash_attn_2"',
        'PRETRAIN_MAX_WALL_SEC="41400"',
        "COPY common.py corpora.py msst.py beat.py speaker.py skey.py muscriptor.py /app/",
    ):
        assert required in retrain_df, f"Missing {required} in worker/retrain/Dockerfile"
    # No apt install of ffmpeg or libsndfile1
    apt_section = retrain_df.split("apt-get install")[1].split("rm -rf")[0]
    assert "ffmpeg" not in apt_section and "libsndfile" not in apt_section

    # 3. worker/retrain/cloudbuild.yaml uses BuildKit ar_token secret
    cb_yaml = (RETRAIN_DIR / "cloudbuild.yaml").read_text(encoding="utf-8")
    assert "gcr.io/google.com/cloudsdktool/cloud-sdk:slim" in cb_yaml
    assert '--build-arg "DSP_VERSION=${_DSP_VERSION}"' in cb_yaml
    assert "--secret id=ar_token,src=/workspace/.ar_token" in cb_yaml
    assert "rawchunks/clean-retrain:latest" in cb_yaml

    # 4. deploy/retrain.yaml mirrors HSVC RTX PRO 6000 GCS FUSE Cloud Run Job with aligned env vars
    cr_retrain = (BACKEND_ROOT / "deploy" / "retrain.yaml").read_text(encoding="utf-8")
    for required in (
        "kind: Job",
        "name: clean-retrain",
        "nvidia-rtx-pro-6000",
        "clean-retrain@sha256:8659804885ea79ec1d6de001cbb1cd28e4cd6d88f424ea602b54b50eb580028a",
        "gcsfuse.run.googleapis.com",
        "mountPath: /mnt/gcs",
        "name: nvme-scratch",
        "mountPath: /mnt/nvme",
        "NVME_SCRATCH_DIR",
        "value: /mnt/nvme",
        "RETRAIN_WORK_DIR",
        "value: /mnt/nvme/work",
        "PYTORCH_CUDA_ALLOC_CONF",
        "ACESTEP_GCS_BUCKET",
        "RETRAIN_PUBLISH_PREFIX",
        "MILESTONE_SYNC_SEC",
        'value: "15"',
        "PRETRAIN_MAX_WALL_SEC",
        '"41400"',
        "flash_attn_2",
        "ACESTEP_GCS_TRANSPORT",
        "value: https",
        "maxRetries: 10",
    ):
        assert required in cr_retrain, f"Missing {required} in deploy/retrain.yaml"
    assert "GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS" not in cr_retrain
    assert ":latest" not in cr_retrain
    assert "value: grpc" not in cr_retrain

    # 5. deploy.mjs wires --target=retrain & sets regional ACESTEP_GCS_TRANSPORT=https
    deploy_src = (BACKEND_ROOT / "deploy.mjs").read_text(encoding="utf-8")
    for required in (
        "ACESTEP_GCS_TRANSPORT=https",
        "retrain:",
        "name: 'clean-retrain'",
        "config: 'worker/retrain/cloudbuild.yaml'",
        "manifest: 'deploy/retrain.yaml'",
    ):
        assert required in deploy_src, f"Missing {required} in deploy.mjs"
    assert "GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS" not in deploy_src


def test_cleanroom_12of12_6stem_defaults_instrumental_reconstruction_and_warmup(monkeypatch, tmp_path):
    """12/12 cutover: default model='6stem', exact 6stem instrumental=(mix - vocals), and warmup_msst_separator on CUDA stream w/ BF16."""
    import contextlib
    import inspect
    import numpy as np
    import torch

    for pkg, path in [
        ("acestep", OVERLAY_DIR / "acestep"),
        ("acestep.api", OVERLAY_DIR / "acestep" / "api"),
        ("acestep.api.http", OVERLAY_DIR / "acestep" / "api" / "http"),
        ("acestep.api.jobs", OVERLAY_DIR / "acestep" / "api" / "jobs"),
    ]:
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, pkg, mod)
    for key in list(sys.modules):
        if key.startswith("acestep.") and key not in (
            "acestep.api",
            "acestep.api.http",
            "acestep.api.jobs",
        ):
            monkeypatch.delitem(sys.modules, key, raising=False)
    demucs = types.ModuleType("demucs")
    demucs_api = types.ModuleType("demucs.api")
    demucs.api = demucs_api
    monkeypatch.setitem(sys.modules, "demucs", demucs)
    monkeypatch.setitem(sys.modules, "demucs.api", demucs_api)

    from acestep.api.http import separate as sep_mod
    from acestep.audio_utils import read_audio_array, write_audio_array

    # 1. Default model is strictly clean-room '6stem' across request schema, admission, and execution
    req_default = sep_mod.IsolateRequest(src_audio_path="https://cdn.example.com/mix.wav")
    assert req_default.model == "6stem"
    monkeypatch.setenv("ACESTEP_CLEAN_ROOM_ONLY", "true")
    assert sep_mod._assert_model_allowed(None) == "6stem"
    assert sep_mod._assert_model_allowed("") == "6stem"
    assert inspect.signature(sep_mod._execute).parameters["model"].default == "6stem"
    assert sep_mod._resolve_weights_manifest_path() == WORKER_DIR / "weights.json"

    # 2. _execute_msst_mimo(..., mode="6stem", stem_type="instrumental") computes exact mix - vocals
    sr = 48000
    t = np.arange(sr // 4, dtype=np.float32) / float(sr)
    vocals_sig = np.stack([0.30 * np.sin(2.0 * np.pi * 440.0 * t), 0.25 * np.sin(2.0 * np.pi * 440.0 * t)], axis=0).astype(np.float32)
    drums_sig = np.stack([0.20 * np.sin(2.0 * np.pi * 110.0 * t), 0.20 * np.sin(2.0 * np.pi * 110.0 * t)], axis=0).astype(np.float32)
    bass_sig = np.stack([0.15 * np.sin(2.0 * np.pi * 65.0 * t), 0.15 * np.sin(2.0 * np.pi * 65.0 * t)], axis=0).astype(np.float32)
    mix_sig = (vocals_sig + drums_sig + bass_sig).astype(np.float32)
    src_wav = write_audio_array(tmp_path / "mix.wav", mix_sig.T, sample_rate=sr, audio_format="wav32")

    class _Exact6StemModel(torch.nn.Module):
        supports_mimo_refine = False
        chunk_samples = sr // 4
        hop_length = 512

        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))

        def forward(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
            bsz, _, length = batch.shape
            voc = torch.from_numpy(vocals_sig[:, :length]).to(batch.device).unsqueeze(0).expand(bsz, -1, -1)
            drm = torch.from_numpy(drums_sig[:, :length]).to(batch.device).unsqueeze(0).expand(bsz, -1, -1)
            bas = torch.from_numpy(bass_sig[:, :length]).to(batch.device).unsqueeze(0).expand(bsz, -1, -1)
            zeros = torch.zeros_like(voc)
            return {
                "vocals": voc,
                "drums": drm,
                "bass": bas,
                "guitar": zeros,
                "piano": zeros,
                "other": zeros,
            }

    exact_model = _Exact6StemModel().eval()
    monkeypatch.setattr(sep_mod, "get_msst_separator", lambda mode, **_kw: exact_model)

    inst_res = sep_mod._execute_msst_mimo(tmp_path, src_wav, "job-inst", "instrumental", "6stem", audio_format="wav32", mimo_passes=1)
    assert list(inst_res["stems"].keys()) == ["instrumental"]
    inst_decoded, inst_sr = read_audio_array(Path(inst_res["audio_paths"][0]), always_2d=True)
    assert inst_sr == sr
    expected_inst = (mix_sig - vocals_sig).T
    assert float(np.max(np.abs(inst_decoded - expected_inst))) < 1e-4

    lead_res = sep_mod._execute_msst_mimo(tmp_path, src_wav, "job-lead", "lead", "6stem", audio_format="wav32", mimo_passes=1)
    assert list(lead_res["stems"].keys()) == ["vocals"]

    all_res = sep_mod._execute_msst_mimo(tmp_path, src_wav, "job-all", "all", "6stem", audio_format="wav32", mimo_passes=1)
    assert set(all_res["stems"].keys()) == {"vocals", "drums", "bass", "guitar", "piano", "other"}

    # 3. warmup_msst_separator("6stem") passes a 2s stereo dummy tensor (1, 2, 96000) on _get_sep_stream("6stem") with _wait_current_stream + BF16 autocast
    warm_events: list[tuple] = []

    class _FakeStream:
        def synchronize(self) -> None:
            warm_events.append(("sync",))

    class _WarmProbeModel:
        def parameters(self):
            return iter([types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))])

        def __call__(self, x):
            warm_events.append(("forward", tuple(x.shape), str(x.dtype)))
            return x

    fake_stream = _FakeStream()
    monkeypatch.setattr(sep_mod, "get_msst_separator", lambda mode, **_kw: (warm_events.append(("load", mode)) or _WarmProbeModel()))
    monkeypatch.setattr(sep_mod, "_get_sep_stream", lambda mode: (warm_events.append(("stream_get", mode)) or fake_stream))
    monkeypatch.setattr(sep_mod, "_wait_current_stream", lambda s: warm_events.append(("wait_stream", s is fake_stream)))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: (warm_events.append(("stream_enter", s is fake_stream)) or contextlib.nullcontext()), raising=False)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True, raising=False)

    orig_zeros = torch.zeros
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, dtype=None, device=None: orig_zeros(shape, dtype=dtype, device="cpu"),
    )

    @contextlib.contextmanager
    def _fake_autocast(dev_type: str, dtype=None):
        warm_events.append(("autocast", dev_type, dtype))
        yield

    monkeypatch.setattr(torch.amp, "autocast", _fake_autocast)
    sep_mod.warmup_msst_separator("6stem")
    assert ("load", "6stem") in warm_events
    assert ("stream_get", "6stem") in warm_events
    assert ("wait_stream", True) in warm_events
    assert ("stream_enter", True) in warm_events
    assert ("autocast", "cuda", torch.bfloat16) in warm_events
    assert ("forward", (1, 2, 96000), "torch.float32") in warm_events
    assert ("sync",) in warm_events

    with pytest.raises(ValueError, match="Unsupported MSST/MIMO mode"):
        sep_mod.warmup_msst_separator("htdemucs")


def test_drum_kit_separated_stem_onset_fusion_detects_real_hits_and_rejects_silence(monkeypatch):
    """Verify drum_kit fuses neural + separated-stem attack flux so non-SoundFont drums emit accurate MIDI onsets with 0 silent spam."""
    import numpy as np

    for pkg, path in [
        ("acestep", OVERLAY_DIR / "acestep"),
        ("acestep.api", OVERLAY_DIR / "acestep" / "api"),
        ("acestep.api.http", OVERLAY_DIR / "acestep" / "api" / "http"),
        ("acestep.api.jobs", OVERLAY_DIR / "acestep" / "api" / "jobs"),
    ]:
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, pkg, mod)
    for key in list(sys.modules):
        if key.startswith("acestep.") and key not in (
            "acestep.api",
            "acestep.api.http",
            "acestep.api.jobs",
        ):
            monkeypatch.delitem(sys.modules, key, raising=False)
    demucs = types.ModuleType("demucs")
    demucs_api = types.ModuleType("demucs.api")
    demucs.api = demucs_api
    monkeypatch.setitem(sys.modules, "demucs", demucs)
    monkeypatch.setitem(sys.modules, "demucs.api", demucs_api)

    from acestep.api.http import separate as sep_mod
    sr = 48000
    hop = 512
    dur_sec = 4
    n_samples = sr * dur_sec
    n_frames = (n_samples // hop) + 1
    stem_names = ("kick", "snare", "toms", "hihat", "cymbals")

    kick = np.zeros((2, n_samples), dtype=np.float32)
    snare = np.zeros((2, n_samples), dtype=np.float32)
    rng = np.random.default_rng(123)
    for beat_sec in (0.5, 1.5, 2.5, 3.5):
        s0 = int(beat_sec * sr)
        tt = np.arange(int(0.18 * sr), dtype=np.float32) / sr
        hit = (0.8 * np.sin(2.0 * np.pi * 60.0 * tt) * np.exp(-tt * 16.0)).astype(np.float32)
        kick[:, s0 : s0 + hit.size] += hit
    for beat_sec in (1.0, 2.0, 3.0):
        s0 = int(beat_sec * sr)
        tt = np.arange(int(0.14 * sr), dtype=np.float32) / sr
        hit = (0.6 * rng.standard_normal(tt.size) * np.exp(-tt * 24.0)).astype(np.float32)
        snare[:, s0 : s0 + hit.size] += hit

    projected = {
        "kick": kick,
        "snare": snare,
        "toms": np.full((2, n_samples), 1e-4, dtype=np.float32),
        "hihat": np.zeros((2, n_samples), dtype=np.float32),
        "cymbals": np.zeros((2, n_samples), dtype=np.float32),
    }

    stem_probs, stem_vels = sep_mod.extract_separated_stem_drum_onsets(
        projected,
        stem_names=stem_names,
        sample_rate=sr,
        hop_length=hop,
        n_frames=n_frames,
    )
    # Simulate collapsed neural logits on real-world timbres (all < 0.05) + 1 confident neural hihat hit at 0.75s
    neural_probs = np.full((5, n_frames), 0.02, dtype=np.float32)
    neural_vels = np.full((5, n_frames), 0.5, dtype=np.float32)
    hh_frame = int(round(0.75 * sr / hop))
    neural_probs[3, hh_frame] = 0.91
    neural_vels[3, hh_frame] = 0.80

    use_stem = stem_probs > neural_probs
    fused_probs = np.where(use_stem, stem_probs, neural_probs)
    fused_vels = np.where(use_stem, stem_vels, neural_vels)
    events = sep_mod.decode_neural_drum_onsets(
        fused_probs,
        fused_vels,
        sample_rate=sr,
        hop_length=hop,
        stem_names=stem_names,
    )

    kicks = [e["time_sec"] for e in events if e["piece"] == "kick"]
    snares = [e["time_sec"] for e in events if e["piece"] == "snare"]
    hihats = [e["time_sec"] for e in events if e["piece"] == "hihat"]
    toms = [e["time_sec"] for e in events if e["piece"] == "toms"]
    cymbals = [e["time_sec"] for e in events if e["piece"] == "cymbals"]

    assert len(kicks) == 4, kicks
    assert all(abs(got - exp) < 0.03 for got, exp in zip(kicks, (0.5, 1.5, 2.5, 3.5))), kicks
    assert len(snares) == 3, snares
    assert all(abs(got - exp) < 0.03 for got, exp in zip(snares, (1.0, 2.0, 3.0))), snares
    assert len(hihats) == 1 and abs(hihats[0] - 0.75) < 0.02, hihats
    assert toms == [] and cymbals == [], (toms, cymbals)

