"""Execute packaged model and LoRA controls without model weights."""

import asyncio
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

FIXTURES = Path(__file__).resolve().parents[2] / "worker/overlay/acestep/api"


def load(name, file):
    source = (
        FIXTURES / file
        if file == "job_model_selection.py"
        else FIXTURES / "http" / file
    )
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def lora(monkeypatch):
    handler_module = types.ModuleType("acestep.handler")
    handler_module.AceStepHandler = object
    constants = types.ModuleType("acestep.constants")
    constants.DEFAULT_DIT_INSTRUCTION = "test instruction"
    from concurrent.futures import ThreadPoolExecutor

    package = types.ModuleType("acestep")
    package.__path__ = [str(FIXTURES.parent)]
    monkeypatch.setitem(sys.modules, "acestep", package)
    for package_name, path in [
        ("acestep.api", FIXTURES),
        ("acestep.api.jobs", FIXTURES / "jobs"),
    ]:
        package = types.ModuleType(package_name)
        package.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, package_name, package)
    monkeypatch.setitem(sys.modules, "acestep.handler", handler_module)
    monkeypatch.setitem(sys.modules, "acestep.constants", constants)
    module = load("tested_lora", "lora_routes.py")
    app = FastAPI()
    handler = Mock()
    handler.model = object()
    app.state.handler = handler
    app.state.executor = ThreadPoolExecutor(max_workers=1)
    handler._rawchunks_manual_lora = {}
    for name in [
        "add_lora",
        "load_lora",
        "unload_lora",
        "set_use_lora",
        "set_lora_scale",
    ]:
        getattr(handler, name).return_value = "✅ complete"
    handler.get_lora_status.return_value = {
        "loaded": True,
        "active": True,
        "scale": 0.4,
        "adapters": ["voice"],
        "active_adapter": "voice",
    }
    handler._adapter_type = "lora"
    handler.lora_loaded = False
    handler.use_lora = False
    handler.lora_scale = 1.0

    async def verify(request: Request):
        if request.headers.get("authorization") != "Bearer test-key":
            raise HTTPException(401, "Unauthorized")

    module.register_lora_routes(app, verify, lambda data, **kw: {"data": data, **kw})
    yield types.SimpleNamespace(
        module=module,
        handler=handler,
        app=app,
        client=TestClient(app, raise_server_exceptions=False),
        headers={"Authorization": "Bearer test-key"},
    )
    app.state.executor.shutdown()


@pytest.mark.parametrize(
    "path,payload,call,args",
    [
        ("load", {"lora_path": "/adapters/voice"}, "load_lora", ("/adapters/voice",)),
        (
            "load",
            {"lora_path": "/adapters/voice", "adapter_name": " voice "},
            "add_lora",
            ("/adapters/voice",),
        ),
        ("unload", {}, "unload_lora", ()),
        ("toggle", {"use_lora": False}, "set_use_lora", (False,)),
        ("scale", {"scale": 0.5}, "set_lora_scale", (0.5,)),
        (
            "scale",
            {"scale": 0.5, "adapter_name": " voice "},
            "set_lora_scale",
            ("voice", 0.5),
        ),
    ],
)
def test_lora_lifecycle_routes(lora, path, payload, call, args):
    r = lora.client.post("/v1/lora/" + path, json=payload, headers=lora.headers)
    assert r.status_code == 200
    assert getattr(lora.handler, call).call_args.args == args
    if path == "load" and "adapter_name" in payload:
        assert lora.handler.add_lora.call_args.kwargs == {"adapter_name": "voice"}


@pytest.mark.parametrize("scale", [-0.1, 1.1, "invalid", None])
def test_lora_invalid_scale(lora, scale):
    assert (
        lora.client.post(
            "/v1/lora/scale", json={"scale": scale}, headers=lora.headers
        ).status_code
        == 422
    )
    lora.handler.set_lora_scale.assert_not_called()


def test_lora_auth_and_status(lora):
    assert lora.client.get("/v1/lora/status").status_code == 401
    data = lora.client.get("/v1/lora/status", headers=lora.headers).json()["data"]
    assert data["lora_loaded"] and data["use_lora"]
    assert data["lora_scale"] == 0.4
    assert data["adapters"] == ["voice"]


@pytest.mark.parametrize(
    "message,status", [("❌ bad path", 400), ("⚠️ not found", 400), ("✅ loaded", 200)]
)
def test_load_result_errors_are_http_failures(lora, message, status):
    lora.handler.load_lora.return_value = message
    assert (
        lora.client.post(
            "/v1/lora/load", json={"lora_path": "voice"}, headers=lora.headers
        ).status_code
        == status
    )


def test_lora_uninitialized_handler_is_rejected(lora):
    lora.app.state.handler = None
    assert lora.client.get("/v1/lora/status", headers=lora.headers).status_code == 500


@pytest.mark.parametrize(
    "path,payload,call",
    [
        ("toggle", {"use_lora": True}, "set_use_lora"),
        ("scale", {"scale": 0.4}, "set_lora_scale"),
    ],
)
def test_lora_control_errors_are_not_http_200(lora, path, payload, call):
    getattr(lora.handler, call).return_value = "❌ adapter unavailable"
    assert (
        lora.client.post(
            "/v1/lora/" + path, json=payload, headers=lora.headers
        ).status_code
        == 400
    )


def test_generation_request_preserves_per_job_lora_selection(lora):
    schema = load("tested_release", "release_task_models.py")
    request = schema.GenerateMusicRequest(
        model="acestep-v15-xl-base", lora_path="/adapters/voice", lora_alpha=0.7
    )
    data = request.model_dump()
    assert data.get("lora_path") == "/adapters/voice"
    assert data.get("lora_alpha") == 0.7


@pytest.fixture
def selection():
    module = load("tested_selection", "job_model_selection.py")
    primary = Mock()
    primary.initialize_service.return_value = ("ok", True)
    state = types.SimpleNamespace(
        handler=primary,
        handler2=None,
        handler3=None,
        _config_path="acestep-v15-xl-turbo",
        _service_init_kwargs={},
        _checkpoint_dir="/checkpoints",
        _ensure_model_downloaded=Mock(),
    )
    return module, state


def select(module, state, model):
    return module.select_generation_handler(
        app_state=state,
        requested_model=model,
        get_model_name=lambda x: x,
        job_id="job",
        log_fn=lambda _: None,
    )


@pytest.mark.parametrize("model", [None, "acestep-v15-xl-turbo"])
def test_current_model_does_not_reload(selection, model):
    module, state = selection
    assert select(module, state, model) == (state.handler, "acestep-v15-xl-turbo")
    state.handler.initialize_service.assert_not_called()


@pytest.mark.parametrize("slot", [2, 3])
def test_secondary_model_routing(selection, slot):
    module, state = selection
    secondary = Mock()
    setattr(state, f"handler{slot}", secondary)
    setattr(state, f"_initialized{slot}", True)
    setattr(state, f"_config_path{slot}", "acestep-v15-xl-base")
    assert select(module, state, "acestep-v15-xl-base") == (
        secondary,
        "acestep-v15-xl-base",
    )


def test_alternating_resident_models_never_reload(selection, monkeypatch):
    module, state = selection
    monkeypatch.setenv("ACESTEP_ON_DEMAND_MODEL_LOAD", "false")
    state.handler2 = Mock()
    state.handler3 = Mock()
    state._initialized2 = state._initialized3 = True
    state._config_path2 = "acestep-v15-xl-sft"
    state._config_path3 = "acestep-v15-xl-base"
    models = [state._config_path, state._config_path2, state._config_path3]
    handlers = [state.handler, state.handler2, state.handler3]
    for index in [0, 1, 2, 0, 2, 1]:
        assert select(module, state, models[index]) == (handlers[index], models[index])
    for handler in handlers:
        handler.initialize_service.assert_not_called()
    state._ensure_model_downloaded.assert_not_called()
    assert state._config_path == models[0]


def test_unavailable_resident_slot_fails_without_replacing_primary(selection, monkeypatch):
    module, state = selection
    monkeypatch.setenv("ACESTEP_ON_DEMAND_MODEL_LOAD", "false")
    state.handler2 = Mock()
    state._initialized2 = False
    state._config_path2 = "acestep-v15-xl-sft"
    with pytest.raises(ValueError, match="unavailable"):
        select(module, state, state._config_path2)
    state.handler.initialize_service.assert_not_called()
    state._ensure_model_downloaded.assert_not_called()


def test_on_demand_switch_reuses_single_handler(selection, monkeypatch):
    module, state = selection
    monkeypatch.setenv("ACESTEP_ON_DEMAND_MODEL_LOAD", "true")
    monkeypatch.setenv("ACESTEP_QUEUE_WORKERS", "1")
    monkeypatch.setenv("ACESTEP_API_WORKERS", "1")
    assert select(module, state, "acestep-v15-xl-base") == (
        state.handler,
        "acestep-v15-xl-base",
    )
    state._ensure_model_downloaded.assert_called_once_with(
        "acestep-v15-xl-base", "/checkpoints"
    )
    assert state._config_path == "acestep-v15-xl-base"


@pytest.mark.parametrize("value", ["2", "garbage"])
def test_on_demand_disabled_with_multiple_or_invalid_workers(
    selection, monkeypatch, value
):
    module, state = selection
    monkeypatch.setenv("ACESTEP_ON_DEMAND_MODEL_LOAD", "true")
    monkeypatch.setenv("ACESTEP_QUEUE_WORKERS", value)
    assert not module._on_demand_load_enabled()


def test_failed_model_load_clears_poisoned_config(selection, monkeypatch):
    module, state = selection
    monkeypatch.setenv("ACESTEP_ON_DEMAND_MODEL_LOAD", "true")
    state.handler.initialize_service.return_value = ("failed", False)
    with pytest.raises(RuntimeError):
        select(module, state, "acestep-v15-xl-base")
    assert state._config_path == ""


def test_failed_fetch_cooldown_prevents_repeated_download(selection):
    module, state = selection
    state._ensure_model_downloaded.side_effect = OSError("provider down")
    with pytest.raises(OSError):
        module._prepare_on_demand_model(state, "acestep-v15-xl-base")
    with pytest.raises(RuntimeError, match="retry blocked"):
        module._prepare_on_demand_model(state, "acestep-v15-xl-base")
    assert state._ensure_model_downloaded.call_count == 1


def test_unknown_model_fails_closed_instead_of_generating_wrong_model(
    selection, monkeypatch
):
    module, state = selection
    monkeypatch.setenv("ACESTEP_ON_DEMAND_MODEL_LOAD", "true")
    with pytest.raises(ValueError):
        select(module, state, "unknown-model")


def test_failed_model_fetch_does_not_silently_use_turbo(selection, monkeypatch):
    module, state = selection
    monkeypatch.setenv("ACESTEP_ON_DEMAND_MODEL_LOAD", "true")
    state._ensure_model_downloaded.side_effect = OSError("checkpoint unavailable")
    with pytest.raises(OSError):
        select(module, state, "acestep-v15-xl-base")

def test_explicit_adapter_controls_target_the_selected_resident_model(lora):
    secondary = Mock()
    secondary.model = object()
    secondary._rawchunks_manual_lora = {}
    secondary._adapter_type = 'lora'
    secondary.unload_lora.return_value = '✅ unloaded'
    secondary.set_use_lora.return_value = '✅ toggled'
    secondary.set_lora_scale.return_value = '✅ scaled'
    secondary.get_lora_status.return_value = {'loaded':True,'active':True,'scale':.5,'adapters':['sft']}
    lora.app.state.handler2=secondary
    lora.app.state._config_path='acestep-v15-xl-turbo'
    lora.app.state._config_path2='acestep-v15-xl-sft'
    with lora.client as client:
        assert client.get('/v1/lora/status?model=acestep-v15-xl-sft',headers=lora.headers).json()['data']['adapters']==['sft']
        assert client.post('/v1/lora/toggle',json={'model':'acestep-v15-xl-sft','use_lora':False},headers=lora.headers).status_code==200
        assert client.post('/v1/lora/scale',json={'model':'acestep-v15-xl-sft','scale':.4},headers=lora.headers).status_code==200
        assert client.post('/v1/lora/unload?model=acestep-v15-xl-sft',headers=lora.headers).status_code==200
    secondary.unload_lora.assert_called_once()
    lora.handler.unload_lora.assert_not_called()


def test_health_returns_503_when_any_configured_slot_unhealthy(monkeypatch, tmp_path):
    package = types.ModuleType("acestep")
    package.__path__ = [str(FIXTURES.parent)]
    monkeypatch.setitem(sys.modules, "acestep", package)
    api_pkg = types.ModuleType("acestep.api")
    api_pkg.__path__ = [str(FIXTURES)]
    monkeypatch.setitem(sys.modules, "acestep.api", api_pkg)
    http_pkg = types.ModuleType("acestep.api.http")
    http_pkg.__path__ = [str(FIXTURES / "http")]
    monkeypatch.setitem(sys.modules, "acestep.api.http", http_pkg)
    constants = types.ModuleType("acestep.constants")
    constants.TASK_TYPES_BASE = ["text2music", "repaint", "lego", "extract", "complete"]
    constants.TASK_TYPES_TURBO = ["text2music", "repaint", "cover"]
    constants.VALID_LANGUAGES = ["en", "unknown"]
    constants.VALID_KEYSCALES = ["C major"]
    monkeypatch.setitem(sys.modules, "acestep.constants", constants)
    downloader = types.ModuleType("acestep.model_downloader")
    downloader.get_checkpoints_dir = lambda: tmp_path
    monkeypatch.setitem(sys.modules, "acestep.model_downloader", downloader)
    gpu_cfg = types.ModuleType("acestep.gpu_config")
    gpu_cfg.VRAM_AUTO_OFFLOAD_THRESHOLD_GB = 16
    gpu_cfg.get_gpu_config = lambda: types.SimpleNamespace(gpu_memory_gb=24)
    gpu_cfg.resolve_lm_backend = lambda *_: "pt"
    gpu_cfg.set_global_gpu_config = lambda _: None
    monkeypatch.setitem(sys.modules, "acestep.gpu_config", gpu_cfg)
    monkeypatch.setenv("ACESTEP_CHECKPOINTS_DIR", str(tmp_path))
    for name in ("acestep-v15-xl-turbo", "acestep-v15-xl-sft", "acestep-v15-xl-base"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text("{}")

    module = load("tested_model_service_routes", "model_service_routes.py")
    app = FastAPI()
    app.state.role = "generation"
    app.state._config_path = "acestep-v15-xl-turbo"
    app.state._config_path2 = "acestep-v15-xl-sft"
    app.state._config_path3 = "acestep-v15-xl-base"
    app.state._initialized = True
    app.state._initialized2 = True
    app.state._initialized3 = True
    app.state.handler = types.SimpleNamespace(model=object())
    app.state.handler2 = types.SimpleNamespace(model=object())
    app.state.handler3 = types.SimpleNamespace(model=object())
    app.state._llm_initialized = True
    app.state.llm_handler = types.SimpleNamespace(last_init_params={"lm_model_path": "acestep-5Hz-lm-1.7B"})

    module.register_model_service_routes(
        app, lambda: None, lambda data, **kw: {"data": data, **kw}, Mock(), 10, 1.0,
        lambda: str(tmp_path), lambda x: x, Mock(), lambda _, d: d,
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        # Any configured slot with model=None OR _initialized=False flips /health to 503
        app.state.handler2.model = None
        assert client.get("/health").status_code == 503
        app.state.handler2.model = object()
        app.state._initialized3 = False
        assert client.get("/health").status_code == 503


def test_release_task_request_editing_defaults_and_dcw_guard(lora):
    schema = load("tested_release_defaults", "release_task_models.py")
    # repaint defaults chunk_mask_mode="explicit", repaint_latent_crossfade_frames=None, dcw_enabled=False on non-turbo
    repaint_req = schema.GenerateMusicRequest(model="acestep-v15-xl-base", task_type="repaint", repainting_start=10.0, repainting_end=20.0, dcw_enabled=True)
    assert repaint_req.chunk_mask_mode == "explicit"
    assert repaint_req.repaint_latent_crossfade_frames is None
    assert repaint_req.dcw_enabled is False

    # bounded lego defaults chunk_mask_mode="explicit"; unbounded lego stays "auto"
    bounded_lego = schema.GenerateMusicRequest(model="acestep-v15-xl-base", task_type="lego", repainting_start=5.0, repainting_end=15.0)
    unbounded_lego = schema.GenerateMusicRequest(model="acestep-v15-xl-base", task_type="lego")
    assert bounded_lego.chunk_mask_mode == "explicit"
    assert unbounded_lego.chunk_mask_mode == "auto"

    # turbo permits dcw_enabled=True and defaults text2music chunk_mask_mode="auto"
    turbo_req = schema.GenerateMusicRequest(model="acestep-v15-xl-turbo", task_type="text2music", dcw_enabled=True)
    assert turbo_req.dcw_enabled is True
    assert turbo_req.chunk_mask_mode == "auto"


def test_resolve_repaint_config_explicit_ten_frames_and_deterministic_ref_audio(monkeypatch, tmp_path):
    import ast
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")

    # _resolve_repaint_config must honor explicit 10 frames (not treat 10 as sentinel)
    gm_path = FIXTURES.parent / "core/generation/handler/generate_music.py"
    tree = ast.parse(gm_path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_resolve_repaint_config")
    ns = {"Optional": __import__("typing").Optional, "Tuple": __import__("typing").Tuple, "math": __import__("math")}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(gm_path), "exec"), ns)
    resolve_cfg = ns["_resolve_repaint_config"]
    assert resolve_cfg("balanced", 0.5, 0.0, 10) == (0.5, 10, 0.025)
    assert resolve_cfg("balanced", 0.5, 0.0, None) == (0.5, 12, 0.025)
    assert resolve_cfg("balanced", 0.5, 0.0, 0) == (0.5, 0, 0.025)

    # Verify "complete" is NOT duration-locked down to src_audio in generate_music.py (may extend beyond full_src_duration)
    gm_source = gm_path.read_text()
    assert 'if task_type == "complete":' in gm_source
    assert "audio_duration = max(float(audio_duration or 0.0), full_src_duration)" in gm_source

    # Deterministic 3x10s reference crop in io_audio.py
    for name, path in [
        ("acestep", FIXTURES.parent),
        ("acestep.api", FIXTURES),
        ("acestep.core", FIXTURES.parent / "core"),
        ("acestep.core.generation", FIXTURES.parent / "core/generation"),
        ("acestep.core.generation.handler", FIXTURES.parent / "core/generation/handler"),
    ]:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
    monkeypatch.delitem(sys.modules, "acestep.core.generation.handler.io_audio", raising=False)
    io_audio = __import__("importlib").import_module("acestep.core.generation.handler.io_audio")

    audio_utils = __import__("importlib").import_module("acestep.audio_utils")
    sr = 48000
    t = np.linspace(0, 45.0, int(45.0 * sr), endpoint=False, dtype=np.float32)
    wave = np.stack([0.3 * np.sin(2 * np.pi * (220 + 2 * t) * t), 0.3 * np.cos(2 * np.pi * (330 + t) * t)], axis=1)
    ref_wav = tmp_path / "ref45.wav"
    audio_utils.write_audio_array(ref_wav, wave, sample_rate=sr, audio_format="wav32")

    class Host(io_audio.IoAudioMixin):
        def is_silence(self, audio):
            return False

    h = Host()
    first = h.process_reference_audio(str(ref_wav))
    second = h.process_reference_audio(str(ref_wav))
    assert first is not None and second is not None
    assert first.shape == (2, 30 * 48000)
    assert torch.equal(first, second)

