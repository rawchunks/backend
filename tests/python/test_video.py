"""CPU-runnable characterization & architecture tests for backend/video/*.py."""
from __future__ import annotations

import ast
import base64
import enum
import importlib
import json
import logging
import socket
import sys
import threading
import time
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pydantic
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

VIDEO_DIR = Path(__file__).resolve().parents[2] / "video"
VIDEO_MODULES = (
    "config",
    "schemas",
    "storage",
    "mp4",
    "media",
    "msr",
    "upscale",
    "flux",
    "runner",
    "fleet",
    "engine",
    "stream",
    "render",
    "images",
    "server",
)


def _make_stub_module(name: str, attrs: dict[str, Any] | None = None) -> types.ModuleType:
    mod = types.ModuleType(name)
    if attrs:
        for key, value in attrs.items():
            setattr(mod, key, value)
    return mod


def _build_dependency_stubs() -> dict[str, types.ModuleType]:
    """Minimal sys.modules stubs for CUDA/PyTorch/LTX/FLUX3 packages unavailable on CPU."""
    stubs: dict[str, types.ModuleType] = {}

    def register(name: str, attrs: dict[str, Any] | None = None, *, is_pkg: bool = False) -> types.ModuleType:
        mod = _make_stub_module(name, attrs)
        if is_pkg:
            mod.__path__ = []
        stubs[name] = mod
        if "." in name:
            parent_name, child_name = name.rsplit(".", 1)
            parent = stubs.get(parent_name)
            if parent is not None:
                setattr(parent, child_name, mod)
        return mod

    def inference_mode(fn=None):
        if fn is None:
            @contextmanager
            def _cm():
                yield
            return _cm()
        return fn

    class _FakeTensor:
        def __init__(self, data: Any = None, shape: tuple[int, ...] = (1,)) -> None:
            self.data = data
            self.shape = shape

        def to(self, *args: Any, **kwargs: Any) -> "_FakeTensor":
            return self

        def detach(self) -> "_FakeTensor":
            return self

        def contiguous(self) -> "_FakeTensor":
            return self

        def clone(self) -> "_FakeTensor":
            return _FakeTensor(self.data, self.shape)

    class _FakeModule:
        def __init__(self) -> None:
            pass

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def device_count() -> int:
            return 0

        @staticmethod
        def synchronize() -> None:
            pass

        @staticmethod
        def empty_cache() -> None:
            pass

        @staticmethod
        def mem_get_info(_device: Any = 0) -> tuple[int, int]:
            return (0, 0)

        @staticmethod
        def get_device_name(_device: int = 0) -> str:
            return "cpu"

    class _FakeSDPBackend(enum.Enum):
        EFFICIENT_ATTENTION = "efficient"
        CUDNN_ATTENTION = "cudnn"
        MATH = "math"

    @contextmanager
    def _fake_sdpa_kernel(_backends: Any):
        yield

    class _FakeDevice:
        def __init__(self, device_type: str = "cpu", index: int | None = None) -> None:
            self.type = device_type
            self.index = index

        def __str__(self) -> str:
            return f"{self.type}:{self.index}" if self.index is not None else self.type

    register(
        "torch",
        {
            "Tensor": _FakeTensor,
            "bfloat16": "bfloat16",
            "float32": "float32",
            "float16": "float16",
            "uint8": "uint8",
            "int32": "int32",
            "cuda": _FakeCuda,
            "device": _FakeDevice,
            "inference_mode": inference_mode,
            "compiler": types.SimpleNamespace(),
            "multiprocessing": types.SimpleNamespace(get_context=lambda _m: types.SimpleNamespace(SimpleQueue=object)),
        },
        is_pkg=True,
    )
    register("torch.nn", {"Module": _FakeModule, "ModuleList": list, "Conv2d": object, "PReLU": object, "PixelShuffle": object}, is_pkg=True)
    register("torch.nn.functional", {})
    register("torch.nn.attention", {"SDPBackend": _FakeSDPBackend, "sdpa_kernel": _fake_sdpa_kernel})
    register("torch.distributed", {"ProcessGroup": object, "get_world_size": lambda _g: 1, "get_rank": lambda _g: 0, "broadcast": lambda *a, **kw: None})

    register(
        "numpy",
        {
            "ndarray": object,
            "int16": int,
            "float32": float,
            "bool_": bool,
            "isscalar": lambda x: isinstance(x, (int, float, complex, bool, str, bytes)),
        },
    )
    register("PIL", {}, is_pkg=True)
    register(
        "PIL.Image",
        {
            "open": MagicMock(),
            "frombytes": MagicMock(),
            "fromarray": MagicMock(),
            "Resampling": types.SimpleNamespace(BILINEAR=2, LANCZOS=1),
        },
    )
    register("safetensors", {"safe_open": MagicMock()}, is_pkg=True)
    register("safetensors.torch", {"load": MagicMock(return_value={}), "save": MagicMock(return_value=b""), "save_file": MagicMock()})

    # flux3.bbox stub matching BFL's detect/reconcile contract
    def _find_trailing_json_list_start(text: str) -> int | None:
        stripped = text.rstrip()
        if not stripped.endswith("]"):
            return None
        depth = 0
        for idx in range(len(stripped) - 1, -1, -1):
            ch = stripped[idx]
            if ch == "]":
                depth += 1
            elif ch == "[":
                depth -= 1
                if depth == 0:
                    return idx
        return None

    def _detect_bbox(text: str):
        start = _find_trailing_json_list_start(text)
        if start is None:
            return None
        try:
            parsed = json.loads(text.rstrip()[start:])
            return parsed if isinstance(parsed, list) else None
        except json.JSONDecodeError as exc:
            logging.getLogger(__name__).debug("bbox stub json decode ignored: %s", exc)
            return None

    def _reconcile_bbox(text: str, rows: list[dict[str, Any]]) -> str:
        start = _find_trailing_json_list_start(text)
        prefix = text.rstrip()[:start].rstrip() if start is not None else text.strip()
        return f"{prefix} {json.dumps(rows, ensure_ascii=False)}"

    register("flux3", {}, is_pkg=True)
    register("flux3.bbox", {"detect": _detect_bbox, "reconcile": _reconcile_bbox})
    register("flux3.autoencoder", {"DOWNSAMPLING_RATIO": 16, "AttnBlock": object})
    register("flux3.pipeline", {"MAX_REFERENCES": 10, "MIN_SIDE": 64, "MAX_SIDE": 4096})

    # ltx_core & ltx_pipelines stubs
    class _DiffVAEMode(enum.Enum):
        COMBINED_COMPILE = "combined_compile"
        CHUNKED_COMPILE = "chunked_compile"
        CHUNKED_EAGER = "chunked_eager"

    class _AllocatorTrimStrategy(enum.Enum):
        DEFER = "defer"
        TRIM = "trim"

    class _OffloadMode(enum.Enum):
        NONE = "none"

    class _ImageConditioningInput:
        def __init__(self, kind: str, path: str, frame_idx: int, strength: float) -> None:
            self.kind = kind
            self.path = path
            self.frame_idx = frame_idx
            self.strength = strength

        @classmethod
        def replace(cls, path: str, frame_idx: int, strength: float) -> "_ImageConditioningInput":
            return cls("replace", path, frame_idx, strength)

        @classmethod
        def guide(cls, path: str, frame_idx: int, strength: float) -> "_ImageConditioningInput":
            return cls("guide", path, frame_idx, strength)

    def _snap_frames_to_grid(frames: int) -> int:
        return ((max(1, int(frames)) - 1) // 8) * 8 + 1

    register("ltx_core", {}, is_pkg=True)
    register("ltx_core.allocator_trim_strategy", {"AllocatorTrimStrategy": _AllocatorTrimStrategy})
    register("ltx_core.color", {}, is_pkg=True)
    register("ltx_core.color.yuv", {"yuv420p_bt709_converter_": MagicMock()})
    register("ltx_core.components", {}, is_pkg=True)
    register("ltx_core.components.guiders", {"MultiModalGuider": object, "MultiModalGuiderParams": object})
    register("ltx_core.components.noisers", {"GaussianNoiser": object})
    register("ltx_core.components.patchifiers", {"get_pixel_coords": MagicMock()})
    register("ltx_core.components.schedulers", {"LTX2Scheduler": object})
    register("ltx_core.conditioning", {"ConditioningItem": type("ConditioningItem", (), {}), "VideoConditionByLatentIndex": object}, is_pkg=True)
    register("ltx_core.conditioning.mask_utils", {"extend_keyframes_mask": MagicMock(), "update_attention_mask": MagicMock()})
    register("ltx_core.conditioning.types", {}, is_pkg=True)
    register("ltx_core.conditioning.types.noise_mask_cond", {"TemporalRegionMask": object})
    register("ltx_core.loader", {"LTXV_LORA_COMFY_RENAMING_MAP": {}, "LoraPathStrengthAndSDOps": object}, is_pkg=True)
    register("ltx_core.loader.distributed_builders", {"SequenceParallelBuilder": object})
    register("ltx_core.loader.placement", {"NO_RETENTION": object(), "Placement": object, "RetentionPolicy": object})
    register("ltx_core.loader.registry", {"ModelRegistry": object})
    register("ltx_core.loader.simple_builder", {"SimpleBuilder": type("SimpleBuilder", (), {})})
    register("ltx_core.model", {}, is_pkg=True)
    register("ltx_core.model.audio_vae", {"encode_audio": MagicMock()})
    register("ltx_core.model.transformer", {"LTXV_MODEL_COMFY_RENAMING_MAP": {}, "LTXModelConfigurator": object}, is_pkg=True)
    register("ltx_core.model.transformer.compiling", {"CompilationConfig": object})
    register("ltx_core.model.transformer.cudagraph_capture", {"CudaGraphRunner": type("CudaGraphRunner", (), {"_shared_pool": None})})
    register("ltx_core.model.video_vae", {"AUTO_TILING": object()}, is_pkg=True)
    register("ltx_core.model.video_vae.transformer", {"DiffVAEMode": _DiffVAEMode})
    register("ltx_core.multigpu", {}, is_pkg=True)
    register("ltx_core.multigpu.transformer", {}, is_pkg=True)
    register("ltx_core.multigpu.transformer.attention", {"AttentionManager": object})
    register("ltx_core.quantization", {}, is_pkg=True)
    register("ltx_core.quantization.blockwise", {"build_fp8_policy": MagicMock()})
    register("ltx_core.quantization.nvfp4", {"build_nvfp4_prequant_policy": MagicMock()})
    register("ltx_core.tiling", {"DimensionTilingConfig": object, "TileCountConfig": object, "balanced_tile_split": MagicMock()})
    register("ltx_core.tools", {"VideoLatentTools": object})
    register("ltx_core.types", {"Audio": object, "AudioLatentShape": object, "DenoiseMask": object, "LatentState": object, "VideoLatentShape": object, "VideoPixelShape": object})

    register("ltx_pipelines", {}, is_pkg=True)
    register(
        "ltx_pipelines.chunks",
        {
            "Chunk": object,
            "ChunkConfig": object,
            "PlaybackSegment": object,
            "SequentialVideoFrameSource": object,
            "decode_chunks": MagicMock(),
            "denoise_chunks": MagicMock(),
            "generate_uniform_chunks": MagicMock(),
            "replace_chunks_audio": MagicMock(),
            "replace_video_conditionings": MagicMock(),
            "spatially_upsample_chunks": MagicMock(),
        },
        is_pkg=True,
    )
    register("ltx_pipelines.chunks.conditionings", {"OutOfClipGuideRepeat": object, "image_conditionings_for_chunk": MagicMock(), "reference_video_conditionings_for_chunk": MagicMock()})
    register("ltx_pipelines.distilled", {"ANCESTRAL_NOISE_SEED_OFFSET": 1, "ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET": 2, "ancestral_sampler_kwargs": MagicMock(), "should_use_ancestral_sampler": MagicMock(return_value=True)})
    register("ltx_pipelines.ic_lora", {"ICLoraStageConfig": object, "_load_mask_video": MagicMock()})
    register("ltx_pipelines.iclora_utils", {"read_lora_reference_downscale_factor": MagicMock(return_value=1), "read_lora_reference_temporal_scale_factor": MagicMock(return_value=1)})
    register("ltx_pipelines.multigpu", {}, is_pkg=True)
    register("ltx_pipelines.multigpu.controller", {"MGPUController": object, "SymmetricRunnerError": type("SymmetricRunnerError", (RuntimeError,), {})})
    register("ltx_pipelines.multigpu.runner", {"MGPURunner": type("MGPURunner", (), {}), "RunnerError": type("RunnerError", (RuntimeError,), {})})
    register("ltx_pipelines.multigpu.vae_builders", {"DistributedDecoderBuilder": object})
    register("ltx_pipelines.retake", {"audio_latent_from_file": MagicMock(), "create_initial_audio_latent": MagicMock(), "video_latent_from_file": MagicMock()})
    register("ltx_pipelines.utils", {}, is_pkg=True)
    register("ltx_pipelines.utils.blocks", {"AudioConditioner": object, "AudioDecoder": object, "DiffusionStage": object, "ImageConditioner": object, "PromptEncoder": object, "VideoDecoder": object, "VideoUpsampler": object})
    register("ltx_pipelines.utils.constants", {"DEFAULT_NEGATIVE_PROMPT": "blurry", "DISTILLED_SIGMA_VALUES": (1.0, 0.0), "DISTILLED_SIGMAS": object(), "STAGE_2_DISTILLED_SIGMAS": object()})
    register("ltx_pipelines.utils.denoisers", {"GuidedDenoiser": object, "SimpleDenoiser": object})
    register("ltx_pipelines.utils.helpers", {"ensure_tiling_config": MagicMock(), "get_device": MagicMock(), "snap_frames_to_grid": _snap_frames_to_grid})
    register("ltx_pipelines.utils.model_paths", {"ModelPaths": object})
    register("ltx_pipelines.utils.samplers", {"gradient_estimating_euler_denoising_loop": MagicMock(), "res2s_audio_video_denoising_loop": MagicMock()})
    register("ltx_pipelines.utils.tiled_diffusion", {"diffusion_stage_with_tiling": MagicMock()})
    register("ltx_pipelines.utils.types", {"EncodedAudio": object, "ImageConditioningInput": _ImageConditioningInput, "LoadedImageConditioning": object, "ModalitySpec": object, "OffloadMode": _OffloadMode, "VideoAudio": object})

    return stubs


@pytest.fixture
def video_mods(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Import all 15 backend/video/*.py modules cleanly with isolated stubs and temp cancel flag."""
    stubs = _build_dependency_stubs()
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.syspath_prepend(str(VIDEO_DIR))
    for target in VIDEO_MODULES:
        monkeypatch.delitem(sys.modules, target, raising=False)

    monkeypatch.setenv("ACESTEP_API_KEY", "test-secret-key")
    monkeypatch.setenv("WORKER_ROLE", "all")
    monkeypatch.setenv("KLEIN_ENABLED", "false")
    monkeypatch.setenv("BURST_HEADLESS_HOST", "video-burst-headless.video.svc.cluster.local")
    monkeypatch.setenv("BURST_PORT", "8080")
    monkeypatch.setenv("MIN_BURST_REPLICAS", "1")
    monkeypatch.setenv("MAX_BURST_REPLICAS", "4")

    loaded: dict[str, types.ModuleType] = {}
    for mod_name in ("config", "schemas", "storage", "mp4", "media", "msr", "upscale", "flux", "runner"):
        loaded[mod_name] = importlib.import_module(mod_name)

    # Redirect /dev/shm/ltx_cancel_flag into tmp_path so real mmap CancelFlag runs on macOS & Linux.
    real_create_flag = loaded["runner"].create_cancel_flag_file
    flag_file = tmp_path / "ltx_cancel_flag"

    def _redirected_create_flag(path: str):
        if path.startswith("/dev/shm/"):
            return real_create_flag(str(flag_file))
        return real_create_flag(path)

    monkeypatch.setattr(loaded["runner"], "create_cancel_flag_file", _redirected_create_flag)

    for mod_name in ("fleet", "engine", "stream", "render", "images", "server"):
        loaded[mod_name] = importlib.import_module(mod_name)

    yield types.SimpleNamespace(**loaded, flag_file=flag_file)

    try:
        loaded["engine"].cancel_flag.close()
    except OSError as exc:
        logging.getLogger(__name__).debug("test cancel_flag close ignored: %s", exc)
    for target in reversed(VIDEO_MODULES):
        sys.modules.pop(target, None)


# ---------------------------------------------------------------------------
# 0. Architecture Invariants: spawn-isolation, acyclic DAG, 1-word naming, Dockerfile parity
# ---------------------------------------------------------------------------


def _module_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    return imports


def test_runner_spawn_isolation_acyclic_dag_and_dockerfile_parity():
    py_files = sorted(VIDEO_DIR.glob("*.py"))
    stems = {p.stem for p in py_files}
    assert stems == set(VIDEO_MODULES)

    # Strict 1-word lowercase module filenames
    for stem in stems:
        assert stem.islower() and stem.isalnum() and stem[0].isalpha(), f"Expected 1-word lowercase filename, got {stem}.py"

    # Transitive import closure of runner.py MUST exclude FastAPI/HTTP/server orchestration (spawn safety)
    graph: dict[str, set[str]] = {p.stem: _module_imports(p) for p in py_files}
    visited: set[str] = set()
    stack = ["runner"]
    all_transitive: set[str] = set()
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        deps = graph[cur]
        all_transitive |= deps
        for dep in deps:
            if dep in stems and dep not in visited:
                stack.append(dep)

    forbidden = {"fastapi", "uvicorn", "httpx", "server", "engine", "fleet", "stream", "render", "images", "storage"}
    assert visited == {"runner", "config", "media", "mp4", "msr", "upscale"}
    assert all_transitive.isdisjoint(forbidden), f"runner.py leaked forbidden spawn deps: {all_transitive & forbidden}"

    # Zero GPL/LGPL multimedia imports or subprocess calls across all backend/video/*.py files
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        for banned in ("ffmpeg", "ffprobe", "import av", "media_io"):
            assert banned not in text, f"Forbidden token {banned!r} found in {py_file.name}"

    # Strictly acyclic internal module dependency graph
    internal_graph = {m: (deps & stems) for m, deps in graph.items()}
    state: dict[str, int] = {}

    def _dfs(node: str) -> None:
        state[node] = 1
        for nxt in internal_graph[node]:
            if state.get(nxt) == 1:
                raise AssertionError(f"Circular import detected involving {node} -> {nxt}")
            if state.get(nxt, 0) == 0:
                _dfs(nxt)
        state[node] = 2

    for mod in stems:
        if state.get(mod, 0) == 0:
            _dfs(mod)

    # Dockerfile copies & smoke-imports every module, installs official Cisco OpenH264 2.7.0 + MIT dsp==${DSP_VERSION}, zero GPL
    dockerfile = (VIDEO_DIR / "Dockerfile").read_text()
    for mod in VIDEO_MODULES:
        assert f"COPY {mod}.py /app/{mod}.py" in dockerfile
        assert mod in dockerfile.splitlines()[-4]
    for required in (
        "bzip2",
        "https://ciscobinary.openh264.org/libopenh264-2.7.0-linux64.8.so.bz2",
        "44ad0dd2c5af2bac84d26f89f2eb4e268708b8739323d15d33837f7221ce4980",
        "1522f873a482923c5ec018a4415e1866898197528828c50f90fd300c94620df3",
        "/usr/local/lib/libopenh264.so.8",
        "ldconfig",
        "ARG DSP_VERSION",
        '"dsp==${DSP_VERSION}"',
        "--mount=type=secret,id=ar_token",
        "miniaudio==1.73",
    ):
        assert required in dockerfile, f"Missing required Dockerfile line/token: {required}"
    assert "ffmpeg" not in dockerfile
    assert "ffprobe" not in dockerfile
    assert "\n    av \\\n" not in dockerfile
    cb_yaml = (VIDEO_DIR / "cloudbuild.yaml").read_text()
    assert '--build-arg "DSP_VERSION=${_DSP_VERSION}"' in cb_yaml
    assert "--secret id=ar_token,src=/workspace/.ar_token" in cb_yaml


# ---------------------------------------------------------------------------
# 1. Pydantic Request Schemas
# ---------------------------------------------------------------------------


def test_pydantic_schemas_accept_valid_and_reject_invalid_payloads(video_mods):
    sc = video_mods.schemas

    # UpscaleRequest keeps optional prompt fields for wire backward-compatibility.
    up = sc.UpscaleRequest(
        video_url="https://cdn.example.com/clip.mp4",
        prompt="keep faces sharp",
        prompt_embed_id="emb-1234567890abcdef",
        prompt_embeds_b64="eJw=",
        target="4k",
        seed=42,
    )
    assert up.target == "4k"
    assert up.prompt == "keep faces sharp"
    assert up.prompt_embed_id == "emb-1234567890abcdef"
    assert up.prompt_embeds_b64 == "eJw="
    with pytest.raises(pydantic.ValidationError):
        sc.UpscaleRequest(video_url="https://cdn.example.com/clip.mp4", target="8k")

    # GenerateRequest defaults and boundary checks
    gen = sc.GenerateRequest(prompt="cinematic rooftop rain", tier="hd", num_frames=121, fps=24.0)
    assert gen.start_strength == pytest.approx(0.85)
    assert gen.end_strength == pytest.approx(0.75)
    assert gen.carry_frames == 17
    with pytest.raises(pydantic.ValidationError):
        sc.GenerateRequest(prompt="x", num_frames=16)  # < 49
    with pytest.raises(pydantic.ValidationError):
        sc.GenerateRequest(prompt="x", num_frames=400)  # > 361
    with pytest.raises(pydantic.ValidationError):
        sc.GenerateRequest(prompt="x", ref_guides=[sc.RefGuide(role="character")] * 5)  # > 4

    # StanzaRequest & StanzaShotSpec
    stanza = sc.StanzaRequest(
        job_id="song-1:op-1",
        song_id="song-1",
        tier="standard",
        fps=24.0,
        ref_images_b64={"char-1": "YWJj"},
        shots=[
            sc.StanzaShotSpec(shot_id="sh-1", prompt="opening shot", num_frames=81),
            sc.StanzaShotSpec(shot_id="sh-2", prompt="follow-up", num_frames=97, carry_from_prev=True, exact_cut_frame_idx=72),
        ],
    )
    assert len(stanza.shots) == 2
    assert stanza.shots[1].carry_from_prev is True
    with pytest.raises(pydantic.ValidationError):
        sc.StanzaRequest(shots=[])  # min_length=1

    # EditRequest
    edit = sc.EditRequest(edit_kind="clean_plate", video_url="https://cdn.example.com/a.mp4", prompt="empty street")
    assert edit.tier == "standard"
    assert edit.conditioning_strength == pytest.approx(1.0)
    with pytest.raises(pydantic.ValidationError):
        sc.EditRequest(edit_kind="retake", video_url="https://cdn.example.com/a.mp4", prompt="x", tier="cinema")

    # ImageRequest & SketchBatchRequest
    img = sc.ImageRequest(prompt="portrait", width=1360, height=768, refs=["YWJj"], mode="edit", steps=12)
    assert img.steps == 12
    with pytest.raises(pydantic.ValidationError):
        sc.ImageRequest(prompt="portrait", steps=3)  # < 4
    with pytest.raises(pydantic.ValidationError):
        sc.ImageRequest(prompt="portrait", refs=["a"] * 11)  # > 10

    batch = sc.SketchBatchRequest(
        shared_refs={"r1": "YWJj"},
        items=[sc.SketchBatchItem(id="shot-1", prompt="neon alley", ref_ids=["r1"], steps=8)],
    )
    assert batch.items[0].id == "shot-1"
    with pytest.raises(pydantic.ValidationError):
        sc.SketchBatchRequest(items=[])


# ---------------------------------------------------------------------------
# 2. DemandTracker, FleetDispatcher, GpuScheduler, CancellationRegistry, EmbedCache
# ---------------------------------------------------------------------------


def test_demand_tracker_aggregates_caps_removes_and_prunes_ttl(video_mods, monkeypatch: pytest.MonkeyPatch):
    fl = video_mods.fleet
    cfg = video_mods.config
    now = [100.0]
    monkeypatch.setattr(fl.time, "monotonic", lambda: now[0])

    tracker = fl.DemandTracker()
    assert tracker.set_job("job-a", 2, ttl_sec=60.0) == 2
    assert tracker.set_job("job-b", 3, ttl_sec=20.0) == cfg.MAX_BURST_REPLICAS  # capped at 4
    assert tracker.snapshot() == (cfg.MAX_BURST_REPLICAS, 2)

    now[0] += 25.0
    assert tracker.snapshot() == (2, 1)

    assert tracker.set_job("job-a", 0) == 0
    assert tracker.snapshot() == (0, 0)


def test_fleet_dispatcher_prefer_burst_vs_anchor_and_strict_fifo(video_mods, monkeypatch: pytest.MonkeyPatch):
    fl = video_mods.fleet
    disp = fl.FleetDispatcher()
    monkeypatch.setattr(disp, "discover_burst_ips", lambda max_age=1.0: ["10.0.0.1", "10.0.0.2"])
    monkeypatch.setattr(disp, "_sync_queue_demand", lambda *_a, **_kw: None)

    t1, ip1 = disp.acquire(prefer_burst=True)
    t2, ip2 = disp.acquire(prefer_burst=True)
    t3, ip3 = disp.acquire(prefer_burst=True)
    assert (t1, ip1) == ("burst", "10.0.0.1")
    assert (t2, ip2) == ("burst", "10.0.0.2")
    assert (t3, ip3) == ("anchor", None)
    assert disp.total_in_flight() == 3

    order: list[str] = []

    def waiter(name: str):
        t, ip = disp.acquire(prefer_burst=True, timeout_sec=5.0)
        order.append(f"{name}:{t}:{ip}")
        disp.release(t, ip)

    th1 = threading.Thread(target=waiter, args=("w1",))
    th1.start()
    deadline = time.monotonic() + 2.0
    while disp.waiting_count() < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert disp.waiting_count() == 1

    th2 = threading.Thread(target=waiter, args=("w2",))
    th2.start()
    while disp.waiting_count() < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert disp.waiting_count() == 2

    disp.release(t1, ip1)
    th1.join(timeout=3.0)
    disp.release(t2, ip2)
    th2.join(timeout=3.0)
    disp.release(t3, ip3)

    assert order[0].startswith("w1:burst:10.0.0.1")
    assert order[1].startswith("w2:")
    assert disp.total_in_flight() == 0

    a_t, a_ip = disp.acquire(prefer_burst=False)
    b_t, b_ip = disp.acquire(prefer_burst=False)
    assert (a_t, a_ip) == ("anchor", None)
    assert (b_t, b_ip) == ("burst", "10.0.0.1")

    disp.acquire(prefer_burst=False)  # fills 10.0.0.2
    cancel_ev = threading.Event()
    cancel_ev.set()
    with pytest.raises(HTTPException) as exc:
        disp.acquire(prefer_burst=True, cancel_event=cancel_ev)
    assert exc.value.status_code == 499
    disp.release(a_t, a_ip)
    disp.release(b_t, b_ip)
    disp.release("burst", "10.0.0.2")


def test_fleet_dispatcher_klein_least_loaded_and_stale_reaper(video_mods, monkeypatch: pytest.MonkeyPatch):
    fl = video_mods.fleet
    disp = fl.FleetDispatcher()
    monkeypatch.setattr(disp, "discover_klein_burst_ips", lambda force=False: ["10.0.1.1", "10.0.1.2"])
    monkeypatch.setattr(disp, "_sync_image_demand", lambda *_a, **_kw: None)

    ip_a = disp.acquire_klein_burst(timeout_sec=2.0)
    ip_b = disp.acquire_klein_burst(timeout_sec=2.0)
    assert ip_a == "10.0.1.1"
    assert ip_b == "10.0.1.2"
    disp.release_klein_burst(ip_a)
    ip_c = disp.acquire_klein_burst(timeout_sec=2.0)
    assert ip_c == "10.0.1.1"
    disp.release_klein_burst(ip_b)
    disp.release_klein_burst(ip_c)

    disp._pod_busy["10.9.9.9"] = 1
    monkeypatch.setattr(disp, "discover_burst_ips", lambda max_age=1.0: [])
    assert disp.reap_stale_burst_ips(grace_sec=0.01) == 0
    time.sleep(0.02)
    assert disp.reap_stale_burst_ips(grace_sec=0.01) == 1
    assert "10.9.9.9" not in disp._pod_busy


def test_gpu_scheduler_priority_order_fair_aging_and_cancel(video_mods):
    cfg = video_mods.config
    en = video_mods.engine
    sched = en.GpuScheduler(video_aging_sec=10.0)

    order: list[str] = []
    holder_ready = threading.Event()
    release_holder = threading.Event()

    def hold():
        with sched.acquire(cfg.GPU_PRIO_VIDEO):
            holder_ready.set()
            release_holder.wait(timeout=3.0)

    t_hold = threading.Thread(target=hold)
    t_hold.start()
    assert holder_ready.wait(timeout=2.0)

    def waiter(label: str, prio: int):
        with sched.acquire(prio):
            order.append(label)

    t_p2 = threading.Thread(target=waiter, args=("video", cfg.GPU_PRIO_VIDEO))
    t_p2.start()
    while len(sched._waiters) < 1:
        time.sleep(0.005)
    t_p1 = threading.Thread(target=waiter, args=("image", cfg.GPU_PRIO_IMAGE))
    t_p1.start()
    while len(sched._waiters) < 2:
        time.sleep(0.005)
    t_p0 = threading.Thread(target=waiter, args=("encode", cfg.GPU_PRIO_ENCODE))
    t_p0.start()
    while len(sched._waiters) < 3:
        time.sleep(0.005)

    release_holder.set()
    for th in (t_hold, t_p2, t_p1, t_p0):
        th.join(timeout=3.0)
    assert order == ["encode", "image", "video"]

    aging_sched = en.GpuScheduler(video_aging_sec=0.05)
    now = 100.0
    p0_entry = (cfg.GPU_PRIO_ENCODE, 3, now)
    p1_entry = (cfg.GPU_PRIO_IMAGE, 2, now)
    p2_aged = (cfg.GPU_PRIO_VIDEO, 1, now - 0.1)
    p2_fresh = (cfg.GPU_PRIO_VIDEO, 4, now)
    ranked = sorted([p2_fresh, p1_entry, p2_aged, p0_entry], key=lambda e: aging_sched._effective_key(e, now))
    assert ranked == [p0_entry, p2_aged, p1_entry, p2_fresh]

    cancel_ev = threading.Event()
    cancel_ev.set()
    with pytest.raises(HTTPException) as exc:
        with sched.acquire(cfg.GPU_PRIO_VIDEO, cancel_event=cancel_ev):
            pass
    assert exc.value.status_code == 499


def test_cancellation_registry_matching_and_real_mmap_flag(video_mods, tmp_path: Path):
    en = video_mods.engine
    flag = video_mods.runner.create_cancel_flag_file(str(tmp_path / "cancel_flag"))
    reg = en.CancellationRegistry(flag)
    try:
        ev1 = reg.register("songA:req1", job_id="job1:sub", song_id="songA")
        ev2 = reg.register("req2", job_id="job2", song_id="songB")
        assert reg.set_active_local("songA:req1", "job1:sub", "songA", ev1) is True
        assert flag.is_set() is False

        assert reg.cancel(job_id="job1") == 1
        assert ev1.is_set() is True
        assert ev2.is_set() is False
        assert flag.is_set() is True

        reg.clear_active_local("songA:req1")
        assert flag.is_set() is False
        assert reg.set_active_local("songA:req1", "job1:sub", "songA", ev1) is False

        assert reg.cancel(song_id="songB") == 1
        assert ev2.is_set() is True

        ev3 = reg.register("req3")
        assert reg.cancel(all_jobs=True) >= 1
        assert ev3.is_set() is True
    finally:
        flag.close()


def test_embed_cache_keying_eviction_and_ttl(video_mods, monkeypatch: pytest.MonkeyPatch):
    en = video_mods.engine
    now = [1000.0]
    monkeypatch.setattr(en.time, "monotonic", lambda: now[0])

    cache = en.EmbedCache(ttl_sec=30.0, max_items=2)
    k1 = cache.key_for_prompt("prompt one")
    k2 = cache.key_for_prompt("prompt two")
    k3 = cache.key_for_prompt("prompt three")
    assert k1.startswith("emb-") and len(k1) == 20

    cache.put_keyed([(k1, "v1"), (k2, "v2")])
    assert cache.has(k1) is True
    assert cache.get(k2) == "v2"

    cache.put_keyed([(k3, "v3")])
    assert cache.get(k1) is None
    assert cache.get(k2) == "v2"
    assert cache.get(k3) == "v3"

    now[0] += 35.0
    assert cache.get(k2) is None
    assert cache.get(k3) is None


# ---------------------------------------------------------------------------
# 3. SSRF Guard & Media Input Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url,expected_status",
    [
        ("file:///etc/passwd", 400),
        ("ftp://example.com/a.mp4", 400),
        ("https://user:pass@example.com/a.mp4", 400),
        ("http://localhost:8080/health", 400),
        ("http://foo.localhost/a.mp4", 400),
        ("http://service.local/a.mp4", 400),
        ("http://metadata.google.internal/computeMetadata/v1/", 400),
        ("http://video-anchor-internal.video.svc/health", 400),
        ("http://video-burst-headless.video.svc.cluster.local:8080/health", 400),
        ("http://127.0.0.1/a.mp4", 400),
        ("http://10.128.0.97/a.mp4", 400),
        ("http://169.254.169.254/latest/meta-data/", 400),
        ("http://192.168.1.10/a.mp4", 400),
        ("http://[::1]/a.mp4", 400),
    ],
)
def test_ssrf_guard_blocks_private_and_internal_urls(video_mods, bad_url: str, expected_status: int):
    st = video_mods.stream
    with pytest.raises(HTTPException) as exc:
        st.assert_public_input_url(bad_url)
    assert exc.value.status_code == expected_status


def test_ssrf_guard_dns_resolution_accepts_public_and_blocks_private(video_mods, monkeypatch: pytest.MonkeyPatch):
    st = video_mods.stream

    monkeypatch.setattr(
        st.socket,
        "getaddrinfo",
        lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))],
    )
    st.assert_public_input_url("https://cdn.rawchunks.space/media/clip.mp4")

    monkeypatch.setattr(
        st.socket,
        "getaddrinfo",
        lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.15", port))],
    )
    with pytest.raises(HTTPException) as exc:
        st.assert_public_input_url("https://rebind.example.com/clip.mp4")
    assert exc.value.status_code == 403


def test_decode_b64_image_and_materialize_input(video_mods, tmp_path: Path):
    st = video_mods.stream
    raw = b"\xff\xd8\xff\xe0jpeg-bytes"
    b64 = base64.b64encode(raw).decode("ascii")
    assert st.decode_b64_image(f"data:image/jpeg;base64,{b64}", label="refs[0]") == raw
    with pytest.raises(HTTPException) as exc:
        st.decode_b64_image("", label="refs[0]")
    assert exc.value.status_code == 422

    p = st.materialize_input(tmp_path, "start.jpg", None, b64)
    assert p is not None and p.read_bytes() == raw


# ---------------------------------------------------------------------------
# 4. flux.py: BBox Normalization, Prompt Formatting, Dimensions & RefLatentCache LRU
# ---------------------------------------------------------------------------


def test_flux_normalize_bboxes_format_prompt_and_validate_dims(video_mods):
    f = video_mods.flux

    f.validate_dimensions(1360, 768)
    with pytest.raises(ValueError, match="multiples of 16"):
        f.validate_dimensions(1000, 1024)
    with pytest.raises(ValueError, match=r"\[64, 4096\]"):
        f.validate_dimensions(32, 768)

    t2i_rows = f.normalize_bboxes(
        [
            {"id": "hero_1", "bbox": [0.1, 0.2, 0.9, 0.8], "desc": "singer in red jacket"},
            {"id": "neon_sign", "bbox": [50, 100, 250, 400], "desc": "glowing sign"},
        ],
        num_refs=0,
    )
    assert t2i_rows == [
        {"id": "hero_1", "bbox": [100, 200, 900, 800], "desc": "singer in red jacket"},
        {"id": "neon_sign", "bbox": [50, 100, 250, 400], "desc": "glowing sign"},
    ]

    i2i_rows = f.normalize_bboxes(
        [
            {"id": "subj", "from": "ref_image_0", "src_bbox": [0.0, 0.0, 1.0, 1.0], "tgt_bbox": [100, 100, 900, 700], "desc": "main character"},
            {"id": "prop", "from": "target", "src_bbox": None, "tgt_bbox": [500, 500, 800, 800], "desc": "guitar"},
        ],
        num_refs=1,
    )
    assert i2i_rows[0]["from"] == "ref_image_0"
    assert i2i_rows[0]["src_bbox"] == [0, 0, 1000, 1000]
    assert i2i_rows[1]["src_bbox"] is None

    with pytest.raises(ValueError, match="duplicates"):
        f.normalize_bboxes([{"id": "a", "bbox": [0, 0, 100, 100]}, {"id": "a", "bbox": [10, 10, 200, 200]}])
    with pytest.raises(ValueError, match="ASCII letter"):
        f.normalize_bboxes([{"id": "1bad", "bbox": [0, 0, 100, 100]}])
    with pytest.raises(ValueError, match="out of 0-1000 bounds"):
        f.normalize_bboxes([{"id": "inv", "bbox": [500, 100, 400, 200]}])
    with pytest.raises(ValueError, match="T2I"):
        f.normalize_bboxes([{"id": "a", "bbox": [0, 0, 100, 100]}], num_refs=1)
    with pytest.raises(ValueError, match="exceeds provided refs"):
        f.normalize_bboxes([{"id": "a", "from": "ref_image_2", "src_bbox": [0, 0, 100, 100], "tgt_bbox": [0, 0, 100, 100]}], num_refs=2)
    with pytest.raises(ValueError, match="invalid origin/src_bbox"):
        f.normalize_bboxes([{"id": "a", "from": "target", "src_bbox": [0, 0, 100, 100], "tgt_bbox": [0, 0, 100, 100]}], num_refs=1)

    assert f.format_bbox_prompt("  clean scene  ", None) == "clean scene"
    formatted = f.format_bbox_prompt("clean scene", [{"id": "hero", "bbox": [0.1, 0.1, 0.5, 0.5], "desc": "hero"}])
    assert formatted.startswith("clean scene [")
    reconciled = f.format_bbox_prompt(formatted, [{"id": "hero", "bbox": [0.2, 0.2, 0.6, 0.6], "desc": "moved"}])
    assert '"moved"' in reconciled and '"hero"' in reconciled
    assert reconciled.startswith('clean scene [{"id": "hero", "bbox": [200, 200, 600, 600], "desc": "moved"}]')
    assert '"bbox": [100, 100, 500, 500]' not in reconciled


def test_flux_ref_latent_cache_lru_eviction(video_mods):
    f = video_mods.flux
    cache = f.RefLatentCache(max_items=2)
    assert cache.get(("sha1", "multi")) is None
    assert cache.misses == 1 and cache.hits == 0

    cache.put(("sha1", "multi"), "tok1", "id1")
    cache.put(("sha2", "single_edit"), "tok2", "id2")
    assert len(cache) == 2

    assert cache.get(("sha1", "multi")) == ("tok1", "id1")
    assert cache.hits == 1

    cache.put(("sha3", "multi"), "tok3", "id3")
    assert len(cache) == 2
    assert cache.get(("sha2", "single_edit")) is None
    assert cache.get(("sha1", "multi")) == ("tok1", "id1")
    assert cache.get(("sha3", "multi")) == ("tok3", "id3")

    cache.clear()
    assert len(cache) == 0


# ---------------------------------------------------------------------------
# 5. msr.py, media.py & runner.py Pure Utilities
# ---------------------------------------------------------------------------


def test_msr_media_and_runner_pure_helpers(video_mods, tmp_path: Path):
    r = video_mods.runner
    m = video_mods.msr
    med = video_mods.media

    assert r._conditioning_fps(24.0) == 24.0
    assert r._conditioning_fps(48.0) == 60.0
    assert r._default_generated_keyframes(73, stride=24) == [24, 48, 72]
    assert r._default_generated_keyframes(17, stride=24) == [16]
    assert m._aspect_family(1920, 1080) == "landscape"
    assert m._aspect_family(768, 1360) == "portrait"
    assert m._aspect_family(1024, 1024) == "square"

    ordered = m.order_ref_guides(
        [
            (Path("w1.jpg"), 0.6, "world"),
            (Path("c1.jpg"), 0.8, "character"),
            (Path("p1.jpg"), 0.7, "prop"),
            (Path("w2.jpg"), 0.5, "world"),
            (Path("c2.jpg"), 0.8, "character"),
        ]
    )
    assert [p.name for p, _, _ in ordered] == ["c1.jpg", "p1.jpg", "c2.jpg", "w1.jpg"]

    s1, s2 = r._build_image_bindings(
        start_img=Path("start.jpg"),
        start_strength=0.85,
        end_img=Path("end.jpg"),
        end_frame_idx=90,
        end_strength=0.75,
        total_frames=121,
        carry_frames=0,
    )
    assert len(s1) == 2 and len(s2) == 1
    assert s1[0].kind == "replace" and s1[0].frame_idx == 0
    assert s1[1].kind == "guide" and s1[1].frame_idx == 90

    s1_carry, s2_carry = r._build_image_bindings(
        start_img=Path("start.jpg"),
        start_strength=0.85,
        end_img=Path("end.jpg"),
        end_frame_idx=90,
        end_strength=0.75,
        total_frames=121,
        carry_frames=17,
    )
    assert len(s2_carry) == 0
    assert len(s1_carry) == 1 and s1_carry[0].frame_idx == 107

    # Verify OpenH264 2.6.0 ctypes ABI structure sizes match official v2.6.0 LP64 headers byte-for-byte
    import ctypes

    mp4_mod = video_mods.mp4
    assert ctypes.sizeof(mp4_mod.SSliceArgument) == 152
    assert ctypes.sizeof(mp4_mod.SSpatialLayerConfig) == 200
    assert ctypes.sizeof(mp4_mod.SEncParamExt) == 924
    assert ctypes.sizeof(mp4_mod.SLayerBSInfo) == 56
    assert ctypes.sizeof(mp4_mod.SFrameBSInfo) == 7192
    assert ctypes.sizeof(mp4_mod.SSourcePicture) == 80
    assert ctypes.sizeof(mp4_mod.SDecodingParam) == 32
    assert ctypes.sizeof(mp4_mod.SBufferInfo) == 72


# ---------------------------------------------------------------------------
# 6. FastAPI Route Contracts (/health, /ready, /demand, /cancel, /encode, /generate, /image, /sketch-batch, /edit, /upscale, /generate-stanza)
# ---------------------------------------------------------------------------


def test_routes_health_ready_auth_demand_cancel_and_header_forwarding(video_mods, monkeypatch: pytest.MonkeyPatch):
    s = video_mods.server
    cfg = video_mods.config
    fl = video_mods.fleet
    en = video_mods.engine
    client = TestClient(s.app)
    auth = {"Authorization": "Bearer test-secret-key"}

    monkeypatch.setattr(fl.fleet_dispatcher, "discover_burst_ips", lambda max_age=1.0: ["10.0.2.1"])
    monkeypatch.setattr(fl.burst_scaler, "enabled", lambda: False)

    h = client.get("/health")
    assert h.status_code == 200
    hb = h.json()
    assert hb["ok"] is True
    assert hb["role"] == "all"
    assert hb["burst_ready"] == 1
    assert "vram_used_gb" in hb and "in_flight" in hb and "waiting" in hb

    en.engine.base_loaded = False
    assert client.get("/ready").status_code == 503

    en.engine.base_loaded = True
    assert client.get("/ready").status_code == 200
    assert client.get("/ready").json() == {"ready": True}

    s.draining_event.set()
    r_drain = client.get("/ready")
    assert r_drain.status_code == 503 and r_drain.json()["draining"] is True
    s.draining_event.clear()

    monkeypatch.setattr(cfg, "KLEIN_ENABLED", True)
    en.engine.klein_ready = False
    assert client.get("/ready").status_code == 503
    en.engine.klein_ready = True
    assert client.get("/ready").status_code == 200
    monkeypatch.setattr(cfg, "KLEIN_ENABLED", False)

    assert client.post("/demand", json={"job_id": "j1", "desired": 2}).status_code == 401
    assert client.post("/demand", json={"job_id": "j1", "desired": 2}, headers={"Authorization": "Bearer wrong"}).status_code == 401
    monkeypatch.setattr(cfg, "API_KEY", "")
    assert client.post("/demand", json={"job_id": "j1", "desired": 2}).status_code == 503
    monkeypatch.setattr(cfg, "API_KEY", "test-secret-key")

    d = client.post("/demand", json={"job_id": "j1", "desired": 3, "ttl_sec": 120.0}, headers=auth)
    assert d.status_code == 200
    assert d.json() == {"ok": True, "desired": 3, "burst_ready": 1}
    md = client.get("/metrics/demand")
    assert md.status_code == 200 and md.json()["desired"] == 3 and md.json()["active_jobs"] == 1

    fanout_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(fl, "fanout_burst_cancel", lambda payload, _auth=None, target_ip=None: fanout_calls.append(payload))
    ev = en.cancellation_registry.register("req-cancel-1", job_id="job-c1", song_id="song-c1")
    c = client.post("/cancel", json={"song_id": "song-c1"}, headers=auth)
    assert c.status_code == 200 and c.json() == {"ok": True, "matched": 1}
    assert ev.is_set() is True
    assert len(fanout_calls) == 1

    c_direct = client.post("/cancel", json={"song_id": "song-c1"}, headers={**auth, "X-Internal-Direct": "1"})
    assert c_direct.status_code == 200
    assert len(fanout_calls) == 1
    en.cancellation_registry.unregister("req-cancel-1")

    fwd = fl.forward_headers("Bearer test-secret-key")
    assert fwd == {"Content-Type": "application/json", "X-Internal-Direct": "1", "Authorization": "Bearer test-secret-key"}


def test_routes_encode_generate_image_and_sketch_batch_contracts(video_mods, monkeypatch: pytest.MonkeyPatch):
    s = video_mods.server
    cfg = video_mods.config
    fl = video_mods.fleet
    en = video_mods.engine
    im = video_mods.images
    client = TestClient(s.app)
    auth = {"Authorization": "Bearer test-secret-key"}

    encode_calls: list[list[str]] = []

    def _fake_encode(prompts: list[str]) -> list[str]:
        encode_calls.append(list(prompts))
        return [f"b64-{p}" for p in prompts]

    monkeypatch.setattr(en.engine, "encode_prompts", _fake_encode)
    r1 = client.post("/encode", json={"prompts": ["sunset", "neon"], "inline": True}, headers=auth)
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["count"] == 2 and body1["cached_hits"] == 0
    assert body1["embeds"] == ["b64-sunset", "b64-neon"]

    r2 = client.post("/encode", json={"prompts": ["sunset", "rain"]}, headers=auth)
    assert r2.status_code == 200
    assert r2.json()["cached_hits"] == 1
    assert encode_calls == [["sunset", "neon"], ["rain"]]

    monkeypatch.setattr(fl.fleet_dispatcher, "acquire", lambda **_kw: ("burst", "10.0.2.9"))
    monkeypatch.setattr(fl.fleet_dispatcher, "release", lambda *_a, **_kw: None)
    captured_posts: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    class _FakeHttpClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a: Any):
            return False

        def post(self, url: str, json: dict[str, Any], headers: dict[str, str]):
            captured_posts.append((url, json, headers))
            if url.endswith("/generate"):
                return httpx.Response(
                    200,
                    content=b"fake-mp4-data",
                    headers={
                        "X-Render-Ms": "1234",
                        "X-Seed": "777",
                        "X-Frames": "121",
                        "X-Resolution": "1280x704",
                        "X-Ignored-Header": "drop-me",
                    },
                )
            return httpx.Response(
                200,
                content=b"fake-jpg-data",
                headers={"x-seed": "99", "x-infer-ms": "420", "x-width": "1024", "x-height": "1024"},
            )

    monkeypatch.setattr(fl.httpx, "Client", _FakeHttpClient)
    monkeypatch.setattr(im.httpx, "Client", _FakeHttpClient)

    g = client.post("/generate", json={"prompt": "sunset", "tier": "standard", "num_frames": 121}, headers=auth)
    assert g.status_code == 200
    assert g.content == b"fake-mp4-data"
    assert g.headers["x-render-ms"] == "1234"
    assert g.headers["x-seed"] == "777"
    assert g.headers["x-frames"] == "121"
    assert g.headers["x-resolution"] == "1280x704"
    assert "x-ignored-header" not in g.headers
    assert captured_posts[0][0] == "http://10.0.2.9:8080/generate"
    assert captured_posts[0][2]["X-Internal-Direct"] == "1"
    assert captured_posts[0][1]["prompt_embed_id"] == en.embed_cache.key_for_prompt("sunset")
    assert captured_posts[0][1]["prompt_embeds_b64"] is None
    assert captured_posts[0][1]["neg_prompt_embeds_b64"] is None

    bad_img = client.post("/image", json={"prompt": "test", "width": 1000, "height": 1024}, headers=auth)
    assert bad_img.status_code == 422

    monkeypatch.setattr(fl.fleet_dispatcher, "acquire_klein_burst", lambda **_kw: "10.0.2.9")
    monkeypatch.setattr(fl.fleet_dispatcher, "release_klein_burst", lambda _ip: None)
    img_resp = client.post("/image", json={"prompt": "neon prism", "width": 1024, "height": 1024}, headers=auth)
    assert img_resp.status_code == 200
    assert img_resp.content == b"fake-jpg-data"
    assert img_resp.headers["x-seed"] == "99"
    assert img_resp.headers["x-infer-ms"] == "420"
    assert img_resp.headers["x-width"] == "1024"
    assert img_resp.headers["x-height"] == "1024"

    bad_batch = client.post(
        "/sketch-batch",
        json={"shared_refs": {}, "items": [{"id": "s1", "prompt": "hi", "ref_ids": ["missing"]}]},
        headers=auth,
    )
    assert bad_batch.status_code == 422

    monkeypatch.setattr(cfg, "KLEIN_ENABLED", True)

    def _fake_gen_img(*, prompt: str, **_kw: Any):
        if prompt == "fail-me":
            raise HTTPException(status_code=422, detail="bad bbox")
        return (b"jpg-bytes", 123, 1360, 768, 310)

    monkeypatch.setattr(en.engine, "generate_image", _fake_gen_img)
    sb = client.post(
        "/sketch-batch",
        json={
            "shared_refs": {"r1": base64.b64encode(b"ref-img").decode("ascii")},
            "items": [
                {"id": "ok-1", "prompt": "rooftop", "ref_ids": ["r1"]},
                {"id": "err-2", "prompt": "fail-me"},
            ],
        },
        headers=auth,
    )
    assert sb.status_code == 200
    lines = [json.loads(line) for line in sb.text.strip().splitlines()]
    assert len(lines) == 2
    assert lines[0] == {
        "id": "ok-1",
        "ok": True,
        "jpeg_b64": base64.b64encode(b"jpg-bytes").decode("ascii"),
        "seed": 123,
        "infer_ms": 310,
    }
    assert lines[1] == {"id": "err-2", "ok": False, "error": "bad bbox"}


def test_routes_stanza_edit_upscale_negative_embed_and_burst_scaler(video_mods, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    s = video_mods.server
    cfg = video_mods.config
    fl = video_mods.fleet
    en = video_mods.engine
    client = TestClient(s.app)
    auth = {"Authorization": "Bearer test-secret-key"}

    en.engine.base_loaded = True
    en.engine.warmed = True
    en.engine.neg_embeds_b64 = "neg-b64-token"
    ne = client.get("/negative-embed", headers=auth)
    assert ne.status_code == 200 and ne.json() == {"neg_prompt_embeds_b64": "neg-b64-token"}

    w = client.post("/warm", headers=auth)
    assert w.status_code == 200 and w.json()["ok"] is True and w.json()["role"] == "all"

    monkeypatch.setattr(fl.fleet_dispatcher, "acquire", lambda **_kw: ("burst", "10.0.3.7"))
    monkeypatch.setattr(fl.fleet_dispatcher, "release", lambda *_a, **_kw: None)
    monkeypatch.setattr(en.engine, "encode_prompts", lambda prompts: [f"emb-{p}" for p in prompts])
    seen_urls: list[str] = []

    class _FakeProxyClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a: Any):
            return False

        def post(self, url: str, json: dict[str, Any], headers: dict[str, str]):
            seen_urls.append(url)
            return httpx.Response(
                200,
                content=b"proxied-mp4",
                headers={
                    "X-Render-Ms": "888",
                    "X-Seed": "42",
                    "X-Frames": "81",
                    "X-Resolution": "1920x1080",
                },
            )

    monkeypatch.setattr(fl.httpx, "Client", _FakeProxyClient)

    ed = client.post(
        "/edit",
        json={"edit_kind": "retake", "video_url": "https://cdn.example.com/in.mp4", "prompt": "brighter sky"},
        headers=auth,
    )
    assert ed.status_code == 200 and ed.content == b"proxied-mp4"
    assert ed.headers["x-render-ms"] == "888" and ed.headers["x-resolution"] == "1920x1080"

    up = client.post(
        "/upscale",
        json={"video_url": "https://cdn.example.com/in.mp4", "target": "1080p"},
        headers=auth,
    )
    assert up.status_code == 200 and up.content == b"proxied-mp4"
    assert seen_urls == ["http://10.0.3.7:8080/edit", "http://10.0.3.7:8080/upscale"]

    monkeypatch.setattr(fl.fleet_dispatcher, "acquire", lambda **_kw: ("anchor", None))
    monkeypatch.setattr(en.engine, "ensure_job_weights", lambda **_kw: None)

    def _fake_stream_job(*, kind: str, job: dict[str, Any], **_kw: Any):
        assert kind == "stanza"
        for sh in job["shots"]:
            yield {"type": "started", "shot_id": sh["shot_id"]}
            Path(sh["out_path"]).write_bytes(b"shot-mp4-bytes")
            yield {
                "type": "shot",
                "shot_id": sh["shot_id"],
                "seed": sh["seed"],
                "frames": sh["num_frames"],
                "carry_frames": 0,
                "render_ms": 512,
                "out_path": sh["out_path"],
            }
        yield {"type": "done", "count": len(job["shots"])}

    monkeypatch.setattr(en.engine, "run_stream_job", _fake_stream_job)
    stanza_resp = client.post(
        "/generate-stanza",
        json={
            "job_id": "song-1:stanza-1",
            "tier": "standard",
            "fps": 24.0,
            "shots": [{"shot_id": "s1", "prompt": "sunrise", "num_frames": 81, "seed": 7}],
        },
        headers=auth,
    )
    assert stanza_resp.status_code == 200
    events = [json.loads(line) for line in stanza_resp.text.strip().splitlines()]
    assert [e["type"] for e in events] == ["queued", "started", "shot", "done"]
    assert events[2]["shot_id"] == "s1"
    assert base64.b64decode(events[2]["mp4_b64"]) == b"shot-mp4-bytes"
    assert events[3]["count"] == 1

    token_file = tmp_path / "sa_token"
    token_file.write_text("k8s-token")
    monkeypatch.setattr(cfg, "BURST_DEPLOYMENT", "video-burst")
    monkeypatch.setattr(cfg, "BURST_COOLDOWN_SEC", 100.0)
    scaler = fl.BurstScaler()
    scaler._token_path = token_file
    scaler._ca_path = tmp_path / "missing_ca.crt"
    now = [500.0]
    monkeypatch.setattr(fl.time, "monotonic", lambda: now[0])

    current_replicas = [1]
    patched: list[int] = []

    class _FakeK8sClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a: Any):
            return False

        def get(self, url: str, headers: dict[str, str]):
            return httpx.Response(200, json={"spec": {"replicas": current_replicas[0]}}, request=httpx.Request("GET", url))

        def patch(self, url: str, headers: dict[str, str], json: dict[str, Any]):
            val = int(json["spec"]["replicas"])
            current_replicas[0] = val
            patched.append(val)
            return httpx.Response(200, json={"spec": {"replicas": val}}, request=httpx.Request("PATCH", url))

    monkeypatch.setattr(fl.httpx, "Client", _FakeK8sClient)
    scaler.sync(desired=3, in_flight=0)
    assert patched == [3]

    now[0] += 30.0
    scaler.sync(desired=0, in_flight=0)
    assert patched == [3]

    now[0] += 80.0
    scaler.sync(desired=0, in_flight=0)
    assert patched == [3, 1]


# ---------------------------------------------------------------------------
# 7. Zero-GPL mp4.py Container, MP3-in-MP4 (0x6B), Audio Padding, Mask/Source, Upscaler & OpenH264
# ---------------------------------------------------------------------------


def _make_synthetic_mp3_stream(num_audio_frames: int = 10, *, include_info_header: bool = True) -> bytes:
    """Build valid MPEG-1 Layer III 48 kHz stereo 192 kbps (576-byte) CBR frames."""
    hdr = bytes([0xFF, 0xFB, 0xB4, 0x04])  # MPEG-1, Layer III, no CRC, 192 kbps, 48 kHz, stereo
    out = bytearray()
    if include_info_header:
        info_frame = bytearray(576)
        info_frame[0:4] = hdr
        info_frame[36:40] = b"Info"
        out.extend(info_frame)
    for i in range(num_audio_frames):
        frame = bytearray(576)
        frame[0:4] = hdr
        frame[4] = (i + 1) & 0xFF
        frame[-1] = (0xA0 + i) & 0xFF
        out.extend(frame)
    return bytes(out)


def _sample_sps_pps() -> tuple[bytes, bytes]:
    # Valid High-profile (0x64) SPS & PPS NAL bodies (without start codes)
    sps = bytes.fromhex("67640c14ac18d02802dd350505050608000001")
    pps = bytes.fromhex("68ee3c80")
    return sps, pps


def test_mp4_container_faststart_avcc_colr_mp3_0x6b_and_bitstream_copy(video_mods, tmp_path: Path):
    mp4_mod = video_mods.mp4
    med = video_mods.media

    mp3_bytes = _make_synthetic_mp3_stream(12, include_info_header=True)
    frames, sr, spf, ch, avg_br, mpeg_ver = mp4_mod.parse_mp3_frames(mp3_bytes)
    assert len(frames) == 12
    assert sr == 48000 and spf == 1152 and ch == 2 and avg_br == 192000 and mpeg_ver == 3

    sps, pps = _sample_sps_pps()
    av_mp4 = tmp_path / "clip_av.mp4"
    with mp4_mod.Mp4Writer(av_mp4, width=640, height=352, fps=24.0, audio_mp3_bytes=mp3_bytes) as writer:
        for i in range(12):
            nal = bytes([0x65 if i == 0 else 0x41, i & 0xFF, 0xAA, 0xBB, 0xCC])
            writer.write_h264_sample([nal], is_idr=(i == 0), sps=sps, pps=pps)

    info = mp4_mod.parse_mp4(av_mp4)
    assert info.is_faststart is True
    assert 0 < info.moov_offset < info.mdat_offset

    meta = mp4_mod.probe_video(av_mp4)
    assert meta["width"] == 640
    assert meta["height"] == 352
    assert meta["fps"] == pytest.approx(24.0)
    assert meta["num_frames"] == 12
    assert meta["duration"] == pytest.approx(0.5)
    assert meta["has_audio"] is True
    assert med.has_audio_stream(av_mp4) is True

    # Verify video avcC + BT.709 colr + audio mp4a OTI 0x6B
    assert info.video is not None
    assert info.video.codec == "avc1"
    assert info.video.sps_list == [sps] and info.video.pps_list == [pps]
    assert (info.video.color_primaries, info.video.color_trc, info.video.color_matrix, info.video.color_full_range) == (
        1,
        1,
        1,
        False,
    )
    assert info.audio is not None
    assert info.audio.codec == "mp4a"
    assert info.audio.object_type_indication == 0x6B
    assert info.audio.sample_rate == 48000 and info.audio.channels == 2
    assert len(info.audio.samples or []) == 12

    # get_videostream_metadata matches probed dimensions/frames/fps
    vshape = mp4_mod.get_videostream_metadata(av_mp4)
    assert vshape.width == 640 and vshape.height == 352 and vshape.frames == 12 and vshape.fps == pytest.approx(24.0)

    # Video-only MP4 has has_audio=False
    v_only = tmp_path / "video_only.mp4"
    with mp4_mod.Mp4Writer(v_only, width=320, height=176, fps=24.0) as writer:
        writer.write_h264_sample([bytes([0x65, 1, 2, 3])], is_idr=True, sps=sps, pps=pps)
    assert mp4_mod.probe_video(v_only)["has_audio"] is False
    assert med.has_audio_stream(v_only) is False
    assert mp4_mod.decode_audio_raw(v_only) is None

    # Lossless audio bitstream copy with -shortest trim (6 video frames = 0.25s -> <= 11 MP3 frames)
    copied = tmp_path / "copied_audio.mp4"
    with mp4_mod.Mp4Writer(copied, width=1280, height=704, fps=24.0, copy_audio_from=av_mp4) as writer:
        for i in range(6):
            writer.write_h264_sample([bytes([0x65 if i == 0 else 0x41, i, 7, 8])], is_idr=(i == 0), sps=sps, pps=pps)
    c_info = mp4_mod.parse_mp4(copied)
    assert c_info.is_faststart is True
    assert c_info.audio is not None and c_info.audio.object_type_indication == 0x6B
    assert len(c_info.audio.samples or []) == 11

    # Verify avcC High-profile extension uses profile_idc=244 (not 144) + 0xFD (4:2:0) and ES_ID=2 in esds
    for prof in (100, 110, 122, 244):
        avcc_box = mp4_mod._build_avcc_box(bytes([0x67, prof, 0x00, 0x28, 0xAC]), pps)
        assert avcc_box[-4:] == bytes([0xFD, 0xF8, 0xF8, 0x00])
    non_high_avcc = mp4_mod._build_avcc_box(bytes([0x67, 144, 0x00, 0x28, 0xAC]), pps)
    assert non_high_avcc[-4:] != bytes([0xFD, 0xF8, 0xF8, 0x00])

    mp4a_entry = mp4_mod._build_mp4a_mp3_stsd_entry(channels=2, sample_rate=48000, avg_bitrate=192000)
    esds_pos = mp4a_entry.index(b"esds")
    # FullBox header (4) + ES_DescrTag (1) + 4-byte length (4) -> 2-byte big-endian ES_ID == 2
    assert mp4a_entry[esds_pos + 13 : esds_pos + 15] == b"\x00\x02"

    # Illegal QuickTime `sowt` fallback is removed: muxing WAV without dsp.encode_mp3 fails closed
    assert not hasattr(mp4_mod, "_build_pcm_stsd_entry")
    wav_src = tmp_path / "tone.wav"
    tone_l = [0.25 if (i % 4 < 2) else -0.25 for i in range(2400)]
    tone_r = [-0.15 if (i % 4 < 2) else 0.15 for i in range(2400)]
    mp4_mod.write_wav_pcm(wav_src, [tone_l, tone_r], 48000)
    pcm_mp4 = tmp_path / "pcm_rejected.mp4"
    with pytest.raises(RuntimeError, match="dsp.encode_mp3"):
        with mp4_mod.Mp4Writer(pcm_mp4, width=320, height=176, fps=24.0, audio_wav_path=wav_src) as writer:
            for i in range(4):
                writer.write_h264_sample([bytes([0x65 if i == 0 else 0x41, i, 9])], is_idr=(i == 0), sps=sps, pps=pps)


def test_pad_audio_to_duration_mono_resample_and_mp4_extract(video_mods, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import wave as _wave

    mp4_mod = video_mods.mp4
    med = video_mods.media

    # 1. Mono 24 kHz 0.25s WAV -> resampled to 48 kHz stereo and zero-padded to 1.0 + 0.25 = 1.25s (60000 frames)
    mono_src = tmp_path / "mono24.wav"
    mono_samples = [0.4 for _ in range(6000)]  # 0.25s @ 24 kHz
    mp4_mod.write_wav_pcm(mono_src, [mono_samples], 24000)

    padded_out = med.pad_audio_to_duration(mono_src, tmp_path / "padded.wav", target_sec=1.0)
    assert padded_out.exists()
    with _wave.open(str(padded_out), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 48000
        assert wf.getnframes() == 60000
    dec_cf, dec_sr = mp4_mod.decode_audio_raw(padded_out)
    assert dec_sr == 48000 and len(dec_cf) == 2 and len(dec_cf[0]) == 60000
    assert abs(dec_cf[0][100] - 0.4) < 0.02 and abs(dec_cf[1][100] - 0.4) < 0.02
    assert abs(dec_cf[0][-1]) < 1e-4  # zero-padded tail

    # 2. Extract & pad compliant mp4a (0x6B) audio directly from an MP4 file (render.py edit path)
    sps, pps = _sample_sps_pps()
    mp3_bytes = _make_synthetic_mp3_stream(12)
    src_mp4 = tmp_path / "src_with_audio.mp4"
    with mp4_mod.Mp4Writer(src_mp4, width=320, height=176, fps=24.0, audio_mp3_bytes=mp3_bytes) as writer:
        for i in range(6):
            writer.write_h264_sample([bytes([0x65 if i == 0 else 0x41, i, 5])], is_idr=(i == 0), sps=sps, pps=pps)

    fake_ma = types.SimpleNamespace(
        SampleFormat=types.SimpleNamespace(FLOAT32="f32"),
        decode=lambda _raw, output_format=None: types.SimpleNamespace(
            sample_rate=24000,
            nchannels=1,
            samples=list(mono_samples),
        ),
    )
    monkeypatch.setattr(mp4_mod, "_try_import_miniaudio", lambda: fake_ma)
    extracted = med.pad_audio_to_duration(src_mp4, tmp_path / "from_mp4.wav", target_sec=0.5)
    with _wave.open(str(extracted), "rb") as wf:
        assert wf.getnchannels() == 2 and wf.getframerate() == 48000 and wf.getnframes() == 36000


def test_prepare_mask_video_prepare_source_video_and_upscale_video(
    video_mods, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mp4_mod = video_mods.mp4
    med = video_mods.media
    up_mod = video_mods.upscale
    sps, pps = _sample_sps_pps()

    # Fake OpenH264Encoder so prepare_mask_video / prepare_source_video / Upscaler run deterministically even without native .so
    class _FakeEncoder:
        def __init__(self, width: int, height: int, fps: float, **_kw: Any) -> None:
            self.width = width
            self.height = height
            self.fps = fps
            self.sps = sps
            self.pps = pps
            self.encoded_frames = 0

        def encode_i420(self, yuv_frame: Any, timestamp_ms: int = 0) -> tuple[list[bytes], bool]:
            assert len(bytes(yuv_frame)) == self.width * self.height * 3 // 2
            is_idr = self.encoded_frames == 0
            self.encoded_frames += 1
            return [bytes([0x65 if is_idr else 0x41, self.encoded_frames & 0xFF, 0x33])], is_idr

        def close(self) -> None:
            pass

    monkeypatch.setattr(mp4_mod, "OpenH264Encoder", _FakeEncoder)

    # Minimal PIL image double for prepare_mask_video & prepare_source_video
    class _FakePilImage:
        def __init__(self, mode: str, size: tuple[int, int], fill: int = 200) -> None:
            self.mode = mode
            self.size = size
            self._fill = fill

        def __enter__(self) -> "_FakePilImage":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def convert(self, mode: str) -> "_FakePilImage":
            return _FakePilImage(mode, self.size, self._fill)

        def resize(self, size: tuple[int, int], _resample: Any = None) -> "_FakePilImage":
            return _FakePilImage(self.mode, size, self._fill)

        def crop(self, box: tuple[int, int, int, int]) -> "_FakePilImage":
            return _FakePilImage(self.mode, (box[2] - box[0], box[3] - box[1]), self._fill)

        def tobytes(self) -> bytes:
            bpp = 1 if self.mode == "L" else 3
            return bytes([self._fill]) * (self.size[0] * self.size[1] * bpp)

    monkeypatch.setattr(med.Image, "open", lambda _p: _FakePilImage("RGB", (64, 64), 220))
    monkeypatch.setattr(med.Image, "frombytes", lambda mode, size, _raw: _FakePilImage(mode, size, 140))

    # 1. prepare_mask_video from still PNG image
    mask_png = tmp_path / "mask.png"
    mask_png.write_bytes(b"fake-png")
    mask_mp4 = med.prepare_mask_video(mask_png, tmp_path / "mask.mp4", width=64, height=48, num_frames=9, fps=24.0)
    m_meta = mp4_mod.probe_video(mask_mp4)
    assert m_meta == {
        "width": 64,
        "height": 48,
        "fps": 24.0,
        "num_frames": 9,
        "duration": pytest.approx(9 / 24.0),
        "has_audio": False,
    }

    # 2. prepare_source_video from MP4 with MP3-in-MP4 (0x6B) audio -> resized/cropped MP4 preserving 0x6B audio
    mp3_bytes = _make_synthetic_mp3_stream(12, include_info_header=True)
    raw_src = tmp_path / "raw_src.mp4"
    with mp4_mod.Mp4Writer(raw_src, width=80, height=60, fps=24.0, audio_mp3_bytes=mp3_bytes) as writer:
        for i in range(6):
            writer.write_h264_sample([bytes([0x65 if i == 0 else 0x41, i, 1])], is_idr=(i == 0), sps=sps, pps=pps)

    monkeypatch.setattr(
        mp4_mod,
        "decode_video_frames",
        lambda _p, device=None, **_kw: iter([[bytes([120]) * (80 * 60 * 3) for _ in range(6)]]),
    )
    norm_mp4 = med.prepare_source_video(raw_src, tmp_path / "norm.mp4", width=64, height=48, num_frames=8, fps=24.0)
    n_meta = mp4_mod.probe_video(norm_mp4)
    assert n_meta["width"] == 64 and n_meta["height"] == 48 and n_meta["num_frames"] == 8 and n_meta["has_audio"] is True
    assert mp4_mod.parse_mp4(norm_mp4).audio.object_type_indication == 0x6B

    # 3. Upscaler.upscale_video streams through mp4.Mp4Writer with bitstream-copied 0x6B audio and zero subprocesses
    class _FakeBatchTensor:
        def __init__(self, n: int, h: int, w: int) -> None:
            self.shape = (n, h, w, 3)
            self.ndim = 4

        def __getitem__(self, sl: slice) -> "_FakeBatchTensor":
            indices = range(*sl.indices(self.shape[0]))
            return _FakeBatchTensor(len(indices), self.shape[1], self.shape[2])

        def permute(self, *_a: Any) -> "_FakeBatchTensor":
            return self

        def to(self, *_a: Any, **_kw: Any) -> "_FakeBatchTensor":
            return self

        def __truediv__(self, _v: float) -> "_FakeBatchTensor":
            return self

        def clamp(self, *_a: Any) -> "_FakeBatchTensor":
            return self

        def clamp_(self, *_a: Any) -> "_FakeBatchTensor":
            return self

        def float(self) -> "_FakeBatchTensor":
            return self

        def __mul__(self, _v: float) -> "_FakeBatchTensor":
            return self

        def __rmul__(self, _v: float) -> "_FakeBatchTensor":
            return self

        def __add__(self, _o: Any) -> "_FakeBatchTensor":
            return self

        def cpu(self) -> "_FakeBatchTensor":
            return self

        def contiguous(self) -> "_FakeBatchTensor":
            return self

        def numpy(self) -> Any:
            n, h, w, _ = self.shape
            return types.SimpleNamespace(tobytes=lambda: bytes(n * h * w * 3 // 2))

    upscaler = up_mod.Upscaler(up_mod.torch.device("cpu"))
    monkeypatch.setattr(upscaler, "_ensure_model", lambda: (lambda x: x))
    monkeypatch.setattr(
        up_mod.F,
        "interpolate",
        lambda x, size=None, **_kw: _FakeBatchTensor(x.shape[0], size[0], size[1]),
        raising=False,
    )
    monkeypatch.setattr(up_mod, "yuv420p_bt709_converter_", lambda x: x)
    monkeypatch.setattr(
        mp4_mod,
        "decode_video_frames",
        lambda _p, device=None, **_kw: iter([_FakeBatchTensor(5, 32, 48)]),
    )
    up_out = tmp_path / "upscaled.mp4"
    count = upscaler.upscale_video(
        src_path=raw_src,
        out_path=up_out,
        target_width=96,
        target_height=64,
        fps=24.0,
        check_cancelled=lambda: None,
    )
    assert count == 5
    u_info = mp4_mod.parse_mp4(up_out)
    assert u_info.is_faststart is True
    assert mp4_mod.probe_video(up_out)["width"] == 96 and mp4_mod.probe_video(up_out)["height"] == 64
    assert mp4_mod.probe_video(up_out)["num_frames"] == 5 and mp4_mod.probe_video(up_out)["has_audio"] is True
    assert u_info.audio is not None and u_info.audio.object_type_indication == 0x6B

    # 4. media.encode_segments streams segments into mp4.Mp4Writer with audio & returns collected carry frames
    class _FakeSegVideo(_FakeBatchTensor):
        dtype = "uint8"

        def detach(self) -> "_FakeSegVideo":
            return self

        def movedim(self, *_a: Any) -> "_FakeSegVideo":
            return self

        def div_(self, _v: float) -> "_FakeSegVideo":
            return self

    monkeypatch.setattr(med, "yuv420p_bt709_converter_", lambda x: x)
    monkeypatch.setattr(med.torch, "cat", lambda xs, dim=0: xs[0], raising=False)
    monkeypatch.setattr(mp4_mod, "encode_pcm_to_mp3", lambda _wf, _sr, kbps=192: mp3_bytes)
    seg_out = tmp_path / "encoded_seg.mp4"
    seg = types.SimpleNamespace(video=_FakeSegVideo(4, 48, 64), audio=None)
    fake_source_audio = types.SimpleNamespace(waveform=[[0.1] * 2400, [0.1] * 2400], sampling_rate=24000)
    carry = med.encode_segments(
        iter([seg]),
        fps=24.0,
        out_path=seg_out,
        source_audio=fake_source_audio,
        collect_carry_frames=True,
    )
    assert carry is not None and carry.shape == (4, 48, 64, 3)
    s_info = mp4_mod.parse_mp4(seg_out)
    assert s_info.is_faststart is True
    assert s_info.audio is not None and s_info.audio.codec == "mp4a" and s_info.audio.object_type_indication == 0x6B
    assert mp4_mod.probe_video(seg_out)["num_frames"] == 4 and mp4_mod.probe_video(seg_out)["has_audio"] is True


def test_sanitize_ltx_package_strips_pyav_cleanly(video_mods, tmp_path: Path):
    mp4_mod = video_mods.mp4
    pkg = tmp_path / "ltx_pipelines" / "utils" / "io_sub"
    pkg.mkdir(parents=True)
    for name in ("decode.py", "audio_stream.py", "video_stream.py", "writer.py"):
        (pkg / name).write_text("from __future__ import annotations\nimport av\nX = 1\n", encoding="utf-8")
    patched = mp4_mod.sanitize_ltx_package([tmp_path / "ltx_pipelines"])
    assert patched == {"audio_stream.py": 1, "decode.py": 1, "video_stream.py": 1, "writer.py": 1}
    for name in ("decode.py", "audio_stream.py", "video_stream.py", "writer.py"):
        src = (pkg / name).read_text(encoding="utf-8")
        assert not mp4_mod._imports_pyav(src)
    assert "import mp4 as _mp4" in (pkg / "decode.py").read_text(encoding="utf-8")


def test_real_openh264_encode_decode_roundtrip_if_available(video_mods, tmp_path: Path):
    mp4_mod = video_mods.mp4
    try:
        ver = mp4_mod.openh264_version()
    except RuntimeError:
        pytest.skip("Official Cisco libopenh264 shared library not installed in local test env")

    assert ver[0] == 2 and ver[1] >= 4
    w, h, fps, n_frames = 160, 96, 24.0, 6
    out = tmp_path / "live_oh264.mp4"
    mp3_bytes = _make_synthetic_mp3_stream(12, include_info_header=True)
    expected_rgb: list[bytes] = []
    with mp4_mod.Mp4Writer(out, width=w, height=h, fps=fps, qp=19, audio_mp3_bytes=mp3_bytes) as writer:
        for i in range(n_frames):
            r, g, b = 40 + i * 32, 200 - i * 24, 128
            rgb = bytes([r, g, b]) * (w * h)
            expected_rgb.append(rgb)
            writer.write_rgb(rgb)

    info = mp4_mod.parse_mp4(out)
    assert info.is_faststart is True
    assert info.audio is not None and info.audio.object_type_indication == 0x6B
    meta = mp4_mod.probe_video(out)
    assert meta["width"] == w and meta["height"] == h and meta["num_frames"] == n_frames and meta["has_audio"] is True

    decoded_frames: list[bytes] = []
    for chunk in mp4_mod.decode_video_frames(out, device=None, chunk_size=3):
        if isinstance(chunk, list):
            decoded_frames.extend(chunk)
        else:
            for k in range(int(chunk.shape[0])):
                decoded_frames.append(chunk[k].tobytes())
    assert len(decoded_frames) == n_frames
    for idx, (exp, got) in enumerate(zip(expected_rgb, decoded_frames, strict=True)):
        mid = (h // 2 * w + w // 2) * 3
        diff = sum(abs(exp[mid + c] - got[mid + c]) for c in range(3)) / 3.0
        assert diff < 8.0, f"Frame {idx} center RGB drifted too far: exp={list(exp[mid:mid+3])} got={list(got[mid:mid+3])}"


def test_video_endpoints_enforce_401_auth_strictly_before_422_validation(video_mods, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(video_mods.config, "API_KEY", "test-video-secret-key")
    client = TestClient(video_mods.server.app)
    for method, path in (
        ("POST", "/encode"),
        ("POST", "/demand"),
        ("POST", "/cancel"),
        ("POST", "/generate"),
        ("POST", "/generate-stanza"),
        ("POST", "/edit"),
        ("POST", "/upscale"),
        ("POST", "/image"),
        ("POST", "/sketch-batch"),
        ("POST", "/warm"),
        ("GET", "/negative-embed"),
    ):
        res = client.request(method, path, json={"invalid": True} if method == "POST" else None)
        assert res.status_code == 401, f"{method} {path} returned {res.status_code} instead of 401 before 422 validation"
        wrong = client.request(
            method,
            path,
            headers={"Authorization": "Bearer wrong"},
            json={"invalid": True} if method == "POST" else None,
        )
        assert wrong.status_code == 401, f"{method} {path} with wrong token returned {wrong.status_code}"

    # Authenticated malformed body still produces Pydantic 422 (proving validation runs strictly AFTER Depends auth)
    auth_bad = client.post(
        "/encode",
        headers={"Authorization": "Bearer test-video-secret-key"},
        json={"invalid": True},
    )
    assert auth_bad.status_code == 422


# ---------------------------------------------------------------------------
# 8. Multi-Aspect LTX-2.5 Dimensions, Aspect-Preserving Upscaler, IC-LoRAs & FLUX PNG
# ---------------------------------------------------------------------------


def test_multi_aspect_dimensions_warmup_aspects_and_ic_loras(video_mods):
    cfg = video_mods.config
    sc = video_mods.schemas

    # Omitted aspect/width/height MUST resolve to exact existing 16:9 TIER_DIMENSIONS
    assert cfg.resolve_dimensions("draft") == (1024, 576)
    assert cfg.resolve_dimensions("standard") == (1280, 704)
    assert cfg.resolve_dimensions("hd") == (1920, 1088)
    assert cfg.resolve_dimensions("cinema") == (1920, 1088)

    # All 4 aspect presets resolve cleanly and are multiples of 64
    assert cfg.resolve_dimensions("draft", aspect="9:16") == (576, 1024)
    assert cfg.resolve_dimensions("standard", aspect="9:16") == (704, 1280)
    assert cfg.resolve_dimensions("hd", aspect="9:16") == (1088, 1920)
    assert cfg.resolve_dimensions("draft", aspect="1:1") == (768, 768)
    assert cfg.resolve_dimensions("standard", aspect="1:1") == (896, 896)
    assert cfg.resolve_dimensions("hd", aspect="1:1") == (1024, 1024)
    assert cfg.resolve_dimensions("draft", aspect="4:5") == (640, 832)
    assert cfg.resolve_dimensions("standard", aspect="4:5") == (768, 960)
    assert cfg.resolve_dimensions("hd", aspect="4:5") == (896, 1152)

    for aspect_map in cfg.ASPECT_DIMENSIONS.values():
        for w, h in aspect_map.values():
            assert w % 64 == 0 and h % 64 == 0

    # Explicit width/height validation: multiple-of-64, paired, and within CUDAGRAPH_MAX_VIDEO_TOKENS
    assert cfg.resolve_dimensions("standard", width=704, height=1280, num_frames=121) == (704, 1280)
    with pytest.raises(ValueError, match="both be specified"):
        cfg.resolve_dimensions("standard", width=704)
    with pytest.raises(ValueError, match="multiples of 64"):
        cfg.resolve_dimensions("standard", width=720, height=1280)
    with pytest.raises(ValueError, match="CUDAGRAPH_MAX_VIDEO_TOKENS"):
        cfg.resolve_dimensions("hd", width=2560, height=1408, num_frames=121)

    # Schemas accept aspect & explicit dims and reject invalid values
    g_vert = sc.GenerateRequest(prompt="vertical studio jam", tier="standard", aspect="9:16", num_frames=121)
    assert g_vert.aspect == "9:16"
    g_custom = sc.GenerateRequest(prompt="square loop", width=896, height=896, num_frames=81)
    assert (g_custom.width, g_custom.height) == (896, 896)
    with pytest.raises(pydantic.ValidationError):
        sc.GenerateRequest(prompt="bad aspect", aspect="21:9")
    with pytest.raises(pydantic.ValidationError):
        sc.GenerateRequest(prompt="not mult 64", width=1000, height=1024)
    with pytest.raises(pydantic.ValidationError):
        sc.GenerateRequest(prompt="too many tokens", width=2560, height=1408, num_frames=121)
    with pytest.raises(pydantic.ValidationError):
        sc.StanzaRequest(
            width=720,
            height=1280,
            shots=[sc.StanzaShotSpec(shot_id="s1", prompt="hi", num_frames=81)],
        )
    with pytest.raises(pydantic.ValidationError):
        sc.EditRequest(
            edit_kind="layout",
            video_url="https://cdn.example.com/clay.mp4",
            prompt="render",
            width=704,
        )

    # LTX_WARMUP_ASPECTS defaults to 16:9 and parses multi-aspect cleanly
    assert cfg.parse_warmup_aspects() == ("16:9",)
    assert cfg.parse_warmup_aspects("16:9, 9:16, bad, 9:16, 1:1") == ("16:9", "9:16", "1:1")
    assert cfg.parse_warmup_aspects("invalid") == ("16:9",)

    # IC-LoRAs registered cleanly without altering existing keys
    for key in ("distilled", "msr", "refine", "clean_plate", "day_to_night", "layout", "alpha", "ingredients"):
        assert key in cfg.LORA_RELS and key in cfg.LORAS
    assert cfg.LORA_RELS["layout"] == "loras/ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors"
    assert cfg.LORA_RELS["alpha"] == "loras/ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors"
    assert cfg.LORA_RELS["ingredients"] == "loras/ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors"
    for kind in ("layout", "alpha", "ingredients"):
        ed = sc.EditRequest(edit_kind=kind, video_url="https://cdn.example.com/in.mp4", prompt="test", aspect="9:16")
        assert ed.edit_kind == kind and ed.aspect == "9:16"


def test_upscaler_preserves_aspect_ratio_across_1080p_and_4k(video_mods):
    up = video_mods.upscale

    # 16:9 inputs MUST still produce exact 1920x1080 and 3840x2160
    for src_w, src_h in ((1280, 720), (1920, 1080), (1024, 576)):
        assert up.resolve_target_dimensions(src_w, src_h, "1080p") == (1920, 1080)
        assert up.resolve_target_dimensions(src_w, src_h, "4k") == (3840, 2160)

    # 9:16 vertical inputs preserve portrait orientation with long_edge on height
    assert up.resolve_target_dimensions(576, 1024, "1080p") == (1080, 1920)
    assert up.resolve_target_dimensions(576, 1024, "4k") == (2160, 3840)
    assert up.resolve_target_dimensions(704, 1280, "1080p") == (1056, 1920)
    assert up.resolve_target_dimensions(704, 1280, "4k") == (2112, 3840)

    # 1:1 square and 4:5 portrait preserve exact aspect ratio and even dimensions
    assert up.resolve_target_dimensions(896, 896, "1080p") == (1920, 1920)
    assert up.resolve_target_dimensions(896, 896, "4k") == (3840, 3840)
    assert up.resolve_target_dimensions(768, 960, "1080p") == (1536, 1920)
    assert up.resolve_target_dimensions(768, 960, "4k") == (3072, 3840)

    for src_w, src_h in ((640, 832), (896, 1152), (1280, 704)):
        for target in ("1080p", "4k"):
            w, h = up.resolve_target_dimensions(src_w, src_h, target)
            assert w % 2 == 0 and h % 2 == 0
            assert max(w, h) == (3840 if target == "4k" else 1920)

    with pytest.raises(ValueError, match="Invalid source video dimensions"):
        up.resolve_target_dimensions(0, 720, "1080p")


def test_flux_png_format_and_multi_aspect_route_dispatch(video_mods, monkeypatch: pytest.MonkeyPatch):
    s = video_mods.server
    cfg = video_mods.config
    fl = video_mods.fleet
    en = video_mods.engine
    im = video_mods.images
    f = video_mods.flux
    client = TestClient(s.app)
    auth = {"Authorization": "Bearer test-secret-key"}

    # encode_pil_image dispatches PNG vs JPEG cleanly
    saved_calls: list[tuple[str, dict[str, Any]]] = []

    class _DummyPil:
        def save(self, buf: Any, **kwargs: Any) -> None:
            saved_calls.append((kwargs["format"], kwargs))
            buf.write(b"\x89PNG\r\n\x1a\n" if kwargs["format"] == "PNG" else b"\xff\xd8\xff\xe0")

    png_out = f.encode_pil_image(_DummyPil(), format="png")
    jpg_out = f.encode_pil_image(_DummyPil(), format="jpeg")
    assert png_out.startswith(b"\x89PNG")
    assert jpg_out.startswith(b"\xff\xd8\xff")
    assert saved_calls[0][0] == "PNG"
    assert saved_calls[1][0] == "JPEG"
    with pytest.raises(ValueError, match="format must be"):
        f.encode_pil_image(_DummyPil(), format="webp")  # type: ignore[arg-type]

    # Local Klein /image & /sketch-batch with format="png" vs default "jpeg"
    monkeypatch.setattr(cfg, "KLEIN_ENABLED", True)
    seen_formats: list[str] = []

    def _fake_gen_img(*, prompt: str, format: str = "jpeg", **_kw: Any):
        seen_formats.append(format)
        raw = b"\x89PNG\r\n\x1a\npayload" if format == "png" else b"\xff\xd8\xffpayload"
        return (raw, 321, 1024, 1024, 150)

    monkeypatch.setattr(en.engine, "generate_image", _fake_gen_img)

    r_png = client.post(
        "/image",
        json={"prompt": "crisp UI plate", "width": 1024, "height": 1024, "format": "png"},
        headers=auth,
    )
    assert r_png.status_code == 200
    assert r_png.headers["content-type"] == "image/png"
    assert r_png.content.startswith(b"\x89PNG")

    r_jpg = client.post(
        "/image",
        json={"prompt": "film still", "width": 1024, "height": 1024},
        headers=auth,
    )
    assert r_jpg.status_code == 200
    assert r_jpg.headers["content-type"] == "image/jpeg"
    assert r_jpg.content.startswith(b"\xff\xd8\xff")

    sb = client.post(
        "/sketch-batch",
        json={
            "shared_refs": {},
            "items": [
                {"id": "j1", "prompt": "photo"},
                {"id": "p1", "prompt": "vector ui", "format": "png"},
            ],
        },
        headers=auth,
    )
    assert sb.status_code == 200
    rows = [json.loads(line) for line in sb.text.strip().splitlines()]
    assert rows[0] == {
        "id": "j1",
        "ok": True,
        "jpeg_b64": base64.b64encode(b"\xff\xd8\xffpayload").decode("ascii"),
        "seed": 321,
        "infer_ms": 150,
    }
    assert rows[1] == {
        "id": "p1",
        "ok": True,
        "png_b64": base64.b64encode(b"\x89PNG\r\n\x1a\npayload").decode("ascii"),
        "format": "png",
        "seed": 321,
        "infer_ms": 150,
    }
    assert seen_formats == ["png", "jpeg", "jpeg", "png"]

    # Local /generate resolves aspect="9:16" into job_spec width/height & X-Resolution header
    monkeypatch.setattr(cfg, "KLEIN_ENABLED", False)
    monkeypatch.setattr(fl.fleet_dispatcher, "acquire", lambda **_kw: ("anchor", None))
    monkeypatch.setattr(fl.fleet_dispatcher, "release", lambda *_a, **_kw: None)
    en.engine.base_loaded = True
    en.engine.neg_embeds_b64 = "neg-emb"
    monkeypatch.setattr(en.engine, "ensure_job_weights", lambda **_kw: None)
    monkeypatch.setattr(en.engine, "encode_prompts", lambda prompts: [f"emb-{p}" for p in prompts])

    recorded_jobs: list[dict[str, Any]] = []

    def _fake_stream(*, kind: str, job: dict[str, Any], **_kw: Any):
        recorded_jobs.append({"kind": kind, **job})
        sh = job["shots"][0]
        Path(sh["out_path"]).write_bytes(b"vertical-mp4")
        yield {"type": "shot", "shot_id": sh["shot_id"], "render_ms": 200}

    monkeypatch.setattr(en.engine, "run_stream_job", _fake_stream)
    g_resp = client.post(
        "/generate",
        json={"prompt": "vertical reel", "tier": "standard", "aspect": "9:16", "num_frames": 81, "seed": 11},
        headers=auth,
    )
    assert g_resp.status_code == 200
    assert g_resp.headers["x-resolution"] == "704x1280"
    assert recorded_jobs[0]["width"] == 704 and recorded_jobs[0]["height"] == 1280

    # Proxy /image forwards format="png" and preserves image/png content-type
    monkeypatch.setattr(fl.fleet_dispatcher, "acquire_klein_burst", lambda **_kw: "10.0.2.8")
    monkeypatch.setattr(fl.fleet_dispatcher, "release_klein_burst", lambda _ip: None)
    proxied_payloads: list[dict[str, Any]] = []

    class _FakePngClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a: Any):
            return False

        def post(self, _url: str, json: dict[str, Any], headers: dict[str, str]):
            proxied_payloads.append(json)
            return httpx.Response(
                200,
                content=b"\x89PNG\r\n\x1a\nburst",
                headers={"content-type": "image/png", "x-seed": "55", "x-infer-ms": "210", "x-width": "1024", "x-height": "1024"},
            )

    monkeypatch.setattr(im.httpx, "Client", _FakePngClient)
    p_resp = client.post(
        "/image",
        json={"prompt": "brand badge", "width": 1024, "height": 1024, "format": "png"},
        headers=auth,
    )
    assert p_resp.status_code == 200
    assert p_resp.headers["content-type"] == "image/png"
    assert proxied_payloads[0]["format"] == "png"


def test_warmup_context_shapes_and_cudagraph_shape_parser(video_mods):
    cfg = video_mods.config
    runner_src = (VIDEO_DIR / "runner.py").read_text(encoding="utf-8")

    # Regression guard: LTX-2.5 Gemma4 connector shapes MUST be (1, 1024, 4096) / (1, 1024, 2048),
    # never the legacy LTX-2.0 3840 dimension that invalidated startup compilation + Mega-Cache.
    assert "(1, 1024, 3840)" not in runner_src
    assert "(1, 1024, 4096)" in runner_src
    assert "(1, 1024, 2048)" in runner_src
    assert "AudioLatentShape.from_duration(batch=1, duration=wf / fps).frames" in runner_src
    assert "AudioLatentShape.from_duration(batch=1, duration=dit_wf / fps).frames + 1" not in runner_src

    assert cfg.parse_cudagraph_warmup_shapes("137:1, 129:2, 113:2, 137:1, bad") == (
        (137, 1),
        (129, 2),
        (113, 2),
    )
    assert cfg.parse_cudagraph_warmup_shapes("") == ()
    assert cfg.CUDAGRAPH_PRECAPTURE_MIN_FREE_BYTES >= 53_000_000_000


def test_klein_first_unblocked_from_init_lock_two_tier_discovery_and_burst_first_routing(
    video_mods, monkeypatch: pytest.MonkeyPatch
):
    cfg = video_mods.config
    en = video_mods.engine
    fl = video_mods.fleet
    rd = video_mods.render

    # 1. generate_image() MUST NOT block on init_lock / LTX warmup once klein_ready is True
    monkeypatch.setattr(cfg, "KLEIN_ENABLED", True)

    class _FakeKlein:
        def generate(self, **kw: Any):
            return (b"\xff\xd8\xffklein-fast", 42, kw["width"], kw["height"])

    worker = en.Engine()
    worker.base_loaded = False
    worker.klein = _FakeKlein()
    worker.klein_ready = True
    # Simulate LTX startup warmup holding init_lock on the background preload thread
    assert worker.init_lock.acquire(blocking=False)
    try:
        raw, seed, w, h, infer_ms = worker.generate_image(
            prompt="cinematic still",
            width=1360,
            height=768,
            refs=(),
            bboxes=None,
            seed=42,
        )
        assert raw == b"\xff\xd8\xffklein-fast"
        assert (seed, w, h) == (42, 1360, 768)
        assert infer_ms >= 0

        # Before klein_ready flips True, generate_image fails fast with 503 instead of deadlocking
        worker.klein_ready = False
        with pytest.raises(HTTPException) as exc:
            worker.generate_image(
                prompt="too early",
                width=1360,
                height=768,
                refs=(),
                bboxes=None,
                seed=42,
            )
        assert exc.value.status_code == 503
    finally:
        worker.init_lock.release()

    # 2. Two-tier Klein burst discovery resolves KLEIN_BURST_HEADLESS_HOST and excludes draining pods
    monkeypatch.setattr(cfg, "BURST_HEADLESS_HOST", "video-burst-headless.video.svc.cluster.local")
    monkeypatch.setattr(cfg, "KLEIN_BURST_HEADLESS_HOST", "video-burst-klein-headless.video.svc.cluster.local")
    disp = fl.FleetDispatcher()

    def _fake_getaddrinfo(host: str, *_args: Any, **_kw: Any):
        if host == "video-burst-klein-headless.video.svc.cluster.local":
            return [
                (0, 0, 0, "", ("10.0.5.1", 8080)),
                (0, 0, 0, "", ("10.0.5.2", 8080)),
                (0, 0, 0, "", ("10.0.5.3", 8080)),
            ]
        return [(0, 0, 0, "", ("10.0.5.1", 8080))]

    class _FakeProbeClient:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a: Any):
            return False

        def get(self, url: str):
            if "10.0.5.1" in url:
                return httpx.Response(200, json={"klein_ready": True, "draining": False})
            if "10.0.5.2" in url:
                return httpx.Response(200, json={"klein_ready": True, "draining": True})
            return httpx.Response(200, json={"klein_ready": False, "draining": False})

    monkeypatch.setattr(fl.socket, "getaddrinfo", _fake_getaddrinfo)
    monkeypatch.setattr(fl.httpx, "Client", _FakeProbeClient)

    assert disp.discover_burst_ips(max_age=0) == ["10.0.5.1"]
    assert disp.discover_klein_burst_ips(force=True) == ["10.0.5.1"]
    assert disp.cached_klein_burst_ready() == 1

    # Cancel fan-out must reach Klein-only pods listed in video-burst-klein-headless before LTX /ready=200
    cancel_urls: list[str] = []
    cancel_done = threading.Event()

    class _FakeCancelClient:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a: Any):
            return False

        def post(self, url: str, **_kw: Any):
            cancel_urls.append(url)
            if len(cancel_urls) >= 3:
                cancel_done.set()
            return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(fl, "fleet_dispatcher", disp)
    monkeypatch.setattr(fl.httpx, "Client", _FakeCancelClient)
    fl.fanout_burst_cancel({"job_id": "sketch-cancel-1"}, "Bearer test-secret-key")
    assert cancel_done.wait(timeout=3.0)
    assert sorted(cancel_urls) == [
        "http://10.0.5.1:8080/cancel",
        "http://10.0.5.2:8080/cancel",
        "http://10.0.5.3:8080/cancel",
    ]

    # 3. Single-shot /generate & /edit MUST route burst-first (prefer_burst=True)
    render_src = (VIDEO_DIR / "render.py").read_text(encoding="utf-8")
    assert "prefer_burst=False" not in render_src
    assert render_src.count("prefer_burst=True") >= 4

    # 4. k8s/video.yaml keeps MIN_BURST_REPLICAS=1 (1C), cooldown=420, two-tier Klein headless service, balanced 3-zone spread
    yaml_src = (VIDEO_DIR.parent / "k8s" / "video.yaml").read_text(encoding="utf-8")
    assert "video-burst-klein-headless" in yaml_src
    assert "publishNotReadyAddresses: true" in yaml_src
    assert 'value: "420"' in yaml_src
    assert 'name: MIN_BURST_REPLICAS\n              value: "1"' in yaml_src
    assert "us-central1-c" not in yaml_src


def test_binary_embed_pull_stanza_forward_and_zero_neg_redecode(video_mods, monkeypatch: pytest.MonkeyPatch):
    s = video_mods.server
    cfg = video_mods.config
    fl = video_mods.fleet
    en = video_mods.engine
    rd = video_mods.render
    client = TestClient(s.app)
    auth = {"Authorization": "Bearer test-secret-key"}

    raw_zbytes = b"\x78\x01binary-embed-safetensors-payload"
    eid1 = en.embed_cache.key_for_prompt("opening skyline")
    eid2 = en.embed_cache.key_for_prompt("chorus rooftop")
    en.embed_cache.put_bytes([(eid1, raw_zbytes), (eid2, b"\x78\x01second-embed")])

    # 1. GET /embed/{eid} requires auth, returns raw application/octet-stream, 404 on unknown id
    assert client.get(f"/embed/{eid1}").status_code == 401
    ok_resp = client.get(f"/embed/{eid1}", headers=auth)
    assert ok_resp.status_code == 200
    assert ok_resp.headers["content-type"].startswith("application/octet-stream")
    assert ok_resp.content == raw_zbytes
    assert client.get("/embed/emb-doesnotexist0000", headers=auth).status_code == 404

    # 2. Anchor -> Burst /generate-stanza forwards ONLY 20-byte prompt_embed_id (never 12.9 MiB b64 or neg_prompt_embeds_b64)
    en.engine.neg_embeds_b64 = "giant-13mb-neg-embed"
    monkeypatch.setattr(fl.fleet_dispatcher, "acquire", lambda **_kw: ("burst", "10.0.4.9"))
    monkeypatch.setattr(fl.fleet_dispatcher, "release", lambda *_a, **_kw: None)
    forwarded: list[dict[str, Any]] = []

    class _FakeStreamResp:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_a: Any):
            return False

        def iter_bytes(self):
            yield (json.dumps({"type": "done", "count": 2}) + "\n").encode("utf-8")

    class _FakeStanzaClient:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a: Any):
            return False

        def stream(self, _method: str, _url: str, json: dict[str, Any], headers: dict[str, str]):
            forwarded.append(json)
            return _FakeStreamResp()

    monkeypatch.setattr(rd.httpx, "Client", _FakeStanzaClient)
    st_resp = client.post(
        "/generate-stanza",
        json={
            "job_id": "song-x:st-1",
            "tier": "standard",
            "fps": 24.0,
            "shots": [
                {"shot_id": "s1", "prompt": "opening skyline", "prompt_embed_id": eid1, "num_frames": 81},
                {"shot_id": "s2", "prompt": "chorus rooftop", "prompt_embed_id": eid2, "num_frames": 81},
            ],
        },
        headers=auth,
    )
    assert st_resp.status_code == 200
    assert len(forwarded) == 1
    fwd = forwarded[0]
    assert fwd.get("neg_prompt_embeds_b64") is None
    assert [sh["prompt_embed_id"] for sh in fwd["shots"]] == [eid1, eid2]
    assert all(sh["prompt_embeds_b64"] is None for sh in fwd["shots"])

    # 3. Burst fetch_anchor_embed_bytes pulls raw binary over VPC once and caches locally
    en.embed_cache._items.clear()
    monkeypatch.setattr(cfg, "WORKER_ROLE", "render")
    monkeypatch.setattr(cfg, "ANCHOR_INTERNAL_URL", "http://video-anchor-internal:8080")
    pull_urls: list[str] = []

    def _fake_httpx_get(url: str, headers: dict[str, str], timeout: float):
        pull_urls.append(url)
        return httpx.Response(200, content=raw_zbytes)

    monkeypatch.setattr(en.httpx, "get", _fake_httpx_get)
    got1 = en.ensure_prompt_embed_bytes(None, eid1, "opening skyline")
    got2 = en.ensure_prompt_embed_bytes(None, eid1, "opening skyline")
    assert got1 == raw_zbytes and got2 == raw_zbytes
    assert pull_urls == [f"http://video-anchor-internal:8080/embed/{eid1}"]


def test_sketch_batch_anchor_burst_exits_immediately_without_sleep_tail(video_mods, monkeypatch):
    import time as _time

    cfg = video_mods.config
    en = video_mods.engine
    fl = video_mods.fleet
    im = video_mods.images
    sv = video_mods.server

    monkeypatch.setattr(cfg, "API_KEY", "test-secret")
    monkeypatch.setattr(cfg, "WORKER_ROLE", "all")
    monkeypatch.setattr(cfg, "KLEIN_ENABLED", False)
    monkeypatch.setattr(cfg, "BURST_HEADLESS_HOST", "video-burst-headless")
    monkeypatch.setattr(fl.fleet_dispatcher, "discover_klein_burst_ips", lambda: ["10.0.2.9"])
    monkeypatch.setattr(fl.burst_scaler, "trigger", lambda *_a, **_kw: None)

    class _FastBurstClient:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a: Any):
            return False

        def post(self, _url: str, json: dict[str, Any], headers: dict[str, str]):
            return httpx.Response(
                200,
                content=b"\xff\xd8\xfffast",
                headers={"content-type": "image/jpeg", "x-seed": "7", "x-infer-ms": "120"},
            )

    monkeypatch.setattr(im.httpx, "Client", _FastBurstClient)
    en.engine.base_loaded = True

    client = TestClient(sv.app)
    auth = {"Authorization": "Bearer test-secret"}
    t0 = _time.monotonic()
    resp = client.post(
        "/sketch-batch",
        json={
            "shared_refs": {},
            "items": [
                {"id": "c0-r0", "prompt": "plate 1", "width": 1360, "height": 768},
                {"id": "c0-r1", "prompt": "plate 2", "width": 1360, "height": 768},
            ],
        },
        headers=auth,
    )
    elapsed = _time.monotonic() - t0
    assert resp.status_code == 200
    rows = [json.loads(line) for line in resp.text.strip().splitlines()]
    assert len(rows) == 2
    assert all(r["ok"] for r in rows)
    # Previously blocked in unconditional `time.sleep(1.5)` after final item completed.
    assert elapsed < 0.6, f"/sketch-batch took {elapsed:.2f}s (sleep tail regression)"




