"""Phase 0.5B GPU/Python/Verify/Video security, concurrency, ONNX, corpus & zero-GPL regression tests."""
from __future__ import annotations

import ast
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
import types
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[2]
WORKER_DIR = BACKEND_ROOT / "worker"
OVERLAY_DIR = WORKER_DIR / "overlay"
TRAIN_DIR = WORKER_DIR / "train"
RETRAIN_DIR = WORKER_DIR / "retrain"
VERIFY_DIR = BACKEND_ROOT / "verify"
VIDEO_DIR = BACKEND_ROOT / "video"
DEPLOY_DIR = BACKEND_ROOT / "deploy"
K8S_DIR = BACKEND_ROOT / "k8s"


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def worker_overlay(monkeypatch: pytest.MonkeyPatch):
    """Load real overlay modules with minimal stubs only for absent GPU/ML packages."""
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

    # Stubs only for optional third-party ML libraries absent from CPU test venv
    if importlib.util.find_spec("numpy") is None:
        np_stub = types.ModuleType("numpy")
        np_stub.ndarray = object
        np_stub.float32 = float
        np_stub.float64 = float
        monkeypatch.setitem(sys.modules, "numpy", np_stub)

    if importlib.util.find_spec("torch") is None:
        torch_stub = types.ModuleType("torch")
        torch_stub.Tensor = object
        torch_stub.float32 = "float32"
        torch_stub.bfloat16 = "bfloat16"
        torch_stub.float16 = "float16"
        torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: False)
        class _StubTorchNN(types.ModuleType):
            def __getattr__(self, name: str) -> Any:
                return object

        torch_nn = _StubTorchNN("torch.nn")
        torch_nn.Module = object
        torch_nn.ModuleList = list
        torch_nn.Tanh = object
        torch_nn.functional = types.ModuleType("torch.nn.functional")
        torch_stub.nn = torch_nn
        torch_stub.serialization = types.SimpleNamespace(
            safe_globals=lambda _g: contextmanager(lambda: (yield))(),
        )

        def _inference_mode(fn=None):
            if fn is None:
                @contextmanager
                def _cm():
                    yield
                return _cm()
            return fn

        torch_stub.inference_mode = _inference_mode
        torch_stub.load = lambda *_a, **_kw: {}
        torch_stub.hann_window = lambda *_a, **_kw: None
        torch_stub.device = lambda d="cpu": types.SimpleNamespace(type=str(d))
        monkeypatch.setitem(sys.modules, "torch", torch_stub)
        monkeypatch.setitem(sys.modules, "torch.nn", torch_nn)
        monkeypatch.setitem(sys.modules, "torch.nn.functional", torch_nn.functional)
        monkeypatch.setitem(sys.modules, "torch.nn.attention", types.SimpleNamespace(SDPBackend=object))

    if importlib.util.find_spec("einops") is None:
        einops_stub = types.ModuleType("einops")
        for fn in ("pack", "rearrange", "reduce", "repeat", "unpack"):
            setattr(einops_stub, fn, lambda *a, **kw: None)
        monkeypatch.setitem(sys.modules, "einops", einops_stub)

    if importlib.util.find_spec("rotary_embedding_torch") is None:
        rot_stub = types.ModuleType("rotary_embedding_torch")
        rot_stub.RotaryEmbedding = object
        rot_stub.apply_rotary_emb = lambda *a, **kw: None
        monkeypatch.setitem(sys.modules, "rotary_embedding_torch", rot_stub)

    if importlib.util.find_spec("demucs") is None:
        demucs = types.ModuleType("demucs")
        demucs_api = types.ModuleType("demucs.api")
        demucs.api = demucs_api
        monkeypatch.setitem(sys.modules, "demucs", demucs)
        monkeypatch.setitem(sys.modules, "demucs.api", demucs_api)

    audio_utils_stub = types.ModuleType("acestep.audio_utils")
    audio_utils_stub.resample_audio = lambda arr, *_a, **_kw: arr
    monkeypatch.setitem(sys.modules, "acestep.audio_utils", audio_utils_stub)

    return OVERLAY_DIR


# ---------------------------------------------------------------------------
# 1. P0 Pickle / Digest / SSRF / Async Blocking Fixes
# ---------------------------------------------------------------------------


def test_swap_oneshot_enforces_sha256_manifest_and_weights_only_true(worker_overlay, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from acestep.api.http import swap as swap_mod

    swap_src = (OVERLAY_DIR / "acestep" / "api" / "http" / "swap.py").read_text(encoding="utf-8")
    assert "from_package(" not in swap_src
    assert "weights_only=False" not in swap_src

    base_dir = tmp_path / "hsvc-base"
    ref_dir = tmp_path / "ref_enc"
    base_dir.mkdir()
    ref_dir.mkdir()
    base_pth = base_dir / "HSVC-Base-48k.pth"
    ref_pth = ref_dir / "ref_enc.pth"
    base_bytes = b"verified-base-checkpoint-bytes"
    ref_bytes = b"verified-ref-encoder-bytes"
    base_pth.write_bytes(base_bytes)
    ref_pth.write_bytes(ref_bytes)
    base_sha = hashlib.sha256(base_bytes).hexdigest()
    ref_sha = hashlib.sha256(ref_bytes).hexdigest()

    # Missing sha256.json MUST fail closed
    with pytest.raises(ValueError, match="sha256.json"):
        swap_mod._verify_local_sha256_manifest(base_pth)

    # Malformed sha256.json MUST fail closed
    (base_dir / "sha256.json").write_text("{bad-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed sha256.json"):
        swap_mod._verify_local_sha256_manifest(base_pth)

    # Non-64-hex digest MUST fail closed
    (base_dir / "sha256.json").write_text(json.dumps({"files": {base_pth.name: {"sha256": "pending"}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="64-hex SHA-256"):
        swap_mod._verify_local_sha256_manifest(base_pth)

    # Tampered digest MUST fail closed
    (base_dir / "sha256.json").write_text(
        json.dumps({"files": {base_pth.name: {"sha256": "0" * 64}}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA-256 digest mismatch"):
        swap_mod._verify_local_sha256_manifest(base_pth)

    # Valid pretrain.py formats: `files` dict on base, top-level filename key on ref_enc
    (base_dir / "sha256.json").write_text(
        json.dumps({"commercial_clean": True, "files": {base_pth.name: {"sha256": base_sha}}}),
        encoding="utf-8",
    )
    (ref_dir / "sha256.json").write_text(
        json.dumps({"commercial_clean": True, ref_pth.name: {"sha256": ref_sha}}),
        encoding="utf-8",
    )
    assert swap_mod._verify_local_sha256_manifest(base_pth) == base_sha
    assert swap_mod._verify_local_sha256_manifest(ref_pth) == ref_sha

    # End-to-end _try_load_oneshot_artifacts routes strictly through torch.load(..., weights_only=True)
    load_calls: list[tuple[str, bool]] = []

    def _fake_torch_load(path: str, map_location: str = "cpu", weights_only: bool = False):
        load_calls.append((Path(path).name, bool(weights_only)))
        if Path(path).name == base_pth.name:
            return {"config": {"sample_rate": 48000}, "weight": {"w": 1}}
        return {"config": {"sample_rate": 48000}, "model": {"r": 2}}

    class _FakeCfg:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw

        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> "_FakeCfg":
            return cls(**data)

    class _FakeModel:
        def __init__(self, cfg: Any) -> None:
            self.config = cfg
            self.loaded: dict[str, Any] = {}
            self.strict_used = False

        def load_state_dict(self, sd: dict[str, Any], strict: bool = False) -> None:
            self.loaded = sd
            self.strict_used = strict

        def to(self, _dev: str) -> "_FakeModel":
            return self

        def eval(self) -> "_FakeModel":
            return self

    hsvc_pkg = types.ModuleType("hsvc")
    hsvc_vc = types.ModuleType("hsvc.vc")
    hsvc_model = types.ModuleType("hsvc.vc.model")
    hsvc_model.HSVCConfig = _FakeCfg
    hsvc_model.HSVCGenerator = _FakeModel
    hsvc_spk = types.ModuleType("hsvc.vc.speaker_encoder")
    hsvc_spk.HSVCReferenceEncoderConfig = _FakeCfg
    hsvc_spk.HSVCReferenceEncoder = _FakeModel
    monkeypatch.setitem(sys.modules, "hsvc", hsvc_pkg)
    monkeypatch.setitem(sys.modules, "hsvc.vc", hsvc_vc)
    monkeypatch.setitem(sys.modules, "hsvc.vc.model", hsvc_model)
    monkeypatch.setitem(sys.modules, "hsvc.vc.speaker_encoder", hsvc_spk)
    monkeypatch.setattr(swap_mod, "default_voice_root", lambda: tmp_path)
    monkeypatch.setattr(swap_mod.torch, "load", _fake_torch_load)

    sw = object.__new__(swap_mod.Swapper)
    sw.device = "cpu"
    sw._base_model = None
    sw.ref_encoder = None
    sw._try_load_oneshot_artifacts()

    assert sw.oneshot_ready is True
    assert sw._base_model.strict_used is True
    assert sw.ref_encoder.strict_used is True
    assert load_calls == [(base_pth.name, True), (ref_pth.name, True)]


def test_swap_faiss_digest_r2_allowlist_and_async_instant_offload(worker_overlay, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from acestep.api.http import swap as swap_mod
    from acestep.api.net import DownloadError

    # 1. SwapRequest MUST require 64-hex index_digest whenever index_url is set
    with pytest.raises(ValidationError):
        swap_mod.SwapRequest(
            src_audio_path="/tmp/a.wav",
            model_url="https://cdn.rawchunks.space/v.pth",
            model_digest="a" * 64,
            index_url="https://cdn.rawchunks.space/v.index",
        )
    ok = swap_mod.SwapRequest(
        src_audio_path="/tmp/a.wav",
        model_url="https://cdn.rawchunks.space/v.pth",
        model_digest="a" * 64,
        index_url="https://cdn.rawchunks.space/v.index",
        index_digest="b" * 64,
    )
    assert ok.index_digest == "b" * 64

    # 2. _attach_faiss_index MUST enforce require_digest=True
    captured_require: list[bool] = []

    def _spy_download(url: str, *, expected_digest=None, suffix: str = "", require_digest: bool = True):
        captured_require.append(require_digest)
        raise ValueError("stop-before-faiss")

    monkeypatch.setattr(swap_mod, "_download_verified_asset", _spy_download)
    entry = swap_mod._CachedVoice(config_json="{}", state_dict={}, speaker_map={"s": 0})
    with pytest.raises(ValueError, match="stop-before-faiss"):
        swap_mod.Swapper._attach_faiss_index(entry, "https://cdn.rawchunks.space/v.index", "b" * 64, "b" * 64)
    assert captured_require == [True]

    # 3. validate_r2_asset_url blocks arbitrary public URLs (SSRF) and permits trusted R2/CDN hosts
    monkeypatch.setattr(swap_mod, "public_url", lambda u: (u, ["104.21.0.1"]))
    for blocked in (
        "https://evil.example.com/model.pth",
        "https://attacker.r2.cloudflarestorage.com/model.pth",
        "http://cdn.rawchunks.space/model.pth",
        "https://user:pass@cdn.rawchunks.space/model.pth",
    ):
        with pytest.raises(DownloadError) as exc_info:
            swap_mod.validate_r2_asset_url(blocked)
        assert exc_info.value.status_code in (400, 403)

    monkeypatch.setenv("CF_ACCOUNT_ID", "0123456789abcdef0123456789abcdef")
    for allowed in (
        "https://cdn.rawchunks.space/voices/v1.pth",
        "https://pub-1b122472089542a8826ac7f695328c46.r2.dev/voices/v1.pth",
        "https://0123456789abcdef0123456789abcdef.r2.cloudflarestorage.com/loras/v1.pth",
    ):
        parsed, addrs = swap_mod.validate_r2_asset_url(allowed)
        assert parsed == allowed and addrs == ["104.21.0.1"]
    assert "R2_PUBLIC_URL" not in (OVERLAY_DIR / "acestep" / "api" / "http" / "swap.py").read_text(encoding="utf-8")

    # 4. /v1/voice/swap rejects untrusted host with 403; /v1/voice/instant offloads get_swapper off event loop
    app = FastAPI()
    app.state.temp_audio_dir = str(tmp_path)
    src_wav = tmp_path / "src.wav"
    ref_wav = tmp_path / "ref.wav"
    src_wav.write_bytes(b"RIFF0000WAVE")
    ref_wav.write_bytes(b"RIFF0000WAVE")
    swap_mod.register_swap_route(app, lambda: None, lambda d: {"data": d, "code": 200}, None)

    client = TestClient(app)
    resp_ssrf = client.post(
        "/v1/voice/swap",
        json={
            "src_audio_path": str(src_wav),
            "model_url": "https://evil.example.com/payload.pth",
            "model_digest": "a" * 64,
        },
    )
    assert resp_ssrf.status_code == 403

    loop_thread_id: list[int] = []
    swapper_thread_id: list[int] = []

    @app.get("/_loop_tid")
    async def _get_loop_tid():
        loop_thread_id.append(threading.get_ident())
        return {"ok": True}

    def _fake_get_swapper():
        swapper_thread_id.append(threading.get_ident())
        return types.SimpleNamespace(oneshot_ready=False)

    monkeypatch.setattr(swap_mod, "get_swapper", _fake_get_swapper)
    assert client.get("/_loop_tid").status_code == 200
    resp_inst = client.post(
        "/v1/voice/instant",
        json={"src_audio_path": str(src_wav), "ref_audio_path": str(ref_wav)},
    )
    assert resp_inst.status_code == 503
    assert len(loop_thread_id) == 1 and len(swapper_thread_id) == 1
    assert swapper_thread_id[0] != loop_thread_id[0], "get_swapper() ran synchronously on the asyncio event loop"


def test_zero_weights_only_false_across_swap_refenc_and_verify_export():
    for rel_path in (
        "worker/overlay/acestep/api/http/swap.py",
        "worker/train/refenc.py",
    ):
        src = (BACKEND_ROOT / rel_path).read_text(encoding="utf-8")
        assert "weights_only=False" not in src, f"Unsafe weights_only=False still present in {rel_path}"
        assert "weights_only=True" in src, f"Expected weights_only=True in {rel_path}"

    export_src = (VERIFY_DIR / "export.py").read_text(encoding="utf-8")
    assert "weights_only=False" not in export_src, "Unsafe weights_only=False still present in verify/export.py"
    assert "torch.load" not in export_src
    for forbidden in ("PalabraAI/redimnet2", "b6-vox2-lm", "b3-vox2-lm", "REDIMNET2_COMMIT", "git clone", "export_redimnet2"):
        assert forbidden not in export_src, f"Legacy token '{forbidden}' still present in verify/export.py"
    assert 'REDIMNET2_CLEAN_SHA256 = "08d75248cf1d58cbbe9b4c3628c0bac758aac579903f632bb759280ae3b86135"' in export_src
    assert 'TIDYVOICE_NAP_SHA256 = "065e9a2eac93c90a6639e3dc4e2c1f0723ca06a84d91af3b6219066cc2574143"' in export_src


# ---------------------------------------------------------------------------
# 2. P0 GPU Concurrency Race, asyncio.shield Removal & Cancellable Locks
# ---------------------------------------------------------------------------


def test_separate_mimo_pass2_executes_inside_msst_lock_and_respects_residual_stem():
    sep_src = (OVERLAY_DIR / "acestep" / "api" / "http" / "separate.py").read_text(encoding="utf-8")
    tree = ast.parse(sep_src)

    # AST proof: in _execute_msst_mimo, mimo_iterative_project call is strictly nested inside `with _cancellable_lock(_msst_lock(mode)):`
    fn_node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_execute_msst_mimo")
    found_inside_lock = False
    for stmt in ast.walk(fn_node):
        if isinstance(stmt, ast.With):
            ctx_src = ast.get_source_segment(sep_src, stmt.items[0].context_expr) or ""
            if "_cancellable_lock(_msst_lock(mode))" in ctx_src:
                for inner in ast.walk(stmt):
                    if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name) and inner.func.id == "mimo_iterative_project":
                        found_inside_lock = True
    assert found_inside_lock, "mimo_iterative_project MUST execute inside `with _cancellable_lock(_msst_lock(mode)):`"

    # AST proof: mimo_iterative_project gates refine_fn on `residual_stem is None` and uses max-RMS stem
    assert "if pass_idx > 0 and refine_fn is not None and residual_stem is None:" in sep_src
    assert "strongest = max(stem_names," in sep_src

    # AST proof (H3): _execute_duality_kara2 is permanently hard-blocked and never invokes duality.separate_stems
    dk_node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_execute_duality_kara2")
    dk_seg = ast.get_source_segment(sep_src, dk_node) or ""
    assert '_assert_model_allowed("duality_kara2")' in dk_seg
    assert "separate_stems" not in dk_seg


def test_gpu_has_zero_asyncio_shield_and_drains_on_cancel(worker_overlay):
    gpu_src = (OVERLAY_DIR / "acestep" / "api" / "gpu.py").read_text(encoding="utf-8")
    assert "asyncio.shield" not in gpu_src, "asyncio.shield must be completely removed from gpu.py"

    from acestep.api import gpu as gpu_mod

    started = threading.Event()
    finished = threading.Event()

    def _work():
        started.set()
        time.sleep(0.08)
        finished.set()
        return "ok"

    async def _scenario():
        state = types.SimpleNamespace(executor=ThreadPoolExecutor(max_workers=2))
        try:
            task = asyncio.create_task(gpu_mod.run_gpu(state, _work, shared=True))
            await asyncio.to_thread(started.wait, 2.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert finished.is_set(), "run_gpu must drain in-flight thread cleanly without asyncio.shield"
        finally:
            state.executor.shutdown(wait=True)

    asyncio.run(_scenario())


def test_cancellable_locks_in_swap_clean_duality_cancel_under_1s(worker_overlay):
    from acestep.api import gpu as gpu_mod
    from acestep.api.http import cancel as cancel_mod

    # Source checks: no raw blocking locks on inference paths in swap.py, clean.py, duality.py
    for rel, lock_name in (
        ("worker/overlay/acestep/api/http/swap.py", "_SWAP_LOCK"),
        ("worker/overlay/acestep/api/http/clean.py", "_CLEAN_LOCK"),
        ("worker/overlay/acestep/api/http/clean.py", "_SWIFTF0_LOCK"),
        ("worker/overlay/acestep/api/http/duality.py", "_DUALITY_LOCK"),
    ):
        src = (BACKEND_ROOT / rel).read_text(encoding="utf-8")
        assert f"_cancellable_lock({lock_name}" in src, f"{rel} must use _cancellable_lock({lock_name}, ...)"
        # Zero raw blocking `with _SWAP_LOCK` anywhere (B-R1: is_oneshot_staged() is 100% lock-free)
        raw_uses = re.findall(rf"\bwith\s+{lock_name}\b", src)
        assert len(raw_uses) == 0, f"Blocking `with {lock_name}` still present in {rel}: {raw_uses}"

    # B-R1 runtime proof: is_oneshot_staged() NEVER blocks when _SWAP_LOCK is held by another thread
    from acestep.api.http import swap as swap_mod

    lock_held = threading.Event()
    release_lock = threading.Event()

    def _hold_swap_lock():
        swap_mod._SWAP_LOCK.acquire()
        try:
            lock_held.set()
            release_lock.wait(timeout=5.0)
        finally:
            swap_mod._SWAP_LOCK.release()

    holder = threading.Thread(target=_hold_swap_lock)
    holder.start()
    assert lock_held.wait(timeout=2.0), "Background thread failed to acquire _SWAP_LOCK"
    prev_swapper = swap_mod._SWAPPER
    try:
        swap_mod._SWAPPER = types.SimpleNamespace(oneshot_ready=True)
        t0 = time.monotonic()
        ready = swap_mod.is_oneshot_staged()
        elapsed = time.monotonic() - t0
        assert ready is True
        assert elapsed < 0.25, f"is_oneshot_staged() blocked for {elapsed:.3f}s while _SWAP_LOCK was held"
    finally:
        swap_mod._SWAPPER = prev_swapper
        release_lock.set()
        holder.join(timeout=2.0)

    # Runtime proof: queued waiter cancels in < 0.75s via _cancellable_lock(..., poll_sec=0.25)
    lock = threading.RLock()
    cancelled = threading.Event()

    def _cancel_cb():
        if cancelled.is_set():
            raise cancel_mod.JobCancelledError("cancelled")

    lock.acquire()
    elapsed_box: list[float] = []
    err_box: list[BaseException] = []

    def _waiter():
        t0 = time.monotonic()
        try:
            with gpu_mod._cancellable_lock(lock, poll_sec=0.1, cancel_check=_cancel_cb):
                pass
        except BaseException as exc:
            err_box.append(exc)
        finally:
            elapsed_box.append(time.monotonic() - t0)

    t = threading.Thread(target=_waiter)
    t.start()
    time.sleep(0.05)
    cancelled.set()
    t.join(timeout=2.0)
    lock.release()

    assert not t.is_alive()
    assert len(err_box) == 1 and isinstance(err_box[0], cancel_mod.JobCancelledError)
    assert elapsed_box[0] < 0.75, f"Cancellation took too long: {elapsed_box[0]:.3f}s"


# ---------------------------------------------------------------------------
# 3. P0 ONNX Shape Contract Parity (`retrain/speaker.py` <-> `verify/app.py`)
# ---------------------------------------------------------------------------


def test_speaker_onnx_export_matches_verify_2d_pcm_contract_and_nap_config():
    spk_src = (RETRAIN_DIR / "speaker.py").read_text(encoding="utf-8")
    for required in (
        "def build_mel72_basis(",
        "class MelFrontend(",
        "class WaveformEncoder(",
        "def export_redimnet_onnx(",
        'input_names=["waveform"]',
        'output_names=["embedding_192"]',
        'dynamic_axes={"waveform": {0: "batch", 1: "samples"}, "embedding_192": {0: "batch"}}',
        "list(model.parameters()) + list(head.parameters())",
    ):
        assert required in spk_src, f"Missing {required} in worker/retrain/speaker.py"
    assert 'input_names=["log_mel"]' not in spk_src

    verify_src = (VERIFY_DIR / "app.py").read_text(encoding="utf-8")
    assert 'os.getenv("NAP_MATRIX_PATH")' not in verify_src
    assert 'tidyvoice_nap_192.npy' in verify_src
    assert "if input_shape is not None and len(input_shape) != 2:" in verify_src

    k8s_verify = (K8S_DIR / "verify.yaml").read_text(encoding="utf-8")
    assert "name: NAP_MATRIX_PATH" not in k8s_verify
    assert "name: VERIFY_MODELS_DIR" in k8s_verify

    # Also verify beat.py shift-tolerant BCE masks ±1 adjacent frames out of negative BCE
    beat_src = (RETRAIN_DIR / "beat.py").read_text(encoding="utf-8")
    assert "dilated_targets = F.max_pool1d(" in beat_src
    assert "neg_mask = (dilated_targets < 0.5)" in beat_src


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("onnxruntime") is None,
    reason="torch and onnxruntime required for live ONNX export -> verify.app E2E test",
)
def test_speaker_onnx_export_loads_directly_in_verify_redimnet2_onnx(tmp_path: Path):
    import numpy as np

    sys.path.insert(0, str(RETRAIN_DIR))
    sys.path.insert(0, str(VERIFY_DIR))
    try:
        spk_mod = _load_module("retrain_speaker_e2e", RETRAIN_DIR / "speaker.py")
        verify_mod = _load_module("verify_app_e2e", VERIFY_DIR / "app.py")
    finally:
        if str(RETRAIN_DIR) in sys.path:
            sys.path.remove(str(RETRAIN_DIR))
        if str(VERIFY_DIR) in sys.path:
            sys.path.remove(str(VERIFY_DIR))

    model = spk_mod.ReDimNet().eval()
    onnx_path = tmp_path / "redimnet2_clean.onnx"
    spk_mod.export_redimnet_onnx(model, onnx_path)
    assert onnx_path.is_file()

    # Exact parity between verify.app.ReDimNet2Onnx and exported redimnet2_clean.onnx
    runner = verify_mod.ReDimNet2Onnx(onnx_path, threads=1)
    rng = np.random.default_rng(7)
    windows = [rng.standard_normal(48000).astype(np.float32) * 0.1 for _ in range(2)]
    embs = runner.embed(windows)
    assert embs.shape == (2, 192)
    norms = np.linalg.norm(embs, axis=1)
    assert np.allclose(norms, np.ones(2, dtype=np.float32), atol=1e-4)


# ---------------------------------------------------------------------------
# 4. P0 Clean-Room Corpus Taint Purge (`worker/train/corpus.py`)
# ---------------------------------------------------------------------------


def test_corpus_purges_duality_kara2_and_blocks_non_clean_sources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    corpus_src = (TRAIN_DIR / "corpus.py").read_text(encoding="utf-8")
    assert "_prepare_acestep_synth_from_gcs" not in corpus_src
    assert 'Duality Kara2' not in corpus_src

    # Load corpus.py with minimal numpy/audio stub if numpy is absent in test venv
    if importlib.util.find_spec("numpy") is None:
        np_stub = types.ModuleType("numpy")
        np_stub.ndarray = object
        monkeypatch.setitem(sys.modules, "numpy", np_stub)
    audio_stub = types.ModuleType("audio")
    for fn in ("read_audio", "read_audio_info", "resample_audio", "write_flac"):
        setattr(audio_stub, fn, lambda *a, **kw: None)
    monkeypatch.setitem(sys.modules, "audio", audio_stub)

    corpus_mod = _load_module("train_corpus_cleanroom_test", TRAIN_DIR / "corpus.py")
    assert corpus_mod.CORPUS_SOURCES["vctk"]["license"] == "ODC-By-1.0"

    # Every registered source in CORPUS_SOURCES MUST pass validate_clean_room_source
    for src_name, meta in corpus_mod.CORPUS_SOURCES.items():
        res = corpus_mod.validate_clean_room_source({"source": src_name, "license": meta["license"]})
        assert res["source"] == src_name

    # Non-clean separators & tainted corpora MUST be rejected (even if stamped license=MIT)
    for bad in (
        {"source": "acestep_synth", "license": "MIT"},
        {"source": "vocal_stems", "license": "MIT", "separator": "duality-kara2"},
        {"source": "vocal_stems", "license": "MIT", "separator": "bs-roformer-ep317"},
        {"source": "vocal_stems", "license": "MIT", "separator": "htdemucs"},
        {"source": "musdb18hq", "license": "CC-BY-4.0"},
        {"source": "voxceleb2", "license": "CC-BY-4.0"},
        {"source": "bad_nc", "license": "CC-BY-NC-4.0"},
        {"source": "bad_sa", "license": "CC-BY-SA-4.0"},
        {"source": "bad_gpl", "license": "GPL-3.0"},
        {"source": "dns4_it", "license": "Public-Domain"},
    ):
        with pytest.raises(ValueError, match="Clean-room corpus violation"):
            corpus_mod.validate_clean_room_source(bad)

    # Requesting a blocked source via only_sources fails closed immediately
    with pytest.raises(ValueError, match="Clean-room corpus violation"):
        corpus_mod.build_and_prepare_clean_corpus(
            work_dir=tmp_path,
            gcs_dest="",
            voice_cache_dir=tmp_path / "voice",
            only_sources={"acestep_synth"},
        )


# ---------------------------------------------------------------------------
# 5. P0/P1 Zero-GPL Dockerfiles, Exact Pins & Manifest Hygiene
# ---------------------------------------------------------------------------


def test_all_dockerfiles_zero_gpl_pinned_digests_and_exact_versions():
    # 1. video/Dockerfile: pinned base digest, pinned LTX2_COMMIT, exact == pip pins, zero ffmpeg/av
    video_df = (VIDEO_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM nvidia/cuda:13.0.1-devel-ubuntu24.04@sha256:" in video_df
    assert "ARG LTX2_COMMIT=" in video_df
    assert "git clone --depth 1" not in video_df
    assert "ffmpeg" not in video_df and "ffprobe" not in video_df
    assert "\n    av " not in video_df and "\n    av\n" not in video_df
    for req_pin in ("transformers==5.14.1", "numpy==2.5.5", "scipy==1.18.1", "miniaudio==1.73", "ARG DSP_VERSION", '"dsp==${DSP_VERSION}"'):
        assert req_pin in video_df, f"Missing exact pin {req_pin} in video/Dockerfile"
    # No >= or < range specifiers in pip install blocks of video/Dockerfile
    pip_section = video_df.split("# Step 1:")[1].split("# Install private MIT Rust")[0]
    assert ">=" not in pip_section and "<" not in pip_section, f"Unpinned range spec found in video/Dockerfile:\n{pip_section}"

    # 2. video/media.py: zero ffmpeg/ffprobe/PyAV
    media_src = (VIDEO_DIR / "media.py").read_text(encoding="utf-8")
    assert "ffmpeg" not in media_src and "ffprobe" not in media_src
    assert "import av" not in media_src and "from av " not in media_src

    # 3. onnxruntime==1.32.0 across worker, train, retrain, verify; dsp==${DSP_VERSION} (driven by backend/package-lock.json) across worker, train, retrain, video
    for rel in (
        "worker/Dockerfile",
        "worker/train/Dockerfile",
        "worker/retrain/Dockerfile",
        "verify/Dockerfile",
        "verify/requirements.txt",
    ):
        text = (BACKEND_ROOT / rel).read_text(encoding="utf-8")
        assert "onnxruntime==1.32.0" in text, f"Expected onnxruntime==1.32.0 in {rel}"
        assert "onnxruntime==1.23.2" not in text, f"Stale onnxruntime==1.23.2 in {rel}"
        # Check pip requirement specs (excluding Python smoke-test assertions) have zero range specifiers
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or "python3 -c" in stripped or "/.venv/bin/python -c" in stripped:
                continue
            if rel.endswith("requirements.txt") or "==" in stripped or ">=" in stripped:
                assert ">=" not in stripped and "<=" not in stripped, f"Unpinned range spec in {rel}: {stripped}"

    lock_data = json.loads((BACKEND_ROOT / "package-lock.json").read_text(encoding="utf-8"))
    pkg_data = json.loads((BACKEND_ROOT / "package.json").read_text(encoding="utf-8"))
    dsp_ver = lock_data["packages"]["node_modules/@rawchunks/dsp"]["version"]
    assert isinstance(dsp_ver, str) and len(dsp_ver.split(".")) == 3 and all(p.isdigit() for p in dsp_ver.split(".")), dsp_ver
    assert isinstance(pkg_data["dependencies"].get("@rawchunks/dsp"), str) and pkg_data["dependencies"]["@rawchunks/dsp"]
    for rel, cb_rel in (
        ("worker/Dockerfile", "worker/cloudbuild.yaml"),
        ("worker/train/Dockerfile", "worker/train/cloudbuild.yaml"),
        ("worker/retrain/Dockerfile", "worker/retrain/cloudbuild.yaml"),
        ("video/Dockerfile", "video/cloudbuild.yaml"),
    ):
        text = (BACKEND_ROOT / rel).read_text(encoding="utf-8")
        assert "ARG DSP_VERSION" in text, f"Expected ARG DSP_VERSION in {rel}"
        assert 'test -n "${DSP_VERSION}"' in text, f"Expected non-empty guard for DSP_VERSION in {rel}"
        assert '"dsp==${DSP_VERSION}"' in text, f'Expected "dsp==${{DSP_VERSION}}" in {rel}'
        assert "dsp==0." not in text, f"Hardcoded dsp==0.* pin found in {rel}"
        cb_text = (BACKEND_ROOT / cb_rel).read_text(encoding="utf-8")
        assert '--build-arg "DSP_VERSION=${_DSP_VERSION}"' in cb_text, f"Missing DSP_VERSION build-arg in {cb_rel}"
        assert 'test -n "${_DSP_VERSION}"' in cb_text, f"Missing _DSP_VERSION guard in {cb_rel}"
    wheel_cb = (BACKEND_ROOT / "deploy/wheel.yaml").read_text(encoding="utf-8")
    assert "python/Dockerfile.wheel" in wheel_cb and "twine upload" in wheel_cb
    deploy_text = (BACKEND_ROOT / "deploy.mjs").read_text(encoding="utf-8")
    assert "readDspVersion" in deploy_text and "ensureDspWheel" in deploy_text and "_DSP_VERSION=" in deploy_text

    # 4. Every owned Python/GPU/Verify/Video Dockerfile pins its FROM base image with @sha256: and installs zero GPL/LGPL audio packages
    for rel in (
        "Dockerfile",
        "worker/Dockerfile",
        "worker/train/Dockerfile",
        "worker/retrain/Dockerfile",
        "verify/Dockerfile",
        "video/Dockerfile",
        "editing/Dockerfile",
        "export/Dockerfile",
    ):
        df_path = BACKEND_ROOT / rel
        text = df_path.read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("FROM "):
                assert "@sha256:" in stripped, f"Unpinned base image in {df_path}: {stripped}"
    for df_path in sorted(BACKEND_ROOT.rglob("Dockerfile")):
        if "node_modules" in df_path.parts or ".venv" in df_path.parts:
            continue
        text = df_path.read_text(encoding="utf-8")
        if "apt-get install" in text:
            for block in text.split("apt-get install")[1:]:
                install_seg = block.split("rm -rf")[0]
                assert "ffmpeg" not in install_seg, f"GPL ffmpeg installed in {df_path}"
                assert "libsndfile" not in install_seg, f"LGPL libsndfile installed in {df_path}"


def test_weights_manifest_honest_pending_status_and_no_fake_hashes():
    manifest = json.loads((WORKER_DIR / "weights.json").read_text(encoding="utf-8"))
    by_id = {m["model_id"]: m for m in manifest["models"]}
    assert len(by_id) >= 26
    for mid in (
        "acestep-5Hz-lm-1.7B",
        "acestep-vae",
        "silero-vad-v6.3",
        "spectra-aasist3",
        "redimnet2-b6-vox2-lm",
        "redimnet2-clean",
        "tidyvoice-nap-clean",
    ):
        assert mid in by_id, f"Missing deployed model '{mid}' in weights.json"
    assert by_id["spectra-aasist3"]["code_license"] == "Apache-2.0"
    assert by_id["redimnet2-b6-vox2-lm"]["commercial_clean"] is False
    assert by_id["redimnet2-b6-vox2-lm"]["status"] == "retired"
    assert by_id["redimnet2-b6-vox2-lm"]["clean_room_retrain_required"] is False
    assert by_id["redimnet2-b6-vox2-lm"]["replaced_by"] == ["redimnet2-clean", "tidyvoice-nap-clean"]
    assert by_id["redimnet2-clean"]["status"] == "ready"
    assert by_id["redimnet2-clean"]["commercial_clean"] is True
    assert by_id["tidyvoice-nap-clean"]["status"] == "ready"
    assert by_id["tidyvoice-nap-clean"]["commercial_clean"] is True

    # Ensure zero fabricated placeholder hex hashes like 000... or aaa...
    for m in manifest["models"]:
        sha = str(m.get("sha256") or "")
        assert "status" in m, f"Missing honest status field on {m['model_id']}"
        assert not re.fullmatch(r"(.)\1{63}", sha), f"Fabricated repeated-char SHA-256 on {m['model_id']}"


def test_pretrain_sigterm_handler_and_train_batch_size_floor(monkeypatch: pytest.MonkeyPatch):
    pretrain_src = (TRAIN_DIR / "pretrain.py").read_text(encoding="utf-8")
    assert "def _install_signal_handlers(" in pretrain_src
    assert "signal.SIGTERM" in pretrain_src
    assert "_STOP_REQUESTED.is_set()" in pretrain_src
    assert '.with_suffix(".pt.part")' in pretrain_src
    assert '.with_suffix(".pth.part")' in pretrain_src

    train_src = (TRAIN_DIR / "train.py").read_text(encoding="utf-8")
    assert "min(DEFAULT_BATCH_SIZE, max(1, n_slices))" in train_src


def test_kernels_depth_lock_and_preprocess_pass1_cleanup():
    kernels_src = (OVERLAY_DIR / "acestep" / "api" / "kernels.py").read_text(encoding="utf-8")
    assert "depth_lock = threading.Lock()" in kernels_src
    assert "with depth_lock:" in kernels_src

    pre_src = (OVERLAY_DIR / "acestep" / "training" / "preprocess.py").read_text(encoding="utf-8")
    assert "for rem_pt in intermediates:" in pre_src
    assert "rem_pt.unlink(missing_ok=True)" in pre_src


def test_verify_redimnet2_onnx_enforces_2d_pcm_and_nap_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    if importlib.util.find_spec("numpy") is None:
        np_stub = types.ModuleType("numpy")
        np_stub.ndarray = object
        np_stub.float32 = float
        monkeypatch.setitem(sys.modules, "numpy", np_stub)
    if importlib.util.find_spec("scipy") is None:
        scipy_mod = types.ModuleType("scipy")
        scipy_io = types.ModuleType("scipy.io")
        scipy_io.wavfile = types.SimpleNamespace(read=lambda *_a, **_kw: (16000, None))
        scipy_nd = types.ModuleType("scipy.ndimage")
        scipy_nd.median_filter = lambda x, **_kw: x
        scipy_sig = types.ModuleType("scipy.signal")
        scipy_sig.resample_poly = lambda x, *_a, **_kw: x
        scipy_sig.stft = lambda x, *_a, **_kw: (None, None, x)
        scipy_mod.io = scipy_io
        scipy_mod.ndimage = scipy_nd
        scipy_mod.signal = scipy_sig
        monkeypatch.setitem(sys.modules, "scipy", scipy_mod)
        monkeypatch.setitem(sys.modules, "scipy.io", scipy_io)
        monkeypatch.setitem(sys.modules, "scipy.ndimage", scipy_nd)
        monkeypatch.setitem(sys.modules, "scipy.signal", scipy_sig)

    if importlib.util.find_spec("python_multipart") is None:
        pm_stub = types.ModuleType("python_multipart")
        pm_stub.__version__ = "0.0.20"
        monkeypatch.setitem(sys.modules, "python_multipart", pm_stub)

    if importlib.util.find_spec("miniaudio") is None:
        ma_stub = types.ModuleType("miniaudio")
        ma_stub.SampleFormat = types.SimpleNamespace(SIGNED16=1)
        ma_stub.decode = lambda *_a, **_kw: types.SimpleNamespace(samples=b"", sample_rate=16000, nchannels=1)
        monkeypatch.setitem(sys.modules, "miniaudio", ma_stub)

    verify_mod = _load_module("verify_app_contract_test", VERIFY_DIR / "app.py")

    class _FakeSession:
        def __init__(self, shape: list[Any], name: str) -> None:
            self._shape = shape
            self._name = name

        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name=self._name, shape=self._shape)]

    ort_stub = types.ModuleType("onnxruntime")
    ort_stub.SessionOptions = lambda: types.SimpleNamespace(intra_op_num_threads=1, inter_op_num_threads=1)

    # 3D log_mel [batch, 72, frames] MUST be rejected immediately
    ort_stub.InferenceSession = lambda *_a, **_kw: _FakeSession(["batch", 72, "frames"], "log_mel")
    monkeypatch.setitem(sys.modules, "onnxruntime", ort_stub)
    with pytest.raises(ValueError, match="2D raw 16 kHz PCM"):
        verify_mod.ReDimNet2Onnx(tmp_path / "bad_3d.onnx", threads=1)

    # 2D raw PCM [batch, samples] MUST be accepted
    ort_stub.InferenceSession = lambda *_a, **_kw: _FakeSession(["batch", "samples"], "waveform")
    runner = verify_mod.ReDimNet2Onnx(tmp_path / "good_2d.onnx", threads=1)
    assert runner._input_name == "waveform"

    # When VERIFY_MODELS_DIR does not contain tidyvoice_nap_192.npy, load_nap_matrix returns None safely
    monkeypatch.setenv("VERIFY_MODELS_DIR", str(tmp_path / "empty_models"))
    assert verify_mod.load_nap_matrix() is None


def test_wave2_flow_edit_source_and_worker_python_fixes(monkeypatch: pytest.MonkeyPatch):
    # 1. service_generate_flow_edit_source.py imports cleanly and implements tokenize_source & embed_source
    if importlib.util.find_spec("torch") is None:
        import contextlib as _cl

        class _FakeTensor:
            def __init__(self, data: Any, device: str = "cpu", dtype: str = "bf16") -> None:
                self.data = data
                self.device = device
                self.dtype = dtype

            def to(self, device: Any = None, dtype: Any = None) -> "_FakeTensor":
                return _FakeTensor(self.data, device=device or self.device, dtype=dtype or self.dtype)

        torch_stub = types.ModuleType("torch")
        torch_stub.Tensor = _FakeTensor
        torch_stub.long = int
        torch_stub.float32 = "float32"
        torch_stub.inference_mode = lambda: _cl.nullcontext()
        torch_stub.tensor = lambda v, **_kw: _FakeTensor(v)
        monkeypatch.setitem(sys.modules, "torch", torch_stub)
    else:
        import torch as torch_stub

    acestep_pkg = types.ModuleType("acestep")
    acestep_constants = types.ModuleType("acestep.constants")
    acestep_constants.DEFAULT_DIT_INSTRUCTION = "Fill the audio semantic mask based on the given conditions:"
    monkeypatch.setitem(sys.modules, "acestep", acestep_pkg)
    monkeypatch.setitem(sys.modules, "acestep.constants", acestep_constants)
    flow_mod = _load_module(
        "service_generate_flow_edit_source_test",
        OVERLAY_DIR / "acestep" / "core" / "generation" / "handler" / "service_generate_flow_edit_source.py",
    )

    class _DummyTokenizer:
        def __call__(self, texts: list[str], **_kwargs: Any) -> dict[str, Any]:
            return {
                "input_ids": torch_stub.tensor([[len(t)] for t in texts]),
                "attention_mask": torch_stub.tensor([[1] for _ in texts]),
            }

    class _DummyHandler:
        def __init__(self) -> None:
            self.text_tokenizer = _DummyTokenizer()
            self.device = "cpu"
            self.dtype = getattr(torch_stub, "float32", "float32")

        def infer_text_embeddings(self, text_token_idss: Any):
            return text_token_idss

        def infer_lyric_embeddings(self, lyric_token_ids: Any):
            return lyric_token_ids

    handler = _DummyHandler()
    text_ids, text_am, lyric_ids, lyric_am = flow_mod.tokenize_source(
        handler,
        source_caption="warm jazz",
        source_lyrics="hello world",
        vocal_languages="en",
        batch_size=1,
    )
    assert text_ids is not None and text_am is not None
    assert lyric_ids is not None and lyric_am is not None
    text_hs, lyric_hs = flow_mod.embed_source(handler, text_ids, lyric_ids)
    assert text_hs is not None and lyric_hs is not None

    # 2. refenc.py imports os (no NameError)
    refenc_src = (TRAIN_DIR / "refenc.py").read_text(encoding="utf-8")
    assert "\nimport os\n" in refenc_src

    # 3. msst.py deterministic step-seeded 2-pass decision (identical across DDP ranks)
    import random as _random

    msst_src = (RETRAIN_DIR / "msst.py").read_text(encoding="utf-8")
    assert "random.random() < mimo_2pass_prob" not in msst_src
    assert "step_mimo_rng = random.Random(step * 2654435761 + 0x9E3779B9)" in msst_src
    assert "step_mimo_rng.random() < mimo_2pass_prob" in msst_src
    for step in range(20):
        r0 = _random.Random(step * 2654435761 + 0x9E3779B9).random() < 0.35
        r1 = _random.Random(step * 2654435761 + 0x9E3779B9).random() < 0.35
        assert r0 == r1

    # 4. training.py honors ACESTEP_VAE_CHECKPOINT
    training_src = (OVERLAY_DIR / "acestep" / "api" / "training.py").read_text(encoding="utf-8")
    assert 'os.getenv("ACESTEP_VAE_CHECKPOINT", "vae")' in training_src

    # 5. nanovllm.py defaults to bf16
    nanovllm_src = (OVERLAY_DIR / "acestep" / "api" / "nanovllm.py").read_text(encoding="utf-8")
    assert 'DEFAULT_KV_CACHE_DTYPE = "bf16"' in nanovllm_src


# ---------------------------------------------------------------------------
# Wave 3 Hardening Tests: MoQ unrevoke + live QUIC kick, Safe HSVC loader,
# Worker-side bit-exact DEF-08 splice, Multi-GPU DDP sync barriers
# ---------------------------------------------------------------------------


def test_moq_gate_unrevoke_and_live_quic_kick_revalidation():
    import base64
    import hashlib
    import hmac
    import http.server
    import json as _json
    import urllib.error
    import urllib.request

    gate = _load_module("moq_gate_wave3_test", BACKEND_ROOT / "moq" / "gate.py")
    secret = "moq-wave3-secret-2026"
    ticket_key = gate.derive_ticket_key(secret)
    song_id = "song-moq-w3"
    user = "0x1111111111111111111111111111111111111111"

    def _make_jwt(sub: str) -> str:
        hdr = base64.urlsafe_b64encode(_json.dumps({"alg": "HS256", "typ": "JWT", "kid": "rawchunks"}).encode()).decode().rstrip("=")
        claims = base64.urlsafe_b64encode(
            _json.dumps({"root": f"session/{song_id}", "sub": sub, "exp": int(time.time()) + 600}).encode()
        ).decode().rstrip("=")
        sig = base64.urlsafe_b64encode(
            hmac.new(ticket_key, f"{hdr}.{claims}".encode("ascii"), hashlib.sha256).digest()
        ).decode().rstrip("=")
        return f"{hdr}.{claims}.{sig}"

    def _sign_control(action: str, ts: int) -> str:
        return hmac.new(ticket_key, f"{action}:{song_id}:{user}:{ts}".encode("utf-8"), hashlib.sha256).hexdigest()

    reval_hits: list[dict[str, Any]] = []

    class _MockInternalRelay(http.server.BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def do_POST(self) -> None:
            reval_hits.append(
                {
                    "path": self.path,
                    "host": self.headers.get("Host", ""),
                    "origin": self.headers.get("Origin"),
                }
            )
            body = b'{"revalidated":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    internal_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockInternalRelay)
    internal_port = internal_srv.server_address[1]
    internal_thread = threading.Thread(target=internal_srv.serve_forever, daemon=True)
    internal_thread.start()

    gate_srv, revocations = gate.create_server(
        "127.0.0.1",
        0,
        secret=secret,
        internal_upstream=f"http://127.0.0.1:{internal_port}",
    )
    gate_port = gate_srv.server_address[1]
    gate_thread = threading.Thread(target=gate_srv.serve_forever, daemon=True)
    gate_thread.start()

    try:
        jwt_tok = _make_jwt(user)
        base = f"http://127.0.0.1:{gate_port}"

        # 1. Connect via real moq_auth::Request JSON POST body -> tracks live QUIC session id
        connect_req = urllib.request.Request(
            f"{base}/auth",
            data=_json.dumps(
                {
                    "id": "sess-quic-01",
                    "event": "connect",
                    "path": f"session/{song_id}",
                    "query": f"jwt={jwt_tok}",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(connect_req, timeout=3) as resp:
            assert resp.status == 200

        # 2. Kick triggers immediate POST /sessions/revalidate?id=sess-quic-01 with valid Host and NO Origin header
        ts = int(time.time())
        kick_req = urllib.request.Request(
            f"{base}/session/{song_id}/kick",
            data=_json.dumps({"songId": song_id, "userAddress": user, "ts": ts}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-room-kick-ts": str(ts),
                "x-room-kick-sig": _sign_control("kick", ts),
            },
            method="POST",
        )
        with urllib.request.urlopen(kick_req, timeout=3) as resp:
            kick_body = _json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert kick_body["kicked"] is True
            assert kick_body["revalidated"] is True
            assert kick_body["sessionsTargeted"] == 1

        assert len(reval_hits) == 1
        assert reval_hits[0]["path"] == "/sessions/revalidate?id=sess-quic-01"
        assert reval_hits[0]["host"] == f"127.0.0.1:{internal_port}"
        assert reval_hits[0]["origin"] is None
        assert revocations.is_revoked(song_id, user) is True

        # 3. Live revalidate callback from moq-relay now receives 401 -> terminates QUIC session!
        reval_req = urllib.request.Request(
            f"{base}/auth",
            data=_json.dumps(
                {
                    "id": "sess-quic-01",
                    "event": "revalidate",
                    "path": f"session/{song_id}",
                    "query": f"jwt={jwt_tok}",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(reval_req, timeout=3)
        assert exc_info.value.code == 401

        # 4. Bad unrevoke signature rejected with 401
        bad_unrevoke = urllib.request.Request(
            f"{base}/session/{song_id}/unrevoke",
            data=_json.dumps({"songId": song_id, "userAddress": user, "ts": ts}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-room-unrevoke-ts": str(ts),
                "x-room-unrevoke-sig": "0" * 64,
            },
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_unrevoke, timeout=3)
        assert exc_info.value.code == 401
        assert revocations.is_revoked(song_id, user) is True

        # 5. Valid HMAC-signed POST /session/<songId>/unrevoke restores re-invited collaborator
        ok_unrevoke = urllib.request.Request(
            f"{base}/session/{song_id}/unrevoke",
            data=_json.dumps({"songId": song_id, "userAddress": user, "ts": ts}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-room-unrevoke-ts": str(ts),
                "x-room-unrevoke-sig": _sign_control("unrevoke", ts),
            },
            method="POST",
        )
        with urllib.request.urlopen(ok_unrevoke, timeout=3) as resp:
            unrev_body = _json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert unrev_body["unrevoked"] is True
            assert unrev_body["wasRevoked"] is True
        assert revocations.is_revoked(song_id, user) is False

        # Re-invited collaborator can authenticate again!
        with urllib.request.urlopen(connect_req, timeout=3) as resp:
            assert resp.status == 200

        # End event untracks cleanly without requiring JWT
        end_req = urllib.request.Request(
            f"{base}/auth",
            data=_json.dumps({"id": "sess-quic-01", "event": "end"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(end_req, timeout=3) as resp:
            assert resp.status == 200
    finally:
        gate_srv.shutdown()
        gate_srv.server_close()
        internal_srv.shutdown()
        internal_srv.server_close()


def test_safe_hsvc_loader_replaces_from_package_and_blocks_unsafe_pickle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Source checks: ZERO HSVCGenerator.from_package remaining in refenc.py or pretrain.py
    refenc_src = (TRAIN_DIR / "refenc.py").read_text(encoding="utf-8")
    pretrain_src = (TRAIN_DIR / "pretrain.py").read_text(encoding="utf-8")
    assert "from_package(" not in refenc_src
    assert "from_package(" not in pretrain_src
    assert "load_hsvc_generator_safe" in refenc_src
    assert "load_hsvc_generator_safe" in pretrain_src
    assert "weights_only=True" in refenc_src
    assert "safe_globals" in refenc_src

    try:
        import torch as real_torch
    except ImportError:
        real_torch = None

    class _StubConfig:
        def __init__(self, hidden: int = 4) -> None:
            self.hidden = hidden

    if real_torch is not None:
        class _StubGenerator(real_torch.nn.Module):
            def __init__(self, cfg: _StubConfig) -> None:
                super().__init__()
                self.config = cfg
                self.w = real_torch.nn.Parameter(real_torch.zeros(cfg.hidden))

        torch_mod = real_torch
    else:
        class _FakeTensor:
            def __init__(self, values: list[float]) -> None:
                self.values = list(values)

        class _StubGenerator:
            def __init__(self, cfg: _StubConfig) -> None:
                self.config = cfg
                self.loaded_state: dict[str, Any] = {}
                self.strict_used = False
                self.device = "cpu"
                self.eval_called = False

            def load_state_dict(self, sd: dict[str, Any], strict: bool = True) -> None:
                self.loaded_state = dict(sd)
                self.strict_used = bool(strict)

            def to(self, dev: str) -> "_StubGenerator":
                self.device = dev
                return self

            def eval(self) -> "_StubGenerator":
                self.eval_called = True
                return self

        load_log: list[dict[str, Any]] = []
        safe_globals_log: list[list[Any]] = []
        saved_pkgs: dict[str, Any] = {}

        class _SafeCtx:
            def __init__(self, types_list: list[Any]) -> None:
                self.types_list = list(types_list)

            def __enter__(self) -> None:
                safe_globals_log.append(self.types_list)

            def __exit__(self, *_a: Any) -> bool:
                return False

        def _fake_load(path: str, map_location: str = "cpu", weights_only: bool = False) -> Any:
            load_log.append({"path": path, "map_location": map_location, "weights_only": weights_only})
            if not weights_only:
                raise AssertionError("load_hsvc_generator_safe must always pass weights_only=True")
            pkg = saved_pkgs[path]
            if isinstance(pkg, dict) and pkg.get("__unsafe_pickle__"):
                raise RuntimeError("Weights only load failed: unsupported global")
            return pkg

        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = _FakeTensor  # type: ignore[attr-defined]
        torch_mod.load = _fake_load  # type: ignore[attr-defined]
        torch_mod.serialization = types.SimpleNamespace(safe_globals=_SafeCtx)  # type: ignore[attr-defined]
        torch_nn = types.ModuleType("torch.nn")
        torch_nn_f = types.ModuleType("torch.nn.functional")
        torch_utils = types.ModuleType("torch.utils")
        torch_utils_data = types.ModuleType("torch.utils.data")
        torch_utils_data.DataLoader = object  # type: ignore[attr-defined]
        torch_utils_data.Dataset = object  # type: ignore[attr-defined]
        torch_utils_data.WeightedRandomSampler = object  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch", torch_mod)
        monkeypatch.setitem(sys.modules, "torch.nn", torch_nn)
        monkeypatch.setitem(sys.modules, "torch.nn.functional", torch_nn_f)
        monkeypatch.setitem(sys.modules, "torch.utils", torch_utils)
        monkeypatch.setitem(sys.modules, "torch.utils.data", torch_utils_data)
        monkeypatch.setitem(sys.modules, "numpy", types.ModuleType("numpy"))

    hsvc_mod = types.ModuleType("hsvc")
    hsvc_vc = types.ModuleType("hsvc.vc")
    hsvc_model = types.ModuleType("hsvc.vc.model")
    hsvc_model.HSVCConfig = _StubConfig  # type: ignore[attr-defined]
    hsvc_model.HSVCGenerator = _StubGenerator  # type: ignore[attr-defined]
    hsvc_prepare = types.ModuleType("hsvc.vc.prepare")
    hsvc_prepare.feat_path_for = lambda *a, **k: ""  # type: ignore[attr-defined]
    hsvc_pretrain = types.ModuleType("hsvc.vc.pretrain")
    hsvc_pretrain.linear_upsample_content = lambda x, n: x  # type: ignore[attr-defined]
    hsvc_pretrain.load_content_50hz = lambda d: d  # type: ignore[attr-defined]
    hsvc_spk = types.ModuleType("hsvc.vc.speaker_encoder")
    hsvc_spk.HSVCReferenceEncoder = object  # type: ignore[attr-defined]
    hsvc_spk.HSVCReferenceEncoderConfig = object  # type: ignore[attr-defined]
    hsvc_voc = types.ModuleType("hsvc.vocoder")
    hsvc_losses = types.ModuleType("hsvc.vocoder.losses")
    hsvc_losses.HSVCLoss = object  # type: ignore[attr-defined]
    audio_stub = types.ModuleType("audio")
    audio_stub.read_audio = lambda *a, **k: None  # type: ignore[attr-defined]
    audio_stub.resample_audio = lambda *a, **k: None  # type: ignore[attr-defined]

    for name, mod in (
        ("hsvc", hsvc_mod),
        ("hsvc.vc", hsvc_vc),
        ("hsvc.vc.model", hsvc_model),
        ("hsvc.vc.prepare", hsvc_prepare),
        ("hsvc.vc.pretrain", hsvc_pretrain),
        ("hsvc.vc.speaker_encoder", hsvc_spk),
        ("hsvc.vocoder", hsvc_voc),
        ("hsvc.vocoder.losses", hsvc_losses),
        ("audio", audio_stub),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    refenc = _load_module("refenc_safe_loader_test", TRAIN_DIR / "refenc.py")

    good_ckpt = tmp_path / "good_hsvc.pth"
    evil_ckpt = tmp_path / "evil_hsvc.pth"
    if real_torch is not None:
        real_torch.save(
            {
                "config": {"hidden": 4},
                "model": {"w": real_torch.tensor([1.0, 2.0, 3.0, 4.0])},
                "speaker_map": {"spk_a": 0},
            },
            str(good_ckpt),
        )
        loaded, spk_map = refenc.load_hsvc_generator_safe(good_ckpt, device="cpu")
        assert real_torch.allclose(loaded.w.detach(), real_torch.tensor([1.0, 2.0, 3.0, 4.0]))
        assert spk_map == {"spk_a": 0}

        class _EvilPickle:
            def __reduce__(self):
                return (eval, ("1 + 1",))

        real_torch.save({"config": {"hidden": 4}, "evil": _EvilPickle()}, str(evil_ckpt))
        with pytest.raises(Exception):
            refenc.load_hsvc_generator_safe(evil_ckpt, device="cpu")
    else:
        good_ckpt.write_bytes(b"stub")
        evil_ckpt.write_bytes(b"stub")
        saved_pkgs[str(good_ckpt)] = {
            "config": {"hidden": 4},
            "model": {"w": torch_mod.Tensor([1.0, 2.0, 3.0, 4.0])},
            "speaker_map": {"spk_a": 0},
        }
        saved_pkgs[str(evil_ckpt)] = {"__unsafe_pickle__": True}

        loaded, spk_map = refenc.load_hsvc_generator_safe(good_ckpt, device="cpu")
        assert loaded.strict_used is True
        assert loaded.eval_called is True
        assert loaded.loaded_state["w"].values == [1.0, 2.0, 3.0, 4.0]
        assert spk_map == {"spk_a": 0}
        assert load_log[-1]["weights_only"] is True
        assert safe_globals_log[-1] == [_StubConfig]

        with pytest.raises(RuntimeError):
            refenc.load_hsvc_generator_safe(evil_ckpt, device="cpu")


def test_worker_bit_exact_repaint_splice_and_payload_propagation():
    import math as _math

    gm_path = OVERLAY_DIR / "acestep" / "core" / "generation" / "handler" / "generate_music.py"
    gm_src = gm_path.read_text(encoding="utf-8")
    tree = ast.parse(gm_src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_apply_bit_exact_repaint_splice")

    # Watermark executes before bit-exact splice in generate_music.py and propagates worker_spliced
    assert gm_src.index("watermarked_in_splice = True") < gm_src.index("pred_wavs = _apply_bit_exact_repaint_splice(")
    assert 'result.setdefault("extra_outputs", {})["worker_spliced"] = True' in gm_src

    try:
        import torch as real_torch
    except ImportError:
        real_torch = None

    if real_torch is not None:
        ns: dict[str, Any] = {"torch": real_torch, "Any": Any}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(gm_path), "exec"), ns)
        splice_fn = ns["_apply_bit_exact_repaint_splice"]

        sr = 48000
        total_samples = sr * 3
        real_torch.manual_seed(7)
        src = real_torch.randn((1, 2, total_samples), dtype=real_torch.float32) * 0.4
        pred = real_torch.randn((1, 2, total_samples), dtype=real_torch.float32) * 0.4
        spliced = splice_fn(
            pred_wavs=pred,
            src_wavs=src,
            repainting_starts=[1.0],
            repainting_ends=[2.0],
            sample_rate=sr,
            crossfade_duration=0.025,
        )
        start_idx, end_idx, cf = sr * 1, sr * 2, int(round(0.025 * sr))
        assert float((spliced[:, :, :start_idx] - src[:, :, :start_idx]).abs().max().item()) == 0.0
        assert float((spliced[:, :, end_idx:] - src[:, :, end_idx:]).abs().max().item()) == 0.0
        assert float((spliced[:, :, start_idx + cf : end_idx - cf] - pred[:, :, start_idx + cf : end_idx - cf]).abs().max().item()) == 0.0
    else:
        # Pure-Python mini-tensor executing the exact compiled AST of _apply_bit_exact_repaint_splice!
        class _MiniVec:
            def __init__(self, vals: list[float]) -> None:
                self.vals = [float(v) for v in vals]

            def __add__(self, other: Any) -> "_MiniVec":
                if isinstance(other, _MiniVec):
                    return _MiniVec([a + b for a, b in zip(self.vals, other.vals)])
                return _MiniVec([a + float(other) for a in self.vals])

            def __radd__(self, other: float) -> "_MiniVec":
                return self.__add__(other)

            def __rsub__(self, other: float) -> "_MiniVec":
                return _MiniVec([float(other) - a for a in self.vals])

            def __mul__(self, other: Any) -> "_MiniVec":
                if isinstance(other, _MiniVec):
                    return _MiniVec([a * b for a, b in zip(self.vals, other.vals)])
                return _MiniVec([a * float(other) for a in self.vals])

            def __rmul__(self, other: float) -> "_MiniVec":
                return self.__mul__(other)

            def __truediv__(self, other: float) -> "_MiniVec":
                return _MiniVec([a / float(other) for a in self.vals])

        class _Mini2D:
            def __init__(self, rows: list[list[float]]) -> None:
                self.rows = [list(r) for r in rows]
                self.device = "cpu"
                self.dtype = "float32"

            @property
            def shape(self) -> tuple[int, int]:
                return (len(self.rows), len(self.rows[0]) if self.rows else 0)

            def __getitem__(self, key: tuple[Any, slice]) -> "_Mini2D":
                _, col_slice = key
                return _Mini2D([r[col_slice] for r in self.rows])

            def __setitem__(self, key: tuple[Any, slice], val: "_Mini2D") -> None:
                _, col_slice = key
                for r, vr in zip(self.rows, val.rows):
                    r[col_slice] = list(vr)

            def __mul__(self, vec: _MiniVec) -> "_Mini2D":
                return _Mini2D([[a * b for a, b in zip(r, vec.vals)] for r in self.rows])

            def __add__(self, other: "_Mini2D") -> "_Mini2D":
                return _Mini2D([[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(self.rows, other.rows)])

        class _Mini3D:
            def __init__(self, items: list[_Mini2D]) -> None:
                self.items = items
                self.device = "cpu"
                self.dtype = "float32"

            def dim(self) -> int:
                return 3

            @property
            def shape(self) -> tuple[int, int, int]:
                c, t = self.items[0].shape
                return (len(self.items), c, t)

            def to(self, **_kw: Any) -> "_Mini3D":
                return self

            def __getitem__(self, idx: int) -> _Mini2D:
                return self.items[idx]

        mini_torch = types.SimpleNamespace(
            Tensor=object,
            zeros=lambda shape, **_kw: _Mini2D([[0.0] * shape[1] for _ in range(shape[0])]),
            arange=lambda n, **_kw: _MiniVec([float(i) for i in range(n)]),
            cos=lambda vec: _MiniVec([_math.cos(v) for v in vec.vals]),
            stack=lambda items, dim=0: _Mini3D(items),
        )
        ns = {"torch": mini_torch, "Any": Any}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(gm_path), "exec"), ns)
        splice_fn = ns["_apply_bit_exact_repaint_splice"]

        sr = 1000
        total = 3000
        src = _Mini3D([_Mini2D([[0.25 + (i % 7) * 0.01 for i in range(total)], [-0.3 + (i % 5) * 0.02 for i in range(total)]])])
        pred = _Mini3D([_Mini2D([[0.8 - (i % 9) * 0.03 for i in range(total)], [0.6 - (i % 4) * 0.05 for i in range(total)]])])
        out = splice_fn(
            pred_wavs=pred,
            src_wavs=src,
            repainting_starts=[1.0],
            repainting_ends=[2.0],
            sample_rate=sr,
            crossfade_duration=0.025,
        )
        # Bit-exact 0.0 diff on untouched [0..1000) and [2000..3000)
        for ch in range(2):
            assert out[0].rows[ch][:1000] == src[0].rows[ch][:1000]
            assert out[0].rows[ch][2000:] == src[0].rows[ch][2000:]
            assert out[0].rows[ch][1025:1975] == pred[0].rows[ch][1025:1975]
            # Interior cosine crossfade strictly inside [1000..1025) and [1975..2000)
            assert out[0].rows[ch][1012] != src[0].rows[ch][1012]
            assert out[0].rows[ch][1012] != pred[0].rows[ch][1012]

    jrp_mod = _load_module("job_result_payload_w3_test", OVERLAY_DIR / "acestep" / "api" / "job_result_payload.py")
    lcu_mod = _load_module("local_cache_updates_w3_test", OVERLAY_DIR / "acestep" / "api" / "jobs" / "local_cache_updates.py")

    fake_res = types.SimpleNamespace(
        audios=[{"path": "/tmp/a.wav", "params": {"seed": 1}}],
        extra_outputs={"lm_metadata": {}, "worker_loudness_matched": True, "worker_spliced": True, "time_costs": {}},
        status_message="ok",
    )
    fake_params = types.SimpleNamespace(
        cot_bpm=120,
        cot_duration=3,
        cot_keyscale="C major",
        cot_timesignature="4/4",
        caption="test",
        lyrics="",
    )
    payload = jrp_mod.build_generation_success_response(
        result=fake_res,
        params=fake_params,
        bpm=120,
        audio_duration=3,
        key_scale="C major",
        time_signature="4/4",
        original_prompt="test",
        original_lyrics="",
        inference_steps=8,
        path_to_audio_url=lambda p: p,
        build_generation_info=lambda **k: "info",
        lm_model_name="lm",
        dit_model_name="dit",
    )
    assert payload["metas"]["worker_loudness_matched"] is True
    assert payload["metas"]["worker_spliced"] is True

    cached_items: dict[str, Any] = {}

    class _FakeCache:
        def set(self, k: str, v: Any, ex: int = 0) -> None:
            cached_items[k] = v

    class _FakeStore:
        def get(self, _jid: str) -> None:
            return None

    lcu_mod.update_local_cache(_FakeCache(), _FakeStore(), "job-1", payload, "succeeded", lambda _s: 1, "res:", 60)
    assert cached_items["res:job-1"][0]["metas"]["worker_spliced"] is True
    assert cached_items["res:job-1"][0]["metas"]["worker_loudness_matched"] is True


def test_retrain_ddp_sync_barriers_and_all_reduce_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    common = _load_module("retrain_common_ddp_test", RETRAIN_DIR / "common.py")

    # 1. Single-GPU (world_size=1): 100% no-op without torch.distributed initialized
    budget1 = common.SliceBudget(max_wall_sec=0)
    assert budget1.should_stop(world_size=1) is False
    common.ddp_barrier(world_size=1)

    saved_records: dict[str, Any] = {}

    def _stub_save(state: dict[str, Any], path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(state.get("step", 0)), encoding="utf-8")
        saved_records[str(path)] = state
        return path

    def _stub_load(path: Path) -> Optional[dict[str, Any]]:
        return saved_records.get(str(path))

    monkeypatch.setattr(common, "save_checkpoint_atomic", _stub_save)
    monkeypatch.setattr(common, "load_checkpoint_safe", _stub_load)

    ckpt1 = tmp_path / "single.pt"
    common.ddp_save_checkpoint_atomic({"step": 5}, ckpt1, is_main=True, world_size=1)
    assert ckpt1.is_file()
    restored1 = common.ddp_restore_resume_checkpoint(None, "prefix", ckpt1, is_main=True, world_size=1)
    assert restored1 == {"step": 5}

    # 2. Multi-GPU (world_size=2): mock torch.distributed collectives to verify all_reduce(MAX) + barriers
    barrier_calls: list[str] = []
    all_reduce_calls: list[Any] = []

    class _FakeFlag:
        def __init__(self, vals: list[int]) -> None:
            self.val = int(vals[0])

        def fill_(self, v: int) -> None:
            self.val = int(v)

        def item(self) -> int:
            return self.val

    reduce_max = object()

    def _fake_all_reduce(tensor: Any, op: Any = None) -> None:
        all_reduce_calls.append(op)
        # Simulate rank 0 requesting stop while rank 1 had local_stop=0 -> MAX yields 1
        tensor.fill_(1)

    fake_dist = types.ModuleType("torch.distributed")
    fake_dist.is_available = lambda: True  # type: ignore[attr-defined]
    fake_dist.is_initialized = lambda: True  # type: ignore[attr-defined]
    fake_dist.get_backend = lambda: "gloo"  # type: ignore[attr-defined]
    fake_dist.barrier = lambda: barrier_calls.append("barrier")  # type: ignore[attr-defined]
    fake_dist.all_reduce = _fake_all_reduce  # type: ignore[attr-defined]
    fake_dist.ReduceOp = types.SimpleNamespace(MAX=reduce_max)  # type: ignore[attr-defined]

    fake_torch = types.ModuleType("torch")
    fake_torch.int32 = "int32"  # type: ignore[attr-defined]
    fake_torch.device = lambda d, *_a: str(d)  # type: ignore[attr-defined]
    fake_torch.tensor = lambda vals, **_kw: _FakeFlag(vals)  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, current_device=lambda: 0)  # type: ignore[attr-defined]
    fake_torch.distributed = fake_dist  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)

    budget_rank1 = common.SliceBudget(max_wall_sec=0)
    assert budget_rank1.should_handoff() is False
    assert budget_rank1.should_stop(world_size=2, device="cpu") is True
    assert all_reduce_calls == [reduce_max]

    barrier_calls.clear()
    ckpt2 = tmp_path / "ddp.pt"
    common.ddp_save_checkpoint_atomic({"step": 10}, ckpt2, is_main=True, world_size=2)
    assert len(barrier_calls) == 2  # entry + exit barrier around rank-0 save

    barrier_calls.clear()
    loaded_rank1 = common.ddp_restore_resume_checkpoint(None, "prefix", ckpt2, is_main=False, world_size=2)
    assert loaded_rank1 == {"step": 10}
    assert len(barrier_calls) == 2  # barrier after rank-0 download + barrier after non-main load

    # 3. Verify all 6 trainers wire the shared DRY DDP sync helpers
    for name in ("msst.py", "beat.py", "skey.py", "muscriptor.py", "livesynth.py", "speaker.py"):
        src = (RETRAIN_DIR / name).read_text(encoding="utf-8")
        assert "ddp_restore_resume_checkpoint(" in src, f"Missing DDP resume barrier in {name}"
        assert "ddp_save_checkpoint_atomic(" in src, f"Missing DDP save barrier in {name}"
        assert "budget.should_stop(" in src, f"Missing DDP all_reduce stop sync in {name}"
        assert "ddp_barrier(" in src, f"Missing DDP eval barrier in {name}"


def test_cancel_context_background_watcher_nonblocking(caplog: pytest.LogCaptureFixture):
    cancel_mod = _load_module("acestep_cancel_nonblocking_test", OVERLAY_DIR / "acestep" / "api" / "http" / "cancel.py")
    job_id = "job-pass-a-nonblocking-cancel"
    cancel_mod.clear_cancelled(job_id)

    poll_calls = {"count": 0}
    trigger_remote = threading.Event()

    class _SlowValkeyClient:
        def exists(self, key: str) -> int:
            poll_calls["count"] += 1
            time.sleep(0.10)  # Simulate 100ms Aiven Valkey RTT
            if poll_calls["count"] == 1:
                raise RuntimeError("transient valkey blip")
            return 1 if trigger_remote.is_set() else 0

    store = types.SimpleNamespace(client=_SlowValkeyClient(), namespace="worker")

    with caplog.at_level("WARNING"):
        with cancel_mod.cancel_context(store, job_id, poll_interval_sec=0.02) as check:
            t0 = time.perf_counter()
            for _ in range(300):
                assert check() is False
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert elapsed_ms < 20.0, f"300 consecutive _check() calls took {elapsed_ms:.2f}ms (must be < 20ms)"

            trigger_remote.set()
            detect_start = time.perf_counter()
            detected = False
            while (time.perf_counter() - detect_start) < 0.30:
                if check():
                    detected = True
                    break
                time.sleep(0.005)
            detect_ms = (time.perf_counter() - detect_start) * 1000.0
            assert detected is True, "Remote Valkey cancellation was not detected within 300ms"
            assert detect_ms < 300.0, f"Remote cancel detection took {detect_ms:.1f}ms (must be < 300ms)"

    assert any("Background Valkey cancel poll failed" in rec.message for rec in caplog.records)
    cancel_mod.clear_cancelled(job_id)


def test_bit_exact_16bit_repaint_splice_zero_lsb_untouched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from array import array
    import io
    import math
    import sys
    import wave

    audio_utils = _load_module("acestep_audio_utils_exact_test", OVERLAY_DIR / "acestep" / "audio_utils.py")
    gm_src = (OVERLAY_DIR / "acestep" / "core" / "generation" / "handler" / "generate_music.py").read_text(encoding="utf-8")
    tree = ast.parse(gm_src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_apply_bit_exact_repaint_splice")
    assert fn_node.name == "_apply_bit_exact_repaint_splice"
    assert "arm_exact_pcm16_save(" in gm_src
    assert "worker_exact_pcm16" in gm_src

    sr = 48000
    frames = sr // 2  # 0.5s stereo 16-bit PCM WAV (24,000 frames)
    src_tc: list[list[int]] = []
    for i in range(frames):
        t_sec = i / sr
        l_val = int(round(math.sin(2.0 * math.pi * 440.0 * t_sec) * 28000.0))
        r_val = int(round(math.cos(2.0 * math.pi * 660.0 * t_sec) * 28000.0))
        src_tc.append([l_val, r_val])
    # Exercise exact int16 boundary values (-32768, 0, 32767) in untouched pre and post regions.
    src_tc[0] = [-32768, 32767]
    src_tc[1] = [0, -1]
    src_tc[2] = [32767, -32768]
    src_tc[-3] = [-32768, 12345]
    src_tc[-2] = [0, -12345]
    src_tc[-1] = [32767, -32768]

    src_path = tmp_path / "source_pcm16.wav"
    audio_utils.write_audio_array(src_path, src_tc, sample_rate=sr, audio_format="wav", channels_first=False)
    info = audio_utils.read_audio_info(src_path)
    assert info.bits_per_sample == 16 and info.subtype == "PCM_16" and info.samplerate == sr

    # Decode to float32 (exact int16 * 1/32768) and splice interior [0.15s..0.35s] with 20ms crossfade.
    decoded_tc, decoded_sr = audio_utils.read_audio_array(src_path, always_2d=True)
    assert decoded_sr == sr
    src_cf = [[float(decoded_tc[f][c]) for f in range(frames)] for c in range(2)]
    pred_cf = [
        [0.4 * math.sin(2.0 * math.pi * 1200.0 * (f / sr)) for f in range(frames)],
        [-0.4 * math.sin(2.0 * math.pi * 1200.0 * (f / sr)) for f in range(frames)],
    ]

    start_idx = int(round(0.15 * sr))
    end_idx = int(round(0.35 * sr))
    cf = int(round(0.02 * sr))
    spliced_cf = [list(src_cf[0]), list(src_cf[1])]
    for c in range(2):
        for f in range(start_idx, end_idx):
            spliced_cf[c][f] = pred_cf[c][f]
        for k in range(cf):
            w = 0.5 * (1.0 - math.cos(math.pi * (k / max(1, cf - 1))))
            spliced_cf[c][start_idx + k] = src_cf[c][start_idx + k] * (1.0 - w) + pred_cf[c][start_idx + k] * w
            spliced_cf[c][end_idx - cf + k] = pred_cf[c][end_idx - cf + k] * (1.0 - w) + src_cf[c][end_idx - cf + k] * w

    # Simulate dsp.encode_wav injecting ±1 LSB TPDF dither (the exact DEF-08 failure mode).
    dither_calls = {"count": 0}

    class _DitheringDsp:
        def encode_wav(self, ch_first_f32: Any, sample_rate: int = 48000, bit_depth: int = 16) -> bytes:
            dither_calls["count"] += 1
            # Return minimal valid WAV so non-spliced save completes and increments dither_calls.
            out_tc = [[float(ch_first_f32[c][f]) + (1.0 / 32768.0) for c in range(2)] for f in range(frames)]
            pcm_bytes, n_frames, n_ch = audio_utils._pack_pcm16_payload(out_tc)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(n_ch)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm_bytes)
            return buf.getvalue()

    monkeypatch.setattr(audio_utils, "_try_import_dsp", lambda: _DitheringDsp())
    audio_utils.clear_exact_pcm16_save()
    audio_utils.arm_exact_pcm16_save(1, sr)

    saver = audio_utils.AudioSaver(default_format="wav")
    out_path = Path(saver.save_audio(spliced_cf, tmp_path / "edited_pcm16.wav", sample_rate=sr, format="wav", channels_first=True))
    assert dither_calls["count"] == 0, "Bit-exact PCM16 splice save must bypass TPDF dithering"

    with wave.open(str(out_path), "rb") as wf:
        assert wf.getsampwidth() == 2
        assert wf.getnchannels() == 2
        assert wf.getframerate() == sr
        raw_pcm = array("h")
        raw_pcm.frombytes(wf.readframes(wf.getnframes()))
        if sys.byteorder != "little":
            raw_pcm.byteswap()

    max_pre_diff = 0
    for f in range(start_idx):
        for c in range(2):
            diff = abs(raw_pcm[f * 2 + c] - src_tc[f][c])
            if diff > max_pre_diff:
                max_pre_diff = diff
    max_post_diff = 0
    for f in range(end_idx, frames):
        for c in range(2):
            diff = abs(raw_pcm[f * 2 + c] - src_tc[f][c])
            if diff > max_post_diff:
                max_post_diff = diff

    assert max_pre_diff == 0, f"Untouched pre-region drifted by {max_pre_diff} LSB (expected 0 / -inf dBFS)"
    assert max_post_diff == 0, f"Untouched post-region drifted by {max_post_diff} LSB (expected 0 / -inf dBFS)"

    # Verify repainted interior contains new audio cleanly.
    mid_start = start_idx + cf + 100
    mid_end = end_idx - cf - 100
    sq_sum = 0.0
    n_samples = 0
    for f in range(mid_start, mid_end):
        for c in range(2):
            delta = float(raw_pcm[f * 2 + c] - src_tc[f][c])
            sq_sum += delta * delta
            n_samples += 1
    mid_diff_rms = math.sqrt(sq_sum / max(1, n_samples))
    assert mid_diff_rms > 1000.0, f"Repainted interior RMS diff too small: {mid_diff_rms:.1f}"

    # Subsequent normal (non-spliced) save must still use dsp.encode_wav dithering.
    saver.save_audio(pred_cf, tmp_path / "normal_gen.wav", sample_rate=sr, format="wav", channels_first=True)
    assert dither_calls["count"] == 1


def test_pb01_pb03_worker_flac16_peaks_hybrid_warmup_and_cancel_poll(worker_overlay, tmp_path, monkeypatch):
    """PB-01 & PB-03: 16-bit FLAC encoding, 512-bin bipolar peaks, hybrid vocal exclusion, VAE batch 1+2 warmup, 0.05s cancel poll."""
    import math
    import numpy as np

    audio_utils = _load_module("acestep_audio_utils_pb01_test", OVERLAY_DIR / "acestep" / "audio_utils.py")
    cancel_mod = _load_module("acestep_cancel_pb03_test", OVERLAY_DIR / "acestep" / "api" / "http" / "cancel.py")
    qrs_mod = _load_module("acestep_qrs_pb01_test", OVERLAY_DIR / "acestep" / "api" / "http" / "query_result_service.py")
    sep_mod = _load_module("acestep_separate_pb01_test", OVERLAY_DIR / "acestep" / "api" / "http" / "separate.py")

    # 1. PB-01: write_audio_array forwards bit_depth=16 to dsp.encode_flac with channels-first (2, T) shape.
    captured_flac: dict[str, Any] = {}

    class _CaptureDsp:
        def encode_flac(self, ch_first: Any, sample_rate: int, bit_depth: int = 24) -> bytes:
            captured_flac["shape"] = tuple(ch_first.shape) if hasattr(ch_first, "shape") else (len(ch_first), len(ch_first[0]))
            captured_flac["sr"] = sample_rate
            captured_flac["bit_depth"] = bit_depth
            return b"fLaC\x00\x00\x00\x22" + b"\x00" * 34

    monkeypatch.setattr(audio_utils, "_try_import_dsp", lambda: _CaptureDsp())
    sr = 48000
    t = np.arange(4800, dtype=np.float32) / float(sr)
    stereo_tc = np.stack([0.6 * np.sin(2.0 * np.pi * 440.0 * t), -0.5 * np.cos(2.0 * np.pi * 220.0 * t)], axis=1)
    out_flac = audio_utils.write_audio_array(tmp_path / "stem.flac", stereo_tc, sample_rate=sr, audio_format="flac", bit_depth=16)
    assert out_flac.suffix == ".flac"
    assert out_flac.read_bytes().startswith(b"fLaC")
    assert captured_flac["shape"] == (2, 4800)
    assert captured_flac["sr"] == 48000
    assert captured_flac["bit_depth"] == 16

    # 2. PB-01: _compute_stem_peaks produces exact 512-bin bipolar peaks matching editing/audio.ts.
    t1 = np.arange(sr, dtype=np.float32) / float(sr)
    sig1 = np.stack([0.75 * np.sin(2.0 * np.pi * 220.0 * t1), -0.65 * np.sin(2.0 * np.pi * 330.0 * t1)], axis=1)
    peaks = sep_mod._compute_stem_peaks(sig1, sr, bins=512, channels_first=False)
    assert len(peaks["mins"]) == 512 and len(peaks["maxs"]) == 512
    assert math.isclose(peaks["duration"], 1.0, abs_tol=1e-3)
    assert max(peaks["maxs"]) >= 0.60 and min(peaks["mins"]) <= -0.60

    # 3. PB-01: query_result_service forwards top-level peaks alongside stems on succeeded separation records.
    rec = types.SimpleNamespace(
        job_id="sep-qrs-1",
        status="succeeded",
        result={
            "audio_paths": ["/tmp/v.flac"],
            "stems": {"vocals": "/v1/audio?path=/tmp/v.flac"},
            "peaks": {"vocals": peaks},
            "metas": {"separator": "htdemucs"},
        },
        error=None,
        created_at=100.0,
        progress=1.0,
        stage="ready",
        progress_text="ready",
        env="production",
    )
    items = qrs_mod.collect_query_results(
        ["sep-qrs-1"],
        None,
        types.SimpleNamespace(get=lambda _id: rec),
        lambda s: 1 if s == "succeeded" else 0,
        "res:",
        3600,
        lambda: "",
    )
    assert items[0]["status"] == 1
    assert items[0]["stems"] == {"vocals": "/v1/audio?path=/tmp/v.flac"}
    assert items[0]["peaks"] == {"vocals": peaks}

    # 4. PB-01: hybrid mode skips discarded Demucs vocals via exclude_stems={"vocals"} and defaults to FLAC.
    sep_src = (OVERLAY_DIR / "acestep" / "api" / "http" / "separate.py").read_text(encoding="utf-8")
    assert 'exclude_stems={"vocals"}' in sep_src
    assert sep_mod.IsolateRequest(src_audio_path="a.wav").audio_format == "flac"

    # 5. PB-03: Valkey cancel poll tightened to 0.05s and VAE warms both batch 1 and batch 2 ([1,64,1500], [2,64,1500]).
    assert cancel_mod._DEFAULT_REMOTE_POLL_INTERVAL_SEC == pytest.approx(0.05)
    kernels_src = (OVERLAY_DIR / "acestep" / "api" / "kernels.py").read_text(encoding="utf-8")
    smi_src = (OVERLAY_DIR / "acestep" / "api" / "startup_model_init.py").read_text(encoding="utf-8")
    assert "for latent_len in (chunk_size, 1500):" in kernels_src and "for bsz in (1, 2):" in kernels_src
    assert "for bsz in (1, 2):" in smi_src and "(bsz, 64, 1500)" in smi_src


def test_h2_video_dockerfile_flux3_license_comment_and_realesrgan_sha256():
    """H2: video/Dockerfile retains flux-3-image-klein, documents FLUX Kommunity License v1.0, and enforces SHA-256 checks on RealESRGAN."""
    df_src = (VIDEO_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "flux-3-image-klein" in df_src
    assert "FLUX Kommunity License v1.0" in df_src
    assert "official Apache-2.0" not in df_src
    assert "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292  /app/weights/realesr-general-x4v3.pth" in df_src
    assert "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca  /app/weights/realesr-general-wdn-x4v3.pth" in df_src
    assert "sha256sum -c -" in df_src


def test_h3_f6_clean_inworld_reroute_duality_block_and_clean_room_only(worker_overlay, tmp_path, monkeypatch):
    """BE-08 / H3 & F6: clean.py routes isolate_lead=True strictly to MIT BS-RoFormer (never inworld/duality), keeps denoise=True on inworld, blocks duality_kara2, and ACESTEP_CLEAN_ROOM_ONLY=true fails closed."""
    from fastapi import HTTPException
    import numpy as np

    clean_src = (OVERLAY_DIR / "acestep" / "api" / "http" / "clean.py").read_text(encoding="utf-8")
    assert "duality" not in clean_src.lower()
    assert "from acestep.api.http.duality" not in clean_src
    assert "poll_sec=0.25" not in clean_src
    assert "poll_sec=0.05" in clean_src

    sep_mod = _load_module("acestep_separate_h3f6_test", OVERLAY_DIR / "acestep" / "api" / "http" / "separate.py")
    monkeypatch.setitem(sys.modules, "acestep.api.http.separate", sep_mod)
    clean_mod = _load_module("acestep_clean_h3f6_test", OVERLAY_DIR / "acestep" / "api" / "http" / "clean.py")

    # 1. BE-08 / H3: isolate_lead=True, denoise=False calls MIT _execute_bs_roformer (NEVER denoise_vocal) and cleans temp files.
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    stereo = np.stack([0.4 * np.sin(2.0 * np.pi * 240.0 * t), 0.4 * np.sin(2.0 * np.pi * 240.0 * t)], axis=1)
    audio_utils = _load_module("acestep.audio_utils", OVERLAY_DIR / "acestep" / "audio_utils.py")
    monkeypatch.setitem(sys.modules, "acestep.audio_utils", audio_utils)
    src_wav = audio_utils.write_audio_array(tmp_path / "voice.wav", stereo, sample_rate=sr, audio_format="wav")

    roformer_calls: list[tuple[str, str]] = []
    created_temp_stems: list[Path] = []

    def _fake_bs_roformer(temp_dir: Path, source: Path, job_id: str, stem_type: str, audio_format: str = "flac"):
        roformer_calls.append((stem_type, audio_format))
        voc_path = audio_utils.write_audio_array(
            temp_dir / f"{job_id}_vocals.wav",
            stereo * 0.85,
            sample_rate=sr,
            audio_format="wav",
        )
        created_temp_stems.append(voc_path)
        return {"status": "ready", "audio_paths": [str(voc_path)], "stems": {"vocals": str(voc_path)}}

    inworld_calls: list[int] = []
    monkeypatch.setattr(sep_mod, "_execute_bs_roformer", _fake_bs_roformer)
    monkeypatch.setattr(clean_mod, "denoise_vocal", lambda mono, in_sr: (inworld_calls.append(in_sr) or mono * 0.9))
    monkeypatch.setattr(
        clean_mod,
        "extract_swiftf0_100hz",
        lambda *_a, **_kw: (np.full(100, 240.0, dtype=np.float32), np.ones(100, dtype=np.float32)),
    )
    monkeypatch.setattr(clean_mod, "select_best_active_window", lambda mono, in_sr, max_duration_sec=15.0: mono)
    res = clean_mod._execute_clean(tmp_path, src_wav, "clean-h3", isolate_lead=True, denoise=False, audio_format="wav")
    assert res["status"] == "ready"
    assert roformer_calls == [("vocals", "wav")]
    assert inworld_calls == []
    assert created_temp_stems and not created_temp_stems[0].exists()

    # 1b. Speech denoise=True, isolate_lead=False routes strictly to inworld denoise_vocal (never bs_roformer).
    roformer_calls.clear()
    res_den = clean_mod._execute_clean(tmp_path, src_wav, "clean-den", isolate_lead=False, denoise=True, audio_format="wav")
    assert res_den["status"] == "ready"
    assert roformer_calls == []
    assert inworld_calls == [48000]

    # 2. H3: duality_kara2 fails closed HTTP 503 regardless of ACESTEP_CLEAN_ROOM_ONLY.
    for flag in ("false", "true"):
        monkeypatch.setenv("ACESTEP_CLEAN_ROOM_ONLY", flag)
        with pytest.raises(HTTPException) as exc_info:
            sep_mod._assert_model_allowed("duality_kara2")
        assert exc_info.value.status_code == 503
        assert "/" not in str(exc_info.value.detail)

    # 3. F6: ACESTEP_CLEAN_ROOM_ONLY=true blocks non-clean-room models with clean HTTP 503 while allowing msst_* models.
    monkeypatch.setenv("ACESTEP_CLEAN_ROOM_ONLY", "true")
    for legacy_model in ("htdemucs", "bs_roformer", "hybrid", "stems_cpp"):
        with pytest.raises(HTTPException) as exc_info:
            sep_mod._assert_model_allowed(legacy_model)
        assert exc_info.value.status_code == 503
        detail = str(exc_info.value.detail)
        assert "/" not in detail and "Traceback" not in detail and "gs://" not in detail
    for clean_room_model in ("6stem", "drum_kit", "dereverb", "debleed"):
        assert sep_mod._assert_model_allowed(clean_room_model) == clean_room_model

    # 4. F6 transition mode: ACESTEP_CLEAN_ROOM_ONLY=false permits htdemucs/bs_roformer (while keeping duality_kara2 blocked).
    monkeypatch.setenv("ACESTEP_CLEAN_ROOM_ONLY", "false")
    assert sep_mod._assert_model_allowed("htdemucs") == "htdemucs"
    assert sep_mod._assert_model_allowed("bs_roformer") == "bs_roformer"

    # 5. F6 startup_model_init.py honors ACESTEP_CLEAN_ROOM_ONLY before GCS staging & warmup.
    smi_src = (OVERLAY_DIR / "acestep" / "api" / "startup_model_init.py").read_text(encoding="utf-8")
    assert "ACESTEP_INIT_DUALITY" not in smi_src
    assert 'if clean_room_only' in smi_src
    assert 'if not clean_room_only and env_bool("ACESTEP_INIT_DEMUCS", True):' in smi_src
    assert 'if not clean_room_only and env_bool("ACESTEP_INIT_ROFORMER", True):' in smi_src


def test_r7_job_store_close_terminates_progress_flusher_cleanly(worker_overlay):
    """R7: _JobStore.close() cleanly shuts down _flush_progress_loop daemon without raising KeyError."""
    store_mod = _load_module("acestep_store_r7_test", OVERLAY_DIR / "acestep" / "api" / "jobs" / "store.py")

    class _FakeRedis:
        connection_pool = object()

        def ping(self) -> bool:
            return True

        def eval(self, *_args: Any, **_kwargs: Any) -> int:
            return 1

        def hset(self, *_args: Any, **_kwargs: Any) -> int:
            return 1

    store = store_mod._JobStore(client=_FakeRedis(), namespace="test-r7")
    assert store._flusher is not None and store._flusher.is_alive()
    store.close(timeout=1.5)
    assert not store._flusher.is_alive()
    # Second close is idempotent and never raises.
    store.close(timeout=0.5)


def test_msst_debleed_scale_faithfulness_and_paired_crop_lock(tmp_path):
    """Wave 3 debleed root-cause fix: unimodal positive-polarity cSDR+SI-SDR loss, paired mix_path aug lock, and convergence to high cSDR + SI-SDR."""
    import numpy as np
    import torch

    msst = _load_module("msst_debleed_fix_test", RETRAIN_DIR / "msst.py")
    sr = 48000
    n = sr // 2  # 0.5s stereo
    t = np.arange(n, dtype=np.float32) / float(sr)
    clean_np = np.stack([0.35 * np.sin(2.0 * np.pi * 440.0 * t), 0.30 * np.cos(2.0 * np.pi * 660.0 * t)], axis=0)
    bleed_np = np.stack([0.20 * np.sin(2.0 * np.pi * 110.0 * t), 0.20 * np.cos(2.0 * np.pi * 165.0 * t)], axis=0)
    mix_np = clean_np + bleed_np

    # 1. Negative-polarity sign-blind SI-SDR trap MUST be eliminated: inverted target gets <= 0 dB SI-SDR,
    #    and total loss is strictly unimodal at alpha == +1.0 (never lower at alpha == -0.31 or -1.0!).
    assert msst.compute_sisdr_db(-clean_np, clean_np) <= 0.0
    assert msst.compute_sisdr_db(clean_np, clean_np) > 50.0

    tgt = torch.from_numpy(clean_np).unsqueeze(0).unsqueeze(0)  # [1, 1, 2, T]
    mix_t = torch.from_numpy(mix_np).unsqueeze(0)  # [1, 2, T]
    losses: dict[float, float] = {}
    for alpha in (-1.0, -0.31, 0.0, 0.5, 1.0, 1.5, 2.31):
        pred = tgt * alpha
        total, _ = msst.compute_mimo_separator_loss(
            pred, tgt, mix_t, enforce_mixture_sum=False, mimo_weight=0.0, sdr_weight=0.5, sisdr_weight=0.1, wav_weight=2.0
        )
        losses[alpha] = float(total.item())
    for alpha, val in losses.items():
        if alpha != 1.0:
            assert losses[1.0] < val, f"Expected loss(1.0)={losses[1.0]:.4f} < loss({alpha})={val:.4f}"

    # 2. Paired mix_path crop loading MUST apply identical gain/polarity/L-R channel swap to clean & mix.
    import wave

    def _write_stereo_wav(p: Path, arr_ct: np.ndarray) -> None:
        pcm = np.clip(np.rint(arr_ct.T * 32767.0), -32768, 32767).astype("<i2")
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    clean_path = tmp_path / "clean.wav"
    mix_path = tmp_path / "mix.wav"
    _write_stereo_wav(clean_path, clean_np)
    _write_stereo_wav(mix_path, mix_np)

    ds_paired = msst.MultitrackStemDataset(
        items=[{"audio_path": str(clean_path), "mix_path": str(mix_path)}],
        stem_names=("clean",),
        mode="debleed",
        sample_rate=sr,
        chunk_sec=0.25,
        augment=True,
    )
    for _ in range(6):
        m_crop, t_crop, _ = ds_paired[0]
        # Exact pairing preserves (m_crop - t_crop) energy ratio and positive correlation with clean!
        clean_e = float((t_crop[0] ** 2).sum())
        dot = float((m_crop * t_crop[0]).sum())
        assert clean_e > 0.0 and dot > 0.5 * clean_e, f"Paired crop lost gain/polarity lock: dot={dot}, clean_e={clean_e}"

    # 3. Deterministic validation synthetic bleed never self-picks idx and is reproducible across calls.
    other_path = tmp_path / "other.wav"
    _write_stereo_wav(other_path, bleed_np)
    ds_val = msst.MultitrackStemDataset(
        items=[{"audio_path": str(clean_path)}, {"audio_path": str(other_path)}],
        stem_names=("clean",),
        mode="debleed",
        sample_rate=sr,
        chunk_sec=0.25,
        augment=False,
    )
    m_a, t_a, _ = ds_val[0]
    m_b, t_b, _ = ds_val[0]
    assert torch.allclose(m_a, m_b) and torch.allclose(t_a, t_b)
    # Must NOT have self-picked clean as bleed (residual m_a - t_a must correlate with other, not clean).
    res_np = (m_a - t_a[0]).numpy()
    assert float(np.linalg.norm(res_np)) > 1e-2

    # 4. End-to-end tiny-model optimization starting INSIDE the old alpha = -0.35 negative-polarity trap
    #    converges cleanly to BOTH high clean_sdr_db AND high clean_sisdr_db with scale ratio ~ +1.0!
    a_param = torch.nn.Parameter(torch.tensor(-0.35, dtype=torch.float32))
    b_param = torch.nn.Parameter(torch.tensor(0.20, dtype=torch.float32))
    opt = torch.optim.Adam([a_param, b_param], lr=0.05)
    bleed_t = torch.from_numpy(bleed_np).unsqueeze(0).unsqueeze(0)
    mix_4d = mix_t.unsqueeze(1)
    for _ in range(150):
        opt.zero_grad()
        pred = a_param * mix_4d + b_param * bleed_t
        loss, _ = msst.compute_mimo_separator_loss(
            pred, tgt, mix_t, enforce_mixture_sum=False, mimo_weight=0.0, sdr_weight=0.5, sisdr_weight=0.1, wav_weight=2.0
        )
        loss.backward()
        opt.step()

    final_pred = (a_param * mix_4d + b_param * bleed_t).detach()[0, 0].numpy()
    final_sdr = msst.compute_sdr_db(final_pred, clean_np)
    final_sisdr = msst.compute_sisdr_db(final_pred, clean_np)
    scale_ratio = float(np.sum(final_pred * clean_np) / max(float(np.sum(clean_np * clean_np)), 1e-12))
    assert final_sdr > 25.0, f"Expected high clean_sdr_db > 25 dB, got {final_sdr:.2f} dB"
    assert final_sisdr > 25.0, f"Expected high clean_sisdr_db > 25 dB, got {final_sisdr:.2f} dB"
    assert abs(scale_ratio - 1.0) < 0.02, f"Expected scale_ratio ~ 1.0, got {scale_ratio:.4f}"


def test_slice22_separate_demucs_batched_no_silent_fallback_and_sanitized_503(worker_overlay, tmp_path, monkeypatch):
    """P1-SLA-02 + #451: _separate_demucs_gpu_batched COLA+DC parity, preloaded_wav_44k always consumed without silent fallback, sanitized 503, and batch=16 Dockerfile."""
    from fastapi import HTTPException
    import numpy as np
    import torch

    sep_mod = _load_module("acestep_separate_slice22_test", OVERLAY_DIR / "acestep" / "api" / "http" / "separate.py")
    audio_utils = _load_module("acestep.audio_utils", OVERLAY_DIR / "acestep" / "audio_utils.py")
    monkeypatch.setitem(sys.modules, "acestep.audio_utils", audio_utils)

    # 1. worker/Dockerfile pins ACESTEP_ROFORMER_BATCH_SIZE="16"
    df_text = (WORKER_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert 'ACESTEP_ROFORMER_BATCH_SIZE="16"' in df_text

    # 2. Pre-admission _assert_model_ready returns sanitized 503 when MSST checkpoints are unstaged (zero path/file/GCS leaks)
    monkeypatch.setenv("ACESTEP_MSST_DIR", str(tmp_path / "empty_msst"))
    monkeypatch.setenv("ACESTEP_CLEAN_ROOM_ONLY", "false")
    sep_mod._msst_models.clear()
    for mode in ("6stem", "drum_kit", "dereverb", "debleed"):
        with pytest.raises(HTTPException) as exc_info:
            sep_mod._assert_model_ready(mode)
        assert exc_info.value.status_code == 503
        detail = str(exc_info.value.detail)
        assert detail == "This separation mode is temporarily unavailable"
        for leak in ("/", ".safetensors", "retrain", "msst", "gs://", "tmp", "checkpoints"):
            assert leak not in detail.lower()

    # 3. _separate_demucs_gpu_batched achieves exact triangular COLA reconstruction + DC conservation across chunks
    class _IdentityDemucsModel(torch.nn.Module):
        sources = ["drums", "bass", "other", "vocals"]
        segment = 0.25

        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.batch_sizes: list[int] = []

        def forward(self, batch: torch.Tensor) -> torch.Tensor:
            self.batch_sizes.append(int(batch.shape[0]))
            # Split normalized mix into 4 stems summing identically to input
            weights = torch.tensor([0.4, 0.3, 0.2, 0.1], device=batch.device, dtype=batch.dtype).view(1, 4, 1, 1)
            return batch.unsqueeze(1) * weights

    id_model = _IdentityDemucsModel()
    fake_sep = types.SimpleNamespace(
        _model=id_model,
        _shifts=0,
        _overlap=0.2,
        _segment=0.25,
        samplerate=8000,
        separate_audio_file=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("separate_audio_file must NEVER run")),
    )
    assert sep_mod._has_direct_demucs_model(fake_sep) is True
    t = torch.arange(6000, dtype=torch.float32) / 8000.0
    # Non-zero DC offset + multi-tone stereo signal to test exact DC conservation
    wav_in = torch.stack([0.15 + 0.35 * torch.sin(2 * np.pi * 220.0 * t), -0.10 + 0.30 * torch.cos(2 * np.pi * 330.0 * t)], dim=0)
    out = sep_mod._separate_demucs_gpu_batched(fake_sep, wav_in, 8000)
    assert set(out.keys()) == {"drums", "bass", "other", "vocals"}
    assert len(id_model.batch_sizes) >= 1 and max(id_model.batch_sizes) > 1
    reconstructed = out["drums"] + out["bass"] + out["other"] + out["vocals"]
    assert float((reconstructed - wav_in).abs().max().item()) < 1e-5

    # 4. #451 guard: _execute ALWAYS consumes preloaded_wav_44k even on CPU (use_amp=False), NEVER calls separate_audio_file(str(source)),
    #    and propagates errors cleanly with ZERO silent generic-Exception fallback.
    src_wav = audio_utils.write_audio_array(
        tmp_path / "full_mix_with_vocals.wav",
        np.zeros((8000, 2), dtype=np.float32),
        sample_rate=44100,
        audio_format="wav",
    )
    monkeypatch.setattr(sep_mod, "get_separator", lambda: fake_sep)
    monkeypatch.setattr(sep_mod.torch.cuda, "is_available", lambda: False)
    res = sep_mod._execute(
        tmp_path,
        src_wav,
        "preloaded-ok",
        "all",
        model="htdemucs",
        audio_format="wav",
        exclude_stems={"vocals"},
        preloaded_wav_44k=wav_in,
        preloaded_sr=8000,
    )
    assert set(res["stems"].keys()) == {"drums", "bass", "other"}

    class _FailingDemucsModel(torch.nn.Module):
        sources = ["drums", "bass", "other", "vocals"]
        segment = 0.25

        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, _batch: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("boom inside batched demucs")

    failing_sep = types.SimpleNamespace(
        _model=_FailingDemucsModel(),
        _shifts=0,
        _overlap=0.1,
        _segment=0.25,
        samplerate=8000,
        separate_audio_file=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("FORBIDDEN silent fallback to separate_audio_file")),
    )
    monkeypatch.setattr(sep_mod, "get_separator", lambda: failing_sep)
    with pytest.raises(RuntimeError, match="boom inside batched demucs"):
        sep_mod._execute(
            tmp_path,
            src_wav,
            "preloaded-fail",
            "all",
            model="htdemucs",
            audio_format="wav",
            exclude_stems={"vocals"},
            preloaded_wav_44k=wav_in,
            preloaded_sr=8000,
        )


def test_slice22_kernels_gpu_cancel_hook_idempotency_and_fast_nucleus(worker_overlay):
    """P1-SLA-03..04: Idempotent _cancel_pre_hook_installed across kernels+gpu, 0.05s cancel polls, and fast_nucleus_sample topk(256) accuracy."""
    import inspect
    import torch

    kernels_mod = _load_module("acestep_kernels_slice22_test", OVERLAY_DIR / "acestep" / "api" / "kernels.py")
    gpu_mod = _load_module("acestep_gpu_slice22_test", OVERLAY_DIR / "acestep" / "api" / "gpu.py")
    nv_mod = _load_module("acestep_nanovllm_slice22_test", OVERLAY_DIR / "acestep" / "api" / "nanovllm.py")

    # 1. Cancel pre-hook installs strictly ONCE regardless of call order between kernels.py & gpu.py
    for order in ("kernels_first", "gpu_first"):
        hooks: list[Any] = []

        class _DummyDecoder:
            config = types.SimpleNamespace(use_cache=True)

            def register_forward_pre_hook(self, fn):
                hooks.append(fn)

            def forward(self, *args, **kwargs):
                return (None, None)

        decoder = _DummyDecoder()
        model = types.SimpleNamespace(decoder=decoder, generate_audio=lambda *a, **kw: None)
        handler = types.SimpleNamespace(model=model)
        if order == "kernels_first":
            kernels_mod.install_windowed_cfg_acceleration(model)
            gpu_mod._wrap_decoder_cancel(handler)
            gpu_mod._wrap_decoder_cancel(handler)
        else:
            gpu_mod._wrap_decoder_cancel(handler)
            kernels_mod.install_windowed_cfg_acceleration(model)
            gpu_mod._wrap_decoder_cancel(handler)
        assert getattr(decoder, "_cancel_pre_hook_installed", False) is True
        assert len(hooks) == 1, f"Expected exactly 1 pre-hook for order={order}, got {len(hooks)}"

    # 2. Default cancel poll tightened to 0.05s in gpu.py
    assert inspect.signature(gpu_mod._cancellable_lock).parameters["poll_sec"].default == pytest.approx(0.05)
    gpu_src = (OVERLAY_DIR / "acestep" / "api" / "gpu.py").read_text(encoding="utf-8")
    assert "timeout=0.25" not in gpu_src
    assert "timeout=0.05" in gpu_src

    # 3. fast_nucleus_sample enforces top_k and exact full-vocab top_p fallback cleanly
    assert nv_mod.FAST_NUCLEUS_TOP_K == 2048
    torch.manual_seed(7)
    vocab = 4096
    logits = torch.full((4, vocab), -20.0, dtype=torch.float32)
    # Place 95% probability mass on token 10, 4% on token 20, 1% on token 30
    logits[:, 10] = 5.0
    logits[:, 20] = 1.8
    logits[:, 30] = 0.4
    picked = nv_mod.fast_nucleus_sample(
        logits,
        temperatures=torch.ones(4),
        top_ks=torch.tensor([2, 2, 0, 1]),
        top_ps=torch.tensor([0.9, 0.99, 0.9, 1.0]),
    )
    assert picked.shape == (4,)
    assert int(picked[3].item()) == 10  # top_k=1 strictly selects argmax
    assert all(int(x) in (10, 20) for x in picked.tolist())

    # 3b. Flat-entropy distribution wider than max_k must widen to full vocab instead of truncating top_p
    flat_logits = torch.zeros((1, 1024), dtype=torch.float32)
    torch.manual_seed(42)
    samples = [
        int(
            nv_mod.fast_nucleus_sample(
                flat_logits,
                temperatures=torch.ones(1),
                top_ps=torch.tensor([0.95]),
                max_k=32,
            )[0].item()
        )
        for _ in range(32)
    ]
    assert any(tok >= 32 for tok in samples), "top_p must not truncate to max_k on flat distributions"

    # 4. apply_audio_repetition_penalty damps both A-A-A monotones and A-B-A-B oscillations, while preserving tail fadeout
    seq_mono = types.SimpleNamespace(repetition_penalty=1.0)
    for _ in range(6):
        nv_mod._record_audio_code_history(seq_mono, 77, 1024)
    seq_alt = types.SimpleNamespace(repetition_penalty=1.0)
    for _ in range(5):
        nv_mod._record_audio_code_history(seq_alt, 11, 1024)
        nv_mod._record_audio_code_history(seq_alt, 22, 1024)
    seq_tail = types.SimpleNamespace(repetition_penalty=1.0)
    for _ in range(6):
        nv_mod._record_audio_code_history(seq_tail, 99, 1024)

    test_logits = torch.full((3, 1024), 10.0, dtype=torch.float32)
    nv_mod.apply_audio_repetition_penalty(
        test_logits,
        [seq_mono, seq_alt, seq_tail],
        1024,
        [600, 600, 600],
        [200, 200, 590],
    )
    assert float(test_logits[0, 77]) < 5.0  # 6x consecutive monotone strongly damped
    assert float(test_logits[0, 500]) == pytest.approx(10.0)  # unseen codes untouched
    assert float(test_logits[1, 11]) < 8.0 and float(test_logits[1, 22]) < 8.0  # A-B-A-B oscillation damped
    assert float(test_logits[2, 99]) == pytest.approx(10.0)  # final fadeout tail untouched

    # 4b. Coarse FSQ-cell alias damping: 8 distinct fine variants of cell 454 damp unseen alias 454+512*10;
    #     normal musical phrasing within dead zone (<= 6 window hits, <= 3 consecutive) leaves unseen aliases untouched.
    seq_coarse_drone = types.SimpleNamespace(repetition_penalty=1.0)
    for k in range(8):
        nv_mod._record_audio_code_history(seq_coarse_drone, 454 + 512 * k, 64000)
    seq_healthy = types.SimpleNamespace(repetition_penalty=1.0)
    for code in (100, 200, 100 + 512, 300, 100 + 1024):
        nv_mod._record_audio_code_history(seq_healthy, code, 64000)
    coarse_logits = torch.full((2, 64000), 10.0, dtype=torch.float32)
    nv_mod.apply_audio_repetition_penalty(
        coarse_logits,
        [seq_coarse_drone, seq_healthy],
        64000,
        [900, 900],
        [300, 300],
    )
    assert float(coarse_logits[0, 454 + 512 * 10]) < 6.0  # unseen fine alias of stuck coarse cell damped
    assert float(coarse_logits[0, 500]) == pytest.approx(10.0)  # other coarse cells untouched
    assert float(coarse_logits[1, 100 + 512 * 10]) == pytest.approx(10.0)  # within dead zone: zero distortion

    # 5. inference.py propagates explicit vocal_language into user_metadata for Phase 2 <think>
    inf_src = (OVERLAY_DIR / "acestep" / "inference.py").read_text(encoding="utf-8")
    assert "user_metadata['language'] = lang_clean" in inf_src


def test_slice22_verify_onnx_messages_and_speaker_train_only(tmp_path, monkeypatch):
    """BE-07 + #486 guard: ReDimNet2Onnx keeps 'Speaker ONNX', ONLY SpectraAasist3Onnx uses 'Spectra-AASIST3 ONNX', redimnet2_clean.onnx loads first, and speaker.py spk_to_id is train_items-only."""
    verify_mod = _load_module("verify_app_slice22_test", VERIFY_DIR / "app.py")

    # 1. Explicit #486 guard: BOTH classes tested with bad 3D input shape
    class _Bad3DSession:
        def __init__(self, *_a, **_kw) -> None:
            pass

        def get_inputs(self):
            return [types.SimpleNamespace(name="audio", shape=[1, 72, 100])]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.SessionOptions = lambda: types.SimpleNamespace(intra_op_num_threads=1, inter_op_num_threads=1)
    fake_ort.InferenceSession = _Bad3DSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    with pytest.raises(ValueError) as redim_exc:
        verify_mod.ReDimNet2Onnx(tmp_path / "redimnet2.onnx", threads=1)
    assert "Speaker ONNX" in str(redim_exc.value)
    assert "Spectra-AASIST3 ONNX" not in str(redim_exc.value)

    with pytest.raises(ValueError) as spoof_exc:
        verify_mod.SpectraAasist3Onnx(tmp_path / "spectra-aasist3.onnx", threads=1)
    assert "Spectra-AASIST3 ONNX" in str(spoof_exc.value)
    assert "Speaker ONNX" not in str(spoof_exc.value)

    # 2. load_registry fails closed on legacy redimnet2.onnx / missing manifest and loads clean-room redimnet2_clean.onnx + tidyvoice_nap_192.npy
    import numpy as np

    loaded_paths: list[str] = []

    class _Good2DSession:
        def __init__(self, model_path: str, *_a, **_kw) -> None:
            loaded_paths.append(Path(model_path).name)

        def get_inputs(self):
            return [types.SimpleNamespace(name="audio", shape=["batch", "samples"])]

    fake_ort.InferenceSession = _Good2DSession
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "redimnet2.onnx").write_bytes(b"legacy")
    with pytest.raises(FileNotFoundError):
        verify_mod.load_registry(models_dir)

    clean_bytes = b"clean"
    (models_dir / "redimnet2_clean.onnx").write_bytes(clean_bytes)
    nap_path = models_dir / "tidyvoice_nap_192.npy"
    np.save(str(nap_path), np.eye(192, dtype=np.float32))
    manifest = {
        "encoder": "redimnet2-clean",
        "variant": "clean",
        "commercial_clean": True,
        "dim": 192,
        "models": {
            "encoder": {
                "file": "redimnet2_clean.onnx",
                "sha256": hashlib.sha256(clean_bytes).hexdigest(),
                "commercial_clean": True,
            },
            "nap": {
                "file": "tidyvoice_nap_192.npy",
                "sha256": hashlib.sha256(nap_path.read_bytes()).hexdigest(),
                "commercial_clean": True,
            },
        },
    }
    (models_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    reg_clean = verify_mod.load_registry(models_dir)
    assert reg_clean.encoder is not None
    assert reg_clean.nap_matrix is not None
    assert reg_clean.commercial_clean is True
    assert loaded_paths[-1] == "redimnet2_clean.onnx"

    # 3. speaker.py builds spk_to_id strictly from train_items and isolates cal_spk_to_id
    speaker_src = (RETRAIN_DIR / "speaker.py").read_text(encoding="utf-8")
    assert 'speakers = sorted({str(x["speaker"]) for x in train_items})' in speaker_src
    assert "train_items + cal_items + val_items" not in speaker_src
    assert "cal_spk_to_id = {s: i for i, s in enumerate(cal_spk_keys)}" in speaker_src
    assert "SpeakerWaveformDataset(cal_selected, cal_spk_to_id" in speaker_src


def test_slice23_clean_swap_cleanroom_503_zero_duality_and_gcs_exclusion(worker_overlay, tmp_path, monkeypatch):
    """Slice 2.3: clean.py & swap.py enforce _assert_model_ready with sanitized 503, swap.py purges duality/R2_PUBLIC_URL, and gcs.py excludes voice/duality-kara2/."""
    from fastapi import HTTPException
    import numpy as np

    swap_src = (OVERLAY_DIR / "acestep" / "api" / "http" / "swap.py").read_text(encoding="utf-8")
    assert "duality" not in swap_src.lower()
    assert "from acestep.api.http.duality" not in swap_src
    assert "R2_PUBLIC_URL" not in swap_src

    sep_mod = _load_module("acestep_separate_s23_test", OVERLAY_DIR / "acestep" / "api" / "http" / "separate.py")
    monkeypatch.setitem(sys.modules, "acestep.api.http.separate", sep_mod)
    clean_mod = _load_module("acestep_clean_s23_test", OVERLAY_DIR / "acestep" / "api" / "http" / "clean.py")
    swap_mod = _load_module("acestep_swap_s23_test", OVERLAY_DIR / "acestep" / "api" / "http" / "swap.py")
    gcs_mod = _load_module("acestep_gcs_s23_test", OVERLAY_DIR / "acestep" / "api" / "gcs.py")
    audio_utils = _load_module("acestep.audio_utils", OVERLAY_DIR / "acestep" / "audio_utils.py")
    monkeypatch.setitem(sys.modules, "acestep.audio_utils", audio_utils)

    sr = 48000
    t = np.arange(sr // 4, dtype=np.float32) / float(sr)
    stereo = np.stack([0.35 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=1)
    src_wav = audio_utils.write_audio_array(tmp_path / "mix.wav", stereo, sample_rate=sr, audio_format="wav")

    # 1. clean.py isolate_lead=True fails closed with sanitized HTTP 503 under ACESTEP_CLEAN_ROOM_ONLY=true + HF_HUB_OFFLINE=1
    monkeypatch.setenv("ACESTEP_CLEAN_ROOM_ONLY", "true")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("ACESTEP_ROFORMER_DIR", str(tmp_path / "empty_roformer"))
    sep_mod._roformer_separator = None

    with pytest.raises(HTTPException) as exc_clean:
        clean_mod._execute_clean(tmp_path, src_wav, "clean-s23-cr", isolate_lead=True, denoise=False, audio_format="wav")
    assert exc_clean.value.status_code == 503
    assert exc_clean.value.detail == "This separation mode is temporarily unavailable"

    # Also verify pre-admission HTTP 503 on POST /v1/voice/clean (never enters queue or 500s)
    admit_calls: list[str] = []
    app = FastAPI()
    app.state.temp_audio_dir = str(tmp_path)
    app.state.job_queue = types.SimpleNamespace(admit=lambda *_a, **_kw: admit_calls.append("admit"))
    clean_mod.register_clean_route(app, lambda: None, lambda d: {"data": d, "code": 200}, None)
    swap_mod.register_swap_route(app, lambda: None, lambda d: {"data": d, "code": 200}, None)
    client = TestClient(app)

    r_clean = client.post("/v1/voice/clean", json={"src_audio_path": str(src_wav), "isolate_lead": True, "denoise": False})
    assert r_clean.status_code == 503
    assert r_clean.json()["detail"] == "This separation mode is temporarily unavailable"
    assert admit_calls == []

    # 2. Offline unstaged roformer with ACESTEP_CLEAN_ROOM_ONLY=false ALSO returns sanitized 503 (zero FileNotFoundError 500)
    monkeypatch.setenv("ACESTEP_CLEAN_ROOM_ONLY", "false")
    r_clean_off = client.post("/v1/voice/clean", json={"src_audio_path": str(src_wav), "isolate_lead": True, "denoise": False})
    assert r_clean_off.status_code == 503
    assert "/" not in r_clean_off.json()["detail"]

    # 3. swap.py routes raw mix vocal separation through MIT separate_http._execute_bs_roformer and fails closed 503 when clean-room-only
    monkeypatch.setenv("ACESTEP_CLEAN_ROOM_ONLY", "true")
    monkeypatch.setattr(swap_mod, "public_url", lambda u: (u, ["104.21.0.1"]))
    r_swap = client.post(
        "/v1/voice/swap",
        json={
            "src_audio_path": str(src_wav),
            "model_url": "https://cdn.rawchunks.space/voices/v1.pth",
            "model_digest": "a" * 64,
        },
    )
    assert r_swap.status_code == 503
    assert r_swap.json()["detail"] == "This separation mode is temporarily unavailable"
    assert admit_calls == []

    # When permitted (ACESTEP_CLEAN_ROOM_ONLY=false + online), swap.py calls _execute_bs_roformer cleanly and deletes temp stems
    monkeypatch.setenv("ACESTEP_CLEAN_ROOM_ONLY", "false")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    roformer_calls: list[tuple[str, str]] = []
    temp_files: list[Path] = []

    def _fake_roformer(temp_dir: Path, source: Path, job_id: str, stem_type: str, audio_format: str = "flac"):
        roformer_calls.append((stem_type, audio_format))
        vp = audio_utils.write_audio_array(temp_dir / f"{job_id}_vocals.wav", stereo * 0.6, sample_rate=sr, audio_format="wav")
        ip = audio_utils.write_audio_array(temp_dir / f"{job_id}_instrumental.wav", stereo * 0.4, sample_rate=sr, audio_format="wav")
        temp_files.extend([vp, ip])
        return {"status": "ready", "audio_paths": [str(vp), str(ip)]}

    class _FakeSwapper:
        def convert(self, lead_mono, _sr, **_kw):
            return lead_mono * 0.9, {"pitch_shift_st": 0.0, "source_f0_hz": 220.0, "target_f0_hz": 220.0}

    monkeypatch.setattr(sep_mod, "_execute_bs_roformer", _fake_roformer)
    monkeypatch.setattr(swap_mod, "get_swapper", lambda: _FakeSwapper())
    monkeypatch.setattr(
        swap_mod,
        "_remix_with_dsp",
        lambda swapped, *, backing, instrumental, ref_lead, blend, space, sample_rate=48000: (swapped + instrumental, {"lufs_i": -14.0}),
    )
    monkeypatch.setattr(swap_mod, "_apply_final_watermark", lambda master, _code: (master, True))
    swap_res = swap_mod._execute_swap_sync(
        tmp_path,
        {"src": src_wav},
        "swap-s23",
        {"model_url": "https://cdn.rawchunks.space/voices/v1.pth", "model_digest": "a" * 64, "audio_format": "wav"},
        oneshot=False,
    )
    assert swap_res["status"] == "ready"
    assert roformer_calls == [("all", "wav")]
    assert temp_files and all(not p.exists() for p in temp_files)

    # 4. gcs.py explicitly excludes voice/duality-kara2/ while keeping clean voice artifacts
    assert gcs_mod._should_skip_gcs_object("voice/duality-kara2/model.safetensors", {"voice"}) is True
    assert gcs_mod._should_skip_gcs_object("voice/duality-kara2/config.json", {"voice"}) is True
    assert gcs_mod._should_skip_gcs_object("voice/inworld-voice-isolator/denoiser.safetensors", {"voice"}) is False
    assert gcs_mod._should_skip_gcs_object("voice/hsvc-cache/predictors/swift.onnx", {"voice"}) is False
    smi_src = (OVERLAY_DIR / "acestep" / "api" / "startup_model_init.py").read_text(encoding="utf-8")
    assert 'exclude_prefixes=("voice/duality-kara2/",)' in smi_src


def test_slice23_health_per_model_readiness_map(worker_overlay, tmp_path, monkeypatch):
    """Slice 2.3: GET /health exposes exact 10-key per-model readiness map reflecting live DiT, separator, MSST, and HSVC state."""
    constants = types.ModuleType("acestep.constants")
    constants.TASK_TYPES_BASE = ["text2music", "repaint", "lego", "extract", "complete"]
    constants.TASK_TYPES_TURBO = ["text2music", "repaint", "cover"]
    constants.VALID_LANGUAGES = ["en", "unknown"]
    constants.VALID_KEYSCALES = ["C major"]
    monkeypatch.setitem(sys.modules, "acestep.constants", constants)
    model_init_stub = types.ModuleType("acestep.api.http.model_init_service")
    model_init_stub.initialize_models_for_request = lambda **_kw: {}
    monkeypatch.setitem(sys.modules, "acestep.api.http.model_init_service", model_init_stub)

    sep_mod = _load_module("acestep_separate_health_test", OVERLAY_DIR / "acestep" / "api" / "http" / "separate.py")
    monkeypatch.setitem(sys.modules, "acestep.api.http.separate", sep_mod)
    swap_mod = _load_module("acestep_swap_health_test", OVERLAY_DIR / "acestep" / "api" / "http" / "swap.py")
    monkeypatch.setitem(sys.modules, "acestep.api.http.swap", swap_mod)
    routes_mod = _load_module("acestep_routes_health_test", OVERLAY_DIR / "acestep" / "api" / "http" / "model_service_routes.py")

    for name in ("acestep-v15-xl-turbo", "acestep-v15-xl-sft", "acestep-v15-xl-base"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text("{}", encoding="utf-8")

    msst_dir = tmp_path / "msst"
    (msst_dir / "debleed" / "latest").mkdir(parents=True)
    (msst_dir / "debleed" / "latest" / "msst_debleed_clean.safetensors").write_bytes(b"weights")
    (msst_dir / "6stem" / "latest").mkdir(parents=True)
    (msst_dir / "6stem" / "latest" / "msst_6stem_clean.safetensors").write_bytes(b"weights")

    voice_base = tmp_path / "voice" / "hsvc-base"
    voice_base.mkdir(parents=True)
    (voice_base / "HSVC-Base-48k.pth").write_bytes(b"hsvc")

    monkeypatch.setenv("ACESTEP_CHECKPOINTS_DIR", str(tmp_path))
    monkeypatch.setenv("ACESTEP_MSST_DIR", str(msst_dir))
    monkeypatch.setenv("ACESTEP_CLEAN_ROOM_ONLY", "true")
    sep_mod._roformer_separator = None
    sep_mod._demucs_separator = None
    sep_mod._msst_models.clear()
    swap_mod._SWAPPER = None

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
    app.state.llm_handler = types.SimpleNamespace(last_init_params={"lm_model_path": "acestep-5Hz-lm-4B"})

    routes_mod.register_model_service_routes(
        app,
        lambda: None,
        lambda data, **kw: {"data": data, **kw},
        types.SimpleNamespace(get_stats=lambda: {}),
        10,
        1.0,
        lambda: str(tmp_path),
        lambda x: x,
        lambda m, d: d,
        lambda _k, d: d,
    )
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    models_map = resp.json()["data"]["models"]
    assert models_map == {
        "turbo": True,
        "base": True,
        "sft": True,
        "roformer": False,
        "demucs": False,
        "hsvc": True,
        "msst_debleed": True,
        "msst_dereverb": False,
        "msst_6stem": True,
        "msst_drumkit_5piece": False,
    }


def test_slice23_moq_gate_valkey_multi_replica_revocation_sessions_and_close(monkeypatch):
    """Slice 2.3: moq/gate.py backs RevocationStore & SessionTracker with VALKEY_REQUESTS_SERVICE_URI across 2 replicas + /close."""
    import base64
    import hmac as _hmac
    import socket
    import urllib.error
    import urllib.request

    gate = _load_module("moq_gate_slice23_test", BACKEND_ROOT / "moq" / "gate.py")

    # Minimal in-process RESP2 TCP server simulating shared Valkey + Pub/Sub across two moq/gate.py replicas
    kv: dict[str, tuple[str, float | None]] = {}
    sets: dict[str, tuple[set[str], float | None]] = {}
    subscribers: dict[str, list[socket.socket]] = {}
    store_lock = threading.Lock()
    stop_srv = threading.Event()
    auth_seen: list[list[str]] = []

    def _alive(exp: float | None) -> bool:
        return exp is None or exp > time.time()

    def _encode_reply(val: Any) -> bytes:
        if val is None:
            return b"$-1\r\n"
        if isinstance(val, int):
            return f":{val}\r\n".encode("ascii")
        if isinstance(val, str):
            raw = val.encode("utf-8")
            return f"${len(raw)}\r\n".encode("ascii") + raw + b"\r\n"
        if isinstance(val, list):
            parts = [f"*{len(val)}\r\n".encode("ascii")]
            for item in val:
                parts.append(_encode_reply(item))
            return b"".join(parts)
        return b"+OK\r\n"

    def _serve_client(conn: socket.socket) -> None:
        rfile = conn.makefile("rb")
        try:
            while not stop_srv.is_set():
                try:
                    cmd = gate._read_resp(rfile)
                except (EOFError, OSError):
                    break
                if not isinstance(cmd, list) or not cmd:
                    break
                op = str(cmd[0]).upper()
                with store_lock:
                    if op == "AUTH":
                        auth_seen.append([str(x) for x in cmd[1:]])
                        conn.sendall(b"+OK\r\n")
                    elif op == "SET":
                        key, val = str(cmd[1]), str(cmd[2])
                        exp = time.time() + int(cmd[4]) if len(cmd) >= 5 and str(cmd[3]).upper() == "EX" else None
                        kv[key] = (val, exp)
                        conn.sendall(b"+OK\r\n")
                    elif op == "GET":
                        entry = kv.get(str(cmd[1]))
                        out = entry[0] if (entry and _alive(entry[1])) else None
                        conn.sendall(_encode_reply(out))
                    elif op == "MGET":
                        out_list = []
                        for k in cmd[1:]:
                            entry = kv.get(str(k))
                            out_list.append(entry[0] if (entry and _alive(entry[1])) else None)
                        conn.sendall(_encode_reply(out_list))
                    elif op == "DEL":
                        removed = 0
                        for k in cmd[1:]:
                            sk = str(k)
                            if sk in kv:
                                del kv[sk]
                                removed += 1
                            if sk in sets:
                                del sets[sk]
                                removed += 1
                        conn.sendall(_encode_reply(removed))
                    elif op == "SADD":
                        sk, member = str(cmd[1]), str(cmd[2])
                        cur, exp = sets.get(sk, (set(), None))
                        if not _alive(exp):
                            cur, exp = set(), None
                        added = 0 if member in cur else 1
                        cur.add(member)
                        sets[sk] = (cur, exp)
                        conn.sendall(_encode_reply(added))
                    elif op == "SREM":
                        sk, member = str(cmd[1]), str(cmd[2])
                        cur, exp = sets.get(sk, (set(), None))
                        removed = 1 if member in cur else 0
                        cur.discard(member)
                        sets[sk] = (cur, exp)
                        conn.sendall(_encode_reply(removed))
                    elif op == "SMEMBERS":
                        cur, exp = sets.get(str(cmd[1]), (set(), None))
                        out = sorted(cur) if _alive(exp) else []
                        conn.sendall(_encode_reply(out))
                    elif op == "EXPIRE":
                        sk, ttl = str(cmd[1]), int(cmd[2])
                        if sk in sets:
                            sets[sk] = (sets[sk][0], time.time() + ttl)
                            conn.sendall(_encode_reply(1))
                        elif sk in kv:
                            kv[sk] = (kv[sk][0], time.time() + ttl)
                            conn.sendall(_encode_reply(1))
                        else:
                            conn.sendall(_encode_reply(0))
                    elif op == "SUBSCRIBE":
                        chan = str(cmd[1])
                        subscribers.setdefault(chan, []).append(conn)
                        conn.sendall(_encode_reply(["subscribe", chan, 1]))
                    elif op == "PUBLISH":
                        chan, payload = str(cmd[1]), str(cmd[2])
                        msg_frame = _encode_reply(["message", chan, payload])
                        delivered = 0
                        alive_conns: list[socket.socket] = []
                        for sub_conn in subscribers.get(chan, []):
                            try:
                                sub_conn.sendall(msg_frame)
                                alive_conns.append(sub_conn)
                                delivered += 1
                            except OSError as sub_err:
                                sys.stderr.write(f"[test-valkey] dropped disconnected subscriber: {sub_err}\n")
                        subscribers[chan] = alive_conns
                        conn.sendall(_encode_reply(delivered))
                    else:
                        conn.sendall(b"-ERR unknown command\r\n")
        finally:
            with store_lock:
                for sub_list in subscribers.values():
                    if conn in sub_list:
                        sub_list.remove(conn)
            rfile.close()
            conn.close()

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)
    listener.settimeout(0.2)
    valkey_port = listener.getsockname()[1]

    def _accept_loop() -> None:
        while not stop_srv.is_set():
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=_serve_client, args=(conn,), daemon=True).start()

    accept_thread = threading.Thread(target=_accept_loop, daemon=True)
    accept_thread.start()

    secret = "moq-valkey-secret-2026"
    ticket_key = gate.derive_ticket_key(secret)
    valkey_uri = f"redis://default:testpass@127.0.0.1:{valkey_port}/0"
    monkeypatch.setenv("VALKEY_REQUESTS_SERVICE_URI", valkey_uri)

    # Local mock moq-relay --internal-listen server on Replica A to verify <50ms Valkey Pub/Sub fanout
    from http.server import BaseHTTPRequestHandler as _BaseHandler, ThreadingHTTPServer as _HTTPServer

    reval_hits_a: list[str] = []
    reval_event_a = threading.Event()

    class _InternalRelayA(_BaseHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            reval_hits_a.append(self.path)
            reval_event_a.set()
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    internal_a = _HTTPServer(("127.0.0.1", 0), _InternalRelayA)
    t_int_a = threading.Thread(target=internal_a.serve_forever, daemon=True)
    t_int_a.start()
    internal_a_url = f"http://127.0.0.1:{internal_a.server_address[1]}"

    # Spawn TWO independent moq/gate.py replica servers sharing Valkey + Pub/Sub!
    srv_a, rev_a = gate.create_server("127.0.0.1", 0, secret=secret, internal_upstream=internal_a_url)
    srv_b, rev_b = gate.create_server("127.0.0.1", 0, secret=secret)
    assert rev_a.backend == "valkey" and rev_b.backend == "valkey"
    t_a = threading.Thread(target=srv_a.serve_forever, daemon=True)
    t_b = threading.Thread(target=srv_b.serve_forever, daemon=True)
    t_a.start()
    t_b.start()

    song_id = "song-ha-1"
    user = "0x3333333333333333333333333333333333333333"

    def _jwt(iat_sec: int) -> str:
        hdr = base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT", "kid": "rawchunks"}).encode()).decode().rstrip("=")
        clm = base64.urlsafe_b64encode(
            json.dumps({"root": f"session/{song_id}", "sub": user, "iat": iat_sec, "exp": int(time.time()) + 600}).encode()
        ).decode().rstrip("=")
        sig = base64.urlsafe_b64encode(
            _hmac.new(ticket_key, f"{hdr}.{clm}".encode("ascii"), hashlib.sha256).digest()
        ).decode().rstrip("=")
        return f"{hdr}.{clm}.{sig}"

    def _sig(action: str, target_addr: str, ts_val: int) -> str:
        return _hmac.new(ticket_key, f"{action}:{song_id}:{target_addr}:{ts_val}".encode("utf-8"), hashlib.sha256).hexdigest()

    try:
        base_a = f"http://127.0.0.1:{srv_a.server_address[1]}"
        base_b = f"http://127.0.0.1:{srv_b.server_address[1]}"
        tok_old = _jwt(int(time.time()) - 5)

        # 1. Connect on Replica A -> session tracked in Valkey key moq:sessions:<room>:<user>
        req_conn = urllib.request.Request(
            f"{base_a}/auth",
            data=json.dumps({"id": "quic-ha-01", "event": "connect", "query": f"jwt={tok_old}"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_conn, timeout=3) as resp:
            assert resp.status == 200
        assert f"moq:sessions:{song_id}:{user}" in sets
        assert "quic-ha-01" in sets[f"moq:sessions:{song_id}:{user}"][0]

        # 2. Kick on Replica B -> writes moq:revoked:<room>:<user> to Valkey; Replica A immediately rejects revalidate with 401!
        ts = int(time.time())
        req_kick = urllib.request.Request(
            f"{base_b}/session/{song_id}/kick",
            data=json.dumps({"songId": song_id, "userAddress": user, "ts": ts}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-room-kick-ts": str(ts),
                "x-room-kick-sig": _sig("kick", user, ts),
            },
            method="POST",
        )
        with urllib.request.urlopen(req_kick, timeout=3) as resp:
            kick_body = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200 and kick_body.get("published") is True
        assert f"moq:revoked:{song_id}:{user}" in kv
        # P0-SEC-01 Pub/Sub fanout: Replica B's kick immediately triggers Replica A's local /sessions/revalidate!
        assert reval_event_a.wait(timeout=1.0), "Replica A did not receive Valkey Pub/Sub revalidation fanout"
        assert any("id=quic-ha-01" in p for p in reval_hits_a), f"Expected targeted session revalidation on Replica A, got {reval_hits_a}"

        req_reval_a = urllib.request.Request(
            f"{base_a}/auth",
            data=json.dumps({"id": "quic-ha-01", "event": "revalidate", "query": f"jwt={tok_old}"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_rev:
            urllib.request.urlopen(req_reval_a, timeout=3)
        assert exc_rev.value.code == 401

        # 3. Unrevoke on Replica A -> Replica B immediately allows auth again!
        req_unrev = urllib.request.Request(
            f"{base_a}/session/{song_id}/unrevoke",
            data=json.dumps({"songId": song_id, "userAddress": user, "ts": ts}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-room-unrevoke-ts": str(ts),
                "x-room-unrevoke-sig": _sig("unrevoke", user, ts),
            },
            method="POST",
        )
        with urllib.request.urlopen(req_unrev, timeout=3) as resp:
            assert resp.status == 200
        req_conn_b = urllib.request.Request(
            f"{base_b}/auth",
            data=json.dumps({"id": "quic-ha-02", "event": "connect", "query": f"jwt={tok_old}"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_conn_b, timeout=3) as resp:
            assert resp.status == 200

        # 4. Room close on Replica A -> blocks pre-close ticket on Replica B while permitting post-close fresh ticket
        req_close = urllib.request.Request(
            f"{base_a}/session/{song_id}/close",
            data=json.dumps({"songId": song_id, "ts": ts}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-room-close-ts": str(ts),
                "x-room-close-sig": _sig("close", "*", ts),
            },
            method="POST",
        )
        with urllib.request.urlopen(req_close, timeout=3) as resp:
            close_body = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200 and close_body["closed"] is True
        assert f"moq:revoked:{song_id}:*" in kv

        with pytest.raises(urllib.error.HTTPError) as exc_closed:
            urllib.request.urlopen(req_conn_b, timeout=3)
        assert exc_closed.value.code == 401

        tok_fresh = _jwt(int(time.time()) + 5)
        req_fresh_b = urllib.request.Request(
            f"{base_b}/auth",
            data=json.dumps({"id": "quic-ha-03", "event": "connect", "query": f"jwt={tok_fresh}"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_fresh_b, timeout=3) as resp:
            assert resp.status == 200
        assert any(a == ["default", "testpass"] for a in auth_seen)
    finally:
        srv_a.shutdown()
        srv_a.server_close()
        srv_b.shutdown()
        srv_b.server_close()
        internal_a.shutdown()
        internal_a.server_close()
        if rev_a._valkey is not None:
            rev_a._valkey.close()
        if rev_b._valkey is not None:
            rev_b._valkey.close()
        stop_srv.set()
        listener.close()


def test_a0_corpus_vctk_odc_zipslip_https_and_zero_regex(tmp_path: Path):
    """A.0: corpus.py fixes VCTK license -> ODC-By-1.0, removes all regexes, pins HTTPS, and blocks Zip-Slip/Tar-Slip."""
    import ast
    import io
    import tarfile
    import zipfile

    corpus_path = TRAIN_DIR / "corpus.py"
    src = corpus_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "re" for alias in node.names), "corpus.py must NOT import re"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "re", "corpus.py must NOT import from re"
    assert "_BOOK_SPK_RE" not in src

    if str(TRAIN_DIR) not in sys.path:
        sys.path.insert(0, str(TRAIN_DIR))
    corpus = _load_module("corpus_a0_test", corpus_path)
    # 1. Pure-Python speaker token parser matches book/DNS filenames cleanly
    assert corpus._extract_book_speaker_token("book_01234_chp_001_reader_09876_10_seg_1.wav") == "book_01234"
    assert corpus._extract_book_speaker_token("clean_book_42_clip.flac") == "book_42"
    assert corpus._extract_book_speaker_token("no_digits_here.wav") is None

    # 2. VCTK ingestion declares ODC-By-1.0 (NEVER CC-BY-4.0)
    vctk_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_ingest_vctk"
    )
    vctk_src = ast.get_source_segment(src, vctk_fn) or ""
    assert "ODC-By-1.0" in vctk_src
    assert "CC-BY-4.0" not in vctk_src

    # 3. HTTPS scheme pinning rejects plaintext http:// URLs
    assert corpus._validate_https_url("https://example.org/corpus.tar.gz") == "https://example.org/corpus.tar.gz"
    with pytest.raises(ValueError, match="https://"):
        corpus._validate_https_url("http://example.org/corpus.tar.gz")

    # 4. Zip-Slip & symlink rejection + clean safe extraction
    good_zip = tmp_path / "safe.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("sub/ok.txt", b"hello")
    out_good = tmp_path / "zip_good"
    corpus._safe_extract_zip(good_zip, out_good)
    assert (out_good / "sub" / "ok.txt").read_bytes() == b"hello"

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../pwned.txt", b"escape")
    with pytest.raises(RuntimeError, match="Unsafe|traversal|escape"):
        corpus._safe_extract_zip(evil_zip, tmp_path / "zip_bad")
    assert not (tmp_path / "pwned.txt").exists()

    sym_zip = tmp_path / "sym.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zi = zipfile.ZipInfo("link_out")
        zi.external_attr = (0o120777 << 16)
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(RuntimeError, match="symlink|Unsafe"):
        corpus._safe_extract_zip(sym_zip, tmp_path / "zip_sym")

    # 5. Tar-Slip & symlink rejection + clean safe extraction
    good_tar = tmp_path / "safe.tar.gz"
    with tarfile.open(good_tar, "w:gz") as tf:
        ti = tarfile.TarInfo("dir/file.txt")
        ti.size = 4
        tf.addfile(ti, io.BytesIO(b"data"))
    out_tar = tmp_path / "tar_good"
    corpus._safe_extract_tar(good_tar, out_tar)
    assert (out_tar / "dir" / "file.txt").read_bytes() == b"data"

    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        ti = tarfile.TarInfo("../../evil.txt")
        ti.size = 3
        tf.addfile(ti, io.BytesIO(b"bad"))
    with pytest.raises(RuntimeError, match="Unsafe|traversal|escape"):
        corpus._safe_extract_tar(evil_tar, tmp_path / "tar_bad")
    assert not (tmp_path / "evil.txt").exists()


def test_a0_train_py_urlsplit_auth_and_zero_regex(tmp_path: Path):
    """A.0: train.py uses exact urlsplit origin equality for Bearer auth (zero host-prefix leak) and zero regex."""
    import ast
    import http.server

    train_path = TRAIN_DIR / "train.py"
    src = train_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "re" for alias in node.names), "train.py must NOT import re"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "re", "train.py must NOT import from re"
    assert "_EPOCH_RE" not in src
    assert "url.startswith(self.base_url)" not in src

    if str(TRAIN_DIR) not in sys.path:
        sys.path.insert(0, str(TRAIN_DIR))
    tr = _load_module("train_a0_test", train_path)
    # 1. Pure structured epoch/step parser
    assert tr._parse_epoch_step_line("epoch=12 | step=4500 | loss=0.123") == (12, 4500)
    assert tr._parse_epoch_step_line("  Epoch = 3 | Step = 90 ") == (3, 90)
    assert tr._parse_epoch_step_line("loss=0.123 only") is None

    # 2. Exact origin equality prevents prefix-spoofed Bearer leaks
    assert tr._same_origin("https://api.rawchunks.space/clips/1.wav", "https://api.rawchunks.space") is True
    assert tr._same_origin("https://api.rawchunks.space:443/clips/1.wav", "https://api.rawchunks.space") is True
    assert tr._same_origin("https://api.rawchunks.space.evil.com/clips/1.wav", "https://api.rawchunks.space") is False
    assert tr._same_origin("http://api.rawchunks.space/clips/1.wav", "https://api.rawchunks.space") is False
    assert tr._same_origin("https://api.rawchunks.space:8443/clips/1.wav", "https://api.rawchunks.space") is False

    # 3. Live loopback check: CallbackClient attaches Bearer ONLY to same-origin, NEVER to different port/origin
    seen_auth: list[tuple[str, str | None]] = []

    class _ClipHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def do_GET(self) -> None:
            seen_auth.append((self.headers.get("Host", ""), self.headers.get("Authorization")))
            payload = b"RIFFfakewav"
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv_same = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ClipHandler)
    srv_other = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ClipHandler)
    t1 = threading.Thread(target=srv_same.serve_forever, daemon=True)
    t2 = threading.Thread(target=srv_other.serve_forever, daemon=True)
    t1.start()
    t2.start()
    try:
        p_same = srv_same.server_address[1]
        p_other = srv_other.server_address[1]
        client = tr.CallbackClient(f"http://127.0.0.1:{p_same}", "top-secret-token")
        try:
            client.download_clip({"url": f"http://127.0.0.1:{p_same}/clip.wav"}, tmp_path / "same.wav")
            client.download_clip({"url": f"http://127.0.0.1:{p_other}/clip.wav"}, tmp_path / "other.wav")
        finally:
            client.close()
        assert seen_auth[0][1] == "Bearer top-secret-token"
        assert seen_auth[1][1] is None, f"Auth header leaked to cross-origin server: {seen_auth[1]}"
    finally:
        srv_same.shutdown()
        srv_same.server_close()
        srv_other.shutdown()
        srv_other.server_close()


def test_a0_refenc_and_pretrain_preemption_ckpt_and_quality_gates(tmp_path: Path):
    """A.0: refenc.py & pretrain.py inner-loop _STOP_REQUESTED preemption, optimizer+scheduler+scaler checkpoint persistence, and fail-closed /latest/ quality gates."""
    import wave
    import numpy as np
    import torch

    if str(TRAIN_DIR) not in sys.path:
        sys.path.insert(0, str(TRAIN_DIR))
    overlay_dir = WORKER_DIR / "overlay"
    if str(overlay_dir) not in sys.path:
        sys.path.insert(0, str(overlay_dir))

    refenc = _load_module("refenc_a0_test", TRAIN_DIR / "refenc.py")
    pretrain = _load_module("pretrain_a0_test", TRAIN_DIR / "pretrain.py")
    from hsvc.vc.model import HSVCConfig, HSVCGenerator

    # 1. pretrain.py preemption checkpoint persists & restores model, optimizer, scheduler, and GradScaler (weights_only=True)
    lin = torch.nn.Linear(8, 4)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    for _ in range(3):
        opt.zero_grad()
        loss = (lin(torch.ones(2, 8)) ** 2).mean()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
    ckpt_file = tmp_path / "preempt_ckpt.pt"
    pretrain.save_preemption_checkpoint(ckpt_file, step=3, model=lin, optimizer=opt, scheduler=sched, scaler=scaler)

    lin2 = torch.nn.Linear(8, 4)
    opt2 = torch.optim.AdamW(lin2.parameters(), lr=1e-2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=10)
    scaler2 = torch.amp.GradScaler("cuda", enabled=False)
    restored = pretrain.load_preemption_checkpoint(
        ckpt_file, model=lin2, optimizer=opt2, scheduler=sched2, scaler=scaler2
    )
    assert restored["step"] == 3
    assert torch.allclose(lin2.weight, lin.weight)
    assert sched2.last_epoch == sched.last_epoch
    assert len(opt2.state_dict()["state"]) == len(opt.state_dict()["state"])
    assert "scaler" in restored

    # 2. Acoustic metric math: SPTK-calibrated MCD (dB) + centered YIN log-F0 correlation + silent-margin invariance
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float32) / float(sr)
    f0_hz = 220.0 + 40.0 * np.sin(2.0 * np.pi * 2.0 * t)
    phase = 2.0 * np.pi * np.cumsum(f0_hz) / float(sr)
    voiced_sig = (0.4 * np.sin(phase) + 0.2 * np.sin(2.0 * phase) + 0.1 * np.sin(3.0 * phase)).astype(np.float32)
    # Pad with realistic -80 dBFS studio silence margins to verify active-frame gating
    rng = np.random.default_rng(17)
    sil_a = (1e-4 * rng.standard_normal(sr // 4)).astype(np.float32)
    sil_b = (1e-4 * rng.standard_normal(sr // 4)).astype(np.float32)
    sig = np.concatenate([sil_a, voiced_sig, sil_a])
    q_same = pretrain._compute_timbre_cepstral_metrics(sig, sig, sr=sr)
    assert q_same["mcd_db"] < 0.05 and q_same["speaker_sim"] > 0.99 and q_same["f0_corr"] > 0.98
    assert refenc.compute_mcd_db(sig, sig, sr=sr) < 0.05
    assert refenc.compute_f0_corr(sig, sig, sr=sr) > 0.98

    # Mild harmonic balance shift (~2 dB upper harmonics) + different silence noise must stay well within studio MCD (<7.5 dB)
    voiced_mild = (0.4 * np.sin(phase) + 0.24 * np.sin(2.0 * phase) + 0.13 * np.sin(3.0 * phase)).astype(np.float32)
    sig_mild = np.concatenate([sil_b, voiced_mild, sil_b])
    q_mild = pretrain._compute_timbre_cepstral_metrics(sig, sig_mild, sr=sr)
    assert 0.1 < q_mild["mcd_db"] < 4.5, f"Expected calibrated SPTK MCD in (0.1, 4.5) dB, got {q_mild}"
    assert q_mild["speaker_sim"] > 0.95 and q_mild["f0_corr"] > 0.98

    # Inverted pitch contour and broadband white noise MUST fail calibration gates cleanly
    f0_inv = 220.0 - 40.0 * np.sin(2.0 * np.pi * 2.0 * t)
    phase_inv = 2.0 * np.pi * np.cumsum(f0_inv) / float(sr)
    sig_inv = np.concatenate([sil_a, (0.4 * np.sin(phase_inv) + 0.2 * np.sin(2.0 * phase_inv)).astype(np.float32), sil_a])
    assert refenc.compute_f0_corr(sig, sig_inv, sr=sr) < -0.5
    noise = (0.25 * rng.standard_normal(sig.size)).astype(np.float32)
    assert refenc.compute_mcd_db(sig, noise, sr=sr) > 7.5

    # 3. Fail-closed /latest/ promotion gates for BOTH pretrain and refenc
    uploaded_blobs: list[str] = []

    class _RecBlob:
        def __init__(self, name: str) -> None:
            self.name = name

        def upload_from_filename(self, *_a: Any, **_kw: Any) -> None:
            uploaded_blobs.append(self.name)

    class _RecBucket:
        name = "test-bucket"

        def blob(self, name: str) -> _RecBlob:
            return _RecBlob(name)

    exp_dir = tmp_path / "export_bundle"
    exp_dir.mkdir()
    for fn in ("HSVC-Base-48k.pth", "HSVC-Base-48k_fp16.pth", "HSVC-Base-48k_d.pth"):
        (exp_dir / fn).write_bytes(b"weights-" + fn.encode())

    bad_eval = {
        "f0_corr": 0.50,
        "speaker_sim": 0.60,
        "mcd_db": 12.0,
        "singing_l1": {"0-4k": 1.0, "4-12k": 1.0, "12-24k": 1.0},
        "speech_l1": {"0-4k": 1.0, "4-12k": 1.0, "12-24k": 1.0},
    }
    with pytest.raises(RuntimeError, match="quality promotion gate FAILED"):
        pretrain._publish_checkpoint_bundle(
            _RecBucket(),
            exp_dir,
            "hsvc-clean/checkpoints/latest",
            "HSVC-Base-48k",
            stage_label="stage2_final",
            eval_metrics=bad_eval,
            enforce_quality_gates=True,
        )
    assert uploaded_blobs == [], "Failed quality gate MUST upload zero blobs to /latest/"

    good_eval = {
        "f0_corr": 0.93,
        "speaker_sim": 0.91,
        "mcd_db": 4.8,
        "singing_l1": {"0-4k": 0.92, "4-12k": 0.98, "12-24k": 1.15},
        "speech_l1": {"0-4k": 0.85, "4-12k": 0.96, "12-24k": 1.32},
    }
    exported_pth = pretrain._publish_checkpoint_bundle(
        _RecBucket(),
        exp_dir,
        "hsvc-clean/checkpoints/latest",
        "HSVC-Base-48k",
        stage_label="stage2_final",
        eval_metrics=good_eval,
        enforce_quality_gates=True,
    )
    assert exported_pth == exp_dir / "HSVC-Base-48k.pth"
    sha_doc = json.loads((exp_dir / "sha256_stage2_final.json").read_text(encoding="utf-8"))
    assert sha_doc["quality_gates"]["passed"] is True
    assert len(uploaded_blobs) == 4

    with pytest.raises(RuntimeError, match="quality promotion gate FAILED"):
        refenc.verify_refenc_quality_gates({"f0_corr": 0.4, "speaker_sim": 0.92, "mcd_db": 5.0})
    assert refenc.verify_refenc_quality_gates({"f0_corr": 0.91, "speaker_sim": 0.90, "mcd_db": 5.2})["passed"] is True

    # 4. refenc.py inner-loop _STOP_REQUESTED preemption saves optimizer+scheduler+scaler and resumes cleanly
    tiny_cfg = HSVCConfig(
        sample_rate=48000,
        hop_in=480,
        content_dim=16,
        bottleneck_dim=16,
        hidden_dim=32,
        spk_dim=16,
        num_speakers=2,
        num_protos=4,
        n_enc_layers=1,
        n_dec_1d_layers=1,
        n_spec_2d_layers=1,
        spec_2d_channels=16,
    )
    gen = HSVCGenerator(tiny_cfg).eval()
    base_ckpt = tmp_path / "HSVC-Base-48k.pth"
    torch.save({"config": tiny_cfg.__dict__, "model": gen.state_dict(), "speaker_map": {"s0": 0, "s1": 1}}, base_ckpt)

    feat_dir = tmp_path / "feats"
    audio_dir = tmp_path / "audio"
    feat_dir.mkdir()
    audio_dir.mkdir()
    train_items: list[dict[str, Any]] = []
    from hsvc.vc.prepare import feat_path_for

    for spk in ("s0", "s1"):
        for ci in range(2):
            cid = f"{spk}_{ci}"
            wp = audio_dir / f"{cid}.wav"
            pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
            with wave.open(str(wp), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            n_f = 50
            fp = Path(feat_path_for(str(feat_dir), cid))
            fp.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                fp,
                content_50hz=np.zeros((n_f // 2, 16), dtype=np.float16),
                f0_100hz=np.full(n_f, 220.0, dtype=np.float32),
                vuv_conf=np.ones(n_f, dtype=np.float32),
                energy_db=np.full(n_f, -12.0, dtype=np.float32),
                hf_energy_db=np.full(n_f, -20.0, dtype=np.float32),
                n_frames=np.int32(n_f),
            )
            train_items.append({"id": cid, "path": str(wp), "speaker": spk, "domain": "speech"})

    man_p = tmp_path / "hsvc_manifest.json"
    man_p.write_text(json.dumps({"train": train_items, "unseen_eval": train_items}), encoding="utf-8")

    # Pre-set stop_event -> immediate graceful preemption returns None and writes full resume checkpoint
    stop_ev = threading.Event()
    stop_ev.set()
    ref_out = tmp_path / "ref_out"
    res_stop = refenc.train_reference_encoder(
        base_checkpoint=base_ckpt,
        manifest_path=man_p,
        feat_dir=feat_dir,
        out_dir=ref_out,
        steps=2,
        phase1_steps=1,
        batch_size=2,
        phase2_batch_size=2,
        target_frames=32,
        num_workers=0,
        device="cpu",
        stop_event=stop_ev,
    )
    assert res_stop is None
    ck_loaded = torch.load(str(ref_out / "ref_enc_ckpt.pt"), map_location="cpu", weights_only=True)
    assert {"step", "phase", "enc", "optimizer", "scheduler", "scaler"} <= set(ck_loaded.keys())

    # Clear stop_event -> resumes from checkpoint cleanly to completion (enforce_quality_gates=False on 2-step smoke)
    stop_ev.clear()
    res_done = refenc.train_reference_encoder(
        base_checkpoint=base_ckpt,
        manifest_path=man_p,
        feat_dir=feat_dir,
        out_dir=ref_out,
        steps=2,
        phase1_steps=1,
        batch_size=2,
        phase2_batch_size=2,
        target_frames=32,
        num_workers=0,
        device="cpu",
        stop_event=stop_ev,
        enforce_quality_gates=False,
    )
    assert res_done is not None and res_done.is_file()
    assert (ref_out / "ref_enc_fp16.pth").is_file()


def test_p0_040_01_demucs_bag_of_models_module_list():
    """P0-040-01: Demucs BagOfModels.models is a real torch.nn.ModuleList and must unwrap sub-models without calling BagOfModels.forward()."""
    import math
    torch = pytest.importorskip("torch")
    sep_mod = _load_module(
        "p0_040_01_separate",
        BACKEND_ROOT / "worker" / "overlay" / "acestep" / "api" / "http" / "separate.py",
    )

    class _SubHTDemucs(torch.nn.Module):
        def __init__(self, scales: list[float]) -> None:
            super().__init__()
            self.scales = torch.nn.Parameter(torch.tensor(scales, dtype=torch.float32), requires_grad=False)
            self.calls = 0

        def forward(self, batch: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            # batch: [B, 2, T] -> [B, 4, 2, T]
            return batch.unsqueeze(1) * self.scales.view(1, 4, 1, 1)

    class _RealBagOfModels(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sources = ["drums", "bass", "other", "vocals"]
            self.models = torch.nn.ModuleList([
                _SubHTDemucs([0.1, 0.2, 0.3, 0.4]),
                _SubHTDemucs([0.3, 0.2, 0.1, 0.4]),
            ])
            self.weights = [
                [1.0, 1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
            ]
            self.segment = 0.2

        def forward(self, _x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError("Call `apply_model` on this.")

    bag = _RealBagOfModels()
    separator = types.SimpleNamespace(_model=bag, _shifts=0, _segment=0.2, _overlap=0.1)

    assert sep_mod._has_direct_demucs_model(separator) is True
    sr = 4000
    t = torch.arange(sr // 2, dtype=torch.float32) / float(sr)
    wav = torch.stack([0.4 * torch.sin(2.0 * math.pi * 220.0 * t) + 0.05, 0.3 * torch.cos(2.0 * math.pi * 330.0 * t)], dim=0)

    stems = sep_mod._separate_demucs_gpu_batched(separator, wav, sr)
    assert set(stems.keys()) == {"drums", "bass", "other", "vocals"}
    assert bag.models[0].calls > 0 and bag.models[1].calls > 0
    for name, stem in stems.items():
        assert tuple(stem.shape) == tuple(wav.shape), name
    # Average of sub0 ([0.1, 0.2, 0.3, 0.4]) and sub1 ([0.3, 0.2, 0.1, 0.4]) sums to 1.0 -> exact mix reconstruction
    reconstructed = sum(stems.values())
    assert float((reconstructed - wav).abs().max().item()) < 1e-4


def test_moq_revalidate_pubsub_idle_socket_and_coalesced_frames(capsys: pytest.CaptureFixture[str]):
    """Live GKE regression: Valkey Pub/Sub subscriber stays connected while idle across 0.25s poll ticks with zero timeout poisoning."""
    from http.server import BaseHTTPRequestHandler as _BaseHandler, ThreadingHTTPServer as _HTTPServer
    import socket

    gate_src = (BACKEND_ROOT / "moq" / "gate.py").read_text(encoding="utf-8")
    assert 'makefile("rb")' not in gate_src and "makefile('rb')" not in gate_src

    gate = _load_module("moq_gate_idle_pubsub_test", BACKEND_ROOT / "moq" / "gate.py")

    def _encode_reply(val: Any) -> bytes:
        if val is None:
            return b"$-1\r\n"
        if isinstance(val, int):
            return f":{val}\r\n".encode("ascii")
        if isinstance(val, str):
            raw = val.encode("utf-8")
            return f"${len(raw)}\r\n".encode("ascii") + raw + b"\r\n"
        if isinstance(val, list):
            parts = [f"*{len(val)}\r\n".encode("ascii")]
            for item in val:
                parts.append(_encode_reply(item))
            return b"".join(parts)
        return b"+OK\r\n"

    state_lock = threading.Lock()
    stop_srv = threading.Event()
    subscribed = threading.Event()
    reconnected = threading.Event()
    state: dict[str, Any] = {
        "connect_count": 0,
        "ping_count": 0,
        "drop_pongs": False,
        "sub_conn": None,
    }

    def _serve_client(conn: socket.socket) -> None:
        stream = gate._Stream(conn)
        try:
            while not stop_srv.is_set():
                if not stream.poll(0.05):
                    continue
                try:
                    cmd = gate._read_resp(stream)
                except (EOFError, OSError):
                    break
                if not isinstance(cmd, list) or not cmd:
                    break
                op = str(cmd[0]).upper()
                if op == "SUBSCRIBE":
                    chan = str(cmd[1])
                    conn.sendall(_encode_reply(["subscribe", chan, 1]))
                    with state_lock:
                        state["sub_conn"] = conn
                    subscribed.set()
                elif op == "PING":
                    with state_lock:
                        state["ping_count"] += 1
                        drop = bool(state["drop_pongs"])
                    if not drop:
                        conn.sendall(_encode_reply(["pong", ""]))
                else:
                    conn.sendall(b"+OK\r\n")
        finally:
            stream.close()
            conn.close()

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)
    listener.settimeout(0.1)
    valkey_port = listener.getsockname()[1]

    def _accept_loop() -> None:
        while not stop_srv.is_set():
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with state_lock:
                state["connect_count"] += 1
                if state["connect_count"] >= 2:
                    reconnected.set()
            threading.Thread(target=_serve_client, args=(conn,), daemon=True).start()

    accept_thread = threading.Thread(target=_accept_loop, daemon=True)
    accept_thread.start()

    hits: list[tuple[str, float]] = []
    hit_cond = threading.Condition()

    class _RelayHandler(_BaseHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def do_POST(self) -> None:
            now = time.monotonic()
            with hit_cond:
                hits.append((self.path, now))
                hit_cond.notify_all()
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    internal_srv = _HTTPServer(("127.0.0.1", 0), _RelayHandler)
    threading.Thread(target=internal_srv.serve_forever, daemon=True).start()
    internal_url = f"http://127.0.0.1:{internal_srv.server_address[1]}"

    sessions = gate.SessionTracker()
    sessions.track("room-idle", "0xaaa", "sess-idle-1")
    sessions.track("room-coal-1", "0xbbb", "sess-coal-1")
    sessions.track("room-coal-2", "0xccc", "sess-coal-2")

    valkey_uri = f"redis://127.0.0.1:{valkey_port}/0"
    sub = gate.RevalidationSubscriber(valkey_uri, internal_url, sessions)
    sub_ka: Any = None
    try:
        sub.start(wait_ready_sec=2.0)
        assert subscribed.wait(timeout=2.0), "Subscriber failed to SUBSCRIBE"

        # Stay completely idle across >3 default 0.25s poll intervals
        time.sleep(0.85)
        err_after_idle = capsys.readouterr().err
        with state_lock:
            idle_connects = state["connect_count"]
            sub_conn = state["sub_conn"]
        assert idle_connects == 1, f"Unexpected reconnect during idle wait: connect_count={idle_connects}"
        assert "cannot read from timed out object" not in err_after_idle
        assert "Valkey Pub/Sub listener error" not in err_after_idle
        assert sub_conn is not None

        # Single message after idle wait triggers revalidation in < 100 ms
        t_pub = time.monotonic()
        sub_conn.sendall(_encode_reply(["message", gate.REVALIDATE_CHANNEL, "room-idle:0xaaa"]))
        with hit_cond:
            assert hit_cond.wait_for(lambda: len(hits) >= 1, timeout=1.0), "No revalidation triggered after idle publish"
            first_path, first_ts = hits[0]
        assert first_path == "/sessions/revalidate?id=sess-idle-1"
        assert (first_ts - t_pub) < 0.1, f"Idle wakeup latency too high: {(first_ts - t_pub) * 1000:.1f} ms"

        # Two back-to-back coalesced frames in a single sendall() MUST both trigger revalidation cleanly
        coalesced = (
            _encode_reply(["message", gate.REVALIDATE_CHANNEL, "room-coal-1:0xbbb"])
            + _encode_reply(["message", gate.REVALIDATE_CHANNEL, "room-coal-2:0xccc"])
        )
        sub_conn.sendall(coalesced)
        with hit_cond:
            assert hit_cond.wait_for(lambda: len(hits) >= 3, timeout=1.0), f"Expected 3 total hits, got {hits}"
            coal_paths = [h[0] for h in hits[1:3]]
        assert coal_paths == [
            "/sessions/revalidate?id=sess-coal-1",
            "/sessions/revalidate?id=sess-coal-2",
        ]
        with state_lock:
            assert state["connect_count"] == 1

        # Clean shutdown exits in < 0.5s with zero stderr errors
        t_stop = time.monotonic()
        sub.stop()
        stop_elapsed = time.monotonic() - t_stop
        assert stop_elapsed < 0.5, f"stop() took too long: {stop_elapsed:.3f}s"
        assert sub._thread is not None and not sub._thread.is_alive()
        err_after_stop = capsys.readouterr().err
        assert "cannot read from timed out object" not in err_after_stop
        assert "Valkey Pub/Sub listener error" not in err_after_stop

        # Keepalive PING/pong keeps healthy idle connection alive, and dead-peer PING timeout triggers reconnect
        with state_lock:
            state["connect_count"] = 0
            state["ping_count"] = 0
            state["drop_pongs"] = False
            state["sub_conn"] = None
        subscribed.clear()
        reconnected.clear()

        sub_ka = gate.RevalidationSubscriber(
            valkey_uri,
            internal_url,
            sessions,
            poll_sec=0.05,
            idle_ping_sec=0.15,
            read_timeout_sec=0.25,
            reconnect_delay_sec=0.05,
        )
        sub_ka.start(wait_ready_sec=2.0)
        assert subscribed.wait(timeout=2.0)
        time.sleep(0.35)
        err_ka = capsys.readouterr().err
        with state_lock:
            assert state["ping_count"] >= 1, "Expected idle keepalive PING"
            assert state["connect_count"] == 1, f"Healthy PING/pong should not reconnect: {state['connect_count']}"
        assert "Valkey Pub/Sub listener error" not in err_ka

        with state_lock:
            state["drop_pongs"] = True
        assert reconnected.wait(timeout=1.5), "Expected reconnect after half-open PING timeout"
        t_stop_ka = time.monotonic()
        sub_ka.stop()
        assert (time.monotonic() - t_stop_ka) < 0.5
        capsys.readouterr()
    finally:
        sub.stop()
        if sub_ka is not None:
            sub_ka.stop()
        internal_srv.shutdown()
        internal_srv.server_close()
        stop_srv.set()
        listener.close()


def test_p1_040_05_demucs_gpu_residency_and_batch_size_and_offline_cache(
    worker_overlay,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """P1-040-05 & P2-040-03: HTDemucs pins sub-models to target device, keeps batch_size=8 on CUDA, and reuses GCS HF hub blob offline."""
    import math
    torch = pytest.importorskip("torch")
    sep_mod = _load_module(
        "p1_040_05_separate",
        BACKEND_ROOT / "worker" / "overlay" / "acestep" / "api" / "http" / "separate.py",
    )

    # 1. Real PyTorch meta-device pinning: BagOfModels sub-models starting on CPU move to separator._device
    class _TrackedSub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scales = torch.nn.Parameter(torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float32), requires_grad=False)
            self.moved_to: list[str] = []
            self.batch_sizes: list[int] = []

        def to(self, *args: Any, **kwargs: Any):
            if args:
                self.moved_to.append(str(args[0]))
            elif "device" in kwargs:
                self.moved_to.append(str(kwargs["device"]))
            return super().to(*args, **kwargs)

        def forward(self, batch: torch.Tensor) -> torch.Tensor:
            self.batch_sizes.append(int(batch.shape[0]))
            return batch.unsqueeze(1) * self.scales.view(1, 4, 1, 1)

    class _TrackedBag(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sources = ["drums", "bass", "other", "vocals"]
            self.models = torch.nn.ModuleList([_TrackedSub(), _TrackedSub()])
            self.weights = [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
            self.segment = 0.1

        def forward(self, _x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError("Call `apply_model` on this.")

    bag_meta = _TrackedBag()
    assert next(bag_meta.models[0].parameters()).device.type == "cpu"
    assert next(bag_meta.models[1].parameters()).device.type == "cpu"
    sep_meta = types.SimpleNamespace(_model=bag_meta, _device="meta", _shifts=0, _segment=0.1, _overlap=0.0)
    resolved_meta = sep_mod._resolve_demucs_target_device(sep_meta)
    assert resolved_meta.type == "meta"
    pinned_meta = sep_mod._pin_demucs_model_to_device(bag_meta, resolved_meta)
    assert pinned_meta.type == "meta"
    for sub in bag_meta.models:
        assert next(sub.parameters()).device.type == "meta"
    # Mixed-device BagOfModels (sub 0 already on meta, sub 1 stranded on cpu) -> sub 1 is still moved individually
    bag_meta.models[1] = _TrackedSub()
    assert next(bag_meta.models[1].parameters()).device.type == "cpu"
    sep_mod._pin_demucs_model_to_device(bag_meta, resolved_meta)
    assert next(bag_meta.models[1].parameters()).device.type == "meta"
    assert any("meta" in d for d in bag_meta.models[1].moved_to)

    # 2. Simulated CUDA target device: sub-models starting on CPU are moved to cuda AND batch_size stays 8 (never drops to 2)
    cuda_dev = types.SimpleNamespace(type="cuda", index=0)

    class _FakeCudaParam:
        def __init__(self, dev: Any) -> None:
            self.device = dev

    class _FakeCudaTensor:
        def __init__(self, data: torch.Tensor, dev: Any) -> None:
            self._t = data
            self.device = dev

        @property
        def ndim(self) -> int:
            return self._t.ndim

        @property
        def shape(self):
            return self._t.shape

        def to(self, device: Any = None, dtype: Any = None, **_kw: Any) -> "_FakeCudaTensor":
            target = device if device is not None else self.device
            t = self._t.to(dtype=dtype) if dtype is not None else self._t
            return _FakeCudaTensor(t, target)

        def mean(self, *args: Any, **kwargs: Any) -> "_FakeCudaTensor":
            return _FakeCudaTensor(self._t.mean(*args, **kwargs), self.device)

        def std(self, *args: Any, **kwargs: Any) -> "_FakeCudaTensor":
            return _FakeCudaTensor(self._t.std(*args, **kwargs), self.device)

        def item(self) -> float:
            return float(self._t.item())

        def max(self, *args: Any, **kwargs: Any) -> "_FakeCudaTensor":
            return _FakeCudaTensor(self._t.max(*args, **kwargs), self.device)

        def clamp_min(self, val: float) -> "_FakeCudaTensor":
            return _FakeCudaTensor(self._t.clamp_min(val), self.device)

        def view(self, *shape: int) -> "_FakeCudaTensor":
            return _FakeCudaTensor(self._t.view(*shape), self.device)

        def float(self) -> "_FakeCudaTensor":
            return _FakeCudaTensor(self._t.float(), self.device)

        def __sub__(self, other: Any) -> "_FakeCudaTensor":
            o = other._t if isinstance(other, _FakeCudaTensor) else other
            return _FakeCudaTensor(self._t - o, self.device)

        def __add__(self, other: Any) -> "_FakeCudaTensor":
            o = other._t if isinstance(other, _FakeCudaTensor) else other
            return _FakeCudaTensor(self._t + o, self.device)

        def __iadd__(self, other: Any) -> "_FakeCudaTensor":
            o = other._t if isinstance(other, _FakeCudaTensor) else other
            self._t += o
            return self

        def __mul__(self, other: Any) -> "_FakeCudaTensor":
            o = other._t if isinstance(other, _FakeCudaTensor) else other
            return _FakeCudaTensor(self._t * o, self.device)

        def __truediv__(self, other: Any) -> "_FakeCudaTensor":
            o = other._t if isinstance(other, _FakeCudaTensor) else other
            return _FakeCudaTensor(self._t / o, self.device)

        def __getitem__(self, idx: Any) -> "_FakeCudaTensor":
            return _FakeCudaTensor(self._t[idx], self.device)

        def __setitem__(self, idx: Any, val: Any) -> None:
            v = val._t if isinstance(val, _FakeCudaTensor) else val
            self._t[idx] = v

    class _CudaSubModel:
        def __init__(self) -> None:
            self._param = _FakeCudaParam(types.SimpleNamespace(type="cpu", index=None))
            self.moved_devices: list[str] = []
            self.batch_sizes: list[int] = []
            self.eval_called = False

        def parameters(self):
            return iter([self._param])

        def to(self, dev: Any):
            self.moved_devices.append(getattr(dev, "type", str(dev)))
            self._param = _FakeCudaParam(dev)
            return self

        def eval(self):
            self.eval_called = True
            return self

        def __call__(self, batch: _FakeCudaTensor) -> _FakeCudaTensor:
            assert batch.device.type == "cuda", f"Expected CUDA batch, got {batch.device}"
            self.batch_sizes.append(int(batch.shape[0]))
            out = batch._t.unsqueeze(1).repeat(1, 4, 1, 1) * 0.25
            return _FakeCudaTensor(out, batch.device)

    class _CudaBagModel:
        def __init__(self) -> None:
            self.sources = ["drums", "bass", "other", "vocals"]
            self.models = [_CudaSubModel(), _CudaSubModel()]
            self.weights = [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
            self.segment = 0.1
            self.moved_devices: list[str] = []

        def to(self, dev: Any):
            self.moved_devices.append(getattr(dev, "type", str(dev)))
            for sub in self.models:
                sub.to(dev)
            return self

        def eval(self):
            return self

    fake_torch = types.SimpleNamespace(
        float32=torch.float32,
        float16=torch.float16,
        bfloat16=torch.bfloat16,
        cuda=types.SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: False),
        device=lambda d="cpu": cuda_dev if str(d).startswith("cuda") else types.SimpleNamespace(type=str(d), index=None),
        zeros=lambda shape, device=None, dtype=None: _FakeCudaTensor(torch.zeros(shape, dtype=dtype or torch.float32), device),
        ones_like=lambda x: _FakeCudaTensor(torch.ones_like(x._t), x.device),
        arange=lambda *a, device=None, dtype=None: _FakeCudaTensor(torch.arange(*a, dtype=dtype or torch.float32), device),
        cat=lambda items, dim=0: _FakeCudaTensor(torch.cat([x._t for x in items], dim=dim), items[0].device),
        stack=lambda items, dim=0: _FakeCudaTensor(torch.stack([x._t for x in items], dim=dim), items[0].device),
        tensor=lambda val, device=None, dtype=None: _FakeCudaTensor(torch.tensor(val, dtype=dtype or torch.float32), device),
        nn=types.SimpleNamespace(
            ModuleList=torch.nn.ModuleList,
            functional=types.SimpleNamespace(
                pad=lambda x, pad: _FakeCudaTensor(torch.nn.functional.pad(x._t, pad), x.device),
            ),
        ),
    )

    monkeypatch.delenv("ACESTEP_DEMUCS_BATCH_SIZE", raising=False)
    monkeypatch.setattr(sep_mod, "torch", fake_torch)
    cuda_bag = _CudaBagModel()
    sep_cuda = types.SimpleNamespace(_model=cuda_bag, _device="cuda", _shifts=0, _segment=0.1, _overlap=0.0)
    sr = 1000
    t = torch.arange(900, dtype=torch.float32) / float(sr)  # 9 segments of 100 samples
    wav_sig = _FakeCudaTensor(
        torch.stack([0.4 * torch.sin(2.0 * math.pi * 110.0 * t), 0.3 * torch.cos(2.0 * math.pi * 220.0 * t)], dim=0),
        types.SimpleNamespace(type="cpu", index=None),
    )
    cuda_stems = sep_mod._separate_demucs_gpu_batched(sep_cuda, wav_sig, sr)
    assert set(cuda_stems.keys()) == {"drums", "bass", "other", "vocals"}
    assert "cuda" in cuda_bag.moved_devices
    for sub in cuda_bag.models:
        assert sub._param.device.type == "cuda"
        assert sub.batch_sizes == [8, 1], f"Expected CUDA batch_size=8 -> [8, 1], got {sub.batch_sizes}"
    for stem in cuda_stems.values():
        assert stem.device.type == "cuda"

    # 3. warmup_demucs_separator warms _separate_demucs_gpu_batched directly (never calling upstream separate_tensor)
    warmup_calls: list[Any] = []

    class _NoSeparateTensorSep:
        samplerate = 44100
        _device = "cuda"
        _shifts = 0
        _segment = 0.1
        _overlap = 0.0

        def __init__(self, model: Any) -> None:
            self._model = model

        def separate_tensor(self, *_a: Any, **_kw: Any):
            raise AssertionError("warmup_demucs_separator must not call separate_tensor() on direct BagOfModels")

    fake_torch_warmup = types.SimpleNamespace(
        float32=torch.float32,
        float16=torch.float16,
        bfloat16=torch.bfloat16,
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
            synchronize=lambda: None,
        ),
        amp=types.SimpleNamespace(autocast=lambda *_a, **_kw: contextmanager(lambda: (yield))()),
        inference_mode=lambda: contextmanager(lambda: (yield))(),
        device=lambda d="cpu": cuda_dev if str(d).startswith("cuda") else types.SimpleNamespace(type=str(d), index=None),
        zeros=lambda shape, device=None, dtype=None: _FakeCudaTensor(torch.zeros(shape, dtype=dtype or torch.float32), device),
        nn=types.SimpleNamespace(ModuleList=torch.nn.ModuleList),
    )
    monkeypatch.setattr(sep_mod, "torch", fake_torch_warmup)

    def _spy_batched(sep_arg: Any, wav_arg: Any, sr_arg: int):
        warmup_calls.append((wav_arg.device.type, sr_arg))
        return {"drums": wav_arg}

    monkeypatch.setattr(sep_mod, "_separate_demucs_gpu_batched", _spy_batched)
    fresh_bag = _CudaBagModel()
    sep_mod.warmup_demucs_separator(_NoSeparateTensorSep(fresh_bag))
    assert warmup_calls == [("cuda", 44100)]
    assert all(sub._param.device.type == "cuda" for sub in fresh_bag.models)

    # 4. P2-040-03 + zero-pickle: _resolve_htdemucs_cache returns GCS-staged HF safetensors blob directly (ZERO .th symlink)
    from safetensors.torch import save_file as _save_safetensors

    st_tmp = tmp_path / "staged_blob.safetensors"
    _save_safetensors(
        {"weight": torch.ones((2, 2), dtype=torch.float16)},
        str(st_tmp),
        metadata={
            "klass": "demucs.htdemucs.HTDemucs",
            "args": "[]",
            "kwargs": json.dumps(
                {
                    "sources": ["drums", "bass", "other", "vocals"],
                    "audio_channels": 2,
                    "samplerate": 44100,
                    "segment": {"_type": "fraction", "numerator": 39, "denominator": 5},
                }
            ),
        },
    )
    st_bytes = st_tmp.read_bytes()
    st_sha = hashlib.sha256(st_bytes).hexdigest()
    monkeypatch.setattr(sep_mod, "_HTDEMUCS_CHECKPOINT_SHA256", st_sha)
    hub_blob = (
        tmp_path
        / "hub"
        / "models--adefossez--HTDemucs"
        / "blobs"
        / st_sha
    )
    hub_blob.parent.mkdir(parents=True, exist_ok=True)
    hub_blob.write_bytes(st_bytes)
    torch_hub_dir = tmp_path / "torch_hub_dir"
    monkeypatch.setenv("ACESTEP_CHECKPOINTS_DIR", str(tmp_path))
    monkeypatch.setenv("CHECKPOINTS_DIR", str(tmp_path))
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("ACESTEP_DEMUCS_DIR", raising=False)
    monkeypatch.setattr(
        sep_mod,
        "torch",
        types.SimpleNamespace(hub=types.SimpleNamespace(get_dir=lambda: str(torch_hub_dir))),
    )
    cache_kind, cache_path = sep_mod._resolve_htdemucs_cache()
    assert cache_kind == "safetensors"
    assert cache_path == hub_blob
    assert not (torch_hub_dir / "checkpoints" / sep_mod._HTDEMUCS_CHECKPOINT_NAME).exists()


def test_p0_demucs_safetensors_zero_pickle_loader(
    worker_overlay,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    """P0 live-bug regression (#634): load HTDemucs directly from .safetensors with zero torch.load, zero .th symlink, strict=True, and fail-closed validation."""
    from fractions import Fraction
    from safetensors.torch import save_file

    torch = pytest.importorskip("torch")
    sep_mod = _load_module(
        "p0_demucs_safetensors_separate",
        BACKEND_ROOT / "worker" / "overlay" / "acestep" / "api" / "http" / "separate.py",
    )

    captured_inits: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    strict_flags: list[bool] = []
    pinned_moves: list[str] = []

    class _HTDemucs(torch.nn.Module):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            captured_inits.append((args, dict(kwargs)))
            self.sources = list(kwargs["sources"])
            self.audio_channels = int(kwargs["audio_channels"])
            self.samplerate = int(kwargs["samplerate"])
            self.segment = kwargs["segment"]
            self.weight = torch.nn.Parameter(torch.zeros((4,), dtype=torch.float32), requires_grad=False)
            self.bias = torch.nn.Parameter(torch.zeros((4,), dtype=torch.float32), requires_grad=False)

        def load_state_dict(self, state_dict: Any, strict: bool = True, assign: bool = False):
            strict_flags.append(bool(strict))
            return super().load_state_dict(state_dict, strict=strict, assign=assign)

        def to(self, *args: Any, **kwargs: Any):
            if args:
                pinned_moves.append(str(args[0]))
            elif "device" in kwargs:
                pinned_moves.append(str(kwargs["device"]))
            return super().to(*args, **kwargs)

        def forward(self, batch: torch.Tensor) -> torch.Tensor:
            scales = self.weight.view(1, 4, 1, 1)
            return batch.unsqueeze(1) * scales

    class _Bag(torch.nn.Module):
        def __init__(self, models: list[Any], weights: Any = None, segment: Any = None) -> None:
            super().__init__()
            first = models[0]
            self.audio_channels = first.audio_channels
            self.samplerate = first.samplerate
            self.sources = first.sources
            self.models = torch.nn.ModuleList(models)
            self.weights = weights if weights is not None else [[1.0 for _ in first.sources] for _ in models]
            if segment is not None:
                self.segment = segment

        def to(self, *args: Any, **kwargs: Any):
            if args:
                pinned_moves.append(str(args[0]))
            elif "device" in kwargs:
                pinned_moves.append(str(kwargs["device"]))
            return super().to(*args, **kwargs)

        def forward(self, _x: torch.Tensor) -> torch.Tensor:
            raise NotImplementedError("Call `apply_model` on this.")

    class _Separator:
        def __init__(
            self,
            model: str = "htdemucs",
            repo: Any = None,
            device: str = "cpu",
            shifts: int = 1,
            overlap: float = 0.25,
            split: bool = True,
            segment: Any = None,
            jobs: int = 0,
            progress: bool = False,
            callback: Any = None,
            callback_arg: Any = None,
        ) -> None:
            self._name = model
            self._repo = repo
            self._load_model()
            self.update_parameter(
                device=device,
                shifts=shifts,
                overlap=overlap,
                split=split,
                segment=segment,
                jobs=jobs,
                progress=progress,
                callback=callback,
                callback_arg=callback_arg,
            )

        def _load_model(self) -> None:
            raise AssertionError("Separator._load_model()/torch.load() must never run for safetensors!")

        def update_parameter(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, f"_{k}", v)

        @property
        def samplerate(self) -> int:
            return self._samplerate

        @property
        def audio_channels(self) -> int:
            return self._audio_channels

        @property
        def model(self) -> Any:
            return self._model

    fake_demucs_pkg = types.ModuleType("demucs")
    fake_demucs_api = types.ModuleType("demucs.api")
    fake_demucs_api.Separator = _Separator
    fake_demucs_apply = types.ModuleType("demucs.apply")
    fake_demucs_apply.BagOfModels = _Bag
    fake_demucs_ht = types.ModuleType("demucs.htdemucs")
    fake_demucs_ht.HTDemucs = _HTDemucs
    fake_demucs_pkg.api = fake_demucs_api
    fake_demucs_pkg.apply = fake_demucs_apply
    fake_demucs_pkg.htdemucs = fake_demucs_ht

    monkeypatch.setitem(sys.modules, "demucs", fake_demucs_pkg)
    monkeypatch.setitem(sys.modules, "demucs.api", fake_demucs_api)
    monkeypatch.setitem(sys.modules, "demucs.apply", fake_demucs_apply)
    monkeypatch.setitem(sys.modules, "demucs.htdemucs", fake_demucs_ht)
    monkeypatch.setattr(sep_mod, "demucs", fake_demucs_pkg)

    # Forbid torch.load (pickle) and torch.hub external fetches completely
    def _forbid_torch_load(*_a: Any, **_kw: Any):
        raise AssertionError("torch.load() pickle path must NEVER be called for .safetensors!")

    monkeypatch.setattr(torch, "load", _forbid_torch_load)
    if hasattr(torch, "hub") and hasattr(torch.hub, "load_state_dict_from_url"):
        monkeypatch.setattr(torch.hub, "load_state_dict_from_url", _forbid_torch_load)

    torch_hub_dir = tmp_path / "torch_hub"
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(torch_hub_dir))

    def _write_blob(
        root: Path,
        *,
        klass: str = "demucs.htdemucs.HTDemucs",
        args_list: Optional[list[Any]] = None,
        kwargs_dict: Optional[dict[str, Any]] = None,
        tensors: Optional[dict[str, torch.Tensor]] = None,
    ) -> tuple[Path, str]:
        kw = (
            kwargs_dict
            if kwargs_dict is not None
            else {
                "sources": ["drums", "bass", "other", "vocals"],
                "audio_channels": 2,
                "samplerate": 44100,
                "segment": {"_type": "fraction", "numerator": 39, "denominator": 5},
            }
        )
        tmap = (
            tensors
            if tensors is not None
            else {
                "weight": torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float16),
                "bias": torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float16),
            }
        )
        raw_out = root / "tmp.safetensors"
        raw_out.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            tmap,
            str(raw_out),
            metadata={
                "klass": klass,
                "args": json.dumps(args_list if args_list is not None else []),
                "kwargs": json.dumps(kw),
            },
        )
        payload = raw_out.read_bytes()
        raw_out.unlink()
        sha = hashlib.sha256(payload).hexdigest()
        blob = root / "hub" / "models--adefossez--HTDemucs" / "blobs" / sha
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(payload)
        return blob, sha

    # 1. Happy path: loads real F16 .safetensors directly, decodes Fraction(39, 5), strict=True, pins device, zero .th symlink
    good_root = tmp_path / "good"
    good_blob, good_sha = _write_blob(good_root)
    monkeypatch.setenv("ACESTEP_CHECKPOINTS_DIR", str(good_root))
    monkeypatch.setenv("CHECKPOINTS_DIR", str(good_root))
    monkeypatch.setenv("HF_HOME", str(good_root))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("ACESTEP_DEMUCS_DIR", raising=False)
    monkeypatch.setattr(sep_mod, "_HTDEMUCS_CHECKPOINT_SHA256", good_sha)
    sep_mod._demucs_separator = None

    sep = sep_mod.get_separator()
    assert isinstance(sep, _Separator)
    assert sep._htdemucs_source == "safetensors"
    assert sep.samplerate == 44100
    assert sep.audio_channels == 2
    assert sep._shifts == 0
    assert sep._overlap == 0.1
    assert isinstance(sep._model, _Bag)
    assert len(sep._model.models) == 1
    inner = sep._model.models[0]
    assert captured_inits == [((), {"sources": ["drums", "bass", "other", "vocals"], "audio_channels": 2, "samplerate": 44100, "segment": Fraction(39, 5)})]
    assert isinstance(inner.segment, Fraction) and inner.segment == Fraction(39, 5)
    assert strict_flags == [True]
    assert torch.allclose(inner.weight, torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float32))
    assert not inner.training
    assert sep_mod._has_direct_demucs_model(sep) is True
    assert not (torch_hub_dir / "checkpoints" / sep_mod._HTDEMUCS_CHECKPOINT_NAME).exists()

    load_out = capsys.readouterr().out
    assert "source=safetensors" in load_out
    assert "model_device=cpu" in load_out

    # Direct batched separation works seamlessly on the safetensors-loaded separator
    stems = sep_mod._separate_demucs_gpu_batched(sep, torch.ones((2, 1600), dtype=torch.float32) * 0.5, 44100)
    assert set(stems.keys()) == {"drums", "bass", "other", "vocals"}

    # Verify get_separator() pins safetensors-loaded BagOfModels + HTDemucs onto a non-CPU target_device (real PyTorch meta device)
    pinned_moves.clear()
    sep_mod._demucs_separator = None
    with monkeypatch.context() as mp:
        mp.setattr(sep_mod, "_resolve_demucs_target_device", lambda _s, _w=None: torch.device("meta"))
        sep_pinned = sep_mod.get_separator()
    assert next(sep_pinned._model.models[0].parameters()).device.type == "meta"
    assert any("meta" in mv for mv in pinned_moves)
    pin_out = capsys.readouterr().out
    assert "source=safetensors" in pin_out
    assert "model_device=meta" in pin_out

    # Warmup logs verified model_device=cuda:0 and source=safetensors when CUDA is active
    class _Device:
        type = "cuda"
        index = 0

        def __str__(self) -> str:
            return "cuda:0"

    cuda0 = _Device()
    cuda_param = types.SimpleNamespace(device=cuda0)

    class _Sub:
        def parameters(self):
            return iter([cuda_param])

        def to(self, _d: Any):
            return self

        def eval(self):
            return self

        def __call__(self, x: Any):
            return x

    class _Model:
        sources = ["drums", "bass", "other", "vocals"]

        def __init__(self) -> None:
            self.models = [_Sub()]

        def to(self, _d: Any):
            return self

        def eval(self):
            return self

    warm_sep = types.SimpleNamespace(
        _model=_Model(),
        _device="cuda",
        _shifts=0,
        _segment=Fraction(39, 5),
        _overlap=0.1,
        samplerate=44100,
        _htdemucs_source="safetensors",
    )
    fake_torch_warm = types.SimpleNamespace(
        float32=torch.float32,
        float16=torch.float16,
        bfloat16=torch.bfloat16,
        cuda=types.SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True, synchronize=lambda: None),
        amp=types.SimpleNamespace(autocast=lambda *_a, **_kw: contextmanager(lambda: (yield))()),
        inference_mode=lambda: contextmanager(lambda: (yield))(),
        device=lambda d="cpu": cuda0 if str(d).startswith("cuda") else types.SimpleNamespace(type=str(d), index=None),
        zeros=lambda shape, device=None, dtype=None: types.SimpleNamespace(shape=shape, device=device, dtype=dtype),
        nn=types.SimpleNamespace(ModuleList=torch.nn.ModuleList),
    )
    with monkeypatch.context() as mp:
        mp.setattr(sep_mod, "torch", fake_torch_warm)
        mp.setattr(sep_mod, "_separate_demucs_gpu_batched", lambda _s, wav, _sr: {"drums": wav})
        sep_mod.warmup_demucs_separator(warm_sep)
    warm_out = capsys.readouterr().out
    assert "source=safetensors" in warm_out
    assert "model_device=cuda:0" in warm_out

    # 2. Fail-closed: disallowed klass in __metadata__ is rejected before instantiation
    for bad_klass in ("os.system", "demucs.demucs.Demucs"):
        bad_root = tmp_path / f"bad_klass_{bad_klass.replace('.', '_')}"
        _, bad_sha = _write_blob(bad_root, klass=bad_klass)
        monkeypatch.setenv("ACESTEP_CHECKPOINTS_DIR", str(bad_root))
        monkeypatch.setenv("CHECKPOINTS_DIR", str(bad_root))
        monkeypatch.setenv("HF_HOME", str(bad_root))
        monkeypatch.setattr(sep_mod, "_HTDEMUCS_CHECKPOINT_SHA256", bad_sha)
        sep_mod._demucs_separator = None
        with pytest.raises(ValueError, match="Disallowed HTDemucs safetensors klass"):
            sep_mod.get_separator()

    # 3. Fail-closed: SHA-256 checksum mismatch is rejected
    monkeypatch.setenv("ACESTEP_CHECKPOINTS_DIR", str(good_root))
    monkeypatch.setenv("CHECKPOINTS_DIR", str(good_root))
    monkeypatch.setenv("HF_HOME", str(good_root))
    monkeypatch.setattr(sep_mod, "_HTDEMUCS_CHECKPOINT_SHA256", good_sha)
    # Tamper the last byte of the blob (tensor payload) while keeping safetensors header intact
    tampered_bytes = bytearray(good_blob.read_bytes())
    tampered_bytes[-1] ^= 0xFF
    good_blob.write_bytes(bytes(tampered_bytes))
    sep_mod._demucs_separator = None
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        sep_mod.get_separator()

    # 4. Fail-closed: strict=True rejects missing/extra state_dict keys
    strict_root = tmp_path / "strict_fail"
    _, strict_sha = _write_blob(
        strict_root,
        tensors={"weight": torch.ones((4,), dtype=torch.float16), "unexpected_key": torch.ones((4,), dtype=torch.float16)},
    )
    monkeypatch.setenv("ACESTEP_CHECKPOINTS_DIR", str(strict_root))
    monkeypatch.setenv("CHECKPOINTS_DIR", str(strict_root))
    monkeypatch.setenv("HF_HOME", str(strict_root))
    monkeypatch.setattr(sep_mod, "_HTDEMUCS_CHECKPOINT_SHA256", strict_sha)
    sep_mod._demucs_separator = None
    with pytest.raises(RuntimeError, match="Unexpected key"):
        sep_mod.get_separator()

    # 5. Fail-closed: unsupported metadata _type is rejected
    bad_type_root = tmp_path / "bad_type"
    _, bad_type_sha = _write_blob(
        bad_type_root,
        kwargs_dict={
            "sources": ["drums", "bass", "other", "vocals"],
            "audio_channels": 2,
            "samplerate": 44100,
            "segment": {"_type": "eval", "code": "1+1"},
        },
    )
    monkeypatch.setenv("ACESTEP_CHECKPOINTS_DIR", str(bad_type_root))
    monkeypatch.setenv("CHECKPOINTS_DIR", str(bad_type_root))
    monkeypatch.setenv("HF_HOME", str(bad_type_root))
    monkeypatch.setattr(sep_mod, "_HTDEMUCS_CHECKPOINT_SHA256", bad_type_sha)
    sep_mod._demucs_separator = None
    with pytest.raises(ValueError, match="Unsupported HTDemucs metadata _type"):
        sep_mod.get_separator()

    # 6. Defense-in-depth: _stage_torch_hub_htdemucs refuses safetensors files, and safetensors misnamed as .th still resolves as safetensors
    misnamed_root = tmp_path / "misnamed"
    misnamed_dir = misnamed_root / "demucs"
    misnamed_dir.mkdir(parents=True)
    misnamed_blob, misnamed_sha = _write_blob(tmp_path / "misnamed_src")
    misnamed_th = misnamed_dir / sep_mod._HTDEMUCS_CHECKPOINT_NAME
    misnamed_th.write_bytes(misnamed_blob.read_bytes())
    with pytest.raises(ValueError, match="Refusing to stage safetensors"):
        sep_mod._stage_torch_hub_htdemucs(misnamed_th)
    monkeypatch.setenv("ACESTEP_CHECKPOINTS_DIR", str(misnamed_root))
    monkeypatch.setenv("CHECKPOINTS_DIR", str(misnamed_root))
    monkeypatch.setenv("HF_HOME", str(misnamed_root))
    monkeypatch.setattr(sep_mod, "_HTDEMUCS_CHECKPOINT_SHA256", misnamed_sha)
    kind_mis, path_mis = sep_mod._resolve_htdemucs_cache()
    assert kind_mis == "safetensors"
    assert path_mis == misnamed_th


def test_p1_040_06_cancel_path_skips_gc_empty_cache_and_inference_logger_exception(
    worker_overlay,
    monkeypatch: pytest.MonkeyPatch,
):
    """P1-040-06: Cancel path never runs synchronous gc.collect/torch.cuda.empty_cache or logger.exception(diagnose=True)."""
    import gc as real_gc
    from acestep.api.http import cancel as cancel_mod

    # Minimal stubs for upstream-only dependencies of generate_music.py and inference.py
    constants_stub = types.ModuleType("acestep.constants")
    constants_stub.DEFAULT_DIT_INSTRUCTION = "Fill the audio semantic mask based on the given conditions:"
    constants_stub.BPM_MIN = 30
    constants_stub.BPM_MAX = 300
    constants_stub.DURATION_MAX = 600
    constants_stub.TASK_TYPES = ("text2music", "repaint", "cover", "lego", "extract", "complete")
    constants_stub.VALID_TIME_SIGNATURES = ("2", "3", "4", "6")
    monkeypatch.setitem(sys.modules, "acestep.constants", constants_stub)

    splice_stub = types.ModuleType("acestep.core.generation.handler.repaint_waveform_splice")
    splice_stub.apply_repaint_waveform_splice = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "acestep.core.generation.handler.repaint_waveform_splice", splice_stub)

    gpu_cfg_stub = types.ModuleType("acestep.gpu_config")
    gpu_cfg_stub.DIT_INFERENCE_VRAM_PER_BATCH = {}
    gpu_cfg_stub.VRAM_SAFETY_MARGIN_GB = 1.0
    gpu_cfg_stub.get_dit_type_from_path = lambda _p: "xl_turbo"
    gpu_cfg_stub.get_effective_free_vram_gb = lambda: 64.0
    monkeypatch.setitem(sys.modules, "acestep.gpu_config", gpu_cfg_stub)

    log_info_calls: list[str] = []
    log_exc_calls: list[str] = []
    loguru_stub = types.ModuleType("loguru")
    loguru_stub.logger = types.SimpleNamespace(
        info=lambda msg, *a, **kw: log_info_calls.append(str(msg)),
        debug=lambda *_a, **_kw: None,
        warning=lambda *_a, **_kw: None,
        error=lambda *_a, **_kw: None,
        exception=lambda msg, *a, **kw: log_exc_calls.append(str(msg)),
    )
    monkeypatch.setitem(sys.modules, "loguru", loguru_stub)

    audio_utils = sys.modules["acestep.audio_utils"]
    audio_utils.AudioSaver = object
    audio_utils.apply_fade = lambda x, *_a: x
    audio_utils.generate_uuid_from_params = lambda _p: "uuid-test"
    audio_utils.normalize_audio = lambda x, *_a: x
    audio_utils.get_lora_weights_hash = lambda _h: ""

    gm_mod = _load_module(
        "p1_040_06_generate_music",
        OVERLAY_DIR / "acestep" / "core" / "generation" / "handler" / "generate_music.py",
    )
    inf_mod = _load_module(
        "p1_040_06_inference",
        OVERLAY_DIR / "acestep" / "inference.py",
    )
    rt_mod = _load_module(
        "p1_040_06_job_execution_runtime",
        OVERLAY_DIR / "acestep" / "api" / "job_execution_runtime.py",
    )

    gc_calls: list[int] = []
    empty_cache_calls: list[int] = []
    monkeypatch.setattr(real_gc, "collect", lambda *a, **kw: gc_calls.append(1) or 0)
    monkeypatch.setattr(gm_mod.gc, "collect", lambda *a, **kw: gc_calls.append(1) or 0)
    monkeypatch.setattr(gm_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gm_mod.torch.cuda, "empty_cache", lambda: empty_cache_calls.append(1), raising=False)

    # 1. GenerateMusicMixin.generate_music on JobCancelledError: 0 gc.collect, 0 empty_cache, 0 logger.exception
    class _CancellingHandler(gm_mod.GenerateMusicMixin):
        model = object()
        vae = object()
        text_tokenizer = object()
        text_encoder = object()
        sample_rate = 48000
        offload_to_cpu = False

        def _resolve_generate_music_progress(self, progress: Any):
            return progress

        def _resolve_generate_music_task(self, *, task_type: str, audio_code_string: Any, instruction: str):
            return task_type, instruction

        def _neutralize_cover_only_params(
            self,
            *,
            task_type: str,
            audio_cover_strength: float,
            cover_noise_strength: float,
            reference_audio: Any,
        ):
            return audio_cover_strength, cover_noise_strength

        def is_turbo_model(self) -> bool:
            return True

        def _prepare_generate_music_runtime(self, **_kw: Any) -> dict[str, Any]:
            return {
                "actual_batch_size": 1,
                "actual_seed_list": [42],
                "seed_value_for_ui": "42",
                "actual_retake_seed_list": [42],
                "retake_seed_value_for_ui": "42",
                "audio_duration": 10.0,
                "repainting_end": -1,
            }

        def _prepare_reference_and_source_audio(self, **_kw: Any):
            raise cancel_mod.JobCancelledError("Cancelled by user")

    handler = _CancellingHandler()
    with pytest.raises(cancel_mod.JobCancelledError):
        handler.generate_music(captions="cancel test")
    assert gc_calls == [], f"generate_music cancel path called gc.collect(): {gc_calls}"
    assert empty_cache_calls == [], f"generate_music cancel path called empty_cache(): {empty_cache_calls}"
    assert log_exc_calls == [], f"generate_music cancel path called logger.exception(): {log_exc_calls}"
    assert any("cancelled" in msg.lower() for msg in log_info_calls)

    # 2. inference.py generate_music / understand_music / create_sample / format_sample short-circuit JobCancelledError before logger.exception
    log_info_calls.clear()
    log_exc_calls.clear()

    class _CancelDit:
        model = object()
        config = types.SimpleNamespace(is_turbo=True)

        def is_turbo_model(self) -> bool:
            return True

        def prepare_seeds(self, batch_size: int, seed: Any, use_random_seed: bool):
            return [42] * batch_size, "42"

        def generate_music(self, **_kw: Any):
            raise cancel_mod.JobCancelledError("Cancelled by user")

    class _CancelLlm:
        llm_initialized = True

        def understand_audio_from_codes(self, **_kw: Any):
            raise cancel_mod.JobCancelledError("Cancelled by user")

        def create_sample_from_query(self, **_kw: Any):
            raise cancel_mod.JobCancelledError("Cancelled by user")

        def format_sample_from_input(self, **_kw: Any):
            raise cancel_mod.JobCancelledError("Cancelled by user")

    with pytest.raises(cancel_mod.JobCancelledError):
        inf_mod.generate_music(
            dit_handler=_CancelDit(),
            llm_handler=types.SimpleNamespace(llm_initialized=False),
            params=inf_mod.GenerationParams(task_type="text2music", caption="test", thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False),
            config=inf_mod.GenerationConfig(batch_size=1),
        )
    with pytest.raises(cancel_mod.JobCancelledError):
        inf_mod.understand_music(_CancelLlm(), audio_codes="1 2 3")
    with pytest.raises(cancel_mod.JobCancelledError):
        inf_mod.create_sample(_CancelLlm(), query="warm pad")
    with pytest.raises(cancel_mod.JobCancelledError):
        inf_mod.format_sample(_CancelLlm(), caption="warm pad", lyrics="")
    assert log_exc_calls == [], f"inference.py called logger.exception() on JobCancelledError: {log_exc_calls}"
    assert len(log_info_calls) >= 4

    # 3. job_execution_runtime.py finally block on JobCancelledError: 0 gc.collect, 0 empty_cache
    adapters_stub = types.ModuleType("acestep.api.adapters")

    async def _noop_prepare(_state: Any, _req: Any) -> None:
        return None

    adapters_stub.prepare_job_adapter = _noop_prepare
    monkeypatch.setitem(sys.modules, "acestep.api.adapters", adapters_stub)

    failed_calls: list[tuple[str, str]] = []

    class _MiniStore:
        client = None

        def mark_running(self, _jid: str) -> None:
            return None

        def update_progress(self, *_a: Any, **_kw: Any) -> None:
            return None

        def mark_failed(self, jid: str, reason: str) -> None:
            failed_calls.append((jid, reason))

    async def _run_cancel_runtime() -> None:
        app_state = types.SimpleNamespace(
            job_store=_MiniStore(),
            executor=None,
            handler=types.SimpleNamespace(offload_to_cpu=False),
            stats_lock=asyncio.Lock(),
            recent_durations=[],
            avg_job_seconds=0.0,
        )

        async def _fake_run_gpu(_state: Any, fn: Any, shared: bool = False):
            return fn()

        monkeypatch.setattr(rt_mod, "run_gpu", _fake_run_gpu)
        monkeypatch.setattr(rt_mod, "ensure_threadsafe_handlers", lambda *_a: None)
        monkeypatch.setattr(rt_mod, "lora_job_context", lambda *_a, **_kw: contextmanager(lambda: (yield))())
        await rt_mod.run_one_job_runtime(
            app_state=app_state,
            store=app_state.job_store,
            job_id="job-cancel-06",
            req=types.SimpleNamespace(model="acestep-v15-xl-sft"),
            ensure_models_initialized_fn=lambda _s: asyncio.sleep(0),
            select_generation_handler_fn=lambda **_kw: (app_state.handler, "acestep-v15-xl-sft"),
            get_model_name=lambda m: m,
            build_blocking_result_fn=lambda *_a: (_ for _ in ()).throw(cancel_mod.JobCancelledError("Cancelled by user")),
            update_progress_job_cache_fn=lambda **_kw: None,
            update_terminal_job_cache_fn=lambda **_kw: None,
            map_status=lambda s: s,
            result_key_prefix="p_",
            result_expire_seconds=60,
            log_fn=lambda _m: None,
        )

    asyncio.run(_run_cancel_runtime())
    assert failed_calls == [("job-cancel-06", "Cancelled by user")]
    assert gc_calls == [], f"job_execution_runtime cancel finally called gc.collect(): {gc_calls}"
    assert empty_cache_calls == [], f"job_execution_runtime cancel finally called empty_cache(): {empty_cache_calls}"


def test_p1_040_08_media_gcs_cross_pod_cache_zero_valkey_binary_writes(
    worker_overlay,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """P1-040-08: cross-pod audio staging uses same-region GCS with zero Valkey binary writes & <1 ms scheduling."""

    class _FakeNotFound(Exception):
        code = 404

    class _FakeBlob:
        def __init__(self, bucket: "_FakeBucket", name: str) -> None:
            self._bucket = bucket
            self.name = name

        def upload_from_filename(self, filename: str) -> None:
            gate = self._bucket.upload_gate
            if gate is not None:
                assert gate.wait(timeout=5.0), f"Timed out waiting on upload gate for {self.name}"
            delay = self._bucket.blob_delays.get(self.name, 0.0)
            if delay > 0:
                time.sleep(delay)
            raw = Path(filename).read_bytes()
            with self._bucket.lock:
                self._bucket.blobs[self.name] = raw
                self._bucket.upload_from_filename_calls.append((self.name, filename))

        def download_as_bytes(self) -> bytes:
            with self._bucket.lock:
                if self.name not in self._bucket.blobs:
                    raise _FakeNotFound(self.name)
                return self._bucket.blobs[self.name]

    class _FakeBucket:
        def __init__(self, name: str) -> None:
            self.name = name
            self.lock = threading.Lock()
            self.blobs: dict[str, bytes] = {}
            self.upload_from_filename_calls: list[tuple[str, str]] = []
            self.upload_gate: threading.Event | None = None
            self.blob_delays: dict[str, float] = {}

        def blob(self, name: str) -> _FakeBlob:
            return _FakeBlob(self, name)

    fake_bucket = _FakeBucket("rawchunks-acestep-us-central1")
    client_inits: list[str] = []

    class _FakeStorageClient:
        def bucket(self, name: str) -> _FakeBucket:
            client_inits.append(name)
            assert name == "rawchunks-acestep-us-central1"
            return fake_bucket

    google_pkg = types.ModuleType("google")
    google_cloud_pkg = types.ModuleType("google.cloud")
    google_storage_mod = types.ModuleType("google.cloud.storage")
    google_storage_mod.Client = _FakeStorageClient
    google_api_core_pkg = types.ModuleType("google.api_core")
    google_api_core_exc = types.ModuleType("google.api_core.exceptions")
    google_api_core_exc.NotFound = _FakeNotFound
    google_cloud_pkg.storage = google_storage_mod
    google_pkg.cloud = google_cloud_pkg
    google_pkg.api_core = google_api_core_pkg
    google_api_core_pkg.exceptions = google_api_core_exc
    for mod_name, mod_obj in (
        ("google", google_pkg),
        ("google.cloud", google_cloud_pkg),
        ("google.cloud.storage", google_storage_mod),
        ("google.api_core", google_api_core_pkg),
        ("google.api_core.exceptions", google_api_core_exc),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    monkeypatch.setenv("ACESTEP_GCS_BUCKET", "rawchunks-acestep-us-central1")
    monkeypatch.setenv("ACESTEP_CACHE_STEMS_IN_REDIS", "true")
    monkeypatch.setenv("ACESTEP_VALKEY_UPLOAD_TIMEOUT_SEC", "0")

    class _FakePipeline:
        def __init__(self, parent: "_RecordingValkeyClient", transaction: bool) -> None:
            self._parent = parent
            self._transaction = transaction
            self._ops: list[tuple[str, Any, Any]] = []

        def __enter__(self) -> "_FakePipeline":
            return self

        def __exit__(self, *_exc: Any) -> None:
            return None

        def set(self, key: str, value: Any, ex: Any = None) -> "_FakePipeline":
            self._ops.append((key, value, ex))
            return self

        def execute(self) -> list[bool]:
            with self._parent.lock:
                self._parent.pipeline_batches.append((self._transaction, list(self._ops)))
                for key, value, ex in self._ops:
                    self._parent.set_calls.append((key, value, ex))
                    self._parent.kv[key] = value
                self._parent.cond.notify_all()
            return [True] * len(self._ops)

    class _RecordingValkeyClient:
        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.cond = threading.Condition(self.lock)
            self.kv: dict[str, Any] = {}
            self.set_calls: list[tuple[str, Any, Any]] = []
            self.delete_calls: list[str] = []
            self.pipeline_batches: list[tuple[bool, list[tuple[str, Any, Any]]]] = []

        def pipeline(self, transaction: bool = True) -> _FakePipeline:
            return _FakePipeline(self, transaction)

        def set(self, key: str, value: Any, ex: Any = None) -> bool:
            with self.lock:
                self.set_calls.append((key, value, ex))
                self.kv[key] = value
                self.cond.notify_all()
            return True

        def get(self, key: str) -> Any:
            with self.lock:
                return self.kv.get(key)

        def delete(self, key: str) -> int:
            with self.lock:
                self.delete_calls.append(key)
                existed = 1 if key in self.kv else 0
                self.kv.pop(key, None)
                self.cond.notify_all()
            return existed

        def exists(self, key: str) -> int:
            with self.lock:
                return 1 if key in self.kv else 0

        def wait_pending_empty(self, expected_deletes: int, timeout: float = 5.0) -> bool:
            deadline = time.monotonic() + timeout
            with self.cond:
                while len(self.delete_calls) < expected_deletes or any(
                    k.startswith("worker:audio-pending:") for k in self.kv
                ):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self.cond.wait(timeout=remaining)
            return True

    valkey = _RecordingValkeyClient()
    store = types.SimpleNamespace(client=valkey)

    from acestep.api import media as media_mod

    # 1. Batch-stage 5 synthetic 5 MB .flac files via cache_audio_files(..., max_workers=5)
    flac_paths: list[Path] = []
    expected_payloads: dict[str, bytes] = {}
    chunk_5mb = 5 * 1024 * 1024
    for idx in range(5):
        stem_path = tmp_path / f"hybrid_stem_{idx}.flac"
        header = f"fLaC-stem-{idx:02d}-".encode("ascii")
        body = (bytes([65 + idx]) * (chunk_5mb - len(header)))
        payload = header + body
        assert len(payload) == chunk_5mb
        stem_path.write_bytes(payload)
        flac_paths.append(stem_path)
        expected_payloads[stem_path.name] = payload

    gate = threading.Event()
    fake_bucket.upload_gate = gate

    t0 = time.monotonic()
    media_mod.cache_audio_files(store, flac_paths, max_workers=5)
    schedule_elapsed = time.monotonic() - t0
    assert schedule_elapsed < 0.2, f"cache_audio_files blocked for {schedule_elapsed:.3f}s"

    # Exactly ONE pipelined Valkey batch with 5 tiny 1-byte pending flags (EX 60)
    assert len(valkey.pipeline_batches) == 1
    assert valkey.pipeline_batches[0][0] is False
    assert len(valkey.pipeline_batches[0][1]) == 5
    for p in flac_paths:
        assert valkey.exists(f"worker:audio-pending:{p.name}") == 1

    # Release GCS upload gate and wait deterministically for all 5 uploads + pending deletes
    gate.set()
    assert valkey.wait_pending_empty(expected_deletes=5, timeout=5.0), "Background GCS uploads did not finish"

    # Zero binary writes hit Valkey — ONLY 1-byte worker:audio-pending:* flags
    assert len(valkey.set_calls) == 5
    for key, val, ex in valkey.set_calls:
        assert key.startswith("worker:audio-pending:"), f"Unexpected Valkey key written: {key}"
        assert not key.startswith("worker:audio:bin:")
        assert not key.startswith("worker:audio:")
        assert len(val) <= 2, f"Non-flag payload written to Valkey ({len(val)} bytes) under {key}"
        assert ex == 60

    # All 5 .flac files exist byte-exact in gs://<bucket>/tmp-audio/<name>, streamed from disk, and pending keys cleared
    assert len(fake_bucket.upload_from_filename_calls) == 5
    for p in flac_paths:
        blob_key = f"tmp-audio/{p.name}"
        assert blob_key in fake_bucket.blobs
        assert fake_bucket.blobs[blob_key] == expected_payloads[p.name]
        assert valkey.exists(f"worker:audio-pending:{p.name}") == 0
    assert set(valkey.delete_calls) == {f"worker:audio-pending:{p.name}" for p in flac_paths}
    assert client_inits == ["rawchunks-acestep-us-central1"], "GCS bucket singleton must initialize once"

    # 2. Simulated Pod B fetch_cached_audio_bytes: immediate hit + delayed pending upload + missing 404
    fake_bucket.upload_gate = None
    assert media_mod.fetch_cached_audio_bytes(store, flac_paths[0]) == expected_payloads[flac_paths[0].name]

    delayed_path = tmp_path / "pod_a_delayed_stem.flac"
    delayed_bytes = b"fLaC" + (b"\x7a\x55" * (128 * 1024))
    delayed_path.write_bytes(delayed_bytes)
    fake_bucket.blob_delays[f"tmp-audio/{delayed_path.name}"] = 0.10

    t_sched = time.monotonic()
    media_mod.cache_audio_file(store, delayed_path)
    assert (time.monotonic() - t_sched) < 0.05, "cache_audio_file must return immediately while GCS uploads"

    t_fetch = time.monotonic()
    fetched_delayed = media_mod.fetch_cached_audio_bytes(store, delayed_path)
    fetch_elapsed = time.monotonic() - t_fetch
    assert fetched_delayed == delayed_bytes
    assert 0.08 <= fetch_elapsed < 2.0, f"Unexpected Pod B wait latency: {fetch_elapsed:.3f}s"
    assert valkey.wait_pending_empty(expected_deletes=6, timeout=5.0)
    assert all(k.startswith("worker:audio-pending:") and len(v) <= 2 for k, v, _ in valkey.set_calls)

    # Genuine missing blob returns None without waiting for the 15s deadline
    t_miss = time.monotonic()
    assert media_mod.fetch_cached_audio_bytes(store, tmp_path / "missing_stem.flac") is None
    assert (time.monotonic() - t_miss) < 0.5

    # 3. All 4 worker callers (separate.py, clean.py, swap.py, job_execution_runtime.py) route through
    #    cache_audio_files cleanly and execute mark_succeeded IMMEDIATELY while GCS uploads are still in flight!
    from acestep.api.http import clean as clean_mod
    from acestep.api.http import separate as separate_mod
    from acestep.api.http import swap as swap_mod
    from acestep.api import job_execution_runtime as rt_mod

    adapters_stub = types.ModuleType("acestep.api.adapters")

    async def _noop_prepare(_state: Any, _req: Any) -> None:
        return None

    adapters_stub.prepare_job_adapter = _noop_prepare
    monkeypatch.setitem(sys.modules, "acestep.api.adapters", adapters_stub)

    src_wav = tmp_path / "caller_src.wav"
    src_wav.write_bytes(b"RIFF0000WAVEfmt ")

    caller_outputs: dict[str, Path] = {}
    for label in ("sep", "clean", "swap", "gen"):
        out_file = tmp_path / f"{label}_caller_out.flac"
        out_file.write_bytes(f"fLaC-{label}-payload-".encode("ascii") + bytes([42]) * (64 * 1024))
        caller_outputs[label] = out_file

    class _TrackingJobStore:
        def __init__(self, vk: _RecordingValkeyClient) -> None:
            self.client = vk
            self.succeeded: list[tuple[str, dict[str, Any]]] = []
            self.failed: list[tuple[str, str]] = []

        def mark_running(self, _jid: str) -> None:
            return None

        def update_progress(self, *_a: Any, **_kw: Any) -> None:
            return None

        def mark_succeeded(self, jid: str, res: dict[str, Any]) -> None:
            self.succeeded.append((jid, res))

        def mark_failed(self, jid: str, reason: str) -> None:
            self.failed.append((jid, reason))

    caller_store = _TrackingJobStore(valkey)
    caller_gate = threading.Event()
    fake_bucket.upload_gate = caller_gate

    async def _run_all_four_callers() -> None:
        async def _fake_run_gpu(_state: Any, fn: Any, shared: bool = False):
            return fn()

        monkeypatch.setattr(separate_mod, "run_gpu", _fake_run_gpu)
        monkeypatch.setattr(clean_mod, "run_gpu", _fake_run_gpu)
        monkeypatch.setattr(swap_mod, "run_gpu", _fake_run_gpu)
        monkeypatch.setattr(rt_mod, "run_gpu", _fake_run_gpu)
        monkeypatch.setattr(
            separate_mod,
            "_execute",
            lambda *_a, **_kw: {"audio_paths": [str(caller_outputs["sep"])]},
        )
        monkeypatch.setattr(
            clean_mod,
            "_execute_clean",
            lambda *_a, **_kw: {"audio_paths": [str(caller_outputs["clean"])]},
        )
        monkeypatch.setattr(
            swap_mod,
            "_execute_swap_sync",
            lambda *_a, **_kw: {"audio_paths": [str(caller_outputs["swap"])]},
        )
        monkeypatch.setattr(rt_mod, "ensure_threadsafe_handlers", lambda *_a: None)
        monkeypatch.setattr(rt_mod, "lora_job_context", lambda *_a, **_kw: contextmanager(lambda: (yield))())

        state = types.SimpleNamespace(
            temp_audio_dir=str(tmp_path),
            job_store=caller_store,
            executor=None,
            handler=types.SimpleNamespace(offload_to_cpu=False),
            stats_lock=asyncio.Lock(),
            recent_durations=[],
            avg_job_seconds=0.0,
        )

        # All 4 callers MUST complete mark_succeeded() while caller_gate is STILL UNSET (proving zero blocking!)
        await separate_mod.execute_separation_job(state, caller_store, "job-sep-08", {"src_audio_path": str(src_wav)})
        await clean_mod.execute_clean_job(state, caller_store, "job-clean-08", {"src_audio_path": str(src_wav)})
        await swap_mod.execute_swap_job(state, caller_store, "job-swap-08", {"src_audio_path": str(src_wav)})
        await rt_mod.run_one_job_runtime(
            app_state=state,
            store=caller_store,
            job_id="job-gen-08",
            req=types.SimpleNamespace(model="acestep-v15-xl-turbo"),
            ensure_models_initialized_fn=lambda _s: asyncio.sleep(0),
            select_generation_handler_fn=lambda **_kw: (state.handler, "acestep-v15-xl-turbo"),
            get_model_name=lambda m: m,
            build_blocking_result_fn=lambda *_a: {"raw_audio_paths": [str(caller_outputs["gen"])]},
            update_progress_job_cache_fn=lambda **_kw: None,
            update_terminal_job_cache_fn=lambda **_kw: None,
            map_status=lambda s: s,
            result_key_prefix="p_",
            result_expire_seconds=60,
            log_fn=lambda _m: None,
        )

    t_callers = time.monotonic()
    asyncio.run(_run_all_four_callers())
    assert (time.monotonic() - t_callers) < 0.5, "Worker callers blocked before mark_succeeded()"
    assert [jid for jid, _ in caller_store.succeeded] == [
        "job-sep-08",
        "job-clean-08",
        "job-swap-08",
        "job-gen-08",
    ]
    assert caller_store.failed == []

    # All 4 pending keys are active before gate releases
    for out_file in caller_outputs.values():
        assert valkey.exists(f"worker:audio-pending:{out_file.name}") == 1

    caller_gate.set()
    assert valkey.wait_pending_empty(expected_deletes=10, timeout=5.0)
    for out_file in caller_outputs.values():
        assert fake_bucket.blobs[f"tmp-audio/{out_file.name}"] == out_file.read_bytes()
        assert valkey.exists(f"worker:audio-pending:{out_file.name}") == 0

    # Global invariant across the entire test: ZERO binary bytes ever written to Valkey!
    assert all(
        k.startswith("worker:audio-pending:") and len(v) <= 2
        for k, v, _ in valkey.set_calls
    ), f"Binary audio write leaked to Valkey: {[(k, len(v)) for k, v, _ in valkey.set_calls]}"


def test_p1_040_09_cleanup_o1_valkey_and_nonblocking_event_loop(
    worker_overlay,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """P1-040-09: cleanup_old_jobs + run_job_store_cleanup_loop + submit routes are O(1)-RTT and non-blocking."""
    from acestep.api.jobs.store import _JobStore
    from acestep.api.jobs import worker_loops

    class _LatencyCountingValkey:
        def __init__(self, rtt_sec: float = 0.015) -> None:
            self.rtt_sec = rtt_sec
            self.armed = False
            self.lock = threading.Lock()
            self.hashes: dict[str, dict[str, str]] = {}
            self.commands: list[tuple[str, str]] = []
            self.on_hkeys_in_flight: Any = None

        def _tick(self, cmd: str, key: str = "") -> None:
            if not self.armed:
                return
            with self.lock:
                self.commands.append((cmd, key))
            if self.rtt_sec > 0:
                time.sleep(self.rtt_sec)

        def ping(self) -> bool:
            return True

        def hexists(self, key: str, field: str) -> int:
            self._tick("hexists", key)
            with self.lock:
                return 1 if field in self.hashes.get(key, {}) else 0

        def hkeys(self, key: str) -> list[str]:
            hook = self.on_hkeys_in_flight
            with self.lock:
                snapshot = list(self.hashes.get(key, {}).keys())
            if callable(hook):
                hook()
            self._tick("hkeys", key)
            return snapshot

        def hgetall(self, key: str) -> dict[str, str]:
            self._tick("hgetall", key)
            with self.lock:
                return dict(self.hashes.get(key, {}))

        def hmget(self, key: str, keys: Any, *args: str) -> list[str | None]:
            self._tick("hmget", key)
            field_list = list(keys) if isinstance(keys, (list, tuple, set)) else [keys, *args]
            with self.lock:
                bucket = self.hashes.get(key, {})
                return [bucket.get(f) for f in field_list]

        def hget(self, key: str, field: str) -> str | None:
            self._tick("hget", key)
            with self.lock:
                return self.hashes.get(key, {}).get(field)

        def hset(self, key: str, field: str, value: str) -> int:
            self._tick("hset", key)
            with self.lock:
                bucket = self.hashes.setdefault(key, {})
                existed = field in bucket
                bucket[field] = value
                return 0 if existed else 1

        def hdel(self, key: str, *fields: str) -> int:
            self._tick("hdel", key)
            removed = 0
            with self.lock:
                bucket = self.hashes.get(key, {})
                for field in fields:
                    if field in bucket:
                        del bucket[field]
                        removed += 1
            return removed

        def eval(self, _script: str, numkeys: int, *args: Any) -> int:
            keys = args[:numkeys]
            argv = args[numkeys:]
            self._tick("eval", str(keys[0]) if keys else "")
            jobs_k, active_k, reqs_k, files_k, digests_k = keys
            cutoff = float(argv[0])
            removed = 0
            with self.lock:
                jobs = self.hashes.get(jobs_k, {})
                active = self.hashes.get(active_k, {})
                reqs = self.hashes.get(reqs_k, {})
                files = self.hashes.get(files_k, {})
                digests = self.hashes.get(digests_k, {})
                for job_id, raw in list(jobs.items()):
                    rec = json.loads(raw)
                    status = rec.get("status")
                    ts = float(rec.get("finished_at") or rec.get("created_at") or 0.0)
                    if (
                        status in ("succeeded", "failed")
                        and job_id not in active
                        and job_id not in files
                        and ts < cutoff
                    ):
                        jobs.pop(job_id, None)
                        reqs.pop(job_id, None)
                        digests.pop(job_id, None)
                        removed += 1
            return removed

    fake_valkey = _LatencyCountingValkey(rtt_sec=0.015)
    store = _JobStore(max_age_seconds=86400, client=fake_valkey, namespace="worker")

    now = time.time()
    old_ts = now - 100_000.0
    recent_ts = now - 60.0
    expired_temp_paths: list[Path] = []
    active_temp_paths: list[Path] = []

    # Populate 500 cached records + 100 worker:files entries (50 expired + 50 active)
    for idx in range(500):
        jid = f"job-{idx:04d}"
        if idx < 300:
            status = "succeeded" if idx % 2 == 0 else "failed"
            payload = {
                "job_id": jid,
                "status": status,
                "created_at": old_ts,
                "finished_at": old_ts,
                "stage": status,
                "progress": 1.0 if status == "succeeded" else 0.2,
                "env": "production",
            }
            raw = json.dumps(payload)
            fake_valkey.hashes.setdefault("worker:jobs", {})[jid] = raw
            fake_valkey.hashes.setdefault("worker:requests", {})[jid] = "{}"
            fake_valkey.hashes.setdefault("worker:digests", {})[jid] = f"dig-{idx}"
            if idx < 50:
                tf = tmp_path / f"expired_{idx:03d}.wav"
                tf.write_bytes(b"RIFF-expired")
                expired_temp_paths.append(tf)
                fake_valkey.hashes.setdefault("worker:files", {})[jid] = json.dumps([str(tf)])
            if 25 <= idx < 50:
                # Simulate remote completion on another pod (local cache still thinks 'running' -> exercises hmget!)
                rec = store.new_record(jid)
                rec.status = "running"
                store._records[jid] = rec
            else:
                store.decode(raw)
        elif idx < 450:
            payload = {
                "job_id": jid,
                "status": "succeeded",
                "created_at": recent_ts,
                "finished_at": recent_ts,
                "stage": "succeeded",
                "progress": 1.0,
                "env": "production",
            }
            raw = json.dumps(payload)
            fake_valkey.hashes.setdefault("worker:jobs", {})[jid] = raw
            fake_valkey.hashes.setdefault("worker:requests", {})[jid] = "{}"
            fake_valkey.hashes.setdefault("worker:digests", {})[jid] = f"dig-{idx}"
            store.decode(raw)
        else:
            status = "running" if idx % 2 == 0 else "queued"
            payload = {
                "job_id": jid,
                "status": status,
                "created_at": old_ts,
                "finished_at": None,
                "stage": status,
                "progress": 0.3 if status == "running" else 0.0,
                "env": "production",
            }
            raw = json.dumps(payload)
            fake_valkey.hashes.setdefault("worker:jobs", {})[jid] = raw
            fake_valkey.hashes.setdefault("worker:requests", {})[jid] = "{}"
            fake_valkey.hashes.setdefault("worker:digests", {})[jid] = f"dig-{idx}"
            tf = tmp_path / f"active_{idx:03d}.wav"
            tf.write_bytes(b"RIFF-active")
            active_temp_paths.append(tf)
            fake_valkey.hashes.setdefault("worker:files", {})[jid] = json.dumps([str(tf)])
            store.decode(raw)

    assert len(store._records) == 500
    assert len(fake_valkey.hashes["worker:files"]) == 100

    # 1-3. Run one cleanup tick concurrently with a 5 ms asyncio heartbeat on the event loop
    fake_valkey.armed = True
    logs: list[str] = []

    async def _run_cleanup_with_heartbeat() -> tuple[float, int]:
        max_jitter_ms = 0.0
        ticks = 0
        stop_hb = False

        async def _heartbeat() -> None:
            nonlocal max_jitter_ms, ticks
            while not stop_hb:
                t0 = time.perf_counter()
                await asyncio.sleep(0.005)
                jitter_ms = max(0.0, (time.perf_counter() - t0) * 1000.0 - 5.0)
                if jitter_ms > max_jitter_ms:
                    max_jitter_ms = jitter_ms
                ticks += 1

        sleep_calls = 0

        async def _one_tick_sleep(_sec: float) -> None:
            nonlocal sleep_calls
            sleep_calls += 1
            if sleep_calls == 1:
                await asyncio.sleep(0)
                return
            raise asyncio.CancelledError

        hb_task = asyncio.create_task(_heartbeat())
        try:
            await worker_loops.run_job_store_cleanup_loop(
                store,
                300,
                sleep_fn=_one_tick_sleep,
                log_fn=logs.append,
            )
        finally:
            stop_hb = True
            await hb_task
        return max_jitter_ms, ticks

    max_jitter_ms, heartbeat_ticks = asyncio.run(_run_cleanup_with_heartbeat())

    cmd_names = [cmd for cmd, _ in fake_valkey.commands]
    assert cmd_names.count("hexists") == 0, f"Forbidden hexists called: {fake_valkey.commands}"
    assert len(fake_valkey.commands) <= 5, f"Expected <= 5 O(1) Valkey RTTs, got {len(fake_valkey.commands)}: {fake_valkey.commands}"
    assert heartbeat_ticks >= 5, f"Heartbeat did not run during cleanup ({heartbeat_ticks} ticks)"
    assert max_jitter_ms < 25.0, f"Event-loop freeze detected during cleanup: max jitter {max_jitter_ms:.2f} ms"

    # Verify exact functional outcomes for 500 jobs + 100 files
    assert all(not p.exists() for p in expired_temp_paths)
    assert all(p.exists() for p in active_temp_paths)
    assert len(fake_valkey.hashes["worker:files"]) == 50
    assert len(fake_valkey.hashes["worker:jobs"]) == 200
    assert len(store._records) == 200
    assert len(store._terminal_statuses) == 150
    assert any("Cleaned up 300 old jobs" in line for line in logs)
    assert ("hgetall", "worker:jobs") not in fake_valkey.commands

    # 4. Concurrent new-job creation race test: job inserted into store._records while hkeys is in flight
    #    must NOT be pruned, and store._lock must NOT be held during hkeys!
    stale_rec = store.new_record("job-stale-before-hkeys")
    store._records["job-stale-before-hkeys"] = stale_rec
    store._terminal_statuses["job-stale-before-hkeys"] = (10, "succeeded")
    lock_free_during_hkeys = False

    def _insert_during_hkeys() -> None:
        nonlocal lock_free_during_hkeys
        acquired = store._lock.acquire(blocking=False)
        if acquired:
            lock_free_during_hkeys = True
            try:
                store._records["job-created-mid-hkeys"] = store.new_record("job-created-mid-hkeys")
                store._terminal_statuses["job-created-mid-hkeys"] = (12, "succeeded")
            finally:
                store._lock.release()

    fake_valkey.commands.clear()
    fake_valkey.on_hkeys_in_flight = _insert_during_hkeys
    store.cleanup_old_jobs()
    fake_valkey.on_hkeys_in_flight = None

    assert lock_free_during_hkeys is True, "store._lock was held during Valkey hkeys() RTT!"
    assert "job-created-mid-hkeys" in store._records, "Concurrently created job was erroneously pruned!"
    assert "job-created-mid-hkeys" in store._terminal_statuses
    assert "job-stale-before-hkeys" not in store._records, "Stale record before hkeys was not pruned!"
    assert "job-stale-before-hkeys" not in store._terminal_statuses
    assert [cmd for cmd, _ in fake_valkey.commands].count("hexists") == 0

    # 5. Verify release_task_route, clean, and swap submit handlers offload cache_audio_file & job_queue.admit
    #    off the asyncio event loop via asyncio.to_thread!
    parser_stub = types.ModuleType("acestep.api.http.release_task_request_parser")
    submit_upload = tmp_path / "submit_input.wav"
    submit_upload.write_bytes(b"RIFF0000WAVEfmt ")

    async def _fake_parse_release(**_kw: Any):
        return types.SimpleNamespace(prompt="offload-test"), [str(submit_upload)]

    parser_stub.parse_release_task_request = _fake_parse_release
    monkeypatch.setitem(sys.modules, "acestep.api.http.release_task_request_parser", parser_stub)

    from acestep.api.http import clean as clean_mod
    from acestep.api.http import release_task_route as release_mod
    from acestep.api.http import separate as sep_mod
    from acestep.api.http import swap as swap_mod

    call_threads: dict[str, list[int]] = {
        "cache_audio_file": [],
        "admit": [],
        "wait_store_get": [],
        "clean_local": [],
        "swap_local": [],
    }

    def _recording_cache_audio_file(_store: Any, _path: str) -> None:
        call_threads["cache_audio_file"].append(threading.get_ident())
        time.sleep(0.02)

    class _RecordingQueue:
        def admit(self, _req: Any, **kwargs: Any):
            call_threads["admit"].append(threading.get_ident())
            time.sleep(0.02)
            jid = kwargs.get("job_id") or f"jid-{len(call_threads['admit'])}"
            return types.SimpleNamespace(job_id=jid, status="queued"), 1

        async def wait(self, _task_id: str):
            await asyncio.sleep(5.0)

    class _RecordingWaitStore:
        def get(self, _task_id: str):
            call_threads["wait_store_get"].append(threading.get_ident())
            time.sleep(0.02)
            return types.SimpleNamespace(status="running")

    monkeypatch.setattr(release_mod, "cache_audio_file", _recording_cache_audio_file)
    monkeypatch.setattr(sep_mod, "_assert_model_ready", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        clean_mod,
        "_local_source",
        lambda src, *_a, **_kw: (call_threads["clean_local"].append(threading.get_ident()), time.sleep(0.02), Path(src))[2],
    )
    monkeypatch.setattr(
        swap_mod,
        "_local_source",
        lambda src, *_a, **_kw: (call_threads["swap_local"].append(threading.get_ident()), time.sleep(0.02), Path(src))[2],
    )
    monkeypatch.setattr(swap_mod, "validate_r2_asset_url", lambda u: (u, ["104.21.0.1"]))
    monkeypatch.setattr(swap_mod, "get_swapper", lambda: types.SimpleNamespace(oneshot_ready=True))
    monkeypatch.setenv("ACESTEP_WAIT_TIMEOUT_SEC", "0.01")

    app = FastAPI()
    app.state.temp_audio_dir = str(tmp_path)
    app.state.job_queue = _RecordingQueue()
    wait_store = _RecordingWaitStore()

    release_mod.register_release_task_route(
        app,
        lambda *_a, **_kw: None,
        lambda d: {"data": d, "code": 200},
        wait_store,
        object,
        object,
        lambda p: p,
        lambda *a: None,
        object,
        "",
        0.85,
        2.5,
        0.9,
    )
    clean_mod.register_clean_route(app, lambda: None, lambda d: {"data": d, "code": 200}, wait_store)
    swap_mod.register_swap_route(app, lambda: None, lambda d: {"data": d, "code": 200}, wait_store)

    route_map = {getattr(r, "path", ""): r.endpoint for r in app.routes if hasattr(r, "endpoint")}
    release_ep = route_map["/release_task"]
    wait_ep = route_map["/v1/wait"]
    clean_ep = route_map["/v1/voice/clean"]
    swap_ep = route_map["/v1/voice/swap"]
    instant_ep = route_map["/v1/voice/instant"]

    async def _verify_nonblocking_submits() -> tuple[int, float]:
        loop_tid = threading.get_ident()
        max_submit_jitter_ms = 0.0
        stop_hb = False

        async def _hb() -> None:
            nonlocal max_submit_jitter_ms
            while not stop_hb:
                t0 = time.perf_counter()
                await asyncio.sleep(0.005)
                jitter_ms = max(0.0, (time.perf_counter() - t0) * 1000.0 - 5.0)
                if jitter_ms > max_submit_jitter_ms:
                    max_submit_jitter_ms = jitter_ms

        class _FakeWaitReq:
            async def json(self) -> dict[str, Any]:
                return {"task_id": "wait-timeout-id"}

        fake_http_req = types.SimpleNamespace(app=app)
        hb_task = asyncio.create_task(_hb())
        try:
            r_rel = await release_ep(fake_http_req, None, "rel-09")
            assert r_rel["data"]["task_id"] == "rel-09"

            r_wait = await wait_ep(_FakeWaitReq(), None)
            assert r_wait["data"]["status"] == "running"

            r_clean = await clean_ep(
                clean_mod.CleanRequest(src_audio_path=str(submit_upload), wait=False),
                fake_http_req,
                "clean-09",
                None,
            )
            assert r_clean["data"]["task_id"] == "clean-09"

            r_swap = await swap_ep(
                swap_mod.SwapRequest(
                    src_audio_path=str(submit_upload),
                    model_url="https://cdn.rawchunks.space/voices/v1.pth",
                    model_digest="a" * 64,
                    wait=False,
                ),
                fake_http_req,
                "swap-09",
                None,
            )
            assert r_swap["data"]["task_id"] == "swap-09"

            r_inst = await instant_ep(
                swap_mod.InstantSwapRequest(
                    src_audio_path=str(submit_upload),
                    ref_audio_path=str(submit_upload),
                    wait=False,
                ),
                fake_http_req,
                "instant-09",
                None,
            )
            assert r_inst["data"]["task_id"] == "instant-09"
        finally:
            stop_hb = True
            await hb_task
        return loop_tid, max_submit_jitter_ms

    loop_tid, max_submit_jitter_ms = asyncio.run(_verify_nonblocking_submits())

    assert len(call_threads["cache_audio_file"]) == 1
    assert len(call_threads["admit"]) == 4
    assert len(call_threads["wait_store_get"]) == 1
    assert len(call_threads["clean_local"]) == 1
    assert len(call_threads["swap_local"]) == 3  # 1 in /voice/swap + 2 (src, ref) in /voice/instant
    for label, tids in call_threads.items():
        assert all(tid != loop_tid for tid in tids), (
            f"{label} ran synchronously on event-loop thread {loop_tid}: {tids}"
        )
    assert max_submit_jitter_ms < 25.0, (
        f"Event-loop freeze detected during submit/wait routes: max jitter {max_submit_jitter_ms:.2f} ms"
    )


def test_voice_96_hotfix_run_job_http_wait_shields_background_job_on_timeout(worker_overlay):
    """Detached shielded HTTP wait never cancels or fails a slow job when the HTTP wait times out."""
    from acestep.api import worker_runtime

    class _SlowStore:
        def __init__(self) -> None:
            self.records: dict[str, types.SimpleNamespace] = {
                "job-slow-96": types.SimpleNamespace(
                    job_id="job-slow-96",
                    status="queued",
                    result=None,
                    error=None,
                )
            }

        def get(self, jid: str):
            return self.records.get(jid)

        def mark_running(self, jid: str) -> None:
            self.records[jid].status = "running"

        def mark_succeeded(self, jid: str, result: dict[str, Any]) -> None:
            rec = self.records[jid]
            rec.status = "succeeded"
            rec.result = result

        def mark_failed(self, jid: str, error: str) -> None:
            rec = self.records[jid]
            rec.status = "failed"
            rec.error = error

    class _WaitQueue:
        def __init__(self, store: _SlowStore) -> None:
            self.store = store
            self.released = False

        async def wait(self, jid: str):
            while True:
                rec = self.store.get(jid)
                if rec is not None and rec.status in ("succeeded", "failed"):
                    return rec
                await asyncio.sleep(0.01)

        def release(self) -> None:
            self.released = True

    async def _run() -> None:
        store = _SlowStore()
        queue = _WaitQueue(store)
        cancelled_seen: list[bool] = []
        exec_calls = 0

        async def _slow_exec(jid: str) -> bool:
            nonlocal exec_calls
            exec_calls += 1
            store.mark_running(jid)
            try:
                await asyncio.sleep(0.25)
                store.mark_succeeded(jid, {"task_id": jid, "status": "ready", "audio_url": "/v1/audio?path=ok.wav"})
                return True
            except asyncio.CancelledError:
                cancelled_seen.append(True)
                raise

        app_state = types.SimpleNamespace(
            job_queue=queue,
            durable_queue=queue,
            execute_job_by_id=_slow_exec,
            active_http_tasks={},
        )

        # 1. Short HTTP wait times out at 0.05s without cancelling the 0.25s background job.
        rec, timed_out = await worker_runtime.run_job_http_wait(app_state, store, "job-slow-96", 0.05)
        assert timed_out is True
        assert rec is not None
        assert rec.status == "running"
        assert rec.error is None
        assert cancelled_seen == []
        bg_task = app_state.active_http_tasks.get("job-slow-96")
        assert bg_task is not None and not bg_task.cancelled()

        # 2. A second waiter reuses the in-flight task (no duplicate exec_fn) and observes completion.
        final_rec, final_timed_out = await worker_runtime.run_job_http_wait(app_state, store, "job-slow-96", 1.0)
        assert final_timed_out is False
        assert exec_calls == 1
        assert cancelled_seen == []
        assert final_rec is not None
        assert final_rec.status == "succeeded"
        assert final_rec.result["audio_url"] == "/v1/audio?path=ok.wav"
        assert store.get("job-slow-96").status == "succeeded"

        # 3. stop_durable_runtime cleanly drains active_http_tasks before releasing the queue lease.
        await worker_runtime.stop_durable_runtime(app_state)
        assert queue.released is True
        assert app_state.active_http_tasks == {}

    asyncio.run(_run())


def test_voice_96_hotfix_execute_swap_job_never_persists_empty_error(
    worker_overlay,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """execute_swap_job persists type name on empty-message exceptions and never poisons Valkey on non-user CancelledError."""
    from acestep.api.http import swap as swap_mod

    src_wav = tmp_path / "src.wav"
    src_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    class _TrackingStore:
        def __init__(self) -> None:
            self.client = None
            self.failed: list[tuple[str, str]] = []
            self.running: list[str] = []

        def mark_running(self, jid: str) -> None:
            self.running.append(jid)

        def mark_succeeded(self, _jid: str, _res: dict[str, Any]) -> None:
            raise AssertionError("should not succeed")

        def mark_failed(self, jid: str, error: str) -> None:
            self.failed.append((jid, error))

    state = types.SimpleNamespace(temp_audio_dir=str(tmp_path), executor=None)

    async def _run() -> None:
        # 1. Genuine RuntimeError("") must persist "RuntimeError", never empty "".
        store_err = _TrackingStore()

        async def _raise_empty_runtime(_state: Any, _fn: Any, shared: bool = False):
            raise RuntimeError("")

        monkeypatch.setattr(swap_mod, "run_gpu", _raise_empty_runtime)
        monkeypatch.setattr(swap_mod, "is_cancelled", lambda _s, _j: False)
        with pytest.raises(RuntimeError):
            await swap_mod.execute_swap_job(state, store_err, "job-empty-err", {"src_audio_path": str(src_wav)})
        assert store_err.failed == [("job-empty-err", "RuntimeError")]

        # 2. Spurious asyncio.CancelledError without user cancellation must re-raise WITHOUT calling mark_failed("").
        store_cancel = _TrackingStore()

        async def _raise_cancelled(_state: Any, _fn: Any, shared: bool = False):
            raise asyncio.CancelledError()

        monkeypatch.setattr(swap_mod, "run_gpu", _raise_cancelled)
        with pytest.raises(asyncio.CancelledError):
            await swap_mod.execute_swap_job(state, store_cancel, "job-spurious-cancel", {"src_audio_path": str(src_wav)})
        assert store_cancel.failed == []

    asyncio.run(_run())


def test_voice_96_hotfix_chunked_contentvec_matches_unchunked_length_and_values(worker_overlay):
    """Chunked O(T) _extract_contentvec_50hz matches unchunked output length and interior values cleanly."""
    torch = pytest.importorskip("torch")
    import numpy as np
    from acestep.api.http.swap import Swapper

    class _SyntheticContentVec(torch.nn.Module):
        def __init__(self, dim: int = 32) -> None:
            super().__init__()
            # Exact HuBERT/ContentVec 7-layer CNN stride=320 (RF=400 samples) + local conv context (RF=7 frames < pad=20)
            kernels = (10, 3, 3, 3, 3, 2, 2)
            strides = (5, 2, 2, 2, 2, 2, 2)
            layers: list[torch.nn.Module] = []
            in_ch = 1
            for k, s in zip(kernels, strides):
                layers.append(torch.nn.Conv1d(in_ch, dim, kernel_size=k, stride=s, padding=0))
                layers.append(torch.nn.GELU())
                in_ch = dim
            self.fe = torch.nn.Sequential(*layers)
            self.ctx = torch.nn.Conv1d(dim, dim, kernel_size=15, padding=7)
            self.norm = torch.nn.LayerNorm(dim)

        def forward(self, wav: torch.Tensor) -> dict[str, torch.Tensor]:
            h = self.fe(wav.unsqueeze(1))
            h = h + self.ctx(h)
            return {"last_hidden_state": self.norm(h.transpose(1, 2))}

    torch.manual_seed(42)
    model = _SyntheticContentVec(dim=32).eval()
    swapper = object.__new__(Swapper)
    swapper.device = "cpu"
    swapper.contentvec = model

    rng = np.random.default_rng(7)
    for n_samples in (320 * 350, 320 * 350 + 160):
        wav = rng.standard_normal(n_samples).astype(np.float32) * 0.25
        with torch.inference_mode():
            ref = model(torch.from_numpy(wav).unsqueeze(0))["last_hidden_state"][0].float().cpu().numpy()
        chunked = swapper._extract_contentvec_50hz(wav, chunk_frames=100, pad_frames=20)

        assert chunked.shape == ref.shape, f"Length mismatch for n={n_samples}: {chunked.shape} != {ref.shape}"
        assert chunked.dtype == np.float32
        max_abs = float(np.max(np.abs(chunked - ref)))
        cos_sim = float(
            np.sum(chunked * ref)
            / (np.linalg.norm(chunked) * np.linalg.norm(ref) + 1e-12)
        )
        assert max_abs < 1e-4, f"Max abs diff too large ({max_abs}) for n={n_samples}"
        assert cos_sim > 0.999, f"Cosine similarity too low ({cos_sim}) for n={n_samples}"


def test_voice_96_hotfix_startup_warms_hsvc_swapper_when_staged(
    worker_overlay,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    """startup_model_init.do_model_initialization eager-warms HSVC Swapper on boot whenever is_hsvc_staged() is True."""
    pytest.importorskip("torch")
    downloader = types.ModuleType("acestep.model_downloader")
    downloader.get_checkpoints_dir = lambda: tmp_path
    monkeypatch.setitem(sys.modules, "acestep.model_downloader", downloader)
    gpu_cfg = types.ModuleType("acestep.gpu_config")
    gpu_cfg.VRAM_AUTO_OFFLOAD_THRESHOLD_GB = 16
    gpu_cfg.get_gpu_config = lambda: types.SimpleNamespace(gpu_memory_gb=40.0)
    gpu_cfg.set_global_gpu_config = lambda _c: None
    monkeypatch.setitem(sys.modules, "acestep.gpu_config", gpu_cfg)
    llm_init = types.ModuleType("acestep.api.startup_llm_init")
    llm_init.initialize_llm_at_startup = lambda **_kw: None
    monkeypatch.setitem(sys.modules, "acestep.api.startup_llm_init", llm_init)

    from acestep.api import startup_model_init
    from acestep.api.http import swap as swap_mod

    monkeypatch.setattr(startup_model_init, "initialize_llm_at_startup", lambda **_kw: None)
    monkeypatch.setattr(startup_model_init, "get_checkpoints_dir", lambda: tmp_path)
    monkeypatch.setattr(startup_model_init.nanovllm, "install_fast_nanovllm", lambda _h: None)
    monkeypatch.setattr(startup_model_init.nanovllm, "warmup_llm_pipeline", lambda _h: None)
    monkeypatch.setenv("ACESTEP_CONFIG_PATH", "")
    monkeypatch.setenv("ACESTEP_INIT_DEMUCS", "false")
    monkeypatch.setenv("ACESTEP_INIT_ROFORMER", "false")
    monkeypatch.setenv("ACESTEP_WATERMARK_ENABLED", "false")

    calls: list[str] = []

    class _FakeRefEnc:
        def encode_audio(self, wav, sr: int):
            assert sr == 48000 and len(wav) == 96000
            calls.append("encode_audio")
            return ("g", "p")

    class _FakeSwapper:
        oneshot_ready = True
        _base_model = types.SimpleNamespace(config=types.SimpleNamespace(sample_rate=48000, hop_in=480))
        ref_encoder = _FakeRefEnc()

        def _extract_features_swiftf0(self, wav, orig_sr, target_sr, hop_in, **_kw):
            assert orig_sr == 48000 and target_sr == 48000 and hop_in == 480 and len(wav) == 96000
            calls.append("extract_features")
            return {"ok": True}

        def _synthesize(self, model, feats, **kw):
            assert model is self._base_model and feats == {"ok": True} and kw.get("ref_timbre") == ("g", "p")
            calls.append("synthesize")
            return None

    fake_swapper = _FakeSwapper()
    monkeypatch.setattr(swap_mod, "is_hsvc_staged", lambda: True)
    monkeypatch.setattr(swap_mod, "get_swapper", lambda: (calls.append("get_swapper"), fake_swapper)[1])

    app = types.SimpleNamespace(state=types.SimpleNamespace(gpu_config=types.SimpleNamespace(gpu_memory_gb=40.0)))
    startup_model_init.do_model_initialization(
        app=app,
        handler=None,
        llm_handler=None,
        handler2=None,
        handler3=None,
        config_path2="",
        config_path3="",
        get_project_root=lambda: str(tmp_path),
        get_model_name=lambda p: p,
        ensure_model_downloaded=lambda _m, d: d,
        env_bool=lambda _k, default=False: default,
    )

    assert calls == ["get_swapper", "extract_features", "encode_audio", "synthesize"]
    captured = capsys.readouterr().out
    assert "[API Server] HSVC Swapper warm-loaded on GPU (oneshot_ready=True)" in captured


def test_msst_6stem_vocal_isolation_prewire_clean_and_swap(
    worker_overlay,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """clean.py & swap.py route vocal isolation to clean-room msst-6stem-clean when staged or ACESTEP_CLEAN_ROOM_ONLY=true, failing closed 503 when unstaged."""
    from fastapi import HTTPException
    import numpy as np

    sep_mod = _load_module("acestep_separate_msst_iso_test", OVERLAY_DIR / "acestep" / "api" / "http" / "separate.py")
    monkeypatch.setitem(sys.modules, "acestep.api.http.separate", sep_mod)
    clean_mod = _load_module("acestep_clean_msst_iso_test", OVERLAY_DIR / "acestep" / "api" / "http" / "clean.py")
    swap_mod = _load_module("acestep_swap_msst_iso_test", OVERLAY_DIR / "acestep" / "api" / "http" / "swap.py")
    audio_utils = _load_module("acestep.audio_utils", OVERLAY_DIR / "acestep" / "audio_utils.py")
    monkeypatch.setitem(sys.modules, "acestep.audio_utils", audio_utils)

    sr = 48000
    t = np.arange(sr // 4, dtype=np.float32) / float(sr)
    vocals_stereo = np.stack(
        [0.35 * np.sin(2.0 * np.pi * 440.0 * t), 0.30 * np.sin(2.0 * np.pi * 440.0 * t)],
        axis=1,
    ).astype(np.float32)
    inst_stereo = np.stack(
        [0.25 * np.cos(2.0 * np.pi * 110.0 * t), 0.20 * np.cos(2.0 * np.pi * 165.0 * t)],
        axis=1,
    ).astype(np.float32)
    mix_stereo = (vocals_stereo + inst_stereo).astype(np.float32)
    src_wav = audio_utils.write_audio_array(tmp_path / "raw_mix.wav", mix_stereo, sample_rate=sr, audio_format="wav")
    ref_wav = audio_utils.write_audio_array(tmp_path / "ref_voice.wav", vocals_stereo, sample_rate=sr, audio_format="wav")
    mix_48k_ref = swap_mod._load_stereo_48k(src_wav)

    empty_msst = tmp_path / "empty_msst"
    staged_msst = tmp_path / "staged_msst"
    staged_ckpt = staged_msst / "6stem" / "latest" / "msst_6stem_clean.safetensors"
    staged_ckpt.parent.mkdir(parents=True, exist_ok=True)
    staged_ckpt.write_bytes(b"staged-clean-room-6stem-weights")

    sep_mod._msst_models.clear()
    sep_mod._roformer_separator = None

    class _FakeSwapper:
        oneshot_ready = True

        def convert(self, lead_mono, _sr, **_kw):
            return lead_mono * 0.9, {"pitch_shift_st": 0.0, "source_f0_hz": 440.0, "target_f0_hz": 440.0}

        def convert_oneshot(self, lead_mono, _sr, _ref_mono, _ref_sr, **_kw):
            return lead_mono * 0.85, {"pitch_shift_st": 0.0, "source_f0_hz": 440.0, "target_f0_hz": 440.0}

    monkeypatch.setattr(swap_mod, "public_url", lambda u: (u, ["104.21.0.1"]))
    monkeypatch.setattr(swap_mod, "get_swapper", lambda: _FakeSwapper())
    monkeypatch.setattr(
        clean_mod,
        "extract_swiftf0_100hz",
        lambda *_a, **_kw: (np.full(50, 440.0, dtype=np.float32), np.ones(50, dtype=np.float32)),
    )
    monkeypatch.setattr(clean_mod, "select_best_active_window", lambda mono, _sr, max_duration_sec=15.0: mono)
    monkeypatch.setattr(swap_mod, "_apply_final_watermark", lambda master, _code: (master, True))

    admitted_kinds: list[str] = []

    class _FakeQueue:
        def admit(self, _req: Any, *, kind: str, job_id: Any = None):
            admitted_kinds.append(kind)
            return types.SimpleNamespace(job_id=job_id or f"job-{len(admitted_kinds)}", status="queued"), 1

    app = FastAPI()
    app.state.temp_audio_dir = str(tmp_path)
    app.state.job_queue = _FakeQueue()
    clean_mod.register_clean_route(app, lambda: None, lambda d: {"data": d, "code": 200}, None)
    swap_mod.register_swap_route(app, lambda: None, lambda d: {"data": d, "code": 200}, None)
    client = TestClient(app)

    # 1. ACESTEP_CLEAN_ROOM_ONLY=true + 6stem unstaged -> BOTH clean.py & swap.py fail closed with sanitized 503.
    monkeypatch.setenv("ACESTEP_CLEAN_ROOM_ONLY", "true")
    monkeypatch.setenv("ACESTEP_MSST_DIR", str(empty_msst))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    assert sep_mod.resolve_vocal_isolation_model() == "6stem"
    assert sep_mod.is_msst_ready("6stem") is False

    def _forbid_bs_roformer(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise AssertionError("_execute_bs_roformer must NEVER be called when 6stem is selected")

    def _forbid_msst_unstaged(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise AssertionError("_execute_msst_mimo must NEVER be called when 6stem is unstaged")

    monkeypatch.setattr(sep_mod, "_execute_bs_roformer", _forbid_bs_roformer)
    monkeypatch.setattr(sep_mod, "_execute_msst_mimo", _forbid_msst_unstaged)

    for exc_call in (
        lambda: sep_mod.execute_vocal_isolation(tmp_path, src_wav, "iso-fail", need_instrumental=False, audio_format="wav"),
        lambda: clean_mod._execute_clean(tmp_path, src_wav, "clean-fail", isolate_lead=True, denoise=False, audio_format="wav"),
        lambda: swap_mod._execute_swap_sync(
            tmp_path,
            {"src": src_wav},
            "swap-fail",
            {"model_url": "https://cdn.rawchunks.space/voices/v1.pth", "model_digest": "a" * 64, "audio_format": "wav"},
            oneshot=False,
        ),
        lambda: swap_mod._execute_swap_sync(
            tmp_path,
            {"src": src_wav, "ref": ref_wav},
            "instant-fail",
            {"audio_format": "wav"},
            oneshot=True,
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            exc_call()
        assert exc_info.value.status_code == 503
        assert exc_info.value.detail == "This separation mode is temporarily unavailable"

    for path, payload in (
        ("/v1/voice/clean", {"src_audio_path": str(src_wav), "isolate_lead": True, "denoise": False, "wait": False}),
        (
            "/v1/voice/swap",
            {
                "src_audio_path": str(src_wav),
                "model_url": "https://cdn.rawchunks.space/voices/v1.pth",
                "model_digest": "a" * 64,
                "wait": False,
            },
        ),
        ("/v1/voice/instant", {"src_audio_path": str(src_wav), "ref_audio_path": str(ref_wav), "wait": False}),
    ):
        resp = client.post(path, json=payload)
        assert resp.status_code == 503, f"Expected 503 for {path}, got {resp.status_code}: {resp.text}"
        detail = resp.json()["detail"]
        assert detail == "This separation mode is temporarily unavailable"
        for leak in ("/", ".safetensors", "msst", "roformer", "gs://", "tmp"):
            assert leak not in detail.lower()
    assert admitted_kinds == []

    # 2. Staged 6stem -> BOTH clean.py & swap.py route strictly via _execute_msst_mimo(..., "vocals", "6stem", mimo_passes=2)
    #    under BOTH ACESTEP_CLEAN_ROOM_ONLY=true and ACESTEP_CLEAN_ROOM_ONLY=false (NEVER _execute_bs_roformer),
    #    reconstruct exact inst_stem = mix - vocals, and clean up temp stems.
    monkeypatch.setenv("ACESTEP_MSST_DIR", str(staged_msst))
    assert sep_mod.is_msst_ready("6stem") is True

    mimo_calls: list[tuple[str, str, str, str, int]] = []
    created_mimo_stems: list[Path] = []

    def _fake_msst_mimo(
        temp_dir: Path,
        source: Path,
        job_id: str,
        stem_type: str,
        mode: str,
        audio_format: str = "flac",
        mimo_passes: int = 2,
    ) -> dict[str, Any]:
        assert source == src_wav
        mimo_calls.append((job_id, stem_type, mode, audio_format, mimo_passes))
        voc_path = audio_utils.write_audio_array(
            temp_dir / f"{job_id}_vocals.wav",
            vocals_stereo,
            sample_rate=sr,
            audio_format="wav",
        )
        created_mimo_stems.append(voc_path)
        return {
            "task_id": job_id,
            "status": "ready",
            "stems": {"vocals": str(voc_path)},
            "audio_paths": [str(voc_path)],
            "metas": {"separator": f"msst_mimo_{mode}", "mimo_passes": mimo_passes},
        }

    monkeypatch.setattr(sep_mod, "_execute_msst_mimo", _fake_msst_mimo)

    captured_dsp: list[tuple[np.ndarray, np.ndarray]] = []

    def _capture_remix(
        swapped: np.ndarray,
        *,
        backing: Any,
        instrumental: np.ndarray,
        ref_lead: np.ndarray,
        blend: float,
        space: str,
        sample_rate: int = 48000,
    ):
        assert backing is None
        captured_dsp.append((instrumental.copy(), ref_lead.copy()))
        return swapped + instrumental, {"lufs_i": -14.0}

    monkeypatch.setattr(swap_mod, "_remix_with_dsp", _capture_remix)

    for flag in ("true", "false"):
        monkeypatch.setenv("ACESTEP_CLEAN_ROOM_ONLY", flag)
        assert sep_mod.resolve_vocal_isolation_model() == "6stem"
        mimo_calls.clear()
        created_mimo_stems.clear()
        captured_dsp.clear()
        admitted_kinds.clear()

        # Pre-admission routes accept clean / swap / instant cleanly when 6stem is staged
        assert client.post(
            "/v1/voice/clean",
            json={"src_audio_path": str(src_wav), "isolate_lead": True, "denoise": False, "wait": False},
        ).status_code == 200
        assert client.post(
            "/v1/voice/swap",
            json={
                "src_audio_path": str(src_wav),
                "model_url": "https://cdn.rawchunks.space/voices/v1.pth",
                "model_digest": "a" * 64,
                "wait": False,
            },
        ).status_code == 200
        assert client.post(
            "/v1/voice/instant",
            json={"src_audio_path": str(src_wav), "ref_audio_path": str(ref_wav), "wait": False},
        ).status_code == 200
        assert admitted_kinds == ["voice_clean", "voice_swap", "voice_instant"]

        # Execution: clean.py isolate_lead=True
        clean_res = clean_mod._execute_clean(
            tmp_path,
            src_wav,
            f"clean-msst-{flag}",
            isolate_lead=True,
            denoise=False,
            audio_format="wav",
        )
        assert clean_res["status"] == "ready"

        # Execution: swap.py raw mix (both regular swap & instant oneshot)
        swap_res = swap_mod._execute_swap_sync(
            tmp_path,
            {"src": src_wav},
            f"swap-msst-{flag}",
            {"model_url": "https://cdn.rawchunks.space/voices/v1.pth", "model_digest": "a" * 64, "audio_format": "wav"},
            oneshot=False,
        )
        assert swap_res["status"] == "ready"

        inst_res = swap_mod._execute_swap_sync(
            tmp_path,
            {"src": src_wav, "ref": ref_wav},
            f"instant-msst-{flag}",
            {"audio_format": "wav"},
            oneshot=True,
        )
        assert inst_res["status"] == "ready"

        assert mimo_calls == [
            (f"clean-msst-{flag}_iso", "vocals", "6stem", "wav", 2),
            (f"swap-msst-{flag}_sep", "vocals", "6stem", "wav", 2),
            (f"instant-msst-{flag}_sep", "vocals", "6stem", "wav", 2),
        ]
        assert len(created_mimo_stems) == 3
        assert all(not p.exists() for p in created_mimo_stems), "Temp MSST vocals stems were not cleaned up"

        # Exact instrumental reconstruction: inst_stem == mix_48k - orig_lead (no wasted 5-stem WAVs)
        assert len(captured_dsp) == 2
        for got_inst, got_lead in captured_dsp:
            assert np.allclose(got_inst, mix_48k_ref - got_lead, atol=1e-6)
            assert np.allclose(got_inst, inst_stereo.T, atol=1e-3)

    # 3. Transition default (ACESTEP_CLEAN_ROOM_ONLY=false + 6stem unstaged): zero behavior change -> bs_roformer
    monkeypatch.setenv("ACESTEP_CLEAN_ROOM_ONLY", "false")
    monkeypatch.setenv("ACESTEP_MSST_DIR", str(empty_msst))
    assert sep_mod.resolve_vocal_isolation_model() == "bs_roformer"

    roformer_seen: list[tuple[str, str, str]] = []
    monkeypatch.setattr(sep_mod, "_execute_msst_mimo", _forbid_msst_unstaged)
    monkeypatch.setattr(
        sep_mod,
        "_execute_bs_roformer",
        lambda _td, _src, jid, stem_type, audio_format="flac": (
            roformer_seen.append((jid, stem_type, audio_format)) or {"status": "ready", "audio_paths": []}
        ),
    )
    sep_mod.execute_vocal_isolation(tmp_path, src_wav, "j1", need_instrumental=False, audio_format="wav")
    sep_mod.execute_vocal_isolation(tmp_path, src_wav, "j2", need_instrumental=True, audio_format="wav")
    assert roformer_seen == [("j1", "vocals", "wav"), ("j2", "all", "wav")]




