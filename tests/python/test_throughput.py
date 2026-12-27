"""End-to-end unit tests verifying P0.1-P0.5 and P1.1 GPU worker & voice-train optimizations."""
from __future__ import annotations

import ast
import asyncio
import base64
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import threading
import time
import types
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[2]
OVERLAY_ROOT = BACKEND_ROOT / "worker" / "overlay"
TRAIN_ROOT = BACKEND_ROOT / "worker" / "train"
MIGRATE_SCRIPT = Path(
    "/Users/jabyl/.gemini/antigravity/brain/b899ceca-6d7d-482e-8b63-6ff9c7d3c010/scratch/migrate_dit_bf16.py"
)

if str(OVERLAY_ROOT) not in sys.path:
    sys.path.insert(0, str(OVERLAY_ROOT))


def _load_module(name: str, path: Path) -> types.ModuleType:
    parent = str(path.parent)
    added = parent not in sys.path
    if added:
        sys.path.insert(0, parent)
    try:
        spec = importlib.util.spec_from_file_location(name, str(path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added and parent in sys.path:
            sys.path.remove(parent)


# ---------------------------------------------------------------------------
# P0.1: voice-train silence gate, non-blocking progress tee, parallel GCS/R2
# ---------------------------------------------------------------------------


def test_p01_silence_check_error_mapping_and_zero_regex():
    train_src = (TRAIN_ROOT / "train.py").read_text(encoding="utf-8")
    tree = ast.parse(train_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "re" for alias in node.names), "train.py must not import re"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "re", "train.py must not import from re"

    pytest.importorskip("torch")
    train_mod = _load_module("train_p01_mod", TRAIN_ROOT / "train.py")

    sr = 48000
    t = np.arange(sr * 3, dtype=np.float32) / float(sr)
    loud_vocal = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    stats_ok = train_mod.analyze_wave_activity(loud_vocal, sr)
    assert stats_ok["active_sec"] >= 2.9
    assert stats_ok["peak_dbfs"] > -15.0

    near_silent = np.full(sr * 3, 1e-4, dtype=np.float32)  # -80 dBFS
    stats_silent = train_mod.analyze_wave_activity(near_silent, sr)
    assert stats_silent["active_sec"] == 0.0
    assert stats_silent["peak_dbfs"] < train_mod.MIN_PEAK_VOCAL_DBFS

    short_burst = np.zeros(sr * 4, dtype=np.float32)
    short_burst[: int(sr * 0.5)] = (0.2 * np.sin(2.0 * np.pi * 330.0 * t[: int(sr * 0.5)])).astype(np.float32)
    stats_short = train_mod.analyze_wave_activity(short_burst, sr)
    assert stats_short["active_sec"] < train_mod.MIN_ACTIVE_VOCAL_SEC

    assert train_mod.format_user_error(train_mod.SilentAudioError("silent")) == train_mod.USER_SILENT_VOCAL_ERROR
    assert (
        train_mod.format_user_error(RuntimeError("HSVC preprocess failed: No valid audio slices produced"))
        == train_mod.USER_SILENT_VOCAL_ERROR
    )
    assert train_mod.format_user_error(ValueError("bad input")) == "ValueError: bad input"


def test_p01_progress_stdout_tee_nonblocking_and_coalesced():
    pytest.importorskip("torch")
    train_mod = _load_module("train_p01_tee_mod", TRAIN_ROOT / "train.py")
    posted: list[dict[str, Any]] = []

    class _SlowCallback:
        def post_progress(self, **kw: Any) -> None:
            time.sleep(0.04)
            posted.append(kw)

    sink = io.StringIO()
    tee = train_mod._ProgressStdoutTee(
        sink,
        _SlowCallback(),
        total_epochs=150,
        total_steps=450,
        min_interval_sec=0.15,
    )
    t0 = time.monotonic()
    for ep in range(1, 151):
        tee.write(f"hsvc | epoch={ep} | step={ep * 3} | loss=0.12\n")
    write_elapsed = time.monotonic() - t0
    assert write_elapsed < 0.08, f"150 tee writes blocked GPU thread for {write_elapsed:.3f}s"

    tee.close()
    assert len(posted) >= 1
    assert len(posted) < 15, f"Expected coalesced callbacks, got {len(posted)}"
    assert posted[-1]["epoch"] == 150
    assert posted[-1]["step"] == 450
    assert posted[-1]["stage"] == "training"
    assert posted[-1]["progress"] == pytest.approx(0.90, abs=1e-4)


def test_p01_parallel_gcs_download_and_direct_r2_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("torch")
    train_mod = _load_module("train_p01_io_mod", TRAIN_ROOT / "train.py")

    # 1. Parallel GCS prefix download using ThreadPoolExecutor
    in_flight = 0
    max_in_flight = 0
    guard = threading.Lock()
    barrier = threading.Barrier(4, timeout=3.0)

    class _FakeBlob:
        def __init__(self, name: str, payload: bytes) -> None:
            self.name = name
            self._payload = payload
            self.size = len(payload)

        def download_to_filename(self, dst: str) -> None:
            nonlocal in_flight, max_in_flight
            with guard:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                pass
            Path(dst).write_bytes(self._payload)
            with guard:
                in_flight -= 1

    blobs = [_FakeBlob(f"voice/hsvc-base/file_{i}.bin", f"blob-payload-{i}".encode("utf-8")) for i in range(8)]

    class _FakeBucket:
        def list_blobs(self, prefix: str = ""):
            assert prefix == "voice/hsvc-base/"
            return blobs

    class _FakeClient:
        def bucket(self, name: str):
            assert name == "rawchunks-acestep-us-central1"
            return _FakeBucket()

    google_pkg = types.ModuleType("google")
    google_cloud = types.ModuleType("google.cloud")
    google_storage = types.ModuleType("google.cloud.storage")
    google_storage.Client = _FakeClient  # type: ignore[attr-defined]
    google_cloud.storage = google_storage  # type: ignore[attr-defined]
    google_pkg.cloud = google_cloud  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", google_pkg)
    monkeypatch.setitem(sys.modules, "google.cloud", google_cloud)
    monkeypatch.setitem(sys.modules, "google.cloud.storage", google_storage)

    dest = tmp_path / "gcs_dest"
    downloaded = train_mod._download_gcs_prefix("gs://rawchunks-acestep-us-central1/voice/hsvc-base", dest, max_workers=8)
    assert len(downloaded) == 8
    assert max_in_flight >= 4, f"Expected parallel GCS downloads, saw max_in_flight={max_in_flight}"
    for i in range(8):
        assert (dest / f"file_{i}.bin").read_bytes() == f"blob-payload-{i}".encode("utf-8")

    # 2. Direct parallel R2 presigned PUT uploads
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    pth = artifacts_dir / "model.pth"
    idx = artifacts_dir / "model.index"
    man = artifacts_dir / "manifest.json"
    pth.write_bytes(b"PTH-DATA-" * 128)
    idx.write_bytes(b"IDX-DATA-" * 64)
    man.write_text(json.dumps({"ok": True}), encoding="utf-8")

    cb = train_mod.CallbackClient("https://api.rawchunks.example/api/voices/internal/train/job-1", "tok-123")
    seen_req_files: list[dict[str, Any]] = []
    put_barrier = threading.Barrier(3, timeout=3.0)
    put_calls: dict[str, tuple[bytes, dict[str, str]]] = {}
    put_lock = threading.Lock()

    def _fake_request_upload_urls(files_spec: list[dict[str, Any]]):
        seen_req_files.extend(files_spec)
        uploads = {}
        for item in files_spec:
            fname = item["file"]
            b64_sha = base64.b64encode(bytes.fromhex(item["sha256"])).decode("ascii")
            uploads[fname] = {
                "url": f"https://r2.example/{fname}?sig=ok",
                "headers": {
                    "Content-Type": item["content_type"],
                    "Content-Length": str(item["bytes"]),
                    "x-amz-checksum-sha256": b64_sha,
                },
                "key": f"voices/job-1/{fname}",
                "public_url": f"https://cdn.example/voices/job-1/{fname}",
            }
        return uploads

    def _fake_put_presigned(url: str, path: Path, headers: dict[str, str]) -> None:
        put_barrier.wait()
        with put_lock:
            put_calls[path.name] = (path.read_bytes(), dict(headers))

    monkeypatch.setattr(cb, "request_upload_urls", _fake_request_upload_urls)
    monkeypatch.setattr(cb, "put_presigned_file", _fake_put_presigned)
    try:
        res = cb.upload_artifacts_parallel(
            [
                ("model.pth", pth, "application/octet-stream"),
                ("model.index", idx, "application/octet-stream"),
                ("manifest.json", man, "application/json"),
            ]
        )
    finally:
        cb.close()

    assert len(seen_req_files) == 3
    assert set(res.keys()) == {"model.pth", "model.index", "manifest.json"}
    assert set(put_calls.keys()) == {"model.pth", "model.index", "manifest.json"}
    for fname, path_obj in (("model.pth", pth), ("model.index", idx), ("manifest.json", man)):
        raw_bytes, hdrs = put_calls[fname]
        expected_sha = hashlib.sha256(path_obj.read_bytes()).hexdigest()
        assert raw_bytes == path_obj.read_bytes()
        assert res[fname]["sha256"] == expected_sha
        assert res[fname]["bytes"] == len(raw_bytes)
        assert hdrs["Content-Length"] == str(len(raw_bytes))
        assert hdrs["x-amz-checksum-sha256"] == base64.b64encode(bytes.fromhex(expected_sha)).decode("ascii")


# ---------------------------------------------------------------------------
# P0.2: Bounded GPU lanes (4 gen + 4 utility) and POST /v1/wait payload
# ---------------------------------------------------------------------------


def test_p02_bounded_gpu_lanes_isolate_generation_and_utility():
    from acestep.api import worker_runtime as wr

    for kind in ("separate", "voice_clean", "voice_swap", "voice_instant"):
        assert wr.resolve_job_lane(kind) == "utility"
    for kind in ("text2music", "cover", "repaint", "extract", "lego", None, ""):
        assert wr.resolve_job_lane(kind) == "generation"

    async def _run():
        state = types.SimpleNamespace(gen_lane_limit=4, utility_lane_limit=4)
        active = {"generation": 0, "utility": 0}
        max_active = {"generation": 0, "utility": 0}
        max_total = 0
        all_eight_running = asyncio.Event()
        release_all = asyncio.Event()

        async def _worker(kind: str):
            nonlocal max_total
            lane = wr.resolve_job_lane(kind)
            sem = wr.get_lane_semaphore(state, kind)
            async with sem:
                active[lane] += 1
                max_active[lane] = max(max_active[lane], active[lane])
                total = active["generation"] + active["utility"]
                max_total = max(max_total, total)
                if active["generation"] == 4 and active["utility"] == 4:
                    all_eight_running.set()
                await release_all.wait()
                active[lane] -= 1

        tasks = [asyncio.create_task(_worker("text2music")) for _ in range(5)] + [
            asyncio.create_task(_worker("voice_swap")) for _ in range(4)
        ]
        await asyncio.wait_for(all_eight_running.wait(), timeout=2.0)
        assert max_active["generation"] == 4
        assert max_active["utility"] == 4
        assert max_total == 8
        release_all.set()
        await asyncio.gather(*tasks)
        assert max_active["generation"] == 4
        assert max_active["utility"] == 4

    asyncio.run(_run())


def test_p02_wait_endpoint_returns_terminal_item_or_timeout(monkeypatch: pytest.MonkeyPatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    parser_stub = types.ModuleType("acestep.api.http.release_task_request_parser")
    parser_stub.parse_release_task_request = mock.AsyncMock()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "acestep.api.http.release_task_request_parser", parser_stub)
    monkeypatch.delitem(sys.modules, "acestep.api.http.release_task_route", raising=False)
    from acestep.api.http import release_task_route as route_mod

    app = FastAPI()
    app.state.job_queue = mock.MagicMock()

    records = {
        "ok-1": types.SimpleNamespace(
            status="succeeded",
            result={"audio_paths": ["/tmp/song.wav"], "metas": {"bpm": 120}},
            error=None,
            created_at=100.0,
            progress_text="done",
        ),
        "err-1": types.SimpleNamespace(
            status="failed",
            result=None,
            error="GPU OOM",
            created_at=101.0,
            progress_text="",
        ),
        "run-1": types.SimpleNamespace(
            status="running",
            result=None,
            error=None,
            created_at=102.0,
            progress_text="step 4/8",
        ),
    }

    async def _fake_wait(_app_state, _store, task_id: str, _timeout: float):
        if task_id == "missing":
            raise RuntimeError("unknown")
        if task_id == "run-1":
            return records[task_id], True
        return records[task_id], False

    monkeypatch.setattr(route_mod, "run_job_http_wait", _fake_wait)
    route_mod.register_release_task_route(
        app=app,
        verify_token_from_request=lambda *_a, **_kw: None,
        wrap_response=lambda data: {"code": 200, "data": data},
        store=types.SimpleNamespace(),
        request_parser_cls=object,
        request_model_cls=object,
        validate_audio_path=lambda p: p,
        save_upload_to_temp=lambda f: f,
        upload_file_type=object,
        default_dit_instruction="",
        lm_default_temperature=0.85,
        lm_default_cfg_scale=2.0,
        lm_default_top_p=0.9,
    )

    client = TestClient(app)
    r_ok = client.post("/v1/wait", json={"task_id": "ok-1"})
    assert r_ok.status_code == 200
    d_ok = r_ok.json()["data"]
    assert d_ok["task_id"] == "ok-1"
    assert d_ok["status"] == "succeeded"
    assert d_ok["timed_out"] is False
    assert d_ok["item"]["task_id"] == "ok-1"
    assert d_ok["item"]["status"] == 1
    assert "song.wav" in d_ok["item"]["result"]

    r_err = client.post("/wait", json={"task_id": "err-1"})
    assert r_err.status_code == 200
    d_err = r_err.json()["data"]
    assert d_err["status"] == "failed"
    assert d_err["timed_out"] is False
    assert d_err["item"]["status"] == 2

    r_to = client.post("/v1/wait", json={"task_id": "run-1"})
    assert r_to.status_code == 200
    d_to = r_to.json()["data"]
    assert d_to == {"task_id": "run-1", "status": "running", "timed_out": True}

    r_404 = client.post("/v1/wait", json={"task_id": "missing"})
    assert r_404.status_code == 404


# ---------------------------------------------------------------------------
# P0.3: Declarative deploy.mjs env, gcs.py DirectPath gRPC, BF16 migration
# ---------------------------------------------------------------------------


def test_p03_deploy_mjs_declarative_env_and_voice_train_timeout():
    script = (
        "import { buildCloudRunServiceUpdateArgs } from './deploy.mjs';\n"
        "const args = buildCloudRunServiceUpdateArgs({\n"
        "  name: 'acestep',\n"
        "  image: 'gcr.io/demo/acestep:tag',\n"
        "  manifest: 'deploy/gpu.yaml',\n"
        "  regionName: 'us-central1',\n"
        "});\n"
        "console.log(JSON.stringify(args));\n"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(BACKEND_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    args = json.loads(proc.stdout)
    assert args[:4] == ["run", "services", "update", "acestep"]
    assert args[args.index("--image") + 1] == "gcr.io/demo/acestep:tag"
    assert "--set-env-vars" in args
    assert "--set-secrets" in args
    assert "--update-env-vars" not in args
    assert "--update-secrets" not in args
    assert args[args.index("--concurrency") + 1] == "12"
    assert args[args.index("--timeout") + 1] == "600s"

    deploy_src = (BACKEND_ROOT / "deploy.mjs").read_text(encoding="utf-8")
    assert "taskTimeout: '900s'" in deploy_src
    assert "'--task-timeout'" in deploy_src

    env_blob = args[args.index("--set-env-vars") + 1]
    for required in (
        "ACESTEP_HTTP_WORKERS=8",
        "ACESTEP_GEN_LANE_LIMIT=4",
        "ACESTEP_UTILITY_LANE_LIMIT=4",
        "ACESTEP_VALKEY_UPLOAD_TIMEOUT_SEC=15.0",
        "ACESTEP_LM_GPU_MEMORY_UTILIZATION=0.50",
        "ACESTEP_MSST_BATCH_SIZE=8",
        "ACESTEP_LM_KV_DTYPE=fp8_e4m3",
        "ACESTEP_INIT_SWAPPER=true",
        "ACESTEP_INIT_ISOLATOR=true",
    ):
        assert required in env_blob
    for purged in (
        "ACESTEP_TRAINING_URL",
        "ACESTEP_MAX_EXECUTORS",
        "GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS",
        "ACESTEP_INIT_DEMUCS",
        "ACESTEP_ROFORMER_BATCH_SIZE",
        "ACESTEP_ROFORMER_FP16",
    ):
        assert purged not in env_blob


def test_p03_gcs_pwrite_buffer_and_directpath_grpc_staging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from acestep.api import gcs as gcs_mod

    # 1. _PwriteBuffer write/tell/flush at arbitrary offset
    p = tmp_path / "pwrite.bin"
    fd = os.open(str(p), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, 16)
        buf = gcs_mod._PwriteBuffer(fd, 4)
        assert buf.write(b"HELLO") == 5
        assert buf.tell() == 5
        buf.flush()
        assert buf.write(b"WORLD") == 5
        assert buf.tell() == 10
    finally:
        os.close(fd)
    assert p.read_bytes()[4:14] == b"HELLOWORLD"

    # 2. _stage_objects_grpc downloads multi-slice object & retries transient errors
    payload = bytes((i % 251 for i in range(40 * 1024)))
    out_file = tmp_path / "model.safetensors"
    out_fd = os.open(str(out_file), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    os.ftruncate(out_fd, len(payload))

    attempts = {"count": 0}
    client_closed = {"closed": False}

    class _FakeGrpcClient:
        def __init__(self, attempt_direct_path: bool = False) -> None:
            assert attempt_direct_path is True

        async def close(self) -> None:
            client_closed["closed"] = True

    class _FakeMRD:
        @classmethod
        async def create_mrd(cls, client, *, bucket_name: str, object_name: str):
            assert bucket_name == "rapid-bucket"
            assert object_name == "dit/model.safetensors"
            return cls()

        async def download_ranges(self, reqs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise IOError("transient gRPC stream reset")
            for start, length, buf in reqs:
                buf.write(payload[start : start + length])

        async def close(self) -> None:
            return None

    g_pkg = types.ModuleType("google")
    g_cloud = types.ModuleType("google.cloud")
    g_storage = types.ModuleType("google.cloud.storage")
    g_asyncio = types.ModuleType("google.cloud.storage.asyncio")
    g_client_mod = types.ModuleType("google.cloud.storage.asyncio.async_grpc_client")
    g_mrd_mod = types.ModuleType("google.cloud.storage.asyncio.async_multi_range_downloader")
    g_client_mod.AsyncGrpcClient = _FakeGrpcClient  # type: ignore[attr-defined]
    g_mrd_mod.AsyncMultiRangeDownloader = _FakeMRD  # type: ignore[attr-defined]
    for mod_name, mod_obj in (
        ("google", g_pkg),
        ("google.cloud", g_cloud),
        ("google.cloud.storage", g_storage),
        ("google.cloud.storage.asyncio", g_asyncio),
        ("google.cloud.storage.asyncio.async_grpc_client", g_client_mod),
        ("google.cloud.storage.asyncio.async_multi_range_downloader", g_mrd_mod),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    try:
        gcs_mod._stage_objects_grpc("rapid-bucket", [("dit/model.safetensors", len(payload))], {"dit/model.safetensors": out_fd})
    finally:
        os.close(out_fd)

    assert attempts["count"] == 2
    assert client_closed["closed"] is True
    assert out_file.read_bytes() == payload


def test_p03_bf16_dit_migration_script_exact_verification(tmp_path: Path):
    if not MIGRATE_SCRIPT.is_file():
        pytest.skip("BF16 scratch migration script not present")
    torch = pytest.importorskip("torch")
    st_torch = pytest.importorskip("safetensors.torch")

    mig = _load_module("migrate_dit_bf16_test", MIGRATE_SCRIPT)
    src_dir = tmp_path / "src_model"
    dst_dir = tmp_path / "dst_model"
    src_dir.mkdir()

    s1_tensors = {
        "blocks.0.weight": torch.randn(32, 64, dtype=torch.float32),
        "blocks.0.bias": torch.randn(32, dtype=torch.float32),
        "blocks.0.step_id": torch.tensor([1, 2, 3], dtype=torch.int64),
    }
    s2_tensors = {
        "blocks.1.weight": torch.randn(64, 32, dtype=torch.float32),
        "blocks.1.native_bf16": torch.randn(16, dtype=torch.bfloat16),
    }
    st_torch.save_file(s1_tensors, str(src_dir / "model-00001-of-00002.safetensors"))
    st_torch.save_file(s2_tensors, str(src_dir / "model-00002-of-00002.safetensors"))
    index_doc = {
        "metadata": {"total_size": 999999},
        "weight_map": {
            **{k: "model-00001-of-00002.safetensors" for k in s1_tensors},
            **{k: "model-00002-of-00002.safetensors" for k in s2_tensors},
        },
    }
    (src_dir / "model.safetensors.index.json").write_text(json.dumps(index_doc), encoding="utf-8")

    manifest = mig.convert_local_model_dir(src_dir, dst_dir)
    assert manifest["target_dtype"] == "bfloat16"
    assert len(manifest["shards"]) == 2
    assert manifest["total_dst_bytes"] < manifest["total_src_bytes"] * 0.65

    out1 = st_torch.load_file(str(dst_dir / "model-00001-of-00002.safetensors"))
    out2 = st_torch.load_file(str(dst_dir / "model-00002-of-00002.safetensors"))
    assert out1["blocks.0.weight"].dtype == torch.bfloat16
    assert out1["blocks.0.bias"].dtype == torch.bfloat16
    assert out1["blocks.0.step_id"].dtype == torch.int64
    assert torch.equal(out1["blocks.0.weight"], s1_tensors["blocks.0.weight"].to(torch.bfloat16))
    assert out2["blocks.1.weight"].dtype == torch.bfloat16
    assert torch.equal(out2["blocks.1.native_bf16"], s2_tensors["blocks.1.native_bf16"])

    new_idx = json.loads((dst_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert new_idx["metadata"]["total_size"] == manifest["index"]["total_size"]


# ---------------------------------------------------------------------------
# P0.4: Native FP16 HSVC, narrowed _SWAP_LOCK, 4-session SwiftF0 pool, isolator
# ---------------------------------------------------------------------------


def test_p04_hsvc_prefers_fp16_preserves_norms_and_matches_fp32_fidelity(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from acestep.api.http import swap as swap_mod
    from hsvc.vc.model import HSVCConfig, HSVCGenerator
    from hsvc.vc.speaker_encoder import HSVCReferenceEncoder, HSVCReferenceEncoderConfig

    # Checkpoint preference: *_fp16.pth beats FP32 and excludes *_d.pth
    (tmp_path / "HSVC-Base-48k_d.pth").write_bytes(b"disc")
    (tmp_path / "HSVC-Base-48k.pth").write_bytes(b"fp32")
    (tmp_path / "HSVC-Base-48k_fp16.pth").write_bytes(b"fp16")
    chosen = swap_mod._select_preferred_checkpoint(list(tmp_path.glob("*.pth")), exclude_suffix="_d.pth")
    assert chosen is not None and chosen.name == "HSVC-Base-48k_fp16.pth"

    # Real HSVCGenerator(use_v4_vocoder=True) + real HSVCReferenceEncoder with FP16 disk/RAM weights
    torch.manual_seed(7)
    cfg = HSVCConfig(sample_rate=48000, num_speakers=8, use_v4_vocoder=True)
    ref_gen = HSVCGenerator(cfg).eval()
    fp16_gen_sd = {
        k: (v.half() if (v.is_floating_point() and v.dtype == torch.float32) else v.clone())
        for k, v in ref_gen.state_dict().items()
    }
    opt_gen = swap_mod._load_hsvc_module(HSVCGenerator(cfg), fp16_gen_sd, device="cpu", strict=True)

    # CPU RAM state_dict stays compact FP16 (never mutated in place); active GPU weights stay FP32 for enabled=False blocks
    assert any(t.dtype == torch.float16 for t in fp16_gen_sd.values())
    assert all(p.dtype == torch.float32 for p in opt_gen.parameters() if p.is_floating_point())

    ref_enc_cfg = HSVCReferenceEncoderConfig()
    ref_enc = HSVCReferenceEncoder(ref_enc_cfg).eval()
    fp16_enc_sd = {
        k: (v.half() if (v.is_floating_point() and v.dtype == torch.float32) else v.clone())
        for k, v in ref_enc.state_dict().items()
    }
    opt_enc = swap_mod._load_hsvc_module(HSVCReferenceEncoder(ref_enc_cfg), fp16_enc_sd, device="cpu", strict=True)
    assert any(t.dtype == torch.float16 for t in fp16_enc_sd.values())
    assert all(p.dtype == torch.float32 for p in opt_enc.parameters() if p.is_floating_point())

    # Verify BOTH trained-voice speaker_id AND one-shot ref_timbre (exercises LinearFIRVocoder rblk.film(spk) inside enabled=False!)
    content = torch.randn(1, 10, 768, dtype=torch.float32)
    f0 = torch.full((1, 10), 220.0, dtype=torch.float32)
    vuv = torch.ones(1, 10, dtype=torch.float32)
    energy = torch.full((1, 10), -20.0, dtype=torch.float32)
    hf = torch.full((1, 10), -35.0, dtype=torch.float32)
    sid = torch.tensor([0], dtype=torch.long)
    dummy_ref_wav = (0.1 * np.sin(2.0 * np.pi * 220.0 * np.arange(24000, dtype=np.float32) / 48000.0)).astype(np.float32)

    with torch.inference_mode():
        torch.manual_seed(99)
        y_spk_ref = ref_gen(content, f0, vuv, energy, hf, sid).reshape(-1).numpy()
        torch.manual_seed(99)
        with swap_mod._autocast_for_module(opt_gen, "cpu"):
            y_spk_opt = opt_gen(content, f0, vuv, energy, hf, sid).reshape(-1).numpy()
        assert np.all(np.isfinite(y_spk_opt))
        assert float(np.corrcoef(y_spk_ref, y_spk_opt)[0, 1]) > 0.999

        timbre_ref = ref_enc.encode_audio(dummy_ref_wav, 48000)
        with swap_mod._autocast_for_module(opt_enc, "cpu"):
            timbre_opt = opt_enc.encode_audio(dummy_ref_wav, 48000)
        torch.manual_seed(101)
        y_os_ref = ref_gen(content, f0, vuv, energy, hf, sid, ref_timbre=timbre_ref).reshape(-1).numpy()
        torch.manual_seed(101)
        with swap_mod._autocast_for_module(opt_gen, "cpu"):
            y_os_opt = opt_gen(content, f0, vuv, energy, hf, sid, ref_timbre=timbre_opt).reshape(-1).numpy()
        assert np.all(np.isfinite(y_os_opt))
        assert float(np.corrcoef(y_os_ref, y_os_opt)[0, 1]) > 0.999


def test_p04_load_voice_entry_runs_outside_swap_lock_and_coalesces_same_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    torch = pytest.importorskip("torch")
    from acestep.api.http import swap as swap_mod

    sw = object.__new__(swap_mod.Swapper)
    sw.device = "cpu"
    sw.max_cached_models = 4
    sw._lru = OrderedDict()
    sw._lru_lock = threading.RLock()

    ckpt_path = tmp_path / "voice.pth"
    torch.save({"config": {"sample_rate": 48000}, "weight": {"w": torch.ones(2, 2)}, "speaker_map": {"s": 0}}, ckpt_path)
    digest = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    download_calls = {"count": 0}
    download_started = threading.Event()
    release_download = threading.Event()

    def _fake_download(url: str, *, expected_digest: str | None, suffix: str, require_digest: bool = True) -> Path:
        download_calls["count"] += 1
        download_started.set()
        release_download.wait(timeout=3.0)
        return ckpt_path

    monkeypatch.setattr(swap_mod, "_download_verified_asset", _fake_download)

    # Hold _SWAP_LOCK on another thread while two threads request the same model_digest concurrently
    lock_held = threading.Event()
    release_swap_lock = threading.Event()

    def _hold_swap_lock():
        with swap_mod._SWAP_LOCK:
            lock_held.set()
            release_swap_lock.wait(timeout=3.0)

    holder = threading.Thread(target=_hold_swap_lock, daemon=True)
    holder.start()
    assert lock_held.wait(timeout=2.0)

    results: list[tuple[str, Any]] = []
    errors: list[BaseException] = []

    def _caller():
        try:
            results.append(sw._load_voice_entry("https://r2.example/voice.pth", digest, None, None))
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_caller)
    t2 = threading.Thread(target=_caller)
    t1.start()
    assert download_started.wait(timeout=2.0), "_load_voice_entry blocked on _SWAP_LOCK!"
    t2.start()
    time.sleep(0.05)
    release_download.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)
    release_swap_lock.set()
    holder.join(timeout=3.0)

    assert not errors
    assert len(results) == 2
    assert download_calls["count"] == 1, "Same-digest downloads must coalesce via _model_digest_lock"
    assert results[0][0] == digest and results[1][0] == digest


def test_p04_swiftf0_pool_executes_four_sessions_concurrently(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from acestep.api.http import clean as clean_mod

    barrier = threading.Barrier(4, timeout=3.0)
    in_flight = 0
    max_in_flight = 0
    guard = threading.Lock()

    class _FakeSession:
        def get_inputs(self):
            return [types.SimpleNamespace(name="audio")]

        def run(self, _outputs, feed):
            nonlocal in_flight, max_in_flight
            with guard:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            barrier.wait()
            with guard:
                in_flight -= 1
            n_frames = 20
            return [np.full((1, n_frames), 220.0, dtype=np.float32), np.full((1, n_frames), 0.95, dtype=np.float32)]

    fake_ort = types.SimpleNamespace(
        SessionOptions=lambda: types.SimpleNamespace(intra_op_num_threads=0, inter_op_num_threads=0, graph_optimization_level=None),
        GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99),
        InferenceSession=lambda *_a, **_kw: _FakeSession(),
    )
    model_file = tmp_path / "swiftf0.onnx"
    model_file.write_bytes(b"fake-onnx")

    monkeypatch.setattr(clean_mod, "_SWIFTF0_POOL", None)
    monkeypatch.setattr(clean_mod, "_SWIFTF0_KEY", None)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    wav = np.zeros(16000, dtype=np.float32)
    outputs: list[tuple[np.ndarray, np.ndarray]] = []
    errors: list[BaseException] = []

    def _run_one():
        try:
            outputs.append(clean_mod.extract_swiftf0_100hz(wav, 16000, model_path=model_file))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_run_one) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=4.0)

    assert not errors
    assert len(outputs) == 4
    assert max_in_flight == 4, f"Expected 4 concurrent SwiftF0 sessions, got {max_in_flight}"


def test_p04_startup_warms_inworld_isolator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    dl_stub = types.ModuleType("acestep.model_downloader")
    dl_stub.ensure_lm_model = lambda *_a, **_kw: (True, "ok")  # type: ignore[attr-defined]
    dl_stub.ensure_main_model = lambda *_a, **_kw: (True, "ok")  # type: ignore[attr-defined]
    dl_stub.get_checkpoints_dir = lambda: tmp_path  # type: ignore[attr-defined]
    gc_stub = types.ModuleType("acestep.gpu_config")
    gc_stub.VRAM_AUTO_OFFLOAD_THRESHOLD_GB = 20.0  # type: ignore[attr-defined]
    gc_stub.get_gpu_config = lambda *_a, **_kw: types.SimpleNamespace(gpu_memory_gb=96.0)  # type: ignore[attr-defined]
    gc_stub.set_global_gpu_config = lambda *_a, **_kw: None  # type: ignore[attr-defined]
    llm_init_stub = types.ModuleType("acestep.api.startup_llm_init")
    llm_init_stub.initialize_llm_at_startup = lambda **_kw: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "acestep.model_downloader", dl_stub)
    monkeypatch.setitem(sys.modules, "acestep.gpu_config", gc_stub)
    monkeypatch.setitem(sys.modules, "acestep.api.startup_llm_init", llm_init_stub)
    monkeypatch.delitem(sys.modules, "acestep.api.startup_model_init", raising=False)
    from acestep.api import startup_model_init
    from acestep.api.http import clean as clean_mod, swap as swap_mod

    iso_path = tmp_path / "voice_isolator.onnx"
    iso_path.write_bytes(b"onnx")
    warmed = {"called": False}

    monkeypatch.setenv("ACESTEP_CONFIG_PATH", "")
    monkeypatch.setenv("ACESTEP_GCS_BUCKET", "")
    monkeypatch.setenv("ACESTEP_INIT_DEMUCS", "false")
    monkeypatch.setenv("ACESTEP_INIT_ROFORMER", "false")
    monkeypatch.setenv("ACESTEP_WATERMARK_ENABLED", "false")
    monkeypatch.setenv("ACESTEP_INIT_SWAPPER", "false")
    monkeypatch.setenv("ACESTEP_INIT_ISOLATOR", "true")
    monkeypatch.setattr(swap_mod, "is_hsvc_staged", lambda: False)
    monkeypatch.setattr(clean_mod, "default_inworld_model_path", lambda: iso_path)
    monkeypatch.setattr(clean_mod, "warmup_inworld_isolator", lambda: warmed.__setitem__("called", True))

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
        env_bool=lambda k, default=False: os.getenv(k, str(default)).strip().lower() in ("1", "true", "yes"),
    )
    assert warmed["called"] is True
    assert "Inworld VoiceIsolator & SwiftF0 pool" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# P0.5 & P1.1: media await, separate lead/streams/locks, watermark stream,
#              deferred DiT RW lock, nanovllm KV 0.50 & continuous batching
# ---------------------------------------------------------------------------


def test_p05_media_default_awaits_gcs_upload_before_returning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from acestep.api import media as media_mod

    assert media_mod._VALKEY_UPLOAD_TIMEOUT_SEC == pytest.approx(15.0)
    monkeypatch.setenv("ACESTEP_GCS_BUCKET", "rawchunks-acestep-us-central1")
    monkeypatch.setenv("ACESTEP_CACHE_STEMS_IN_REDIS", "true")
    monkeypatch.delenv("ACESTEP_VALKEY_UPLOAD_TIMEOUT_SEC", raising=False)

    upload_finished = threading.Event()
    uploaded: dict[str, bytes] = {}

    class _SlowBlob:
        def __init__(self, name: str) -> None:
            self.name = name

        def upload_from_filename(self, filename: str, content_type: str = "") -> None:
            time.sleep(0.08)
            uploaded[self.name] = Path(filename).read_bytes()
            upload_finished.set()

    class _FakeBucket:
        def blob(self, name: str):
            return _SlowBlob(name)

    class _FakeClient:
        def bucket(self, _name: str):
            return _FakeBucket()

    class _FakePipe:
        def __init__(self, kv: dict[str, Any]) -> None:
            self._kv = kv
            self._ops: list[tuple[str, Any]] = []

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return None

        def set(self, k: str, v: Any, ex: Any = None):
            self._ops.append((k, v))
            return self

        def execute(self):
            for k, v in self._ops:
                self._kv[k] = v
            return [True] * len(self._ops)

    kv: dict[str, Any] = {}
    valkey = types.SimpleNamespace(
        pipeline=lambda transaction=True: _FakePipe(kv),
        set=lambda k, v, ex=None: kv.__setitem__(k, v),
        delete=lambda k: kv.pop(k, None),
        exists=lambda k: 1 if k in kv else 0,
    )
    store = types.SimpleNamespace(client=valkey)

    g_pkg = types.ModuleType("google")
    g_cloud = types.ModuleType("google.cloud")
    g_storage = types.ModuleType("google.cloud.storage")
    g_storage.Client = _FakeClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", g_pkg)
    monkeypatch.setitem(sys.modules, "google.cloud", g_cloud)
    monkeypatch.setitem(sys.modules, "google.cloud.storage", g_storage)
    monkeypatch.setattr(media_mod, "_gcs_bucket_cache", None, raising=False)

    wav_path = tmp_path / "cross_replica.wav"
    wav_path.write_bytes(b"RIFF-TEST-PAYLOAD")

    media_mod.cache_audio_files(store, [wav_path], max_workers=1)
    # MUST already be uploaded & pending cleared before cache_audio_files returns!
    assert upload_finished.is_set()
    assert f"tmp-audio/{wav_path.name}" in uploaded
    assert valkey.exists(f"worker:audio-pending:{wav_path.name}") == 0


def test_p05_separate_lead_skips_instrumental_and_per_mode_msst_locks_and_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    torch = pytest.importorskip("torch")
    from acestep.api.http import separate as sep_mod, watermark as wm_mod

    # 1. Per-mode _MSST_LOCKS are distinct and run 6stem & drum_kit concurrently
    l_6stem = sep_mod._msst_lock("6stem")
    l_drums = sep_mod._msst_lock("drum_kit")
    assert l_6stem is not l_drums
    assert sep_mod._msst_lock("6stem") is l_6stem

    barrier = threading.Barrier(2, timeout=2.0)

    def _hold_mode(mode: str):
        with sep_mod._cancellable_lock(sep_mod._msst_lock(mode)):
            barrier.wait()

    th1 = threading.Thread(target=_hold_mode, args=("6stem",))
    th2 = threading.Thread(target=_hold_mode, args=("drum_kit",))
    th1.start()
    th2.start()
    th1.join(timeout=3.0)
    th2.join(timeout=3.0)
    assert not th1.is_alive() and not th2.is_alive()

    # 2. Dedicated CUDA streams are created when torch.cuda.is_available() is True
    created_streams: list[str] = []

    class _FakeStream:
        def __init__(self) -> None:
            self.tag = f"stream-{len(created_streams)}"
            created_streams.append(self.tag)

        def synchronize(self) -> None:
            return None

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        Stream=_FakeStream,
        stream=lambda _s: mock.MagicMock(__enter__=lambda *_: None, __exit__=lambda *_: None),
    )
    monkeypatch.setattr(sep_mod, "_SEP_STREAMS", {})
    monkeypatch.setattr(wm_mod, "_WATERMARK_STREAM", None)
    monkeypatch.setattr(sep_mod.torch, "cuda", fake_cuda)
    monkeypatch.setattr(wm_mod.torch, "cuda", fake_cuda)

    s_rf = sep_mod._get_sep_stream("roformer")
    s_dm = sep_mod._get_sep_stream("demucs")
    s_6stem = sep_mod._get_sep_stream("6stem")
    s_drums = sep_mod._get_sep_stream("drum_kit")
    s_wm = wm_mod._get_watermark_stream()
    assert len({s_rf, s_dm, s_6stem, s_drums, s_wm}) == 5
    assert sep_mod._get_sep_stream("roformer") is s_rf
    assert sep_mod._get_sep_stream("demucs") is s_dm

    # 3. _execute_bs_roformer honors stem_type="lead" (skips instrumental WAV write)
    src = tmp_path / "mix.wav"
    src.write_bytes(b"fake-wav")
    out_dir = tmp_path / "stems"
    out_dir.mkdir()

    seen_single: list[Any] = []
    fake_inst = types.SimpleNamespace(
        is_roformer=True,
        model_run=object(),
        model_data_cfgdict={"audio": {"sample_rate": 44100}},
    )
    fake_sep = types.SimpleNamespace(model_instance=fake_inst)
    monkeypatch.setattr(
        sep_mod,
        "get_roformer_separator",
        lambda _dir, _file, _tmp, single: (seen_single.append(single), fake_sep)[1],
    )
    monkeypatch.setattr(
        sep_mod,
        "_run_roformer_gpu_batched",
        lambda _inst, _src, stem_type, _fmt: (
            {"vocals": np.zeros((4800, 2), dtype=np.float32)}
            if stem_type in ("vocals", "lead")
            else {
                "vocals": np.zeros((4800, 2), dtype=np.float32),
                "instrumental": np.zeros((4800, 2), dtype=np.float32),
            }
        ),
    )
    monkeypatch.setattr(sep_mod, "_default_roformer_dir", lambda: tmp_path / "roformer")
    monkeypatch.setattr(
        sep_mod,
        "_write_stem_audio",
        lambda out_path, _data, _sr, _fmt: (Path(out_path).write_bytes(b"stem"), Path(out_path))[1],
    )
    torchaudio_stub = types.ModuleType("torchaudio")
    torchaudio_stub.functional = types.SimpleNamespace(resample=lambda w, *_a: w)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchaudio", torchaudio_stub)

    lead_out = sep_mod._execute_bs_roformer(out_dir, src, "job-lead", "lead", audio_format="wav")
    assert seen_single == ["Vocals"]
    assert set(lead_out["stems"].keys()) == {"vocals"}
    assert (out_dir / "job-lead_vocals.wav").is_file()
    assert not (out_dir / "job-lead_instrumental.wav").exists()


def test_p11_slot_rwlock_defers_exclusive_strictly_to_dit_diffusion():
    from acestep.api import gpu as gpu_mod

    class _FakeSlot:
        def __init__(self) -> None:
            self.lock = threading.RLock()
            self.diffusion_lock = threading.RLock()
            self.tainted = False
            self.active_path: str | None = None

        def activate(self, path: str, strength: float = 1.0, adapter_model: Any = None) -> str:
            self.active_path = path
            return path

        def deactivate(self) -> bool:
            self.active_path = None
            return True

    slot = _FakeSlot()
    events: list[str] = []
    ev_lock = threading.Lock()
    a_in_lm = threading.Event()
    b_done_dit = threading.Event()
    a_in_dit = threading.Event()
    release_a_dit = threading.Event()

    class _FakeHandler:
        offload_to_cpu = False
        offload_dit_to_cpu = False
        model = types.SimpleNamespace(decoder=types.SimpleNamespace(_static_lora_slot=slot))

        def _execute_service_generate_diffusion(self, tag: str) -> str:
            with ev_lock:
                events.append(f"dit_start:{tag}:{slot.active_path}")
            if tag == "A":
                a_in_dit.set()
                release_a_dit.wait(timeout=3.0)
            with ev_lock:
                events.append(f"dit_end:{tag}")
            return tag

    handler = _FakeHandler()
    app_state = types.SimpleNamespace(handler=handler, llm_handler=None)
    gpu_mod.ensure_all_handlers_threadsafe(app_state)

    req_lora = types.SimpleNamespace(lora_path="/tmp/custom_lora.safetensors", lora_alpha=0.8)
    req_base = types.SimpleNamespace(lora_path=None, lora_alpha=1.0)
    errors: list[BaseException] = []

    def _job_a_lora():
        try:
            with gpu_mod.lora_job_context(handler, req_lora, app_state, defer_to_diffusion=True):
                # Phase 1: 5Hz-LM (must NOT hold exclusive slot lock!)
                a_in_lm.set()
                assert b_done_dit.wait(timeout=2.0), "LoRA job in 5Hz-LM blocked non-LoRA DiT diffusion!"
                # Phase 2: DiT diffusion (MUST hold exclusive lock and activate LoRA)
                handler._execute_service_generate_diffusion("A")
                # Phase 3: VAE decode (exclusive lock MUST already be released!)
                assert slot.active_path is None
        except BaseException as exc:
            errors.append(exc)

    def _job_b_base_during_lm():
        try:
            assert a_in_lm.wait(timeout=2.0)
            with gpu_mod.lora_job_context(handler, req_base, app_state, defer_to_diffusion=True):
                handler._execute_service_generate_diffusion("B1")
            b_done_dit.set()
        except BaseException as exc:
            errors.append(exc)

    b2_entered_dit = threading.Event()

    def _job_b2_base_during_a_dit():
        try:
            assert a_in_dit.wait(timeout=2.0)
            with gpu_mod.lora_job_context(handler, req_base, app_state, defer_to_diffusion=True):
                b2_entered_dit.set()
                handler._execute_service_generate_diffusion("B2")
        except BaseException as exc:
            errors.append(exc)

    ta = threading.Thread(target=_job_a_lora)
    tb1 = threading.Thread(target=_job_b_base_during_lm)
    tb2 = threading.Thread(target=_job_b2_base_during_a_dit)
    ta.start()
    tb1.start()
    tb2.start()

    assert a_in_dit.wait(timeout=3.0)
    time.sleep(0.08)
    # While A is inside DiT diffusion, B2 MUST NOT enter DiT diffusion (exclusive lock is active!)
    assert "dit_start:B2:None" not in events
    release_a_dit.set()

    ta.join(timeout=3.0)
    tb1.join(timeout=3.0)
    tb2.join(timeout=3.0)

    assert not errors
    assert events.index("dit_end:B1") < events.index("dit_start:A:/tmp/custom_lora.safetensors")
    assert events.index("dit_end:A") < events.index("dit_start:B2:None")


def test_p11_nanovllm_kv_utilization_050_and_continuous_batching(monkeypatch: pytest.MonkeyPatch):
    from acestep.api import nanovllm as nv

    # 1. KV memory utilization defaults to 0.50 and preserves upstream (float, bool) tuple return verbatim!
    monkeypatch.delenv("ACESTEP_LM_GPU_MEMORY_UTILIZATION", raising=False)
    assert nv.resolve_kv_memory_utilization() == pytest.approx(0.50)
    fake_tuple_handler = types.SimpleNamespace(
        get_gpu_memory_utilization=lambda mem_gb: (0.415, False) if mem_gb > 24 else (0.60, True)
    )
    assert nv.configure_kv_memory_utilization(fake_tuple_handler) == pytest.approx(0.50)
    ratio_hi, low_mem_hi = fake_tuple_handler.get_gpu_memory_utilization(96.0)
    assert ratio_hi == pytest.approx(0.50) and low_mem_hi is False
    ratio_lo, low_mem_lo = fake_tuple_handler.get_gpu_memory_utilization(16.0)
    assert ratio_lo == pytest.approx(0.60) and low_mem_lo is True

    fake_scalar_handler = types.SimpleNamespace(get_gpu_memory_utilization=lambda *_a, **_kw: 0.415)
    assert nv.configure_kv_memory_utilization(fake_scalar_handler) == pytest.approx(0.50)
    assert fake_scalar_handler.get_gpu_memory_utilization(96.0) == pytest.approx(0.50)

    # 2. ContinuousBatchScheduler: concurrent CFG batching + FSM isolation + cohort isolation + cancel
    class _FakeFSM:
        def __init__(self) -> None:
            self.state = "init"
            self.seen: list[int] = []

        def update_state(self, tok: int) -> None:
            self.seen.append(tok)
            self.state = f"s{len(self.seen)}"

    class _FakeSeq:
        def __init__(self, seq_id: int, prompt: str, sp: Any, is_cfg: bool, paired: Any = None) -> None:
            self.seq_id = seq_id
            self.prompt = prompt
            self.sp = sp
            self.is_cfg = is_cfg
            self.is_unconditional = paired is not None
            self.paired_seq = paired
            self.block_table = [seq_id]
            self.tokens: list[int] = []
            self.max_tokens = int(getattr(sp, "max_tokens", 4))

    class _FakeEngine:
        def __init__(self) -> None:
            self._next_id = 1
            self.deallocated: list[int] = []
            self.scheduler = types.SimpleNamespace(
                max_num_seqs=16,
                waiting=deque(),
                running=deque(),
                block_manager=types.SimpleNamespace(deallocate=lambda s: self.deallocated.append(s.seq_id)),
            )
            self.tokenizer = types.SimpleNamespace(decode=lambda ids: ",".join(str(i) for i in ids))
            self.max_running_batch = 0
            self.step_cohorts: list[set[bool]] = []
            self.finished_seqs: list[Any] = []
            self.step_gate: threading.Event | None = None

        def add_request(self, prompt: str, sp: Any, unconditional_prompt: Any = None) -> int:
            sid = self._next_id
            self._next_id += 1
            is_cfg = unconditional_prompt is not None
            seq = _FakeSeq(sid, prompt, sp, is_cfg)
            self.scheduler.waiting.append(seq)
            if is_cfg:
                uid = self._next_id
                self._next_id += 1
                useq = _FakeSeq(uid, str(unconditional_prompt), sp, is_cfg, paired=seq)
                seq.paired_seq = useq
                self.scheduler.waiting.append(useq)
            return sid

        def step(self):
            while self.scheduler.waiting:
                self.scheduler.running.append(self.scheduler.waiting.popleft())
            if self.step_gate is not None:
                self.step_gate.wait(timeout=2.0)
            active_cond = [s for s in self.scheduler.running if not s.is_unconditional]
            self.max_running_batch = max(self.max_running_batch, len(active_cond))
            self.step_cohorts.append({s.is_cfg for s in self.scheduler.running})
            time.sleep(0.015)

            finished = []
            still_running = deque()
            for seq in list(self.scheduler.running):
                if seq.is_unconditional:
                    continue
                tok = seq.seq_id * 100 + len(seq.tokens) + 1
                seq.tokens.append(tok)
                upd = getattr(seq.sp, "logits_processor_update_state", None)
                if callable(upd):
                    upd(tok)
                if len(seq.tokens) >= seq.max_tokens:
                    self.finished_seqs.append(seq)
                    finished.append((seq.seq_id, list(seq.tokens)))
                else:
                    still_running.append(seq)
                    if seq.paired_seq is not None:
                        still_running.append(seq.paired_seq)
            self.scheduler.running = still_running
            return finished, len(active_cond)

        def is_finished(self) -> bool:
            return not self.scheduler.waiting and not self.scheduler.running

        def reset(self) -> None:
            self.scheduler.waiting.clear()
            self.scheduler.running.clear()

    engine = _FakeEngine()
    cancel_flag = threading.local()

    def _cancel_check():
        if getattr(cancel_flag, "cancelled", False):
            raise RuntimeError("job cancelled")

    sched = nv.ContinuousBatchScheduler(engine, cancel_check_fn=_cancel_check, max_batch_seqs=16)
    try:
        shared_fsm_proxy = nv._ThreadLocalProcessorProxy(_FakeFSM())

        def _make_sp(max_tokens: int):
            sp = types.SimpleNamespace(
                max_tokens=max_tokens,
                logits_processor=shared_fsm_proxy,
                logits_processor_update_state=shared_fsm_proxy.update_state,
            )
            return sp

        # Hold first step briefly so both CFG requests arrive in the same batch!
        gate = threading.Event()
        engine.step_gate = gate
        res_map: dict[str, Any] = {}
        err_map: dict[str, BaseException] = {}

        def _run_req(name: str, prompt: str, uncond: str | None, max_tokens: int):
            try:
                res_map[name] = sched.generate_impl(
                    [prompt],
                    _make_sp(max_tokens),
                    unconditional_prompts=[uncond] if uncond is not None else None,
                )
            except BaseException as exc:
                err_map[name] = exc

        t_cfg1 = threading.Thread(target=_run_req, args=("cfg1", "p1", "u1", 4))
        t_cfg2 = threading.Thread(target=_run_req, args=("cfg2", "p2", "u2", 4))
        t_nocfg = threading.Thread(target=_run_req, args=("nocfg", "p3", None, 2))
        t_cfg1.start()
        t_cfg2.start()
        time.sleep(0.05)
        gate.set()
        # Let cfg1 + cfg2 batch together before introducing the opposite cohort
        deadline = time.monotonic() + 2.0
        while engine.max_running_batch < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        t_nocfg.start()
        t_cfg1.join(timeout=4.0)
        t_cfg2.join(timeout=4.0)
        t_nocfg.join(timeout=4.0)

        assert not err_map
        assert engine.max_running_batch >= 2, "Expected concurrent CFG requests to batch together"
        # Every single step MUST contain strictly one cohort (either all CFG or all non-CFG)
        assert all(len(c) == 1 for c in engine.step_cohorts), f"Mixed cohorts observed: {engine.step_cohorts}"
        assert len(res_map["cfg1"][0]["token_ids"]) == 4
        assert len(res_map["cfg2"][0]["token_ids"]) == 4
        assert len(res_map["nocfg"][0]["token_ids"]) == 2
        assert res_map["cfg1"][0]["token_ids"] != res_map["cfg2"][0]["token_ids"]

        # Per-request FSM isolation proof: concrete clones recorded disjoint token sequences
        fsm_seen_sets = [
            list(getattr(seq.sp.logits_processor, "seen", []))
            for seq in getattr(engine, "finished_seqs", [])
        ]
        assert len(fsm_seen_sets) >= 3
        for s in fsm_seen_sets:
            assert len(s) >= 2
            assert len({tok // 100 for tok in s}) == 1, f"FSM state leaked across requests: {s}"

        # Per-request cancellation aborts ONLY the cancelled request without killing concurrent healthy job
        import contextvars

        box_var: contextvars.ContextVar[list[bool]] = contextvars.ContextVar("test_req_cancel_box")

        def _ctx_cancel():
            box = box_var.get(None)
            if box is not None and box[0]:
                raise RuntimeError("cancelled-mid-flight")

        sched._default_cancel_check = _ctx_cancel
        engine.step_gate = None
        c_res: dict[str, Any] = {}
        c_err: dict[str, BaseException] = {}
        healthy_started = threading.Event()

        def _run_healthy():
            box_var.set([False])
            healthy_started.set()
            try:
                c_res["ok"] = sched.generate_impl(["healthy"], _make_sp(6), unconditional_prompts=["u_h"])
            except BaseException as exc:
                c_err["ok"] = exc

        def _run_cancelled():
            healthy_started.wait(timeout=2.0)
            my_box = [False]
            box_var.set(my_box)

            def _trigger():
                time.sleep(0.02)
                my_box[0] = True

            threading.Thread(target=_trigger, daemon=True).start()
            try:
                c_res["bad"] = sched.generate_impl(["bad"], _make_sp(12), unconditional_prompts=["u_b"])
            except BaseException as exc:
                c_err["bad"] = exc

        th_ok = threading.Thread(target=_run_healthy)
        th_bad = threading.Thread(target=_run_cancelled)
        th_ok.start()
        th_bad.start()
        th_ok.join(timeout=4.0)
        th_bad.join(timeout=4.0)

        assert "ok" not in c_err and len(c_res["ok"][0]["token_ids"]) == 6
        assert "bad" in c_err and "cancelled-mid-flight" in str(c_err["bad"])
        assert len(engine.deallocated) >= 1
    finally:
        sched.close()



def test_p0_durable_queue_http_execution_defaults_multi_executor_without_env(monkeypatch: pytest.MonkeyPatch):
    """Rolling deploys & maxScale>1 replicas MUST default to multi-executor when ACESTEP_MAX_EXECUTORS is unset."""
    from acestep.api.jobs import durable as durable_mod

    monkeypatch.delenv("ACESTEP_MAX_EXECUTORS", raising=False)
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.setenv("ACESTEP_HTTP_EXECUTION", "false")

    class _MultiValkeyStub:
        def __init__(self) -> None:
            self.kv: dict[str, str] = {}
            self.sets: dict[str, set[str]] = {}
            self.hashes: dict[str, dict[str, str]] = {}
            self.lists: dict[str, list[str]] = {}

        def eval(self, script: str, numkeys: int, *args: Any) -> Any:
            keys = args[:numkeys]
            argv = args[numkeys:]
            if script is durable_mod.ACQUIRE_MULTI:
                pool_key, lease_prefix = keys[0], keys[1]
                owner, _lease_ms, max_exec = str(argv[0]), int(argv[1]), int(argv[2])
                pool = self.sets.setdefault(pool_key, set())
                pool = {m for m in pool if self.kv.get(f"{lease_prefix}:{m}") == m}
                self.sets[pool_key] = pool
                if owner not in pool and len(pool) >= max_exec:
                    return 0
                self.kv[f"{lease_prefix}:{owner}"] = owner
                pool.add(owner)
                return 1
            if script is durable_mod.RECOVER_MULTI:
                return 0
            if script is durable_mod.CLAIM_BY_ID_MULTI:
                jobs_k, reqs_k, pend_k, act_k, lease_k = keys
                owner, token, target_id = str(argv[0]), str(argv[1]), str(argv[2])
                if self.kv.get(lease_k) != owner:
                    return [None, None]
                pend = self.lists.setdefault(pend_k, [])
                if target_id not in pend:
                    return [None, None]
                pend.remove(target_id)
                self.hashes.setdefault(act_k, {})[target_id] = f"{owner}:{token}"
                payload = self.hashes.setdefault(reqs_k, {}).get(target_id, "{}")
                return [target_id, payload]
            raise AssertionError("Unexpected Lua script called in multi-executor test")

    def _make_store(client: _MultiValkeyStub):
        return types.SimpleNamespace(
            client=client,
            namespace="worker",
            claims={},
            key=lambda n: f"worker:{n}",
        )

    client = _MultiValkeyStub()
    q_single = durable_mod.DurableQueue(_make_store(client), maxsize=10)
    assert q_single.max_executors == 1

    # Now enable HTTP execution mode with ACESTEP_MAX_EXECUTORS unset -> MUST default to 32
    monkeypatch.setenv("ACESTEP_HTTP_EXECUTION", "true")
    s1, s2 = _make_store(client), _make_store(client)
    q1 = durable_mod.DurableQueue(s1, maxsize=10)
    q2 = durable_mod.DurableQueue(s2, maxsize=10)
    assert q1.max_executors == 32
    assert q2.max_executors == 32
    assert s1._multi_executor is True and s2._multi_executor is True

    assert q1.acquire() is True
    assert q2.acquire() is True

    # Seed two pending jobs and verify both replicas claim concurrently without conflict
    client.lists["worker:pending"] = ["job-a", "job-b"]
    client.hashes["worker:requests"] = {
        "job-a": json.dumps({"kind": "generate", "request": {"prompt": "a"}}),
        "job-b": json.dumps({"kind": "voice_swap", "request": {"prompt": "b"}}),
    }
    claimed_1 = q1.claim_by_id("job-a")
    claimed_2 = q2.claim_by_id("job-b")
    assert claimed_1 is not None and claimed_1[0] == "job-a"
    assert claimed_2 is not None and claimed_2[0] == "job-b"


def test_p1_lora_status_uses_shared_gpu_lane_without_exclusive_barrier():
    """GET /v1/lora/status MUST use shared=True so polling status never causes a stop-the-world barrier."""
    from concurrent.futures import ThreadPoolExecutor
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from acestep.api import gpu as gpu_mod
    from acestep.api.http import lora_routes

    app = FastAPI()
    app.state.executor = ThreadPoolExecutor(max_workers=4)
    app.state.handler = types.SimpleNamespace(
        model=object(),
        lora_loaded=False,
        use_lora=False,
        lora_scale=1.0,
        _adapter_type=None,
        get_lora_status=lambda: {"loaded": False, "active": False, "scale": 1.0, "adapters": [], "scales": {}},
    )
    lora_routes.register_lora_routes(
        app=app,
        verify_api_key=lambda: None,
        wrap_response=lambda data: {"code": 200, "data": data},
    )

    shared_entered = threading.Event()
    release_shared = threading.Event()

    def _long_shared_gpu_job():
        shared_entered.set()
        release_shared.wait(timeout=3.0)
        return "done"

    def _run_bg_shared():
        asyncio.run(gpu_mod.run_gpu(app.state, _long_shared_gpu_job, shared=True))

    bg = threading.Thread(target=_run_bg_shared, daemon=True)
    bg.start()
    try:
        assert shared_entered.wait(timeout=2.0)
        t0 = time.monotonic()
        client = TestClient(app)
        resp = client.get("/v1/lora/status")
        elapsed = time.monotonic() - t0
        assert resp.status_code == 200
        assert resp.json()["data"]["lora_loaded"] is False
        assert elapsed < 0.5, f"GET /v1/lora/status blocked behind shared=True job for {elapsed:.3f}s"
    finally:
        release_shared.set()
        bg.join(timeout=3.0)
        app.state.executor.shutdown(wait=True)


def test_p11_install_fast_nanovllm_bypasses_generate_lock_and_detects_cfg_scale(monkeypatch: pytest.MonkeyPatch):
    """install_fast_nanovllm_decode MUST patch llm.generate (bypassing _generate_lock) and infer is_cfg from cfg_scale."""
    torch = pytest.importorskip("torch")
    from acestep.api import nanovllm as nv

    # Verify _BatchRequest.is_cfg matches upstream llm_engine.py:67 (cfg_scale > 1.0 OR unconditional_prompts)
    r_cfg_scale = nv._BatchRequest(["p1"], [types.SimpleNamespace(cfg_scale=2.0)], None, lambda: None)
    r_nocfg = nv._BatchRequest(["p1"], [types.SimpleNamespace(cfg_scale=1.0)], None, lambda: None)
    assert r_cfg_scale.is_cfg is True and r_cfg_scale.slot_cost == 2
    assert r_nocfg.is_cfg is False and r_nocfg.slot_cost == 1

    # Stub upstream nanovllm + acestep.constrained_logits_processor imports for install_fast_nanovllm_decode
    nv_ctx_mod = types.ModuleType("nanovllm.utils.context")
    nv_ctx_mod.get_context = lambda: types.SimpleNamespace()  # type: ignore[attr-defined]
    nv_ctx_mod.reset_context = lambda: None  # type: ignore[attr-defined]
    clp_mod = types.ModuleType("acestep.constrained_logits_processor")
    clp_mod.FSMState = types.SimpleNamespace(CODES_GENERATION="CODES")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nanovllm", types.ModuleType("nanovllm"))
    monkeypatch.setitem(sys.modules, "nanovllm.utils", types.ModuleType("nanovllm.utils"))
    monkeypatch.setitem(sys.modules, "nanovllm.utils.context", nv_ctx_mod)
    monkeypatch.setitem(sys.modules, "acestep.constrained_logits_processor", clp_mod)
    monkeypatch.setenv("ACESTEP_LM_CONTINUOUS_BATCH", "true")

    class _FakeSeq:
        def __init__(self, seq_id: int, sp: Any, is_cfg: bool, paired: Any = None) -> None:
            self.seq_id = seq_id
            self.sp = sp
            self.cfg_scale = float(getattr(sp, "cfg_scale", 1.0))
            self.is_cfg = is_cfg
            self.is_unconditional = paired is not None
            self.paired_seq = paired
            self.block_table = [seq_id]
            self.tokens: list[int] = []
            self.max_tokens = int(getattr(sp, "max_tokens", 3))

    class _LockedLLMEngine:
        """Mirrors upstream LLMEngine where .generate() acquires self._generate_lock."""

        def __init__(self) -> None:
            self._generate_lock = threading.Lock()
            self._next_id = 1
            self.scheduler = types.SimpleNamespace(
                max_num_seqs=16,
                waiting=deque(),
                running=deque(),
                block_manager=types.SimpleNamespace(deallocate=lambda _s: None),
            )
            self.model_runner = types.SimpleNamespace(
                rank=0,
                model=types.SimpleNamespace(lm_head=None),
                prepare_sample=lambda *_a, **_kw: None,
                run_model=lambda *_a, **_kw: None,
                run=lambda seqs, is_prefill: [1 for _ in seqs],
                sampler=None,
            )
            self.tokenizer = types.SimpleNamespace(decode=lambda ids: ",".join(str(i) for i in ids))
            self.max_running_batch = 0
            self.step_gate: threading.Event | None = None

        def generate(self, prompts, sampling_params, use_tqdm=False, unconditional_prompts=None):
            with self._generate_lock:
                return self._generate_impl(prompts, sampling_params, use_tqdm=use_tqdm, unconditional_prompts=unconditional_prompts)

        def _generate_impl(self, prompts, sampling_params, use_tqdm=False, unconditional_prompts=None):
            raise AssertionError("Unpatched _generate_impl should not run when continuous batch is active")

        def add_request(self, prompt, sp, unconditional_prompt=None) -> int:
            sid = self._next_id
            self._next_id += 1
            is_cfg = unconditional_prompt is not None or float(getattr(sp, "cfg_scale", 1.0)) > 1.0
            seq = _FakeSeq(sid, sp, is_cfg)
            self.scheduler.waiting.append(seq)
            if is_cfg:
                uid = self._next_id
                self._next_id += 1
                useq = _FakeSeq(uid, sp, is_cfg, paired=seq)
                seq.paired_seq = useq
                self.scheduler.waiting.append(useq)
            return sid

        def step(self):
            while self.scheduler.waiting:
                self.scheduler.running.append(self.scheduler.waiting.popleft())
            if self.step_gate is not None:
                self.step_gate.wait(timeout=2.0)
            cond = [s for s in self.scheduler.running if not s.is_unconditional]
            self.max_running_batch = max(self.max_running_batch, len(cond))
            time.sleep(0.01)
            finished = []
            nxt = deque()
            for s in list(self.scheduler.running):
                if s.is_unconditional:
                    continue
                s.tokens.append(s.seq_id * 10 + len(s.tokens) + 1)
                if len(s.tokens) >= s.max_tokens:
                    finished.append((s.seq_id, list(s.tokens)))
                else:
                    nxt.append(s)
                    if s.paired_seq is not None:
                        nxt.append(s.paired_seq)
            self.scheduler.running = nxt
            return finished, len(cond)

        def is_finished(self) -> bool:
            return not self.scheduler.waiting and not self.scheduler.running

    llm = _LockedLLMEngine()
    llm_handler = types.SimpleNamespace(llm=llm, llm_backend="vllm", constrained_processor=None)
    monkeypatch.setattr(nv.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(nv, "install_attention_and_kv_cache", lambda *_a, **_kw: {"backend": "sdpa", "kv_dtype": "bf16", "layers": 0})
    nv.install_fast_nanovllm(llm_handler)
    assert getattr(llm_handler, "_rawchunks_continuous_batch", False) is True

    # Hold _generate_lock permanently while calling llm.generate() concurrently from 2 threads!
    # If llm.generate was NOT patched, both threads would deadlock on _generate_lock!
    gate = threading.Event()
    llm.step_gate = gate
    outs: dict[str, Any] = {}
    errs: list[BaseException] = []

    def _call_generate(key: str, prompt: str):
        try:
            outs[key] = llm.generate([prompt], types.SimpleNamespace(cfg_scale=2.0, max_tokens=3))
        except BaseException as exc:
            errs.append(exc)

    try:
        with llm._generate_lock:
            t1 = threading.Thread(target=_call_generate, args=("a", "p1"))
            t2 = threading.Thread(target=_call_generate, args=("b", "p2"))
            t1.start()
            t2.start()
            time.sleep(0.06)
            gate.set()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
        assert not errs
        assert llm.max_running_batch >= 2, "Expected concurrent llm.generate() calls to batch despite _generate_lock"
        assert len(outs["a"][0]["token_ids"]) == 3 and len(outs["b"][0]["token_ids"]) == 3
    finally:
        llm._rawchunks_batch_scheduler.close()


def test_p11_fast_run_syncs_remaining_fsm_states_when_orig_run_updates_only_seq0(monkeypatch: pytest.MonkeyPatch):
    """When orig_run updates ONLY seqs[0] (matching upstream model_runner.py:631,699), runner.run MUST update target_seqs[1:]."""
    pytest.importorskip("torch")
    from acestep.api import nanovllm as nv

    nv_ctx_mod = types.ModuleType("nanovllm.utils.context")
    nv_ctx_mod.get_context = lambda: types.SimpleNamespace()  # type: ignore[attr-defined]
    nv_ctx_mod.reset_context = lambda: None  # type: ignore[attr-defined]
    clp_mod = types.ModuleType("acestep.constrained_logits_processor")
    clp_mod.FSMState = types.SimpleNamespace(CODES_GENERATION="CODES")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nanovllm", types.ModuleType("nanovllm"))
    monkeypatch.setitem(sys.modules, "nanovllm.utils", types.ModuleType("nanovllm.utils"))
    monkeypatch.setitem(sys.modules, "nanovllm.utils.context", nv_ctx_mod)
    monkeypatch.setitem(sys.modules, "acestep.constrained_logits_processor", clp_mod)
    monkeypatch.setenv("ACESTEP_LM_CONTINUOUS_BATCH", "false")

    class _FSM:
        def __init__(self) -> None:
            self.seen: list[int] = []

        def update_state(self, tok: int) -> None:
            self.seen.append(tok)

    def _upstream_orig_run(seqs: list[Any], is_prefill: bool) -> list[int]:
        is_cfg = len(seqs) >= 2 and len(seqs) % 2 == 0 and seqs[0].cfg_scale > 1.0 and seqs[0].paired_seq is not None
        target = seqs[: len(seqs) // 2] if is_cfg else seqs
        tokens = [100 + i for i in range(len(target))]
        # Exact upstream nanovllm/engine/model_runner.py bug: updates ONLY target[0]!
        if target and callable(target[0].logits_processor_update_state):
            target[0].logits_processor_update_state(tokens[0])
        return tokens

    runner = types.SimpleNamespace(
        rank=0,
        model=types.SimpleNamespace(lm_head=None),
        prepare_sample=lambda *_a, **_kw: None,
        run_model=lambda *_a, **_kw: None,
        run=_upstream_orig_run,
        sampler=None,
    )
    llm = types.SimpleNamespace(model_runner=runner, _generate_impl=lambda *a, **kw: [])
    llm_handler = types.SimpleNamespace(llm=llm, llm_backend="vllm", constrained_processor=None)
    monkeypatch.setattr(nv.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(nv, "install_attention_and_kv_cache", lambda *_a, **_kw: {"backend": "sdpa", "kv_dtype": "bf16", "layers": 0})
    nv.install_fast_nanovllm(llm_handler)

    # Case 1: 2 concurrent CFG requests with distinct FSM clones during prefill -> BOTH updated once
    fsm_a, fsm_b = _FSM(), _FSM()
    u_a, u_b = types.SimpleNamespace(cfg_scale=2.0, paired_seq=None, is_unconditional=True, logits_processor=None, logits_processor_update_state=None), types.SimpleNamespace(cfg_scale=2.0, paired_seq=None, is_unconditional=True, logits_processor=None, logits_processor_update_state=None)
    c_a = types.SimpleNamespace(cfg_scale=2.0, paired_seq=u_a, is_unconditional=False, logits_processor=fsm_a, logits_processor_update_state=fsm_a.update_state)
    c_b = types.SimpleNamespace(cfg_scale=2.0, paired_seq=u_b, is_unconditional=False, logits_processor=fsm_b, logits_processor_update_state=fsm_b.update_state)
    out_cfg = runner.run([c_a, c_b, u_a, u_b], is_prefill=True)
    assert out_cfg == [100, 101]
    assert fsm_a.seen == [100]
    assert fsm_b.seen == [101]

    # Case 2: 2 non-CFG concurrent requests with distinct FSM clones -> BOTH updated once
    fsm_c, fsm_d = _FSM(), _FSM()
    s_c = types.SimpleNamespace(cfg_scale=1.0, paired_seq=None, is_unconditional=False, logits_processor=fsm_c, logits_processor_update_state=fsm_c.update_state)
    s_d = types.SimpleNamespace(cfg_scale=1.0, paired_seq=None, is_unconditional=False, logits_processor=fsm_d, logits_processor_update_state=fsm_d.update_state)
    out_nocfg = runner.run([s_c, s_d], is_prefill=False)
    assert out_nocfg == [100, 101]
    assert fsm_c.seen == [100]
    assert fsm_d.seen == [101]

    # Case 3: Single request with batch_size=2 sharing ONE FSM instance -> updated ONLY ONCE (zero double-update!)
    fsm_shared = _FSM()
    b0 = types.SimpleNamespace(cfg_scale=1.0, paired_seq=None, is_unconditional=False, logits_processor=fsm_shared, logits_processor_update_state=fsm_shared.update_state)
    b1 = types.SimpleNamespace(cfg_scale=1.0, paired_seq=None, is_unconditional=False, logits_processor=fsm_shared, logits_processor_update_state=fsm_shared.update_state)
    out_shared = runner.run([b0, b1], is_prefill=False)
    assert out_shared == [100, 101]
    assert fsm_shared.seen == [100]



def test_p0_cross_stream_wait_stream_ordering_and_msst_batch_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify wait_stream(current_stream) strictly precedes stream entry in watermark/separate/swap/clean & MSST batch size."""
    torch = pytest.importorskip("torch")
    from contextlib import contextmanager
    from acestep.api.http import clean as clean_mod, separate as sep_mod, swap as swap_mod, watermark as wm_mod

    # 1. watermark.py: wait_stream(default_stream) MUST precede stream entry before AudioSeal reads x_16k
    wm_events: list[str] = []
    default_stream = object()

    class _RecStream:
        def __init__(self, tag: str = "s") -> None:
            self.tag = tag

        def wait_stream(self, other: Any) -> None:
            wm_events.append(f"wait_stream:{'default' if other is default_stream else 'other'}")

        def synchronize(self) -> None:
            wm_events.append("sync")

    @contextmanager
    def _rec_ctx(s: Any):
        wm_events.append("enter_stream")
        try:
            yield
        finally:
            wm_events.append("exit_stream")

    fake_cuda_wm = types.SimpleNamespace(
        is_available=lambda: True,
        Stream=lambda: _RecStream("wm"),
        stream=_rec_ctx,
        current_stream=lambda: default_stream,
    )

    class _FakeGen:
        def parameters(self):
            return iter([types.SimpleNamespace(device="cuda:0")])

        def get_watermark(self, x, message=None):
            wm_events.append("infer")
            return torch.zeros_like(x)

    # Intercept tensor .to(device="cuda:0", ...) on CPU test hosts cleanly
    orig_to = torch.Tensor.to

    def _cpu_safe_to(self, *args, **kwargs):
        dev = kwargs.get("device")
        if isinstance(dev, str) and dev.startswith("cuda"):
            kwargs["device"] = "cpu"
        elif args and isinstance(args[0], str) and args[0].startswith("cuda"):
            args = ("cpu", *args[1:])
        return orig_to(self, *args, **kwargs)

    orig_tensor = torch.tensor

    def _cpu_safe_tensor(data, *args, **kwargs):
        dev = kwargs.get("device")
        if isinstance(dev, str) and dev.startswith("cuda"):
            kwargs["device"] = "cpu"
        return orig_tensor(data, *args, **kwargs)

    monkeypatch.setattr(wm_mod, "_WATERMARK_STREAM", None)
    monkeypatch.setattr(wm_mod.torch, "cuda", fake_cuda_wm)
    monkeypatch.setattr(torch.Tensor, "to", _cpu_safe_to)
    monkeypatch.setattr(wm_mod.torch, "tensor", _cpu_safe_tensor)
    wav = torch.zeros((2, 4800), dtype=torch.float32)
    out = wm_mod.watermark_waveform(wav, 48000, generator=_FakeGen())
    assert out.shape == wav.shape
    assert wm_events == ["wait_stream:default", "enter_stream", "infer", "exit_stream", "sync"]

    # 2. separate.py: RoFormer wait_stream BEFORE enter_stream AND window allocated INSIDE stream_ctx
    rf_events: list[str] = []

    class _RecSepStream:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def wait_stream(self, other: Any) -> None:
            rf_events.append(f"wait:{self.tag}:{'default' if other is default_stream else 'other'}")

        def synchronize(self) -> None:
            rf_events.append(f"sync:{self.tag}")

    @contextmanager
    def _rec_sep_ctx(s: Any):
        rf_events.append(f"enter:{s.tag}")
        try:
            yield
        finally:
            rf_events.append(f"exit:{s.tag}")

    created_tags: list[str] = []
    fake_cuda_sep = types.SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        Stream=lambda: (created_tags.append(f"s{len(created_tags)}"), _RecSepStream(created_tags[-1]))[1],
        stream=_rec_sep_ctx,
        current_stream=lambda: default_stream,
    )
    monkeypatch.setattr(sep_mod, "_SEP_STREAMS", {})
    monkeypatch.setattr(sep_mod.torch, "cuda", fake_cuda_sep)
    monkeypatch.setattr(sep_mod, "_resolve_roformer_schedule", lambda cs, sr, dev: (
        rf_events.append("alloc_window"),
        (cs, torch.ones(cs, dtype=torch.float32), False),
    )[1])
    monkeypatch.setattr(sep_mod, "_run_roformer_batch", lambda _i, _m, batch: (
        rf_events.append("roformer_fwd"),
        torch.zeros_like(batch),
    )[1])

    au_stub = types.ModuleType("acestep.audio_utils")
    au_stub.read_audio_array = lambda *_a, **_kw: (np.zeros((2048, 2), dtype=np.float32), 44100)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "acestep.audio_utils", au_stub)
    ta_stub = types.ModuleType("torchaudio")
    ta_stub.functional = types.SimpleNamespace(resample=lambda x, *_a: x)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchaudio", ta_stub)

    fake_cuda_dev = types.SimpleNamespace(type="cuda")
    fake_rf_model = types.SimpleNamespace(parameters=lambda: iter([types.SimpleNamespace(device=fake_cuda_dev)]))
    fake_rf_inst = types.SimpleNamespace(
        model_run=fake_rf_model,
        model_data_cfgdict=types.SimpleNamespace(audio=types.SimpleNamespace(sample_rate=44100, chunk_size=1024), training=None),
        normalization_threshold=0.9,
    )

    orig_zeros = torch.zeros

    def _cpu_safe_zeros(*args, **kwargs):
        dev = kwargs.get("device")
        if getattr(dev, "type", None) == "cuda" or (isinstance(dev, str) and dev.startswith("cuda")):
            kwargs["device"] = "cpu"
        return orig_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", _cpu_safe_zeros)
    # Also map fake_cuda_dev in Tensor.to
    def _cpu_safe_to2(self, *args, **kwargs):
        dev = kwargs.get("device")
        if getattr(dev, "type", None) == "cuda" or (isinstance(dev, str) and dev.startswith("cuda")):
            kwargs["device"] = "cpu"
        elif args and (getattr(args[0], "type", None) == "cuda" or (isinstance(args[0], str) and args[0].startswith("cuda"))):
            args = ("cpu", *args[1:])
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _cpu_safe_to2)

    stems_rf = sep_mod._run_roformer_gpu_batched(fake_rf_inst, tmp_path / "x.wav", "lead", "wav")
    assert set(stems_rf.keys()) == {"vocals"}
    assert rf_events.index("wait:s0:default") < rf_events.index("enter:s0")
    assert rf_events.index("enter:s0") < rf_events.index("alloc_window") < rf_events.index("roformer_fwd") < rf_events.index("sync:s0") < rf_events.index("exit:s0")

    # 3. separate.py: MSST uses ACESTEP_MSST_BATCH_SIZE independently of ACESTEP_ROFORMER_BATCH_SIZE + wait_stream ordering
    msst_batches: list[int] = []
    rf_events.clear()
    monkeypatch.setenv("ACESTEP_ROFORMER_BATCH_SIZE", "16")
    monkeypatch.setenv("ACESTEP_MSST_BATCH_SIZE", "3")
    monkeypatch.setattr(sep_mod, "_load_stereo_tensor", lambda _p: (torch.zeros((2, 48000 * 10), dtype=torch.float32), 48000))
    monkeypatch.setattr(sep_mod, "_tukey_cola_window", lambda n, ov, device=None: (
        rf_events.append("alloc_msst_win"),
        torch.ones(n, dtype=torch.float32),
    )[1])
    monkeypatch.setattr(sep_mod, "_write_stem_audio", lambda p, *_a: (Path(p).write_bytes(b"wav"), Path(p))[1])
    monkeypatch.setattr(sep_mod, "_compute_stem_metrics", lambda *_a, **_kw: {"rms": -20.0})
    monkeypatch.setattr(sep_mod, "_compute_stem_peaks", lambda *_a, **_kw: [0.1])

    class _FakeMSST:
        chunk_samples = 48000 * 2  # 2s chunks with 1s step -> 9 chunks -> 3 batches of 3 (NOT 1 batch of 9!)
        hop_length = 512
        enable_onset_head = False

        def parameters(self):
            return iter([types.SimpleNamespace(device=fake_cuda_dev)])

        def __call__(self, batch_t):
            msst_batches.append(int(batch_t.shape[0]))
            return {k: torch.zeros_like(batch_t) for k in ("vocals", "drums", "bass", "guitar", "piano", "other")}

    monkeypatch.setattr(sep_mod, "get_msst_separator", lambda _m: _FakeMSST())
    monkeypatch.setattr(sep_mod, "mimo_iterative_project", lambda mix, raw, **_kw: (raw, -99.0))
    # Disable real CUDA autocast on CPU host
    monkeypatch.setattr(sep_mod.torch, "amp", types.SimpleNamespace())

    msst_out = sep_mod._execute_msst_mimo(tmp_path, tmp_path / "m.wav", "msst-1", "all", "6stem", audio_format="wav")
    assert len(msst_out["stems"]) == 6
    assert max(msst_batches) == 3, f"Expected ACESTEP_MSST_BATCH_SIZE=3 to cap MSST batches, got {msst_batches}"
    assert rf_events[0].startswith("wait:") and rf_events[1].startswith("enter:") and rf_events[2] == "alloc_msst_win"

    # 4. swap.py & clean.py: verify _wait_current_stream helper orders stream after current_stream
    for mod in (swap_mod, clean_mod):
        seen: list[str] = []
        s = types.SimpleNamespace(wait_stream=lambda cur: seen.append("ok" if cur is default_stream else "bad"))
        monkeypatch.setattr(mod.torch, "cuda", types.SimpleNamespace(current_stream=lambda: default_stream))
        mod._wait_current_stream(s)
        assert seen == ["ok"]


def test_p1_shutdown_drains_active_http_tasks_before_executor_shutdown():
    """api_server.py passes app_state=app.state so active HTTP tasks drain strictly BEFORE executor.shutdown()."""
    from concurrent.futures import ThreadPoolExecutor
    from acestep.api import worker_runtime as wr

    api_server_src = (OVERLAY_ROOT / "acestep" / "api_server.py").read_text(encoding="utf-8")
    tree = ast.parse(api_server_src)
    found_app_state_kw = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "stop_worker_tasks":
            if any(kw.arg == "app_state" for kw in node.keywords):
                found_app_state_kw = True
    assert found_app_state_kw, "api_server.py MUST pass app_state=app.state to stop_worker_tasks()"

    order: list[str] = []

    class _TrackingExecutor:
        def __init__(self) -> None:
            self._inner = ThreadPoolExecutor(max_workers=2)

        def submit(self, fn, *args, **kwargs):
            return self._inner.submit(fn, *args, **kwargs)

        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            order.append("executor_shutdown")
            self._inner.shutdown(wait=wait, cancel_futures=cancel_futures)

    async def _run():
        exec_obj = _TrackingExecutor()
        loop = asyncio.get_running_loop()

        async def _active_http_job():
            await loop.run_in_executor(exec_obj, lambda: time.sleep(0.06))
            order.append("http_task_done")

        http_task = asyncio.create_task(_active_http_job())
        cleanup_task = asyncio.create_task(asyncio.sleep(10.0))
        state = types.SimpleNamespace(active_http_tasks={"job-1": http_task})
        await asyncio.sleep(0.01)
        await wr.stop_worker_tasks(workers=[], cleanup_task=cleanup_task, executor=exec_obj, app_state=state)

    asyncio.run(_run())
    assert order == ["http_task_done", "executor_shutdown"]


def test_p1_execute_job_by_id_acquires_lane_before_claim_leaving_unclaimed_for_replica2():
    """When GPU lane is saturated, _execute_job_by_id MUST wait on lane_sem BEFORE claim_by_id so Replica #2 can steal."""
    from acestep.api import worker_runtime as wr

    async def _run():
        requests_hash = {
            "job-1": json.dumps({"kind": "generate", "request": {"prompt": "one"}}),
            "job-2": json.dumps({"kind": "generate", "request": {"prompt": "two"}}),
        }
        pending = ["job-1", "job-2"]
        claimed_calls: list[str] = []

        class _FakeQueue:
            keys = ["worker:jobs", "worker:requests", "worker:pending", "worker:active", "worker:executor"]

            def claim_by_id(self, job_id: str):
                claimed_calls.append(job_id)
                if job_id not in pending:
                    return None
                pending.remove(job_id)
                return job_id, json.loads(requests_hash[job_id])

        store = types.SimpleNamespace(
            client=types.SimpleNamespace(hget=lambda k, f: requests_hash.get(f)),
            key=lambda n: f"worker:{n}",
        )
        state = types.SimpleNamespace(job_queue=_FakeQueue(), gen_lane_limit=1, utility_lane_limit=1)

        # 1. Missing job in requests returns False immediately without calling claim_by_id
        missing_ok = await wr._execute_job_by_id(
            "job-missing",
            app_state=state,
            store=store,
            run_one_job=mock.AsyncMock(),
            cleanup_job_temp_files=lambda _id: None,
        )
        assert missing_ok is False
        assert claimed_calls == []

        # 2. Occupy the single generation lane on Replica #1
        gen_sem = wr.get_lane_semaphore(state, "generate")
        await gen_sem.acquire()
        t_waiter = asyncio.create_task(
            wr._execute_job_by_id(
                "job-2",
                app_state=state,
                store=store,
                run_one_job=mock.AsyncMock(),
                cleanup_job_temp_files=lambda _id: None,
            )
        )
        await asyncio.sleep(0.05)
        # MUST NOT have called claim_by_id yet — job-2 stays stealable in Valkey pending for Replica #2!
        assert claimed_calls == []
        assert "job-2" in pending

        # Simulate Replica #2 stealing job-2 from pending while Replica #1 waits on lane_sem
        pending.remove("job-2")
        gen_sem.release()
        res = await asyncio.wait_for(t_waiter, timeout=2.0)
        assert res is False
        assert claimed_calls == ["job-2"]
        # Semaphore must be cleanly released back to 1
        assert gen_sem._value == 1

    asyncio.run(_run())


def test_p2_continuous_batch_scheduler_cfg_cohort_fairness_no_starvation():
    """Continuous CFG traffic MUST NOT starve queued non-CFG requests (/format_input, cfg=1.0 CoT)."""
    from acestep.api import nanovllm as nv

    class _FairSeq:
        def __init__(self, seq_id: int, tag: str, is_cfg: bool, max_tokens: int, paired: Any = None) -> None:
            self.seq_id = seq_id
            self.tag = tag
            self.is_cfg = is_cfg
            self.is_unconditional = paired is not None
            self.paired_seq = paired
            self.block_table = [seq_id]
            self.tokens: list[int] = []
            self.max_tokens = max_tokens

    class _FairEngine:
        def __init__(self) -> None:
            self._next_id = 1
            self.scheduler = types.SimpleNamespace(
                max_num_seqs=16,
                waiting=deque(),
                running=deque(),
                block_manager=types.SimpleNamespace(deallocate=lambda _s: None),
            )
            self.tokenizer = types.SimpleNamespace(decode=lambda ids: ",".join(str(i) for i in ids))
            self.step_tags: list[list[str]] = []
            self.step_cohorts: list[set[bool]] = []
            self.first_step_entered = threading.Event()
            self.first_step_release = threading.Event()

        def add_request(self, prompt: str, sp: Any, unconditional_prompt: Any = None) -> int:
            sid = self._next_id
            self._next_id += 1
            is_cfg = unconditional_prompt is not None or float(getattr(sp, "cfg_scale", 1.0)) > 1.0
            seq = _FairSeq(sid, str(prompt), is_cfg, int(getattr(sp, "max_tokens", 2)))
            self.scheduler.waiting.append(seq)
            if is_cfg:
                uid = self._next_id
                self._next_id += 1
                useq = _FairSeq(uid, f"{prompt}_u", is_cfg, seq.max_tokens, paired=seq)
                seq.paired_seq = useq
                self.scheduler.waiting.append(useq)
            return sid

        def step(self):
            while self.scheduler.waiting:
                self.scheduler.running.append(self.scheduler.waiting.popleft())
            if not self.first_step_entered.is_set():
                self.first_step_entered.set()
                self.first_step_release.wait(timeout=3.0)
            cond = [s for s in self.scheduler.running if not s.is_unconditional]
            self.step_tags.append(sorted(s.tag for s in cond))
            self.step_cohorts.append({s.is_cfg for s in self.scheduler.running})
            time.sleep(0.01)
            finished = []
            nxt = deque()
            for s in list(self.scheduler.running):
                if s.is_unconditional:
                    continue
                s.tokens.append(s.seq_id * 10 + len(s.tokens) + 1)
                if len(s.tokens) >= s.max_tokens:
                    finished.append((s.seq_id, list(s.tokens)))
                else:
                    nxt.append(s)
                    if s.paired_seq is not None:
                        nxt.append(s.paired_seq)
            self.scheduler.running = nxt
            return finished, len(cond)

        def is_finished(self) -> bool:
            return not self.scheduler.waiting and not self.scheduler.running

    engine = _FairEngine()
    sched = nv.ContinuousBatchScheduler(engine, max_batch_seqs=16)
    outs: dict[str, Any] = {}
    errs: list[BaseException] = []

    def _run(tag: str, cfg_scale: float, max_tokens: int):
        try:
            outs[tag] = sched.generate_impl(
                [tag],
                types.SimpleNamespace(cfg_scale=cfg_scale, max_tokens=max_tokens),
                unconditional_prompts=[f"{tag}_u"] if cfg_scale > 1.0 else None,
            )
        except BaseException as exc:
            errs.append(exc)

    try:
        # 1. Start CFG wave C1 and hold inside its first step
        t_c1 = threading.Thread(target=_run, args=("C1", 2.0, 3))
        t_c1.start()
        assert engine.first_step_entered.wait(timeout=2.0)

        # 2. While C1 is active, enqueue non-CFG N1, followed by fresh CFG traffic C2 & C3!
        t_n1 = threading.Thread(target=_run, args=("N1", 1.0, 2))
        t_c2 = threading.Thread(target=_run, args=("C2", 2.0, 2))
        t_c3 = threading.Thread(target=_run, args=("C3", 2.0, 2))
        t_n1.start()
        time.sleep(0.03)
        t_c2.start()
        t_c3.start()
        time.sleep(0.05)

        # 3. Release C1 -> N1 MUST run immediately after C1 finishes, BEFORE C2 & C3!
        engine.first_step_release.set()
        for th in (t_c1, t_n1, t_c2, t_c3):
            th.join(timeout=4.0)

        assert not errs
        assert set(outs.keys()) == {"C1", "N1", "C2", "C3"}
        assert all(len(c) == 1 for c in engine.step_cohorts), f"Mixed cohorts: {engine.step_cohorts}"

        first_n1 = next(i for i, tags in enumerate(engine.step_tags) if "N1" in tags)
        first_c2 = next(i for i, tags in enumerate(engine.step_tags) if "C2" in tags)
        first_c3 = next(i for i, tags in enumerate(engine.step_tags) if "C3" in tags)
        assert first_n1 < first_c2 and first_n1 < first_c3, (
            f"Non-CFG request N1 starved behind C2/C3! step_tags={engine.step_tags}"
        )
        # C2 and C3 must still batch together once CFG's turn resumes
        assert any("C2" in tags and "C3" in tags for tags in engine.step_tags), (
            f"Expected C2 & C3 to batch together: {engine.step_tags}"
        )
    finally:
        sched.close()
