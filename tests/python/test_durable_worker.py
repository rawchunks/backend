"""Exercise the packaged worker with local Valkey and model doubles."""

import asyncio
import ast
import importlib.util
import json
import ipaddress
import os
import shutil
import sys
import threading
import time
import types
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import AsyncMock, Mock
import pytest
import redis
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

BASE = Path(
    os.getenv(
        "RAWCHUNKS_WORKER_SOURCE", str(Path(__file__).resolve().parents[2] / "worker")
    )
)
OVERLAY = BASE / "overlay"


def test_sample_completion_preserves_supplied_inputs():
    from acestep.api.llm_generation_inputs import prepare_llm_generation_inputs

    req = types.SimpleNamespace(
        lm_top_k=None, lm_top_p=None, thinking=False, sample_mode=True,
        sample_query="English folk song", use_format=False, use_cot_caption=False,
        use_cot_language=False, full_analysis_only=False, task_type="text2music",
        prompt="English folk song", lyrics="", bpm=100, key_scale="C major",
        time_signature="4", audio_duration=30, vocal_language="en",
        lm_temperature=.85,
    )
    sample = Mock(return_value=types.SimpleNamespace(success=True, caption="Different song", lyrics="Generated lyrics", bpm=30, keyscale="E major", timesignature="3", duration=243))
    prepared = prepare_llm_generation_inputs(app_state=types.SimpleNamespace(), llm_handler=None, req=req, selected_handler_device="cuda", parse_description_hints=lambda _: ("zh", False), create_sample_fn=sample, format_sample_fn=Mock(), ensure_llm_ready_fn=Mock())
    assert (prepared.caption, prepared.lyrics, prepared.bpm, prepared.key_scale, prepared.time_signature, prepared.audio_duration) == (req.prompt, "Generated lyrics", 100, "C major", "4", 30)
    assert sample.call_args.kwargs["vocal_language"] == "en"
    assert prepared.use_cot_caption is False and prepared.use_cot_language is False


def test_sample_completion_fills_only_missing_metadata():
    from acestep.api.llm_generation_inputs import prepare_llm_generation_inputs

    req = types.SimpleNamespace(lm_top_k=None, lm_top_p=None, thinking=False, sample_mode=True, sample_query="Folk", use_format=False, use_cot_caption=False, use_cot_language=False, full_analysis_only=False, task_type="text2music", prompt="Folk", lyrics="Existing lyrics", bpm=None, key_scale="", time_signature="", audio_duration=None, vocal_language="en", lm_temperature=.85)
    sample = lambda **_: types.SimpleNamespace(success=True, caption="Different song", lyrics="Different lyrics", bpm=100, keyscale="C major", timesignature="4", duration=30)
    prepared = prepare_llm_generation_inputs(app_state=types.SimpleNamespace(), llm_handler=None, req=req, selected_handler_device="cuda", parse_description_hints=lambda _: (None, False), create_sample_fn=sample, format_sample_fn=Mock(), ensure_llm_ready_fn=Mock())
    assert (prepared.caption, prepared.lyrics, prepared.bpm, prepared.key_scale, prepared.audio_duration) == ("Folk", "Existing lyrics", 100, "C major", 30)


@pytest.fixture(autouse=True)
def modules(monkeypatch):
    for name, path in [
        ("acestep", OVERLAY / "acestep"),
        ("acestep.api", OVERLAY / "acestep/api"),
        ("acestep.api.jobs", OVERLAY / "acestep/api/jobs"),
        ("acestep.api.http", OVERLAY / "acestep/api/http"),
    ]:
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, module)
    for name in list(sys.modules):
        if name.startswith("acestep.") and name not in (
            "acestep.api",
            "acestep.api.jobs",
            "acestep.api.http",
        ):
            monkeypatch.delitem(sys.modules, name, raising=False)
    constants = types.ModuleType("acestep.constants")
    constants.DEFAULT_DIT_INSTRUCTION = "instruction"
    monkeypatch.setitem(sys.modules, constants.__name__, constants)
    handler = types.ModuleType("acestep.handler")
    handler.AceStepHandler = object
    monkeypatch.setitem(sys.modules, handler.__name__, handler)


@pytest.fixture
def durable():
    from acestep.api.jobs.store import _JobStore
    from acestep.api.jobs.durable import DurableQueue

    uri = os.getenv("RAWCHUNKS_TEST_VALKEY_URI")
    if not uri:
        pytest.skip("Set RAWCHUNKS_TEST_VALKEY_URI to a local Valkey server")
    from urllib.parse import urlsplit

    parsed = urlsplit(uri)
    if (
        parsed.scheme != "redis"
        or not parsed.hostname
        or not ipaddress.ip_address(parsed.hostname).is_loopback
    ):
        pytest.fail("RAWCHUNKS_TEST_VALKEY_URI must use a loopback Redis URL")
    client = redis.Redis.from_url(uri, decode_responses=True)
    ns = "rawchunks:test:worker:" + uuid.uuid4().hex
    store = _JobStore(client=client, namespace=ns)
    queue = DurableQueue(store, 1)
    try:
        yield store, queue
    finally:
        for key in client.scan_iter(ns + ":*"):
            client.delete(key)


def test_atomic_admission_capacity_no_orphans(durable):
    from acestep.api.jobs.durable import QueueFull

    store, q = durable
    q.admit({"prompt": "one"}, job_id="job")
    for _ in range(100):
        with pytest.raises(QueueFull):
            q.admit({"prompt": "two"})
    assert store.get_stats()["total"] == 1 and q.qsize() == 1


def test_idempotent_replay_and_conflict_after_ack(durable):
    store, q = durable
    first, _ = q.admit({"prompt": "one"}, job_id="job")
    q.acquire()
    q.claim()
    store.mark_running("job")
    store.mark_succeeded("job", {"audio_paths": ["x"]})
    q.ack("job")
    replay, _ = q.admit({"prompt": "one"}, job_id="job")
    assert (
        replay.job_id == first.job_id
        and replay.status == "succeeded"
        and q.qsize() == 0
    )
    with pytest.raises(ValueError, match="different"):
        q.admit({"prompt": "two"}, job_id="job")


def test_restart_recovery_fences_old_executor(durable):
    from acestep.api.jobs.store import _JobStore
    from acestep.api.jobs.durable import DurableQueue, LeaseLost

    store, q = durable
    q.admit({"prompt": "one"}, job_id="job")
    assert q.acquire()
    q.claim()
    store.mark_running("job")
    fresh = _JobStore(client=store.client, namespace=store.namespace)
    other = DurableQueue(fresh, 1)
    assert fresh.get("job").status == "running" and not other.acquire()
    store.client.delete(q.keys[4])
    assert other.acquire()
    assert other.claim()[0] == "job"
    with pytest.raises(LeaseLost):
        store.mark_succeeded("job", {})
    fresh.mark_succeeded("job", {"audio_paths": ["new"]})
    other.ack("job")
    assert q.qsize() == 0


def test_concurrent_admission_rejects_without_block(durable):
    from acestep.api.jobs.durable import QueueFull

    store, q = durable

    def admit(i):
        try:
            return q.admit({"prompt": str(i)}, job_id="job-" + str(i))[0].job_id
        except QueueFull:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(admit, range(100)))
    assert len([x for x in results if x]) == 1 and store.get_stats()["total"] == 1


def test_terminal_cleanup_failure_ack_balanced_and_retries(
    durable, tmp_path, monkeypatch
):
    from acestep.api.jobs import worker_loops

    store, q = durable
    path = tmp_path / "upload"
    path.write_bytes(b"x")
    q.admit({}, job_id="job", temp_files=[str(path)])
    q.acquire()
    q.claim()

    async def run(*_):
        store.mark_succeeded("job", {})

    state = types.SimpleNamespace(job_queue=q)
    remove = worker_loops.os.remove

    def denied(p):
        raise PermissionError("denied")

    monkeypatch.setattr(worker_loops.os, "remove", denied)
    asyncio.run(
        worker_loops.process_queue_item("job", {}, state, store, run, AsyncMock())
    )
    assert (
        q.qsize() == 0
        and store.temp_files("job") == [str(path)]
        and store.client.hlen(q.keys[3]) == 0
    )
    monkeypatch.setattr(worker_loops.os, "remove", remove)

    async def sleep(_):
        if not path.exists():
            raise asyncio.CancelledError

    asyncio.run(worker_loops.run_job_store_cleanup_loop(store, 1, sleep_fn=sleep))
    assert not path.exists() and store.temp_files("job") == []


def test_bounded_observer_does_not_block_cleanup(durable):
    from acestep.api.jobs import worker_loops

    store, q = durable
    q.admit({}, job_id="job")
    q.acquire()
    q.claim()

    async def scenario():
        rec = store.get("job")
        rec.done_event = asyncio.Event()
        rec.progress_queue = asyncio.Queue(maxsize=1)

        async def run(*_):
            store.mark_succeeded("job", {})

        await worker_loops.process_queue_item(
            "job", {}, types.SimpleNamespace(job_queue=q), store, run, AsyncMock()
        )
        assert rec.done_event.is_set() and q.qsize() == 0

    asyncio.run(scenario())


@pytest.fixture
def separation(durable, monkeypatch, tmp_path):
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    api = types.ModuleType("demucs.api")
    separator = Mock()
    separator.samplerate = 44100
    separator.separate_audio_file.return_value = (
        0,
        {"vocals": 1, "drums": 2, "bass": 3, "other": 4},
    )
    api.Separator = Mock(return_value=separator)

    def save(tensor, path, **kwargs):
        Path(path).write_bytes(b"output")

    api.save_audio = Mock(side_effect=save)
    demucs = types.ModuleType("demucs")
    demucs.api = api
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "demucs", demucs)
    monkeypatch.setitem(sys.modules, "demucs.api", api)
    from acestep.api.http import separate

    store, q = durable
    q.maxsize = 100
    assert q.acquire()
    app = FastAPI()
    app.state.temp_audio_dir = str(tmp_path / "audio")
    Path(app.state.temp_audio_dir).mkdir()
    app.state.executor = ThreadPoolExecutor(max_workers=1)
    app.state.job_queue = q

    async def verify(request: Request):
        if request.headers.get("Authorization") != "Bearer key":
            raise HTTPException(401, "Unauthorized")

    separate.register_separate_route(app, verify, lambda data: {"data": data}, store)
    stop = threading.Event()

    def consume():
        async def loop():
            from acestep.api.jobs.worker_loops import process_queue_item

            while not stop.is_set():
                item = q.claim()
                if item:
                    identifier, payload = item

                    async def run(identifier, req):
                        await separate.execute_separation_job(
                            app.state, store, identifier, req
                        )

                    await process_queue_item(
                        identifier,
                        payload["request"],
                        app.state,
                        store,
                        run,
                        AsyncMock(),
                    )
                else:
                    await asyncio.sleep(0.001)

        asyncio.run(loop())

    thread = threading.Thread(target=consume)
    thread.start()
    source = Path(app.state.temp_audio_dir) / "source.wav"
    source.write_bytes(b"fake audio")
    data = types.SimpleNamespace(
        module=separate,
        app=app,
        client=TestClient(app),
        store=store,
        queue=q,
        source=source,
        api=api,
        separator=separator,
        headers={"Authorization": "Bearer key"},
        tmp=tmp_path,
    )
    try:
        yield data
    finally:
        stop.set()
        thread.join()
        app.state.executor.shutdown()


@pytest.mark.parametrize(
    "mode", ["all", "vocals", "drums", "bass", "other", "instrumental"]
)
def test_separation_stem_type_and_retry_receipt(separation, mode):
    f = separation
    headers = {**f.headers, "Idempotency-Key": "sep-job"}
    first = f.client.post(
        "/isolate",
        json={"src_audio_path": str(f.source), "stem_type": mode},
        headers=headers,
    )
    assert first.status_code == 200
    stems = first.json()["data"]["stems"]
    assert list(stems) == (
        ["vocals", "drums", "bass", "other"]
        if mode == "all"
        else [mode]
    )
    retry = f.client.post(
        "/isolate",
        json={"src_audio_path": str(f.source), "stem_type": mode},
        headers=headers,
    )
    assert retry.json() == first.json()
    f.separator.separate_audio_file.assert_called_once()


def test_separation_sandbox_query_parse_and_symlink(separation):
    f = separation
    private = f.tmp / "secret"
    private.write_bytes(b"secret")
    for src in [str(private), "/v1/audio?path=" + str(private)]:
        assert (
            f.client.post(
                "/isolate", json={"src_audio_path": src}, headers=f.headers
            ).status_code
            == 403
        )
    link = Path(f.app.state.temp_audio_dir) / "link"
    link.symlink_to(private)
    assert (
        f.client.post(
            "/isolate", json={"src_audio_path": str(link)}, headers=f.headers
        ).status_code
        == 403
    )
    query = "/v1/audio?" + __import__("urllib.parse", fromlist=["urlencode"]).urlencode(
        {"path": str(f.source), "download": "1"}
    )
    assert (
        f.client.post(
            "/isolate", json={"src_audio_path": query}, headers=f.headers
        ).status_code
        == 200
    )


def test_metadata_and_redirect_urls_fail_closed(separation, monkeypatch):
    from acestep.api import net

    f = separation
    resolver = Mock(return_value=[(2, 1, 6, "", ("169.254.169.254", 80))])
    monkeypatch.setattr(net, "resolve_host", resolver)
    assert (
        f.client.post(
            "/isolate",
            json={"src_audio_path": "http://169.254.169.254/audio"},
            headers=f.headers,
        ).status_code
        == 403
    )
    assert f.store.get_stats()["total"] == 0


def test_download_bound_and_failure_terminal(separation, monkeypatch):
    import io
    from acestep.api import net

    f = separation
    monkeypatch.setattr(
        net,
        "resolve_host",
        lambda *_args, **_kw: [(2, 1, 6, "", ("8.8.8.8", 443))],
    )

    class Body(io.BytesIO):
        headers = {
            "Content-Type": "audio/wav",
            "Content-Length": str(net.MAX_AUDIO_BYTES + 1),
        }

    opener = Mock()
    opener.open.return_value = Body(b"x")
    monkeypatch.setattr(
        net.urllib.request, "build_opener", Mock(return_value=opener)
    )
    r = f.client.post(
        "/isolate",
        json={"src_audio_path": "https://example.com/audio"},
        headers={**f.headers, "Idempotency-Key": "sep-remote"},
    )
    assert r.status_code == 500 and f.store.get("sep-remote").status == "failed"
    assert opener.open.call_args.kwargs["timeout"] > 0
    assert not list(Path(f.app.state.temp_audio_dir).glob("*input*"))


def test_gpu_generation_and_separation_share_one_gate(separation):
    from acestep.api.gpu import run_gpu

    f = separation
    active = 0
    maximum = 0
    lock = threading.Lock()

    def execute(*_):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.01)
        with lock:
            active -= 1
        return 0, {"vocals": 1, "drums": 2, "bass": 3, "other": 4}

    f.separator.separate_audio_file.side_effect = execute

    def generation(_):
        return asyncio.run(run_gpu(f.app.state, execute))

    def separate(_):
        return f.client.post(
            "/isolate", json={"src_audio_path": str(f.source)}, headers=f.headers
        ).status_code

    with ThreadPoolExecutor(max_workers=8) as pool:
        calls = [
            pool.submit(generation, i) if i % 2 else pool.submit(separate, i)
            for i in range(8)
        ]
        results = [c.result() for c in calls]
    assert maximum == 1 and all(x == 200 for i, x in enumerate(results) if not i % 2)


def test_job_lora_restores_base_state_and_failure_marks_slot_unhealthy():
    from acestep.api.gpu import apply_job_lora

    handler = Mock()
    handler.lora_loaded = False
    handler.model = object()
    handler._rawchunks_manual_lora = {}
    app_state = types.SimpleNamespace(handler=handler, _initialized=True)
    for name in (
        "unload_lora",
        "load_lora",
        "set_lora_scale",
        "set_use_lora",
    ):
        getattr(handler, name).return_value = "✅ ok"
    cleanup = apply_job_lora(
        handler,
        types.SimpleNamespace(lora_path="/adapters/voice", lora_alpha=0.7),
        app_state=app_state,
    )
    cleanup()
    handler.load_lora.assert_called_once_with("/adapters/voice")
    assert handler.set_lora_scale.call_args.args == (0.7,)
    assert handler.set_use_lora.call_args.args == (True,)
    handler.unload_lora.assert_called_once()
    assert app_state._initialized is True
    handler.unload_lora.side_effect = ["❌ failed"]
    cleanup = apply_job_lora(
        handler,
        types.SimpleNamespace(lora_path="/adapters/voice", lora_alpha=0.7),
        app_state=app_state,
    )
    with pytest.raises(RuntimeError):
        cleanup()
    # Resident model is never nulled into a zombie slot; /health readiness flips False.
    assert handler.model is not None
    assert app_state._initialized is False


def test_patch_preflight_idempotent_and_drift_fail_closed(tmp_path):
    spec = importlib.util.spec_from_file_location("tested_patch", BASE / "patch.py")
    patch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patch)
    overlay = tmp_path / "overlay"
    root = tmp_path / "root"
    overlay.mkdir()
    root.mkdir()
    (overlay / "a.py").write_text("x=2\n")
    (root / "a.py").write_text("x=1\n")
    (overlay / "b.py").write_text("y=2\n")
    (root / "b.py").write_text("y=1\n")
    import hashlib

    manifest = tmp_path / "manifest"
    manifest.write_text(
        json.dumps(
            {
                "files": {
                    "a.py": hashlib.sha256(b"x=1\n").hexdigest(),
                    "b.py": hashlib.sha256(b"y=1\n").hexdigest(),
                }
            }
        )
    )
    (root / "b.py").write_text("drift\n")
    with pytest.raises(RuntimeError):
        patch.install(root, overlay, manifest)
    assert (root / "a.py").read_text() == "x=1\n"
    (root / "b.py").write_text("y=1\n")
    assert patch.install(root, overlay, manifest) == 2
    assert patch.install(root, overlay, manifest) == 0


def test_real_worker_runtime_mixed_jobs_and_graceful_shutdown(
    durable, monkeypatch, tmp_path
):
    from acestep.api import worker_runtime

    store, q = durable
    q.maxsize = 10
    from acestep.api.jobs.store import _JobStore
    from acestep.api.jobs.durable import DurableQueue

    app = FastAPI()
    app.state.executor = ThreadPoolExecutor(max_workers=1)
    app.state.job_queue = q
    app.state.temp_audio_dir = str(tmp_path)
    fake = types.ModuleType("acestep.api.http.separate")
    executed = []

    async def separate(state, store, identifier, req):
        executed.append(("separate", identifier))
        store.mark_running(identifier)
        store.mark_succeeded(identifier, {"stems": {"vocals": "x"}})

    fake.execute_separation_job = separate
    monkeypatch.setitem(sys.modules, fake.__name__, fake)

    async def run(identifier, req):
        executed.append(("generate", identifier))
        store.mark_running(identifier)
        store.mark_succeeded(identifier, {"audio_paths": ["y"]})

    async def scenario():
        q.admit({"prompt": "x"}, job_id="gen")
        q.admit({"src_audio_path": "x"}, kind="separate", job_id="sep")
        workers, cleanup = worker_runtime.start_worker_tasks(
            app_state=app.state,
            store=store,
            worker_count=1,
            run_one_job=run,
            cleanup_job_temp_files=AsyncMock(),
            cleanup_interval_seconds=100,
        )
        await asyncio.wait_for(q.wait("sep"), 1)
        await worker_runtime.stop_worker_tasks(
            workers=workers, cleanup_task=cleanup, executor=app.state.executor
        )
        await worker_runtime.stop_durable_runtime(app.state)
        assert not store.client.get(q.keys[4]) and store.client.hlen(q.keys[3]) == 0

    asyncio.run(scenario())
    assert executed == [("generate", "gen"), ("separate", "sep")]


def test_release_route_admits_stable_task_and_cleans_rejection(
    durable, monkeypatch, tmp_path
):
    parser = types.ModuleType("acestep.api.http.release_task_request_parser")
    parser.parse_release_task_request = AsyncMock(
        return_value=(types.SimpleNamespace(prompt="x"), [])
    )
    monkeypatch.setitem(sys.modules, parser.__name__, parser)
    from acestep.api.http.release_task_route import register_release_task_route

    store, q = durable
    app = FastAPI()
    app.state.job_queue = q
    register_release_task_route(
        app,
        Mock(),
        lambda data: {"data": data},
        store,
        object,
        object,
        Mock(),
        AsyncMock(),
        object,
        "",
        0.8,
        2,
        0.9,
    )
    endpoint = next(
        r.endpoint for r in app.routes if getattr(r, "path", "") == "/release_task"
    )

    async def scenario():
        first = await endpoint(Mock(), None, "stable-id")
        assert first["data"]["task_id"] == "stable-id"
        assert (await endpoint(Mock(), None, "stable-id"))["data"][
            "task_id"
        ] == "stable-id"
        upload = tmp_path / "upload"
        upload.write_bytes(b"x")
        parser.parse_release_task_request.return_value = (
            types.SimpleNamespace(prompt="two"),
            [str(upload)],
        )
        with pytest.raises(HTTPException) as exc:
            await endpoint(Mock(), None, "other-id")
        assert (
            exc.value.status_code == 429
            and not upload.exists()
            and store.get("other-id") is None
        )

    asyncio.run(scenario())


def test_completed_recovery_preserves_result_without_rerun(durable):
    from acestep.api.jobs.store import _JobStore
    from acestep.api.jobs.durable import DurableQueue

    store, q = durable
    q.admit({}, job_id="job")
    q.acquire()
    q.claim()
    store.mark_succeeded("job", {"audio_paths": ["x"]})
    store.client.delete(q.keys[4])
    other = DurableQueue(_JobStore(client=store.client, namespace=store.namespace), 1)
    assert other.acquire()
    assert other.claim() is None and store.get("job").result == {"audio_paths": ["x"]}


def test_pinned_remote_transport_uses_validated_ip_and_original_tls_host(
    separation, monkeypatch
):
    from acestep.api import net

    monkeypatch.setattr(
        net, "resolve_host", lambda *a, **k: [(2, 1, 6, "", ("8.8.8.8", 443))]
    )
    handler = net._PinnedHTTPSHandler()
    socket_connect = Mock()
    monkeypatch.setattr(net.socket, "create_connection", socket_connect)
    seen = {}

    def do_open(factory, request, **kwargs):
        connection = factory("audio.example:443", timeout=5)
        seen["host"] = connection.host
        connection._create_connection(("audio.example", 443), 5, None)
        return object()

    monkeypatch.setattr(handler, "do_open", do_open)
    handler.https_open(net.urllib.request.Request("https://audio.example/file"))
    assert seen["host"] == "audio.example" and socket_connect.call_args.args[0] == (
        "8.8.8.8",
        443,
    )


def test_query_result_preserves_stems_for_lost_http_receipt(durable):
    from acestep.api.http.query_result_service import collect_query_results

    store, q = durable
    q.admit({}, kind="separate", job_id="sep")
    q.acquire()
    q.claim()
    store.mark_succeeded(
        "sep",
        {
            "audio_paths": ["vocals.wav"],
            "stems": {"vocals": "/v1/audio?path=vocals.wav"},
            "metas": {"caption": "vocals"},
        },
    )
    result = collect_query_results(
        ["sep"],
        None,
        store,
        lambda status: 1 if status == "succeeded" else 0,
        "prefix",
        600,
        lambda: "",
    )[0]
    assert (
        result["stems"] == {"vocals": "/v1/audio?path=vocals.wav"}
        and result["status"] == 1
    )
    assert json.loads(result["result"])[0]["file"] == "vocals.wav"


@pytest.mark.parametrize("name", ["jobs", "requests", "pending", "files", "digests"])
def test_admission_preflight_wrongtype_has_no_partial_mutation(durable, name):
    store, q = durable
    key = store.key(name)
    store.client.set(key, "corrupted")
    before = {
        k: store.client.dump(k) for k in store.client.scan_iter(store.namespace + ":*")
    }
    with pytest.raises(redis.ResponseError, match="WRONGTYPE"):
        q.admit({"prompt": "x"}, job_id="never-admitted")
    after = {
        k: store.client.dump(k) for k in store.client.scan_iter(store.namespace + ":*")
    }
    assert after == before


@pytest.mark.parametrize(
    "operation,corrupt",
    [("claim", "active"), ("recover", "pending"), ("ack", "requests")],
)
def test_claim_recovery_ack_preflight_cannot_partially_modify_state(
    durable, operation, corrupt
):
    from acestep.api.jobs.durable import RECOVER

    store, q = durable
    q.admit({}, job_id="job")
    q.acquire()
    if operation == "ack":
        q.claim()
        store.mark_succeeded("job", {})
    key = store.key(corrupt)
    store.client.delete(key)
    store.client.set(key, "corrupt")
    before = {
        k: store.client.dump(k)
        for k in store.client.scan_iter(store.namespace + ":*")
        if k != store.key("executor")
    }
    with pytest.raises(redis.ResponseError, match="WRONGTYPE"):
        if operation == "claim":
            q.claim()
        elif operation == "ack":
            q.ack("job")
        else:
            store.client.eval(RECOVER, 5, *q.keys, q.owner)
    after = {
        k: store.client.dump(k)
        for k in store.client.scan_iter(store.namespace + ":*")
        if k != store.key("executor")
    }
    assert before == after


def test_existing_local_queue_put_preserves_observers_and_atomic_membership(durable):
    store, q = durable
    rec = store.create()
    rec.done_event = asyncio.Event()
    rec.progress_queue = asyncio.Queue()
    asyncio.run(q.put((rec.job_id, types.SimpleNamespace(prompt="local"))))
    assert (
        store.get(rec.job_id) is rec and rec.done_event is not None and q.qsize() == 1
    )
    q.acquire()
    identifier, payload = q.claim()
    assert identifier == rec.job_id and payload["request"]["prompt"] == "local"


def test_overlay_has_no_added_provider_module():
    assert not (BASE / "overlay/acestep/openrouter_adapter.py").exists()
    # Training registration is a reviewed pinned overlay; provider adapter stays upstream.
    assert (BASE / "overlay/acestep/api/train_api_service.py").is_file()


def test_all_packaged_modules_compile_and_manifest_is_complete():
    overlay = BASE / "overlay"
    manifest = json.loads((BASE / "source.json").read_text())
    files = {p.relative_to(overlay).as_posix() for p in overlay.rglob("*.py")}
    assert files == set(manifest["files"])
    for relative in files:
        compile((overlay / relative).read_bytes(), relative, "exec")


def test_lifespan_queue_and_shutdown_install_actual_durable_runtime():
    overlay = BASE / "overlay/acestep"
    lifespan = (overlay / "api/lifespan_runtime.py").read_text()
    server = (overlay / "api_server.py").read_text()
    assert (
        "app.state.job_queue = DurableQueue(store, maxsize=queue_maxsize)" in lifespan
    )
    assert (
        "await stop_worker_tasks(" in server
        and "await stop_durable_runtime(app.state)" in server
    )
    assert "app.state.local_cache = None" in lifespan


@pytest.fixture
def startup(monkeypatch, tmp_path):
    downloader = types.ModuleType("acestep.model_downloader")
    downloader.get_checkpoints_dir = lambda: tmp_path
    gpu = types.ModuleType("acestep.gpu_config")
    gpu.VRAM_AUTO_OFFLOAD_THRESHOLD_GB = 20
    gpu.get_gpu_config = lambda: types.SimpleNamespace(gpu_memory_gb=40)
    gpu.set_global_gpu_config = lambda config: None
    llm = types.ModuleType("acestep.api.startup_llm_init")
    llm.initialize_llm_at_startup = Mock()
    for module in [downloader, gpu, llm]:
        monkeypatch.setitem(sys.modules, module.__name__, module)
    from acestep.api import startup_model_init

    monkeypatch.setenv("ACESTEP_CONFIG_PATH", "acestep-v15-xl-turbo")
    monkeypatch.setenv("ACESTEP_OFFLOAD_TO_CPU", "true")
    monkeypatch.setenv("ACESTEP_OFFLOAD_DIT_TO_CPU", "false")
    handlers = [Mock(), Mock(), Mock()]
    for handler in handlers:
        handler.initialize_service.return_value = ("loaded", True)
    app = FastAPI()
    app.state.gpu_config = gpu.get_gpu_config()
    app.state._initialized = app.state._initialized2 = app.state._initialized3 = False
    kwargs = {
        "app": app, "handler": handlers[0], "handler2": handlers[1], "handler3": handlers[2],
        "llm_handler": object(), "config_path2": "acestep-v15-xl-sft", "config_path3": "acestep-v15-xl-base",
        "get_project_root": lambda: str(tmp_path), "get_model_name": lambda name: name,
        "ensure_model_downloaded": Mock(),
        "env_bool": lambda name, default: os.getenv(name, str(default)).lower() == "true",
    }
    return types.SimpleNamespace(module=startup_model_init, kwargs=kwargs, handlers=handlers, llm=llm, app=app)


def test_startup_loads_every_configured_slot_on_gpu(startup):
    startup.module.do_model_initialization(**startup.kwargs)
    for index, handler in enumerate(startup.handlers):
        suffix = str(index + 1) if index else ""
        assert getattr(startup.app.state, "_initialized" + suffix)
        assert handler.initialize_service.call_args.kwargs["offload_dit_to_cpu"] is False
    startup.llm.initialize_llm_at_startup.assert_called_once()


@pytest.mark.parametrize("slot", [0, 1, 2])
@pytest.mark.parametrize("failure", ["download", "returned", "raised"])
def test_startup_rejects_any_failed_configured_slot(startup, slot, failure):
    models = ["acestep-v15-xl-turbo", "acestep-v15-xl-sft", "acestep-v15-xl-base"]
    if failure == "download":
        def download(model, directory):
            if model == models[slot]:
                raise RuntimeError("checkpoint unavailable")
        startup.kwargs["ensure_model_downloaded"].side_effect = download
    elif failure == "returned":
        startup.handlers[slot].initialize_service.return_value = ("checkpoint unavailable", False)
    else:
        startup.handlers[slot].initialize_service.side_effect = RuntimeError("checkpoint unavailable")
    with pytest.raises(RuntimeError, match="checkpoint unavailable"):
        startup.module.do_model_initialization(**startup.kwargs)
    suffix = str(slot + 1) if slot else ""
    assert not getattr(startup.app.state, "_initialized" + suffix)
    startup.llm.initialize_llm_at_startup.assert_not_called()
    for handler in startup.handlers[slot + 1:]:
        handler.initialize_service.assert_not_called()


@pytest.mark.parametrize("init_fails", [False, True])
def test_startup_initializes_models_before_acquiring_executor_lease(init_fails):
    from contextlib import asynccontextmanager

    source = ast.parse((OVERLAY / "acestep/api_server.py").read_text())
    lifespan = next(node for node in ast.walk(source) if isinstance(node, ast.AsyncFunctionDef) and node.name == "lifespan")
    events = []
    runtime = types.SimpleNamespace(**dict.fromkeys(["handler", "llm_handler", "handler2", "handler3", "config_path2", "config_path3", "executor"]))

    def initialize(**kwargs):
        events.append("initialize")
        if init_fails:
            raise RuntimeError("Initialization failed")

    def start(**kwargs):
        events.append("acquire")
        return [], None

    async def stop(**kwargs):
        events.append("drain")

    async def release(state):
        events.append("release")

    scope = dict.fromkeys([
        "store", "QUEUE_MAXSIZE", "INITIAL_AVG_JOB_SECONDS", "AVG_WINDOW", "WORKER_COUNT", "JOB_STORE_CLEANUP_INTERVAL",
        "_get_project_root", "initialize_training_state", "_get_model_name", "_ensure_model_downloaded", "_env_bool",
    ])
    scope.update({
        "os": os, "asynccontextmanager": asynccontextmanager, "FastAPI": FastAPI, "asyncio": asyncio,
        "GenerateMusicRequest": object, "AceStepHandler": object, "LLMHandler": object,
        "initialize_lifespan_runtime": lambda **kwargs: runtime,
        "initialize_models_at_startup": initialize, "start_worker_tasks": start,
        "stop_worker_tasks": stop, "stop_durable_runtime": release,
    })
    exec(compile(ast.Module(body=[lifespan], type_ignores=[]), "api_server.py", "exec"), scope)

    async def scenario():
        app = FastAPI()
        app.state.role = "generation"
        app.state._config_path = app.state._config_path2 = app.state._config_path3 = ""
        async with scope["lifespan"](app):
            events.append("ready")

    if init_fails:
        with pytest.raises(RuntimeError, match="Initialization failed"):
            asyncio.run(scenario())
        assert events == ["initialize"]
    else:
        asyncio.run(scenario())
        assert events == ["initialize", "acquire", "ready", "drain", "release"]


@pytest.mark.parametrize(
    "payload,status",
    [
        ({}, 422),
        ({"src_audio_path": ""}, 400),
        ({"src_audio_path": None}, 422),
        ({"src_audio_path": "x", "stem_type": "unsupported"}, 422),
    ],
)
def test_separation_invalid_request_and_auth_precede_admission(
    separation, payload, status
):
    f = separation
    assert (
        f.client.post("/isolate", json=payload, headers=f.headers).status_code
        == status
    )
    assert (
        f.client.post("/isolate", json={"src_audio_path": str(f.source)}).status_code
        == 401
    )
    assert f.store.get_stats()["total"] == 0


def test_missing_input_and_inference_error_terminalize(separation):
    f = separation
    assert (
        f.client.post(
            "/isolate",
            json={"src_audio_path": str(f.source.parent / "missing")},
            headers=f.headers,
        ).status_code
        == 404
    )
    f.separator.separate_audio_file.side_effect = RuntimeError("inference failed")
    r = f.client.post(
        "/isolate",
        json={"src_audio_path": str(f.source), "model": "htdemucs"},
        headers={**f.headers, "Idempotency-Key": "sep-error"},
    )
    assert r.status_code == 500 and f.store.get("sep-error").status == "failed"
    assert f.store.client.hlen(f.queue.keys[3]) == 0


@pytest.mark.parametrize("cuda,expected", [(False, "cpu"), (True, "cuda")])
def test_separator_lazy_singleton_device_selection(separation, cuda, expected):
    f = separation
    f.module.torch.cuda.is_available = lambda: cuda
    first = f.module.get_separator()
    assert f.module.get_separator() is first
    f.api.Separator.assert_called_once_with(model="htdemucs", device=expected)


def test_missing_stems_all_skips_and_explicit_mode_fails(separation):
    f = separation
    f.separator.separate_audio_file.return_value = (0, {"vocals": 1})
    all_result = f.client.post(
        "/isolate", json={"src_audio_path": str(f.source), "model": "htdemucs"}, headers=f.headers
    )
    assert list(all_result.json()["data"]["stems"]) == ["vocals"]
    explicit = f.client.post(
        "/isolate",
        json={"src_audio_path": str(f.source), "stem_type": "instrumental", "model": "htdemucs"},
        headers=f.headers,
    )
    assert explicit.status_code == 500


def test_remote_success_streams_then_cleans_input(separation, monkeypatch):
    import io
    from acestep.api import net

    f = separation
    monkeypatch.setattr(
        net, "resolve_host", lambda *a, **k: [(2, 1, 6, "", ("8.8.8.8", 443))]
    )

    class Body(io.BytesIO):
        headers = {"Content-Type": "audio/wav", "Content-Length": "5"}

    opener = Mock()
    opener.open.return_value = Body(b"audio")
    monkeypatch.setattr(
        net.urllib.request, "build_opener", Mock(return_value=opener)
    )
    result = f.client.post(
        "/isolate",
        json={"src_audio_path": "https://audio.example/file", "model": "htdemucs"},
        headers={**f.headers, "Idempotency-Key": "remote-success"},
    )
    assert (
        result.status_code == 200
        and f.store.get("remote-success").status == "succeeded"
    )
    assert f.separator.separate_audio_file.call_args.args[0].endswith(
        "remote-success_input.audio"
    )
    assert not list(Path(f.app.state.temp_audio_dir).glob("*input*"))


def test_progress_store_lifecycle_retention_and_duplicate_identity(durable):
    from acestep.api.jobs.store import _JobStore

    store, q = durable
    rec = store.create_with_id("manual", env="production")
    store.mark_running("manual")
    store.update_progress("manual", 0.4, "diffusion")
    store.update_progress_text("manual", "text")
    store.update_status_text("manual", "status")
    assert (
        rec is store.get("manual")
        and rec.progress == 0.4
        and rec.env == "production"
        and rec.stage == "diffusion"
    )
    assert rec.progress_text == "text" and rec.status_text == "status"
    store.mark_succeeded("manual", {"x": 1})
    store.mark_failed("manual", "late failure")
    assert (
        store.create_with_id("manual") is rec
        and rec.status == "succeeded"
        and rec.result == {"x": 1}
    )
    assert _JobStore(client=store.client, namespace=store.namespace).get(
        "manual"
    ).result == {"x": 1}
    assert (
        store.cleanup_old_jobs(max_age_seconds=-1) == 1 and store.get("manual") is None
    )


@pytest.mark.parametrize("value", [-2, 0, 0.25, 2, "0.4"])
def test_store_progress_clamping(durable, value):
    store, _ = durable
    store.create_with_id("job")
    store.update_progress("job", value)
    assert store.get("job").progress == max(0, min(1, float(value)))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "bad"])
def test_store_rejects_invalid_progress_without_mutation(durable, value):
    store, _ = durable
    store.create_with_id("job")
    with pytest.raises(ValueError):
        store.update_progress("job", value)
    assert store.get("job").progress == 0


@pytest.mark.parametrize(
    "method,args",
    [("mark_running", ()), ("mark_succeeded", ({},)), ("mark_failed", ("error",))],
)
def test_store_missing_lifecycle_id_raises(durable, method, args):
    store, _ = durable
    with pytest.raises(KeyError):
        getattr(store, method)("missing", *args)


def test_local_queue_put_full_cleans_only_unadmitted_record(durable, tmp_path):
    store, q = durable
    q.admit({}, job_id="accepted")
    rejected = store.create()
    with pytest.raises(HTTPException) as exc:
        asyncio.run(q.put((rejected.job_id, types.SimpleNamespace(prompt="rejected"))))
    assert exc.value.status_code == 429 and store.get(rejected.job_id) is None
    assert store.get("accepted") is not None and q.qsize() == 1


def test_process_cancelled_inference_balances_queue_and_wakes_waiters():
    from acestep.api.jobs.worker_loops import process_queue_item

    async def scenario():
        queue = asyncio.Queue()
        queue.put_nowait(("job", {}))
        queue.get_nowait()
        record = types.SimpleNamespace(
            status="running",
            result=None,
            error=None,
            done_event=asyncio.Event(),
            progress_queue=asyncio.Queue(),
        )
        store = Mock()
        store.get.return_value = record

        def fail(*args):
            record.status = "failed"
            record.error = args[1]

        store.mark_failed.side_effect = fail
        with pytest.raises(asyncio.CancelledError):
            await process_queue_item(
                "job",
                {},
                types.SimpleNamespace(
                    job_queue=queue, pending_lock=asyncio.Lock(), pending_ids=["job"]
                ),
                store,
                AsyncMock(side_effect=asyncio.CancelledError),
                AsyncMock(),
            )
        assert (
            record.status == "failed"
            and record.done_event.is_set()
            and queue._unfinished_tasks == 0
        )

    asyncio.run(scenario())


def test_cancelled_worker_drains_gpu_call_before_releasing_claim(durable):
    from acestep.api import worker_runtime
    from acestep.api.gpu import run_gpu

    store, q = durable
    state = types.SimpleNamespace(
        job_queue=q, executor=ThreadPoolExecutor(max_workers=1)
    )
    started = threading.Event()
    finished = threading.Event()

    def inference():
        started.set()
        time.sleep(0.04)
        finished.set()
        return {}

    async def run(identifier, req):
        store.mark_running(identifier)
        result = await run_gpu(state, inference)
        store.mark_succeeded(identifier, result)

    async def scenario():
        q.admit({}, job_id="job")
        workers, cleanup = worker_runtime.start_worker_tasks(
            app_state=state,
            store=store,
            worker_count=1,
            run_one_job=run,
            cleanup_job_temp_files=AsyncMock(),
            cleanup_interval_seconds=100,
        )
        await asyncio.to_thread(started.wait)
        await worker_runtime.stop_worker_tasks(
            workers=workers, cleanup_task=cleanup, executor=state.executor
        )
        assert (
            finished.is_set()
            and store.get("job").status == "succeeded"
            and store.client.hlen(q.keys[3]) == 0
        )
        await worker_runtime.stop_durable_runtime(state)

    asyncio.run(scenario())


def test_invalid_record_json_cannot_pop_pending_job(durable):
    store, q = durable
    q.admit({}, job_id="job")
    q.acquire()
    store.client.hset(store.key("jobs"), "job", "invalid-json")
    with pytest.raises(redis.ResponseError):
        q.claim()
    assert q.qsize() == 1 and store.client.lindex(store.key("pending"), 0) == "job"


def test_actual_generation_runtime_applies_lora_before_result_and_restores_after(
    durable,
):
    from acestep.api.job_execution_runtime import run_one_job_runtime

    store, q = durable
    q.admit({}, job_id="job")
    q.acquire()
    q.claim()
    handler = Mock()
    handler.model = object()
    handler.lora_loaded = False
    handler._rawchunks_manual_lora = {}
    events = []
    handler.unload_lora.side_effect = lambda: events.append("unload") or "✅ ok"
    handler.load_lora.side_effect = lambda p: events.append("load:" + p) or "✅ ok"
    handler.set_lora_scale.side_effect = lambda s: events.append("scale") or "✅ ok"
    handler.set_use_lora.return_value = "✅ ok"
    handler._empty_cache = Mock()
    state = types.SimpleNamespace(
        job_store=store,
        executor=ThreadPoolExecutor(max_workers=1),
        handler=handler,
        stats_lock=asyncio.Lock(),
        recent_durations=[],
    )

    def result(*_):
        events.append("generate")
        return {"audio_paths": ["x"]}

    async def scenario():
        await run_one_job_runtime(
            app_state=state,
            store=store,
            job_id="job",
            req=types.SimpleNamespace(model=None, lora_path="/voice", lora_alpha=0.7),
            ensure_models_initialized_fn=AsyncMock(),
            select_generation_handler_fn=lambda **kw: (handler, "model"),
            get_model_name=lambda x: x,
            build_blocking_result_fn=result,
            update_progress_job_cache_fn=Mock(),
            update_terminal_job_cache_fn=Mock(),
            map_status=lambda x: x,
            result_key_prefix="",
            result_expire_seconds=1,
        )

    asyncio.run(scenario())
    state.executor.shutdown()
    assert (
        events == ["load:/voice", "scale", "generate", "unload"]
        and store.get("job").status == "succeeded"
    )


def test_reinitialize_uses_same_executor_as_generation(separation):
    f = separation
    path = OVERLAY / "acestep/api/http/reinitialize_route.py"
    spec = importlib.util.spec_from_file_location("tested_reinitialize", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    handler = Mock()
    handler.model = None
    handler.vae = None
    handler.text_encoder = None
    handler.last_init_params = {
        "project_root": "/project",
        "config_path": "model",
        "device": "cuda",
        "use_flash_attention": False,
        "compile_model": False,
        "offload_to_cpu": False,
        "offload_dit_to_cpu": False,
    }
    active = 0
    maximum = 0
    lock = threading.Lock()
    started = threading.Event()

    def call():
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        started.set()
        time.sleep(0.03)
        with lock:
            active -= 1

    def initialize(**kwargs):
        call()
        return "ok", True

    handler.initialize_service.side_effect = initialize
    f.app.state.handler = handler
    f.app.state.llm_handler = None
    module.register_reinitialize_route(
        f.app,
        lambda: None,
        lambda data, **kw: {"data": data, **kw},
        lambda *a: False,
        lambda: "/project",
    )
    from acestep.api.gpu import run_gpu

    with ThreadPoolExecutor(max_workers=2) as pool:
        inference = pool.submit(lambda: asyncio.run(run_gpu(f.app.state, call)))
        started.wait()
        control = pool.submit(lambda: f.client.post("/v1/reinitialize"))
        inference.result()
        assert control.result().status_code == 200
    assert maximum == 1


def test_manifest_preflight_against_pinned_immutable_image(tmp_path):
    """Run explicitly with the already-local image; never load model handlers."""
    if os.getenv("RAWCHUNKS_TEST_IMMUTABLE_WORKER_IMAGE") != "1":
        pytest.skip("immutable image preflight is opt-in after the base image is local")
    import subprocess
    import hashlib

    manifest = json.loads((BASE / "source.json").read_text())
    expected_digest = manifest["imageDigest"]
    image = (
        "us-east1-docker.pkg.dev/gen-lang-client-0035632562/compose/acestep-xl-15@"
        + expected_digest
    )
    script = 'import json,pathlib; root=pathlib.Path("/app/ACE-Step-1.5"); manifest=json.loads(pathlib.Path("/tmp/rawchunks-package/source.json").read_text()); print(json.dumps({p:(root/p).read_text() if (root/p).is_file() else None for p in manifest["files"]}))'
    capture = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--pull",
            "never",
            "--platform",
            "linux/amd64",
            "--entrypoint",
            "python3",
            "--mount",
            f"type=bind,src={BASE},dst=/tmp/rawchunks-package,readonly",
            image,
            "-c",
            script,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    sources = json.loads(capture.stdout)
    stage = tmp_path / "root"
    stage.mkdir()
    for relative, expected_hash in manifest["files"].items():
        content = sources[relative]
        if expected_hash is None:
            assert content is None
            continue
        assert hashlib.sha256(content.encode()).hexdigest() == expected_hash, relative
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    spec = importlib.util.spec_from_file_location("immutable_patch", BASE / "patch.py")
    patch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patch)
    assert patch.install(stage, OVERLAY, BASE / "source.json") == len(manifest["files"])
    assert patch.install(stage, OVERLAY, BASE / "source.json") == 0


def test_job_notifications_follow_durable_state(durable):
    store, q = durable
    q.admit({}, job_id="notice")
    with store.client.pubsub() as subscription:
        subscription.subscribe(store.key("events:notice"))
        subscription.get_message(timeout=1)
        store.mark_running("notice")
        event = subscription.get_message(timeout=1)
        assert event is not None and event["type"] == "message"
        assert store.get("notice").status == "running"
        store.mark_succeeded("notice", {"audio_paths": ["result.wav"]})
        event = subscription.get_message(timeout=1)
        assert event is not None and event["type"] == "message"
        assert store.get("notice").result["audio_paths"] == ["result.wav"]
        store.mark_succeeded("notice", {"audio_paths": ["replacement.wav"]})
        assert subscription.get_message(timeout=.05) is None
    assert store.get("notice").result["audio_paths"] == ["result.wav"]


def test_stale_executor_cannot_publish_completion(durable):
    from acestep.api.jobs.durable import LeaseLost
    store, q = durable
    q.admit({}, job_id="stale-notice")
    assert q.acquire()
    q.claim()
    with store.client.pubsub() as subscription:
        subscription.subscribe(store.key("events:stale-notice"))
        subscription.get_message(timeout=1)
        store.client.delete(q.keys[4])
        with pytest.raises(LeaseLost):
            store.mark_succeeded("stale-notice", {})
        assert subscription.get_message(timeout=.05) is None
        assert store.get("stale-notice").status != "succeeded"


def test_multi_executor_concurrency_and_selective_orphan_recovery(durable):
    from acestep.api.jobs.durable import DurableQueue
    from acestep.api.jobs.store import _JobStore
    base_store, _ = durable
    s1 = _JobStore(client=base_store.client, namespace="rawchunks:multi")
    s2 = _JobStore(client=base_store.client, namespace="rawchunks:multi")
    s3 = _JobStore(client=base_store.client, namespace="rawchunks:multi")
    q1 = DurableQueue(s1, maxsize=10, max_executors=2)
    q2 = DurableQueue(s2, maxsize=10, max_executors=2)
    q3 = DurableQueue(s3, maxsize=10, max_executors=2)
    assert q1.acquire()
    assert q2.acquire()
    assert not q3.acquire()
    q1.admit({"prompt": "one"}, job_id="job-1")
    q1.admit({"prompt": "two"}, job_id="job-2")
    c1 = q1.claim()
    c2 = q2.claim()
    assert c1 is not None and c1[0] == "job-1"
    assert c2 is not None and c2[0] == "job-2"
    s1.mark_running("job-1")
    s2.mark_running("job-2")
    # Simulate worker 2 crashing (its lease expires), while worker 1 stays alive
    s2.client.delete(q2._owner_lease_key)
    q1.renew()
    # job-2 is recovered back to queued while job-1 stays running on worker 1
    assert s1.get("job-1").status == "running"
    assert s1.get("job-2").status == "queued"
    s1.mark_succeeded("job-1", {"ok": True})
    q1.ack("job-1")
    reclaimed = q1.claim()
    assert reclaimed is not None and reclaimed[0] == "job-2"
    s1.mark_succeeded("job-2", {"ok": True})
    q1.ack("job-2")
    assert s1.get_stats() == {"total": 2, "queued": 0, "running": 0, "succeeded": 2, "failed": 0}


def test_hot_lora_cache_reuses_static_slot_without_reloading():
    from types import SimpleNamespace
    from threading import RLock
    from acestep.api.gpu import lora_job_context

    events = []

    class FakeSlot:
        lock = RLock()
        def activate(self, path, *, strength=1.0, adapter_model=None):
            events.append(f"activate:{path}:{strength}")
            return "voice"
        def deactivate(self):
            events.append("deactivate")

    decoder = SimpleNamespace(_static_lora_slot=FakeSlot())
    handler = SimpleNamespace(model=SimpleNamespace(decoder=decoder), lora_loaded=False, use_lora=False)

    with lora_job_context(handler, SimpleNamespace(lora_path="/voice-a", lora_alpha=0.8)):
        assert handler.use_lora is True
    with lora_job_context(handler, SimpleNamespace(lora_path="/voice-a", lora_alpha=0.9)):
        assert handler.use_lora is True
    with lora_job_context(handler, SimpleNamespace(lora_path=None)):
        assert handler.use_lora is False
    assert events == [
        "activate:/voice-a:0.8", "deactivate",
        "activate:/voice-a:0.9", "deactivate",
        "deactivate",
    ]


def test_heartbeat_survives_transient_valkey_timeout():
    import asyncio
    import redis
    from acestep.api.jobs.durable import LeaseLost
    from acestep.api.worker_runtime import _heartbeat

    calls = 0
    fatal_called = []

    class FlakyQueue:
        lease_ms = 30000
        def renew(self):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise redis.exceptions.TimeoutError("transient socket read timeout")
            if calls == 2:
                return
            raise LeaseLost("stolen")
        def fatal_lease_loss(self):
            fatal_called.append(True)
            raise SystemExit(1)

    async def run():
        q = FlakyQueue()
        q.lease_ms = 300  # 0.1s heartbeat interval for fast unit test
        with pytest.raises(SystemExit):
            await _heartbeat(q)

    asyncio.run(run())
    assert calls == 3
    assert fatal_called == [True]


def _make_fake_torch():
    import contextlib
    from types import SimpleNamespace

    class FakeTensor:
        def __init__(self, shape, device="cuda:0", dtype="bf16", values=None):
            self.shape = shape
            self.device = device
            self.dtype = dtype
            self.values = values

        def __getitem__(self, item):
            return FakeTensor((1, item[1].stop, 64), self.device, self.dtype)

        def expand(self, *shape):
            return FakeTensor((shape[0], shape[1], 64), self.device, self.dtype)

        def to(self, device=None, dtype=None):
            return FakeTensor(self.shape, device or self.device, dtype or self.dtype, self.values)

        def contiguous(self):
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.bool = "bool"
    fake_torch.long = "long"
    fake_torch.bfloat16 = "bf16"
    fake_torch.cuda = SimpleNamespace(is_available=lambda: True, synchronize=lambda: None)
    fake_torch.inference_mode = contextlib.nullcontext
    fake_torch.zeros = lambda shape, device=None, dtype=None: FakeTensor(shape, device, dtype)
    fake_torch.ones = lambda shape, device=None, dtype=None: FakeTensor(shape, device, dtype)
    fake_torch.full = lambda shape, fill, device=None, dtype=None: FakeTensor(shape, device, dtype, values=fill)
    fake_torch.arange = lambda n, device=None, dtype=None: FakeTensor((n,), device, dtype, values=list(range(n)))
    fake_torch.tensor = lambda *a, **k: (_ for _ in ()).throw(AssertionError("Synthetic timesteps tensor should not be built"))
    return fake_torch, FakeTensor


def test_warmup_uses_exact_real_inference_dtypes_and_arange_order_mask(monkeypatch):
    from types import SimpleNamespace

    fake_torch, FakeTensor = _make_fake_torch()
    downloader = types.ModuleType("acestep.model_downloader")
    downloader.get_checkpoints_dir = lambda: Path("/tmp")
    monkeypatch.setitem(sys.modules, "acestep.model_downloader", downloader)
    gpu_cfg = types.ModuleType("acestep.gpu_config")
    gpu_cfg.VRAM_AUTO_OFFLOAD_THRESHOLD_GB = 16
    gpu_cfg.get_gpu_config = lambda: SimpleNamespace(gpu_memory_gb=24)
    gpu_cfg.resolve_lm_backend = lambda *_: "pt"
    gpu_cfg.set_global_gpu_config = lambda _: None
    monkeypatch.setitem(sys.modules, "acestep.gpu_config", gpu_cfg)
    llm_init = types.ModuleType("acestep.api.startup_llm_init")
    llm_init.initialize_llm_at_startup = Mock()
    monkeypatch.setitem(sys.modules, "acestep.api.startup_llm_init", llm_init)
    from acestep.api import kernels

    monkeypatch.setattr(kernels, "torch", fake_torch)

    captured = []
    class DummyModel:
        config = SimpleNamespace(text_hidden_dim=16, is_turbo=True)
        def parameters(self):
            return iter([FakeTensor((1,), "cuda:0", fake_torch.bfloat16)])
        def generate_audio(self, **kwargs):
            captured.append(kwargs)
            return {}

    slot = SimpleNamespace(
        model=DummyModel(),
        silence_latent=FakeTensor((1, 5000, 64), "cuda:0", fake_torch.bfloat16),
    )
    kernels.warmup_handler_pipeline(slot)
    expected_shapes = [
        (1, 4500, 128, 512, True),
        (2, 4500, 128, 512, True),
        (1, 1500, 128, 512, True),
        (2, 1500, 128, 512, True),
        (1, 1500, 64, 32, False),
        (2, 1500, 64, 32, False),
        (1, 250, 64, 32, False),
        (2, 250, 64, 32, False),
    ]
    assert len(captured) == 8
    actual_shapes = [
        (
            call["src_latents"].shape[0],
            call["src_latents"].shape[1],
            call["text_hidden_states"].shape[1],
            call["lyric_hidden_states"].shape[1],
            call["precomputed_lm_hints_25Hz"] is not None,
        )
        for call in captured
    ]
    assert actual_shapes == expected_shapes
    for call in captured:
        assert call["text_attention_mask"].dtype is fake_torch.bool
        assert call["lyric_attention_mask"].dtype is fake_torch.bool
        assert "attention_mask" not in call
        assert call["dcw_enabled"] is True
        assert call["diffusion_guidance_scale"] == 1.0
        bsz = call["src_latents"].shape[0]
        assert call["refer_audio_order_mask"].dtype is fake_torch.long
        assert call["refer_audio_order_mask"].values == list(range(bsz))


def test_do_model_initialization_clears_nanovllm_default_device_mode(monkeypatch, tmp_path):
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    downloader = types.ModuleType("acestep.model_downloader")
    downloader.get_checkpoints_dir = lambda: tmp_path
    monkeypatch.setitem(sys.modules, "acestep.model_downloader", downloader)
    gpu_cfg = types.ModuleType("acestep.gpu_config")
    gpu_cfg.VRAM_AUTO_OFFLOAD_THRESHOLD_GB = 16
    gpu_cfg.get_gpu_config = lambda: SimpleNamespace(gpu_memory_gb=40)
    gpu_cfg.resolve_lm_backend = lambda *_: "pt"
    gpu_cfg.set_global_gpu_config = lambda _: None
    monkeypatch.setitem(sys.modules, "acestep.gpu_config", gpu_cfg)
    llm_init = types.ModuleType("acestep.api.startup_llm_init")
    llm_init.initialize_llm_at_startup = Mock()
    monkeypatch.setitem(sys.modules, "acestep.api.startup_llm_init", llm_init)
    from acestep.api import startup_model_init

    reset_calls = []

    def fake_llm_init(**kwargs):
        torch.set_default_device("cpu")

    orig_set_default_device = torch.set_default_device

    def spy_set_default_device(dev):
        reset_calls.append(dev)
        return orig_set_default_device(dev)

    monkeypatch.setattr(torch, "set_default_device", spy_set_default_device)
    monkeypatch.setattr(startup_model_init, "initialize_llm_at_startup", fake_llm_init)
    monkeypatch.setattr(startup_model_init, "get_checkpoints_dir", lambda: tmp_path)
    monkeypatch.setenv("ACESTEP_CONFIG_PATH", "")
    monkeypatch.setenv("ACESTEP_INIT_DEMUCS", "false")

    app = SimpleNamespace(state=SimpleNamespace(gpu_config=SimpleNamespace(gpu_memory_gb=40.0)))
    try:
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
            ensure_model_downloaded=lambda m, d: d,
            env_bool=lambda k, default=False: default,
        )
        assert reset_calls[0] == "cpu" and reset_calls[-1] is None
    finally:
        orig_set_default_device(None)


def test_http_execution_decouples_executor_workers_and_disables_on_demand_load(monkeypatch, tmp_path):
    from acestep.api import job_model_selection, lifespan_runtime

    monkeypatch.setenv("ACESTEP_API_WORKERS", "1")
    monkeypatch.setenv("ACESTEP_QUEUE_WORKERS", "1")
    monkeypatch.delenv("ACESTEP_HTTP_EXECUTION", raising=False)
    monkeypatch.delenv("ACESTEP_HTTP_WORKERS", raising=False)
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.setenv("ACESTEP_ON_DEMAND_MODEL_LOAD", "true")
    monkeypatch.setenv("ACESTEP_COMPILE_CACHE_GCS", "")

    async def _build():
        app = FastAPI()
        return app, lifespan_runtime.initialize_lifespan_runtime(
            app=app,
            store=Mock(),
            queue_maxsize=10,
            avg_window=4,
            initial_avg_job_seconds=1.0,
            get_project_root=lambda: str(tmp_path),
            initialize_training_state_fn=lambda _: None,
            ace_handler_cls=Mock,
            llm_handler_cls=Mock,
        )

    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.delenv("ACESTEP_CHECKPOINTS_DIR", raising=False)
    monkeypatch.delenv("CHECKPOINTS_DIR", raising=False)
    app_q, rt_q = asyncio.run(_build())
    try:
        assert app_q.state.executor_workers == 1
        assert rt_q.executor._max_workers == 1
        assert job_model_selection._on_demand_load_enabled() is True
        assert os.path.basename(os.environ["TORCHINDUCTOR_CACHE_DIR"]) == "inductor"
        assert os.path.basename(os.environ["TRITON_CACHE_DIR"]) == "triton"
    finally:
        rt_q.executor.shutdown()

    monkeypatch.setenv("ACESTEP_HTTP_EXECUTION", "true")
    app_http, rt_http = asyncio.run(_build())
    try:
        assert app_http.state.executor_workers == 8
        assert rt_http.executor._max_workers == 8
        assert app_http.state.gen_lane_limit == 4
        assert app_http.state.utility_lane_limit == 4
        assert job_model_selection._on_demand_load_enabled() is False
    finally:
        rt_http.executor.shutdown()

    monkeypatch.setenv("ACESTEP_HTTP_WORKERS", "6")
    app_http6, rt_http6 = asyncio.run(_build())
    try:
        assert app_http6.state.executor_workers == 6
        assert rt_http6.executor._max_workers == 6
    finally:
        rt_http6.executor.shutdown()

    monkeypatch.delenv("ACESTEP_HTTP_EXECUTION", raising=False)
    monkeypatch.delenv("ACESTEP_HTTP_WORKERS", raising=False)
    monkeypatch.setenv("K_SERVICE", "acestep")
    app_cr, rt_cr = asyncio.run(_build())
    try:
        assert app_cr.state.executor_workers == 8
        assert app_cr.state.gen_lane_limit == 4
        assert app_cr.state.utility_lane_limit == 4
        assert job_model_selection._on_demand_load_enabled() is False
    finally:
        rt_cr.executor.shutdown()

    monkeypatch.setenv("ACESTEP_API_WORKERS", "2")
    with pytest.raises(RuntimeError, match="One GPU executor is required"):
        asyncio.run(_build())


def test_gpu_ensure_all_handlers_threadsafe_serializes_shared_components_and_allows_parallel_slots():
    from acestep.api import gpu

    counters = {"llm": 0, "tok": 0, "vae": 0, "dit": 0}
    max_seen = {"llm": 0, "tok": 0, "vae": 0, "dit": 0}
    guard = threading.Lock()
    dit_barrier = threading.Barrier(2, timeout=2.0)

    def _track(kind: str, delay: float = 0.03, wait_barrier: bool = False):
        with guard:
            counters[kind] += 1
            if counters[kind] > max_seen[kind]:
                max_seen[kind] = counters[kind]
        try:
            if wait_barrier:
                dit_barrier.wait()
            else:
                time.sleep(delay)
        finally:
            with guard:
                counters[kind] -= 1

    class FakeLLM:
        def __init__(self):
            self.cache_clears = 0

        def generate_with_stop_condition(self):
            _track("llm")

        def understand_audio_from_codes(self):
            _track("llm")

        def create_sample_from_query(self):
            _track("llm")

        def format_sample_from_input(self):
            _track("llm")

        def _clear_accelerator_cache(self):
            self.cache_clears += 1

    class FakeHandler:
        def infer_text_embeddings(self):
            _track("tok")

        def infer_lyric_embeddings(self):
            _track("tok")

        def infer_refer_latent(self):
            _track("vae")

        def tiled_encode(self):
            _track("vae")

        def tiled_decode(self):
            _track("vae")

        def convert_src_audio_to_codes(self):
            _track("vae")

        def _execute_service_generate_diffusion(self):
            _track("dit", wait_barrier=True)

    state = types.SimpleNamespace(
        llm_handler=FakeLLM(),
        handler=FakeHandler(),
        handler2=FakeHandler(),
        handler3=FakeHandler(),
    )
    gpu.ensure_all_handlers_threadsafe(state)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(state.llm_handler.generate_with_stop_condition),
            pool.submit(state.llm_handler.understand_audio_from_codes),
            pool.submit(state.llm_handler.create_sample_from_query),
            pool.submit(state.llm_handler.format_sample_from_input),
            pool.submit(state.handler.infer_text_embeddings),
            pool.submit(state.handler2.infer_lyric_embeddings),
            pool.submit(state.handler.infer_refer_latent),
            pool.submit(state.handler2.tiled_decode),
            pool.submit(state.handler3.convert_src_audio_to_codes),
        ]
        for f in futs:
            f.result()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(state.handler._execute_service_generate_diffusion)
        f2 = pool.submit(state.handler2._execute_service_generate_diffusion)
        f1.result()
        f2.result()

    assert max_seen["llm"] == 1
    assert max_seen["tok"] == 1
    assert max_seen["vae"] == 1
    assert max_seen["dit"] == 2

    prev_shared = gpu._shared_active
    try:
        gpu._shared_active = 2
        state.llm_handler._clear_accelerator_cache()
        assert state.llm_handler.cache_clears == 0
        gpu._shared_active = 0
        state.llm_handler._clear_accelerator_cache()
        assert state.llm_handler.cache_clears == 1
    finally:
        gpu._shared_active = prev_shared


def test_valkey_startup_ping_retries_transient_errors_with_backoff(monkeypatch):
    from acestep.api.jobs import store as store_mod

    monkeypatch.setenv("ACESTEP_VALKEY_CONNECT_ATTEMPTS", "4")
    monkeypatch.setenv("ACESTEP_VALKEY_CONNECT_BASE_DELAY", "0.01")
    monkeypatch.setenv("ACESTEP_VALKEY_CONNECT_MAX_DELAY", "0.03")

    sleeps = []
    monkeypatch.setattr(store_mod.time, "sleep", lambda sec: sleeps.append(sec))

    attempts = {"n": 0}
    client = Mock()

    def flaky_ping():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise redis.exceptions.TimeoutError("transient timeout")
        return True

    client.ping.side_effect = flaky_ping

    js = store_mod._JobStore(client=client, namespace="test-retry")
    assert js.namespace == "test-retry"
    assert attempts["n"] == 3
    assert sleeps == [0.01, 0.02]

    always_down = Mock()
    always_down.ping.side_effect = redis.exceptions.ConnectionError("refused")
    sleeps.clear()
    with pytest.raises(redis.exceptions.ConnectionError, match="refused"):
        store_mod._JobStore(client=always_down, namespace="test-fail")
    assert always_down.ping.call_count == 4
    assert sleeps == [0.01, 0.02, 0.03]

    for auth_exc in (
        redis.exceptions.AuthenticationError("bad password"),
        redis.exceptions.AuthorizationError("acl denied"),
    ):
        bad_auth = Mock()
        bad_auth.ping.side_effect = auth_exc
        sleeps.clear()
        with pytest.raises(type(auth_exc)):
            store_mod._JobStore(client=bad_auth, namespace="test-auth-fail")
        assert bad_auth.ping.call_count == 1
        assert sleeps == []


def test_gcs_object_filter_excludes_gguf_cache_and_unrequested_legacy_turbo(monkeypatch):
    from acestep.api.gcs import _should_skip_gcs_object

    monkeypatch.setenv("ACESTEP_CONFIG_PATH", "acestep-v15-xl-turbo")
    monkeypatch.setenv("ACESTEP_CONFIG_PATH2", "acestep-v15-xl-sft")
    monkeypatch.setenv("ACESTEP_CONFIG_PATH3", "acestep-v15-xl-base")

    assert _should_skip_gcs_object("scragvae/scragvae-BF16.gguf", {"scragvae"}) is True
    assert _should_skip_gcs_object("scragvae/diffusion_pytorch_model.safetensors", {"scragvae"}) is False
    assert _should_skip_gcs_object("scragvae/.cache/huggingface/meta", {"scragvae"}) is True
    assert _should_skip_gcs_object("acestep-v15-turbo/model.safetensors", {"acestep-v15-xl-turbo"}) is True
    assert _should_skip_gcs_object("acestep-v15-turbo/model.safetensors", {"acestep-v15-turbo"}) is False
    assert _should_skip_gcs_object(
        "modules/transformers_modules/acestep_hyphen_v15_hyphen_turbo/modeling.py",
        {"modules"},
    ) is True

    monkeypatch.setenv("ACESTEP_CONFIG_PATH", "acestep-v15-turbo")
    assert _should_skip_gcs_object(
        "modules/transformers_modules/acestep_hyphen_v15_hyphen_turbo/modeling.py",
        {"modules"},
    ) is False


def test_megacache_save_and_load_roundtrip(monkeypatch, tmp_path):
    from acestep.api.cache import load_megacache_artifacts, save_megacache_artifacts

    loaded_blobs = []

    def fake_load(blob):
        loaded_blobs.append(blob)
        return {"entries": 3}

    fake_torch = types.ModuleType("torch")
    fake_torch.compiler = types.SimpleNamespace(
        save_cache_artifacts=lambda: (b"MEGACACHE-BYTES-V1", {"entries": 3}),
        load_cache_artifacts=fake_load,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert load_megacache_artifacts(str(tmp_path)) is False
    assert save_megacache_artifacts(str(tmp_path)) is True
    assert (tmp_path / "megacache.bin").read_bytes() == b"MEGACACHE-BYTES-V1"
    assert load_megacache_artifacts(str(tmp_path)) is True
    assert loaded_blobs == [b"MEGACACHE-BYTES-V1"]

    fake_torch.compiler = types.SimpleNamespace(
        save_cache_artifacts=lambda: (b"MEGACACHE-BYTES-V1", {"entries": 3}),
        load_cache_artifacts=lambda blob: None,
    )
    assert load_megacache_artifacts(str(tmp_path)) is False


def test_startup_shares_slot1_vae_and_text_encoder_and_pipelines_gcs_prefetch(startup, monkeypatch, tmp_path):
    from acestep.api import gcs

    events = []
    shared_vae = object()
    shared_encoder = object()
    shared_tokenizer = object()

    class SlotHandler:
        def __init__(self, idx):
            self.idx = idx
            self.calls = []
            self.vae = None
            self.text_encoder = None
            self.text_tokenizer = None
            self.model = None

        def initialize_service(self, **kwargs):
            self.calls.append(kwargs)
            events.append(("init", self.idx, kwargs.get("config_path")))
            if self.idx == 0:
                self.vae = shared_vae
                self.text_encoder = shared_encoder
                self.text_tokenizer = shared_tokenizer
            else:
                self.vae = kwargs.get("shared_vae")
                self.text_encoder = kwargs.get("shared_text_encoder")
                self.text_tokenizer = kwargs.get("shared_text_tokenizer")
            return ("ok", True)

    slots = [SlotHandler(0), SlotHandler(1), SlotHandler(2)]
    startup.kwargs["handler"], startup.kwargs["handler2"], startup.kwargs["handler3"] = slots

    staged_exclusions: list[tuple[str, ...]] = []

    def fake_stage(bucket, prefixes, dest_root, *, exclude_prefixes=()):
        events.append(("stage", tuple(prefixes)))
        staged_exclusions.append(tuple(exclude_prefixes))
        for p in prefixes:
            (Path(dest_root) / p).mkdir(parents=True, exist_ok=True)

    def fake_evict(model_dir):
        events.append(("evict", Path(model_dir).name))

    adapters = types.ModuleType("acestep.api.adapters")
    adapters.checkpoint_fingerprint = lambda path: f"fp:{Path(path).name}"
    monkeypatch.setitem(sys.modules, "acestep.api.adapters", adapters)
    monkeypatch.setattr(gcs, "stage_gcs_prefixes", fake_stage)
    monkeypatch.setattr(gcs, "evict_staged_weights", fake_evict)
    monkeypatch.setenv("ACESTEP_GCS_BUCKET", "rawchunks-test-bucket")
    monkeypatch.setenv("ACESTEP_INIT_DEMUCS", "false")
    monkeypatch.setenv("ACESTEP_INIT_ROFORMER", "false")

    startup.module.do_model_initialization(**startup.kwargs)

    first_stage = events[0]
    assert first_stage[0] == "stage"
    assert ("voice/duality-kara2/",) == staged_exclusions[0]
    assert "msst/6stem/latest" in first_stage[1]
    assert "msst/drum_kit/latest" in first_stage[1]
    assert "demucs" not in first_stage[1]
    assert "roformer" not in first_stage[1]
    assert "acestep-v15-xl-turbo" in first_stage[1]

    assert "shared_vae" not in slots[0].calls[0]
    for sec in (slots[1], slots[2]):
        assert sec.calls[0]["shared_vae"] is shared_vae
        assert sec.calls[0]["shared_text_encoder"] is shared_encoder
        assert sec.calls[0]["shared_text_tokenizer"] is shared_tokenizer

    idx_evict_1 = events.index(("evict", "acestep-v15-xl-turbo"))
    idx_stage_2 = events.index(("stage", ("acestep-v15-xl-sft",)))
    idx_evict_2 = events.index(("evict", "acestep-v15-xl-sft"))
    idx_stage_3 = events.index(("stage", ("acestep-v15-xl-base",)))
    assert idx_evict_1 < idx_stage_2
    assert idx_evict_2 < idx_stage_3


def test_init_service_downloads_and_orchestrator_skip_legacy_turbo_and_redundant_loads(monkeypatch, tmp_path):
    fake_loguru = types.ModuleType("loguru")
    fake_loguru.logger = types.SimpleNamespace(
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        exception=lambda *a, **k: None,
        debug=lambda *a, **k: None,
    )
    monkeypatch.setitem(sys.modules, "loguru", fake_loguru)

    fake_torch = types.ModuleType("torch")
    fake_torch.dtype = object
    fake_torch.float32 = "fp32"
    fake_torch.float16 = "fp16"
    fake_torch.bfloat16 = "bf16"
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_gpu_cfg = types.ModuleType("acestep.gpu_config")
    fake_gpu_cfg.is_rocm_available = lambda: False
    fake_gpu_cfg.cuda_supports_bfloat16 = lambda: True
    monkeypatch.setitem(sys.modules, "acestep.gpu_config", fake_gpu_cfg)

    ensure_main = Mock(return_value=(True, "downloaded"))
    ensure_dit = Mock(return_value=(True, "downloaded"))
    ensure_vae = Mock(return_value=(True, "downloaded"))
    downloader = types.ModuleType("acestep.model_downloader")
    downloader.DEFAULT_VAE_VARIANT = "official"
    downloader.check_main_model_exists = lambda root: False
    downloader.check_model_exists = lambda name, root: name in ("acestep-v15-xl-turbo", "acestep-v15-xl-sft", "Qwen3-Embedding-0.6B")
    downloader.check_vae_exists = lambda variant, root: variant == "scragvae"
    downloader.ensure_main_model = ensure_main
    downloader.ensure_dit_model = ensure_dit
    downloader.ensure_vae_model = ensure_vae
    downloader.get_checkpoints_dir = lambda: tmp_path
    downloader.resolve_vae_path = lambda root, variant: Path(root) / str(variant)
    downloader._check_code_mismatch = lambda cfg, root: []
    downloader._sync_model_code_files = lambda cfg, root: None
    monkeypatch.setitem(sys.modules, "acestep.model_downloader", downloader)

    for pkg_name, pkg_path in [
        ("acestep.core", OVERLAY / "acestep/core"),
        ("acestep.core.generation", OVERLAY / "acestep/core/generation"),
        ("acestep.core.generation.handler", OVERLAY / "acestep/core/generation/handler"),
    ]:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_path)]
        monkeypatch.setitem(sys.modules, pkg_name, pkg)

    from acestep.core.generation.handler.init_service_downloads import InitServiceDownloadsMixin
    from acestep.core.generation.handler.init_service_orchestrator import InitServiceOrchestratorMixin

    class TestHandler(InitServiceOrchestratorMixin, InitServiceDownloadsMixin):
        def __init__(self):
            self.load_vae_calls = 0
            self.load_text_calls = 0
            self.config = types.SimpleNamespace(_attn_implementation="flash_attention_2")

        def _resolve_initialize_device(self, device):
            return "cuda"

        def _configure_initialize_runtime(self, *, device, compile_model, quantization):
            return compile_model, quantization, False

        def _validate_quantization_setup(self, *, quantization, compile_model):
            return None

        def _load_main_model_from_checkpoint(self, **kwargs):
            self.model = object()
            return "flash_attention_2"

        def _load_vae_model(self, **kwargs):
            self.load_vae_calls += 1
            self.vae = object()
            return str(tmp_path / "scragvae")

        def _load_text_encoder_and_tokenizer(self, **kwargs):
            self.load_text_calls += 1
            self.text_encoder = object()
            self.text_tokenizer = object()
            return str(tmp_path / "Qwen3-Embedding-0.6B")

        def _initialize_mlx_backends(self, **kwargs):
            return "disabled", "disabled"

        def _build_initialize_status_message(self, **kwargs):
            return "initialized"

    h1 = TestHandler()
    msg, ok = h1.initialize_service(str(tmp_path), "acestep-v15-xl-turbo", vae_checkpoint="scragvae")
    assert ok and msg == "initialized"
    ensure_main.assert_not_called()
    assert h1.load_vae_calls == 1
    assert h1.load_text_calls == 1

    h2 = TestHandler()
    msg2, ok2 = h2.initialize_service(
        str(tmp_path),
        "acestep-v15-xl-sft",
        vae_checkpoint="scragvae",
        shared_vae=h1.vae,
        shared_text_encoder=h1.text_encoder,
        shared_text_tokenizer=h1.text_tokenizer,
    )
    assert ok2 and msg2 == "initialized"
    ensure_main.assert_not_called()
    assert h2.load_vae_calls == 0
    assert h2.load_text_calls == 0
    assert h2.vae is h1.vae
    assert h2.text_encoder is h1.text_encoder
    assert h2.text_tokenizer is h1.text_tokenizer


def test_roformer_gpu_resident_singleton_fp16_and_htdemucs_local_cache(monkeypatch, tmp_path):
    empty_cache = Mock()
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        empty_cache=empty_cache,
    )
    hub_dir = tmp_path / "torch_hub_home"
    fake_torch.hub = types.SimpleNamespace(get_dir=lambda: str(hub_dir))
    fake_demucs = types.ModuleType("demucs")
    fake_demucs_api = types.ModuleType("demucs.api")
    fake_demucs_api.Separator = Mock(return_value=Mock())
    fake_demucs.api = fake_demucs_api

    sep_inits = []
    load_calls = []
    clear_gpu_calls = []

    class FakeModelInstance:
        def __init__(self, output_dir, output_single_stem):
            self.output_dir = output_dir
            self.output_single_stem = output_single_stem

        def clear_gpu_cache(self):
            clear_gpu_calls.append(True)

    class FakeSeparator:
        def __init__(self, **kwargs):
            sep_inits.append(kwargs)
            self.output_dir = kwargs["output_dir"]
            self.output_single_stem = kwargs["output_single_stem"]
            self.model_instance = None

        def load_model(self, model_filename):
            load_calls.append(model_filename)
            self.model_instance = FakeModelInstance(self.output_dir, self.output_single_stem)

        def separate(self, src):
            stem = self.output_single_stem or "Vocals"
            out = Path(self.output_dir) / f"track_({stem}).wav"
            out.write_bytes(b"wav")
            return [str(out)]

    audio_sep_pkg = types.ModuleType("audio_separator")
    audio_sep_mod = types.ModuleType("audio_separator.separator")
    audio_sep_mod.Separator = FakeSeparator
    audio_sep_pkg.separator = audio_sep_mod

    class FakeArray:
        def clip(self, lo, hi):
            return self

    fake_ta = types.ModuleType("torchaudio")

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "demucs", fake_demucs)
    monkeypatch.setitem(sys.modules, "demucs.api", fake_demucs_api)
    monkeypatch.setitem(sys.modules, "audio_separator", audio_sep_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", audio_sep_mod)
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)
    monkeypatch.delitem(sys.modules, "acestep.api.http.separate", raising=False)

    from acestep import audio_utils
    from acestep.api import gpu
    from acestep.api.http import separate

    monkeypatch.setattr(audio_utils, "read_audio_array", lambda path, **kw: (FakeArray(), 48000))
    def _fake_write_audio(out_path, data, sample_rate=48000, audio_format="wav", **kw):
        target = Path(out_path).with_suffix(".wav")
        target.write_bytes(b"pcm")
        return target
    monkeypatch.setattr(audio_utils, "write_audio_array", _fake_write_audio)

    roformer_dir = tmp_path / "roformer"
    roformer_dir.mkdir()
    monkeypatch.setenv("ACESTEP_ROFORMER_DIR", str(roformer_dir))
    monkeypatch.setenv("ACESTEP_ROFORMER_FP16", "true")

    warm = separate.get_roformer_separator(model_dir=roformer_dir)
    src = tmp_path / "mix.wav"
    src.write_bytes(b"mix")
    r1 = separate._execute_bs_roformer(tmp_path, src, "job1", "vocals")
    r2 = separate._execute_bs_roformer(tmp_path, src, "job2", "instrumental")

    assert r1["status"] == "ready" and "vocals" in r1["stems"]
    assert r2["status"] == "ready" and "instrumental" in r2["stems"]
    assert separate._roformer_separator is warm
    assert warm.model_instance.output_single_stem == "Instrumental"
    assert len(sep_inits) == 1
    assert len(load_calls) == 1
    assert sep_inits[0]["use_native_fp16"] is True
    assert sep_inits[0]["use_autocast"] is False
    assert sep_inits[0]["mdxc_params"]["batch_size"] == 16
    empty_cache.assert_not_called()

    monkeypatch.setattr(gpu, "_shared_active", 2)
    separate._roformer_separator.model_instance.clear_gpu_cache()
    assert clear_gpu_calls == []
    monkeypatch.setattr(gpu, "_shared_active", 0)
    separate._roformer_separator.model_instance.clear_gpu_cache()
    assert clear_gpu_calls == [True]

    demucs_dir = tmp_path / "demucs_ckpt"
    demucs_dir.mkdir()
    (demucs_dir / "955717e8-8726e21a.th").write_bytes(b"weights")
    monkeypatch.setenv("ACESTEP_DEMUCS_DIR", str(demucs_dir))
    kind, target = separate._resolve_htdemucs_cache()
    assert kind == "torch_hub"
    assert target == hub_dir / "checkpoints" / "955717e8-8726e21a.th"
    assert target.exists()

    (demucs_dir / "htdemucs.yaml").write_text("models: ['955717e8']")
    separate._demucs_separator = None
    separate.get_separator()
    fake_demucs_api.Separator.assert_called_once_with(model="htdemucs", repo=demucs_dir, device="cuda")


def test_fx_trace_thread_safety_isolates_patcher_and_flag_across_threads():
    from acestep.api import kernels

    class DummyModule:
        def __call__(self, x):
            return ("orig_call", x)

    shared_globals = {"helper": lambda x: ("orig_global", x)}
    flag_state = {"tracing": False}

    class FakePatcher:
        def __init__(self):
            self.reverts = []

        def patch_method(self, cls, name, new_fn, deduplicate=True):
            setattr(new_fn, "__fx_already_patched", deduplicate)
            orig = getattr(cls, name)
            setattr(cls, name, new_fn)
            self.reverts.append(lambda: setattr(cls, name, orig))

        def patch(self, frame_dict, name, new_fn, deduplicate=True):
            setattr(new_fn, "__fx_already_patched", deduplicate)
            orig = frame_dict[name]
            frame_dict[name] = new_fn
            self.reverts.append(lambda: frame_dict.__setitem__(name, orig))

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            while self.reverts:
                self.reverts.pop()()

    trace_entered = threading.Event()
    allow_trace_exit = threading.Event()
    trace_results = []

    class FakeTracer:
        def trace(self, mod):
            flag_state["tracing"] = True
            try:
                with FakePatcher() as patcher:
                    patcher.patch_method(
                        DummyModule,
                        "__call__",
                        lambda self_m, x: ("traced_call", x),
                        deduplicate=False,
                    )
                    patcher.patch(
                        shared_globals,
                        "helper",
                        lambda x: ("traced_global", x),
                        deduplicate=False,
                    )
                    trace_results.append((
                        mod("in_trace"),
                        shared_globals["helper"]("in_trace"),
                        fake_st.is_fx_tracing(),
                        fake_st.is_fx_symbolic_tracing(),
                    ))
                    trace_entered.set()
                    assert allow_trace_exit.wait(timeout=3.0)
            finally:
                flag_state["tracing"] = False
            return "graph"

    fake_st = types.SimpleNamespace(
        Tracer=FakeTracer,
        _Patcher=FakePatcher,
        is_fx_tracing=lambda: flag_state["tracing"],
        is_fx_symbolic_tracing=lambda: flag_state["tracing"],
    )
    fake_fx = types.SimpleNamespace(is_fx_tracing=fake_st.is_fx_tracing)

    assert kernels.install_fx_trace_thread_safety(fake_st, fake_fx) is True
    assert kernels.install_fx_trace_thread_safety(fake_st, fake_fx) is True
    assert fake_fx.is_fx_tracing is fake_st.is_fx_tracing

    mod = DummyModule()
    tracer_thread = threading.Thread(target=lambda: FakeTracer().trace(mod))
    tracer_thread.start()
    assert trace_entered.wait(timeout=3.0)

    worker_results = []

    def _concurrent_worker(idx: int):
        worker_results.append((
            mod(idx),
            shared_globals["helper"](idx),
            fake_st.is_fx_tracing(),
            fake_st.is_fx_symbolic_tracing(),
            fake_fx.is_fx_tracing(),
        ))

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_concurrent_worker, i) for i in range(3)]
        for f in futs:
            f.result()

    allow_trace_exit.set()
    tracer_thread.join(timeout=3.0)

    assert trace_results == [(("traced_call", "in_trace"), ("traced_global", "in_trace"), True, True)]
    assert len(worker_results) == 3
    for idx, (call_res, glob_res, f1, f2, f3) in enumerate(sorted(worker_results, key=lambda r: r[0][1])):
        assert call_res == ("orig_call", idx)
        assert glob_res == ("orig_global", idx)
        assert (f1, f2, f3) == (False, False, False)
    assert mod("after") == ("orig_call", "after")
    assert shared_globals["helper"]("after") == ("orig_global", "after")


def test_non_turbo_warmup_uses_production_cfg_interval_zero_to_one(monkeypatch):
    from types import SimpleNamespace

    fake_torch, FakeTensor = _make_fake_torch()

    downloader = types.ModuleType("acestep.model_downloader")
    downloader.get_checkpoints_dir = lambda: Path("/tmp")
    monkeypatch.setitem(sys.modules, "acestep.model_downloader", downloader)
    gpu_cfg = types.ModuleType("acestep.gpu_config")
    gpu_cfg.VRAM_AUTO_OFFLOAD_THRESHOLD_GB = 16
    gpu_cfg.get_gpu_config = lambda: SimpleNamespace(gpu_memory_gb=95.0)
    gpu_cfg.set_global_gpu_config = lambda _: None
    monkeypatch.setitem(sys.modules, "acestep.gpu_config", gpu_cfg)
    llm_init = types.ModuleType("acestep.api.startup_llm_init")
    llm_init.initialize_llm_at_startup = Mock()
    monkeypatch.setitem(sys.modules, "acestep.api.startup_llm_init", llm_init)

    from acestep.api import kernels

    monkeypatch.setattr(kernels, "torch", fake_torch)
    captured = []
    lora_events = []

    class FakeSlot:
        slot_model = "acestep-v15-xl-sft"

        def warm_active(self):
            lora_events.append("warm")

        def deactivate(self):
            lora_events.append("deactivate")

    class DummySFTModel:
        config = SimpleNamespace(text_hidden_dim=16, is_turbo=False)
        decoder = SimpleNamespace(_static_lora_slot=FakeSlot())

        def parameters(self):
            return iter([FakeTensor((1,), "cuda:0", "bf16")])

        def generate_audio(self, **kwargs):
            captured.append(kwargs)
            return {}

    slot = SimpleNamespace(model=DummySFTModel(), silence_latent=FakeTensor((1, 5000, 64)))
    kernels.warmup_handler_pipeline(slot)

    assert len(captured) == 9
    assert lora_events == ["warm", "deactivate"]
    graph1_t_lens = [call["src_latents"].shape[1] for call in captured[:6]]
    graph2_t_lens = [call["src_latents"].shape[1] for call in captured[6:]]
    assert graph1_t_lens == [4500, 4500, 1500, 1500, 1500, 250]
    assert graph2_t_lens == [1500, 1500, 250]
    for call in captured:
        assert "timesteps" not in call
        assert call["cfg_interval_start"] == 0.0
        assert call["cfg_interval_end"] == 1.0
        assert call["diffusion_guidance_scale"] == 7.0
        assert call["dcw_enabled"] is False
        assert call["use_adg"] is False
        assert call["infer_steps"] == 2


def test_startup_model_init_installs_fx_safety_before_torch_compile_and_honors_deduplicate_false(monkeypatch):
    import importlib

    events = []
    flag_state = {"tracing": False}

    class FakePatcher:
        def __init__(self):
            self.reverts = []

        def patch_method(self, cls, name, new_fn, deduplicate=True):
            setattr(new_fn, "__fx_already_patched", deduplicate)
            orig = getattr(cls, name)
            setattr(cls, name, new_fn)
            self.reverts.append(lambda: setattr(cls, name, orig))

        def patch(self, frame_dict, name, new_fn, deduplicate=True):
            setattr(new_fn, "__fx_already_patched", deduplicate)
            orig = frame_dict[name]
            frame_dict[name] = new_fn
            self.reverts.append(lambda: frame_dict.__setitem__(name, orig))

    class FakeTracer:
        def trace(self, mod):
            return "graph"

    def _orig_is_fx_tracing():
        return flag_state["tracing"]

    def _orig_is_fx_symbolic_tracing():
        return flag_state["tracing"]

    fake_st = types.ModuleType("torch.fx._symbolic_trace")
    fake_st.Tracer = FakeTracer
    fake_st._Patcher = FakePatcher
    fake_st.is_fx_tracing = _orig_is_fx_tracing
    fake_st.is_fx_symbolic_tracing = _orig_is_fx_symbolic_tracing

    fake_fx = types.ModuleType("torch.fx")
    fake_fx._symbolic_trace = fake_st
    fake_fx.is_fx_tracing = _orig_is_fx_tracing

    fake_nn_f = types.ModuleType("torch.nn.functional")
    fake_nn = types.ModuleType("torch.nn")
    fake_nn.functional = fake_nn_f

    captured_flag_refs = []

    def fake_compile(*args, **kwargs):
        # Mirror torch._dynamo.eval_frame.py:902 capturing is_fx_symbolic_tracing at wrap time.
        captured_flag_refs.append(fake_st.is_fx_symbolic_tracing)
        events.append(("compile", fake_st.is_fx_symbolic_tracing is not _orig_is_fx_symbolic_tracing))
        return lambda fn: fn

    fake_torch = types.ModuleType("torch")
    fake_torch.nn = fake_nn
    fake_torch.fx = fake_fx
    fake_torch.compile = fake_compile
    fake_torch.Tensor = object

    downloader = types.ModuleType("acestep.model_downloader")
    downloader.get_checkpoints_dir = lambda: Path("/tmp")
    gpu_cfg = types.ModuleType("acestep.gpu_config")
    gpu_cfg.VRAM_AUTO_OFFLOAD_THRESHOLD_GB = 16
    gpu_cfg.get_gpu_config = lambda: types.SimpleNamespace(gpu_memory_gb=95.0)
    gpu_cfg.set_global_gpu_config = lambda _: None
    llm_init = types.ModuleType("acestep.api.startup_llm_init")
    llm_init.initialize_llm_at_startup = Mock()

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_nn_f)
    monkeypatch.setitem(sys.modules, "torch.fx", fake_fx)
    monkeypatch.setitem(sys.modules, "torch.fx._symbolic_trace", fake_st)
    monkeypatch.setitem(sys.modules, "acestep.model_downloader", downloader)
    monkeypatch.setitem(sys.modules, "acestep.gpu_config", gpu_cfg)
    monkeypatch.setitem(sys.modules, "acestep.api.startup_llm_init", llm_init)
    monkeypatch.delitem(sys.modules, "acestep.api.kernels", raising=False)
    monkeypatch.delitem(sys.modules, "acestep.api.startup_model_init", raising=False)

    importlib.import_module("acestep.api.startup_model_init")

    assert events == [("compile", True)]
    assert getattr(captured_flag_refs[0], "_rawchunks_locked", False) is True

    # Verify deduplicate=False still layers nested patches while deduplicate=True skips duplicates.
    class Target:
        def call(self, x):
            return ("orig", x)

    patcher = FakePatcher()
    patcher.patch_method(Target, "call", lambda self_t, x: ("first", x), deduplicate=True)
    patcher.patch_method(Target, "call", lambda self_t, x: ("skipped", x), deduplicate=True)
    assert Target().call(1) == ("first", 1)
    patcher.patch_method(Target, "call", lambda self_t, x: ("nested", x), deduplicate=False)
    assert Target().call(1) == ("nested", 1)


def test_http_execution_lease_default_180s_and_heartbeat_thread_reacquires_without_exit(durable, monkeypatch):
    import threading
    from acestep.api.jobs.durable import LeaseLost
    from acestep.api.worker_runtime import _heartbeat_thread_loop

    store, q = durable
    assert q.lease_ms == 180000

    monkeypatch.setenv("ACESTEP_HTTP_EXECUTION", "true")
    # fatal_lease_loss must NEVER call os._exit(1) when ACESTEP_HTTP_EXECUTION=true
    monkeypatch.setattr(os, "_exit", lambda code: (_ for _ in ()).throw(AssertionError(f"os._exit({code}) called")))
    q.fatal_lease_loss()

    events = []
    stop_event = threading.Event()

    class HttpFlakyQueue:
        lease_ms = 300

        def renew(self):
            events.append("renew")
            if len(events) == 1:
                raise LeaseLost("transient lease expiry during GPU spike")
            stop_event.set()

        def acquire(self):
            events.append("reacquire")
            return True

        def fatal_lease_loss(self):
            raise AssertionError("HTTP execution heartbeat must never call fatal_lease_loss")

    t = threading.Thread(
        target=_heartbeat_thread_loop,
        args=(HttpFlakyQueue(), stop_event),
        kwargs={"http_execution": True},
        daemon=True,
    )
    t.start()
    t.join(timeout=3.0)
    assert not t.is_alive()
    assert events == ["renew", "reacquire", "renew"]


def test_int16_wav_fastpath_bypasses_float32_roundtrip(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    from acestep import audio_utils

    # Direct int16 PCM16 WAV fast-path writes valid RIFF WAV without calling _to_channels_first_f32
    pcm = np.array([[0, 16384], [-16384, 32767], [1000, -1000]], dtype=np.int16)
    monkeypatch.setattr(
        audio_utils,
        "_to_channels_first_f32",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("_to_channels_first_f32 should be bypassed for int16 wav")),
    )
    out_wav = audio_utils.write_audio_array(tmp_path / "fast_pcm.wav", pcm, sample_rate=48000, audio_format="wav")
    decoded, sr = audio_utils.read_audio_array(out_wav, always_2d=True)
    assert sr == 48000
    assert decoded.shape == (3, 2)
    assert abs(float(decoded[0, 1]) - (16384.0 / 32768.0)) < 1e-4


def test_roformer_bf16_autocast_default_batch16(monkeypatch, tmp_path):
    # BF16-capable CUDA GPU defaults to use_autocast=True, use_native_fp16=False, batch_size=16, and bfloat16 autocast
    autocast_calls = []

    class DummyAutocast:
        def __init__(self, device_type, dtype=None):
            autocast_calls.append((device_type, dtype))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_torch.float16 = "fp16"
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        get_device_properties=lambda _dev: types.SimpleNamespace(major=12, minor=0),
    )
    fake_torch.amp = types.SimpleNamespace(autocast=DummyAutocast)

    sep_inits = []

    class FakeSeparator:
        def __init__(self, **kwargs):
            sep_inits.append(kwargs)
            self.output_dir = kwargs["output_dir"]
            self.output_single_stem = kwargs["output_single_stem"]
            self.model_instance = None

        def load_model(self, model_filename):
            self.model_instance = types.SimpleNamespace(
                output_dir=self.output_dir,
                output_single_stem=self.output_single_stem,
                is_native_fp16=False,
                model_run=None,
            )

    audio_sep_pkg = types.ModuleType("audio_separator")
    audio_sep_mod = types.ModuleType("audio_separator.separator")
    audio_sep_mod.Separator = FakeSeparator
    audio_sep_pkg.separator = audio_sep_mod

    fake_demucs = types.ModuleType("demucs")
    fake_demucs_api = types.ModuleType("demucs.api")
    fake_demucs_api.Separator = Mock(return_value=Mock())
    fake_demucs.api = fake_demucs_api

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "demucs", fake_demucs)
    monkeypatch.setitem(sys.modules, "demucs.api", fake_demucs_api)
    monkeypatch.setitem(sys.modules, "audio_separator", audio_sep_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", audio_sep_mod)
    monkeypatch.delitem(sys.modules, "acestep.api.http.separate", raising=False)
    monkeypatch.delenv("ACESTEP_ROFORMER_FP16", raising=False)
    monkeypatch.delenv("ACESTEP_ROFORMER_BATCH_SIZE", raising=False)

    from acestep.api.http import separate

    separate.get_roformer_separator(model_dir=tmp_path)
    assert sep_inits[0]["use_native_fp16"] is False
    assert sep_inits[0]["use_autocast"] is True
    assert sep_inits[0]["mdxc_params"]["batch_size"] == 16

    fake_batch = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))
    out = separate._run_roformer_batch(
        types.SimpleNamespace(is_native_fp16=False, is_torch_compiled=False),
        lambda b: ("ok", b),
        fake_batch,
    )
    assert out == ("ok", fake_batch)
    assert autocast_calls == [("cuda", "bf16")]


def test_release_task_defaults_vocal_language_unknown_and_accepts_instrumental():
    from acestep.api.http.release_task_models import GenerateMusicRequest
    from acestep.api.http.release_task_request_builder import build_generate_music_request

    class DictParser:
        def __init__(self, data):
            self._data = data

        def get(self, key, default=None):
            return self._data.get(key, default)

        def str(self, key, default=""):
            val = self._data.get(key)
            return default if val is None else str(val)

        def bool(self, key, default=False):
            val = self._data.get(key)
            return default if val is None else bool(val)

        def int(self, key, default=None):
            val = self._data.get(key)
            return default if val is None else int(val)

        def float(self, key, default=None):
            val = self._data.get(key)
            return default if val is None else float(val)

    req_auto = build_generate_music_request(
        DictParser({"prompt": "Italian ballad with guitar solo", "instrumental": False}),
        GenerateMusicRequest,
        "instruction",
        0.85,
        2.0,
        0.9,
    )
    assert req_auto.vocal_language == "unknown"
    assert req_auto.instrumental is False

    req_unset = build_generate_music_request(
        DictParser({"prompt": "Ambient pad"}),
        GenerateMusicRequest,
        "instruction",
        0.85,
        2.0,
        0.9,
    )
    assert req_unset.instrumental is None
    assert req_unset.vocal_language == "unknown"


def test_sample_mode_auto_language_and_explicit_instrumental_false():
    from acestep.api.llm_generation_inputs import prepare_llm_generation_inputs

    req = types.SimpleNamespace(
        lm_top_k=None,
        lm_top_p=None,
        thinking=True,
        sample_mode=True,
        sample_query="Make it dark blues ballad with guitar solo",
        use_format=False,
        use_cot_caption=False,
        use_cot_language=False,
        full_analysis_only=False,
        task_type="text2music",
        prompt="Blues. Make it dark blues ballad with guitar solo",
        lyrics="",
        instrumental=False,
        bpm=None,
        key_scale="",
        time_signature="",
        audio_duration=None,
        vocal_language="unknown",
        lm_temperature=0.85,
    )
    sample = Mock(
        return_value=types.SimpleNamespace(
            success=True,
            caption="Dark blues ballad",
            lyrics="[Verse 1]\nRain on the highway",
            bpm=92,
            keyscale="E minor",
            timesignature="4",
            duration=180,
            language="en",
        )
    )
    # Simulate upstream parse_description_hints wrongly detecting "it" -> Italian and " solo" -> instrumental=True
    prepared = prepare_llm_generation_inputs(
        app_state=types.SimpleNamespace(),
        llm_handler=None,
        req=req,
        selected_handler_device="cuda",
        parse_description_hints=lambda _: ("it", True),
        create_sample_fn=sample,
        format_sample_fn=Mock(),
        ensure_llm_ready_fn=Mock(),
    )
    assert sample.call_args.kwargs["vocal_language"] is None
    assert sample.call_args.kwargs["instrumental"] is False
    assert prepared.vocal_language == "en"
    assert prepared.caption == req.prompt
    assert prepared.lyrics == "[Verse 1]\nRain on the highway"


def test_inference_cot_language_reads_language_key_and_payload_surfaces_cot_caption(monkeypatch):
    from acestep.api.job_result_payload import build_generation_success_response

    fake_loguru = types.ModuleType("loguru")
    fake_loguru.logger = types.SimpleNamespace(debug=lambda *a, **k: None, info=lambda *a, **k: None, warning=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "loguru", fake_loguru)
    for mod_name in ("torch", "numpy", "acestep.audio_utils", "acestep.llm_inference", "acestep.gpu_config"):
        if mod_name not in sys.modules:
            monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
    sys.modules["torch"].Tensor = object
    au = sys.modules["acestep.audio_utils"]
    au.AudioSaver = object
    au.apply_fade = lambda *a, **k: None
    au.generate_uuid_from_params = lambda *a, **k: "uuid"
    au.normalize_audio = lambda *a, **k: None
    au.get_lora_weights_hash = lambda *a, **k: ""
    sys.modules["acestep.llm_inference"].LLMHandler = object
    sys.modules["acestep.gpu_config"].get_global_gpu_config = lambda: None
    c = sys.modules["acestep.constants"]
    c.DEFAULT_DIT_INSTRUCTION = "instruction"
    c.TASK_INSTRUCTIONS = {}
    c.BPM_MIN = 30
    c.BPM_MAX = 300
    c.DURATION_MAX = 600
    c.TASK_TYPES = ["text2music"]
    c.VALID_TIME_SIGNATURES = [2, 3, 4, 6]

    from acestep.inference import _update_metadata_from_lm
    from acestep.api.job_generation_setup import build_generation_setup

    bpm, key, ts, dur, lang, cap, lyr = _update_metadata_from_lm(
        metadata={"bpm": 108, "keyscale": "G major", "timesignature": "4", "duration": 90, "language": "es", "caption": "Warm Latin acoustic folk"},
        bpm=None,
        key_scale="",
        time_signature="",
        audio_duration=None,
        vocal_language="unknown",
        caption="",
        lyrics="[Verse 1]\nCanta la luna",
    )
    assert (bpm, key, ts, dur, lang, cap) == (108, "G major", "4", 90.0, "es", "Warm Latin acoustic folk")

    setup_req = types.SimpleNamespace(
        timesteps=None, dcw_enabled=None, task_type="text2music", instruction="instruction",
        reference_audio_path=None, src_audio_path=None, vocal_language="unknown",
        inference_steps=8, seed=-1, guidance_scale=1.0, use_adg=False,
        dcw_mode="double", dcw_scaler=0.02, dcw_high_scaler=0.06, dcw_wavelet="haar",
        cfg_interval_start=0.0, cfg_interval_end=1.0, shift=3.0, infer_method="ode",
        repainting_start=0.0, repainting_end=None, audio_cover_strength=1.0, cover_noise_strength=0.0,
        lm_temperature=0.85, lm_cfg_scale=2.0, lm_negative_prompt="NO USER INPUT",
        batch_size=2, allow_lm_batch=True, use_random_seed=True, audio_format="wav",
        constrained_decoding_debug=False,
    )
    setup = build_generation_setup(
        req=setup_req,
        caption="Warm Italian ballad",
        lyrics="[Verse 1]\nSotto il cielo",
        bpm=96,
        key_scale="D minor",
        time_signature="4",
        audio_duration=120,
        thinking=True,
        sample_mode=True,
        format_has_duration=False,
        use_cot_caption=False,
        use_cot_language=False,
        lm_top_k=0,
        lm_top_p=0.9,
        parse_timesteps=lambda _: None,
        is_instrumental=lambda _: False,
        default_dit_instruction="instruction",
        task_instructions={"text2music": "instruction"},
        vocal_language="it",
    )
    assert setup.params.vocal_language == "it"
    assert setup.params.use_cot_metas is False

    # Explicit req.instrumental overrides is_instrumental(lyrics) in both directions
    setup_req_vocal = types.SimpleNamespace(**{**vars(setup_req), "instrumental": False})
    setup_vocal = build_generation_setup(
        req=setup_req_vocal,
        caption="Vocal rock ballad",
        lyrics="",
        bpm=96,
        key_scale="D minor",
        time_signature="4",
        audio_duration=120,
        thinking=True,
        sample_mode=False,
        format_has_duration=False,
        use_cot_caption=False,
        use_cot_language=False,
        lm_top_k=0,
        lm_top_p=0.9,
        parse_timesteps=lambda _: None,
        is_instrumental=lambda lyr: not bool(lyr.strip()),
        default_dit_instruction="instruction",
        task_instructions={"text2music": "instruction"},
        vocal_language="en",
    )
    assert setup_vocal.params.instrumental is False

    setup_req_inst = types.SimpleNamespace(**{**vars(setup_req), "instrumental": True})
    setup_inst = build_generation_setup(
        req=setup_req_inst,
        caption="Ambient instrumental",
        lyrics="[Verse 1]\nLeftover text",
        bpm=96,
        key_scale="D minor",
        time_signature="4",
        audio_duration=120,
        thinking=True,
        sample_mode=False,
        format_has_duration=False,
        use_cot_caption=False,
        use_cot_language=False,
        lm_top_k=0,
        lm_top_p=0.9,
        parse_timesteps=lambda _: None,
        is_instrumental=lambda lyr: not bool(lyr.strip()),
        default_dit_instruction="instruction",
        task_instructions={"text2music": "instruction"},
        vocal_language="unknown",
    )
    assert setup_inst.params.instrumental is True

    payload = build_generation_success_response(
        result=types.SimpleNamespace(audios=[{"path": "/tmp/a.wav", "params": {"seed": 42}}], extra_outputs={"lm_metadata": {"caption": "Warm Latin acoustic folk"}}, status_message="ok"),
        params=types.SimpleNamespace(caption="", cot_caption="Warm Latin acoustic folk", lyrics="[Verse 1]\nCanta la luna", cot_lyrics="", cot_bpm=108, cot_duration=90, cot_keyscale="G major", cot_timesignature="4"),
        bpm=108,
        audio_duration=90,
        key_scale="G major",
        time_signature="4",
        original_prompt="",
        original_lyrics="[Verse 1]\nCanta la luna",
        inference_steps=8,
        path_to_audio_url=lambda p: p,
        build_generation_info=lambda **_: "info",
        lm_model_name="4B",
        dit_model_name="xl-turbo",
    )
    assert payload["prompt"] == "Warm Latin acoustic folk"


def test_llm_inference_runs_phase1_when_all_metas_pinned_but_cot_caption_or_language_requested():
    # Verify AST + runtime gate in overlay/acestep/llm_inference.py without needing GPU deps
    src = (OVERLAY / "acestep/llm_inference.py").read_text(encoding="utf-8")
    assert "if (not has_all_metas and use_cot_metas) or use_cot_caption or use_cot_language:" in src
    assert "metadata = {k: v for k, v in (user_metadata or {}).items() if v is not None}" in src

    # Verify job_blocking_generation forwards prepared_inputs.vocal_language to build_generation_setup
    blocking_src = (OVERLAY / "acestep/api/job_blocking_generation.py").read_text(encoding="utf-8")
    assert "vocal_language=prepared_inputs.vocal_language" in blocking_src

    # Verify api_server guards use_cot_metas override on not sample_mode
    api_src = (OVERLAY / "acestep/api_server.py").read_text(encoding="utf-8")
    assert 'if getattr(req, "use_cot_metas", None) is not None and not getattr(req, "sample_mode", False):' in api_src
