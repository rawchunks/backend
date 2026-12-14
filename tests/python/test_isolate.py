"""Regression tests for POST /isolate HTTP 404 resolution and HF_HUB_OFFLINE checkpoint loading."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib
import io
import json
from pathlib import Path
import sys
import types
from unittest.mock import Mock
import urllib.error
import urllib.parse

from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
import pytest

OVERLAY = Path(__file__).resolve().parents[2] / "worker" / "overlay"
if str(OVERLAY) not in sys.path:
    sys.path.insert(0, str(OVERLAY))


class _FakeValkey:
    def __init__(self) -> None:
        self.kv: dict[str, object] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.lists: dict[str, list[str]] = {}
        self.zsets: dict[str, dict[str, float]] = {}

    def get(self, key: str):
        return self.kv.get(key)

    def set(self, key: str, value, ex=None, px=None, nx=False):
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            if key in self.kv:
                del self.kv[key]
                removed += 1
            if key in self.hashes:
                del self.hashes[key]
                removed += 1
            if key in self.lists:
                del self.lists[key]
                removed += 1
            if key in self.zsets:
                del self.zsets[key]
                removed += 1
        return removed

    def exists(self, key: str) -> int:
        return int(key in self.kv or key in self.hashes or key in self.lists or key in self.zsets)

    def publish(self, channel: str, msg: str) -> int:
        return 1

    def hset(self, name: str, key: str, value: str) -> int:
        self.hashes.setdefault(name, {})[key] = value
        return 1

    def hget(self, name: str, key: str):
        return self.hashes.get(name, {}).get(key)

    def hgetall(self, name: str) -> dict[str, str]:
        return dict(self.hashes.get(name, {}))

    def hdel(self, name: str, *keys: str) -> int:
        h = self.hashes.get(name, {})
        removed = 0
        for key in keys:
            if key in h:
                del h[key]
                removed += 1
        return removed

    def rpush(self, name: str, *values: str) -> int:
        lst = self.lists.setdefault(name, [])
        lst.extend(values)
        return len(lst)

    def lpop(self, name: str):
        lst = self.lists.get(name)
        return lst.pop(0) if lst else None

    def llen(self, name: str) -> int:
        return len(self.lists.get(name, []))

    def lrem(self, name: str, count: int, value: str) -> int:
        lst = self.lists.get(name, [])
        before = len(lst)
        self.lists[name] = [item for item in lst if item != value]
        return before - len(self.lists[name])

    def lrange(self, name: str, start: int, end: int) -> list[str]:
        lst = self.lists.get(name, [])
        return lst[start:] if end == -1 else lst[start : end + 1]

    def ping(self) -> bool:
        return True

    def script_load(self, _script: str) -> str:
        return "fake-sha"

    def register_script(self, script: str):
        def _call(keys=(), args=()):
            if "LPOP" in script or "lpop" in script:
                item = self.lpop(keys[0])
                if not item:
                    return None
                return [item, self.hget(keys[1], item)]
            if "RPUSH" in script or "rpush" in script:
                job_id, payload = args[0], args[1]
                self.hset(keys[1], job_id, payload)
                self.rpush(keys[0], job_id)
                return 1
            return 1

        return _call


class _SimpleStore:
    def __init__(self, client: _FakeValkey) -> None:
        self.client = client
        self.records: dict[str, types.SimpleNamespace] = {}

    def admit(self, job_id: str) -> types.SimpleNamespace:
        rec = types.SimpleNamespace(
            job_id=job_id,
            status="queued",
            result=None,
            error=None,
        )
        self.records[job_id] = rec
        return rec

    def get(self, job_id: str):
        return self.records.get(job_id)

    def mark_running(self, job_id: str) -> None:
        self.records[job_id].status = "running"

    def mark_succeeded(self, job_id: str, result: dict) -> None:
        rec = self.records[job_id]
        rec.status = "succeeded"
        rec.result = result

    def mark_failed(self, job_id: str, error: str) -> None:
        rec = self.records[job_id]
        rec.status = "failed"
        rec.error = error


class _SimpleQueue:
    def __init__(self, store: _SimpleStore) -> None:
        self.store = store
        self.requests: dict[str, dict] = {}
        self._seq = 0

    def admit(self, req, *, kind: str, job_id: str | None = None):
        self._seq += 1
        jid = job_id or f"sep-{self._seq}"
        payload = req.model_dump() if hasattr(req, "model_dump") else dict(req)
        self.requests[jid] = payload
        return self.store.admit(jid), True

    async def wait(self, job_id: str):
        return self.store.get(job_id)


@pytest.fixture
def isolate_harness(monkeypatch, tmp_path):
    torch_mod = types.ModuleType("torch")
    torch_mod.float16 = "float16"
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.int16 = "int16"
    torch_mod.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        is_bf16_supported=lambda: False,
    )
    demucs_api = types.ModuleType("demucs.api")
    separator = Mock()
    separator.samplerate = 44100
    separator.separate_audio_file.return_value = (
        0,
        {"vocals": 1, "drums": 2, "bass": 3, "other": 4},
    )
    demucs_api.Separator = Mock(return_value=separator)
    demucs_api.save_audio = Mock(side_effect=lambda _t, path, **_kw: Path(path).write_bytes(b"RIFFstem"))
    demucs_mod = types.ModuleType("demucs")
    demucs_mod.api = demucs_api

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "demucs", demucs_mod)
    monkeypatch.setitem(sys.modules, "demucs.api", demucs_api)

    from acestep.api import net
    separate = importlib.import_module("acestep.api.http.separate")
    monkeypatch.setattr(separate, "torch", torch_mod)
    monkeypatch.setattr(separate, "demucs", demucs_mod)

    separate._demucs_separator = None
    separate._roformer_separator = None
    separate._roformer_model_key = None
    separate._wips_client = None
    separate._wips_client_uri = ""

    msst_calls: list[dict[str, object]] = []

    def _fake_msst_mimo(temp_dir, source, job_id, stem_type, mode, audio_format="flac", mimo_passes=2):
        msst_calls.append(
            {
                "source": str(Path(source).resolve()),
                "mode": mode,
                "stem_type": stem_type,
                "job_id": job_id,
                "audio_format": audio_format,
                "mimo_passes": mimo_passes,
            }
        )
        stem_names = ("vocals", "drums", "bass", "guitar", "piano", "other")
        stems = {}
        paths = []
        for name in stem_names:
            out_path = Path(temp_dir) / f"{job_id}_{name}.{audio_format}"
            out_path.write_bytes(b"RIFFstem")
            paths.append(str(out_path))
            stems[name] = "/v1/audio?" + urllib.parse.urlencode({"path": str(out_path)})
        return {
            "task_id": job_id,
            "status": "ready",
            "stems": stems,
            "audio_paths": paths,
            "metas": {"separator": f"msst_mimo_{mode}", "mimo_passes": mimo_passes},
        }

    monkeypatch.setattr(separate, "is_msst_ready", lambda mode: mode == "6stem")
    monkeypatch.setattr(separate, "_execute_msst_mimo", _fake_msst_mimo)

    monkeypatch.setattr(
        net,
        "resolve_host",
        lambda *_args, **_kw: [(2, 1, 6, "", ("93.184.216.34", 443))],
    )

    valkey = _FakeValkey()
    store = _SimpleStore(valkey)
    queue = _SimpleQueue(store)

    app = FastAPI()
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    app.state.temp_audio_dir = str(audio_dir)
    app.state.executor = ThreadPoolExecutor(max_workers=1)
    app.state.job_queue = queue

    async def execute_job_by_id(job_id: str):
        try:
            await separate.execute_separation_job(app.state, store, job_id, queue.requests[job_id])
        except Exception as exc:
            print(f"[test_isolate] Job {job_id} recorded failure: {exc}", file=sys.stderr)

    app.state.execute_job_by_id = execute_job_by_id

    async def verify(request: Request):
        if request.headers.get("Authorization") != "Bearer key":
            raise HTTPException(401, "Unauthorized")

    separate.register_separate_route(app, verify, lambda data: {"data": data}, store)

    source = audio_dir / "source.wav"
    source.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    try:
        yield types.SimpleNamespace(
            separate=separate,
            net=net,
            app=app,
            client=TestClient(app),
            store=store,
            valkey=valkey,
            audio_dir=audio_dir,
            source=source,
            separator=separator,
            msst_calls=msst_calls,
            headers={"Authorization": "Bearer key"},
            tmp_path=tmp_path,
        )
    finally:
        app.state.executor.shutdown(wait=True)


def test_isolate_resolves_inflight_r2_url_via_valkey_worker_path_without_http(isolate_harness, monkeypatch):
    h = isolate_harness
    r2_url = "https://pub-test.r2.dev/generated/abc123/1.wav"
    h.valkey.set(f"r2:worker-path:{r2_url}", str(h.source))

    def _forbid_http(*_args, **_kwargs):
        raise AssertionError("HTTP download must not run when local worker path hint exists")

    monkeypatch.setattr(h.separate, "fetch_cached_url", _forbid_http)

    res = h.client.post("/isolate", json={"src_audio_path": r2_url}, headers=h.headers)
    assert res.status_code == 200
    body = res.json()["data"]
    assert body["status"] == "ready"
    assert set(body["stems"].keys()) == {"vocals", "drums", "bass", "guitar", "piano", "other"}
    assert h.msst_calls[-1]["mode"] == "6stem"
    assert h.msst_calls[-1]["source"] == str(h.source.resolve())


def test_isolate_ignores_out_of_sandbox_valkey_hint_and_resolves_inflight_query(isolate_harness, monkeypatch):
    h = isolate_harness
    outside = h.tmp_path / "outside.wav"
    outside.write_bytes(b"secret")
    r2_url = "https://pub-test.r2.dev/generated/def456/1.wav"
    h.valkey.set(f"r2:worker-path:{r2_url}", str(outside))

    def _http_ok(_src, *, temp_target, **_kw):
        Path(temp_target).write_bytes(b"RIFFfrom-r2")
        return Path(temp_target)

    monkeypatch.setattr(h.separate, "fetch_cached_url", _http_ok)
    res = h.client.post("/isolate", json={"src_audio_path": r2_url}, headers=h.headers)
    assert res.status_code == 200
    assert h.msst_calls[-1]["mode"] == "6stem"
    assert h.msst_calls[-1]["source"] != str(outside.resolve())

    # Now verify r2:inflight query hint resolves locally inside sandbox
    r2_url_2 = "https://pub-test.r2.dev/generated/ghi789/1.wav"
    inflight_query = "/v1/audio?" + urllib.parse.urlencode({"path": str(h.source)})
    h.valkey.set(f"r2:inflight:{r2_url_2}", inflight_query)
    monkeypatch.setattr(
        h.separate,
        "fetch_cached_url",
        Mock(side_effect=AssertionError("should resolve from r2:inflight hint")),
    )
    res2 = h.client.post("/isolate", json={"src_audio_path": r2_url_2}, headers=h.headers)
    assert res2.status_code == 200
    assert h.msst_calls[-1]["mode"] == "6stem"
    assert h.msst_calls[-1]["source"] == str(h.source.resolve())


def test_isolate_retries_transient_http_404_and_fails_cleanly_on_persistent_404(isolate_harness, monkeypatch):
    h = isolate_harness
    monkeypatch.setattr(h.separate, "_ISOLATE_404_RETRY_DELAYS", (0.01, 0.01, 0.01))

    attempts = {"n": 0}

    def _flaky_404(url, *, temp_target, **_kw):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b""))
        Path(temp_target).write_bytes(b"RIFFeventual")
        return Path(temp_target)

    monkeypatch.setattr(h.separate, "fetch_cached_url", _flaky_404)
    res = h.client.post(
        "/isolate",
        json={"src_audio_path": "https://pub-test.r2.dev/generated/retry/1.wav"},
        headers=h.headers,
    )
    assert res.status_code == 200
    assert attempts["n"] == 3

    # Persistent 404 fails cleanly with "Source audio not found" after bounded retries
    always_attempts = {"n": 0}

    def _always_404(url, **_kw):
        always_attempts["n"] += 1
        raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b""))

    monkeypatch.setattr(h.separate, "fetch_cached_url", _always_404)
    res_fail = h.client.post(
        "/isolate",
        json={"src_audio_path": "https://pub-test.r2.dev/generated/missing/1.wav"},
        headers=h.headers,
    )
    assert res_fail.status_code == 500
    assert always_attempts["n"] == 4
    detail = res_fail.json()["detail"]
    assert "Source audio not found" in detail
    assert "HTTP Error 404" not in detail


def test_isolate_resolves_self_worker_audio_url_locally_and_enforces_sandbox(isolate_harness, monkeypatch):
    h = isolate_harness
    monkeypatch.setenv("ACESTEP_API_URL", "https://worker.example.com")
    monkeypatch.setattr(
        h.separate,
        "fetch_cached_url",
        Mock(side_effect=AssertionError("self-worker URL must not be fetched over HTTP")),
    )

    valid_self_url = "https://worker.example.com/v1/audio?" + urllib.parse.urlencode({"path": str(h.source)})
    res = h.client.post("/isolate", json={"src_audio_path": valid_self_url}, headers=h.headers)
    assert res.status_code == 200
    assert h.msst_calls[-1]["mode"] == "6stem"
    assert h.msst_calls[-1]["source"] == str(h.source.resolve())

    outside = h.tmp_path / "escape.wav"
    outside.write_bytes(b"nope")
    escape_url = "https://worker.example.com/v1/audio?" + urllib.parse.urlencode({"path": str(outside)})
    res_escape = h.client.post("/isolate", json={"src_audio_path": escape_url}, headers=h.headers)
    assert res_escape.status_code == 403


def test_roformer_offline_mode_resolves_staged_checkpoints_and_blocks_network_fetches(isolate_harness, monkeypatch):
    h = isolate_harness
    separate = h.separate

    ckpt_root = h.tmp_path / "staged_ckpts"
    roformer_dir = ckpt_root / "roformer"
    roformer_dir.mkdir(parents=True)
    model_file = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    yaml_file = "model_bs_roformer_ep_317_sdr_12.9755.yaml"
    (roformer_dir / model_file).write_bytes(b"ckpt-bytes")
    (roformer_dir / yaml_file).write_text("audio:\n  sample_rate: 44100\n", encoding="utf-8")

    monkeypatch.delenv("ACESTEP_ROFORMER_DIR", raising=False)
    monkeypatch.delenv("ACESTEP_CHECKPOINTS_DIR", raising=False)
    monkeypatch.setenv("CHECKPOINTS_DIR", str(ckpt_root))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    network_calls: list[str] = []

    class FakeAudioSeparator:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.model_file_dir = kwargs["model_file_dir"]
            self.output_dir = kwargs["output_dir"]
            self.output_single_stem = kwargs["output_single_stem"]
            self.model_instance = types.SimpleNamespace(output_dir=self.output_dir, output_single_stem=None)

        def download_file_if_not_exists(self, url: str, output_path: str):
            network_calls.append(url)
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b""))

        def load_model(self, model_filename: str):
            # Simulate audio-separator checking download_checks.json + yaml + ckpt
            self.download_file_if_not_exists(
                "https://example.invalid/download_checks.json",
                str(Path(self.model_file_dir) / "download_checks.json"),
            )
            self.download_file_if_not_exists(
                "https://example.invalid/" + model_filename,
                str(Path(self.model_file_dir) / model_filename),
            )
            self.loaded = model_filename

    audio_sep_pkg = types.ModuleType("audio_separator")
    audio_sep_sub = types.ModuleType("audio_separator.separator")
    audio_sep_sub.Separator = FakeAudioSeparator
    audio_sep_pkg.separator = audio_sep_sub
    monkeypatch.setitem(sys.modules, "audio_separator", audio_sep_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", audio_sep_sub)

    sep = separate.get_roformer_separator()
    assert sep.loaded == model_file
    assert Path(sep.model_file_dir) == roformer_dir
    assert network_calls == []

    checks = json.loads((roformer_dir / "download_checks.json").read_text(encoding="utf-8"))
    assert "roformer_download_list" in checks
    assert any(model_file in entry for entry in checks["roformer_download_list"].values())

    # Missing checkpoint under HF_HUB_OFFLINE=1 fails immediately with FileNotFoundError (never remote 404)
    empty_dir = h.tmp_path / "empty_roformer"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="Offline separator checkpoint"):
        separate.get_roformer_separator(model_dir=empty_dir)


def test_htdemucs_cache_discovers_hf_home_staged_repo(isolate_harness, monkeypatch):
    h = isolate_harness
    hf_home = h.tmp_path / "hf_cache"
    demucs_dir = hf_home / "demucs"
    demucs_dir.mkdir(parents=True)
    (demucs_dir / "htdemucs.yaml").write_text("models: []\n", encoding="utf-8")
    (demucs_dir / "955717e8-8726e21a.th").write_bytes(b"weights")

    monkeypatch.delenv("ACESTEP_DEMUCS_DIR", raising=False)
    monkeypatch.delenv("ACESTEP_CHECKPOINTS_DIR", raising=False)
    monkeypatch.delenv("CHECKPOINTS_DIR", raising=False)
    monkeypatch.setenv("HF_HOME", str(hf_home))

    kind, path = h.separate._resolve_htdemucs_cache()
    assert kind == "repo"
    assert path == demucs_dir
