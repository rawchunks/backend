from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.responses import Response
from fastapi.testclient import TestClient

from acestep.api.role import register_role_middleware


def _build_worker_app(tmp_path: Path, raw_store: dict[str, bytes]) -> tuple[FastAPI, list[str]]:
    app = FastAPI()
    app.state.role = "generation"
    app.state.temp_audio_dir = str(tmp_path)
    app.state.job_store = SimpleNamespace(client=None)
    calls: list[str] = []

    @app.get("/v1/audio")
    async def serve_audio(path: str):
        local = tmp_path / Path(path).name
        if local.is_file():
            data = local.read_bytes()
            return Response(
                content=data,
                status_code=200,
                media_type="audio/wav",
                headers={
                    "Accept-Ranges": "bytes",
                    "ETag": f'"{hashlib.md5(data).hexdigest()}"',
                    "X-Local-Disk-Hit": "1",
                },
            )
        return Response(status_code=404)

    register_role_middleware(app)
    return app, calls


def test_role_v1_audio_caches_large_files_and_honors_md5_etag_and_if_range(tmp_path, monkeypatch):
    import acestep.api.role as role_mod

    payload = b"RIFF" + (b"\x11\x22\x33\x44" * (512 * 1024))  # 2 MiB (> previous 1 MiB cutoff)
    expected_etag = f'"{hashlib.md5(payload).hexdigest()}"'
    fetch_calls: list[str] = []

    def fake_fetch(_store, target):
        fetch_calls.append(str(target))
        return payload

    monkeypatch.setattr(role_mod, "fetch_cached_audio_bytes", fake_fetch)
    app, _ = _build_worker_app(tmp_path, {"track.wav": payload})
    client = TestClient(app)

    # First Range request misses local disk -> fetches GCS once, caches atomically, returns 206 + MD5 ETag
    r1 = client.get("/v1/audio?path=/tmp/track.wav", headers={"Range": "bytes=0-1023"})
    assert r1.status_code == 206
    assert r1.headers["etag"] == expected_etag
    assert r1.headers["content-range"] == f"bytes 0-1023/{len(payload)}"
    assert len(r1.content) == 1024
    assert len(fetch_calls) == 1
    assert (tmp_path / "track.wav").is_file()
    assert (tmp_path / "track.wav").stat().st_size == len(payload)

    # Second request hits local disk directly without calling GCS again!
    r2 = client.get("/v1/audio?path=/tmp/track.wav")
    assert r2.status_code == 200
    assert r2.headers["x-local-disk-hit"] == "1"
    assert r2.headers["etag"] == expected_etag
    assert len(fetch_calls) == 1

    # Mismatched If-Range returns full 200 instead of 206 on GCS fallback
    (tmp_path / "track.wav").unlink()
    r3 = client.get(
        "/v1/audio?path=/tmp/track.wav",
        headers={"Range": "bytes=0-1023", "If-Range": '"stale-etag"'},
    )
    assert r3.status_code == 200
    assert r3.headers["etag"] == expected_etag
    assert len(r3.content) == len(payload)


def test_role_v1_audio_prunes_temp_cache_to_24_files(tmp_path, monkeypatch):
    import acestep.api.role as role_mod

    for i in range(26):
        p = tmp_path / f"old-{i:02d}.wav"
        p.write_bytes(b"RIFF" + bytes([i]) * 64)

    new_payload = b"RIFF" + b"\xff" * 2048
    monkeypatch.setattr(role_mod, "fetch_cached_audio_bytes", lambda _s, _t: new_payload)
    app, _ = _build_worker_app(tmp_path, {})
    client = TestClient(app)

    res = client.get("/v1/audio?path=/tmp/fresh.wav", headers={"Range": "bytes=0-63"})
    assert res.status_code == 206
    remaining = [p for p in tmp_path.iterdir() if p.is_file() and not p.name.startswith(".")]
    assert len(remaining) <= 24
    assert (tmp_path / "fresh.wav").is_file()
