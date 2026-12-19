from __future__ import annotations

import asyncio
import base64
import hmac
import ipaddress
import logging
import os
import queue
import socket
import threading
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from fastapi import Header, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

import config
import engine as eng
import fleet
from schemas import RefGuide

logger = logging.getLogger("rawchunks.video.stream")


def check_auth(authorization: str | None) -> None:
    if not config.API_KEY:
        if os.environ.get("VIDEO_ALLOW_UNAUTHENTICATED") == "1":
            return
        raise HTTPException(status_code=503, detail="Video worker authentication is not configured")
    expected = f"Bearer {config.API_KEY}"
    if not authorization or not hmac.compare_digest(authorization.strip(), expected):
        raise HTTPException(status_code=401, detail="Unauthorized")


def require_auth(authorization: str | None = Header(default=None)) -> str | None:
    check_auth(authorization)
    return authorization


def validate_fps(fps: float) -> float:
    rounded = float(round(fps))
    if rounded not in config.ALLOWED_FPS:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported fps={fps}; allowed values are {sorted(config.ALLOWED_FPS)}.",
        )
    return rounded


def decode_b64_image(raw: str, *, label: str) -> bytes:
    payload = raw.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    try:
        decoded = base64.b64decode(payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid base64 image in {label}") from exc
    if not decoded:
        raise HTTPException(status_code=422, detail=f"Empty image bytes in {label}")
    return decoded


def assert_public_input_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise HTTPException(status_code=400, detail="Invalid media input URL")
    host = parsed.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".svc", ".cluster.local")):
        raise HTTPException(status_code=400, detail="Input URL host is not permitted")
    try:
        ip = ipaddress.ip_address(host)
        if not ip.is_global:
            raise HTTPException(status_code=400, detail="Input URL IP is not permitted")
        return
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(
            host,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not resolve input URL host: {exc}")
    if not infos:
        raise HTTPException(status_code=400, detail="Could not resolve input URL host")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise HTTPException(status_code=403, detail="Input URL resolves to a private address")


def materialize_input(tmp: Path, name: str, url: str | None, b64: str | None) -> Path | None:
    if b64:
        raw = base64.b64decode(b64)
        if len(raw) > config.MAX_INPUT_BYTES:
            raise HTTPException(status_code=413, detail="Base64 input exceeds size limit")
        p = tmp / name
        p.write_bytes(raw)
        return p
    if url:
        assert_public_input_url(url)
        p = tmp / name
        current = url
        with httpx.Client(timeout=60.0, follow_redirects=False) as client:
            for hop in range(4):
                with client.stream("GET", current) as resp:
                    if resp.status_code in {301, 302, 303, 307, 308}:
                        loc = resp.headers.get("location")
                        if not loc or hop == 3:
                            raise HTTPException(status_code=400, detail="Invalid or excessive input URL redirect")
                        current = urljoin(current, loc)
                        assert_public_input_url(current)
                        continue
                    resp.raise_for_status()
                    size = 0
                    with p.open("wb") as handle:
                        for chunk in resp.iter_bytes():
                            size += len(chunk)
                            if size > config.MAX_INPUT_BYTES:
                                raise HTTPException(status_code=413, detail="Input media exceeds 256 MiB limit")
                            handle.write(chunk)
                    return p
    return None


def materialize_ref_guides(
    tmp: Path,
    prefix: str,
    guides: Sequence[RefGuide],
    shared_refs: dict[str, Path] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, g in enumerate(guides[:4]):
        p: Path | None = None
        if g.ref_id and shared_refs and g.ref_id in shared_refs:
            p = shared_refs[g.ref_id]
        else:
            p = materialize_input(tmp, f"{prefix}_ref_{idx}.jpg", g.image_url, g.image_b64)
        if p is not None:
            out.append({"path": str(p), "strength": float(g.strength), "role": g.role})
    return out


def mp4_response(
    content: bytes,
    *,
    render_ms: int,
    seed: int,
    frames: int,
    width: int,
    height: int,
) -> Response:
    return Response(
        content=content,
        media_type="video/mp4",
        headers={
            "X-Render-Ms": str(render_ms),
            "X-Seed": str(seed),
            "X-Frames": str(frames),
            "X-Resolution": f"{width}x{height}",
        },
    )


async def watch_disconnect(
    request: Request,
    done_ev: asyncio.Event,
    on_disconnect: Callable[[], None],
) -> None:
    while not done_ev.is_set():
        try:
            await asyncio.wait_for(done_ev.wait(), timeout=0.25)
            return
        except asyncio.TimeoutError:
            pass
        try:
            if await request.is_disconnected():
                on_disconnect()
                return
        except Exception:
            return


async def run_dispatched_mp4(
    *,
    request: Request,
    req: Any,
    req_prefix: str,
    burst_path: str,
    prefer_burst: bool,
    read_timeout: float,
    authorization: str | None,
    x_internal_direct: str | None,
    prepare_burst_payload: Callable[[str], dict[str, Any]],
    run_local: Callable[[str, threading.Event], Response],
) -> Response:
    check_auth(authorization)
    req_id = req.request_id or f"{req_prefix}-{uuid.uuid4().hex[:12]}"
    cancel_ev = eng.cancellation_registry.register(req_id, req.job_id, req.song_id)
    done_ev = asyncio.Event()
    assigned_burst_ip: list[str | None] = [None]

    def _on_disconnect() -> None:
        logger.info("client disconnected -> cancelling req=%s burst_ip=%s", req_id, assigned_burst_ip[0])
        eng.cancellation_registry.cancel(request_id=req_id)
        if assigned_burst_ip[0]:
            fleet.fanout_burst_cancel({"request_id": req_id}, authorization, target_ip=assigned_burst_ip[0])

    watcher = asyncio.create_task(watch_disconnect(request, done_ev, _on_disconnect))

    def _run_sync() -> Response:
        if config.WORKER_ROLE == "all" and config.BURST_HEADLESS_HOST and x_internal_direct != "1":
            target, ip = fleet.fleet_dispatcher.acquire(prefer_burst=prefer_burst, cancel_event=cancel_ev)
            try:
                if target == "burst" and ip:
                    assigned_burst_ip[0] = ip
                    payload = prepare_burst_payload(req_id)
                    if cancel_ev.is_set():
                        raise HTTPException(status_code=499, detail="Render cancelled")
                    return fleet.proxy_mp4_to_burst(
                        ip,
                        burst_path,
                        payload,
                        authorization,
                        read_timeout=read_timeout,
                    )
                return run_local(req_id, cancel_ev)
            finally:
                fleet.fleet_dispatcher.release(target, ip)
        return run_local(req_id, cancel_ev)

    try:
        return await asyncio.to_thread(_run_sync)
    finally:
        done_ev.set()
        watcher.cancel()
        eng.cancellation_registry.unregister(req_id)


def ndjson_response(
    *,
    request: Request,
    req_id: str,
    cancel_ev: threading.Event,
    maxsize: int,
    thread_name: str | None,
    producer: Callable[[Callable[[bytes | None], bool], threading.Event], None],
    on_cancel: Callable[[], None],
    on_disconnect: Callable[[], None] | None = None,
) -> StreamingResponse:
    """Bounded-queue NDJSON stream preserving exact disconnect/cancellation cleanup order."""
    client_gone_ev = threading.Event()
    out_q: queue.Queue[bytes | None] = queue.Queue(maxsize=maxsize)

    def _enqueue(chunk: bytes | None) -> bool:
        while not client_gone_ev.is_set():
            try:
                out_q.put(chunk, timeout=0.5)
                return True
            except queue.Full:
                if client_gone_ev.is_set() or (chunk is not None and cancel_ev.is_set()):
                    return False
        return False

    def _run_producer() -> None:
        try:
            producer(_enqueue, client_gone_ev)
        finally:
            _enqueue(None)

    threading.Thread(target=_run_producer, name=thread_name, daemon=True).start()

    async def _async_stream():
        done_ev = asyncio.Event()

        def _handle_disconnect() -> None:
            client_gone_ev.set()
            if on_disconnect is not None:
                on_disconnect()
            else:
                on_cancel()

        watcher = asyncio.create_task(watch_disconnect(request, done_ev, _handle_disconnect))
        stream_completed = False
        try:
            while True:
                item = await asyncio.to_thread(out_q.get)
                if item is None:
                    stream_completed = True
                    break
                yield item
        finally:
            client_gone_ev.set()
            done_ev.set()
            watcher.cancel()
            if not stream_completed:
                on_cancel()
            eng.cancellation_registry.unregister(req_id)

    return StreamingResponse(_async_stream(), media_type="application/x-ndjson")
