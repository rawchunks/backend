"""Role-aware routing middleware, Valkey training control proxy, and /v1/audio streaming."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from uuid import uuid4

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from acestep.api.adapters import r2_download
from acestep.api.artifacts import ADAPTER_FILES
from acestep.api.jobs.durable import QueueFull
from acestep.api.media import fetch_cached_audio_bytes
from acestep.api.training import (
    cancel_training_task,
    durable_status,
    prepare_training_request,
    query_training_results,
    resolve_artifact_entry,
    training_options,
)

_QUEUED_TRAINING_CONTROL_PATHS = frozenset(
    {
        "/v1/training/options",
        "/v1/training/start",
        "/v1/training/query_result",
        "/v1/training/status",
        "/v1/training/stop",
    }
)


def role() -> str:
    value = os.getenv("ACESTEP_ROLE", "generation")
    if value not in ("generation", "training"):
        raise RuntimeError("ACESTEP_ROLE must be generation or training")
    return value


def is_http_execution() -> bool:
    return (
        os.getenv("ACESTEP_HTTP_EXECUTION", "").strip().lower() in ("1", "true", "yes")
        or bool(os.getenv("K_SERVICE"))
    )


def _handle_queued_training_control(request: Request, path: str, body: bytes):
    """Serve non-GPU training queue control endpoints from Valkey so scale-to-zero Spot trainers wake via KEDA."""
    from acestep.api.http.auth import verify_token_from_request

    state = request.app.state
    training_store = getattr(state, "training_store", None)
    training_queue = getattr(state, "training_queue", None)
    training_ckpts = getattr(state, "training_checkpoints", None)
    if training_store is None or training_queue is None or not training_ckpts:
        return None

    try:
        verify_token_from_request({}, request.headers.get("authorization"))
    except HTTPException as exc:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    wrap = lambda data: {"data": data, "code": 200, "error": None, "timestamp": int(time.time() * 1000), "extra": None}
    proxy_state = SimpleNamespace(
        job_store=training_store,
        job_queue=training_queue,
        training_checkpoints=training_ckpts,
        training_artifact_root=getattr(state, "training_artifact_root", ""),
    )

    if path == "/v1/training/options" and request.method == "GET":
        return JSONResponse(wrap(training_options(proxy_state)))

    if path == "/v1/training/query_result" and request.method == "POST":
        parsed = json.loads(body.decode("utf-8")) if body else {}
        return JSONResponse(wrap(query_training_results(training_store, parsed.get("task_id_list", []))))

    if path == "/v1/training/status" and request.method == "GET":
        task_id = request.query_params.get("task_id") or training_store.client.get(training_store.key("latest:train"))
        try:
            return JSONResponse(wrap(durable_status(proxy_state, task_id)))
        except HTTPException as exc:
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    if path == "/v1/training/stop" and request.method == "POST":
        parsed = json.loads(body.decode("utf-8")) if body else {}
        try:
            return JSONResponse(wrap(cancel_training_task(proxy_state, parsed.get("task_id"))))
        except HTTPException as exc:
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    if path == "/v1/training/start" and request.method == "POST":
        try:
            parsed = json.loads(body.decode("utf-8")) if body else {}
            payload = prepare_training_request(proxy_state, parsed, adapter_type="lora")
            identifier = request.headers.get("Idempotency-Key") or str(uuid4())
            record, position = training_queue.admit(payload, kind="training", job_id=identifier)
            training_store.client.set(training_store.key("latest:" + payload.get("operation", "train")), record.job_id)
            return JSONResponse(wrap({"task_id": record.job_id, "queue_position": max(0, position)}))
        except QueueFull as exc:
            return JSONResponse({"detail": str(exc)}, status_code=429)
        except (ValueError, KeyError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    if path.startswith("/v1/training/artifact/") and request.method == "GET":
        parts = path.removeprefix("/v1/training/artifact/").split("/", 1)
        if len(parts) == 2 and parts[0] and parts[1]:
            task_id, filename = parts[0], parts[1]
            try:
                entry = resolve_artifact_entry(proxy_state, task_id, filename)
            except HTTPException as exc:
                return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
            r2_key = entry.get("r2_key") or f"staging/{task_id}/{filename}"
            raw_bytes = r2_download(r2_key)
            if raw_bytes is not None:
                if hashlib.sha256(raw_bytes).hexdigest() != entry["digest"]:
                    return JSONResponse({"detail": "Validated artifact checksum mismatch"}, status_code=409)
                return Response(raw_bytes, status_code=200, media_type=ADAPTER_FILES[filename])
        return None

    return None


_AUDIO_MEDIA_TYPES = {
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".opus": "audio/opus",
    ".ogg": "audio/ogg",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
}


def _infer_audio_media_type(filename: str) -> str:
    return _AUDIO_MEDIA_TYPES.get(Path(filename).suffix.lower(), "audio/wav")


def register_role_middleware(app):
    """Forward the original bytes once. Missing training service fails closed."""

    @app.middleware("http")
    async def dispatch(request: Request, call_next):
        path = request.url.path
        if path == "/v1/training/start_lokr":
            return JSONResponse({"detail": "LoKr training endpoint has been removed"}, status_code=404)
        is_training = path.startswith(("/v1/dataset/", "/v1/training/"))
        current = role()
        if current == "generation" and is_training:
            url = os.getenv("ACESTEP_TRAINING_URL", "").rstrip("/")
            if not url:
                return Response("Training service is not configured", status_code=503)
            raw_body = await request.body()
            if path in _QUEUED_TRAINING_CONTROL_PATHS or path.startswith("/v1/training/artifact/"):
                queued_resp = await asyncio.to_thread(_handle_queued_training_control, request, path, raw_body)
                if queued_resp is not None:
                    return queued_resp
            import httpx

            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=10), follow_redirects=False) as client:
                    headers = {
                        k: v
                        for k, v in request.headers.items()
                        if k.lower() not in ("host", "content-length", "connection", "transfer-encoding")
                    }
                    upstream = await client.request(
                        request.method,
                        url + path,
                        params=request.query_params,
                        content=raw_body,
                        headers=headers,
                    )
                outgoing = {
                    k: v
                    for k, v in upstream.headers.items()
                    if k.lower() not in ("content-length", "connection", "transfer-encoding", "content-encoding")
                }
                return Response(upstream.content, status_code=upstream.status_code, headers=outgoing)
            except httpx.HTTPError:
                return Response("Training service is unavailable", status_code=503)
        if current == "training" and not is_training and path not in ("/health", "/v1/stats", "/query_result"):
            return Response("Endpoint is unavailable on the training role", status_code=409)
        response = await call_next(request)
        if current == "generation" and path == "/v1/audio" and request.method == "GET":
            if response.status_code == 404 and request.headers.get("x-worker-peer-hop") != "1":
                target = request.query_params.get("path", "")
                name = Path(target).name
                store = getattr(request.app.state, "job_store", None)
                if name and store is not None:
                    try:
                        raw = await asyncio.to_thread(fetch_cached_audio_bytes, store, target)
                        if raw:
                            temp_dir = getattr(request.app.state, "temp_audio_dir", None)
                            if temp_dir and len(raw) <= 1024 * 1024:
                                local_path = Path(temp_dir) / name
                                local_path.parent.mkdir(parents=True, exist_ok=True)
                                local_path.write_bytes(raw)

                            def _iter_raw(buf: bytes, chunk: int = 262144):
                                for off in range(0, len(buf), chunk):
                                    yield buf[off : off + chunk]

                            return StreamingResponse(
                                _iter_raw(raw),
                                status_code=200,
                                media_type=_infer_audio_media_type(name),
                            )
                    except Exception:
                        pass
            elif response.status_code == 200 and os.getenv("K_SERVICE"):
                # Cloud Run HTTP/1.1 rejects non-streaming responses > 32 MiB (e.g., 180s 48kHz stereo WAV = 33 MiB).
                # Stripping Content-Length switches Uvicorn to Transfer-Encoding: chunked (unlimited streaming size).
                stream_headers = {
                    k: v
                    for k, v in response.headers.items()
                    if k.lower() not in ("content-length", "content-type", "transfer-encoding", "connection")
                }
                media_type = response.headers.get("content-type", "audio/wav").split(";")[0].strip()
                return StreamingResponse(
                    response.body_iterator,
                    status_code=200,
                    headers=stream_headers,
                    media_type=media_type or "audio/wav",
                )
        return response
