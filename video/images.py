from __future__ import annotations

import asyncio
import base64
import json
import logging
import queue
import threading
import time
import uuid
from typing import Any

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

import config
import engine as eng
import fleet
import flux
import stream
from schemas import ImageRequest, SketchBatchItem, SketchBatchRequest

logger = logging.getLogger("rawchunks.video.images")

router = APIRouter()

_IMAGE_HEADER_CANON = {
    "x-seed": "X-Seed",
    "x-infer-ms": "X-Infer-Ms",
    "x-width": "X-Width",
    "x-height": "X-Height",
}


def _validate_image_dims(width: int, height: int) -> None:
    try:
        flux.validate_dimensions(width, height)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _image_media_type(fmt: str) -> str:
    return "image/png" if fmt == "png" else "image/jpeg"


def _sketch_ok_event(item_id: str, fmt: str, raw: bytes, seed: int, infer_ms: int) -> dict[str, Any]:
    encoded = base64.b64encode(raw).decode("ascii")
    if fmt == "png":
        return {
            "id": item_id,
            "ok": True,
            "png_b64": encoded,
            "format": "png",
            "seed": seed,
            "infer_ms": infer_ms,
        }
    return {
        "id": item_id,
        "ok": True,
        "jpeg_b64": encoded,
        "seed": seed,
        "infer_ms": infer_ms,
    }


@router.post("/image", dependencies=[Depends(stream.require_auth)])
async def generate_image_endpoint(
    request: Request,
    req: ImageRequest,
    authorization: str | None = Header(default=None),
    x_internal_direct: str | None = Header(default=None),
) -> Response:
    stream.check_auth(authorization)
    if not req.prompt.strip():
        raise HTTPException(status_code=422, detail="prompt must be non-empty")
    _validate_image_dims(req.width, req.height)
    req_id = req.request_id or f"img-{uuid.uuid4().hex[:12]}"
    cancel_ev = eng.cancellation_registry.register(req_id, req.job_id)
    done_ev = asyncio.Event()
    assigned_burst_ip: list[str | None] = [None]

    def _on_disconnect() -> None:
        logger.info("client disconnected -> cancelling req=%s burst_ip=%s", req_id, assigned_burst_ip[0])
        eng.cancellation_registry.cancel(request_id=req_id)
        if assigned_burst_ip[0]:
            fleet.fanout_burst_cancel({"request_id": req_id}, authorization, target_ip=assigned_burst_ip[0])

    watcher = asyncio.create_task(stream.watch_disconnect(request, done_ev, _on_disconnect))

    def _run_sync() -> Response:
        if config.KLEIN_ENABLED:
            refs = [stream.decode_b64_image(r, label=f"refs[{i}]") for i, r in enumerate(req.refs)]
            image_bytes, out_seed, out_w, out_h, infer_ms = eng.engine.generate_image(
                prompt=req.prompt,
                width=req.width,
                height=req.height,
                refs=refs,
                bboxes=req.bboxes,
                seed=req.seed,
                mode=req.mode,
                steps=req.steps,
                format=req.format,
                cancel_event=cancel_ev,
            )
            logger.info(
                "image[%s] %dx%d fmt=%s mode=%s steps=%s refs=%d bboxes=%d infer=%dms bytes=%d",
                config.WORKER_ROLE,
                out_w,
                out_h,
                req.format,
                req.mode,
                req.steps or "default",
                len(refs),
                len(req.bboxes or ()),
                infer_ms,
                len(image_bytes),
            )
            return Response(
                content=image_bytes,
                media_type=_image_media_type(req.format),
                headers={
                    "X-Seed": str(out_seed),
                    "X-Infer-Ms": str(infer_ms),
                    "X-Width": str(out_w),
                    "X-Height": str(out_h),
                },
            )

        if x_internal_direct == "1" or not config.BURST_HEADLESS_HOST:
            raise HTTPException(status_code=503, detail="FLUX 3 Image Klein is only enabled on burst workers")

        ip = fleet.fleet_dispatcher.acquire_klein_burst(cancel_event=cancel_ev, demand_hint=1)
        assigned_burst_ip[0] = ip
        try:
            payload = req.model_dump()
            payload["request_id"] = req_id
            payload["job_id"] = req.job_id
            with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=540.0, write=60.0, pool=10.0)) as cli:
                try:
                    resp = cli.post(
                        f"http://{ip}:{config.BURST_PORT}/image",
                        json=payload,
                        headers=fleet.forward_headers(authorization),
                    )
                except httpx.TransportError as exc:
                    fleet.fleet_dispatcher.invalidate_klein_probe(ip)
                    raise HTTPException(status_code=502, detail=f"Burst Klein worker {ip} failed: {exc}") from exc
            if resp.status_code == 503:
                fleet.fleet_dispatcher.invalidate_klein_probe(ip)
            if resp.status_code >= 400:
                raise HTTPException(status_code=resp.status_code, detail=resp.text[:300])
            return Response(
                content=resp.content,
                media_type=_image_media_type(req.format),
                headers={
                    _IMAGE_HEADER_CANON[k.lower()]: v
                    for k, v in resp.headers.items()
                    if k.lower() in _IMAGE_HEADER_CANON
                },
            )
        finally:
            fleet.fleet_dispatcher.release_klein_burst(ip)

    try:
        return await asyncio.to_thread(_run_sync)
    finally:
        done_ev.set()
        watcher.cancel()
        eng.cancellation_registry.unregister(req_id)


@router.post("/sketch-batch", dependencies=[Depends(stream.require_auth)])
async def sketch_batch_endpoint(
    request: Request,
    req: SketchBatchRequest,
    authorization: str | None = Header(default=None),
    x_internal_direct: str | None = Header(default=None),
) -> StreamingResponse:
    stream.check_auth(authorization)
    for idx, item in enumerate(req.items):
        if not item.prompt.strip():
            raise HTTPException(status_code=422, detail=f"items[{idx}] ({item.id}) prompt must be non-empty")
        _validate_image_dims(item.width, item.height)
        for rid in item.ref_ids:
            if rid not in req.shared_refs:
                raise HTTPException(
                    status_code=422,
                    detail=f"items[{idx}] ({item.id}) references unknown ref_id={rid!r}",
                )

    if not config.KLEIN_ENABLED and (x_internal_direct == "1" or not config.BURST_HEADLESS_HOST):
        raise HTTPException(status_code=503, detail="FLUX 3 Image Klein is only enabled on burst workers")

    decoded_shared: dict[str, bytes] = (
        {rid: stream.decode_b64_image(b64, label=f"shared_refs[{rid}]") for rid, b64 in req.shared_refs.items()}
        if config.KLEIN_ENABLED
        else {}
    )

    req_id = f"sketch-{uuid.uuid4().hex[:12]}"
    cancel_ev = eng.cancellation_registry.register(req_id, req_id)

    def _producer(enqueue, client_gone_ev: threading.Event) -> None:
        def _emit_line(obj: dict[str, Any]) -> bool:
            return enqueue((json.dumps(obj) + "\n").encode("utf-8"))

        demand_key = f"sketch-{req_id}"
        demand_set = False
        try:
            if config.KLEIN_ENABLED:
                for item in req.items:
                    if cancel_ev.is_set() or client_gone_ev.is_set():
                        return
                    try:
                        item_refs = [decoded_shared[rid] for rid in item.ref_ids]
                        jpeg_bytes, out_seed, _w, _h, infer_ms = eng.engine.generate_image(
                            prompt=item.prompt,
                            width=item.width,
                            height=item.height,
                            refs=item_refs,
                            bboxes=item.bboxes,
                            seed=item.seed,
                            mode=item.mode,
                            steps=item.steps,
                            cancel_event=cancel_ev,
                        )
                        if not _emit_line(
                            {
                                "id": item.id,
                                "ok": True,
                                "jpeg_b64": base64.b64encode(jpeg_bytes).decode("ascii"),
                                "seed": out_seed,
                                "infer_ms": infer_ms,
                            }
                        ):
                            return
                    except HTTPException as exc:
                        if exc.status_code == 499:
                            return
                        if not _emit_line({"id": item.id, "ok": False, "error": str(exc.detail)[:300]}):
                            return
                    except Exception as exc:
                        logger.exception("sketch-batch[%s] item=%s failed", config.WORKER_ROLE, item.id)
                        if not _emit_line({"id": item.id, "ok": False, "error": str(exc)[:300]}):
                            return
                return

            # Anchor fleet dispatch: signal BurstScaler demand on multi-item batches and fan out across
            # all ready Klein-enabled burst workers (dynamically adding newly scaled workers mid-batch).
            desired_burst = min(config.MAX_BURST_REPLICAS, max(config.MIN_BURST_REPLICAS, len(req.items)))
            total_demand = fleet.demand_tracker.set_job(demand_key, desired_burst, ttl_sec=180.0)
            demand_set = True
            fleet.burst_scaler.trigger(total_demand, fleet.fleet_dispatcher.active_burst_in_flight())

            work_q: queue.Queue[tuple[SketchBatchItem, int]] = queue.Queue()
            for item in req.items:
                work_q.put((item, 0))

            pending_lock = threading.Lock()
            pending_items = len(req.items)
            worker_threads: dict[str, threading.Thread] = {}
            ip_backoff_until: dict[str, float] = {}
            headers = fleet.forward_headers(authorization)

            def _mark_done() -> None:
                nonlocal pending_items
                with pending_lock:
                    pending_items = max(0, pending_items - 1)

            def _remaining_items() -> int:
                with pending_lock:
                    return pending_items

            def _handle_retryable(ip: str, item: SketchBatchItem, attempt: int, err_msg: str) -> None:
                fleet.fleet_dispatcher.invalidate_klein_probe(ip)
                ip_backoff_until[ip] = time.monotonic() + 5.0
                if attempt < 1 and not cancel_ev.is_set() and not client_gone_ev.is_set():
                    work_q.put((item, attempt + 1))
                else:
                    _emit_line({"id": item.id, "ok": False, "error": err_msg[:300]})
                    _mark_done()

            def _burst_worker(ip: str) -> None:
                with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=540.0, write=60.0, pool=10.0)) as cli:
                    while not cancel_ev.is_set() and not client_gone_ev.is_set():
                        try:
                            item, attempt = work_q.get_nowait()
                        except queue.Empty:
                            return
                        payload = {
                            "request_id": f"{req_id}:{item.id}:{attempt}",
                            "job_id": req_id,
                            "prompt": item.prompt,
                            "width": item.width,
                            "height": item.height,
                            "refs": [req.shared_refs[rid] for rid in item.ref_ids],
                            "bboxes": item.bboxes,
                            "mode": item.mode,
                            "steps": item.steps,
                            "seed": item.seed,
                        }
                        with fleet.fleet_dispatcher.track_klein_in_flight(ip):
                            try:
                                resp = cli.post(f"http://{ip}:{config.BURST_PORT}/image", json=payload, headers=headers)
                            except httpx.TransportError as exc:
                                _handle_retryable(ip, item, attempt, f"Burst worker {ip}: {exc}")
                                return
                        if resp.status_code == 503:
                            _handle_retryable(ip, item, attempt, resp.text or "Burst worker unavailable")
                            return
                        if resp.status_code >= 400:
                            _emit_line({"id": item.id, "ok": False, "error": resp.text[:300]})
                            _mark_done()
                            continue
                        seed_hdr = resp.headers.get("x-seed")
                        ms_hdr = resp.headers.get("x-infer-ms")
                        _emit_line(
                            {
                                "id": item.id,
                                "ok": True,
                                "jpeg_b64": base64.b64encode(resp.content).decode("ascii"),
                                "seed": int(seed_hdr) if seed_hdr and seed_hdr.lstrip("-").isdigit() else (item.seed or 0),
                                "infer_ms": int(ms_hdr) if ms_hdr and ms_hdr.isdigit() else 0,
                            }
                        )
                        _mark_done()

            wait_deadline = time.monotonic() + 180.0
            while _remaining_items() > 0 and not cancel_ev.is_set() and not client_gone_ev.is_set():
                now = time.monotonic()
                if not work_q.empty():
                    ready_ips = fleet.fleet_dispatcher.discover_klein_burst_ips()
                    for ip in ready_ips:
                        if ip_backoff_until.get(ip, 0.0) > now:
                            continue
                        existing = worker_threads.get(ip)
                        if existing is None or not existing.is_alive():
                            t = threading.Thread(target=_burst_worker, args=(ip,), name=f"sketch-{ip}", daemon=True)
                            worker_threads[ip] = t
                            t.start()
                alive = any(t.is_alive() for t in worker_threads.values())
                if not alive and time.monotonic() >= wait_deadline:
                    while not work_q.empty():
                        try:
                            rem, _attempt = work_q.get_nowait()
                        except queue.Empty:
                            break
                        _emit_line({"id": rem.id, "ok": False, "error": "No Klein-ready burst worker available"})
                        _mark_done()
                    break
                time.sleep(0.5 if not alive else 1.5)

            for t in worker_threads.values():
                t.join(timeout=2.0 if client_gone_ev.is_set() else None)
        except Exception as exc:
            logger.exception("sketch-batch producer failed")
            _emit_line({"id": req_id, "ok": False, "error": str(exc)[:300]})
        finally:
            if demand_set:
                total_after = fleet.demand_tracker.set_job(demand_key, 0)
                fleet.burst_scaler.trigger(total_after, fleet.fleet_dispatcher.active_burst_in_flight())

    def _cancel() -> None:
        eng.cancellation_registry.cancel(request_id=req_id, job_id=req_id)
        if not config.KLEIN_ENABLED and config.WORKER_ROLE == "all":
            fleet.fanout_burst_cancel({"job_id": req_id}, authorization)

    def _on_disconnect() -> None:
        logger.info("client disconnected -> cancelling sketch-batch req=%s", req_id)
        _cancel()

    return stream.ndjson_response(
        request=request,
        req_id=req_id,
        cancel_ev=cancel_ev,
        maxsize=64,
        thread_name="sketch-batch-producer",
        producer=_producer,
        on_cancel=_cancel,
        on_disconnect=_on_disconnect,
    )
