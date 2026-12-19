from __future__ import annotations

import logging
import signal
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import Depends, FastAPI, Header, HTTPException, Response

import config
import engine as eng
import fleet
import images
import render
import stream
from schemas import CancelRequest, DemandRequest, EncodeRequest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("rawchunks.video")

draining_event = threading.Event()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    def _on_sigterm(_signum: int, _frame: Any) -> None:
        if not draining_event.is_set():
            draining_event.set()
            logger.info("SIGTERM received on worker[%s] -> /ready=503 draining active shot", config.WORKER_ROLE)

    try:
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _chained_sigterm(signum: int, frame: Any) -> None:
            _on_sigterm(signum, frame)
            if callable(prev_sigterm):
                prev_sigterm(signum, frame)

        signal.signal(signal.SIGTERM, _chained_sigterm)
    except Exception:
        pass

    def _bg_preload() -> None:
        try:
            eng.engine.warm()
        except Exception:
            logger.exception("background preload failed")

    def _bg_scaler() -> None:
        while True:
            time.sleep(10.0)
            try:
                fleet.fleet_dispatcher.reap_stale_burst_ips()
                fleet.fleet_dispatcher.discover_klein_burst_ips()
                desired, _ = fleet.demand_tracker.snapshot()
                fleet.burst_scaler.sync(desired, fleet.fleet_dispatcher.active_burst_in_flight())
            except Exception:
                logger.exception("burst scaler tick failed")

    threading.Thread(target=_bg_preload, name="ltx-preload", daemon=True).start()
    if fleet.burst_scaler.enabled():
        threading.Thread(target=_bg_scaler, name="burst-scaler", daemon=True).start()
    try:
        yield
    finally:
        eng.engine.shutdown()


app = FastAPI(title="Rawchunks LTX-2.5 Blackwell Video Worker", lifespan=_lifespan)
app.include_router(render.router)
app.include_router(images.router)


@app.get("/health")
def health() -> dict[str, object]:
    desired, jobs = fleet.demand_tracker.snapshot()
    free_gb = 0.0
    used_gb = 0.0
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        free_gb = round(free_b / 1e9, 2)
        used_gb = round((total_b - free_b) / 1e9, 2)
    return {
        "ok": True,
        "role": config.WORKER_ROLE,
        "draining": draining_event.is_set(),
        "warmed": eng.engine.warmed,
        "base_loaded": eng.engine.base_loaded,
        "klein_enabled": config.KLEIN_ENABLED,
        "klein_ready": eng.engine.klein_ready,
        "klein_burst_ready": (
            fleet.fleet_dispatcher.cached_klein_burst_ready()
            if config.WORKER_ROLE == "all"
            else (1 if eng.engine.klein_ready else 0)
        ),
        "load_ms": eng.engine.load_ms,
        "cuda": torch.cuda.is_available(),
        "gpus": eng.engine.gpu_count,
        "mode": f"sp{eng.engine.gpu_count}" if eng.engine.gpu_count >= 2 else "single",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vram_used_gb": used_gb,
        "vram_free_gb": free_gb,
        "precision": config.LTX_PRECISION,
        "compile_backend": config.COMPILE_BACKEND,
        "cudagraph": config.USE_CUDAGRAPH,
        "diffvae": config.DIFFVAE_MODE_RAW,
        "default_sampler": config.DEFAULT_SAMPLER,
        "backbone": f"distilled_{config.LTX_PRECISION}",
        "gcs_bucket": config.GCS_BUCKET,
        "gcs_transport": config.GCS_TRANSPORT,
        "burst_ready": len(fleet.fleet_dispatcher.discover_burst_ips()),
        "min_burst": config.MIN_BURST_REPLICAS,
        "max_burst": config.MAX_BURST_REPLICAS,
        "in_flight": fleet.fleet_dispatcher.total_in_flight(),
        "waiting": fleet.fleet_dispatcher.waiting_count(),
        "demand": desired,
        "active_jobs": jobs,
    }


@app.get("/ready")
def ready() -> Response:
    if draining_event.is_set():
        return Response(content='{"ready":false,"draining":true}', media_type="application/json", status_code=503)
    if not eng.engine.base_loaded:
        return Response(content='{"ready":false}', media_type="application/json", status_code=503)
    if config.KLEIN_ENABLED and not eng.engine.klein_ready:
        return Response(content='{"ready":false,"klein_ready":false}', media_type="application/json", status_code=503)
    if eng.engine.mgpu is not None and not eng.engine.mgpu.is_alive:
        return Response(content='{"ready":false}', media_type="application/json", status_code=503)
    return Response(content='{"ready":true}', media_type="application/json", status_code=200)


@app.post("/warm", dependencies=[Depends(stream.require_auth)])
def warm(hold_ms: int = 0) -> dict[str, object]:
    return eng.engine.warm(hold_ms=hold_ms)


@app.post("/demand", dependencies=[Depends(stream.require_auth)])
def set_demand(req: DemandRequest) -> dict[str, object]:
    total = fleet.demand_tracker.set_job(req.job_id, req.desired, req.ttl_sec)
    fleet.burst_scaler.trigger(total, fleet.fleet_dispatcher.active_burst_in_flight())
    return {"ok": True, "desired": total, "burst_ready": len(fleet.fleet_dispatcher.discover_burst_ips())}


@app.post("/cancel", dependencies=[Depends(stream.require_auth)])
def cancel_jobs(
    req: CancelRequest,
    authorization: str | None = Header(default=None),
    x_internal_direct: str | None = Header(default=None),
) -> dict[str, object]:
    matched = eng.cancellation_registry.cancel(
        request_id=req.request_id,
        job_id=req.job_id,
        song_id=req.song_id,
        all_jobs=req.all,
    )
    if config.WORKER_ROLE == "all" and x_internal_direct != "1":
        fleet.fanout_burst_cancel(req.model_dump(), authorization)
    logger.info(
        "cancel[%s] req=%s job=%s song=%s all=%s matched=%d",
        config.WORKER_ROLE,
        req.request_id,
        req.job_id,
        req.song_id,
        req.all,
        matched,
    )
    return {"ok": True, "matched": matched}


@app.get("/metrics/demand")
def metrics_demand() -> dict[str, object]:
    desired, jobs = fleet.demand_tracker.snapshot()
    return {"desired": desired, "active_jobs": jobs, "burst_ready": len(fleet.fleet_dispatcher.discover_burst_ips())}


@app.get("/negative-embed", dependencies=[Depends(stream.require_auth)])
def negative_embed() -> dict[str, object]:
    eng.engine._ensure_base_loaded()
    return {"neg_prompt_embeds_b64": eng.engine.neg_embeds_b64}


@app.get("/embed/{embed_id}", dependencies=[Depends(stream.require_auth)])
def get_embed(embed_id: str) -> Response:
    data = eng.embed_cache.get_bytes(embed_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Prompt embedding not found")
    return Response(content=data, media_type="application/octet-stream")


@app.post("/encode", dependencies=[Depends(stream.require_auth)])
def encode_batch(req: EncodeRequest) -> dict[str, object]:
    t0 = time.monotonic()
    embed_ids, cached_hits = eng.ensure_prompt_embeds_batch(req.prompts)
    out: dict[str, object] = {
        "embed_ids": embed_ids,
        "count": len(embed_ids),
        "cached_hits": cached_hits,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
    }
    if req.inline:
        out["embeds"] = [eng.embed_cache.get(eid) for eid in embed_ids]
    return out
