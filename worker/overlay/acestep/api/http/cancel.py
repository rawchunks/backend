"""Cooperative job cancellation registry and HTTP routes (<1s abort)."""
from __future__ import annotations

from threading import Lock
from typing import Any, Callable, Dict, Optional

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel


class JobCancelledError(RuntimeError):
    """Raised inside worker execution when a job is cooperatively cancelled."""


class CancelRequest(BaseModel):
    job_id: Optional[str] = None
    task_id: Optional[str] = None


_CANCEL_LOCK = Lock()
_CANCELLED_JOBS: set[str] = set()
_CANCEL_TTL_SECONDS = 3600


def _cancel_key(job_id: str) -> str:
    return f"worker:cancel:{job_id}"


def is_cancelled(store: Any, job_id: str) -> bool:
    """Return True if *job_id* has been cancelled locally or via shared Valkey."""
    if not job_id:
        return False
    with _CANCEL_LOCK:
        if job_id in _CANCELLED_JOBS:
            return True
    client = getattr(store, "client", None)
    if client is not None:
        try:
            if client.exists(_cancel_key(job_id)):
                with _CANCEL_LOCK:
                    _CANCELLED_JOBS.add(job_id)
                return True
        except Exception:
            pass
    return False


def clear_cancelled(job_id: str) -> None:
    if not job_id:
        return
    with _CANCEL_LOCK:
        _CANCELLED_JOBS.discard(job_id)


def mark_cancelled(store: Any, job_id: str) -> Dict[str, Any]:
    """Cooperatively cancel a queued or running job and remove it from pending queues."""
    clean_id = (job_id or "").strip()
    if not clean_id:
        raise HTTPException(400, "job_id is required")

    with _CANCEL_LOCK:
        _CANCELLED_JOBS.add(clean_id)

    client = getattr(store, "client", None)
    if client is not None:
        try:
            client.set(_cancel_key(clean_id), "1", ex=_CANCEL_TTL_SECONDS)
        except Exception:
            pass

    record = store.get(clean_id) if store is not None else None
    if record is None:
        return {
            "job_id": clean_id,
            "task_id": clean_id,
            "status": "cancelled",
            "cancelled": True,
            "found": False,
        }

    if record.status in ("succeeded", "failed"):
        return {
            "job_id": clean_id,
            "task_id": clean_id,
            "status": record.status,
            "cancelled": False,
            "already_terminal": True,
            "found": True,
        }

    # Remove queued jobs from pending lists across worker namespaces so they never start.
    if client is not None and record.status == "queued":
        namespaces = {getattr(store, "namespace", "worker")}
        if getattr(store, "namespace", "").startswith("worker"):
            namespaces.update(("worker", "worker:turbo", "worker:sft", "worker:base"))
        for ns in namespaces:
            try:
                client.lrem(f"{ns}:pending", 0, clean_id)
                client.hdel(f"{ns}:requests", clean_id)
            except Exception:
                pass
        try:
            store.mark_failed(clean_id, "Cancelled by user")
        except Exception:
            pass
        return {
            "job_id": clean_id,
            "task_id": clean_id,
            "status": "cancelled",
            "cancelled": True,
            "immediate": True,
            "found": True,
        }

    # Running job: cancellation flag aborts cooperatively at next step/stage boundary.
    return {
        "job_id": clean_id,
        "task_id": clean_id,
        "status": "cancelling",
        "cancelled": True,
        "immediate": False,
        "found": True,
    }


def register_cancel_route(
    app: Any,
    verify_api_key: Callable[..., Any],
    wrap_response: Callable[..., Dict[str, Any]],
    store: Any,
) -> None:
    """Register cooperative job cancellation endpoints."""

    @app.post("/cancel/{job_id}")
    @app.post("/v1/cancel/{job_id}")
    async def cancel_job_by_path(
        job_id: str,
        _: None = Depends(verify_api_key),
    ):
        return wrap_response(mark_cancelled(store, job_id))

    @app.post("/cancel")
    @app.post("/v1/cancel")
    async def cancel_job_by_body(
        req: CancelRequest,
        request: Request,
        _: None = Depends(verify_api_key),
    ):
        _ = request
        target = (req.job_id or req.task_id or "").strip()
        if not target:
            raise HTTPException(400, "job_id or task_id is required")
        return wrap_response(mark_cancelled(store, target))
