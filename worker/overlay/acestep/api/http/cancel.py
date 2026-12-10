"""Cooperative job cancellation registry, per-step context checks, and HTTP routes (<1s abort)."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import logging
from threading import Event, Lock, Thread
import time
from typing import Any, Callable, Dict, Iterator, Optional

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel

_log = logging.getLogger(__name__)


class JobCancelledError(RuntimeError):
    """Raised inside worker execution when a job is cooperatively cancelled."""


class CancelRequest(BaseModel):
    job_id: Optional[str] = None
    task_id: Optional[str] = None


_CANCEL_LOCK = Lock()
_MAX_CANCELLED_JOBS = 10_000
_CANCELLED_JOBS: "OrderedDict[str, float]" = OrderedDict()
_CANCEL_TTL_SECONDS = 3600
_DEFAULT_REMOTE_POLL_INTERVAL_SEC = 0.05
_ACTIVE_CANCEL_CHECK: ContextVar[Optional[Callable[[], bool]]] = ContextVar(
    "acestep_active_cancel_check",
    default=None,
)


def _record_cancelled_local(job_id: str) -> None:
    if not job_id:
        return
    with _CANCEL_LOCK:
        _CANCELLED_JOBS[job_id] = time.monotonic()
        _CANCELLED_JOBS.move_to_end(job_id)
        while len(_CANCELLED_JOBS) > _MAX_CANCELLED_JOBS:
            _CANCELLED_JOBS.popitem(last=False)


def _cancel_key(job_id: str) -> str:
    return f"worker:cancel:{job_id}"


def _is_cancelled_local(job_id: str) -> bool:
    if not job_id:
        return False
    with _CANCEL_LOCK:
        if job_id in _CANCELLED_JOBS:
            _CANCELLED_JOBS.move_to_end(job_id)
            return True
        return False


def is_cancelled(store: Any, job_id: str) -> bool:
    """Return True if *job_id* has been cancelled locally or via shared Valkey."""
    if not job_id:
        return False
    if _is_cancelled_local(job_id):
        return True
    client = getattr(store, "client", None)
    if client is not None:
        try:
            if client.exists(_cancel_key(job_id)):
                _record_cancelled_local(job_id)
                return True
        except Exception as exc:
            _log.warning("Valkey cancel status lookup failed for %s: %s", job_id, exc)
    return False


def is_job_cancelled(job_id: str, store: Any = None) -> bool:
    """Return True if *job_id* has been cancelled (convenience signature)."""
    return is_cancelled(store, job_id)


@contextmanager
def cancel_context(
    store: Any,
    job_id: str,
    *,
    poll_interval_sec: float = _DEFAULT_REMOTE_POLL_INTERVAL_SEC,
) -> Iterator[Callable[[], bool]]:
    """Bind a non-blocking O(1) cancellation predicate for active DiT/LM/VAE execution.

    Hot-loop ``_check()`` calls strictly inspect the in-process cancelled registry
    (0 network I/O on the CUDA/GPU thread). When a shared Valkey client is attached,
    a lightweight background daemon thread polls ``worker:cancel:<job_id>`` every
    ``poll_interval_sec`` and mirrors remote cancellation into the local registry.
    """
    clean_id = (job_id or "").strip()
    interval = max(0.005, float(poll_interval_sec))
    stop_event = Event()
    client = getattr(store, "client", None) if clean_id else None

    if clean_id and client is not None and not _is_cancelled_local(clean_id):
        cancel_key = _cancel_key(clean_id)

        def _watch_remote() -> None:
            while not stop_event.is_set() and not _is_cancelled_local(clean_id):
                try:
                    if client.exists(cancel_key):
                        _record_cancelled_local(clean_id)
                        return
                except Exception as exc:
                    _log.warning("Background Valkey cancel poll failed for %s: %s", clean_id, exc)
                if stop_event.wait(interval):
                    return

        watcher = Thread(
            target=_watch_remote,
            name=f"cancel-watch-{clean_id[:16]}",
            daemon=True,
        )
        watcher.start()

    def _check() -> bool:
        if not clean_id:
            return False
        return _is_cancelled_local(clean_id)

    token = _ACTIVE_CANCEL_CHECK.set(_check)
    try:
        yield _check
    finally:
        stop_event.set()
        _ACTIVE_CANCEL_CHECK.reset(token)


def is_active_job_cancelled() -> bool:
    """Return True if the active thread/context job has been cancelled."""
    checker = _ACTIVE_CANCEL_CHECK.get()
    return bool(checker()) if checker is not None else False


def check_active_job_cancelled() -> None:
    """Raise ``JobCancelledError`` immediately if the active job was cancelled."""
    if is_active_job_cancelled():
        raise JobCancelledError("Cancelled by user")


def clear_cancelled(job_id: str) -> None:
    if not job_id:
        return
    with _CANCEL_LOCK:
        _CANCELLED_JOBS.pop(job_id, None)


def _mark_failed_cross_namespace(store: Any, job_id: str, namespaces: set[str]) -> None:
    """Fail a cancelled queued job in whichever worker namespace hash holds its record."""
    local_ns = getattr(store, "namespace", "worker")
    client = getattr(store, "client", None)
    if client is not None:
        for ns in namespaces:
            if ns == local_ns:
                continue
            try:
                if client.hexists(f"{ns}:jobs", job_id):
                    from acestep.api.jobs.store import _JobStore

                    sibling = _JobStore(client=client, namespace=ns)
                    sibling.mark_failed(job_id, "Cancelled by user")
            except Exception as exc:
                _log.warning("Failed to mark cancelled job %s failed in namespace %s: %s", job_id, ns, exc)
    try:
        store.mark_failed(job_id, "Cancelled by user")
    except Exception as exc:
        _log.warning("Failed to mark cancelled job %s failed in local store: %s", job_id, exc)


def mark_cancelled(store: Any, job_id: str) -> Dict[str, Any]:
    """Cooperatively cancel a queued or running job and remove it from pending queues."""
    clean_id = (job_id or "").strip()
    if not clean_id:
        raise HTTPException(400, "job_id is required")

    _record_cancelled_local(clean_id)

    client = getattr(store, "client", None)
    if client is not None:
        try:
            client.set(_cancel_key(clean_id), "1", ex=_CANCEL_TTL_SECONDS)
        except Exception as exc:
            _log.warning("Failed to persist Valkey cancel flag for %s: %s", clean_id, exc)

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
            except Exception as exc:
                _log.warning("Failed to remove cancelled job %s from %s queue: %s", clean_id, ns, exc)
        _mark_failed_cross_namespace(store, clean_id, namespaces)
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
        return wrap_response(await asyncio.to_thread(mark_cancelled, store, job_id))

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
        return wrap_response(await asyncio.to_thread(mark_cancelled, store, target))
