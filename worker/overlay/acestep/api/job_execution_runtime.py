"""Async job execution runtime helper for API queue workers."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock
import time
import traceback
from typing import Any, Awaitable, Callable
from acestep.api.gpu import run_gpu, lora_job_context, ensure_threadsafe_handlers
from acestep.api.http.cancel import (
    JobCancelledError,
    cancel_context,
    clear_cancelled,
    is_cancelled,
)
from acestep.api.media import cache_audio_file, cache_audio_files
from acestep.inference import audio_saved_hook_context


async def run_one_job_runtime(
    *,
    app_state: Any,
    store: Any,
    job_id: str,
    req: Any,
    ensure_models_initialized_fn: Callable[[Any], Awaitable[None]],
    select_generation_handler_fn: Callable[..., tuple[Any, str]],
    get_model_name: Callable[[str], str],
    build_blocking_result_fn: Callable[[Any, str], dict[str, Any]],
    update_progress_job_cache_fn: Callable[..., None],
    update_terminal_job_cache_fn: Callable[..., None],
    map_status: Callable[[str], str],
    result_key_prefix: str,
    result_expire_seconds: int,
    log_fn: Callable[[str], None] = print,
) -> None:
    """Execute one queued job end-to-end with success/failure cache updates.

    Args:
        app_state: FastAPI app state object.
        store: Job store/cache facade.
        job_id: Current job identifier.
        req: Generation request object.
        ensure_models_initialized_fn: Async startup-guard callback.
        select_generation_handler_fn: Handler selection callback.
        get_model_name: Model-name resolver callback.
        build_blocking_result_fn: Blocking generation callback.
        update_progress_job_cache_fn: Local cache progress updater.
        update_terminal_job_cache_fn: Local cache terminal updater.
        map_status: Status mapping callback.
        result_key_prefix: Result key namespace prefix.
        result_expire_seconds: Result cache expiration window.
        log_fn: Logging callback.
    """

    job_store = app_state.job_store
    executor = app_state.executor

    from acestep.api.adapters import prepare_job_adapter
    if await asyncio.to_thread(is_cancelled, job_store, job_id):
        await asyncio.to_thread(job_store.mark_failed, job_id, "Cancelled by user")
        clear_cancelled(job_id)
        return
    await ensure_models_initialized_fn(app_state)
    await prepare_job_adapter(app_state, req)
    if await asyncio.to_thread(is_cancelled, job_store, job_id):
        await asyncio.to_thread(job_store.mark_failed, job_id, "Cancelled by user")
        clear_cancelled(job_id)
        return
    await asyncio.to_thread(job_store.mark_running, job_id)
    update_progress_job_cache_fn(
        app_state=app_state,
        store=store,
        job_id=job_id,
        progress=0.01,
        stage="running",
        map_status=map_status,
        result_key_prefix=result_key_prefix,
        result_expire_seconds=result_expire_seconds,
    )

    # Fallback for the finally-block below; _blocking_generate replaces it.
    selected_handler = getattr(app_state, "handler", None)

    # Overlap per-take GCS/Valkey audio staging with remaining WAV encodes in inference.py.
    upload_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix=f"job-upload-{job_id[:8]}")
    upload_lock = Lock()
    submitted_uploads: set[str] = set()
    upload_futures: list[Future[Any]] = []

    def _on_audio_saved(saved_path: str) -> None:
        if not saved_path:
            return
        with upload_lock:
            if saved_path in submitted_uploads:
                return
            submitted_uploads.add(saved_path)
            upload_futures.append(upload_pool.submit(cache_audio_file, job_store, saved_path))

    def _drain_pending_uploads(raw_paths: list[Any]) -> None:
        remaining = []
        with upload_lock:
            pending_futs = list(upload_futures)
            already = set(submitted_uploads)
        for path in raw_paths:
            if path and str(path) not in already:
                remaining.append(path)
        if remaining:
            cache_audio_files(job_store, remaining)
        for fut in pending_futs:
            try:
                fut.result()
            except Exception as upload_exc:
                log_fn(f"[API Server] Warning: Async audio upload failed for {job_id}: {upload_exc}")

    def _blocking_generate() -> dict[str, Any]:
        # Selection may load a model on demand (download + init, blocking for
        # seconds to minutes), so it runs here in the executor thread — never
        # on the event loop.
        nonlocal selected_handler
        selected_handler, selected_model_name = select_generation_handler_fn(
            app_state=app_state,
            requested_model=req.model,
            get_model_name=get_model_name,
            job_id=job_id,
            log_fn=log_fn,
        )
        ensure_threadsafe_handlers(app_state, selected_handler)
        try:
            job_store.update_progress(job_id, 0.15, stage="preparing_inputs")
            update_progress_job_cache_fn(
                app_state=app_state,
                store=store,
                job_id=job_id,
                progress=0.15,
                stage="preparing_inputs",
                map_status=map_status,
                result_key_prefix=result_key_prefix,
                result_expire_seconds=result_expire_seconds,
            )
        except Exception:
            pass
        if is_cancelled(job_store, job_id):
            raise JobCancelledError("Cancelled by user")
        with cancel_context(job_store, job_id):
            with lora_job_context(selected_handler, req, app_state=app_state, defer_to_diffusion=True):
                with audio_saved_hook_context(_on_audio_saved):
                    try:
                        result = build_blocking_result_fn(selected_handler, selected_model_name)
                    except JobCancelledError:
                        raise
                    except Exception:
                        if is_cancelled(job_store, job_id):
                            raise JobCancelledError("Cancelled by user")
                        raise
        if is_cancelled(job_store, job_id):
            raise JobCancelledError("Cancelled by user")
        return result

    t0 = time.time()
    try:
        loop = asyncio.get_running_loop()
        if (
            getattr(req, "src_audio_path", None)
            or getattr(req, "reference_audio_path", None)
            or getattr(req, "source_repaint_latents", None)
        ):
            from acestep.core.generation.handler.io_audio import resolve_job_audio_inputs
            await asyncio.to_thread(resolve_job_audio_inputs, req, job_store)
        if await asyncio.to_thread(is_cancelled, job_store, job_id):
            raise JobCancelledError("Cancelled by user")
        result = await run_gpu(app_state, _blocking_generate, shared=True)
        if await asyncio.to_thread(is_cancelled, job_store, job_id):
            raise JobCancelledError("Cancelled by user")
        raw_paths = (result.get("raw_audio_paths") or []) if isinstance(result, dict) else []
        await asyncio.to_thread(_drain_pending_uploads, raw_paths)
        await asyncio.to_thread(job_store.mark_succeeded, job_id, result)
        update_terminal_job_cache_fn(
            app_state=app_state,
            store=store,
            job_id=job_id,
            result=result,
            status="succeeded",
            map_status=map_status,
            result_key_prefix=result_key_prefix,
            result_expire_seconds=result_expire_seconds,
        )
    except JobCancelledError:
        log_fn(f"[API Server] Job {job_id} CANCELLED by user")
        await asyncio.to_thread(job_store.mark_failed, job_id, "Cancelled by user")
        update_terminal_job_cache_fn(
            app_state=app_state,
            store=store,
            job_id=job_id,
            result=None,
            status="failed",
            map_status=map_status,
            result_key_prefix=result_key_prefix,
            result_expire_seconds=result_expire_seconds,
        )
    except Exception as exc:
        error_traceback = traceback.format_exc()
        log_fn(f"[API Server] Job {job_id} FAILED: {exc}")
        log_fn(f"[API Server] Traceback:\n{error_traceback}")
        await asyncio.to_thread(job_store.mark_failed, job_id, error_traceback)
        update_terminal_job_cache_fn(
            app_state=app_state,
            store=store,
            job_id=job_id,
            result=None,
            status="failed",
            map_status=map_status,
            result_key_prefix=result_key_prefix,
            result_expire_seconds=result_expire_seconds,
        )
    finally:
        upload_pool.shutdown(wait=False)
        clear_cancelled(job_id)
        try:
            if getattr(selected_handler, "offload_to_cpu", False) and hasattr(selected_handler, "_empty_cache"):
                await run_gpu(app_state, selected_handler._empty_cache)
            elif getattr(selected_handler, "offload_to_cpu", False):
                import torch

                if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
        except Exception as cleanup_exc:
            log_fn(f"[API Server] Warning: Post-job cache cleanup skipped for {job_id}: {cleanup_exc}")
        dt = max(0.0, time.time() - t0)
        async with app_state.stats_lock:
            app_state.recent_durations.append(dt)
            if app_state.recent_durations:
                app_state.avg_job_seconds = sum(app_state.recent_durations) / len(
                    app_state.recent_durations
                )
