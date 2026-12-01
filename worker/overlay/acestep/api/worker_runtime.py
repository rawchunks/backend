"""Durable singleton queue orchestration and graceful GPU drain."""
from __future__ import annotations
import asyncio
import os
import sys
import time
from contextlib import suppress
import redis
from acestep.api.jobs.durable import LeaseLost
from acestep.api.jobs.worker_loops import process_queue_item,run_job_store_cleanup_loop

_TRANSIENT_ERRORS = (redis.RedisError, OSError, TimeoutError, ConnectionError)

def _fatal(queue, reason: BaseException):
    print(f"[Worker Runtime] Fatal lease/queue loss: {type(reason).__name__}: {reason}", file=sys.stderr, flush=True)
    queue.fatal_lease_loss()

async def _heartbeat(queue):
    last_ok = time.monotonic()
    backoff = 0.5
    interval = queue.lease_ms / 3000.0
    deadline_window = (queue.lease_ms / 1000.0) * 0.85
    try:
        while True:
            await asyncio.sleep(interval if backoff == 0.5 else backoff)
            try:
                await asyncio.to_thread(queue.renew)
                last_ok = time.monotonic()
                backoff = 0.5
            except LeaseLost as exc:
                _fatal(queue, exc)
            except _TRANSIENT_ERRORS as exc:
                elapsed = time.monotonic() - last_ok
                print(
                    f"[Worker Runtime] Transient Valkey heartbeat error ({elapsed:.1f}s/{deadline_window:.1f}s): {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if elapsed >= deadline_window:
                    _fatal(queue, exc)
                backoff = min(backoff * 2.0, 4.0)
    except (asyncio.CancelledError, SystemExit): raise
    except BaseException as exc: _fatal(queue, exc)

async def _execute_claimed_item(identifier,payload,*,app_state,store,run_one_job,cleanup_job_temp_files):
    if payload['kind'] == 'training':
        from acestep.api.training import execute_training_job
        async def run(identifier,req): await execute_training_job(app_state,store,identifier,req)
        req = payload['request']
    elif payload['kind'] == 'separate':
        from acestep.api.http.separate import execute_separation_job
        async def run(identifier,req): await execute_separation_job(app_state,store,identifier,req)
        req = payload['request']
    else:
        from acestep.api.http.release_task_models import GenerateMusicRequest
        run = run_one_job; req = GenerateMusicRequest(**payload['request'])
    processing = asyncio.create_task(process_queue_item(identifier,req,app_state,store,run,cleanup_job_temp_files))
    try:
        await asyncio.shield(processing)
    except asyncio.CancelledError:
        await asyncio.shield(processing)
        raise

async def _execute_job_by_id(job_id,*,app_state,store,run_one_job,cleanup_job_temp_files):
    queue = app_state.job_queue
    if not hasattr(queue, 'claim_by_id'):
        return False
    item = await asyncio.to_thread(queue.claim_by_id, job_id)
    if item is None:
        return False
    identifier, payload = item
    await _execute_claimed_item(identifier,payload,app_state=app_state,store=store,run_one_job=run_one_job,cleanup_job_temp_files=cleanup_job_temp_files)
    return True

async def _queue_worker_loop(*,app_state,store,run_one_job,cleanup_job_temp_files):
    queue = app_state.job_queue
    backoff = 0.5
    try:
        while True:
            try:
                item = await asyncio.to_thread(queue.claim)
                backoff = 0.5
            except LeaseLost as exc:
                _fatal(queue, exc)
            except _TRANSIENT_ERRORS as exc:
                print(
                    f"[Worker Runtime] Transient Valkey claim error, retrying in {backoff:.1f}s: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 4.0)
                continue
            if item is None:
                await asyncio.sleep(.02); continue
            identifier,payload = item
            await _execute_claimed_item(identifier,payload,app_state=app_state,store=store,run_one_job=run_one_job,cleanup_job_temp_files=cleanup_job_temp_files)
    except (asyncio.CancelledError, SystemExit): raise
    except BaseException as exc: _fatal(queue, exc)
def start_worker_tasks(*,app_state,store,worker_count,run_one_job,cleanup_job_temp_files,cleanup_interval_seconds):
    if worker_count < 1 or os.getenv('ACESTEP_API_WORKERS','1') != '1':
        raise RuntimeError('Durable GPU scheduling requires one worker and one executor')
    queue = app_state.job_queue
    if not queue.acquire(): raise RuntimeError('Another GPU executor owns the Valkey lease')
    app_state.execute_job_by_id = lambda job_id: _execute_job_by_id(
        job_id, app_state=app_state, store=store, run_one_job=run_one_job, cleanup_job_temp_files=cleanup_job_temp_files
    )
    http_execution = os.getenv('ACESTEP_HTTP_EXECUTION', '').lower() in ('1', 'true', 'yes') or bool(os.getenv('K_SERVICE'))
    workers = [] if http_execution else [
        asyncio.create_task(_queue_worker_loop(app_state=app_state,store=store,run_one_job=run_one_job,cleanup_job_temp_files=cleanup_job_temp_files))
        for _ in range(worker_count)
    ]
    app_state.lease_heartbeat = asyncio.create_task(_heartbeat(queue))
    cleanup = asyncio.create_task(run_job_store_cleanup_loop(store,cleanup_interval_seconds))
    app_state.worker_tasks=workers;app_state.cleanup_task=cleanup;app_state.durable_queue=queue
    return workers,cleanup
async def stop_worker_tasks(*,workers,cleanup_task,executor):
    cleanup_task.cancel()
    for worker in workers: worker.cancel()
    await asyncio.gather(*workers,cleanup_task,return_exceptions=True)
    executor.shutdown(wait=True,cancel_futures=True)
async def stop_durable_runtime(app_state):
    app_state.lease_heartbeat.cancel()
    with suppress(asyncio.CancelledError): await app_state.lease_heartbeat
    await asyncio.to_thread(app_state.durable_queue.release)
