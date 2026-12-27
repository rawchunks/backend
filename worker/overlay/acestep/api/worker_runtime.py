"""Durable singleton queue orchestration and graceful GPU drain."""
from __future__ import annotations
import asyncio
import json
import os
import sys
import threading
import time
from contextlib import suppress
import redis
from acestep.api.jobs.durable import LeaseLost
from acestep.api.jobs.worker_loops import process_queue_item,run_job_store_cleanup_loop

_TRANSIENT_ERRORS = (redis.RedisError, OSError, TimeoutError, ConnectionError)
_UTILITY_JOB_KINDS = frozenset({"separate", "voice_clean", "voice_swap", "voice_instant", "synth_render"})


def resolve_job_lane(kind: str | None) -> str:
    """Classify a queued job into the bounded 'utility' or 'generation' GPU lane."""
    return "utility" if str(kind or "").strip().lower() in _UTILITY_JOB_KINDS else "generation"


def get_lane_semaphore(app_state, kind: str | None) -> asyncio.Semaphore:
    """Return the bounded asyncio.Semaphore for the given job kind (4 gen / 4 utility by default)."""
    lane = resolve_job_lane(kind)
    attr = "utility_lane_semaphore" if lane == "utility" else "gen_lane_semaphore"
    limit_attr = "utility_lane_limit" if lane == "utility" else "gen_lane_limit"
    env_key = "ACESTEP_UTILITY_LANE_LIMIT" if lane == "utility" else "ACESTEP_GEN_LANE_LIMIT"
    cur_loop = asyncio.get_running_loop()
    bound_loop = getattr(app_state, "_lane_semaphores_loop", None)
    sem = getattr(app_state, attr, None)
    if sem is None or (bound_loop is not None and bound_loop is not cur_loop):
        gen_lim = max(1, int(getattr(app_state, "gen_lane_limit", 0) or os.getenv("ACESTEP_GEN_LANE_LIMIT", "4")))
        util_lim = max(1, int(getattr(app_state, "utility_lane_limit", 0) or os.getenv("ACESTEP_UTILITY_LANE_LIMIT", "4")))
        app_state.gen_lane_limit = gen_lim
        app_state.utility_lane_limit = util_lim
        app_state.gen_lane_semaphore = asyncio.Semaphore(gen_lim)
        app_state.utility_lane_semaphore = asyncio.Semaphore(util_lim)
        app_state._lane_semaphores_loop = cur_loop
        sem = getattr(app_state, attr)
    elif bound_loop is None:
        app_state._lane_semaphores_loop = cur_loop
    return sem

def _fatal(queue, reason: BaseException):
    print(f"[Worker Runtime] Fatal lease/queue loss: {type(reason).__name__}: {reason}", file=sys.stderr, flush=True)
    queue.fatal_lease_loss()

def _heartbeat_thread_loop(queue, stop_event: threading.Event, *, http_execution: bool):
    """Dedicated daemon-thread Valkey lease heartbeat immune to asyncio/threadpool starvation."""
    last_ok = time.monotonic()
    backoff = 0.5
    while not stop_event.is_set():
        lease_ms = max(100, int(getattr(queue, "lease_ms", 180000)))
        interval = min(15.0, max(0.05, lease_ms / 6000.0))
        deadline_window = (lease_ms / 1000.0) * 0.85
        wait_sec = interval if backoff == 0.5 else backoff
        if stop_event.wait(wait_sec):
            break
        try:
            queue.renew()
            last_ok = time.monotonic()
            backoff = 0.5
        except LeaseLost as exc:
            if http_execution:
                print(
                    f"[Worker Runtime] Lease missed in HTTP execution mode ({exc}); re-acquiring without exit",
                    file=sys.stderr,
                    flush=True,
                )
                try:
                    if queue.acquire():
                        last_ok = time.monotonic()
                        backoff = 0.5
                        continue
                except BaseException as re_exc:
                    print(
                        f"[Worker Runtime] Lease re-acquire retry pending: {re_exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                backoff = min(backoff * 2.0, 4.0)
            else:
                _fatal(queue, exc)
                return
        except _TRANSIENT_ERRORS as exc:
            elapsed = time.monotonic() - last_ok
            print(
                f"[Worker Runtime] Transient Valkey heartbeat error ({elapsed:.1f}s/{deadline_window:.1f}s): {exc}",
                file=sys.stderr,
                flush=True,
            )
            if not http_execution and elapsed >= deadline_window:
                _fatal(queue, exc)
                return
            backoff = min(backoff * 2.0, 4.0)
        except BaseException as exc:
            if http_execution:
                print(
                    f"[Worker Runtime] Unexpected heartbeat error in HTTP execution mode: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                backoff = min(backoff * 2.0, 4.0)
            else:
                _fatal(queue, exc)
                return

async def _heartbeat(queue):
    from acestep.api.role import is_http_execution
    http_execution = is_http_execution()
    last_ok = time.monotonic()
    backoff = 0.5
    interval = min(15.0, queue.lease_ms / 3000.0)
    deadline_window = (queue.lease_ms / 1000.0) * 0.85
    try:
        while True:
            await asyncio.sleep(interval if backoff == 0.5 else backoff)
            try:
                await asyncio.to_thread(queue.renew)
                last_ok = time.monotonic()
                backoff = 0.5
            except LeaseLost as exc:
                if http_execution:
                    print(
                        f"[Worker Runtime] Lease missed in HTTP execution mode ({exc}); re-acquiring without exit",
                        file=sys.stderr,
                        flush=True,
                    )
                    with suppress(Exception):
                        if await asyncio.to_thread(queue.acquire):
                            last_ok = time.monotonic()
                            backoff = 0.5
                            continue
                    backoff = min(backoff * 2.0, 4.0)
                else:
                    _fatal(queue, exc)
            except _TRANSIENT_ERRORS as exc:
                elapsed = time.monotonic() - last_ok
                print(
                    f"[Worker Runtime] Transient Valkey heartbeat error ({elapsed:.1f}s/{deadline_window:.1f}s): {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if not http_execution and elapsed >= deadline_window:
                    _fatal(queue, exc)
                backoff = min(backoff * 2.0, 4.0)
    except (asyncio.CancelledError, SystemExit): raise
    except BaseException as exc:
        if not http_execution:
            _fatal(queue, exc)

def _peek_job_kind(queue, store, job_id: str) -> tuple[bool, bool, str | None]:
    """Peek a job's kind from Valkey `requests` hash without claiming it.

    Returns ``(exists, kind_known, kind)``:
    - ``(False, True, None)`` when Valkey `requests` has no entry (already claimed/acked or unknown).
    - ``(True, True, kind)`` when Valkey `requests` has a valid JSON payload.
    - ``(True, False, None)`` when the store stub does not expose ``client.hget``.
    """
    client = getattr(store, "client", None)
    hget = getattr(client, "hget", None) if client is not None else None
    if not callable(hget):
        return True, False, None
    keys = getattr(queue, "keys", None)
    if isinstance(keys, (list, tuple)) and len(keys) > 1:
        req_key = keys[1]
    else:
        key_fn = getattr(store, "key", None)
        if not callable(key_fn):
            return True, False, None
        req_key = key_fn("requests")
    raw = hget(req_key, job_id)
    if raw is None:
        return False, True, None
    try:
        payload = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
    except Exception:
        return True, False, None
    if isinstance(payload, dict):
        return True, True, payload.get("kind")
    return True, True, None


async def _execute_claimed_item(
    identifier,
    payload,
    *,
    app_state,
    store,
    run_one_job,
    cleanup_job_temp_files,
    already_in_lane: bool = False,
):
    kind = payload.get('kind') if isinstance(payload, dict) else None
    if kind == 'training':
        from acestep.api.trainer import execute_training_job
        async def run(identifier,req): await execute_training_job(app_state,store,identifier,req)
        req = payload['request']
    elif kind == 'separate':
        from acestep.api.http.separate import execute_separation_job
        async def run(identifier,req): await execute_separation_job(app_state,store,identifier,req)
        req = payload['request']
    elif kind == 'voice_clean':
        from acestep.api.http.clean import execute_clean_job
        async def run(identifier,req): await execute_clean_job(app_state,store,identifier,req)
        req = payload['request']
    elif kind == 'voice_swap':
        from acestep.api.http.swap import execute_swap_job
        async def run(identifier,req): await execute_swap_job(app_state,store,identifier,req,oneshot=False)
        req = payload['request']
    elif kind == 'voice_instant':
        from acestep.api.http.swap import execute_swap_job
        async def run(identifier,req): await execute_swap_job(app_state,store,identifier,req,oneshot=True)
        req = payload['request']
    else:
        from acestep.api.http.release_task_models import GenerateMusicRequest
        run = run_one_job; req = GenerateMusicRequest(**payload['request'])
    if already_in_lane:
        await process_queue_item(identifier, req, app_state, store, run, cleanup_job_temp_files)
    else:
        lane_sem = get_lane_semaphore(app_state, kind)
        async with lane_sem:
            await process_queue_item(identifier, req, app_state, store, run, cleanup_job_temp_files)

async def _execute_job_by_id(job_id,*,app_state,store,run_one_job,cleanup_job_temp_files):
    queue = app_state.job_queue
    if not hasattr(queue, 'claim_by_id'):
        return False
    exists, kind_known, peeked_kind = await asyncio.to_thread(_peek_job_kind, queue, store, job_id)
    if not exists:
        return False
    if kind_known:
        lane_sem = get_lane_semaphore(app_state, peeked_kind)
        async with lane_sem:
            item = await asyncio.to_thread(queue.claim_by_id, job_id)
            if item is None:
                return False
            identifier, payload = item
            actual_kind = payload.get('kind') if isinstance(payload, dict) else None
            same_lane = resolve_job_lane(actual_kind) == resolve_job_lane(peeked_kind)
            await _execute_claimed_item(
                identifier,
                payload,
                app_state=app_state,
                store=store,
                run_one_job=run_one_job,
                cleanup_job_temp_files=cleanup_job_temp_files,
                already_in_lane=same_lane,
            )
            return True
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
            task = asyncio.create_task(
                _execute_claimed_item(
                    identifier,
                    payload,
                    app_state=app_state,
                    store=store,
                    run_one_job=run_one_job,
                    cleanup_job_temp_files=cleanup_job_temp_files,
                )
            )
            try:
                await asyncio.wait({task})
                task.result()
            except asyncio.CancelledError:
                await asyncio.wait({task})
                with suppress(Exception):
                    task.result()
                raise
    except (asyncio.CancelledError, SystemExit): raise
    except BaseException as exc: _fatal(queue, exc)
async def run_job_http_wait(app_state, store, job_id: str, timeout_sec: float):
    """Execute (in HTTP-execution mode) and wait without cancelling the job on HTTP timeout or disconnect."""
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    tasks = getattr(app_state, "active_http_tasks", None)
    if not isinstance(tasks, dict):
        tasks = {}
        app_state.active_http_tasks = tasks
    exec_fn = getattr(app_state, "execute_job_by_id", None)
    try:
        if exec_fn is not None:
            task = tasks.get(job_id)
            if task is None or task.done():
                task = asyncio.create_task(exec_fn(job_id))
                tasks[job_id] = task

                def _done_cb(done_task: asyncio.Task, *, _jid: str = job_id, _tasks: dict = tasks) -> None:
                    if _tasks.get(_jid) is done_task:
                        _tasks.pop(_jid, None)
                    if done_task.cancelled():
                        return
                    exc = done_task.exception()
                    if exc is not None:
                        print(
                            f"[Worker Runtime] Detached HTTP job {_jid} failed: {type(exc).__name__}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )

                task.add_done_callback(_done_cb)
            remaining = max(0.0, deadline - time.monotonic())
            await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
        remaining = max(0.0, deadline - time.monotonic())
        record = await asyncio.wait_for(app_state.job_queue.wait(job_id), timeout=remaining)
        return record, False
    except asyncio.TimeoutError:
        cur = await asyncio.to_thread(store.get, job_id)
        if cur is not None and getattr(cur, "status", None) in ("succeeded", "failed"):
            return cur, False
        return cur, True


async def _drain_active_http_tasks(app_state, *, drain_timeout_sec: float = 5.0) -> None:
    active_tasks = getattr(app_state, "active_http_tasks", None)
    if not isinstance(active_tasks, dict) or not active_tasks:
        return
    pending = [task for task in list(active_tasks.values()) if not task.done()]
    if pending:
        done, still_pending = await asyncio.wait(pending, timeout=drain_timeout_sec)
        for task in still_pending:
            task.cancel()
        if still_pending:
            results = await asyncio.gather(*still_pending, return_exceptions=True)
            for res in results:
                if isinstance(res, BaseException) and not isinstance(res, asyncio.CancelledError):
                    print(
                        f"[Worker Runtime] Active HTTP task failed during shutdown: {type(res).__name__}: {res}",
                        file=sys.stderr,
                        flush=True,
                    )
        for task in done:
            if not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    print(
                        f"[Worker Runtime] Active HTTP task failed during drain: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
    active_tasks.clear()


def start_worker_tasks(*,app_state,store,worker_count,run_one_job,cleanup_job_temp_files,cleanup_interval_seconds):
    if worker_count < 1 or os.getenv('ACESTEP_API_WORKERS','1') != '1':
        raise RuntimeError('Durable GPU scheduling requires one worker and one executor')
    queue = app_state.job_queue
    if not queue.acquire(): raise RuntimeError('Another GPU executor owns the Valkey lease')
    app_state.active_http_tasks = {}
    app_state.execute_job_by_id = lambda job_id: _execute_job_by_id(
        job_id, app_state=app_state, store=store, run_one_job=run_one_job, cleanup_job_temp_files=cleanup_job_temp_files
    )
    from acestep.api.role import is_http_execution
    http_execution = is_http_execution()
    workers = [] if http_execution else [
        asyncio.create_task(_queue_worker_loop(app_state=app_state,store=store,run_one_job=run_one_job,cleanup_job_temp_files=cleanup_job_temp_files))
        for _ in range(worker_count)
    ]
    stop_event = threading.Event()
    heartbeat_thread = threading.Thread(
        target=_heartbeat_thread_loop,
        args=(queue, stop_event),
        kwargs={"http_execution": http_execution},
        name="valkey-lease-heartbeat",
        daemon=True,
    )
    heartbeat_thread.start()
    app_state.lease_heartbeat = None
    app_state.lease_heartbeat_stop = stop_event
    app_state.lease_heartbeat_thread = heartbeat_thread
    cleanup = asyncio.create_task(run_job_store_cleanup_loop(store,cleanup_interval_seconds))
    app_state.worker_tasks=workers;app_state.cleanup_task=cleanup;app_state.durable_queue=queue
    return workers,cleanup
async def stop_worker_tasks(*,workers,cleanup_task,executor,app_state=None):
    cleanup_task.cancel()
    for worker in workers: worker.cancel()
    await asyncio.gather(*workers,cleanup_task,return_exceptions=True)
    if app_state is not None:
        await _drain_active_http_tasks(app_state)
    executor.shutdown(wait=True,cancel_futures=True)
async def stop_durable_runtime(app_state):
    await _drain_active_http_tasks(app_state)
    stop_event = getattr(app_state, "lease_heartbeat_stop", None)
    if stop_event is not None:
        stop_event.set()
    thread = getattr(app_state, "lease_heartbeat_thread", None)
    if thread is not None and thread.is_alive():
        await asyncio.to_thread(thread.join, 2.0)
    heartbeat_task = getattr(app_state, "lease_heartbeat", None)
    if heartbeat_task is not None:
        heartbeat_task.cancel()
        with suppress(asyncio.CancelledError): await heartbeat_task
    await asyncio.to_thread(app_state.durable_queue.release)
