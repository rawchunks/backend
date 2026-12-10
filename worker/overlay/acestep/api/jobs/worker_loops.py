"""Terminal bookkeeping independent of observers and cleanup errors."""
from __future__ import annotations
import asyncio
import json
import os
import sys

_CLEANUP_BATCH_SIZE = 1000


def _notify(rec):
    if rec is None: return
    event = getattr(rec,'done_event',None)
    if event is not None: event.set()
    sink = getattr(rec,'progress_queue',None)
    if sink is None: return
    messages = ([{'type':'result','result':rec.result}] if rec.status == 'succeeded'
        else [{'type':'error','content':rec.error or 'Generation failed'}]) + [{'type':'done'}]
    for message in messages:
        try: sink.put_nowait(message)
        except Exception: break


def _cached_terminal_record(store, job_id):
    records = getattr(store, '_records', None)
    if not isinstance(records, dict):
        return None
    lock = getattr(store, '_lock', None)
    if lock is not None:
        with lock:
            rec = records.get(job_id)
    else:
        rec = records.get(job_id)
    return rec if (rec is not None and rec.status in ('succeeded', 'failed')) else None


def _cleanup_durable_job_files(store, job_id):
    for path in store.temp_files(job_id):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    store.clear_temp_files(job_id)


async def process_queue_item(job_id,req,app_state,store,run_one_job,cleanup_job_temp_files):
    queue = app_state.job_queue; durable = hasattr(queue,'ack'); rec = None; cancelled = False
    try:
        rec = await asyncio.to_thread(store.get, job_id)
        if not durable:
            async with app_state.pending_lock:
                try: app_state.pending_ids.remove(job_id)
                except ValueError: pass
        await run_one_job(job_id,req)
        rec = _cached_terminal_record(store, job_id) or await asyncio.to_thread(store.get, job_id)
        if rec is not None and rec.status not in ('succeeded','failed'):
            await asyncio.to_thread(store.mark_failed, job_id, 'Worker returned without a terminal result')
    except BaseException as exc:
        cancelled = isinstance(exc,asyncio.CancelledError)
        try:
            rec = (await asyncio.to_thread(store.get, job_id)) or rec
            if rec is not None and rec.status not in ('succeeded','failed'):
                await asyncio.to_thread(store.mark_failed, job_id, 'Worker cancelled' if cancelled else str(exc))
        except Exception as fail_exc:
            print(f"[WorkerLoops] Failed to record terminal failure for {job_id}: {fail_exc}", file=sys.stderr)
            if durable: queue.fatal_lease_loss()
    finally:
        try:
            if rec is None or rec.status not in ('succeeded','failed'):
                rec = _cached_terminal_record(store, job_id) or (await asyncio.to_thread(store.get, job_id)) or rec
        except Exception as lookup_exc:
            print(f"[WorkerLoops] Final status lookup failed for {job_id}: {lookup_exc}", file=sys.stderr)
        _notify(rec)
        try:
            if durable:
                await asyncio.to_thread(_cleanup_durable_job_files, store, job_id)
            await cleanup_job_temp_files(job_id)
        except asyncio.CancelledError:
            pass
        except Exception as cleanup_exc:
            print(f"[WorkerLoops] Temp file cleanup failed for {job_id}: {cleanup_exc}", file=sys.stderr)
        finally:
            if durable: await asyncio.to_thread(queue.ack, job_id)
            else: queue.task_done()
    if cancelled: raise asyncio.CancelledError


def _cleanup_once(store):
    """Execute one O(1)-RTT durable file & retention cleanup tick off the event loop."""
    client = getattr(store, "client", None)
    if client is not None:
        files_key = store.key("files")
        raw_files_map = client.hgetall(files_key)
        if raw_files_map:
            files_map = {
                (k.decode("utf-8") if isinstance(k, bytes) else k): (
                    v.decode("utf-8") if isinstance(v, bytes) else v
                )
                for k, v in raw_files_map.items()
            }
            file_ids = list(files_map.keys())
            terminal_ids = set()
            unconfirmed_ids = []
            lock = getattr(store, "_lock", None)
            records = getattr(store, "_records", None)
            if isinstance(records, dict):
                if lock is not None:
                    with lock:
                        for identifier in file_ids:
                            cached = records.get(identifier)
                            if cached is not None and cached.status in ("succeeded", "failed"):
                                terminal_ids.add(identifier)
                            else:
                                unconfirmed_ids.append(identifier)
                else:
                    for identifier in file_ids:
                        cached = records.get(identifier)
                        if cached is not None and cached.status in ("succeeded", "failed"):
                            terminal_ids.add(identifier)
                        else:
                            unconfirmed_ids.append(identifier)
            else:
                unconfirmed_ids = file_ids

            if unconfirmed_ids:
                jobs_key = store.key("jobs")
                for start in range(0, len(unconfirmed_ids), _CLEANUP_BATCH_SIZE):
                    batch = unconfirmed_ids[start : start + _CLEANUP_BATCH_SIZE]
                    raw_values = client.hmget(jobs_key, batch)
                    for identifier, raw in zip(batch, raw_values):
                        if not raw:
                            terminal_ids.add(identifier)
                            continue
                        raw_text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
                        try:
                            status = json.loads(raw_text).get("status")
                        except (TypeError, ValueError) as exc:
                            print(
                                f"[API Server] Skipping corrupt job record {identifier} during file cleanup: {exc}",
                                file=sys.stderr,
                            )
                            continue
                        if status in ("succeeded", "failed"):
                            terminal_ids.add(identifier)

            cleared_ids = []
            for identifier in file_ids:
                if identifier not in terminal_ids:
                    continue
                raw_paths = files_map.get(identifier)
                try:
                    paths = json.loads(raw_paths) if raw_paths else []
                except (TypeError, ValueError) as exc:
                    print(
                        f"[API Server] Skipping corrupt temp_files entry for {identifier}: {exc}",
                        file=sys.stderr,
                    )
                    continue
                if not isinstance(paths, list):
                    print(
                        f"[API Server] Skipping non-list temp_files entry for {identifier}: {type(paths).__name__}",
                        file=sys.stderr,
                    )
                    continue
                failed = False
                for path in paths:
                    try:
                        os.remove(path)
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        print(
                            f"[API Server] Failed to remove temp file {path} for {identifier}: {exc}",
                            file=sys.stderr,
                        )
                        failed = True
                        break
                if not failed:
                    cleared_ids.append(identifier)

            if cleared_ids:
                for start in range(0, len(cleared_ids), _CLEANUP_BATCH_SIZE):
                    client.hdel(files_key, *cleared_ids[start : start + _CLEANUP_BATCH_SIZE])

    return store.cleanup_old_jobs()


async def run_job_store_cleanup_loop(store,cleanup_interval_seconds,sleep_fn=asyncio.sleep,log_fn=print):
    while True:
        try:
            await sleep_fn(cleanup_interval_seconds)
            removed = await asyncio.to_thread(_cleanup_once, store)
            if removed:
                log_fn(f"[API Server] Cleaned up {removed} old jobs.")
        except asyncio.CancelledError:
            break
        except Exception as exc:
            try:
                log_fn(f"[API Server] Job cleanup error: {exc}")
            except Exception as log_exc:
                print(
                    f"[API Server] Job cleanup log error: {log_exc}; original: {exc}",
                    file=sys.stderr,
                )
