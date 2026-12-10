"""In-memory job store and JSON persistence helpers for API jobs."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from threading import Event, Lock, Thread
import math
import redis
from typing import Any, Dict, Literal, Optional
from uuid import uuid4

JobStatus = Literal["queued", "running", "succeeded", "failed"]


@dataclass
class _JobRecord:
    """Internal mutable record stored in the in-memory job store."""
    job_id: str
    status: JobStatus
    created_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    progress_text: str = ""
    status_text: str = ""
    env: str = "development"
    progress: float = 0.0
    stage: str = "queued"
    updated_at: Optional[float] = None
    done_event: Optional[asyncio.Event] = None
    progress_queue: Optional[asyncio.Queue] = None


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    """Write a JSON document atomically to reduce corruption risk."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=directory or None)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file_obj:
            json.dump(payload, file_obj, ensure_ascii=False, indent=2)
            file_obj.flush()
            os.fsync(file_obj.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError as rm_exc:
            if not sys.is_finalizing():
                print(f"[JobStore] Failed to remove temp file {tmp_path}: {rm_exc}", file=sys.stderr)
        raise


def _append_jsonl(path: str, record: Dict[str, Any]) -> None:
    """Append a single JSON record as one line in JSONL format."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file_obj:
        file_obj.write(json.dumps(record, ensure_ascii=False) + "\n")


_UPDATE = """
local expected = {'hash','string'}
for i,t in ipairs(expected) do
 local actual = redis.call('TYPE',KEYS[i]).ok
 if actual ~= 'none' and actual ~= t then return redis.error_reply('WRONGTYPE store key') end
end
local raw = redis.call('HGET', KEYS[1], ARGV[1]); if not raw then return '' end
local rec = cjson.decode(raw)
if rec.claim then
 if redis.call('GET',KEYS[2]) ~= ARGV[3] or rec.claim ~= ARGV[4] then return 'LEASE_LOST' end
end
if rec.status == 'succeeded' or rec.status == 'failed' then return raw end
local changes = cjson.decode(ARGV[2])
if changes.status == 'running' and changes.progress and rec.progress and tonumber(rec.progress) > tonumber(changes.progress) then
 changes.progress = rec.progress
end
for k,v in pairs(changes) do rec[k] = v end
if ARGV[5] ~= '' then rec.result_json = ARGV[5] end
redis.call('HSET',KEYS[1],ARGV[1],cjson.encode(rec))
if changes.status or changes.progress then
 local evt = cjson.encode({status=rec.status,progress=rec.progress,error=rec.error})
 redis.call('PUBLISH',ARGV[6],evt)
 if ARGV[7] and ARGV[7] ~= '' and ARGV[7] ~= ARGV[6] then
  redis.call('PUBLISH',ARGV[7],evt)
 end
end
return cjson.encode(rec)
"""
_CLEANUP = """
for i=1,#KEYS do
 local actual = redis.call('TYPE',KEYS[i]).ok
 if actual ~= 'none' and actual ~= 'hash' then return redis.error_reply('WRONGTYPE store key') end
end
local all = redis.call('HGETALL',KEYS[1]); local count = 0
for i=1,#all,2 do
 local rec = cjson.decode(all[i+1]); local id = all[i]
 if (rec.status == 'succeeded' or rec.status == 'failed') and not redis.call('HGET',KEYS[2],id) and
 not redis.call('HGET',KEYS[4],id) and tonumber(rec.finished_at or rec.created_at) < tonumber(ARGV[1]) then
  redis.call('HDEL',KEYS[1],id); redis.call('HDEL',KEYS[3],id); redis.call('HDEL',KEYS[5],id); count = count + 1
 end
end
return count
"""
_TRANSIENT_PING_ERRORS = (redis.RedisError, OSError, TimeoutError, ConnectionError)
_NON_RETRYABLE_PING_ERRORS = tuple(
    err
    for err in (
        getattr(redis.exceptions, 'AuthenticationError', None),
        getattr(redis.exceptions, 'AuthorizationError', None),
    )
    if isinstance(err, type)
)


def _ping_with_retry(client) -> None:
    attempts = max(1, int(os.getenv('ACESTEP_VALKEY_CONNECT_ATTEMPTS', '5')))
    base_delay = max(0.0, float(os.getenv('ACESTEP_VALKEY_CONNECT_BASE_DELAY', '0.5')))
    max_delay = max(base_delay, float(os.getenv('ACESTEP_VALKEY_CONNECT_MAX_DELAY', '4.0')))
    for attempt in range(1, attempts + 1):
        try:
            client.ping()
            return
        except _TRANSIENT_PING_ERRORS as exc:
            if _NON_RETRYABLE_PING_ERRORS and isinstance(exc, _NON_RETRYABLE_PING_ERRORS):
                raise
            if attempt >= attempts:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            print(
                f"[JobStore] Transient Valkey ping failure (attempt {attempt}/{attempts}), retrying in {delay:.2f}s: {exc}",
                file=sys.stderr,
                flush=True,
            )
            if delay > 0:
                time.sleep(delay)


class _JobStore:
    """Durable facade; mutable records retain local observers but refresh on get."""
    def __init__(self,max_age_seconds=None,*,client=None,namespace=None):
        uri = os.getenv('VALKEY_URL') or os.getenv('VALKEY_REQUESTS_SERVICE_URI')
        if client is None and not uri: raise RuntimeError('VALKEY_URL or VALKEY_REQUESTS_SERVICE_URI is required')
        self.client = client if client is not None else redis.Redis.from_url(
            uri,
            decode_responses=True,
            socket_connect_timeout=10,
            socket_timeout=15,
            socket_keepalive=True,
            health_check_interval=30,
            retry_on_timeout=True,
        )
        _ping_with_retry(self.client)
        self.namespace = namespace if namespace is not None else os.getenv('ACESTEP_QUEUE_NAMESPACE', 'worker')
        self._max_age = int(os.getenv('ACESTEP_JOB_RETENTION_SECONDS', '86400')) if max_age_seconds is None else max_age_seconds
        self._lock = Lock(); self._records = {}; self.claims = {}
        self._multi_executor = False
        self._terminal_statuses = {}
        self._pending_progress = {}
        self._progress_event = Event()
        self._closed = Event()
        self._lease_lost_error = None
        self._on_lease_lost = None
        self._async_progress = getattr(self.client, 'connection_pool', None) is not None
        self._flusher = None
        if self._async_progress:
            self._flusher = Thread(target=self._flush_progress_loop, daemon=True, name='jobstore-progress-flusher')
            self._flusher.start()
    def close(self, timeout=1.0):
        self._closed.set()
        self._progress_event.set()
        flusher = getattr(self, '_flusher', None)
        if flusher is not None and flusher.is_alive():
            import threading
            if threading.current_thread() is not flusher:
                flusher.join(timeout=timeout)
    def _flush_progress_loop(self):
        try:
            from acestep.api.jobs.durable import LeaseLost
        except Exception:
            return
        while not self._closed.is_set() and not sys.is_finalizing():
            self._progress_event.wait(timeout=0.5)
            if self._closed.is_set() or sys.is_finalizing():
                break
            self._progress_event.clear()
            while not self._closed.is_set() and not sys.is_finalizing():
                with self._lock:
                    if not self._pending_progress:
                        break
                    identifier = next(iter(self._pending_progress), None)
                    if identifier is None:
                        break
                    changes = self._pending_progress.pop(identifier, None)
                if changes is None:
                    continue
                try:
                    self._update(identifier, changes, True)
                except LeaseLost as exc:
                    self._lease_lost_error = exc
                    cb = getattr(self, '_on_lease_lost', None)
                    if callable(cb):
                        try:
                            cb(exc)
                        except Exception as cb_exc:
                            if not sys.is_finalizing():
                                print(f"[JobStore] Lease-lost callback failed: {cb_exc}", file=sys.stderr)
                except Exception as upd_exc:
                    if self._closed.is_set() or sys.is_finalizing():
                        break
                    print(f"[JobStore] Async progress flush failed for {identifier}: {upd_exc}", file=sys.stderr)
    def key(self,name): return f'{self.namespace}:{name}'
    def new_record(self,identifier,env='development'):
        now = time.time(); return _JobRecord(identifier,'queued',now,env=env,updated_at=now)
    def encode(self,record):
        return json.dumps({k:v for k,v in vars(record).items() if k not in ('done_event','progress_queue')},allow_nan=False)
    def decode(self,raw):
        data = json.loads(raw); identifier = data['job_id']
        if data.get('result_json'): data['result'] = json.loads(data['result_json'])
        status = data.get('status')
        with self._lock:
            if status in ('succeeded', 'failed'):
                self._terminal_statuses[identifier] = (len(raw), status)
            rec = self._records.get(identifier)
            if rec is None: rec = self.new_record(identifier); self._records[identifier] = rec
            if rec.status in ('succeeded', 'failed') and status not in ('succeeded', 'failed'):
                return rec
            for k,v in data.items(): setattr(rec,k,v)
        return rec
    def create(self): return self.create_with_id(str(uuid4()))
    def create_with_id(self,identifier,env='development'):
        self.client.hsetnx(self.key('jobs'),identifier,self.encode(self.new_record(identifier,env)))
        return self.get(identifier)
    def _flush_pending(self,identifier):
        with self._lock:
            changes = self._pending_progress.pop(identifier, None)
        if changes is not None:
            self._update(identifier, changes, True)
    def get(self,identifier):
        self._flush_pending(identifier)
        with self._lock:
            cached = self._records.get(identifier)
            if cached is not None and cached.status in ('succeeded', 'failed'):
                return cached
        raw = self.client.hget(self.key('jobs'),identifier)
        if not raw and (self.namespace == 'worker' or self.namespace.startswith('worker:')):
            for candidate in ('worker:jobs', 'worker:turbo:jobs', 'worker:sft:jobs', 'worker:base:jobs'):
                if candidate != self.key('jobs'):
                    raw = self.client.hget(candidate, identifier)
                    if raw: break
        return self.decode(raw) if raw else None
    def _update(self,identifier,changes,missing_ok=False):
        if self._lease_lost_error is not None:
            raise self._lease_lost_error
        changes['updated_at'] = time.time(); owner,token = self.claims.get(identifier,('',''))
        executor_key = self.key(f'executor:{owner}') if (getattr(self, '_multi_executor', False) and owner) else self.key('executor')
        shared_event_key = f'worker:events:{identifier}' if (self.namespace == 'worker' or self.namespace.startswith('worker:')) else ''
        raw = self.client.eval(_UPDATE,2,self.key('jobs'),executor_key,identifier,json.dumps(changes,allow_nan=False),owner,token,json.dumps(changes['result'],allow_nan=False) if changes.get('result') is not None else '',self.key('events:'+identifier),shared_event_key)
        if raw == 'LEASE_LOST':
            from acestep.api.jobs.durable import LeaseLost
            raise LeaseLost('Stale worker cannot update job')
        if not raw:
            if not missing_ok: raise KeyError(identifier)
            return
        self.decode(raw)
    def mark_running(self,identifier):
        with self._lock:
            cur = self._records.get(identifier)
            cur_progress = cur.progress if cur is not None else 0.0
        self._update(identifier,dict(status='running',started_at=time.time(),progress=max(cur_progress,.01),stage='running'))
    def mark_succeeded(self,identifier,result):
        with self._lock:
            self._pending_progress.pop(identifier, None)
        self._update(identifier,dict(status='succeeded',finished_at=time.time(),result=result,error=None,progress=1.0,stage='succeeded'))
    def mark_failed(self,identifier,error):
        with self._lock:
            self._pending_progress.pop(identifier, None)
        self._update(identifier,dict(status='failed',finished_at=time.time(),result=None,error=error,stage='failed'))
    def update_progress(self,identifier,progress,stage=None):
        if self._lease_lost_error is not None:
            raise self._lease_lost_error
        value = float(progress)
        if not math.isfinite(value): raise ValueError('progress must be finite')
        clamped = max(0.0,min(1.0,value))
        changes = {'progress':clamped}
        if stage: changes['stage'] = stage
        if getattr(self, '_async_progress', False):
            with self._lock:
                rec = self._records.get(identifier)
                if rec is not None:
                    if rec.status in ('succeeded', 'failed'):
                        return
                    rec.progress = clamped
                    if stage: rec.stage = stage
                prev = self._pending_progress.get(identifier)
                if prev is not None:
                    prev.update(changes)
                else:
                    self._pending_progress[identifier] = changes
            self._progress_event.set()
            return
        if self.get(identifier) is None: return
        self._update(identifier,changes,True)
    def update_status_text(self,identifier,text): self._flush_pending(identifier); self._update(identifier,{'status_text':text},True)
    def update_progress_text(self,identifier,text): self._flush_pending(identifier); self._update(identifier,{'progress_text':text},True)
    def temp_files(self,identifier):
        raw = self.client.hget(self.key('files'),identifier); return json.loads(raw) if raw else []
    def clear_temp_files(self,identifier): self.client.hdel(self.key('files'),identifier)
    def cleanup_old_jobs(self,max_age_seconds=None):
        age = self._max_age if max_age_seconds is None else max_age_seconds
        removed = self.client.eval(_CLEANUP,5,self.key('jobs'),self.key('active'),self.key('requests'),self.key('files'),self.key('digests'),time.time()-age)
        with self._lock:
            known_before = set(self._records.keys()) | set(self._terminal_statuses.keys())
        if not known_before:
            return removed
        raw_live = self.client.hkeys(self.key('jobs'))
        live_ids = {k.decode('utf-8') if isinstance(k, bytes) else k for k in raw_live}
        stale_ids = known_before - live_ids
        if stale_ids:
            with self._lock:
                for identifier in stale_ids:
                    self._records.pop(identifier,None)
                    self._terminal_statuses.pop(identifier,None)
        return removed
    def get_stats(self):
        stats = dict(total=0,queued=0,running=0,succeeded=0,failed=0)
        raw_map = self.client.hgetall(self.key('jobs'))
        with self._lock:
            terminal_snapshot = dict(self._terminal_statuses)
        new_terminals = {}
        for job_id, raw in raw_map.items():
            cached = terminal_snapshot.get(job_id)
            if cached is not None and cached[0] == len(raw):
                status = cached[1]
            else:
                status = json.loads(raw)['status']
                if status in ('succeeded', 'failed'):
                    new_terminals[job_id] = (len(raw), status)
            stats['total'] += 1
            if status in stats: stats[status] += 1
        if new_terminals:
            with self._lock:
                self._terminal_statuses.update(new_terminals)
        return stats
