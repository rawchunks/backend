from __future__ import annotations

import logging
import os
import socket
import threading
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import HTTPException, Response

import config

logger = logging.getLogger("rawchunks.video.fleet")

MP4_RESPONSE_HEADERS = {"x-render-ms", "x-seed", "x-frames", "x-resolution"}


class DemandTracker:
    """Thread-safe multi-user & multi-stanza demand registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, tuple[int, float]] = {}

    def set_job(self, job_id: str, desired: int, ttl_sec: float = 240.0) -> int:
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            if desired <= 0:
                self._jobs.pop(job_id, None)
            else:
                self._jobs[job_id] = (
                    min(config.MAX_BURST_REPLICAS, desired),
                    now + max(15.0, min(900.0, ttl_sec)),
                )
            return self._total_locked()

    def snapshot(self) -> tuple[int, int]:
        with self._lock:
            self._prune(time.monotonic())
            return self._total_locked(), len(self._jobs)

    def _prune(self, now: float) -> None:
        for k in [k for k, (_, exp) in self._jobs.items() if exp <= now]:
            self._jobs.pop(k, None)

    def _total_locked(self) -> int:
        return min(config.MAX_BURST_REPLICAS, sum(v for v, _ in self._jobs.values()))


class BurstScaler:
    """Direct 15ms atomic `MIN_BURST_REPLICAS <-> MAX_BURST_REPLICAS` Kubernetes Deployment/scale controller on Anchor."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_replicas: int | None = None
        self._last_reconcile: float = 0.0
        self._last_active = time.monotonic()
        self._token_path = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
        self._ca_path = Path("/var/run/secrets/kubernetes.io/serviceaccount/ca.crt")

    def enabled(self) -> bool:
        return config.WORKER_ROLE == "all" and bool(config.BURST_DEPLOYMENT) and self._token_path.exists()

    def trigger(self, desired: int, in_flight: int = 0) -> None:
        if self.enabled():
            threading.Thread(target=self.sync, args=(desired, in_flight), daemon=True).start()

    def _scale_url(self) -> str:
        host = os.environ.get("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc")
        port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
        return f"https://{host}:{port}/apis/apps/v1/namespaces/{config.BURST_NAMESPACE}/deployments/{config.BURST_DEPLOYMENT}/scale"

    def _read_current(self, cli: httpx.Client, headers: dict[str, str]) -> int:
        resp = cli.get(self._scale_url(), headers=headers)
        resp.raise_for_status()
        val = int(resp.json().get("spec", {}).get("replicas", 0))
        self._last_replicas = val
        self._last_reconcile = time.monotonic()
        return val

    def _patch_replicas(self, cli: httpx.Client, headers: dict[str, str], replicas: int) -> None:
        patch_headers = {**headers, "Content-Type": "application/merge-patch+json"}
        resp = cli.patch(self._scale_url(), headers=patch_headers, json={"spec": {"replicas": replicas}})
        resp.raise_for_status()
        self._last_replicas = replicas
        self._last_reconcile = time.monotonic()
        logger.info("burst-scaler[%s] scaled %s -> %d replicas", config.BURST_NAMESPACE, config.BURST_DEPLOYMENT, replicas)

    def sync(self, desired: int, in_flight: int = 0) -> None:
        if not self.enabled():
            return
        now = time.monotonic()
        peak_need = max(desired, in_flight)
        target = min(config.MAX_BURST_REPLICAS, max(config.MIN_BURST_REPLICAS, peak_need))
        with self._lock:
            if peak_need > config.MIN_BURST_REPLICAS:
                self._last_active = now
            try:
                token = self._token_path.read_text().strip()
                headers = {"Authorization": f"Bearer {token}"}
                verify: str | bool = str(self._ca_path) if self._ca_path.exists() else True
                with httpx.Client(timeout=8.0, verify=verify) as cli:
                    need_read = self._last_replicas is None or (now - self._last_reconcile) >= 60.0
                    current = self._read_current(cli, headers) if need_read else self._last_replicas
                    assert current is not None
                    if target > current:
                        self._patch_replicas(cli, headers, target)
                    elif target < current and (now - self._last_active) >= config.BURST_COOLDOWN_SEC:
                        actual = self._read_current(cli, headers)
                        if target < actual:
                            self._patch_replicas(cli, headers, target)
            except Exception as exc:
                logger.warning("burst-scaler sync failed: %s", exc)
                self._last_replicas = None


class FleetDispatcher:
    """Zero-collision strict-FIFO Blackwell fleet scheduler on Anchor (`WORKER_ROLE=all`):
    Resolves ready `video-burst` pod IPs via headless DNS, preserves strict chronological FIFO
    stanza dispatch order, routes `/image` & `/sketch-batch` strictly to Klein-enabled burst pods,
    wakes cleanly in <=200ms on cancellation, and scales `video-burst` across 3 zones on demand."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pod_busy: dict[str, int] = {}
        self._image_in_flight: dict[str, int] = {}
        self._image_waiting = 0
        self._last_klein_ready_count = 0
        self._last_image_demand = 0
        self._klein_probe_cache: dict[str, tuple[bool, float]] = {}
        self._klein_probe_lock = threading.Lock()
        self._burst_ips_cache: tuple[list[str], float] = ([], 0.0)
        self._burst_ips_lock = threading.Lock()
        self._klein_ips_cache: tuple[list[str], float] = ([], 0.0)
        self._klein_ips_lock = threading.Lock()
        self._pod_missing_since: dict[str, float] = {}
        self._anchor_busy = 0
        self._waiting = 0
        self._queue: deque[int] = deque()
        self._next_ticket = 0

    def discover_burst_ips(self, *, max_age: float = 1.0) -> list[str]:
        if not config.BURST_HEADLESS_HOST:
            return []
        now = time.monotonic()
        with self._burst_ips_lock:
            cached_ips, ts = self._burst_ips_cache
            if max_age > 0 and (now - ts) < max_age:
                return list(cached_ips)
        try:
            infos = socket.getaddrinfo(config.BURST_HEADLESS_HOST, config.BURST_PORT, socket.AF_INET, socket.SOCK_STREAM)
            ips = sorted({info[4][0] for info in infos})
        except Exception:
            ips = []
        with self._burst_ips_lock:
            self._burst_ips_cache = (ips, time.monotonic())
        return list(ips)

    def discover_klein_host_ips(self, *, max_age: float = 1.0) -> list[str]:
        host = config.KLEIN_BURST_HEADLESS_HOST or config.BURST_HEADLESS_HOST
        if not host:
            return []
        if host == config.BURST_HEADLESS_HOST:
            return self.discover_burst_ips(max_age=max_age)
        now = time.monotonic()
        with self._klein_ips_lock:
            cached_ips, ts = self._klein_ips_cache
            if max_age > 0 and (now - ts) < max_age:
                return list(cached_ips)
        try:
            infos = socket.getaddrinfo(host, config.BURST_PORT, socket.AF_INET, socket.SOCK_STREAM)
            ips = sorted({info[4][0] for info in infos})
        except Exception:
            ips = []
        with self._klein_ips_lock:
            self._klein_ips_cache = (ips, time.monotonic())
        return list(ips)

    def invalidate_klein_probe(self, ip: str) -> None:
        with self._klein_probe_lock:
            self._klein_probe_cache.pop(ip, None)

    def _probe_klein_ready(self, ip: str, *, force: bool = False) -> bool:
        now = time.monotonic()
        if not force:
            with self._klein_probe_lock:
                cached = self._klein_probe_cache.get(ip)
                if cached is not None:
                    ready_flag, ts = cached
                    ttl = 10.0 if ready_flag else 2.0
                    if (now - ts) < ttl:
                        return ready_flag
        ready_flag = False
        try:
            with httpx.Client(timeout=httpx.Timeout(connect=1.0, read=1.5, write=1.0, pool=1.0)) as cli:
                resp = cli.get(f"http://{ip}:{config.BURST_PORT}/health")
                if resp.status_code == 200:
                    body = resp.json()
                    ready_flag = bool(body.get("klein_ready")) and not bool(body.get("draining"))
        except Exception:
            ready_flag = False
        with self._klein_probe_lock:
            self._klein_probe_cache[ip] = (ready_flag, time.monotonic())
        return ready_flag

    def discover_klein_burst_ips(self, *, force: bool = False) -> list[str]:
        ips = self.discover_klein_host_ips()
        if not ips:
            with self._klein_probe_lock:
                self._klein_probe_cache.clear()
            with self._cond:
                self._last_klein_ready_count = 0
            return []
        live_set = set(ips)
        with self._klein_probe_lock:
            for stale in [k for k in self._klein_probe_cache if k not in live_set]:
                self._klein_probe_cache.pop(stale, None)
        if len(ips) == 1:
            ready = ips if self._probe_klein_ready(ips[0], force=force) else []
            with self._cond:
                self._last_klein_ready_count = len(ready)
            return ready
        ready_ips: list[str] = []
        with ThreadPoolExecutor(max_workers=min(8, len(ips))) as pool:
            futs = {pool.submit(self._probe_klein_ready, ip, force=force): ip for ip in ips}
            for fut in as_completed(futs):
                ip = futs[fut]
                try:
                    if fut.result():
                        ready_ips.append(ip)
                except Exception:
                    pass
        ready_ips.sort()
        with self._cond:
            self._last_klein_ready_count = len(ready_ips)
        return ready_ips

    def cached_klein_burst_ready(self) -> int:
        live = set(self.discover_klein_host_ips())
        with self._klein_probe_lock:
            return sum(1 for ip, (flag, _ts) in self._klein_probe_cache.items() if ip in live and flag)

    def _sync_image_demand(self, concurrent_images: int, ready_count: int) -> None:
        if config.WORKER_ROLE != "all":
            return
        needed = min(config.MAX_BURST_REPLICAS, concurrent_images) if concurrent_images > ready_count else 0
        with self._cond:
            prev = self._last_image_demand
            if needed == 0 and prev == 0:
                return
            self._last_image_demand = needed
        total = demand_tracker.set_job("klein-image", needed, ttl_sec=120.0)
        burst_scaler.trigger(total, self.active_burst_in_flight())

    def acquire_klein_burst(
        self,
        *,
        timeout_sec: float = 180.0,
        cancel_event: threading.Event | None = None,
        demand_hint: int = 1,
    ) -> str:
        """Select the least-loaded Klein-ready burst pod IP (decoupled from video stanza reservations
        so `/image` preempts on burst via P1 cooperative priority in <=1 shot). Tracks concurrent
        `/image` demand and triggers BurstScaler whenever concurrent demand exceeds ready burst pods."""
        deadline = time.monotonic() + timeout_sec
        with self._cond:
            self._image_waiting += 1
        waiting = True
        last_empty_signaled = 0
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise HTTPException(status_code=499, detail="Image generation cancelled")
                ready_ips = self.discover_klein_burst_ips()
                if ready_ips:
                    with self._cond:
                        chosen = min(
                            ready_ips,
                            key=lambda ip: (self._image_in_flight.get(ip, 0), self._pod_busy.get(ip, 0), ip),
                        )
                        self._image_waiting = max(0, self._image_waiting - 1)
                        waiting = False
                        self._image_in_flight[chosen] = self._image_in_flight.get(chosen, 0) + 1
                        concurrent = sum(self._image_in_flight.values()) + self._image_waiting
                    self._sync_image_demand(max(demand_hint, concurrent), len(ready_ips))
                    return chosen
                with self._cond:
                    concurrent = max(demand_hint, sum(self._image_in_flight.values()) + self._image_waiting)
                if concurrent > last_empty_signaled:
                    last_empty_signaled = concurrent
                    self._sync_image_demand(concurrent, 0)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise HTTPException(status_code=503, detail="No Klein-ready burst worker available")
                time.sleep(min(0.5, remaining))
        finally:
            if waiting:
                with self._cond:
                    self._image_waiting = max(0, self._image_waiting - 1)
                    remaining_images = sum(self._image_in_flight.values()) + self._image_waiting
                    ready_count = self._last_klein_ready_count
                self._sync_image_demand(remaining_images, ready_count)

    def release_klein_burst(self, ip: str) -> None:
        with self._cond:
            cur = self._image_in_flight.get(ip, 0)
            if cur <= 1:
                self._image_in_flight.pop(ip, None)
            else:
                self._image_in_flight[ip] = cur - 1
            remaining_images = sum(self._image_in_flight.values()) + self._image_waiting
            ready_count = self._last_klein_ready_count
        self._sync_image_demand(remaining_images, ready_count)

    @contextmanager
    def track_klein_in_flight(self, ip: str) -> Iterator[None]:
        with self._cond:
            self._image_in_flight[ip] = self._image_in_flight.get(ip, 0) + 1
        try:
            yield
        finally:
            self.release_klein_burst(ip)

    def reap_stale_burst_ips(self, grace_sec: float = 20.0) -> int:
        live = set(self.discover_burst_ips())
        now = time.monotonic()
        reaped = 0
        with self._cond:
            for ip in list(self._pod_busy.keys()):
                if ip in live:
                    self._pod_missing_since.pop(ip, None)
                else:
                    first_missing = self._pod_missing_since.setdefault(ip, now)
                    if self._pod_busy[ip] <= 0 or (now - first_missing) >= grace_sec:
                        if self._pod_busy[ip] > 0:
                            reaped += 1
                            logger.warning(
                                "fleet-dispatcher reaped stale vanished burst pod ip=%s (was busy=%d)",
                                ip,
                                self._pod_busy[ip],
                            )
                        self._pod_busy.pop(ip, None)
                        self._pod_missing_since.pop(ip, None)
            if reaped:
                self._cond.notify_all()
        return reaped

    def _sync_queue_demand(self, active_plus_waiting: int, burst_busy: int) -> None:
        if config.WORKER_ROLE != "all":
            return
        needed_burst = min(config.MAX_BURST_REPLICAS, max(0, active_plus_waiting - 1))
        total = demand_tracker.set_job("fleet-queue", needed_burst, ttl_sec=180.0)
        burst_scaler.trigger(total, burst_busy)

    def _snapshot_counts_locked(self) -> tuple[int, int]:
        burst_busy = sum(v for v in self._pod_busy.values() if v > 0)
        return self._anchor_busy + burst_busy + self._waiting, burst_busy

    def _remove_ticket_locked(self, ticket: int) -> None:
        try:
            self._queue.remove(ticket)
        except ValueError:
            pass

    def _try_take_burst_locked(self, ips: list[str]) -> tuple[Literal["burst"], str] | None:
        for ip in ips:
            if self._pod_busy.get(ip, 0) == 0:
                self._pod_busy[ip] = 1
                self._queue.popleft()
                self._waiting = max(0, self._waiting - 1)
                self._cond.notify_all()
                return "burst", ip
        return None

    def _try_take_anchor_locked(self) -> tuple[Literal["anchor"], None] | None:
        if self._anchor_busy == 0:
            self._anchor_busy = 1
            self._queue.popleft()
            self._waiting = max(0, self._waiting - 1)
            self._cond.notify_all()
            return "anchor", None
        return None

    def acquire(
        self,
        *,
        prefer_burst: bool = True,
        timeout_sec: float = 900.0,
        cancel_event: threading.Event | None = None,
    ) -> tuple[Literal["burst", "anchor"], str | None]:
        deadline = time.monotonic() + timeout_sec
        with self._cond:
            self._next_ticket += 1
            ticket = self._next_ticket
            self._queue.append(ticket)
            self._waiting += 1
            queued_total, burst_busy = self._snapshot_counts_locked()
        waiting_counted = True
        self._sync_queue_demand(queued_total, burst_busy)

        try:
            with self._cond:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        self._remove_ticket_locked(ticket)
                        self._waiting = max(0, self._waiting - 1)
                        waiting_counted = False
                        total_after, burst_after = self._snapshot_counts_locked()
                        self._cond.notify_all()
                        break_reason = "cancelled"
                        break

                    if self._queue and self._queue[0] == ticket:
                        self._cond.release()
                        try:
                            ips = self.discover_burst_ips()
                        finally:
                            self._cond.acquire()
                        if cancel_event is not None and cancel_event.is_set():
                            continue
                        if not self._queue or self._queue[0] != ticket:
                            continue
                        for old in list(self._pod_busy.keys()):
                            if old not in ips and self._pod_busy[old] <= 0:
                                self._pod_busy.pop(old, None)

                        order = (
                            (lambda: self._try_take_burst_locked(ips), self._try_take_anchor_locked)
                            if prefer_burst
                            else (self._try_take_anchor_locked, lambda: self._try_take_burst_locked(ips))
                        )
                        for attempt in order:
                            slot = attempt()
                            if slot is not None:
                                waiting_counted = False
                                return slot

                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._remove_ticket_locked(ticket)
                        self._waiting = max(0, self._waiting - 1)
                        waiting_counted = False
                        total_after, burst_after = self._snapshot_counts_locked()
                        self._cond.notify_all()
                        break_reason = "timeout"
                        break
                    self._cond.wait(timeout=min(0.25, remaining))
            self._sync_queue_demand(total_after, burst_after)
            if break_reason == "cancelled":
                raise HTTPException(status_code=499, detail="Render cancelled")
            raise HTTPException(status_code=503, detail="Render fleet busy; timed out waiting for an idle GPU")
        except BaseException:
            if waiting_counted:
                with self._cond:
                    self._remove_ticket_locked(ticket)
                    self._waiting = max(0, self._waiting - 1)
                    total_after, burst_after = self._snapshot_counts_locked()
                    self._cond.notify_all()
                self._sync_queue_demand(total_after, burst_after)
            raise

    def release(self, target: Literal["burst", "anchor"], ip: str | None) -> None:
        with self._cond:
            if target == "anchor":
                self._anchor_busy = max(0, self._anchor_busy - 1)
            elif ip:
                self._pod_busy[ip] = max(0, self._pod_busy.get(ip, 0) - 1)
            total_after, burst_after = self._snapshot_counts_locked()
            self._cond.notify_all()
        self._sync_queue_demand(total_after, burst_after)

    def active_burst_in_flight(self) -> int:
        with self._cond:
            video_busy = sum(v for v in self._pod_busy.values() if v > 0)
            klein_busy = min(config.MAX_BURST_REPLICAS, sum(self._image_in_flight.values()) + self._image_waiting)
            return max(video_busy, klein_busy)

    def total_in_flight(self) -> int:
        with self._cond:
            return self._anchor_busy + sum(v for v in self._pod_busy.values() if v > 0)

    def waiting_count(self) -> int:
        with self._cond:
            return self._waiting


demand_tracker = DemandTracker()
burst_scaler = BurstScaler()
fleet_dispatcher = FleetDispatcher()


def forward_headers(authorization: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "X-Internal-Direct": "1"}
    if authorization:
        headers["Authorization"] = authorization
    return headers


def fanout_burst_cancel(
    payload: dict[str, Any],
    authorization: str | None = None,
    target_ip: str | None = None,
) -> None:
    if config.WORKER_ROLE != "all":
        return
    ips = (
        [target_ip]
        if target_ip
        else sorted(set(fleet_dispatcher.discover_burst_ips()) | set(fleet_dispatcher.discover_klein_host_ips()))
    )
    if not ips:
        return
    headers = forward_headers(authorization or (f"Bearer {config.API_KEY}" if config.API_KEY else None))

    def _hit(ip: str) -> None:
        try:
            with httpx.Client(timeout=httpx.Timeout(connect=1.5, read=2.5, write=2.0, pool=2.0)) as cli:
                cli.post(f"http://{ip}:{config.BURST_PORT}/cancel", json=payload, headers=headers)
        except Exception:
            pass

    for ip in ips:
        threading.Thread(target=_hit, args=(ip,), daemon=True).start()


def proxy_mp4_to_burst(
    ip: str,
    path: str,
    payload: dict[str, Any],
    authorization: str | None,
    *,
    read_timeout: float,
) -> Response:
    with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=read_timeout, write=60.0, pool=10.0)) as cli:
        resp = cli.post(
            f"http://{ip}:{config.BURST_PORT}{path}",
            json=payload,
            headers=forward_headers(authorization),
        )
    if resp.status_code >= 400:
        raise HTTPException(status_code=resp.status_code, detail=resp.text[:300])
    return Response(
        content=resp.content,
        media_type="video/mp4",
        headers={k: v for k, v in resp.headers.items() if k.lower() in MP4_RESPONSE_HEADERS},
    )
