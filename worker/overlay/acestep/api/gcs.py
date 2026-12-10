"""GCS DirectPath gRPC and multi-range HTTPS checkpoint weight staging."""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import threading
import time
from threading import Lock
from urllib.parse import quote


_GCS_TOKEN_LOCK = Lock()
_GCS_TOKEN_CACHE: tuple[str, float] = ("", 0.0)


def _parse_gcs_uri(uri: str) -> tuple[str, str] | None:
    raw = (uri or "").strip()
    if not raw.startswith("gs://"):
        return None
    rest = raw[5:]
    if "/" not in rest:
        return None
    bucket, obj = rest.split("/", 1)
    return (bucket.strip(), obj.strip()) if bucket.strip() and obj.strip() else None


def _cached_gcs_token() -> str:
    global _GCS_TOKEN_CACHE
    now = time.monotonic()
    with _GCS_TOKEN_LOCK:
        tok, exp = _GCS_TOKEN_CACHE
        if tok and now < exp:
            return tok
        import httpx

        resp = httpx.get(
            "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
            headers={"Metadata-Flavor": "Google"},
            timeout=10.0,
        )
        resp.raise_for_status()
        data = resp.json()
        tok = str(data["access_token"])
        _GCS_TOKEN_CACHE = (tok, now + max(60, int(data.get("expires_in", 1800)) - 120))
        return tok


class _PwriteBuffer:
    def __init__(self, fd: int, start_offset: int) -> None:
        self._fd = fd
        self._start = start_offset
        self._pos = start_offset
        self.written = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        if not data:
            return 0
        n = os.pwrite(self._fd, data, self._pos)
        self._pos += n
        self.written += n
        return n

    def tell(self) -> int:
        return self.written

    def flush(self) -> None:
        return None


def _stage_objects_grpc(
    bucket: str,
    large_objects: list[tuple[str, int]],
    open_fds: dict[str, int],
) -> None:
    from google.cloud.storage.asyncio.async_grpc_client import AsyncGrpcClient
    from google.cloud.storage.asyncio.async_multi_range_downloader import AsyncMultiRangeDownloader

    max_streams = max(1, min(32, int(os.getenv("ACESTEP_GCS_GRPC_STREAMS", "16"))))

    async def _run() -> None:
        client = AsyncGrpcClient(attempt_direct_path=True)
        slice_bytes = 16 * 1024 * 1024

        async def _download_one(obj_name: str, total_size: int) -> None:
            fd = open_fds[obj_name]
            chunks: list[tuple[int, int]] = []
            offset = 0
            while offset < total_size:
                length = min(slice_bytes, total_size - offset)
                chunks.append((offset, length))
                offset += length
            stream_count = min(max_streams, max(1, len(chunks)))
            buckets: list[list[tuple[int, int]]] = [[] for _ in range(stream_count)]
            for idx, item in enumerate(chunks):
                buckets[idx % stream_count].append(item)

            async def _worker(worker_chunks: list[tuple[int, int]]) -> None:
                for i in range(0, len(worker_chunks), 8):
                    batch = worker_chunks[i : i + 8]
                    for attempt in range(3):
                        mrd = await AsyncMultiRangeDownloader.create_mrd(
                            client, bucket_name=bucket, object_name=obj_name
                        )
                        try:
                            reqs = [(start, length, _PwriteBuffer(fd, start)) for start, length in batch]
                            await mrd.download_ranges(reqs)
                            for _, expected, buf in reqs:
                                if buf.written != expected:
                                    raise IOError(f"Short gRPC read {buf.written} != {expected} for {obj_name}")
                            break
                        except Exception as exc:
                            err_text = str(exc)
                            if "GRPC_BIDI_READ_OBJECT_NOT_ALLOWLISTED" in err_text or attempt == 2:
                                raise
                            await asyncio.sleep(0.5 * (attempt + 1))
                        finally:
                            await mrd.close()

            await asyncio.gather(*[_worker(b) for b in buckets if b])

        try:
            await asyncio.gather(*[_download_one(name, size) for name, size in large_objects])
        finally:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                closed = close_fn()
                if asyncio.iscoroutine(closed):
                    await closed

    with ThreadPoolExecutor(max_workers=1) as runner:
        runner.submit(asyncio.run, _run()).result()


DEFAULT_EXCLUDED_GCS_PREFIXES: tuple[str, ...] = ("voice/duality-kara2/",)


def _normalize_exclude_prefixes(exclude_prefixes: Sequence[str] | None) -> tuple[str, ...]:
    if not exclude_prefixes:
        return ()
    out: list[str] = []
    for raw in exclude_prefixes:
        clean = str(raw or "").strip().lstrip("/")
        if not clean:
            continue
        if not clean.endswith("/"):
            clean = f"{clean}/"
        out.append(clean)
    return tuple(out)


def _should_skip_gcs_object(
    name: str,
    requested_prefixes: set[str],
    exclude_prefixes: Sequence[str] = DEFAULT_EXCLUDED_GCS_PREFIXES,
) -> bool:
    """Exclude directory markers, unused GGUF weights, cache metadata, tainted prefixes, and unrequested legacy 2B turbo."""
    if not name or name.endswith("/") or "/__pycache__/" in name or "/.cache/" in name:
        return True
    normalized = name.lstrip("/")
    for excluded in _normalize_exclude_prefixes(exclude_prefixes):
        if normalized == excluded.rstrip("/") or normalized.startswith(excluded):
            return True
    if name.lower().endswith(".gguf"):
        return True
    if (name == "acestep-v15-turbo" or name.startswith("acestep-v15-turbo/")) and "acestep-v15-turbo" not in requested_prefixes:
        return True
    if name.startswith("modules/transformers_modules/acestep_hyphen_v15_hyphen_turbo/"):
        configured = {
            os.getenv("ACESTEP_CONFIG_PATH", "").strip(),
            os.getenv("ACESTEP_CONFIG_PATH2", "").strip(),
            os.getenv("ACESTEP_CONFIG_PATH3", "").strip(),
        }
        if "acestep-v15-turbo" not in configured:
            return True
    return False


def stage_gcs_prefixes(
    bucket: str,
    prefixes: list[str],
    dest_root: str,
    *,
    exclude_prefixes: Sequence[str] = DEFAULT_EXCLUDED_GCS_PREFIXES,
) -> None:
    """Download GCS prefixes into local tmpfs using DirectPath gRPC + multi-range HTTP."""
    import httpx

    t0 = time.monotonic()
    bucket = bucket.strip()
    if not bucket:
        return
    workers = max(4, min(48, int(os.getenv("ACESTEP_GCS_WORKERS", "32"))))
    chunk_bytes = max(8, int(os.getenv("ACESTEP_GCS_CHUNK_MB", "32"))) * 1024 * 1024
    use_grpc = (os.getenv("ACESTEP_GCS_TRANSPORT") or "https").strip().lower() == "grpc"
    if use_grpc:
        os.environ.setdefault("GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS", "true")
    os.makedirs(dest_root, exist_ok=True)
    requested_prefixes = {raw.strip("/") for raw in prefixes if raw and raw.strip("/")}

    objects: list[tuple[str, int]] = []
    with httpx.Client(timeout=30.0) as list_cli:
        for raw_prefix in prefixes:
            prefix = raw_prefix.strip("/")
            if not prefix:
                continue
            page_token = None
            while True:
                params = {"prefix": f"{prefix}/", "fields": "nextPageToken,items(name,size)"}
                if page_token:
                    params["pageToken"] = page_token
                resp = list_cli.get(
                    f"https://storage.googleapis.com/storage/v1/b/{bucket}/o",
                    params=params,
                    headers={"Authorization": f"Bearer {_cached_gcs_token()}"},
                )
                resp.raise_for_status()
                payload = resp.json()
                for item in payload.get("items") or []:
                    name = str(item.get("name") or "")
                    size = int(item.get("size") or 0)
                    if _should_skip_gcs_object(name, requested_prefixes, exclude_prefixes=exclude_prefixes):
                        continue
                    dest = os.path.join(dest_root, name)
                    if os.path.isfile(dest) and os.path.getsize(dest) == size:
                        continue
                    objects.append((name, size))
                page_token = payload.get("nextPageToken")
                if not page_token:
                    break

    if not objects:
        return

    total_bytes = sum(sz for _, sz in objects)
    large_grpc_objects: list[tuple[str, int]] = []
    work_items: list[tuple[str, str, int, int, int]] = []
    open_fds: dict[str, int] = {}
    part_paths: dict[str, tuple[str, str]] = {}
    grpc_threshold = 32 * 1024 * 1024
    for name, size in objects:
        dest = os.path.join(dest_root, name)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        part = f"{dest}.part"
        fd = os.open(part, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        if size > 0:
            os.ftruncate(fd, size)
        open_fds[name] = fd
        part_paths[name] = (part, dest)
        if size == 0:
            continue
        if use_grpc and size >= grpc_threshold:
            large_grpc_objects.append((name, size))
        elif size <= chunk_bytes:
            work_items.append((name, part, 0, size - 1, size))
        else:
            offset = 0
            while offset < size:
                end = min(size - 1, offset + chunk_bytes - 1)
                work_items.append((name, part, offset, end, size))
                offset = end + 1

    tls = threading.local()
    clients: list[httpx.Client] = []
    clients_lock = Lock()

    def _get_cli() -> httpx.Client:
        cli = getattr(tls, "cli", None)
        if cli is None:
            cli = httpx.Client(
                timeout=httpx.Timeout(connect=10.0, read=60.0, write=10.0, pool=30.0),
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            )
            tls.cli = cli
            with clients_lock:
                clients.append(cli)
        return cli

    def _fetch_range(name: str, start: int, end: int) -> None:
        expected = end - start + 1
        fd = open_fds[name]
        url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{quote(name, safe='')}?alt=media"
        for attempt in range(5):
            try:
                pos = start
                with _get_cli().stream(
                    "GET",
                    url,
                    headers={"Authorization": f"Bearer {_cached_gcs_token()}", "Range": f"bytes={start}-{end}"},
                ) as r:
                    r.raise_for_status()
                    for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                        if chunk:
                            os.pwrite(fd, chunk, pos)
                            pos += len(chunk)
                if pos - start != expected:
                    raise IOError(f"Short read {pos - start} != {expected} for {name}")
                return
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(0.5 * (attempt + 1))

    transport_used = "grpc" if large_grpc_objects else "https"
    try:
        grpc_fut = None
        grpc_pool = ThreadPoolExecutor(max_workers=1) if (large_grpc_objects and work_items) else None
        try:
            if large_grpc_objects:
                if grpc_pool is not None:
                    grpc_fut = grpc_pool.submit(_stage_objects_grpc, bucket, large_grpc_objects, open_fds)
                else:
                    _stage_objects_grpc(bucket, large_grpc_objects, open_fds)
            if work_items:
                with ThreadPoolExecutor(max_workers=min(workers, max(1, len(work_items)))) as pool:
                    futs = [pool.submit(_fetch_range, n, s, e) for n, _, s, e, _ in work_items]
                    for fut in as_completed(futs):
                        fut.result()
            if grpc_fut is not None:
                grpc_fut.result()
        finally:
            if grpc_pool is not None:
                grpc_pool.shutdown(wait=True, cancel_futures=True)
        for name, fd in list(open_fds.items()):
            os.close(fd)
            open_fds.pop(name, None)
            part, dest = part_paths[name]
            os.replace(part, dest)
    except Exception:
        for name, fd in list(open_fds.items()):
            try:
                os.close(fd)
            except OSError:
                pass
            part, _ = part_paths[name]
            try:
                os.remove(part)
            except OSError:
                pass
        raise
    finally:
        for cli in clients:
            cli.close()

    elapsed = max(time.monotonic() - t0, 0.001)
    print(
        f"[API Server] GCS[{transport_used}] staged {prefixes} ({total_bytes / (1024**3):.2f} GiB, {len(objects)} files) "
        f"in {elapsed:.2f}s ({(total_bytes / 1e6) / elapsed:.0f} MB/s)",
        flush=True,
    )


def evict_staged_weights(model_dir: str) -> None:
    """Remove large .safetensors shards after weights are resident in GPU VRAM, freeing tmpfs RAM."""
    if not model_dir or not os.path.isdir(model_dir):
        return
    freed = 0
    for root, _, files in os.walk(model_dir):
        for fname in files:
            fpath = os.path.join(root, fname)
            if fname.endswith((".safetensors", ".bin")) and os.path.getsize(fpath) > 50 * 1024 * 1024:
                try:
                    freed += os.path.getsize(fpath)
                    os.remove(fpath)
                except OSError:
                    pass
    if freed:
        print(f"[API Server] Evicted {freed / (1024**3):.2f} GiB staged shards from {model_dir}", flush=True)
