"""Lifespan bootstrap helpers for API server runtime state initialization."""

from __future__ import annotations

import asyncio
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from typing import Any, Callable
from acestep.api.jobs.durable import DurableQueue


@dataclass
class LifespanRuntime:
    """Runtime objects returned after lifespan state initialization."""

    cache_root: str
    tmp_root: str
    handler: Any
    llm_handler: Any
    handler2: Any
    handler3: Any
    config_path2: str
    config_path3: str
    executor: ThreadPoolExecutor


def _initialize_local_cache(app: Any, cache_root: str) -> None:
    """Initialize local cache store when optional dependency is available."""

    try:
        from acestep.local_cache import get_local_cache

        local_cache_dir = os.path.join(cache_root, "local_redis")
        app.state.local_cache = get_local_cache(local_cache_dir)
    except ImportError:
        app.state.local_cache = None


def _parse_gcs_uri(uri: str) -> tuple[str, str] | None:
    raw = (uri or "").strip()
    if not raw.startswith("gs://"):
        return None
    rest = raw[5:]
    if "/" not in rest:
        return None
    bucket, obj = rest.split("/", 1)
    return (bucket.strip(), obj.strip()) if bucket.strip() and obj.strip() else None


def _gcs_access_token() -> str:
    import httpx
    resp = httpx.get(
        "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
        headers={"Metadata-Flavor": "Google"},
        timeout=5.0,
    )
    resp.raise_for_status()
    return str(resp.json()["access_token"])


_GCS_TOKEN_LOCK = Lock()
_GCS_TOKEN_CACHE: tuple[str, float] = ("", 0.0)


def _cached_gcs_token() -> str:
    import time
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
        self._pos = start_offset
        self.written = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        if not data:
            return 0
        n = os.pwrite(self._fd, data, self._pos)
        self._pos += n
        self.written += n
        return n


def _stage_objects_grpc(
    bucket: str,
    large_objects: list[tuple[str, int]],
    open_fds: dict[str, int],
) -> None:
    from google.cloud.storage.asyncio.async_grpc_client import AsyncGrpcClient
    from google.cloud.storage.asyncio.async_multi_range_downloader import AsyncMultiRangeDownloader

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
            stream_count = min(12, max(1, len(chunks)))
            buckets: list[list[tuple[int, int]]] = [[] for _ in range(stream_count)]
            for idx, item in enumerate(chunks):
                buckets[idx % stream_count].append(item)

            async def _worker(worker_chunks: list[tuple[int, int]]) -> None:
                mrd = await AsyncMultiRangeDownloader.create_mrd(
                    client, bucket_name=bucket, object_name=obj_name
                )
                try:
                    for i in range(0, len(worker_chunks), 8):
                        batch = worker_chunks[i : i + 8]
                        reqs = [(start, length, _PwriteBuffer(fd, start)) for start, length in batch]
                        await mrd.download_ranges(reqs)
                        for _, expected, buf in reqs:
                            if buf.written != expected:
                                raise IOError(f"Short gRPC read {buf.written} != {expected} for {obj_name}")
                finally:
                    await mrd.close()

            await asyncio.gather(*[_worker(b) for b in buckets if b])

        await asyncio.gather(*[_download_one(name, size) for name, size in large_objects])

    with ThreadPoolExecutor(max_workers=1) as runner:
        runner.submit(asyncio.run, _run()).result()


def stage_gcs_prefixes(bucket: str, prefixes: list[str], dest_root: str) -> None:
    """Download GCS prefixes into local tmpfs using DirectPath gRPC + multi-range HTTP (video pattern)."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from urllib.parse import quote
    import httpx

    t0 = time.monotonic()
    bucket = bucket.strip()
    if not bucket:
        return
    workers = max(4, min(48, int(os.getenv("ACESTEP_GCS_WORKERS", "32"))))
    chunk_bytes = max(8, int(os.getenv("ACESTEP_GCS_CHUNK_MB", "32"))) * 1024 * 1024
    use_grpc = os.getenv("ACESTEP_GCS_TRANSPORT", "grpc").strip().lower() == "grpc"
    os.makedirs(dest_root, exist_ok=True)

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
                    if not name or name.endswith("/") or "/__pycache__/" in name:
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
        if large_grpc_objects:
            _stage_objects_grpc(bucket, large_grpc_objects, open_fds)
        if work_items:
            with ThreadPoolExecutor(max_workers=min(workers, max(1, len(work_items)))) as pool:
                futs = [pool.submit(_fetch_range, n, s, e) for n, _, s, e, _ in work_items]
                for fut in as_completed(futs):
                    fut.result()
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
    import gc
    gc.collect()
    freed = 0
    for root, _, files in os.walk(model_dir):
        for fname in files:
            if fname.endswith((".safetensors", ".bin")) and os.path.getsize(os.path.join(root, fname)) > 50 * 1024 * 1024:
                fpath = os.path.join(root, fname)
                try:
                    freed += os.path.getsize(fpath)
                    os.remove(fpath)
                except OSError:
                    pass
    if freed:
        gc.collect()
        print(f"[API Server] Evicted {freed / (1024**3):.2f} GiB staged shards from {model_dir}", flush=True)


def hydrate_compile_cache_from_gcs(compile_root: str) -> bool:
    parsed = _parse_gcs_uri(os.getenv("ACESTEP_COMPILE_CACHE_GCS", ""))
    if not parsed or not compile_root:
        return False
    bucket, obj = parsed
    try:
        import tarfile
        from urllib.parse import quote
        import httpx

        token = _gcs_access_token()
        url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{quote(obj, safe='')}?alt=media"
        tar_path = os.path.join(os.path.dirname(compile_root), "compile_cache.tar")
        with httpx.stream("GET", url, headers={"Authorization": f"Bearer {token}"}, timeout=120.0) as resp:
            if resp.status_code == 404:
                print(f"[API Server] Compile cache not found at gs://{bucket}/{obj} (will publish after warmup)")
                return False
            resp.raise_for_status()
            os.makedirs(compile_root, exist_ok=True)
            with open(tar_path, "wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
        with tarfile.open(tar_path, "r:*") as tf:
            tf.extractall(compile_root)
        try:
            os.remove(tar_path)
        except OSError:
            pass
        print(f"[API Server] Hydrated compile cache from gs://{bucket}/{obj} -> {compile_root}")
        return True
    except Exception as exc:
        print(f"[API Server] Compile cache hydrate skipped: {exc}")
        return False


def publish_compile_cache_to_gcs(compile_root: str) -> None:
    parsed = _parse_gcs_uri(os.getenv("ACESTEP_COMPILE_CACHE_GCS", ""))
    if not parsed or not compile_root or not os.path.isdir(compile_root):
        return
    bucket, obj = parsed
    try:
        import tarfile
        from urllib.parse import quote
        import httpx

        tar_path = os.path.join(os.path.dirname(compile_root), f"compile_cache_{os.getpid()}.tar")
        with tarfile.open(tar_path, "w") as tf:
            for name in ("inductor", "triton"):
                sub = os.path.join(compile_root, name)
                if os.path.isdir(sub):
                    tf.add(sub, arcname=name)
        size = os.path.getsize(tar_path)
        if size <= 10240:
            os.remove(tar_path)
            return
        token = _gcs_access_token()
        url = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?uploadType=media&name={quote(obj, safe='')}"
        with open(tar_path, "rb") as fh:
            resp = httpx.post(
                url,
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/x-tar"},
                content=fh,
                timeout=300.0,
            )
            resp.raise_for_status()
        print(f"[API Server] Published compile cache ({size / (1024 * 1024):.1f} MB) -> gs://{bucket}/{obj}")
    except Exception as exc:
        print(f"[API Server] Compile cache publish skipped: {exc}")
    finally:
        try:
            if "tar_path" in locals() and os.path.exists(tar_path):
                os.remove(tar_path)
        except OSError:
            pass


def initialize_lifespan_runtime(
    *,
    app: Any,
    store: Any,
    queue_maxsize: int,
    avg_window: int,
    initial_avg_job_seconds: float,
    get_project_root: Callable[[], str],
    initialize_training_state_fn: Callable[[Any], None],
    ace_handler_cls: Callable[[], Any],
    llm_handler_cls: Callable[[], Any],
) -> LifespanRuntime:
    """Initialize process environment, model handlers, and app.state runtime fields."""

    for proxy_var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]:
        os.environ.pop(proxy_var, None)

    project_root = get_project_root()
    cache_root = os.path.join(project_root, ".cache", "acestep")
    tmp_root = (os.getenv("ACESTEP_TMPDIR") or os.path.join(cache_root, "tmp")).strip()
    checkpoints_root = (os.getenv("ACESTEP_CHECKPOINTS_DIR") or os.getenv("CHECKPOINTS_DIR") or "").strip()
    checkpoints_writable = bool(checkpoints_root and os.path.isdir(checkpoints_root) and os.access(checkpoints_root, os.W_OK))
    if checkpoints_root and os.path.isdir(checkpoints_root) and not checkpoints_writable:
        import shutil
        writable_hf = os.path.join(tmp_root, "hf")
        os.makedirs(writable_hf, exist_ok=True)
        for sub in ("hub", "modules"):
            src = os.path.join(checkpoints_root, sub)
            dst = os.path.join(writable_hf, sub)
            if os.path.isdir(src) and not os.path.exists(dst):
                try:
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                except Exception as exc:
                    print(f"[API Server] Warning: failed to stage {sub} into {writable_hf}: {exc}")
        os.environ["HF_HOME"] = writable_hf
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    persistent_compile_root = None
    if checkpoints_writable:
        arch_tag = "cpu"
        try:
            import torch
            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability(0)
                arch_tag = f"sm_{major}{minor}_pt{torch.__version__.split('+')[0]}"
        except Exception:
            pass
        persistent_compile_root = os.path.join(checkpoints_root, ".cache", "compile", arch_tag)
    triton_cache_root = (
        os.getenv("TRITON_CACHE_DIR")
        or (os.path.join(persistent_compile_root, "triton") if persistent_compile_root else os.path.join(cache_root, "triton"))
    ).strip()
    inductor_cache_root = (
        os.getenv("TORCHINDUCTOR_CACHE_DIR")
        or (os.path.join(persistent_compile_root, "inductor") if persistent_compile_root else os.path.join(cache_root, "torchinductor"))
    ).strip()

    for path in [cache_root, tmp_root, triton_cache_root, inductor_cache_root]:
        try:
            os.makedirs(path, exist_ok=True)
        except Exception:
            pass
    compile_parent = os.path.dirname(inductor_cache_root)
    app.state._compile_cache_hydrated = hydrate_compile_cache_from_gcs(compile_parent)
    app.state._compile_cache_root = compile_parent
    app.state._compile_cache_count_before = sum(len(files) for _, _, files in os.walk(compile_parent)) if os.path.isdir(compile_parent) else 0

    if os.getenv("ACESTEP_TMPDIR"):
        os.environ["TMPDIR"] = tmp_root
        os.environ["TEMP"] = tmp_root
        os.environ["TMP"] = tmp_root
    else:
        os.environ.setdefault("TMPDIR", tmp_root)
        os.environ.setdefault("TEMP", tmp_root)
        os.environ.setdefault("TMP", tmp_root)

    os.environ["TRITON_CACHE_DIR"] = triton_cache_root
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_cache_root
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    try:
        from torch._inductor.runtime import cache_dir_utils
        if hasattr(cache_dir_utils.cache_dir, "cache_clear"):
            cache_dir_utils.cache_dir.cache_clear()
    except Exception:
        pass

    from acestep.api.training import role
    app.state.role = role()
    app.state.training_ready = False
    app.state.training_artifact_root = os.getenv("ACESTEP_TRAINING_ARTIFACT_ROOT", os.path.join(cache_root, "training"))
    os.makedirs(app.state.training_artifact_root, exist_ok=True)
    handler = ace_handler_cls() if app.state.role == "generation" else None
    llm_handler = llm_handler_cls()
    init_lock = asyncio.Lock()
    app.state._initialized = False
    app.state._init_error = None
    app.state._init_lock = init_lock

    app.state.llm_handler = llm_handler
    app.state._llm_initialized = False
    app.state._llm_init_error = None
    app.state._llm_init_lock = Lock()
    app.state._llm_lazy_load_disabled = False

    handler2 = None
    handler3 = None
    config_path2 = os.getenv("ACESTEP_CONFIG_PATH2", "").strip()
    config_path3 = os.getenv("ACESTEP_CONFIG_PATH3", "").strip()
    if config_path2 and app.state.role == "generation":
        handler2 = ace_handler_cls()
    if config_path3 and app.state.role == "generation":
        handler3 = ace_handler_cls()

    app.state.handler2 = handler2
    app.state.handler3 = handler3
    app.state._initialized2 = False
    app.state._initialized3 = False
    app.state._init_error2 = None
    app.state._init_error3 = None
    app.state._config_path = os.getenv("ACESTEP_CONFIG_PATH", "acestep-v15-turbo")
    app.state._config_path2 = config_path2
    app.state._config_path3 = config_path3

    max_workers = int(os.getenv("ACESTEP_API_WORKERS", "1"))
    if max_workers != 1:
        raise RuntimeError("One GPU executor is required")
    queue_workers = max(1, int(os.getenv("ACESTEP_QUEUE_WORKERS", "1")))
    executor = ThreadPoolExecutor(max_workers=queue_workers)

    app.state.job_queue = DurableQueue(store, maxsize=queue_maxsize)
    app.state.job_queue.app_state = app.state
    app.state.pending_ids = deque()
    app.state.pending_lock = asyncio.Lock()
    app.state.job_temp_files = {}
    app.state.job_temp_files_lock = asyncio.Lock()
    app.state.stats_lock = asyncio.Lock()
    app.state.recent_durations = deque(maxlen=avg_window)
    app.state.avg_job_seconds = initial_avg_job_seconds

    app.state.handler = handler
    app.state.executor = executor
    app.state.job_store = store
    app.state._python_executable = sys.executable
    initialize_training_state_fn(app)

    app.state.temp_audio_dir = os.path.join(tmp_root, "api_audio")
    os.makedirs(app.state.temp_audio_dir, exist_ok=True)
    app.state.local_cache = None  # Durable store is the query authority.

    return LifespanRuntime(
        cache_root=cache_root,
        tmp_root=tmp_root,
        handler=handler,
        llm_handler=llm_handler,
        handler2=handler2,
        handler3=handler3,
        config_path2=config_path2,
        config_path3=config_path3,
        executor=executor,
    )
