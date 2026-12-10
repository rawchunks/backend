"""Cross-pod GCS audio staging (with local Valkey fallback) and shared /dev/shm remote URL cache."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
import sys
import threading
from threading import Lock, get_ident
import time
from typing import Any, Iterator, Optional
import urllib.parse

from acestep.api.net import download_url

_BINARY_REDIS_CLIENTS: dict[int, Any] = {}
_GCS_BUCKET_LOCK = Lock()
_GCS_BUCKET_CACHE: tuple[str, Any] = ("", None)
_GCS_AUDIO_PREFIX = "tmp-audio/"
_MAX_CACHED_AUDIO_BYTES = 96 * 1024 * 1024
_URL_LOCKS_GUARD = Lock()
_URL_LOCKS: dict[str, list[Any]] = {}
_MAX_URL_CACHE_FILES = 32
_VALKEY_UPLOAD_TIMEOUT_SEC = 15.0
_AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".safetensors", ".pt")


def _gcs_bucket_name() -> str:
    raw = os.environ.get("ACESTEP_GCS_BUCKET", "").strip()
    if raw.startswith("gs://"):
        raw = raw[5:].split("/", 1)[0].strip()
    return raw.strip("/")


def audio_cache_enabled() -> bool:
    return bool(_gcs_bucket_name()) or os.environ.get("ACESTEP_CACHE_STEMS_IN_REDIS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _gcs_audio_bucket() -> Any:
    global _GCS_BUCKET_CACHE
    bucket_name = _gcs_bucket_name()
    if not bucket_name:
        return None
    cached_name, cached_bucket = _GCS_BUCKET_CACHE
    if cached_name == bucket_name and cached_bucket is not None:
        return cached_bucket
    with _GCS_BUCKET_LOCK:
        cached_name, cached_bucket = _GCS_BUCKET_CACHE
        if cached_name == bucket_name and cached_bucket is not None:
            return cached_bucket
        try:
            from google.cloud import storage

            bucket = storage.Client().bucket(bucket_name)
        except Exception as exc:
            print(
                f"[Media] Warning: failed to initialize GCS audio bucket {bucket_name!r}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return None
        _GCS_BUCKET_CACHE = (bucket_name, bucket)
        return bucket


def _find_spec_safe(module_name: str) -> bool:
    if module_name in sys.modules:
        return True
    parts = module_name.split(".")
    for idx in range(1, len(parts) + 1):
        prefix = ".".join(parts[:idx])
        if prefix in sys.modules:
            continue
        if importlib.util.find_spec(prefix) is None:
            return False
    return True


def _is_gcs_not_found(exc: BaseException) -> bool:
    if isinstance(exc, FileNotFoundError):
        return True
    for mod_name in ("google.api_core.exceptions", "google.cloud.exceptions"):
        if _find_spec_safe(mod_name):
            mod = importlib.import_module(mod_name)
            not_found_cls = getattr(mod, "NotFound", None)
            if isinstance(not_found_cls, type) and isinstance(exc, not_found_cls):
                return True
    return type(exc).__name__ == "NotFound" and getattr(exc, "code", 404) == 404


def _upload_timeout_sec() -> float:
    raw = os.getenv("ACESTEP_VALKEY_UPLOAD_TIMEOUT_SEC", "").strip()
    if not raw:
        return _VALKEY_UPLOAD_TIMEOUT_SEC
    try:
        return max(0.0, float(raw))
    except ValueError as exc:
        print(
            f"[Media] Warning: invalid ACESTEP_VALKEY_UPLOAD_TIMEOUT_SEC={raw!r}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return _VALKEY_UPLOAD_TIMEOUT_SEC


def _set_pending_flags(client: Any, pending_keys: list[str], ttl_seconds: int = 60) -> None:
    if client is None or not pending_keys:
        return
    pipeline_fn = getattr(client, "pipeline", None)
    if callable(pipeline_fn):
        try:
            try:
                pipe = pipeline_fn(transaction=False)
            except TypeError:
                pipe = pipeline_fn()
            if hasattr(pipe, "__enter__") and hasattr(pipe, "__exit__"):
                with pipe:
                    for key in pending_keys:
                        pipe.set(key, "1", ex=ttl_seconds)
                    pipe.execute()
            else:
                for key in pending_keys:
                    pipe.set(key, "1", ex=ttl_seconds)
                pipe.execute()
            return
        except Exception as exc:
            print(
                f"[Media] Warning: Valkey pipeline pending flag set failed ({len(pending_keys)} keys): {exc}",
                file=sys.stderr,
                flush=True,
            )
            return
    for key in pending_keys:
        try:
            client.set(key, "1", ex=ttl_seconds)
        except Exception as exc:
            print(
                f"[Media] Warning: Valkey set({key}) failed: {exc}",
                file=sys.stderr,
                flush=True,
            )


def _collect_valid_audio_paths(paths: list[str | Path]) -> list[Path]:
    valid: list[Path] = []
    seen: set[str] = set()
    for raw_path in paths:
        if not raw_path:
            continue
        path = Path(raw_path)
        if not path.is_file():
            continue
        try:
            file_size = path.stat().st_size
        except OSError as exc:
            print(f"[Media] Warning: failed to stat audio file {path}: {exc}", file=sys.stderr, flush=True)
            continue
        if file_size > _MAX_CACHED_AUDIO_BYTES:
            continue
        if path.name in seen:
            continue
        seen.add(path.name)
        valid.append(path)
    return valid


def _stage_audio_files_gcs(
    store: Any,
    bucket: Any,
    paths: list[str | Path],
    *,
    max_workers: int = 4,
) -> None:
    valid_paths = _collect_valid_audio_paths(paths)
    if not valid_paths:
        return
    client = getattr(store, "client", None)
    entries = [
        (path, f"{_GCS_AUDIO_PREFIX}{path.name}", f"worker:audio-pending:{path.name}")
        for path in valid_paths
    ]
    _set_pending_flags(client, [pending_key for _, _, pending_key in entries], ttl_seconds=60)
    sem = threading.Semaphore(max(1, min(max_workers, len(entries))))
    threads: list[threading.Thread] = []

    def _upload_one(src_path: Path, blob_name: str, pending_key: str) -> None:
        try:
            with sem:
                bucket.blob(blob_name).upload_from_filename(str(src_path))
        except Exception as exc:
            print(
                f"[Media] Warning: GCS audio upload failed for {blob_name}: {exc}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            if client is not None:
                try:
                    client.delete(pending_key)
                except Exception as exc:
                    print(
                        f"[Media] Warning: Valkey delete({pending_key}) failed: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )

    for src_path, blob_name, pending_key in entries:
        thread = threading.Thread(
            target=_upload_one,
            args=(src_path, blob_name, pending_key),
            name=f"gcs-audio-upload-{src_path.name}",
            daemon=True,
        )
        try:
            thread.start()
            threads.append(thread)
        except Exception as exc:
            print(
                f"[Media] Warning: failed to start GCS upload thread for {blob_name}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            if client is not None:
                try:
                    client.delete(pending_key)
                except Exception as del_exc:
                    print(
                        f"[Media] Warning: Valkey delete({pending_key}) failed: {del_exc}",
                        file=sys.stderr,
                        flush=True,
                    )

    timeout = _upload_timeout_sec()
    if timeout > 0:
        deadline = time.monotonic() + timeout
        for thread in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(timeout=remaining)


def _download_gcs_audio(bucket: Any, blob_name: str) -> Optional[bytes]:
    try:
        raw = bucket.blob(blob_name).download_as_bytes()
        if isinstance(raw, (bytes, bytearray)) and raw:
            return bytes(raw)
    except Exception as exc:
        if not _is_gcs_not_found(exc):
            print(
                f"[Media] Warning: GCS audio download failed for {blob_name}: {exc}",
                file=sys.stderr,
                flush=True,
            )
    return None


def _binary_redis_client(client: Any) -> Any:
    if client is None:
        return None
    pool = getattr(client, "connection_pool", None)
    if pool is None or not hasattr(pool, "connection_kwargs"):
        return None
    key = id(pool)
    cached = _BINARY_REDIS_CLIENTS.get(key)
    if cached is not None:
        return cached
    try:
        import redis

        kwargs = dict(pool.connection_kwargs)
        kwargs["decode_responses"] = False
        conn_cls = getattr(pool, "connection_class", None)
        if conn_cls is not None:
            bin_pool = redis.ConnectionPool(connection_class=conn_cls, **kwargs)
        else:
            bin_pool = redis.ConnectionPool(**kwargs)
        bin_client = redis.Redis(connection_pool=bin_pool)
        _BINARY_REDIS_CLIENTS[key] = bin_client
        return bin_client
    except Exception as exc:
        print(
            f"[Media] Warning: failed to create binary Redis client: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None


def cache_audio_file(store: Any, file_path: str | Path, ttl_seconds: int = 900) -> None:
    try:
        bucket = _gcs_audio_bucket()
        if bucket is not None:
            _stage_audio_files_gcs(store, bucket, [file_path], max_workers=1)
            return
        if _gcs_bucket_name():
            return
        client = getattr(store, "client", None)
        path = Path(file_path)
        if client is None or not path.is_file():
            return
        file_size = path.stat().st_size
        if file_size > _MAX_CACHED_AUDIO_BYTES:
            return
        pending_key = f"worker:audio-pending:{path.name}"
        bin_key = f"worker:audio:bin:{path.name}"
        bin_client = _binary_redis_client(client)

        def _write_valkey() -> None:
            try:
                raw = path.read_bytes()
                if bin_client is not None:
                    bin_client.set(bin_key, raw, ex=ttl_seconds)
                else:
                    import base64

                    client.set(
                        f"worker:audio:{path.name}",
                        base64.b64encode(raw).decode("ascii"),
                        ex=ttl_seconds,
                    )
            except Exception as exc:
                print(
                    f"[Media] Warning: Valkey audio cache write failed for {path.name}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                try:
                    client.delete(pending_key)
                except Exception as exc:
                    print(
                        f"[Media] Warning: Valkey delete({pending_key}) failed: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )

        if file_size <= 256 * 1024:
            _write_valkey()
        else:
            _set_pending_flags(client, [pending_key], ttl_seconds=60)
            upload_thread = threading.Thread(target=_write_valkey, name="valkey-audio-upload", daemon=True)
            upload_thread.start()
            timeout = _upload_timeout_sec()
            if timeout > 0:
                upload_thread.join(timeout=timeout)
    except Exception as exc:
        print(
            f"[Media] Warning: cache_audio_file failed for {file_path}: {exc}",
            file=sys.stderr,
            flush=True,
        )


def cache_audio_files(store: Any, paths: list[str | Path], *, max_workers: int = 4) -> None:
    if not paths:
        return
    try:
        bucket = _gcs_audio_bucket()
        if bucket is not None:
            _stage_audio_files_gcs(store, bucket, paths, max_workers=max_workers)
            return
        if _gcs_bucket_name():
            return
    except Exception as exc:
        print(
            f"[Media] Warning: GCS batch audio staging failed: {exc}",
            file=sys.stderr,
            flush=True,
        )
        if _gcs_bucket_name():
            return
    if len(paths) > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(paths))) as pool:
            list(pool.map(lambda p: cache_audio_file(store, p), paths))
    else:
        cache_audio_file(store, paths[0])


def fetch_cached_audio_bytes(store: Any, target_path: str | Path) -> Optional[bytes]:
    client = getattr(store, "client", None)
    name = Path(target_path).name
    if not name:
        return None
    pending_key = f"worker:audio-pending:{name}"
    bucket = _gcs_audio_bucket()
    if bucket is not None:
        blob_name = f"{_GCS_AUDIO_PREFIX}{name}"
        deadline = time.monotonic() + 15.0
        while True:
            raw = _download_gcs_audio(bucket, blob_name)
            if raw is not None:
                return raw
            if client is None or time.monotonic() >= deadline:
                return None
            try:
                is_pending = bool(client.exists(pending_key))
            except Exception as exc:
                print(
                    f"[Media] Warning: Valkey exists({pending_key}) failed: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                return None
            if not is_pending:
                # Re-check GCS once after pending_key clears to close upload->delete race.
                return _download_gcs_audio(bucket, blob_name)
            time.sleep(0.05)
    if _gcs_bucket_name() or client is None:
        return None
    bin_client = _binary_redis_client(client)
    bin_key = f"worker:audio:bin:{name}"
    deadline = time.monotonic() + 15.0

    def _read_valkey_audio() -> Optional[bytes]:
        try:
            if bin_client is not None:
                raw = bin_client.get(bin_key)
                if isinstance(raw, (bytes, bytearray)) and raw:
                    return bytes(raw)
        except Exception as exc:
            print(
                f"[Media] Warning: Valkey binary get({bin_key}) failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
        try:
            import base64

            encoded = client.get(f"worker:audio:{name}")
            if encoded:
                return base64.b64decode(encoded)
        except Exception as exc:
            print(
                f"[Media] Warning: Valkey get(worker:audio:{name}) failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
        return None

    while True:
        raw = _read_valkey_audio()
        if raw is not None:
            return raw
        try:
            is_pending = bool(client.exists(pending_key))
        except Exception as exc:
            print(
                f"[Media] Warning: Valkey exists({pending_key}) failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return None
        if not is_pending:
            return _read_valkey_audio()
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.05)


def restore_cached_audio(store: Any, candidate: Path) -> bool:
    if candidate.is_file() or store is None:
        return candidate.is_file()
    try:
        raw = fetch_cached_audio_bytes(store, candidate)
        if raw:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = candidate.parent / f".{candidate.name}.{os.getpid()}.{get_ident()}.tmp"
            tmp_path.write_bytes(raw)
            os.replace(tmp_path, candidate)
            return True
    except Exception as exc:
        print(
            f"[Media] Warning: failed to restore cached audio {candidate}: {exc}",
            file=sys.stderr,
            flush=True,
        )
    return False


def parse_audio_query_path(src: str, *, strict: bool = False) -> tuple[str, urllib.parse.SplitResult]:
    parsed = urllib.parse.urlsplit(src)
    if parsed.path in ("/v1/audio", "/audio") and parsed.query:
        params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        if strict and (set(params) - {"path", "download"} or len(params.get("path", [])) != 1):
            raise ValueError("Invalid audio path query")
        path_vals = params.get("path") or []
        if path_vals and path_vals[0]:
            src = path_vals[0]
            parsed = urllib.parse.urlsplit(src)
    return src, parsed


@contextmanager
def _url_lock(key: str) -> Iterator[None]:
    """Per-URL refcounted lock eliminating races from clearing active lock dicts."""
    with _URL_LOCKS_GUARD:
        entry = _URL_LOCKS.get(key)
        if entry is None:
            entry = [Lock(), 0]
            _URL_LOCKS[key] = entry
        entry[1] += 1
        lock: Lock = entry[0]
    try:
        with lock:
            yield
    finally:
        with _URL_LOCKS_GUARD:
            cur = _URL_LOCKS.get(key)
            if cur is entry:
                cur[1] -= 1
                if cur[1] <= 0:
                    _URL_LOCKS.pop(key, None)


def url_cache_dir() -> Path:
    if not os.getenv("K_SERVICE") and os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        base = Path("/dev/shm/acestep/url_cache")
    else:
        base = Path(os.getenv("ACESTEP_TMPDIR", "/tmp/acestep")) / "url_cache"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _prune_url_cache(cache_dir: Path, max_files: int = _MAX_URL_CACHE_FILES) -> None:
    try:
        files = [p for p in cache_dir.iterdir() if p.is_file() and not p.name.endswith(".tmp")]
        if len(files) <= max_files:
            return
        files.sort(key=lambda p: p.stat().st_mtime)
        for stale in files[: len(files) - max_files]:
            try:
                stale.unlink()
            except OSError:
                pass
    except OSError:
        pass


def fetch_cached_url(
    src: str,
    *,
    temp_target: Optional[Path] = None,
    max_files: int = _MAX_URL_CACHE_FILES,
    require_audio_mime: bool = True,
) -> Path:
    """Download a public/R2 audio URL with per-digest locking and /dev/shm LRU caching."""
    use_cache = (
        "PYTEST_CURRENT_TEST" not in os.environ
        and os.environ.get("ACESTEP_DISABLE_URL_CACHE") != "1"
    )
    if not use_cache and temp_target is not None:
        try:
            temp_target.unlink()
        except FileNotFoundError:
            pass
        download_url(src, temp_target, require_audio_mime=require_audio_mime)
        return temp_target

    cache_dir = url_cache_dir()
    parsed = urllib.parse.urlsplit(src)
    ext = Path(parsed.path).suffix.lower()
    if ext not in _AUDIO_EXTS:
        ext = ".wav"
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()
    cached_path = cache_dir / f"{digest}{ext}"
    if use_cache and cached_path.is_file() and cached_path.stat().st_size > 0:
        try:
            os.utime(cached_path, None)
        except OSError:
            pass
        return cached_path
    with _url_lock(digest):
        if use_cache and cached_path.is_file() and cached_path.stat().st_size > 0:
            return cached_path
        tmp_path = cache_dir / f"{digest}.{os.getpid()}.{get_ident()}.tmp"
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        download_url(src, tmp_path, require_audio_mime=require_audio_mime)
        os.replace(tmp_path, cached_path)
        _prune_url_cache(cache_dir, max_files=max_files)
        return cached_path
