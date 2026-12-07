"""Cross-pod Valkey binary audio cache and shared /dev/shm remote URL cache."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
from threading import Lock, get_ident
import time
from typing import Any, Optional
import urllib.parse

from acestep.api.net import download_url

_BINARY_REDIS_CLIENTS: dict[int, Any] = {}
_URL_LOCKS_GUARD = Lock()
_URL_LOCKS: dict[str, Lock] = {}
_MAX_URL_CACHE_FILES = 32
_AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac")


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
    except Exception:
        return None


def cache_audio_file(store: Any, file_path: str | Path, ttl_seconds: int = 900) -> None:
    try:
        client = getattr(store, "client", None)
        path = Path(file_path)
        if client is None or not path.is_file():
            return
        file_size = path.stat().st_size
        if file_size > 96 * 1024 * 1024:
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
            except Exception:
                pass
            finally:
                try:
                    client.delete(pending_key)
                except Exception:
                    pass

        if file_size <= 256 * 1024:
            _write_valkey()
        else:
            try:
                client.set(pending_key, "1", ex=60)
            except Exception:
                pass
            import threading

            threading.Thread(target=_write_valkey, daemon=True).start()
    except Exception:
        pass


def cache_audio_files(store: Any, paths: list[str | Path], *, max_workers: int = 4) -> None:
    if len(paths) > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(paths))) as pool:
            list(pool.map(lambda p: cache_audio_file(store, p), paths))
    elif paths:
        cache_audio_file(store, paths[0])


def fetch_cached_audio_bytes(store: Any, target_path: str | Path) -> Optional[bytes]:
    client = getattr(store, "client", None)
    name = Path(target_path).name
    if not name or client is None:
        return None
    bin_client = _binary_redis_client(client)
    bin_key = f"worker:audio:bin:{name}"
    pending_key = f"worker:audio-pending:{name}"
    deadline = time.monotonic() + 15.0
    while True:
        try:
            if bin_client is not None:
                raw = bin_client.get(bin_key)
                if isinstance(raw, (bytes, bytearray)) and raw:
                    return bytes(raw)
        except Exception:
            pass
        try:
            import base64

            encoded = client.get(f"worker:audio:{name}")
            if encoded:
                return base64.b64decode(encoded)
        except Exception:
            pass
        try:
            if not client.exists(pending_key) or time.monotonic() >= deadline:
                return None
        except Exception:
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
    except Exception:
        pass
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


def _url_lock(key: str) -> Lock:
    with _URL_LOCKS_GUARD:
        lock = _URL_LOCKS.get(key)
        if lock is None:
            if len(_URL_LOCKS) > 256:
                _URL_LOCKS.clear()
            lock = Lock()
            _URL_LOCKS[key] = lock
        return lock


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
        download_url(src, temp_target)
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
        download_url(src, tmp_path)
        os.replace(tmp_path, cached_path)
        _prune_url_cache(cache_dir, max_files=max_files)
        return cached_path
