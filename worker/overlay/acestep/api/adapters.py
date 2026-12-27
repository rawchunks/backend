"""Validated, immutable inference artifacts shared by jobs and explicit LoRA loads."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from threading import RLock
from typing import Iterator, Optional, Tuple
import urllib.parse
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

_R2_HOST_BUCKETS = {
    "cdn.rawchunks.space": "songs",
    "pub-3a179a8c0e6548aabadd91de1caee2cf.r2.dev": "versions",
    "pub-796827af14b64d42be0e0357d5d42ce8.r2.dev": "loras",
}
_R2_BUCKET_HOSTS = {bucket: host for host, bucket in _R2_HOST_BUCKETS.items()}


def r2_public_host(bucket: str) -> str:
    """Return the canonical public R2 hostname for a configured application bucket."""
    host = _R2_BUCKET_HOSTS.get(bucket)
    if not host:
        raise ValueError(f"Unknown R2 bucket: {bucket}")
    return host


def _r2_credentials() -> Tuple[str, str]:
    account = os.getenv("CF_ACCOUNT_ID", "").strip()
    token = (os.getenv("CF_GLOBAL_TOKEN") or os.getenv("CF_API_TOKEN") or "").strip()
    return account, token


def _r2_object_url(account: str, bucket: str, segments: list[str]) -> Tuple[str, str]:
    encoded_key = "/".join(urllib.parse.quote(seg, safe="") for seg in segments)
    api_url = (
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{urllib.parse.quote(account, safe='')}/r2/buckets/{bucket}/objects/{encoded_key}"
    )
    return api_url, encoded_key


def r2_upload(key: str, data: bytes, content_type: str, *, bucket: str = "loras") -> Optional[str]:
    """Upload bytes to a Cloudflare R2 bucket via the authenticated API."""
    account, token = _r2_credentials()
    if not account or not token:
        return None
    import httpx

    api_url, encoded_key = _r2_object_url(account, bucket, key.lstrip("/").split("/"))
    resp = httpx.put(
        api_url,
        content=data,
        headers={"Authorization": f"Bearer {token}", "Content-Type": content_type},
        timeout=httpx.Timeout(120.0, connect=10.0),
    )
    resp.raise_for_status()
    return f"https://{r2_public_host(bucket)}/{encoded_key}"


def r2_download(key: str, *, bucket: str = "loras") -> Optional[bytes]:
    """Download bytes from a Cloudflare R2 bucket via the authenticated API."""
    account, token = _r2_credentials()
    if not account or not token:
        return None
    import httpx

    api_url, _ = _r2_object_url(account, bucket, key.lstrip("/").split("/"))
    try:
        resp = httpx.get(
            api_url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=httpx.Timeout(60.0, connect=10.0),
        )
        if resp.status_code == 200 and resp.content:
            return resp.content
    except Exception:
        return None
    return None


def r2_authenticated_request(src_url: str) -> Tuple[str, dict[str, str]]:
    """Rewrite public R2 development URLs to Cloudflare's authenticated R2 API when credentials exist."""
    headers = {"User-Agent": "rawchunks-audio-worker"}
    if "PYTEST_CURRENT_TEST" in os.environ:
        return src_url, headers
    acct, token = _r2_credentials()
    parsed = urllib.parse.urlsplit(src_url)
    host = (parsed.hostname or "").lower()
    bucket = _R2_HOST_BUCKETS.get(host) or (os.getenv("R2_BUCKET_NAME") or "rawchunks-audio-prod").strip()
    if not (re.fullmatch(r"[0-9a-fA-F]{32}", acct) and token and bucket):
        return src_url, headers
    raw_path = parsed.path.lstrip("/")
    if not raw_path or not (
        host in _R2_HOST_BUCKETS or host.endswith(".r2.dev") or host.endswith(".r2.cloudflarestorage.com")
    ):
        return src_url, headers
    segments = [urllib.parse.unquote(seg) for seg in raw_path.split("/") if seg]
    if host.endswith(".r2.cloudflarestorage.com") and segments and segments[0] == bucket:
        segments = segments[1:]
    if not segments:
        return src_url, headers
    api_url, _ = _r2_object_url(acct, bucket, segments)
    return api_url, {**headers, "Authorization": f"Bearer {token}"}

_LOCK = RLock()
_DIGEST_LOCKS_GUARD = RLock()
_DIGEST_LOCKS: dict[str, list[object]] = {}
_FINGERPRINTS: dict[tuple[str, tuple[tuple[str, int, int], ...]], str] = {}
_VERIFIED_FILES: dict[tuple[str, int, int], str] = {}


@contextmanager
def _adapter_digest_lock(digest: str) -> Iterator[None]:
    """Per-digest refcounted lock so distinct adapter downloads run concurrently without blocking."""
    with _DIGEST_LOCKS_GUARD:
        entry = _DIGEST_LOCKS.get(digest)
        if entry is None:
            entry = [RLock(), 0]
            _DIGEST_LOCKS[digest] = entry
        entry[1] = int(entry[1]) + 1
        lock: RLock = entry[0]  # type: ignore[assignment]
    try:
        with lock:
            yield
    finally:
        with _DIGEST_LOCKS_GUARD:
            cur = _DIGEST_LOCKS.get(digest)
            if cur is entry:
                cur[1] = int(cur[1]) - 1
                if int(cur[1]) <= 0:
                    _DIGEST_LOCKS.pop(digest, None)

MAX_ADAPTER_BYTES = 175_000_000
MAX_ADAPTER_CACHE_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB atomic LRU disk cap
_SUPPORTED_XL_MODELS = frozenset({
    "acestep-v15-xl-turbo",
    "acestep-v15-xl-sft",
    "acestep-v15-xl-base",
})


def _hash(path: Path | str) -> str:
    target = Path(path)
    stat = target.stat()
    if stat.st_size >= 65536:
        cache_key = (str(target), stat.st_size, stat.st_mtime_ns)
        cached = _VERIFIED_FILES.get(cache_key)
        if cached is not None:
            return cached
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    hex_digest = digest.hexdigest()
    if stat.st_size >= 65536:
        _VERIFIED_FILES[(str(target), stat.st_size, stat.st_mtime_ns)] = hex_digest
    return hex_digest


def checkpoint_fingerprint(model_dir: Path | str) -> str:
    directory = Path(model_dir).resolve(strict=True)
    files = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and (
            path.suffix in {".safetensors", ".bin"}
            or path.name == "config.json"
            or path.name.endswith(".index.json")
        )
    )
    if not files or not any(path.suffix in {".safetensors", ".bin"} for path in files):
        raise ValueError(f"Checkpoint has no validated weights: {directory}")
    signature = tuple(
        (str(path.relative_to(directory)), path.stat().st_size, path.stat().st_mtime_ns)
        for path in files
    )
    with _LOCK:
        key = (str(directory), signature)
        if key not in _FINGERPRINTS:
            digest = hashlib.sha256()
            for path in files:
                digest.update(str(path.relative_to(directory)).encode() + b"\0")
                digest.update(bytes.fromhex(_hash(path)))
            _FINGERPRINTS[key] = digest.hexdigest()
        return _FINGERPRINTS[key]


def _download(url: str, target: Path | str, maximum: int) -> None:
    artifact_host = r2_public_host("loras")
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != artifact_host or parsed.username or parsed.password:
        raise ValueError("Adapter artifacts must use the configured LoRA object store")
    req_url, req_headers = r2_authenticated_request(url)
    allowed_hosts = {artifact_host}
    rewritten_host = urlparse(req_url).hostname
    if rewritten_host == "api.cloudflare.com":
        allowed_hosts.add("api.cloudflare.com")
    headers = {"User-Agent": "Rawchunks/1", **req_headers}
    with urlopen(Request(req_url, headers=headers), timeout=60) as response:
        if urlparse(response.url).hostname not in allowed_hosts:
            raise ValueError("Adapter artifact redirected outside its object store")
        size = 0
        with Path(target).open("wb") as output:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                size += len(chunk)
                if size > maximum:
                    raise ValueError("Adapter artifact exceeds the supported size")
                output.write(chunk)


def _dir_bytes(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def _evict_adapter_cache_lru(root: Path, *, keep: Path, max_bytes: int = MAX_ADAPTER_CACHE_BYTES) -> None:
    """Atomically evict oldest cached adapter directories when disk cache exceeds ``max_bytes``."""
    entries: list[tuple[int, int, Path]] = []
    total = 0
    for child in root.iterdir():
        if not child.is_dir() or child.name.startswith("adapter-") or child.name.startswith(".evict-"):
            continue
        try:
            mtime_ns = child.stat().st_mtime_ns
        except OSError:
            continue
        size = _dir_bytes(child)
        total += size
        entries.append((mtime_ns, size, child))
    if total <= max_bytes:
        return
    entries.sort(key=lambda item: item[0])
    keep_resolved = keep.resolve(strict=False)
    for _mtime, size, candidate in entries:
        if total <= max_bytes:
            break
        if candidate.resolve(strict=False) == keep_resolved:
            continue
        evict_tmp = root / f".evict-{candidate.name}-{os.getpid()}"
        with _DIGEST_LOCKS_GUARD:
            if candidate.name in _DIGEST_LOCKS:
                continue
            try:
                os.replace(candidate, evict_tmp)
            except OSError:
                continue
        shutil.rmtree(evict_tmp, ignore_errors=True)
        total -= size


def _resolve_expected_fingerprint(state, requested_model: str, manifest_model: str) -> str:
    """Validate manifest model compatibility against resident checkpoint fingerprints."""
    allowed_manifest_models = (
        {"acestep-v15-xl-base", "acestep-v15-xl-sft"}
        if requested_model == "acestep-v15-xl-base"
        else {requested_model}
    )
    if manifest_model not in allowed_manifest_models:
        raise ValueError("Adapter checkpoint is incompatible with the requested resident model")
    fingerprints = getattr(state, "checkpoint_fingerprints", None)
    if fingerprints is None:
        fingerprints = {}
        state.checkpoint_fingerprints = fingerprints
    if manifest_model not in fingerprints:
        fingerprints[manifest_model] = checkpoint_fingerprint(Path(state._checkpoint_dir) / manifest_model)
    return fingerprints[manifest_model]


def _validate_manifest_and_files(manifest: dict, state, requested_model: str) -> list[tuple[str, str]]:
    if manifest.get("schema_version") != 1:
        raise ValueError("Adapter checkpoint is incompatible with the requested resident model")
    manifest_model = manifest.get("model")
    if not isinstance(manifest_model, str):
        raise ValueError("Adapter checkpoint is incompatible with the requested resident model")
    expected_fp = _resolve_expected_fingerprint(state, requested_model, manifest_model)
    if manifest.get("checkpoint_fingerprint") != expected_fp:
        raise ValueError("Adapter checkpoint is incompatible with the requested resident model")
    metrics = manifest.get("metrics", {})
    if (
        not isinstance(metrics.get("optimizer_steps"), int)
        or metrics["optimizer_steps"] < 1
        or any(
            not isinstance(metrics.get(key), (int, float)) or not math.isfinite(metrics[key])
            for key in ("final_loss", "effective_update_norm")
        )
        or metrics["effective_update_norm"] <= 0
    ):
        raise ValueError("Adapter has no validated effective training update")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Adapter manifest contains no files")
    pairs: list[tuple[str, str]] = []
    names: set[str] = set()
    for item in files:
        name, checksum = item.get("filename"), item.get("digest")
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or name in {".", "..", "manifest.json"}
            or "\\" in name
            or name in names
            or not isinstance(checksum, str)
            or len(checksum) != 64
        ):
            raise ValueError("Invalid adapter artifact entry")
        names.add(name)
        pairs.append((name, checksum))
    if "adapter_config.json" not in names or not any(name.endswith(".safetensors") for name in names):
        raise ValueError("Adapter configuration and inference weights are required")
    return pairs


def materialize_adapter(state, url: str, digest: str, model: str) -> str:
    if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("A SHA256 adapter manifest digest is required")
    if model not in _SUPPORTED_XL_MODELS:
        raise ValueError("An exact XL checkpoint is required for adapter loading")
    root = Path(os.getenv("ACESTEP_ADAPTER_CACHE", str(Path(state._checkpoint_dir) / "runtime" / "adapters")))
    root.mkdir(parents=True, exist_ok=True)
    max_cache_bytes = int(os.getenv("ACESTEP_ADAPTER_CACHE_MAX_BYTES", str(MAX_ADAPTER_CACHE_BYTES)))
    destination = root / digest
    def _verify_cached_dir() -> Optional[str]:
        if not destination.is_dir():
            return None
        manifest_path = destination / "manifest.json"
        if not manifest_path.is_file() or _hash(manifest_path) != digest:
            raise ValueError("Adapter manifest checksum mismatch")
        manifest = json.loads(manifest_path.read_text())
        pairs = _validate_manifest_and_files(manifest, state, model)
        for name, checksum in pairs:
            path = destination / name
            if not path.is_file() or _hash(path) != checksum:
                raise ValueError(f"Adapter file checksum mismatch: {name}")
        config_path = destination / "adapter_config.json"
        if not isinstance(json.loads(config_path.read_text()), dict):
            raise ValueError("Invalid adapter configuration")
        try:
            os.utime(destination, None)
        except OSError:
            pass
        return str(destination)

    with _adapter_digest_lock(digest):
        cached = _verify_cached_dir()
        if cached is not None:
            return cached
        temporary = Path(tempfile.mkdtemp(prefix="adapter-", dir=root))
        try:
            _download(url, temporary / "manifest.json", 1024 * 1024)
            if _hash(temporary / "manifest.json") != digest:
                raise ValueError("Adapter manifest checksum mismatch")
            manifest = json.loads((temporary / "manifest.json").read_text())
            pairs = _validate_manifest_and_files(manifest, state, model)
            for name, checksum in pairs:
                path = temporary / name
                _download(urljoin(url, name), path, MAX_ADAPTER_BYTES)
                if _hash(path) != checksum:
                    raise ValueError(f"Adapter file checksum mismatch: {name}")
            config_path = temporary / "adapter_config.json"
            if not isinstance(json.loads(config_path.read_text()), dict):
                raise ValueError("Invalid adapter configuration")
            with _LOCK:
                if not destination.is_dir():
                    os.replace(temporary, destination)
                    _evict_adapter_cache_lru(root, keep=destination, max_bytes=max_cache_bytes)
            return str(destination)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)


async def prepare_job_adapter(app_state, req, handler=None) -> None:
    url = getattr(req, "lora_manifest_url", None)
    if not url:
        return
    if getattr(req, "lora_path", None):
        raise ValueError("Choose an adapter manifest or a local adapter, not both")
    materialized = await asyncio.to_thread(
        materialize_adapter,
        app_state,
        url,
        getattr(req, "lora_manifest_digest", None),
        req.model,
    )
    req.lora_path = materialized
    manifest_path = Path(materialized) / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if isinstance(manifest, dict) and isinstance(manifest.get("model"), str):
            req._lora_adapter_model = manifest["model"]
