from __future__ import annotations

import asyncio
import ctypes
import json
import logging
import os
import struct
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import httpx

import config

logger = logging.getLogger("rawchunks.video.storage")

_FALLOC_FL_KEEP_SIZE = 0x01
_FALLOC_FL_PUNCH_HOLE = 0x02


def _load_libc_fallocate():
    if sys.platform != "linux":
        return None
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        fn = libc.fallocate
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
        fn.restype = ctypes.c_int
        return fn
    except Exception:
        return None


_LIBC_FALLOCATE = _load_libc_fallocate()


def punch_safetensors(path: Path, keep_key: Callable[[str], bool]) -> None:
    if _LIBC_FALLOCATE is None or not path.exists() or not os.access(str(path), os.W_OK):
        return
    page = os.sysconf("SC_PAGESIZE")
    st_before = path.stat()
    fd = os.open(str(path), os.O_RDWR)
    try:
        raw_len = os.pread(fd, 8, 0)
        if len(raw_len) < 8:
            return
        header_len = struct.unpack("<Q", raw_len)[0]
        header = json.loads(os.pread(fd, header_len, 8).decode("utf-8"))
        data_base = 8 + header_len
        ranges: list[tuple[int, int]] = []
        for name, info in header.items():
            if name == "__metadata__" or keep_key(name):
                continue
            offsets = info.get("data_offsets")
            if not offsets or len(offsets) != 2:
                continue
            s = data_base + int(offsets[0])
            e = data_base + int(offsets[1])
            if e > s:
                ranges.append((s, e))
        if not ranges:
            return
        ranges.sort()
        merged: list[tuple[int, int]] = [ranges[0]]
        for s, e in ranges[1:]:
            prev_s, prev_e = merged[-1]
            if s <= prev_e:
                merged[-1] = (prev_s, max(prev_e, e))
            else:
                merged.append((s, e))
        mode = _FALLOC_FL_PUNCH_HOLE | _FALLOC_FL_KEEP_SIZE
        punched = 0
        for s, e in merged:
            sa = (s + page - 1) & ~(page - 1)
            ea = e & ~(page - 1)
            if ea > sa:
                rc = _LIBC_FALLOCATE(fd, mode, sa, ea - sa)
                if rc != 0:
                    break
                punched += ea - sa
        st_after = os.fstat(fd)
        logger.info(
            "reclaimed tmpfs %s: %.2f GiB -> %.2f GiB (punched %.2f GiB)",
            path.name,
            (st_before.st_blocks * 512) / (1024**3),
            (st_after.st_blocks * 512) / (1024**3),
            punched / (1024**3),
        )
    finally:
        os.close(fd)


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


class GcsFetcher:
    """High-throughput DirectPath gRPC (3-5 GB/s on GKE Rapid Bucket) & HTTPS range weight downloader."""

    def __init__(self) -> None:
        self._token_lock = threading.Lock()
        self._token: str | None = None
        self._token_expiry: float = 0.0
        self._file_locks: dict[str, threading.Lock] = {}
        self._file_locks_guard = threading.Lock()

    def _lock_for(self, rel_path: str) -> threading.Lock:
        with self._file_locks_guard:
            lk = self._file_locks.get(rel_path)
            if lk is None:
                lk = threading.Lock()
                self._file_locks[rel_path] = lk
            return lk

    def _get_token(self) -> str:
        now = time.monotonic()
        with self._token_lock:
            if self._token and now < self._token_expiry:
                return self._token
            resp = httpx.get(
                "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                headers={"Metadata-Flavor": "Google"},
                timeout=10.0,
            )
            resp.raise_for_status()
            data = resp.json()
            self._token = data["access_token"]
            self._token_expiry = now + max(60, int(data.get("expires_in", 1800)) - 120)
            return self._token

    def _download_grpc(self, obj_name: str, part_path: Path, total_size: int) -> None:
        from google.cloud.storage.asyncio.async_grpc_client import AsyncGrpcClient
        from google.cloud.storage.asyncio.async_multi_range_downloader import AsyncMultiRangeDownloader

        async def _run() -> None:
            client = AsyncGrpcClient(attempt_direct_path=True)
            fd = os.open(str(part_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
            try:
                os.ftruncate(fd, total_size)
                slice_bytes = 16 * 1024 * 1024
                chunks: list[tuple[int, int]] = []
                offset = 0
                while offset < total_size:
                    length = min(slice_bytes, total_size - offset)
                    chunks.append((offset, length))
                    offset += length
                stream_count = min(16, max(1, len(chunks)))
                buckets: list[list[tuple[int, int]]] = [[] for _ in range(stream_count)]
                for idx, item in enumerate(chunks):
                    buckets[idx % stream_count].append(item)

                async def _worker(worker_chunks: list[tuple[int, int]]) -> None:
                    mrd = await AsyncMultiRangeDownloader.create_mrd(
                        client, bucket_name=config.GCS_BUCKET, object_name=obj_name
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
            finally:
                os.close(fd)

        asyncio.run(_run())

    def _download_https(self, obj_name: str, part_path: Path, total_size: int) -> None:
        encoded_obj = quote(obj_name, safe="")
        media_url = f"https://storage.googleapis.com/storage/v1/b/{config.GCS_BUCKET}/o/{encoded_obj}?alt=media"
        fd = os.open(str(part_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        try:
            os.ftruncate(fd, total_size)
            ranges: list[tuple[int, int]] = []
            offset = 0
            while offset < total_size:
                end = min(total_size - 1, offset + config.GCS_CHUNK_BYTES - 1)
                ranges.append((offset, end))
                offset = end + 1

            workers = min(config.GCS_WORKERS, len(ranges))
            thread_local = threading.local()
            clients: list[httpx.Client] = []
            clients_lock = threading.Lock()

            def get_client() -> httpx.Client:
                cli = getattr(thread_local, "client", None)
                if cli is None:
                    cli = httpx.Client(
                        timeout=httpx.Timeout(connect=10.0, read=60.0, write=10.0, pool=30.0),
                        limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
                    )
                    thread_local.client = cli
                    with clients_lock:
                        clients.append(cli)
                return cli

            def download_chunk(start: int, end: int) -> None:
                expected = end - start + 1
                for attempt in range(5):
                    try:
                        tok = self._get_token()
                        cli = get_client()
                        pos = start
                        with cli.stream(
                            "GET",
                            media_url,
                            headers={"Authorization": f"Bearer {tok}", "Range": f"bytes={start}-{end}"},
                        ) as r:
                            r.raise_for_status()
                            for data in r.iter_bytes(chunk_size=1024 * 1024):
                                if data:
                                    os.pwrite(fd, data, pos)
                                    pos += len(data)
                        if pos - start != expected:
                            raise IOError(f"Short read {pos - start} != {expected} for {obj_name}")
                        return
                    except Exception as exc:
                        if attempt == 4:
                            raise
                        logger.warning("gcs chunk retry %d for %s: %s", attempt + 1, obj_name, exc)
                        time.sleep(0.5 * (attempt + 1))

            try:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for fut in as_completed([pool.submit(download_chunk, s, e) for s, e in ranges]):
                        fut.result()
            finally:
                for cli in clients:
                    cli.close()
        finally:
            os.close(fd)

    def _object_size(self, obj_name: str) -> int:
        if config.GCS_TRANSPORT == "grpc":
            from google.cloud import storage

            blob = storage.Client().bucket(config.GCS_BUCKET).get_blob(obj_name)
            if blob is None or not blob.size:
                raise RuntimeError(f"Missing or empty GCS weight object: gs://{config.GCS_BUCKET}/{obj_name}")
            return int(blob.size)
        encoded_obj = quote(obj_name, safe="")
        meta_url = f"https://storage.googleapis.com/storage/v1/b/{config.GCS_BUCKET}/o/{encoded_obj}?fields=size"
        meta_resp = httpx.get(meta_url, headers={"Authorization": f"Bearer {self._get_token()}"}, timeout=20.0)
        meta_resp.raise_for_status()
        total_size = int(meta_resp.json()["size"])
        if total_size <= 0:
            raise RuntimeError(f"Empty GCS weight object: gs://{config.GCS_BUCKET}/{obj_name}")
        return total_size

    def list_objects(self, prefix: str) -> list[str]:
        if not config.GCS_BUCKET:
            return []
        norm_prefix = prefix.strip("/")
        if norm_prefix:
            norm_prefix += "/"
        if config.GCS_TRANSPORT == "grpc":
            from google.cloud import storage

            return [
                str(blob.name)
                for blob in storage.Client().list_blobs(config.GCS_BUCKET, prefix=norm_prefix)
                if blob.name and not str(blob.name).endswith("/") and (blob.size or 0) > 0
            ]
        names: list[str] = []
        page_token: str | None = None
        while True:
            params: dict[str, str] = {"prefix": norm_prefix, "fields": "items(name,size),nextPageToken"}
            if page_token:
                params["pageToken"] = page_token
            resp = httpx.get(
                f"https://storage.googleapis.com/storage/v1/b/{config.GCS_BUCKET}/o",
                params=params,
                headers={"Authorization": f"Bearer {self._get_token()}"},
                timeout=20.0,
            )
            resp.raise_for_status()
            payload = resp.json()
            for item in payload.get("items") or []:
                name = str(item.get("name") or "")
                size = int(item.get("size") or 0)
                if name and not name.endswith("/") and size > 0:
                    names.append(name)
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
        return names

    def ensure_file(self, rel_path: str, dest: Path, *, prefix: str | None = None) -> Path:
        active_prefix = config.GCS_PREFIX if prefix is None else prefix.strip().strip("/")
        lock_key = f"{active_prefix}/{rel_path}" if active_prefix else rel_path
        ready_marker = dest.with_name(dest.name + ".ready")
        part_path = dest.with_name(dest.name + ".part")
        if dest.exists() and (ready_marker.exists() or (not part_path.exists() and dest.stat().st_size > 0)):
            return dest
        if not config.GCS_BUCKET:
            if not dest.exists():
                raise RuntimeError(f"Missing required local weight file (GCS_BUCKET unset): {dest}")
            return dest

        with self._lock_for(lock_key):
            if dest.exists() and (ready_marker.exists() or (not part_path.exists() and dest.stat().st_size > 0)):
                return dest
            t0 = time.monotonic()
            dest.parent.mkdir(parents=True, exist_ok=True)
            obj_name = lock_key
            total_size = self._object_size(obj_name)
            try:
                if config.GCS_TRANSPORT == "grpc":
                    self._download_grpc(obj_name, part_path, total_size)
                else:
                    self._download_https(obj_name, part_path, total_size)
            except Exception:
                part_path.unlink(missing_ok=True)
                raise
            os.replace(part_path, dest)
            ready_marker.write_text(str(total_size))
            elapsed = max(time.monotonic() - t0, 0.001)
            logger.info(
                "gcs[%s] downloaded %s (%.2f GiB) in %.2fs (%.0f MB/s)",
                config.GCS_TRANSPORT,
                obj_name,
                total_size / (1024**3),
                elapsed,
                (total_size / 1e6) / elapsed,
            )
            return dest

    def _upload_grpc(self, obj_name: str, src: Path) -> None:
        import google_crc32c
        from google.cloud.storage.asyncio.async_appendable_object_writer import AsyncAppendableObjectWriter
        from google.cloud.storage.asyncio.async_grpc_client import AsyncGrpcClient

        async def _run() -> None:
            client = AsyncGrpcClient(attempt_direct_path=True)
            writer = AsyncAppendableObjectWriter(
                client,
                bucket_name=config.GCS_BUCKET,
                object_name=obj_name,
            )
            crc = google_crc32c.Checksum()
            await writer.open()
            try:
                with open(src, "rb") as f:
                    while chunk := f.read(16 * 1024 * 1024):
                        crc.update(chunk)
                        await writer.append(chunk)
                await writer.finalize(full_object_checksum=int.from_bytes(crc.digest(), "big"))
            except Exception:
                if getattr(writer, "_is_stream_open", False):
                    await writer.close()
                raise

        asyncio.run(_run())

    def upload_file(self, rel_path: str, src: Path, *, prefix: str | None = None) -> bool:
        """Persist updated Mega-Cache artifacts back to GCS (Anchor and Klein-Burst use separate cache objects)."""
        if not config.GCS_BUCKET or not src.exists():
            return False
        local_size = src.stat().st_size
        if local_size <= 0:
            return False
        active_prefix = config.GCS_PREFIX if prefix is None else prefix.strip().strip("/")
        obj_name = f"{active_prefix}/{rel_path}" if active_prefix else rel_path
        try:
            t0 = time.monotonic()
            if config.GCS_TRANSPORT == "grpc":
                self._upload_grpc(obj_name, src)
            else:
                from google.cloud import storage

                bucket = storage.Client().bucket(config.GCS_BUCKET)
                bucket.blob(obj_name).upload_from_filename(str(src), content_type="application/octet-stream")
            logger.info(
                "gcs[%s] uploaded updated megacache gs://%s/%s (%.2f MB) in %.2fs",
                config.GCS_TRANSPORT,
                config.GCS_BUCKET,
                obj_name,
                local_size / 1e6,
                time.monotonic() - t0,
            )
            return True
        except Exception as exc:
            logger.warning("gcs megacache upload skipped (%s): %s", obj_name, exc)
            return False


gcs_fetcher = GcsFetcher()
