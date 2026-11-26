from __future__ import annotations

import asyncio
import base64
import ctypes
import gc
import hashlib
import hmac
import json
import logging
import os
import queue
import random
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zlib
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import httpx
import torch
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from safetensors.torch import save as safetensors_save

from ltx_core.allocator_trim_strategy import AllocatorTrimStrategy
from ltx_core.loader.placement import NO_RETENTION, Placement, RetentionPolicy
from ltx_core.loader.registry import ModelRegistry
from ltx_core.loader.simple_builder import SimpleBuilder
from ltx_core.text_encoders.gemma import (
    GemmaTextEncoderConfigurator,
    get_gemma_ops,
    resolve_gemma_weight_paths,
)
from ltx_pipelines.multigpu.controller import MGPUController, SymmetricRunnerError
from ltx_pipelines.utils.blocks import PromptEncoder
from ltx_pipelines.utils.constants import DEFAULT_NEGATIVE_PROMPT
from ltx_pipelines.utils.gpu_model import gpu_model
from ltx_pipelines.utils.helpers import snap_frames_to_grid
from ltx_pipelines.utils.media_io import get_videostream_metadata
from ltx_pipelines.utils.model_paths import ModelPaths
from ltx_pipelines.utils.types import OffloadMode

from runner import (
    GenerationCancelledError,
    LtxSpRunner,
    SingleGpuRunner,
    TIER_DIMENSIONS,
    _CancelFlag,
    _release_cuda_cache,
    create_cancel_flag_file,
    split_msr_visual_safetensors,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("rawchunks.video")

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/tmp/ltx-2.5"))
GCS_BUCKET = os.environ.get("GCS_BUCKET", "rawchunks-ltx-rapid-b").strip()
GCS_PREFIX = os.environ.get("GCS_PREFIX", "ltx-2.5").strip().strip("/")
GCS_TRANSPORT = os.environ.get("GCS_TRANSPORT", "grpc").strip().lower()
GCS_WORKERS = max(4, min(64, int(os.environ.get("GCS_WORKERS", "32"))))
GCS_CHUNK_BYTES = max(8, int(os.environ.get("GCS_CHUNK_MB", "32"))) * 1024 * 1024
API_KEY = os.environ.get("VIDEO_API_KEY", "").strip()
WORKER_ROLE = os.environ.get("WORKER_ROLE", "all").strip().lower()  # "all" | "render"
LTX_PRECISION = os.environ.get("LTX_PRECISION", "nvfp4").strip().lower()  # "nvfp4" | "fp8" | "bf16"
COMPILE_BACKEND = os.environ.get("LTX_COMPILE_BACKEND", "ltx_kernels_inductor").strip()
USE_CUDAGRAPH = os.environ.get("LTX_CUDAGRAPH", "1").strip().lower() not in {"0", "false", "no"}
DIFFVAE_MODE_RAW = os.environ.get("LTX_DIFFVAE_MODE", "combined_compile").strip().lower()
DEFAULT_SAMPLER = os.environ.get("LTX_DEFAULT_SAMPLER", "euler_ancestral").strip().lower()
ENCODE_MICRO_BATCH = max(1, min(16, int(os.environ.get("LTX_ENCODE_MICRO_BATCH", "8"))))
ANCHOR_INTERNAL_URL = os.environ.get("ANCHOR_INTERNAL_URL", "http://video-anchor-internal:8080").strip().rstrip("/")
BURST_HEADLESS_HOST = os.environ.get("BURST_HEADLESS_HOST", "").strip()
BURST_PORT = int(os.environ.get("BURST_PORT", "8080"))
BURST_DEPLOYMENT = os.environ.get("BURST_DEPLOYMENT", "").strip()
BURST_NAMESPACE = os.environ.get("BURST_NAMESPACE", "video").strip()
BURST_COOLDOWN_SEC = max(30.0, float(os.environ.get("BURST_COOLDOWN_SEC", "180")))
MIN_BURST_REPLICAS = max(0, int(os.environ.get("MIN_BURST_REPLICAS", "1")))
MAX_BURST_REPLICAS = max(MIN_BURST_REPLICAS, int(os.environ.get("MAX_BURST_REPLICAS", "6")))
ALLOWED_FPS = {24.0, 25.0, 48.0, 50.0}
CANCEL_FLAG_PATH = "/dev/shm/ltx_cancel_flag"

REL_TRANSFORMER_DEV = "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors"
REL_TRANSFORMER_DISTILLED = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
REL_TRANSFORMER_DISTILLED_NVFP4 = "diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors"
REL_TEXT_ENCODER = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
REL_DIFF_VAE = "vae/ltx-2.5-video-vae-bf16.safetensors"
REL_CONV_VAE = "vae/ltx-2.5-video-vae-conv-bf16.safetensors"
REL_AUDIO_VAE = "vae/ltx-2.5-audio-vae-bf16.safetensors"
REL_SPATIAL_UPSAMPLER = "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
REL_DURATION_HEAD = "model_patches/ltx-2.5-duration-head-bf16.safetensors"

LORA_RELS: dict[str, str] = {
    "distilled": "loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
    "msr": "loras/ltx-2.5-licon-msr-v2.safetensors",
    "refine": "loras/ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors",
    "clean_plate": "loras/ltx-2.5-22b-ic-lora-clean-plate-1.0.safetensors",
    "day_to_night": "loras/ltx-2.5-22b-ic-lora-day-to-night-0.9.safetensors",
    "inpaint": "loras/ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors",
}

DEV_TRANSFORMER_PATH = MODELS_DIR / REL_TRANSFORMER_DEV
DISTILLED_TRANSFORMER_PATH = MODELS_DIR / REL_TRANSFORMER_DISTILLED
DISTILLED_NVFP4_PATH = MODELS_DIR / REL_TRANSFORMER_DISTILLED_NVFP4
TEXT_ENCODER_PATH = MODELS_DIR / REL_TEXT_ENCODER
DIFF_VAE_PATH = MODELS_DIR / REL_DIFF_VAE
CONV_VAE_PATH = MODELS_DIR / REL_CONV_VAE
AUDIO_VAE_PATH = MODELS_DIR / REL_AUDIO_VAE
SPATIAL_UPSAMPLER_PATH = MODELS_DIR / REL_SPATIAL_UPSAMPLER
DURATION_HEAD_PATH = MODELS_DIR / REL_DURATION_HEAD
LORAS: dict[str, Path] = {k: MODELS_DIR / rel for k, rel in LORA_RELS.items()}
MSR_VISUAL_PATH = Path("/tmp/ltx-2.5-cache/ltx-2.5-licon-msr-v2-visual.safetensors")
MEGACACHE_REL = os.environ.get("LTX_MEGACACHE_REL", "cache/ltx_sm120_megacache.bin").strip()
MEGACACHE_LOCAL_PATH = Path(os.environ.get("LTX_MEGACACHE_PATH", "/tmp/ltx-2.5-cache/ltx_sm120_megacache.bin"))

draining_event = threading.Event()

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


def _punch_safetensors_weights(path: Path, keep_key: Callable[[str], bool]) -> None:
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


class _GcsFetcher:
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
                        client, bucket_name=GCS_BUCKET, object_name=obj_name
                    )
                    try:
                        for i in range(0, len(worker_chunks), 8):
                            batch = worker_chunks[i : i + 8]
                            reqs = [(start, length, _PwriteBuffer(fd, start)) for start, length in batch]
                            await mrd.download_ranges(reqs)
                            for (_, expected, buf) in reqs:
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
        media_url = f"https://storage.googleapis.com/storage/v1/b/{GCS_BUCKET}/o/{encoded_obj}?alt=media"
        fd = os.open(str(part_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        try:
            os.ftruncate(fd, total_size)
            ranges: list[tuple[int, int]] = []
            offset = 0
            while offset < total_size:
                end = min(total_size - 1, offset + GCS_CHUNK_BYTES - 1)
                ranges.append((offset, end))
                offset = end + 1

            workers = min(GCS_WORKERS, len(ranges))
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
        if GCS_TRANSPORT == "grpc":
            from google.cloud import storage

            blob = storage.Client().bucket(GCS_BUCKET).get_blob(obj_name)
            if blob is None or not blob.size:
                raise RuntimeError(f"Missing or empty GCS weight object: gs://{GCS_BUCKET}/{obj_name}")
            return int(blob.size)
        encoded_obj = quote(obj_name, safe="")
        meta_url = f"https://storage.googleapis.com/storage/v1/b/{GCS_BUCKET}/o/{encoded_obj}?fields=size"
        meta_resp = httpx.get(meta_url, headers={"Authorization": f"Bearer {self._get_token()}"}, timeout=20.0)
        meta_resp.raise_for_status()
        total_size = int(meta_resp.json()["size"])
        if total_size <= 0:
            raise RuntimeError(f"Empty GCS weight object: gs://{GCS_BUCKET}/{obj_name}")
        return total_size

    def ensure_file(self, rel_path: str, dest: Path) -> Path:
        ready_marker = dest.with_name(dest.name + ".ready")
        part_path = dest.with_name(dest.name + ".part")
        if dest.exists() and (ready_marker.exists() or (not part_path.exists() and dest.stat().st_size > 0)):
            return dest
        if not GCS_BUCKET:
            if not dest.exists():
                raise RuntimeError(f"Missing required local weight file (GCS_BUCKET unset): {dest}")
            return dest

        with self._lock_for(rel_path):
            if dest.exists() and (ready_marker.exists() or (not part_path.exists() and dest.stat().st_size > 0)):
                return dest
            t0 = time.monotonic()
            dest.parent.mkdir(parents=True, exist_ok=True)
            obj_name = f"{GCS_PREFIX}/{rel_path}" if GCS_PREFIX else rel_path
            total_size = self._object_size(obj_name)
            try:
                if GCS_TRANSPORT == "grpc":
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
                GCS_TRANSPORT,
                rel_path,
                total_size / (1024**3),
                elapsed,
                (total_size / 1e6) / elapsed,
            )
            return dest


gcs_fetcher = _GcsFetcher()


def _check_auth(authorization: str | None) -> None:
    if not API_KEY:
        return
    expected = f"Bearer {API_KEY}"
    if not authorization or not hmac.compare_digest(authorization.strip(), expected):
        raise HTTPException(status_code=401, detail="Unauthorized")


def _encode_embeds_b64(video_encoding: torch.Tensor, audio_encoding: torch.Tensor) -> str:
    raw = safetensors_save(
        {
            "video_encoding": video_encoding.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "audio_encoding": audio_encoding.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
        }
    )
    return base64.b64encode(zlib.compress(raw, level=1)).decode("ascii")


def _validate_fps(fps: float) -> float:
    rounded = float(round(fps))
    if rounded not in ALLOWED_FPS:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported fps={fps}; allowed values are {sorted(ALLOWED_FPS)}.",
        )
    return rounded


class CancellationRegistry:
    """Thread-safe cooperative cancellation hub coordinating queued waiters, active local GPU ranks
    via `/dev/shm` mmap flag, and Anchor -> Burst VPC cancel fan-out (<1s GPU release)."""

    def __init__(self, flag: _CancelFlag) -> None:
        self._lock = threading.Lock()
        self._flag = flag
        self._entries: dict[str, tuple[str | None, str | None, threading.Event]] = {}
        self._active_meta: tuple[str, str | None, str | None] | None = None

    def register(
        self,
        request_id: str,
        job_id: str | None = None,
        song_id: str | None = None,
    ) -> threading.Event:
        ev = threading.Event()
        with self._lock:
            self._entries[request_id] = (job_id, song_id, ev)
        return ev

    def unregister(self, request_id: str) -> None:
        with self._lock:
            self._entries.pop(request_id, None)

    def set_active_local(
        self,
        request_id: str,
        job_id: str | None,
        song_id: str | None,
        ev: threading.Event,
    ) -> bool:
        """Bind the currently executing local GPU job to the shared mmap flag; returns False if already cancelled."""
        with self._lock:
            if ev.is_set():
                return False
            self._flag.clear()
            self._active_meta = (request_id, job_id, song_id)
            return True

    def clear_active_local(self, request_id: str) -> None:
        with self._lock:
            if self._active_meta and self._active_meta[0] == request_id:
                self._active_meta = None
                self._flag.clear()

    @staticmethod
    def _matches(
        entry_req: str,
        entry_job: str | None,
        entry_song: str | None,
        *,
        request_id: str | None,
        job_id: str | None,
        song_id: str | None,
        all_jobs: bool,
    ) -> bool:
        if all_jobs:
            return True
        if request_id and entry_req == request_id:
            return True
        if job_id and entry_job and (entry_job == job_id or entry_job.startswith(job_id + ":")):
            return True
        if song_id and (
            entry_song == song_id
            or (entry_job and (entry_job == song_id or entry_job.startswith(song_id + ":")))
            or entry_req.startswith(song_id + ":")
        ):
            return True
        return False

    def cancel(
        self,
        *,
        request_id: str | None = None,
        job_id: str | None = None,
        song_id: str | None = None,
        all_jobs: bool = False,
    ) -> int:
        matched = 0
        with self._lock:
            for req_id, (j_id, s_id, ev) in list(self._entries.items()):
                if self._matches(
                    req_id,
                    j_id,
                    s_id,
                    request_id=request_id,
                    job_id=job_id,
                    song_id=song_id,
                    all_jobs=all_jobs,
                ):
                    ev.set()
                    matched += 1
            if self._active_meta is not None:
                a_req, a_job, a_song = self._active_meta
                if self._matches(
                    a_req,
                    a_job,
                    a_song,
                    request_id=request_id,
                    job_id=job_id,
                    song_id=song_id,
                    all_jobs=all_jobs,
                ):
                    self._flag.set()
                    matched = max(matched, 1)
        return matched


cancel_flag = create_cancel_flag_file(CANCEL_FLAG_PATH)
cancellation_registry = CancellationRegistry(cancel_flag)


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
                self._jobs[job_id] = (min(MAX_BURST_REPLICAS, desired), now + max(15.0, min(900.0, ttl_sec)))
            return self._total_locked()

    def snapshot(self) -> tuple[int, int]:
        with self._lock:
            self._prune(time.monotonic())
            return self._total_locked(), len(self._jobs)

    def _prune(self, now: float) -> None:
        for k in [k for k, (_, exp) in self._jobs.items() if exp <= now]:
            self._jobs.pop(k, None)

    def _total_locked(self) -> int:
        return min(MAX_BURST_REPLICAS, sum(v for v, _ in self._jobs.values()))


demand_tracker = DemandTracker()


class EmbedCache:
    """Content-addressed in-RAM embedding store on Anchor (360 GiB host RAM)."""

    def __init__(self, ttl_sec: float = 1800.0, max_items: int = 2048) -> None:
        self._lock = threading.Lock()
        self._ttl = ttl_sec
        self._max = max_items
        self._items: dict[str, tuple[str, float]] = {}

    @staticmethod
    def key_for_prompt(prompt: str) -> str:
        return f"emb-{hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:16]}"

    def put_keyed(self, pairs: Sequence[tuple[str, str]]) -> None:
        now = time.monotonic()
        exp = now + self._ttl
        with self._lock:
            self._prune_locked(now)
            for eid, val in pairs:
                self._items.pop(eid, None)
                self._items[eid] = (val, exp)
            while len(self._items) > self._max:
                self._items.pop(next(iter(self._items)), None)

    def has(self, eid: str) -> bool:
        return self.get(eid) is not None

    def get(self, eid: str | None) -> str | None:
        if not eid:
            return None
        now = time.monotonic()
        with self._lock:
            entry = self._items.get(eid)
            if not entry:
                return None
            val, exp = entry
            if exp <= now:
                self._items.pop(eid, None)
                return None
            return val

    def _prune_locked(self, now: float) -> None:
        for k in [k for k, (_, exp) in self._items.items() if exp <= now]:
            self._items.pop(k, None)


embed_cache = EmbedCache()


class FleetDispatcher:
    """Zero-collision strict-FIFO Blackwell fleet scheduler on Anchor (`WORKER_ROLE=all`):
    Resolves ready `video-burst` pod IPs via headless DNS, preserves strict chronological FIFO
    stanza dispatch order, wakes cleanly in <=200ms on cancellation, and scales `video-burst`
    across 3 independent zones whenever queued + in-flight > 1."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pod_busy: dict[str, int] = {}
        self._pod_missing_since: dict[str, float] = {}
        self._anchor_busy = 0
        self._waiting = 0
        self._queue: deque[int] = deque()
        self._next_ticket = 0

    def discover_burst_ips(self) -> list[str]:
        if not BURST_HEADLESS_HOST:
            return []
        try:
            infos = socket.getaddrinfo(BURST_HEADLESS_HOST, BURST_PORT, socket.AF_INET, socket.SOCK_STREAM)
            return sorted({info[4][0] for info in infos})
        except Exception:
            return []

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
        if WORKER_ROLE != "all":
            return
        needed_burst = min(MAX_BURST_REPLICAS, max(0, active_plus_waiting - 1))
        total = demand_tracker.set_job("fleet-queue", needed_burst, ttl_sec=180.0)
        if burst_scaler.enabled():
            threading.Thread(target=burst_scaler.sync, args=(total, burst_busy), daemon=True).start()

    def _snapshot_counts_locked(self) -> tuple[int, int]:
        burst_busy = sum(v for v in self._pod_busy.values() if v > 0)
        return self._anchor_busy + burst_busy + self._waiting, burst_busy

    def _remove_ticket_locked(self, ticket: int) -> None:
        try:
            self._queue.remove(ticket)
        except ValueError:
            pass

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
                        ips = self.discover_burst_ips()
                        for old in list(self._pod_busy.keys()):
                            if old not in ips and self._pod_busy[old] <= 0:
                                self._pod_busy.pop(old, None)

                        if prefer_burst:
                            for ip in ips:
                                if self._pod_busy.get(ip, 0) == 0:
                                    self._pod_busy[ip] = 1
                                    self._queue.popleft()
                                    self._waiting = max(0, self._waiting - 1)
                                    waiting_counted = False
                                    self._cond.notify_all()
                                    return "burst", ip
                            if self._anchor_busy == 0:
                                self._anchor_busy = 1
                                self._queue.popleft()
                                self._waiting = max(0, self._waiting - 1)
                                waiting_counted = False
                                self._cond.notify_all()
                                return "anchor", None
                        else:
                            if self._anchor_busy == 0:
                                self._anchor_busy = 1
                                self._queue.popleft()
                                self._waiting = max(0, self._waiting - 1)
                                waiting_counted = False
                                self._cond.notify_all()
                                return "anchor", None
                            for ip in ips:
                                if self._pod_busy.get(ip, 0) == 0:
                                    self._pod_busy[ip] = 1
                                    self._queue.popleft()
                                    self._waiting = max(0, self._waiting - 1)
                                    waiting_counted = False
                                    self._cond.notify_all()
                                    return "burst", ip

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

    def burst_in_flight(self) -> int:
        with self._cond:
            return sum(v for v in self._pod_busy.values() if v > 0)

    def total_in_flight(self) -> int:
        with self._cond:
            return self._anchor_busy + sum(v for v in self._pod_busy.values() if v > 0)

    def waiting_count(self) -> int:
        with self._cond:
            return self._waiting


fleet_dispatcher = FleetDispatcher()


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
        return WORKER_ROLE == "all" and bool(BURST_DEPLOYMENT) and self._token_path.exists()

    def _scale_url(self) -> str:
        host = os.environ.get("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc")
        port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
        return f"https://{host}:{port}/apis/apps/v1/namespaces/{BURST_NAMESPACE}/deployments/{BURST_DEPLOYMENT}/scale"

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
        logger.info("burst-scaler[%s] scaled %s -> %d replicas", BURST_NAMESPACE, BURST_DEPLOYMENT, replicas)

    def sync(self, desired: int, in_flight: int = 0) -> None:
        if not self.enabled():
            return
        now = time.monotonic()
        peak_need = max(desired, in_flight)
        target = min(MAX_BURST_REPLICAS, max(MIN_BURST_REPLICAS, peak_need))
        with self._lock:
            if peak_need > MIN_BURST_REPLICAS:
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
                    elif target < current and (now - self._last_active) >= BURST_COOLDOWN_SEC:
                        actual = self._read_current(cli, headers)
                        if target < actual:
                            self._patch_replicas(cli, headers, target)
            except Exception as exc:
                logger.warning("burst-scaler sync failed: %s", exc)
                self._last_replicas = None


burst_scaler = BurstScaler()


def _forward_headers(authorization: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "X-Internal-Direct": "1"}
    if authorization:
        headers["Authorization"] = authorization
    return headers


def _fanout_burst_cancel(
    payload: dict[str, Any],
    authorization: str | None = None,
    target_ip: str | None = None,
) -> None:
    if WORKER_ROLE != "all":
        return
    ips = [target_ip] if target_ip else fleet_dispatcher.discover_burst_ips()
    if not ips:
        return
    headers = _forward_headers(authorization or (f"Bearer {API_KEY}" if API_KEY else None))

    def _hit(ip: str) -> None:
        try:
            with httpx.Client(timeout=httpx.Timeout(connect=1.5, read=2.5, write=2.0, pool=2.0)) as cli:
                cli.post(f"http://{ip}:{BURST_PORT}/cancel", json=payload, headers=headers)
        except Exception:
            pass

    for ip in ips:
        threading.Thread(target=_hit, args=(ip,), daemon=True).start()


class Engine:
    """Blackwell multi-GPU (`MGPUController` SP2+) & single-GPU (`SingleGpuRunner`) orchestrator:
    - Single-copy GPU-resident Distilled LTX-2.5 22B backbone (`nvfp4` 18.7 GB / `fp8` / `bf16`) with
      clean & LoRA weights pinned in CPU host RAM (~52+ GB free VRAM on Anchor, ~78+ GB free on Burst).
    - Permanently GPU-resident Gemma 4 12B + EmbeddingsProcessor on Anchor (`~40ms` `/encode`, zero PCIe thrash,
      eliminates the double-load VRAM leak that previously trapped 51+ GB of CUDA allocator segments).
    - Startup Distilled + CudaGraph + DiffVAE `COMBINED_COMPILE` + PyTorch 2.13 Mega-Cache warmup BEFORE `/ready=200`.
    """

    def __init__(self) -> None:
        self.init_lock = threading.Lock()
        self.render_lock = threading.Lock()
        self.encode_lock = threading.Lock()
        self.gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.encode_device = (
            torch.device("cuda", self.gpu_count - 1) if self.gpu_count >= 1 else torch.device("cpu")
        )
        self.dtype = torch.bfloat16
        self.te_registry: ModelRegistry | None = None
        self.prompt_encoder: PromptEncoder | None = None
        self._gpu_text_encoder: Any = None
        self._gpu_embeddings_processor: Any = None
        self.mgpu: MGPUController | None = None
        self.single_runner: SingleGpuRunner | None = None
        self._vae_queue: Any = None
        self.neg_embeds_b64: str | None = None
        self.base_loaded = False
        self.warmed = False
        self.load_ms: int | None = None

    def _ensure_lora(self, lora_key: str) -> Path:
        rel = LORA_RELS.get(lora_key)
        dest = LORAS.get(lora_key)
        if not rel or not dest:
            raise RuntimeError(f"Unknown IC-LoRA '{lora_key}'")
        return gcs_fetcher.ensure_file(rel, dest)

    def _fetch_anchor_negative_embed(self) -> str | None:
        if not ANCHOR_INTERNAL_URL:
            return None
        headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
        for attempt in range(5):
            try:
                resp = httpx.get(f"{ANCHOR_INTERNAL_URL}/negative-embed", headers=headers, timeout=5.0)
                if resp.status_code == 200:
                    val = resp.json().get("neg_prompt_embeds_b64")
                    if isinstance(val, str) and val:
                        return val
            except Exception as exc:
                logger.warning("burst negative-embed fetch attempt %d failed: %s", attempt + 1, exc)
            time.sleep(0.5)
        return None

    def _bg_prefetch_secondary(self) -> None:
        try:
            gcs_fetcher.ensure_file(REL_CONV_VAE, CONV_VAE_PATH)
            logger.info("background secondary weights ready (conv_vae)")
        except Exception:
            logger.warning("background secondary weight prefetch failed", exc_info=True)

    def _ensure_base_loaded(self) -> None:
        if self.base_loaded:
            return
        with self.init_lock:
            if self.base_loaded:
                return
            t0 = time.monotonic()

            # Phase 1: Parallel GCS gRPC downloads of required weights (~23.7 GB on burst NVFP4, +24.5 GB Gemma on Anchor)
            primary_rel = REL_TRANSFORMER_DISTILLED_NVFP4 if LTX_PRECISION == "nvfp4" else REL_TRANSFORMER_DISTILLED
            primary_dst = DISTILLED_NVFP4_PATH if LTX_PRECISION == "nvfp4" else DISTILLED_TRANSFORMER_PATH
            required_files: list[tuple[str, Path]] = [
                (REL_DIFF_VAE, DIFF_VAE_PATH),
                (REL_AUDIO_VAE, AUDIO_VAE_PATH),
                (REL_SPATIAL_UPSAMPLER, SPATIAL_UPSAMPLER_PATH),
                (REL_DURATION_HEAD, DURATION_HEAD_PATH),
                (primary_rel, primary_dst),
                (LORA_RELS["msr"], LORAS["msr"]),
            ]
            if WORKER_ROLE == "all":
                required_files.append((REL_TEXT_ENCODER, TEXT_ENCODER_PATH))

            with ThreadPoolExecutor(max_workers=min(7, len(required_files) + 1)) as pool:
                futs = [pool.submit(gcs_fetcher.ensure_file, rel, dst) for rel, dst in required_files]
                mc_fut = (
                    pool.submit(gcs_fetcher.ensure_file, MEGACACHE_REL, MEGACACHE_LOCAL_PATH)
                    if MEGACACHE_REL
                    else None
                )
                for fut in as_completed(futs):
                    fut.result()
                if mc_fut is not None:
                    try:
                        mc_fut.result()
                        os.environ["LTX_MEGACACHE_PATH"] = str(MEGACACHE_LOCAL_PATH)
                    except Exception as exc:
                        logger.info("optional sm_120 megacache not fetched (%s): %s", MEGACACHE_REL, exc)

            split_msr_visual_safetensors(LORAS["msr"], MSR_VISUAL_PATH)

            # Phase 2 (Anchor ONLY): Load Gemma 4 12B + EmbeddingsProcessor ONCE permanently GPU-resident (~26 GB VRAM)
            # Zero double-load leak, zero PCIe reload thrashing -> ~40ms /encode latency!
            if WORKER_ROLE == "all":
                t_te = time.monotonic()
                self.te_registry = ModelRegistry(
                    cache_models=True,
                    cache_metadata=True,
                    placement_policy=RetentionPolicy(clean=NO_RETENTION, active=NO_RETENTION, lora=NO_RETENTION),
                )
                paths = ModelPaths.from_split(
                    transformer_path=str(primary_dst),
                    text_encoder_path=str(TEXT_ENCODER_PATH),
                    video_vae_path=str(DIFF_VAE_PATH),
                    audio_vae_path=str(AUDIO_VAE_PATH),
                    duration_head_path=str(DURATION_HEAD_PATH) if DURATION_HEAD_PATH.exists() else None,
                )
                self.prompt_encoder = PromptEncoder(
                    paths,
                    self.dtype,
                    self.encode_device,
                    registry=self.te_registry,
                    offload_mode=OffloadMode.NONE,
                    alloc_trim_strategy=AllocatorTrimStrategy.DEFER,
                )
                self._gpu_text_encoder = self.prompt_encoder._build_text_encoder()
                self._gpu_embeddings_processor = self.prompt_encoder._build_embeddings_processor()
                _punch_safetensors_weights(
                    TEXT_ENCODER_PATH,
                    keep_key=lambda k: (
                        k == "tokenizer_json"
                        or k.startswith("hf_asset__")
                        or k.startswith("text_embedding_projection.")
                        or k.startswith("model.diffusion_model.")
                    ),
                )
                with torch.inference_mode():
                    raw_neg = self._gpu_text_encoder.encode([DEFAULT_NEGATIVE_PROMPT])
                    neg_ctx = self._gpu_embeddings_processor.process_hidden_states(*raw_neg[0])
                    self.neg_embeds_b64 = _encode_embeds_b64(neg_ctx.video_encoding, neg_ctx.audio_encoding)
                    del raw_neg, neg_ctx
                _release_cuda_cache()
                free_b, total_b = torch.cuda.mem_get_info(self.encode_device)
                logger.info(
                    "gemma4 GPU-resident + DEFAULT_NEGATIVE_PROMPT ready in %.2fs (vram=%.2f/%.2f GB)",
                    time.monotonic() - t_te,
                    (total_b - free_b) / 1e9,
                    total_b / 1e9,
                )
            else:
                self.neg_embeds_b64 = self._fetch_anchor_negative_embed()

            # Phase 3: Launch GPU-resident Distilled Blackwell inference fleet (2+ GPUs -> SP, 1 GPU -> SingleGpuRunner)
            setup_kwargs: dict[str, Any] = {
                "models_dir": str(MODELS_DIR),
                "dev_path": str(DEV_TRANSFORMER_PATH),
                "distilled_path": str(DISTILLED_TRANSFORMER_PATH),
                "distilled_nvfp4_path": str(DISTILLED_NVFP4_PATH),
                "diff_vae_path": str(DIFF_VAE_PATH),
                "conv_vae_path": str(CONV_VAE_PATH),
                "audio_vae_path": str(AUDIO_VAE_PATH),
                "spatial_upsampler_path": str(SPATIAL_UPSAMPLER_PATH),
                "duration_head_path": str(DURATION_HEAD_PATH),
                "lora_paths": {k: str(v) for k, v in LORAS.items()},
                "msr_visual_path": str(MSR_VISUAL_PATH),
                "msr_raw_path": str(LORAS["msr"]),
                "precision": LTX_PRECISION,
                "compile_backend": COMPILE_BACKEND,
                "use_cudagraph": USE_CUDAGRAPH,
                "diffvae_mode": DIFFVAE_MODE_RAW,
                "cancel_flag_path": CANCEL_FLAG_PATH,
                "neg_embeds_b64": self.neg_embeds_b64,
            }

            if self.gpu_count >= 2:
                spawn_ctx = torch.multiprocessing.get_context("spawn")
                self._vae_queue = spawn_ctx.SimpleQueue()
                setup_kwargs["vae_queue"] = self._vae_queue
                self.mgpu = MGPUController(LtxSpRunner, num_gpus=self.gpu_count, cpu_threads_per_rank=8)
                self.mgpu.start(timeout=timedelta(seconds=300), **setup_kwargs)
            else:
                self.single_runner = SingleGpuRunner(**setup_kwargs)

            self.base_loaded = True
            self.warmed = True
            self.load_ms = int((time.monotonic() - t0) * 1000)
            logger.info(
                "LTX-2.5 worker[%s] READY in %.2fs (gpus=%d, mode=%s, precision=%s, backend=%s, cudagraph=%s, diffvae=%s)",
                WORKER_ROLE,
                self.load_ms / 1000.0,
                self.gpu_count,
                f"sp{self.gpu_count}" if self.gpu_count >= 2 else "single",
                LTX_PRECISION,
                COMPILE_BACKEND,
                USE_CUDAGRAPH,
                DIFFVAE_MODE_RAW,
            )
            threading.Thread(target=self._bg_prefetch_secondary, name="ltx-secondary-fetch", daemon=True).start()

    @torch.inference_mode()
    def encode_prompts(self, prompts: list[str]) -> list[str]:
        self._ensure_base_loaded()
        if self._gpu_text_encoder is None or self._gpu_embeddings_processor is None:
            raise HTTPException(status_code=400, detail="POST /encode is only available on WORKER_ROLE=all")
        if not prompts:
            return []

        def _run_resident() -> list[str]:
            results: list[str] = []
            for start in range(0, len(prompts), ENCODE_MICRO_BATCH):
                batch = prompts[start : start + ENCODE_MICRO_BATCH]
                raw_outputs = self._gpu_text_encoder.encode(batch)
                for hs, mask in raw_outputs:
                    item = self._gpu_embeddings_processor.process_hidden_states(hs, mask)
                    results.append(_encode_embeds_b64(item.video_encoding, item.audio_encoding))
                    del item
                del raw_outputs
            return results

        # Gemma 4 is already GPU-resident (~26 GB); serialize with render_lock on 1-GPU so peak DiffVAE
        # activations never contend with Gemma 4 attention buffers.
        with self.encode_lock:
            if self.gpu_count <= 1:
                with self.render_lock:
                    return _run_resident()
            return _run_resident()

    def ensure_job_weights(
        self,
        *,
        needs_hq_dev: bool = False,
        needs_conv_vae: bool = False,
        lora_key: str | None = None,
    ) -> None:
        if needs_conv_vae:
            gcs_fetcher.ensure_file(REL_CONV_VAE, CONV_VAE_PATH)
        if needs_hq_dev:
            gcs_fetcher.ensure_file(REL_TRANSFORMER_DEV, DEV_TRANSFORMER_PATH)
            self._ensure_lora("distilled")
        if lora_key:
            self._ensure_lora(lora_key)

    def run_stream_job(
        self,
        *,
        kind: str,
        job: dict[str, Any],
        request_id: str,
        job_id: str | None,
        song_id: str | None,
        cancel_event: threading.Event,
    ) -> Iterator[dict[str, Any]]:
        self._ensure_base_loaded()
        with self.render_lock:
            if not cancellation_registry.set_active_local(request_id, job_id, song_id, cancel_event):
                raise HTTPException(status_code=499, detail="Render cancelled")
            try:
                if self.mgpu is not None:
                    stream = self.mgpu.stream(kind=kind, job=job)
                    try:
                        for item in stream:
                            if item is not None:
                                yield item
                    except SymmetricRunnerError as exc:
                        if "cancelled" in str(exc).lower():
                            logger.info("mgpu job cancelled cleanly: req=%s", request_id)
                            raise HTTPException(status_code=499, detail="Render cancelled") from exc
                        raise
                    finally:
                        stream.drain()
                else:
                    assert self.single_runner is not None
                    try:
                        for item in self.single_runner.stream(kind=kind, job=job):
                            yield item
                    except GenerationCancelledError as exc:
                        logger.info("single-gpu job cancelled cleanly: req=%s", request_id)
                        raise HTTPException(status_code=499, detail="Render cancelled") from exc
            finally:
                cancellation_registry.clear_active_local(request_id)

    def warm(self, hold_ms: int = 0) -> dict[str, object]:
        t0 = time.monotonic()
        self._ensure_base_loaded()
        if hold_ms > 0:
            time.sleep(min(30.0, hold_ms / 1000.0))
        return {
            "ok": True,
            "role": WORKER_ROLE,
            "warmed": self.warmed,
            "gpus": self.gpu_count,
            "mode": f"sp{self.gpu_count}" if self.gpu_count >= 2 else "single",
            "compile_backend": COMPILE_BACKEND,
            "cudagraph": USE_CUDAGRAPH,
            "diffvae": DIFFVAE_MODE_RAW,
            "load_ms": self.load_ms,
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
        }

    def shutdown(self) -> None:
        if self.mgpu is not None:
            try:
                self.mgpu.shutdown()
            except Exception:
                pass
        cancel_flag.close()


engine = Engine()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    def _on_sigterm(_signum: int, _frame: Any) -> None:
        if not draining_event.is_set():
            draining_event.set()
            logger.info("SIGTERM received on worker[%s] -> /ready=503 draining active shot", WORKER_ROLE)

    try:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        def _chained_sigterm(signum: int, frame: Any) -> None:
            _on_sigterm(signum, frame)
            if callable(prev_sigterm):
                prev_sigterm(signum, frame)
        signal.signal(signal.SIGTERM, _chained_sigterm)
    except Exception:
        pass

    def _bg_preload() -> None:
        try:
            engine.warm()
        except Exception:
            logger.exception("background preload failed")

    def _bg_scaler() -> None:
        while True:
            time.sleep(10.0)
            try:
                fleet_dispatcher.reap_stale_burst_ips()
                desired, _ = demand_tracker.snapshot()
                burst_scaler.sync(desired, fleet_dispatcher.burst_in_flight())
            except Exception:
                logger.exception("burst scaler tick failed")

    threading.Thread(target=_bg_preload, name="ltx-preload", daemon=True).start()
    if burst_scaler.enabled():
        threading.Thread(target=_bg_scaler, name="burst-scaler", daemon=True).start()
    try:
        yield
    finally:
        engine.shutdown()


app = FastAPI(title="Rawchunks LTX-2.5 Blackwell Video Worker", lifespan=_lifespan)


def _materialize_input(tmp: Path, name: str, url: str | None, b64: str | None) -> Path | None:
    if b64:
        p = tmp / name
        p.write_bytes(base64.b64decode(b64))
        return p
    if url:
        p = tmp / name
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            p.write_bytes(resp.content)
        return p
    return None


def _pad_audio_to_duration(src: Path, dest: Path, target_sec: float) -> Path:
    pad_dur = f"{target_sec + 0.25:.3f}"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-af",
            f"apad=whole_dur={pad_dur}",
            "-t",
            pad_dur,
            "-ar",
            "48000",
            "-ac",
            "2",
            str(dest),
        ],
        check=True,
        timeout=30,
    )
    return dest


def _prepare_mask_video(src: Path, dest: Path, width: int, height: int, num_frames: int, fps: float) -> Path:
    suffix = src.suffix.lower()
    is_image = suffix in {".png", ".jpg", ".jpeg", ".webp"}
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if is_image:
        cmd += ["-loop", "1", "-framerate", str(fps), "-i", str(src)]
    else:
        cmd += ["-i", str(src)]
    cmd += [
        "-vf",
        f"scale={width}:{height}:flags=bilinear,format=gray,format=yuv420p",
        "-frames:v",
        str(num_frames),
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "12",
        "-an",
        str(dest),
    ]
    subprocess.run(cmd, check=True, timeout=30)
    return dest


def _prepare_source_video(src: Path, dest: Path, width: int, height: int, num_frames: int, fps: float) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-vf",
            f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps={fps},format=yuv420p",
            "-frames:v",
            str(num_frames),
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            "14",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(dest),
        ],
        check=True,
        timeout=60,
    )
    return dest


def _resolve_embed_b64(embeds_b64: str | None, embed_id: str | None, prompt: str | None = None) -> str | None:
    if embeds_b64:
        return embeds_b64
    cached = embed_cache.get(embed_id)
    if cached:
        return cached
    if prompt:
        return embed_cache.get(embed_cache.key_for_prompt(prompt))
    return None


def _ensure_prompt_embed_b64(
    embeds_b64: str | None, embed_id: str | None, prompt: str | None
) -> str:
    resolved = _resolve_embed_b64(embeds_b64, embed_id, prompt)
    if resolved:
        return resolved
    if not prompt or not prompt.strip():
        raise HTTPException(status_code=400, detail="Either prompt or prompt_embeds_b64 is required")
    if WORKER_ROLE != "all":
        raise HTTPException(status_code=400, detail="Render-only burst worker requires precomputed prompt_embeds_b64")
    enc = engine.encode_prompts([prompt])[0]
    embed_cache.put_keyed([(embed_cache.key_for_prompt(prompt), enc)])
    return enc


def _materialize_ref_guides(
    tmp: Path,
    prefix: str,
    guides: Sequence[RefGuide],
    shared_refs: dict[str, Path] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, g in enumerate(guides[:4]):
        p: Path | None = None
        if g.ref_id and shared_refs and g.ref_id in shared_refs:
            p = shared_refs[g.ref_id]
        else:
            p = _materialize_input(tmp, f"{prefix}_ref_{idx}.jpg", g.image_url, g.image_b64)
        if p is not None:
            out.append({"path": str(p), "strength": float(g.strength), "role": g.role})
    return out


class DemandRequest(BaseModel):
    job_id: str = Field(..., min_length=1, max_length=128)
    desired: int = Field(0, ge=0, le=32)
    ttl_sec: float = Field(240.0, ge=15.0, le=900.0)


class CancelRequest(BaseModel):
    request_id: str | None = Field(default=None, max_length=160)
    job_id: str | None = Field(default=None, max_length=160)
    song_id: str | None = Field(default=None, max_length=160)
    all: bool = False


class EncodeRequest(BaseModel):
    prompts: list[str] = Field(..., min_length=1, max_length=96)
    inline: bool = False


class RefGuide(BaseModel):
    ref_id: str | None = Field(default=None, max_length=64)
    image_url: str | None = None
    image_b64: str | None = None
    role: Literal["character", "world", "style", "prop"] | None = None
    strength: float = Field(0.65, ge=0.1, le=1.0)


class GenerateRequest(BaseModel):
    request_id: str | None = Field(default=None, max_length=160)
    job_id: str | None = Field(default=None, max_length=160)
    song_id: str | None = Field(default=None, max_length=160)
    prompt: str | None = Field(default=None, max_length=6000)
    prompt_embed_id: str | None = None
    prompt_embeds_b64: str | None = None
    neg_prompt_embeds_b64: str | None = None
    tier: Literal["draft", "standard", "hd", "cinema"] = "standard"
    sampler: Literal["euler_ancestral", "ge_euler", "res_2s"] | None = None
    num_steps: int | None = Field(default=None, ge=6, le=32)
    hq_dev: bool = False
    lip_sync: bool = False
    num_frames: int = Field(121, ge=49, le=361)
    fps: float = Field(24.0, ge=24.0, le=50.0)
    seed: int | None = None
    start_image_url: str | None = None
    start_image_b64: str | None = None
    start_strength: float = Field(0.85, ge=0.1, le=1.0)
    end_image_url: str | None = None
    end_image_b64: str | None = None
    end_frame_idx: int | None = None
    end_strength: float = Field(0.75, ge=0.1, le=1.0)
    ref_guides: list[RefGuide] = Field(default_factory=list, max_length=4)
    carry_video_b64: str | None = None
    carry_frames: int = Field(17, ge=0, le=33)
    audio_url: str | None = None
    audio_b64: str | None = None
    audio_start_sec: float = 0.0
    use_generated_keyframes: bool = False


class StanzaShotSpec(BaseModel):
    shot_id: str = Field(..., min_length=1, max_length=64)
    prompt: str | None = Field(default=None, max_length=6000)
    prompt_embed_id: str | None = None
    prompt_embeds_b64: str | None = None
    num_frames: int = Field(121, ge=49, le=361)
    exact_cut_frame_idx: int | None = None
    seed: int | None = None
    sampler: Literal["euler_ancestral", "ge_euler", "res_2s"] | None = None
    num_steps: int | None = Field(default=None, ge=6, le=32)
    hq_dev: bool = False
    lip_sync: bool = False
    carry_from_prev: bool = False
    carry_frames: int = Field(17, ge=0, le=33)
    start_image_url: str | None = None
    start_image_b64: str | None = None
    start_strength: float = Field(0.85, ge=0.1, le=1.0)
    end_image_url: str | None = None
    end_image_b64: str | None = None
    end_frame_idx: int | None = None
    end_strength: float = Field(0.75, ge=0.1, le=1.0)
    ref_guides: list[RefGuide] = Field(default_factory=list, max_length=4)
    audio_url: str | None = None
    audio_b64: str | None = None
    audio_start_sec: float = 0.0
    use_generated_keyframes: bool = False


class StanzaRequest(BaseModel):
    request_id: str | None = Field(default=None, max_length=160)
    job_id: str | None = Field(default=None, max_length=160)
    song_id: str | None = Field(default=None, max_length=160)
    tier: Literal["draft", "standard", "hd", "cinema"] = "standard"
    fps: float = Field(24.0, ge=24.0, le=50.0)
    neg_prompt_embeds_b64: str | None = None
    ref_images_b64: dict[str, str] = Field(default_factory=dict)
    shots: list[StanzaShotSpec] = Field(..., min_length=1, max_length=24)


class EditRequest(BaseModel):
    request_id: str | None = Field(default=None, max_length=160)
    job_id: str | None = Field(default=None, max_length=160)
    song_id: str | None = Field(default=None, max_length=160)
    edit_kind: Literal["retake", "inpaint", "clean_plate", "day_to_night", "refine"] = "retake"
    video_url: str
    prompt: str = Field(..., min_length=1, max_length=4000)
    prompt_embeds_b64: str | None = None
    tier: Literal["draft", "standard", "hd"] = "standard"
    seed: int | None = None
    start_time: float | None = None
    end_time: float | None = None
    regenerate_audio: bool = False
    mask_url: str | None = None
    mask_b64: str | None = None
    audio_url: str | None = None
    audio_b64: str | None = None
    conditioning_strength: float = Field(1.0, ge=0.0, le=1.0)


class UpscaleRequest(BaseModel):
    request_id: str | None = Field(default=None, max_length=160)
    job_id: str | None = Field(default=None, max_length=160)
    song_id: str | None = Field(default=None, max_length=160)
    video_url: str
    prompt: str | None = Field(default=None, max_length=3000)
    prompt_embed_id: str | None = None
    prompt_embeds_b64: str | None = None
    target: Literal["1080p", "4k"] = "1080p"
    seed: int | None = None


@app.get("/health")
def health() -> dict[str, object]:
    desired, jobs = demand_tracker.snapshot()
    free_gb = 0.0
    used_gb = 0.0
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        free_gb = round(free_b / 1e9, 2)
        used_gb = round((total_b - free_b) / 1e9, 2)
    return {
        "ok": True,
        "role": WORKER_ROLE,
        "draining": draining_event.is_set(),
        "warmed": engine.warmed,
        "base_loaded": engine.base_loaded,
        "load_ms": engine.load_ms,
        "cuda": torch.cuda.is_available(),
        "gpus": engine.gpu_count,
        "mode": f"sp{engine.gpu_count}" if engine.gpu_count >= 2 else "single",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vram_used_gb": used_gb,
        "vram_free_gb": free_gb,
        "precision": LTX_PRECISION,
        "compile_backend": COMPILE_BACKEND,
        "cudagraph": USE_CUDAGRAPH,
        "diffvae": DIFFVAE_MODE_RAW,
        "default_sampler": DEFAULT_SAMPLER,
        "backbone": f"distilled_{LTX_PRECISION}",
        "gcs_bucket": GCS_BUCKET,
        "gcs_transport": GCS_TRANSPORT,
        "burst_ready": len(fleet_dispatcher.discover_burst_ips()),
        "min_burst": MIN_BURST_REPLICAS,
        "max_burst": MAX_BURST_REPLICAS,
        "in_flight": fleet_dispatcher.total_in_flight(),
        "waiting": fleet_dispatcher.waiting_count(),
        "demand": desired,
        "active_jobs": jobs,
    }


@app.get("/ready")
def ready() -> Response:
    if draining_event.is_set():
        return Response(content='{"ready":false,"draining":true}', media_type="application/json", status_code=503)
    if not engine.base_loaded:
        return Response(content='{"ready":false}', media_type="application/json", status_code=503)
    if engine.mgpu is not None and not engine.mgpu.is_alive:
        return Response(content='{"ready":false}', media_type="application/json", status_code=503)
    return Response(content='{"ready":true}', media_type="application/json", status_code=200)


@app.post("/warm")
def warm(hold_ms: int = 0, authorization: str | None = Header(default=None)) -> dict[str, object]:
    _check_auth(authorization)
    return engine.warm(hold_ms=hold_ms)


@app.post("/demand")
def set_demand(req: DemandRequest, authorization: str | None = Header(default=None)) -> dict[str, object]:
    _check_auth(authorization)
    total = demand_tracker.set_job(req.job_id, req.desired, req.ttl_sec)
    if burst_scaler.enabled():
        threading.Thread(
            target=burst_scaler.sync,
            args=(total, fleet_dispatcher.burst_in_flight()),
            daemon=True,
        ).start()
    return {"ok": True, "desired": total, "burst_ready": len(fleet_dispatcher.discover_burst_ips())}


@app.post("/cancel")
def cancel_jobs(
    req: CancelRequest,
    authorization: str | None = Header(default=None),
    x_internal_direct: str | None = Header(default=None),
) -> dict[str, object]:
    _check_auth(authorization)
    matched = cancellation_registry.cancel(
        request_id=req.request_id,
        job_id=req.job_id,
        song_id=req.song_id,
        all_jobs=req.all,
    )
    if WORKER_ROLE == "all" and x_internal_direct != "1":
        _fanout_burst_cancel(req.model_dump(), authorization)
    logger.info(
        "cancel[%s] req=%s job=%s song=%s all=%s matched=%d",
        WORKER_ROLE,
        req.request_id,
        req.job_id,
        req.song_id,
        req.all,
        matched,
    )
    return {"ok": True, "matched": matched}


@app.get("/metrics/demand")
def metrics_demand() -> dict[str, object]:
    desired, jobs = demand_tracker.snapshot()
    return {"desired": desired, "active_jobs": jobs, "burst_ready": len(fleet_dispatcher.discover_burst_ips())}


@app.get("/negative-embed")
def negative_embed(authorization: str | None = Header(default=None)) -> dict[str, object]:
    _check_auth(authorization)
    engine._ensure_base_loaded()
    return {"neg_prompt_embeds_b64": engine.neg_embeds_b64}


@app.post("/encode")
def encode_batch(req: EncodeRequest, authorization: str | None = Header(default=None)) -> dict[str, object]:
    _check_auth(authorization)
    t0 = time.monotonic()
    embed_ids = [embed_cache.key_for_prompt(p) for p in req.prompts]
    missing_map: dict[str, str] = {}
    for eid, p in zip(embed_ids, req.prompts, strict=True):
        if eid not in missing_map and not embed_cache.has(eid):
            missing_map[eid] = p

    if missing_map:
        miss_keys = list(missing_map.keys())
        miss_prompts = [missing_map[k] for k in miss_keys]
        encoded = engine.encode_prompts(miss_prompts)
        embed_cache.put_keyed(list(zip(miss_keys, encoded, strict=True)))

    cached_hits = len(embed_ids) - len(missing_map)
    out: dict[str, object] = {
        "embed_ids": embed_ids,
        "count": len(embed_ids),
        "cached_hits": cached_hits,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
    }
    if req.inline:
        out["embeds"] = [embed_cache.get(eid) for eid in embed_ids]
    return out


def _execute_generate_local(
    req: GenerateRequest,
    request_id: str,
    cancel_event: threading.Event,
) -> Response:
    engine._ensure_base_loaded()
    t0 = time.monotonic()
    fps = _validate_fps(req.fps)
    seed = req.seed if req.seed is not None else random.randint(1, 2_147_483_647)
    width, height = TIER_DIMENSIONS[req.tier]
    num_frames = snap_frames_to_grid(req.num_frames)

    engine.ensure_job_weights(
        needs_hq_dev=req.hq_dev,
        needs_conv_vae=(req.tier == "draft"),
    )

    with tempfile.TemporaryDirectory(prefix="ltx-gen-") as td:
        tmp = Path(td)
        start_img = _materialize_input(tmp, "start.jpg", req.start_image_url, req.start_image_b64)
        end_img = _materialize_input(tmp, "end.jpg", req.end_image_url, req.end_image_b64)
        ref_guides = _materialize_ref_guides(tmp, "gen", req.ref_guides)
        raw_audio = _materialize_input(tmp, "audio.bin", req.audio_url, req.audio_b64)
        carry_mp4 = _materialize_input(tmp, "carry.mp4", None, req.carry_video_b64) if (req.carry_video_b64 and start_img is None) else None

        carry_frames = req.carry_frames if carry_mp4 is not None else 0
        total_frames = snap_frames_to_grid(carry_frames + num_frames)
        clip_sec = total_frames / fps

        audio_path: Path | None = None
        if raw_audio is not None:
            audio_path = _pad_audio_to_duration(raw_audio, tmp / "audio_padded.wav", clip_sec)

        prompt_emb = _ensure_prompt_embed_b64(req.prompt_embeds_b64, req.prompt_embed_id, req.prompt)
        out_path = tmp / "out.mp4"
        job_spec = {
            "tier": req.tier,
            "fps": fps,
            "neg_prompt_embeds_b64": req.neg_prompt_embeds_b64 or engine.neg_embeds_b64,
            "shots": [
                {
                    "shot_id": request_id,
                    "seed": seed,
                    "num_frames": num_frames,
                    "sampler": req.sampler,
                    "num_steps": req.num_steps,
                    "hq_dev": req.hq_dev,
                    "lip_sync": req.lip_sync,
                    "prompt_embeds_b64": prompt_emb,
                    "start_img": str(start_img) if start_img else None,
                    "start_strength": req.start_strength,
                    "end_img": str(end_img) if end_img else None,
                    "end_frame_idx": req.end_frame_idx,
                    "end_strength": req.end_strength,
                    "ref_guides": ref_guides,
                    "carry_mp4": str(carry_mp4) if carry_mp4 else None,
                    "carry_frames": req.carry_frames,
                    "audio_path": str(audio_path) if audio_path else None,
                    "audio_start_sec": req.audio_start_sec,
                    "use_generated_keyframes": req.use_generated_keyframes,
                    "out_path": str(out_path),
                }
            ],
        }

        shot_ev: dict[str, Any] | None = None
        for ev in engine.run_stream_job(
            kind="stanza",
            job=job_spec,
            request_id=request_id,
            job_id=req.job_id,
            song_id=req.song_id,
            cancel_event=cancel_event,
        ):
            if ev.get("type") == "shot":
                shot_ev = ev

        if not out_path.exists():
            raise HTTPException(status_code=500, detail="Render completed without output file")
        mp4 = out_path.read_bytes()
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.info(
            "generate[%s] tier=%s sampler=%s steps=%s %dx%d frames=%d start=%s refs=%d lip=%s elapsed=%dms gpu_ms=%s bytes=%d",
            WORKER_ROLE,
            req.tier,
            req.sampler or DEFAULT_SAMPLER,
            req.num_steps or "auto",
            width,
            height,
            num_frames,
            bool(start_img),
            len(ref_guides),
            req.lip_sync,
            elapsed_ms,
            shot_ev.get("render_ms") if shot_ev else None,
            len(mp4),
        )
        return Response(
            content=mp4,
            media_type="video/mp4",
            headers={
                "X-Render-Ms": str(elapsed_ms),
                "X-Seed": str(seed),
                "X-Frames": str(num_frames),
                "X-Resolution": f"{width}x{height}",
            },
        )


async def _watch_disconnect(
    request: Request,
    request_id: str,
    done_ev: asyncio.Event,
    assigned_burst_ip: list[str | None],
    authorization: str | None,
) -> None:
    while not done_ev.is_set():
        try:
            await asyncio.wait_for(done_ev.wait(), timeout=0.25)
            return
        except asyncio.TimeoutError:
            pass
        try:
            if await request.is_disconnected():
                logger.info("client disconnected -> cancelling req=%s burst_ip=%s", request_id, assigned_burst_ip[0])
                cancellation_registry.cancel(request_id=request_id)
                if assigned_burst_ip[0]:
                    _fanout_burst_cancel({"request_id": request_id}, authorization, target_ip=assigned_burst_ip[0])
                return
        except Exception:
            return


@app.post("/generate")
async def generate(
    request: Request,
    req: GenerateRequest,
    authorization: str | None = Header(default=None),
    x_internal_direct: str | None = Header(default=None),
) -> Response:
    _check_auth(authorization)
    req_id = req.request_id or f"req-{uuid.uuid4().hex[:12]}"
    cancel_ev = cancellation_registry.register(req_id, req.job_id, req.song_id)
    done_ev = asyncio.Event()
    assigned_burst_ip: list[str | None] = [None]
    watcher = asyncio.create_task(_watch_disconnect(request, req_id, done_ev, assigned_burst_ip, authorization))

    def _run_sync() -> Response:
        if WORKER_ROLE == "all" and BURST_HEADLESS_HOST and x_internal_direct != "1":
            # Interactive single-shot redos hit warm Anchor first, overflowing to Burst when Anchor is busy.
            target, ip = fleet_dispatcher.acquire(prefer_burst=False, cancel_event=cancel_ev)
            try:
                if target == "burst" and ip:
                    assigned_burst_ip[0] = ip
                    payload = req.model_dump()
                    payload["request_id"] = req_id
                    payload["prompt_embeds_b64"] = _ensure_prompt_embed_b64(
                        payload.get("prompt_embeds_b64"), payload.get("prompt_embed_id"), payload.get("prompt")
                    )
                    payload["prompt_embed_id"] = None
                    if not payload.get("neg_prompt_embeds_b64") and engine.neg_embeds_b64:
                        payload["neg_prompt_embeds_b64"] = engine.neg_embeds_b64
                    if cancel_ev.is_set():
                        raise HTTPException(status_code=499, detail="Render cancelled")
                    with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=180.0, write=60.0, pool=10.0)) as cli:
                        resp = cli.post(
                            f"http://{ip}:{BURST_PORT}/generate",
                            json=payload,
                            headers=_forward_headers(authorization),
                        )
                    if resp.status_code >= 400:
                        raise HTTPException(status_code=resp.status_code, detail=resp.text[:300])
                    return Response(
                        content=resp.content,
                        media_type="video/mp4",
                        headers={
                            k: v
                            for k, v in resp.headers.items()
                            if k.lower() in {"x-render-ms", "x-seed", "x-frames", "x-resolution"}
                        },
                    )
                return _execute_generate_local(req, req_id, cancel_ev)
            finally:
                fleet_dispatcher.release(target, ip)
        return _execute_generate_local(req, req_id, cancel_ev)

    try:
        return await asyncio.to_thread(_run_sync)
    finally:
        done_ev.set()
        watcher.cancel()
        cancellation_registry.unregister(req_id)


def _execute_stanza_local_stream(
    req: StanzaRequest,
    request_id: str,
    cancel_event: threading.Event,
) -> Iterator[bytes]:
    engine._ensure_base_loaded()
    fps = _validate_fps(req.fps)
    width, height = TIER_DIMENSIONS[req.tier]
    engine.ensure_job_weights(
        needs_hq_dev=any(sh.hq_dev for sh in req.shots),
        needs_conv_vae=(req.tier == "draft"),
    )

    with tempfile.TemporaryDirectory(prefix="ltx-stanza-") as td:
        tmp = Path(td)
        shared_refs: dict[str, Path] = {}
        for ref_id, b64 in req.ref_images_b64.items():
            safe_name = hashlib.sha256(ref_id.encode("utf-8")).hexdigest()[:12]
            p = _materialize_input(tmp, f"shared_{safe_name}.jpg", None, b64)
            if p is not None:
                shared_refs[ref_id] = p

        shot_specs: list[dict[str, Any]] = []
        for idx, sh in enumerate(req.shots):
            if cancel_event.is_set():
                yield (json.dumps({"type": "cancelled"}) + "\n").encode("utf-8")
                return
            seed = sh.seed if sh.seed is not None else random.randint(1, 2_147_483_647)
            num_frames = snap_frames_to_grid(sh.num_frames)
            start_img = _materialize_input(tmp, f"start_{idx}.jpg", sh.start_image_url, sh.start_image_b64)
            end_img = _materialize_input(tmp, f"end_{idx}.jpg", sh.end_image_url, sh.end_image_b64)
            ref_guides = _materialize_ref_guides(tmp, f"s{idx}", sh.ref_guides, shared_refs)
            raw_audio = _materialize_input(tmp, f"audio_{idx}.bin", sh.audio_url, sh.audio_b64)

            carry_est = sh.carry_frames if (sh.carry_from_prev and start_img is None and idx > 0) else 0
            total_est = snap_frames_to_grid(carry_est + num_frames)
            audio_path = (
                _pad_audio_to_duration(raw_audio, tmp / f"audio_pad_{idx}.wav", total_est / fps)
                if raw_audio is not None
                else None
            )
            prompt_emb = _ensure_prompt_embed_b64(sh.prompt_embeds_b64, sh.prompt_embed_id, sh.prompt)
            shot_specs.append(
                {
                    "shot_id": sh.shot_id,
                    "seed": seed,
                    "num_frames": num_frames,
                    "exact_cut_frame_idx": sh.exact_cut_frame_idx,
                    "sampler": sh.sampler,
                    "num_steps": sh.num_steps,
                    "hq_dev": sh.hq_dev,
                    "lip_sync": sh.lip_sync,
                    "prompt_embeds_b64": prompt_emb,
                    "carry_from_prev": sh.carry_from_prev,
                    "carry_frames": sh.carry_frames,
                    "start_img": str(start_img) if start_img else None,
                    "start_strength": sh.start_strength,
                    "end_img": str(end_img) if end_img else None,
                    "end_frame_idx": sh.end_frame_idx,
                    "end_strength": sh.end_strength,
                    "ref_guides": ref_guides,
                    "audio_path": str(audio_path) if audio_path else None,
                    "audio_start_sec": sh.audio_start_sec,
                    "use_generated_keyframes": sh.use_generated_keyframes,
                    "out_path": str(tmp / f"shot_{idx}.mp4"),
                }
            )

        job_spec = {
            "tier": req.tier,
            "fps": fps,
            "neg_prompt_embeds_b64": req.neg_prompt_embeds_b64 or engine.neg_embeds_b64,
            "shared_refs": {k: str(v) for k, v in shared_refs.items()},
            "shots": shot_specs,
        }
        try:
            for ev in engine.run_stream_job(
                kind="stanza",
                job=job_spec,
                request_id=request_id,
                job_id=req.job_id,
                song_id=req.song_id,
                cancel_event=cancel_event,
            ):
                et = ev.get("type")
                if et == "started":
                    yield (json.dumps({"type": "started", "shot_id": ev["shot_id"], "worker": WORKER_ROLE}) + "\n").encode("utf-8")
                elif et == "shot":
                    mp4_bytes = Path(ev["out_path"]).read_bytes()
                    logger.info(
                        "stanza[%s] shot=%s %dx%d frames=%d carry=%d elapsed=%dms bytes=%d",
                        WORKER_ROLE,
                        ev["shot_id"],
                        width,
                        height,
                        ev["frames"],
                        ev["carry_frames"],
                        ev["render_ms"],
                        len(mp4_bytes),
                    )
                    out_ev = {
                        "type": "shot",
                        "shot_id": ev["shot_id"],
                        "seed": ev["seed"],
                        "frames": ev["frames"],
                        "carry_frames": ev["carry_frames"],
                        "render_ms": ev["render_ms"],
                        "mp4_b64": base64.b64encode(mp4_bytes).decode("ascii"),
                    }
                    yield (json.dumps(out_ev) + "\n").encode("utf-8")
                elif et == "done":
                    yield (json.dumps({"type": "done", "count": ev["count"]}) + "\n").encode("utf-8")
        except HTTPException as exc:
            if exc.status_code == 499:
                yield (json.dumps({"type": "cancelled"}) + "\n").encode("utf-8")
                return
            yield (json.dumps({"type": "error", "message": str(exc.detail)[:300]}) + "\n").encode("utf-8")
        except Exception as exc:
            logger.exception("stanza[%s] failed", WORKER_ROLE)
            yield (json.dumps({"type": "error", "message": str(exc)[:300]}) + "\n").encode("utf-8")


@app.post("/generate-stanza")
async def generate_stanza(
    request: Request,
    req: StanzaRequest,
    authorization: str | None = Header(default=None),
    x_internal_direct: str | None = Header(default=None),
) -> StreamingResponse:
    _check_auth(authorization)
    req_id = req.request_id or f"stanza-{uuid.uuid4().hex[:12]}"
    cancel_ev = cancellation_registry.register(req_id, req.job_id, req.song_id)
    client_gone_ev = threading.Event()
    out_q: queue.Queue[bytes | None] = queue.Queue(maxsize=32)
    assigned_burst_ip: list[str | None] = [None]

    def _enqueue(item: bytes | None) -> bool:
        while not client_gone_ev.is_set():
            try:
                out_q.put(item, timeout=0.5)
                return True
            except queue.Full:
                if client_gone_ev.is_set() or (item is not None and cancel_ev.is_set()):
                    return False
        return False

    def _producer() -> None:
        target: Literal["burst", "anchor"] | None = None
        ip: str | None = None
        try:
            if WORKER_ROLE == "all" and BURST_HEADLESS_HOST and x_internal_direct != "1":
                if not _enqueue((json.dumps({"type": "queued", "job_id": req.job_id}) + "\n").encode("utf-8")):
                    return
                target, ip = fleet_dispatcher.acquire(prefer_burst=True, cancel_event=cancel_ev)
                if target == "burst" and ip:
                    assigned_burst_ip[0] = ip
                    payload = req.model_dump()
                    payload["request_id"] = req_id
                    missing_idx: list[int] = []
                    for i, s in enumerate(payload["shots"]):
                        cached_emb = _resolve_embed_b64(
                            s.get("prompt_embeds_b64"), s.get("prompt_embed_id"), s.get("prompt")
                        )
                        if cached_emb:
                            s["prompt_embeds_b64"] = cached_emb
                        elif s.get("prompt"):
                            missing_idx.append(i)
                        s["prompt_embed_id"] = None
                    if missing_idx:
                        miss_prompts = [payload["shots"][i]["prompt"] for i in missing_idx]
                        encoded = engine.encode_prompts(miss_prompts)
                        embed_cache.put_keyed(
                            [(embed_cache.key_for_prompt(p), emb) for p, emb in zip(miss_prompts, encoded, strict=True)]
                        )
                        for i, emb in zip(missing_idx, encoded, strict=True):
                            payload["shots"][i]["prompt_embeds_b64"] = emb
                    if not payload.get("neg_prompt_embeds_b64") and engine.neg_embeds_b64:
                        payload["neg_prompt_embeds_b64"] = engine.neg_embeds_b64
                    if cancel_ev.is_set() or client_gone_ev.is_set():
                        _enqueue((json.dumps({"type": "cancelled"}) + "\n").encode("utf-8"))
                        return
                    with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=180.0, write=120.0, pool=10.0)) as cli:
                        with cli.stream(
                            "POST",
                            f"http://{ip}:{BURST_PORT}/generate-stanza",
                            json=payload,
                            headers=_forward_headers(authorization),
                        ) as resp:
                            if resp.status_code >= 400:
                                body = resp.read().decode("utf-8", errors="ignore")[:300]
                                _enqueue((json.dumps({"type": "error", "message": body}) + "\n").encode("utf-8"))
                                return
                            for chunk in resp.iter_bytes():
                                if client_gone_ev.is_set():
                                    return
                                if chunk and not _enqueue(chunk):
                                    return
                    return

            for chunk in _execute_stanza_local_stream(req, req_id, cancel_ev):
                if client_gone_ev.is_set() or not _enqueue(chunk):
                    return
        except HTTPException as exc:
            if exc.status_code == 499:
                _enqueue((json.dumps({"type": "cancelled"}) + "\n").encode("utf-8"))
            else:
                _enqueue((json.dumps({"type": "error", "message": str(exc.detail)[:300]}) + "\n").encode("utf-8"))
        except Exception as exc:
            logger.exception("stanza producer failed target=%s ip=%s", target, ip)
            _enqueue((json.dumps({"type": "error", "message": str(exc)[:300]}) + "\n").encode("utf-8"))
        finally:
            if target is not None:
                fleet_dispatcher.release(target, ip)
            _enqueue(None)

    threading.Thread(target=_producer, daemon=True).start()

    async def _async_stream():
        done_ev = asyncio.Event()
        watcher = asyncio.create_task(_watch_disconnect(request, req_id, done_ev, assigned_burst_ip, authorization))
        try:
            while True:
                item = await asyncio.to_thread(out_q.get)
                if item is None:
                    break
                yield item
        finally:
            client_gone_ev.set()
            done_ev.set()
            watcher.cancel()
            cancellation_registry.cancel(request_id=req_id)
            if assigned_burst_ip[0]:
                _fanout_burst_cancel({"request_id": req_id}, authorization, target_ip=assigned_burst_ip[0])
            cancellation_registry.unregister(req_id)

    return StreamingResponse(_async_stream(), media_type="application/x-ndjson")


def _execute_edit_local(req: EditRequest, request_id: str, cancel_event: threading.Event) -> Response:
    engine._ensure_base_loaded()
    t0 = time.monotonic()
    seed = req.seed if req.seed is not None else random.randint(1, 2_147_483_647)
    width, height = TIER_DIMENSIONS[req.tier]
    engine.ensure_job_weights(
        needs_conv_vae=(req.tier == "draft"),
        lora_key=None if req.edit_kind == "retake" else req.edit_kind,
    )

    with tempfile.TemporaryDirectory(prefix="ltx-edit-") as td:
        tmp = Path(td)
        src_raw = _materialize_input(tmp, "source.mp4", req.video_url, None)
        if not src_raw:
            raise HTTPException(status_code=400, detail="Missing source video")

        meta = get_videostream_metadata(str(src_raw))
        fps = float(meta.fps or 24.0)
        if round(fps) not in ALLOWED_FPS:
            fps = 24.0
        num_frames = snap_frames_to_grid(max(49, min(361, int(meta.frames or 121))))
        clip_sec = num_frames / fps
        out_path = tmp / "edited.mp4"
        prompt_emb = _ensure_prompt_embed_b64(req.prompt_embeds_b64, None, req.prompt)

        job_spec: dict[str, Any] = {
            "edit_kind": req.edit_kind,
            "tier": req.tier,
            "num_frames": num_frames,
            "fps": fps,
            "seed": seed,
            "prompt": req.prompt,
            "prompt_embeds_b64": prompt_emb,
            "src_raw": str(src_raw),
            "out_path": str(out_path),
            "regenerate_audio": req.regenerate_audio,
            "conditioning_strength": req.conditioning_strength,
        }

        if req.edit_kind == "retake":
            grid_step = 8.0 / fps
            min_context = min(1.0, max(grid_step * 2, clip_sec * 0.25))
            st = max(0.0, float(req.start_time if req.start_time is not None else min_context))
            et = float(req.end_time if req.end_time is not None else clip_sec)
            if st < min_context and et > clip_sec - min_context:
                st = min_context
            st = round(st / grid_step) * grid_step
            et = round(max(st + grid_step * 2, min(clip_sec, et)) / grid_step) * grid_step
            et = min(clip_sec, max(st + grid_step, et))
            job_spec["start_time"] = st
            job_spec["end_time"] = et
        else:
            norm_src = _prepare_source_video(src_raw, tmp / "norm.mp4", width, height, num_frames, fps)
            job_spec["norm_src"] = str(norm_src)
            raw_audio = _materialize_input(tmp, "audio.bin", req.audio_url, req.audio_b64)
            audio_path: Path | None = None
            if raw_audio is not None:
                audio_path = _pad_audio_to_duration(raw_audio, tmp / "audio_padded.wav", clip_sec)
            else:
                audio_probe = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(norm_src)],
                    capture_output=True,
                    text=True,
                )
                if "audio" in audio_probe.stdout:
                    audio_path = _pad_audio_to_duration(norm_src, tmp / "src_audio.wav", clip_sec)
            job_spec["audio_path"] = str(audio_path) if audio_path else None

            if req.edit_kind == "inpaint":
                mask_src = _materialize_input(tmp, "mask.png", req.mask_url, req.mask_b64)
                if not mask_src:
                    raise HTTPException(status_code=400, detail="Inpaint edit requires mask_url or mask_b64")
                mask_mp4 = _prepare_mask_video(mask_src, tmp / "mask.mp4", width // 2, height // 2, num_frames, fps)
                job_spec["mask_mp4"] = str(mask_mp4)

        for _ in engine.run_stream_job(
            kind="edit",
            job=job_spec,
            request_id=request_id,
            job_id=req.job_id,
            song_id=req.song_id,
            cancel_event=cancel_event,
        ):
            pass

        mp4 = out_path.read_bytes()
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.info("edit kind=%s tier=%s elapsed=%dms bytes=%d", req.edit_kind, req.tier, elapsed_ms, len(mp4))
        return Response(
            content=mp4,
            media_type="video/mp4",
            headers={
                "X-Render-Ms": str(elapsed_ms),
                "X-Seed": str(seed),
                "X-Frames": str(num_frames),
                "X-Resolution": f"{width}x{height}",
            },
        )


@app.post("/edit")
async def edit_clip(
    request: Request,
    req: EditRequest,
    authorization: str | None = Header(default=None),
    x_internal_direct: str | None = Header(default=None),
) -> Response:
    _check_auth(authorization)
    req_id = req.request_id or f"edit-{uuid.uuid4().hex[:12]}"
    cancel_ev = cancellation_registry.register(req_id, req.job_id, req.song_id)
    done_ev = asyncio.Event()
    assigned_burst_ip: list[str | None] = [None]
    watcher = asyncio.create_task(_watch_disconnect(request, req_id, done_ev, assigned_burst_ip, authorization))

    def _run_sync() -> Response:
        if WORKER_ROLE == "all" and BURST_HEADLESS_HOST and x_internal_direct != "1":
            # Interactive single-shot redos hit warm Anchor first, overflowing to Burst when Anchor is busy.
            target, ip = fleet_dispatcher.acquire(prefer_burst=False, cancel_event=cancel_ev)
            try:
                if target == "burst" and ip:
                    assigned_burst_ip[0] = ip
                    payload = req.model_dump()
                    payload["request_id"] = req_id
                    payload["prompt_embeds_b64"] = _ensure_prompt_embed_b64(req.prompt_embeds_b64, None, req.prompt)
                    with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)) as cli:
                        resp = cli.post(
                            f"http://{ip}:{BURST_PORT}/edit",
                            json=payload,
                            headers=_forward_headers(authorization),
                        )
                    if resp.status_code >= 400:
                        raise HTTPException(status_code=resp.status_code, detail=resp.text[:300])
                    return Response(
                        content=resp.content,
                        media_type="video/mp4",
                        headers={
                            k: v
                            for k, v in resp.headers.items()
                            if k.lower() in {"x-render-ms", "x-seed", "x-frames", "x-resolution"}
                        },
                    )
                return _execute_edit_local(req, req_id, cancel_ev)
            finally:
                fleet_dispatcher.release(target, ip)
        return _execute_edit_local(req, req_id, cancel_ev)

    try:
        return await asyncio.to_thread(_run_sync)
    finally:
        done_ev.set()
        watcher.cancel()
        cancellation_registry.unregister(req_id)


def _execute_upscale_local(req: UpscaleRequest, request_id: str, cancel_event: threading.Event) -> Response:
    engine._ensure_base_loaded()
    t0 = time.monotonic()
    seed = req.seed if req.seed is not None else random.randint(1, 2_147_483_647)
    is_4k = req.target == "4k"
    width, height = (3840, 2160) if is_4k else (1920, 1080)

    with tempfile.TemporaryDirectory(prefix="ltx-up-") as td:
        tmp = Path(td)
        src_raw = _materialize_input(tmp, "source.mp4", req.video_url, None)
        if not src_raw:
            raise HTTPException(status_code=400, detail="Missing source video")

        meta = get_videostream_metadata(str(src_raw))
        fps = float(meta.fps or 24.0)
        if round(fps) not in ALLOWED_FPS:
            fps = 24.0
        out_path = tmp / "upscaled.mp4"
        done_ev: dict[str, Any] = {}

        for ev in engine.run_stream_job(
            kind="upscale",
            job={
                "target": req.target,
                "fps": fps,
                "seed": seed,
                "src_path": str(src_raw),
                "out_path": str(out_path),
            },
            request_id=request_id,
            job_id=req.job_id,
            song_id=req.song_id,
            cancel_event=cancel_event,
        ):
            if ev.get("type") == "done":
                done_ev = ev

        mp4 = out_path.read_bytes()
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        total_frames = int(done_ev.get("frames") or meta.frames or 0)
        logger.info("upscale[sr] target=%s %dx%d frames=%d elapsed=%dms bytes=%d", req.target, width, height, total_frames, elapsed_ms, len(mp4))
        return Response(
            content=mp4,
            media_type="video/mp4",
            headers={
                "X-Render-Ms": str(elapsed_ms),
                "X-Seed": str(seed),
                "X-Frames": str(total_frames),
                "X-Resolution": f"{width}x{height}",
            },
        )


@app.post("/upscale")
async def upscale_clip(
    request: Request,
    req: UpscaleRequest,
    authorization: str | None = Header(default=None),
    x_internal_direct: str | None = Header(default=None),
) -> Response:
    _check_auth(authorization)
    req_id = req.request_id or f"up-{uuid.uuid4().hex[:12]}"
    cancel_ev = cancellation_registry.register(req_id, req.job_id, req.song_id)
    done_ev = asyncio.Event()
    assigned_burst_ip: list[str | None] = [None]
    watcher = asyncio.create_task(_watch_disconnect(request, req_id, done_ev, assigned_burst_ip, authorization))

    def _run_sync() -> Response:
        if WORKER_ROLE == "all" and BURST_HEADLESS_HOST and x_internal_direct != "1":
            target, ip = fleet_dispatcher.acquire(prefer_burst=True, cancel_event=cancel_ev)
            try:
                if target == "burst" and ip:
                    assigned_burst_ip[0] = ip
                    payload = req.model_dump()
                    payload["request_id"] = req_id
                    with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=900.0, write=60.0, pool=10.0)) as cli:
                        resp = cli.post(
                            f"http://{ip}:{BURST_PORT}/upscale",
                            json=payload,
                            headers=_forward_headers(authorization),
                        )
                    if resp.status_code >= 400:
                        raise HTTPException(status_code=resp.status_code, detail=resp.text[:300])
                    return Response(
                        content=resp.content,
                        media_type="video/mp4",
                        headers={
                            k: v
                            for k, v in resp.headers.items()
                            if k.lower() in {"x-render-ms", "x-seed", "x-frames", "x-resolution"}
                        },
                    )
                return _execute_upscale_local(req, req_id, cancel_ev)
            finally:
                fleet_dispatcher.release(target, ip)
        return _execute_upscale_local(req, req_id, cancel_ev)

    try:
        return await asyncio.to_thread(_run_sync)
    finally:
        done_ev.set()
        watcher.cancel()
        cancellation_registry.unregister(req_id)
