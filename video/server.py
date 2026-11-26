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
