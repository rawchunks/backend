from __future__ import annotations

import base64
import hashlib
import logging
import os
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
import torch
from fastapi import HTTPException

from ltx_core.allocator_trim_strategy import AllocatorTrimStrategy
from ltx_core.loader.placement import NO_RETENTION, RetentionPolicy
from ltx_core.loader.registry import ModelRegistry
from ltx_pipelines.multigpu.controller import MGPUController, SymmetricRunnerError
from ltx_pipelines.utils.blocks import PromptEncoder
from ltx_pipelines.utils.constants import DEFAULT_NEGATIVE_PROMPT
from ltx_pipelines.utils.model_paths import ModelPaths
from ltx_pipelines.utils.types import OffloadMode

import config
import media
import msr
import runner
import storage
from flux import Klein

logger = logging.getLogger("rawchunks.video.engine")


class CancellationRegistry:
    """Thread-safe cooperative cancellation hub coordinating queued waiters, active local GPU ranks
    via `/dev/shm` mmap flag, and Anchor -> Burst VPC cancel fan-out (<1s GPU release)."""

    def __init__(self, flag: runner.CancelFlag) -> None:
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


class EmbedCache:
    """Content-addressed in-RAM embedding store (raw zlib-compressed safetensors bytes, ~9.5 MiB/shot)."""

    def __init__(self, ttl_sec: float = 1800.0, max_items: int = 2048) -> None:
        self._lock = threading.Lock()
        self._ttl = ttl_sec
        self._max = max_items
        self._items: dict[str, tuple[str | bytes, float]] = {}

    @staticmethod
    def key_for_prompt(prompt: str) -> str:
        return f"emb-{hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:16]}"

    def put_bytes(self, pairs: Sequence[tuple[str, bytes]]) -> None:
        self.put_keyed(pairs)

    def put_keyed(self, pairs: Sequence[tuple[str, str | bytes]]) -> None:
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
        return self._get_raw(eid) is not None

    def _get_raw(self, eid: str | None) -> str | bytes | None:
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

    def get_bytes(self, eid: str | None) -> bytes | None:
        val = self._get_raw(eid)
        if val is None:
            return None
        if isinstance(val, bytes):
            return val
        return base64.b64decode(val)

    def get(self, eid: str | None) -> str | None:
        val = self._get_raw(eid)
        if val is None:
            return None
        if isinstance(val, str):
            return val
        return base64.b64encode(val).decode("ascii")

    def _prune_locked(self, now: float) -> None:
        for k in [k for k, (_, exp) in self._items.items() if exp <= now]:
            self._items.pop(k, None)


class GpuScheduler:
    """Cooperative priority GPU mutex (`P0: /encode` -> `P1: /image & /sketch-batch` -> `P2: /generate per-shot`)
    with fair aging (`P2` waiting >= `video_aging_sec` promotes ahead of `P1` to prevent video starvation),
    strict FIFO ordering within each effective tier, and clean cancellation while waiting."""

    def __init__(self, *, video_aging_sec: float = config.GPU_VIDEO_AGING_SEC) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._waiters: list[tuple[int, int, float]] = []
        self._granted: tuple[int, int, float] | None = None
        self._seq = 0
        self._busy = False
        self._video_aging_sec = max(0.0, float(video_aging_sec))

    def _effective_key(self, entry: tuple[int, int, float], now: float) -> tuple[int, int]:
        prio, seq, enqueued_at = entry
        if prio <= config.GPU_PRIO_ENCODE:
            return (0, seq)
        if prio >= config.GPU_PRIO_VIDEO and (now - enqueued_at) >= self._video_aging_sec:
            return (1, seq)
        if prio == config.GPU_PRIO_IMAGE:
            return (2, seq)
        return (3, seq)

    def _grant_next_locked(self) -> None:
        if self._busy or self._granted is not None or not self._waiters:
            return
        now = time.monotonic()
        self._granted = min(self._waiters, key=lambda e: self._effective_key(e, now))
        self._cond.notify_all()

    @contextmanager
    def acquire(
        self,
        priority: int,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[None]:
        if cancel_event is not None and cancel_event.is_set():
            raise HTTPException(status_code=499, detail="Request cancelled")
        with self._cond:
            self._seq += 1
            entry = (int(priority), self._seq, time.monotonic())
            self._waiters.append(entry)
            self._grant_next_locked()
            acquired = False
            try:
                while self._granted != entry:
                    if cancel_event is not None and cancel_event.is_set():
                        raise HTTPException(status_code=499, detail="Request cancelled")
                    self._cond.wait(timeout=0.1 if cancel_event is not None else None)
                self._waiters.remove(entry)
                self._granted = None
                self._busy = True
                acquired = True
            finally:
                if not acquired:
                    try:
                        self._waiters.remove(entry)
                    except ValueError:
                        pass
                    if self._granted == entry:
                        self._granted = None
                    self._grant_next_locked()
        try:
            yield
        finally:
            if acquired:
                with self._cond:
                    self._busy = False
                    self._grant_next_locked()


cancel_flag = runner.create_cancel_flag_file(config.CANCEL_FLAG_PATH)
cancellation_registry = CancellationRegistry(cancel_flag)
embed_cache = EmbedCache()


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
        self.gpu_scheduler = GpuScheduler()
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
        self.single_runner: runner.SingleGpuRunner | None = None
        self._vae_queue: Any = None
        self.neg_embeds_b64: str | None = None
        self.klein: Klein | None = None
        self.klein_ready = False
        self.base_loaded = False
        self.warmed = False
        self.load_ms: int | None = None

    def _fetch_klein_weights(self) -> None:
        """Selectively fetch native unquantized BF16 FLUX 3 Image Klein files from GCS over DirectPath gRPC
        (`model.safetensors`, `config.json`, `ae.safetensors`, `text_encoder/*`) asynchronously during LTX warmup."""
        t0 = time.monotonic()
        tasks: list[tuple[str, Path]] = [(rel, config.KLEIN_MODELS_DIR / rel) for rel in config.KLEIN_CORE_FILES]
        if config.GCS_BUCKET:
            te_prefix = (
                f"{config.KLEIN_GCS_PREFIX}/{config.KLEIN_TE_PREFIX}"
                if config.KLEIN_GCS_PREFIX
                else config.KLEIN_TE_PREFIX
            )
            te_objs = storage.gcs_fetcher.list_objects(te_prefix)
            if not te_objs:
                raise RuntimeError(
                    f"Missing FLUX 3 Image Klein text_encoder files in gs://{config.GCS_BUCKET}/{te_prefix}/"
                )
            prefix_strip = f"{config.KLEIN_GCS_PREFIX}/" if config.KLEIN_GCS_PREFIX else ""
            for obj_name in te_objs:
                rel = obj_name[len(prefix_strip) :] if prefix_strip and obj_name.startswith(prefix_strip) else obj_name
                if Path(rel).name in config.KLEIN_TE_SKIP:
                    continue
                tasks.append((rel, config.KLEIN_MODELS_DIR / rel))
        else:
            if not (config.KLEIN_MODELS_DIR / config.KLEIN_TE_PREFIX).is_dir():
                raise RuntimeError(
                    f"Missing local FLUX 3 Image Klein text_encoder directory: {config.KLEIN_MODELS_DIR / config.KLEIN_TE_PREFIX}"
                )

        with ThreadPoolExecutor(max_workers=min(8, max(1, len(tasks)))) as pool:
            futs = [
                pool.submit(storage.gcs_fetcher.ensure_file, rel, dst, prefix=config.KLEIN_GCS_PREFIX)
                for rel, dst in tasks
            ]
            for fut in as_completed(futs):
                fut.result()
        logger.info(
            "klein[%s] BF16 weights staged (%d files) in %.2fs",
            config.GCS_TRANSPORT,
            len(tasks),
            time.monotonic() - t0,
        )

    def _ensure_lora(self, lora_key: str) -> Path:
        rel = config.LORA_RELS.get(lora_key)
        dest = config.LORAS.get(lora_key)
        if not rel or not dest:
            raise RuntimeError(f"Unknown IC-LoRA '{lora_key}'")
        return storage.gcs_fetcher.ensure_file(rel, dest)

    def _fetch_anchor_negative_embed(self) -> str | None:
        if not config.ANCHOR_INTERNAL_URL:
            return None
        headers = {"Authorization": f"Bearer {config.API_KEY}"} if config.API_KEY else {}
        for attempt in range(5):
            try:
                resp = httpx.get(f"{config.ANCHOR_INTERNAL_URL}/negative-embed", headers=headers, timeout=5.0)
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
            storage.gcs_fetcher.ensure_file(config.REL_CONV_VAE, config.CONV_VAE_PATH)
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
            primary_rel = (
                config.REL_TRANSFORMER_DISTILLED_NVFP4
                if config.LTX_PRECISION == "nvfp4"
                else config.REL_TRANSFORMER_DISTILLED
            )
            primary_dst = (
                config.DISTILLED_NVFP4_PATH
                if config.LTX_PRECISION == "nvfp4"
                else config.DISTILLED_TRANSFORMER_PATH
            )
            required_files: list[tuple[str, Path]] = [
                (config.REL_DIFF_VAE, config.DIFF_VAE_PATH),
                (config.REL_AUDIO_VAE, config.AUDIO_VAE_PATH),
                (config.REL_SPATIAL_UPSAMPLER, config.SPATIAL_UPSAMPLER_PATH),
                (config.REL_DURATION_HEAD, config.DURATION_HEAD_PATH),
                (primary_rel, primary_dst),
                (config.LORA_RELS["msr"], config.LORAS["msr"]),
            ]
            if config.WORKER_ROLE == "all":
                required_files.append((config.REL_TEXT_ENCODER, config.TEXT_ENCODER_PATH))

            klein_first = config.KLEIN_ENABLED and config.WORKER_ROLE == "render" and self.gpu_count <= 1
            pool_workers = min(8, len(required_files) + (2 if klein_first else 1))
            with ThreadPoolExecutor(max_workers=pool_workers) as pool:
                futs = [pool.submit(storage.gcs_fetcher.ensure_file, rel, dst) for rel, dst in required_files]
                mc_fut = (
                    pool.submit(storage.gcs_fetcher.ensure_file, config.MEGACACHE_REL, config.MEGACACHE_LOCAL_PATH)
                    if config.MEGACACHE_REL
                    else None
                )
                klein_early_fut = pool.submit(self._fetch_klein_weights) if klein_first else None

                if mc_fut is not None:
                    try:
                        mc_fut.result()
                        os.environ["LTX_MEGACACHE_PATH"] = str(config.MEGACACHE_LOCAL_PATH)
                    except Exception as exc:
                        logger.info("optional sm_120 megacache not fetched (%s): %s", config.MEGACACHE_REL, exc)
                runner.load_megacache()

                if klein_first and klein_early_fut is not None:
                    klein_early_fut.result()
                    klein_device = torch.device("cuda", 0) if self.gpu_count >= 1 else torch.device("cpu")
                    with self.gpu_scheduler.acquire(config.GPU_PRIO_IMAGE):
                        klein = Klein(
                            config.KLEIN_MODELS_DIR,
                            device=klein_device,
                            punch_fn=storage.punch_safetensors,
                            compile_dit=config.KLEIN_COMPILE,
                        )
                        klein.load()
                        klein.warmup()
                        self.klein = klein
                        self.klein_ready = True
                    logger.info(
                        "FLUX 3 Image Klein READY in %.2fs (pre-LTX warmup; worker=%s)",
                        time.monotonic() - t0,
                        config.WORKER_ROLE,
                    )

                for fut in as_completed(futs):
                    fut.result()

            msr.split_msr_visual_safetensors(config.LORAS["msr"], config.MSR_VISUAL_PATH)

            # Phase 2 (Anchor ONLY): Load Gemma 4 12B + EmbeddingsProcessor ONCE permanently GPU-resident (~26 GB VRAM)
            # Zero double-load leak, zero PCIe reload thrashing -> ~40ms /encode latency!
            if config.WORKER_ROLE == "all":
                t_te = time.monotonic()
                self.te_registry = ModelRegistry(
                    cache_models=True,
                    cache_metadata=True,
                    placement_policy=RetentionPolicy(clean=NO_RETENTION, active=NO_RETENTION, lora=NO_RETENTION),
                )
                paths = ModelPaths.from_split(
                    transformer_path=str(primary_dst),
                    text_encoder_path=str(config.TEXT_ENCODER_PATH),
                    video_vae_path=str(config.DIFF_VAE_PATH),
                    audio_vae_path=str(config.AUDIO_VAE_PATH),
                    duration_head_path=str(config.DURATION_HEAD_PATH) if config.DURATION_HEAD_PATH.exists() else None,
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
                storage.punch_safetensors(
                    config.TEXT_ENCODER_PATH,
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
                    self.neg_embeds_b64 = media.encode_embeds_b64(neg_ctx.video_encoding, neg_ctx.audio_encoding)
                    del raw_neg, neg_ctx
                media.release_cuda_cache()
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
            # On 1-GPU render workers with KLEIN_ENABLED=true, Klein is already live above; pass `gpu_scheduler`
            # into SingleGpuRunner so P1 FLUX requests cleanly preempt LTX startup warmup between discrete steps.
            klein_fetch_pool: ThreadPoolExecutor | None = None
            klein_fetch_fut: Any = None
            if config.KLEIN_ENABLED and not self.klein_ready:
                klein_fetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="klein-fetch")
                klein_fetch_fut = klein_fetch_pool.submit(self._fetch_klein_weights)

            setup_kwargs: dict[str, Any] = {
                "dev_path": str(config.DEV_TRANSFORMER_PATH),
                "distilled_path": str(config.DISTILLED_TRANSFORMER_PATH),
                "distilled_nvfp4_path": str(config.DISTILLED_NVFP4_PATH),
                "diff_vae_path": str(config.DIFF_VAE_PATH),
                "conv_vae_path": str(config.CONV_VAE_PATH),
                "audio_vae_path": str(config.AUDIO_VAE_PATH),
                "spatial_upsampler_path": str(config.SPATIAL_UPSAMPLER_PATH),
                "lora_paths": {k: str(v) for k, v in config.LORAS.items()},
                "msr_visual_path": str(config.MSR_VISUAL_PATH),
                "msr_raw_path": str(config.LORAS["msr"]),
                "precision": config.LTX_PRECISION,
                "compile_backend": config.COMPILE_BACKEND,
                "use_cudagraph": config.USE_CUDAGRAPH,
                "diffvae_mode": config.DIFFVAE_MODE_RAW,
                "cancel_flag_path": config.CANCEL_FLAG_PATH,
                "neg_embeds_b64": self.neg_embeds_b64,
            }

            try:
                if self.gpu_count >= 2:
                    spawn_ctx = torch.multiprocessing.get_context("spawn")
                    self._vae_queue = spawn_ctx.SimpleQueue()
                    setup_kwargs["vae_queue"] = self._vae_queue
                    self.mgpu = MGPUController(runner.LtxSpRunner, num_gpus=self.gpu_count, cpu_threads_per_rank=8)
                    self.mgpu.start(timeout=timedelta(seconds=300), **setup_kwargs)
                else:
                    if self.klein_ready:
                        setup_kwargs["gpu_scheduler"] = self.gpu_scheduler
                    self.single_runner = runner.SingleGpuRunner(**setup_kwargs)

                if config.KLEIN_ENABLED and not self.klein_ready and klein_fetch_fut is not None:
                    klein_fetch_fut.result()
                    klein_device = torch.device("cuda", 0) if self.gpu_count >= 1 else torch.device("cpu")
                    klein = Klein(
                        config.KLEIN_MODELS_DIR,
                        device=klein_device,
                        punch_fn=storage.punch_safetensors,
                        compile_dit=config.KLEIN_COMPILE,
                    )
                    klein.load()
                    klein.warmup()
                    self.klein = klein
                    self.klein_ready = True
            finally:
                if klein_fetch_pool is not None:
                    klein_fetch_pool.shutdown(wait=False)

            # Export and asynchronously persist updated Mega-Cache back to GCS whenever cache artifact changed
            if self.klein_ready:
                with self.gpu_scheduler.acquire(config.GPU_PRIO_VIDEO):
                    mc_exported = runner.export_megacache()
            else:
                mc_exported = runner.export_megacache()
            if (
                mc_exported is not None
                and config.MEGACACHE_UPLOAD
                and config.GCS_BUCKET
                and config.MEGACACHE_REL
                and mc_exported[1] > 0
                and mc_exported[1] != runner.get_loaded_megacache_bytes()
            ):
                threading.Thread(
                    target=storage.gcs_fetcher.upload_file,
                    args=(config.MEGACACHE_REL, mc_exported[0]),
                    name="megacache-upload",
                    daemon=True,
                ).start()

            self.base_loaded = True
            self.warmed = True
            self.load_ms = int((time.monotonic() - t0) * 1000)
            logger.info(
                "LTX-2.5 worker[%s] READY in %.2fs (gpus=%d, mode=%s, precision=%s, backend=%s, cudagraph=%s, diffvae=%s, klein=%s)",
                config.WORKER_ROLE,
                self.load_ms / 1000.0,
                self.gpu_count,
                f"sp{self.gpu_count}" if self.gpu_count >= 2 else "single",
                config.LTX_PRECISION,
                config.COMPILE_BACKEND,
                config.USE_CUDAGRAPH,
                config.DIFFVAE_MODE_RAW,
                self.klein_ready,
            )
            threading.Thread(target=self._bg_prefetch_secondary, name="ltx-secondary-fetch", daemon=True).start()

    def ensure_neg_embeds_b64(self) -> str | None:
        if self.neg_embeds_b64:
            return self.neg_embeds_b64
        if config.WORKER_ROLE != "all":
            fetched = self._fetch_anchor_negative_embed()
            if fetched:
                self.neg_embeds_b64 = fetched
                return fetched
        return None

    def has_resident_neg_embeds(self) -> bool:
        if self.single_runner is not None:
            return (
                getattr(self.single_runner._core, "_neg_v_ctx", None) is not None
                and getattr(self.single_runner._core, "_neg_a_ctx", None) is not None
            )
        return bool(self.neg_embeds_b64)

    @torch.inference_mode()
    def encode_prompts_bytes(self, prompts: list[str]) -> list[bytes]:
        self._ensure_base_loaded()
        if self._gpu_text_encoder is None or self._gpu_embeddings_processor is None:
            raise HTTPException(status_code=400, detail="POST /encode is only available on WORKER_ROLE=all")
        if not prompts:
            return []

        def _run_resident() -> list[bytes]:
            results: list[bytes] = []
            for start in range(0, len(prompts), config.ENCODE_MICRO_BATCH):
                batch = prompts[start : start + config.ENCODE_MICRO_BATCH]
                raw_outputs = self._gpu_text_encoder.encode(batch)
                for hs, mask in raw_outputs:
                    item = self._gpu_embeddings_processor.process_hidden_states(hs, mask)
                    results.append(media.encode_embeds_bytes(item.video_encoding, item.audio_encoding))
                    del item
                del raw_outputs
            return results

        # P0 cooperative priority on 1-GPU Anchor: executes immediately between individual video shots (~40ms).
        with self.encode_lock:
            if self.gpu_count <= 1:
                with self.gpu_scheduler.acquire(config.GPU_PRIO_ENCODE):
                    return _run_resident()
            return _run_resident()

    @torch.inference_mode()
    def encode_prompts(self, prompts: list[str]) -> list[str]:
        return [base64.b64encode(b).decode("ascii") for b in self.encode_prompts_bytes(prompts)]

    def generate_image(
        self,
        *,
        prompt: str,
        width: int,
        height: int,
        refs: Sequence[bytes],
        bboxes: list[dict[str, Any]] | None,
        seed: int | None,
        mode: Literal["compose", "edit"] = "compose",
        steps: int | None = None,
        format: Literal["jpeg", "png"] = "jpeg",
        cancel_event: threading.Event | None = None,
    ) -> tuple[bytes, int, int, int, int]:
        """Run native BF16 FLUX 3 Image Klein under P1 cooperative GPU priority.
        Does NOT block on `init_lock` / LTX warmup once `klein_ready` is True."""
        if not config.KLEIN_ENABLED:
            raise HTTPException(status_code=503, detail="FLUX 3 Image Klein is not enabled on this worker")
        if self.klein is None or not self.klein_ready:
            if not self.base_loaded:
                raise HTTPException(status_code=503, detail="FLUX 3 Image Klein is warming up")
            raise HTTPException(status_code=503, detail="FLUX 3 Image Klein is not enabled on this worker")
        with self.gpu_scheduler.acquire(config.GPU_PRIO_IMAGE, cancel_event=cancel_event):
            t0 = time.monotonic()
            try:
                image_bytes, out_seed, out_w, out_h = self.klein.generate(
                    prompt=prompt,
                    width=width,
                    height=height,
                    refs=refs,
                    bboxes=bboxes,
                    seed=seed,
                    mode=mode,
                    steps=steps,
                    format=format,
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            infer_ms = int((time.monotonic() - t0) * 1000)
            return image_bytes, out_seed, out_w, out_h, infer_ms

    def ensure_job_weights(
        self,
        *,
        needs_hq_dev: bool = False,
        needs_conv_vae: bool = False,
        lora_key: str | None = None,
    ) -> None:
        if needs_conv_vae:
            storage.gcs_fetcher.ensure_file(config.REL_CONV_VAE, config.CONV_VAE_PATH)
        if needs_hq_dev:
            storage.gcs_fetcher.ensure_file(config.REL_TRANSFORMER_DEV, config.DEV_TRANSFORMER_PATH)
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
        if self.mgpu is None and kind == "stanza":
            assert self.single_runner is not None

            @contextmanager
            def _per_shot_gpu_guard() -> Iterator[None]:
                with self.gpu_scheduler.acquire(config.GPU_PRIO_VIDEO, cancel_event=cancel_event):
                    if not cancellation_registry.set_active_local(request_id, job_id, song_id, cancel_event):
                        raise HTTPException(status_code=499, detail="Render cancelled")
                    try:
                        yield
                    finally:
                        cancellation_registry.clear_active_local(request_id)

            try:
                for item in self.single_runner.stream(
                    kind="stanza",
                    job=job,
                    shot_gpu_guard=_per_shot_gpu_guard,
                    embed_loader=ensure_prompt_embed_bytes,
                ):
                    yield item
            except runner.GenerationCancelledError as exc:
                logger.info("single-gpu stanza cancelled cleanly: req=%s", request_id)
                raise HTTPException(status_code=499, detail="Render cancelled") from exc
            return

        with self.gpu_scheduler.acquire(config.GPU_PRIO_VIDEO, cancel_event=cancel_event):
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
                    except runner.GenerationCancelledError as exc:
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
            "role": config.WORKER_ROLE,
            "warmed": self.warmed,
            "gpus": self.gpu_count,
            "mode": f"sp{self.gpu_count}" if self.gpu_count >= 2 else "single",
            "compile_backend": config.COMPILE_BACKEND,
            "cudagraph": config.USE_CUDAGRAPH,
            "diffvae": config.DIFFVAE_MODE_RAW,
            "klein_enabled": config.KLEIN_ENABLED,
            "klein_ready": self.klein_ready,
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


_embed_fetch_lock = threading.Lock()
_embed_fetch_events: dict[str, threading.Event] = {}


def fetch_anchor_embed_bytes(embed_id: str, *, _allow_retry: bool = True) -> bytes:
    """Pull a raw zlib-compressed safetensors prompt embedding from Anchor over VPC (zero base64/JSON)."""
    cached = embed_cache.get_bytes(embed_id)
    if cached is not None:
        return cached
    if not config.ANCHOR_INTERNAL_URL:
        raise HTTPException(status_code=400, detail="Render-only burst worker requires precomputed prompt_embeds_b64")

    wait_ev: threading.Event | None = None
    with _embed_fetch_lock:
        cached = embed_cache.get_bytes(embed_id)
        if cached is not None:
            return cached
        existing = _embed_fetch_events.get(embed_id)
        if existing is not None:
            wait_ev = existing
        else:
            _embed_fetch_events[embed_id] = threading.Event()

    if wait_ev is not None:
        wait_ev.wait(timeout=30.0)
        cached = embed_cache.get_bytes(embed_id)
        if cached is not None:
            return cached
        if _allow_retry:
            return fetch_anchor_embed_bytes(embed_id, _allow_retry=False)
        raise HTTPException(status_code=502, detail=f"Anchor embed pull failed for {embed_id}")

    try:
        headers = {"Authorization": f"Bearer {config.API_KEY}"} if config.API_KEY else {}
        resp = httpx.get(f"{config.ANCHOR_INTERNAL_URL}/embed/{embed_id}", headers=headers, timeout=30.0)
        if resp.status_code != 200 or not resp.content:
            raise HTTPException(
                status_code=502,
                detail=f"Anchor embed pull failed for {embed_id} (HTTP {resp.status_code})",
            )
        data = bytes(resp.content)
        embed_cache.put_bytes([(embed_id, data)])
        return data
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Anchor embed pull failed: {exc}") from exc
    finally:
        with _embed_fetch_lock:
            done_ev = _embed_fetch_events.pop(embed_id, None)
            if done_ev is not None:
                done_ev.set()


def prefetch_anchor_embeds(embed_ids: Sequence[str]) -> None:
    """Asynchronously pull upcoming stanza shot embeddings from Anchor while Shot 0 renders on GPU."""
    if config.WORKER_ROLE == "all" or not config.ANCHOR_INTERNAL_URL:
        return
    todo: list[str] = []
    seen: set[str] = set()
    for eid in embed_ids:
        if not eid or eid in seen or embed_cache.has(eid):
            continue
        seen.add(eid)
        todo.append(eid)
    if not todo:
        return

    def _worker() -> None:
        for eid in todo:
            try:
                fetch_anchor_embed_bytes(eid)
            except Exception as exc:
                logger.warning("background embed prefetch failed eid=%s: %s", eid, exc)

    threading.Thread(target=_worker, name="embed-prefetch", daemon=True).start()


def resolve_embed_bytes(embeds_b64: str | None, embed_id: str | None, prompt: str | None = None) -> bytes | None:
    if embeds_b64:
        return base64.b64decode(embeds_b64)
    cached = embed_cache.get_bytes(embed_id)
    if cached is not None:
        return cached
    if prompt:
        return embed_cache.get_bytes(embed_cache.key_for_prompt(prompt))
    return None


def resolve_embed_b64(embeds_b64: str | None, embed_id: str | None, prompt: str | None = None) -> str | None:
    if embeds_b64:
        return embeds_b64
    cached = embed_cache.get(embed_id)
    if cached:
        return cached
    if prompt:
        return embed_cache.get(embed_cache.key_for_prompt(prompt))
    return None


def ensure_prompt_embeds_batch(prompts: Sequence[str]) -> tuple[list[str], int]:
    """Encode cache-missing prompts on Anchor and return `(embed_ids, cached_hits)`."""
    embed_ids = [embed_cache.key_for_prompt(p) for p in prompts]
    missing_map: dict[str, str] = {}
    for eid, p in zip(embed_ids, prompts, strict=True):
        if eid not in missing_map and not embed_cache.has(eid):
            missing_map[eid] = p
    if missing_map:
        miss_keys = list(missing_map.keys())
        miss_prompts = [missing_map[k] for k in miss_keys]
        if type(engine).encode_prompts is not Engine.encode_prompts or "encode_prompts" in engine.__dict__:
            encoded = engine.encode_prompts(miss_prompts)
            embed_cache.put_keyed(list(zip(miss_keys, encoded, strict=True)))
        else:
            encoded_bytes = engine.encode_prompts_bytes(miss_prompts)
            embed_cache.put_bytes(list(zip(miss_keys, encoded_bytes, strict=True)))
    return embed_ids, len(embed_ids) - len(missing_map)


def resolve_embed_raw(embeds_b64: str | None, embed_id: str | None, prompt: str | None = None) -> str | bytes | None:
    if embeds_b64:
        return embeds_b64
    cached = embed_cache._get_raw(embed_id)
    if cached is not None:
        return cached
    if prompt:
        return embed_cache._get_raw(embed_cache.key_for_prompt(prompt))
    return None


def ensure_prompt_embed_raw(embeds_b64: str | None, embed_id: str | None, prompt: str | None) -> str | bytes:
    resolved = resolve_embed_raw(embeds_b64, embed_id, prompt)
    if resolved is not None:
        return resolved
    if config.WORKER_ROLE != "all":
        if embed_id and config.ANCHOR_INTERNAL_URL:
            return fetch_anchor_embed_bytes(embed_id)
        raise HTTPException(status_code=400, detail="Render-only burst worker requires precomputed prompt_embeds_b64")
    if not prompt or not prompt.strip():
        raise HTTPException(status_code=400, detail="Either prompt or prompt_embeds_b64 is required")
    embed_ids, _hits = ensure_prompt_embeds_batch([prompt])
    cached = embed_cache._get_raw(embed_ids[0])
    assert cached is not None
    return cached


def ensure_prompt_embed_bytes(embeds_b64: str | None, embed_id: str | None, prompt: str | None) -> bytes:
    raw = ensure_prompt_embed_raw(embeds_b64, embed_id, prompt)
    if isinstance(raw, bytes):
        return raw
    return base64.b64decode(raw)


def ensure_prompt_embed_b64(embeds_b64: str | None, embed_id: str | None, prompt: str | None) -> str:
    resolved = resolve_embed_b64(embeds_b64, embed_id, prompt)
    if resolved:
        return resolved
    if config.WORKER_ROLE != "all":
        if embed_id and config.ANCHOR_INTERNAL_URL:
            return base64.b64encode(fetch_anchor_embed_bytes(embed_id)).decode("ascii")
        raise HTTPException(status_code=400, detail="Render-only burst worker requires precomputed prompt_embeds_b64")
    if not prompt or not prompt.strip():
        raise HTTPException(status_code=400, detail="Either prompt or prompt_embeds_b64 is required")
    embed_ids, _hits = ensure_prompt_embeds_batch([prompt])
    cached = embed_cache.get(embed_ids[0])
    assert cached is not None
    return cached
