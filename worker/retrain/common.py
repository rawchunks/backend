"""Shared Blackwell Spot + Cloud Run GCS training harness for Gate 4 clean-room retraining.

Provides unified, zero-shortcut infrastructure for every Gate 4 model (`msst`, `beat`, `speaker`,
`skey`, `muscriptor`, `livesynth`):
  - Blackwell `sm_120` runtime setup (TF32/BF16, FlashAttention-2 SDPA, optional `torch.compile` + DDP)
  - Exponential Moving Average (`ModelEMA`) with warmup-ramped decay
  - Linear LR warmup + cosine annealing scheduler (`build_warmup_cosine_scheduler`)
  - 5s GCP Spot VM preemption metadata watchdog + SIGTERM + wall-clock budget -> exit code 75
  - Settled-file 45s GCS milestone + `latest_ckpt.pt` + `best_ckpt.pt` sync daemon (`https` transport)
  - Fail-closed quality promotion gates (`verify_promotion_gates`) blocking `/latest/` upload on sub-par models
  - Strict Gate 4 commercial-clean provenance validation (zero MUSDB18 / VoxCeleb / TidyVoiceX / NC / GPL / LGPL)
  - Zero-LGPL audio I/O including byte-range WAV crop seeking (`read_audio`, `read_audio_crop`, `resample_audio`)
"""
from __future__ import annotations

import contextlib
import copy
import datetime
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import signal
import struct
import sys
import threading
import time
from typing import Any, Iterator, Mapping, Optional, Sequence, Union
import urllib.request

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

DEFAULT_BUCKET = "rawchunks-acestep-us-central1"
DEFAULT_MAX_WALL_SEC = 41400  # 11.5h — safely under Cloud Run Job 12h slice cap; set 0 on unlimited Spot VMs
DEFAULT_SYNC_INTERVAL_SEC = 15.0
DEFAULT_DDP_TIMEOUT = datetime.timedelta(minutes=60)
EXIT_CODE_RESUME = 75
SPOT_PREEMPT_METADATA_URL = "http://metadata.google.internal/computeMetadata/v1/instance/preempted"


def resolve_gcs_bucket(default: str = DEFAULT_BUCKET) -> str:
    """Resolve target GCS bucket from canonical ACESTEP_GCS_BUCKET or GCS_BUCKET env vars."""
    for key in ("ACESTEP_GCS_BUCKET", "GCS_BUCKET"):
        val = (os.environ.get(key) or "").strip()
        if val:
            return val
    return default


def resolve_num_workers(dev: str, default_cap: int = 6) -> int:
    """Resolve DataLoader worker count: 0 on CPU, else `RETRAIN_NUM_WORKERS` when set, else `min(default_cap, cpu_count)`."""
    if str(dev) == "cpu":
        return 0
    raw = (os.environ.get("RETRAIN_NUM_WORKERS") or "").strip()
    if raw:
        try:
            val = int(raw)
        except ValueError as err:
            raise ValueError(f"Invalid RETRAIN_NUM_WORKERS value: {raw!r} (expected non-negative integer)") from err
        if val < 0:
            raise ValueError(f"Invalid RETRAIN_NUM_WORKERS value: {raw!r} (must be >= 0)")
        return val
    return min(int(default_cap), os.cpu_count() or 4)


def resolve_sync_interval_sec(default: float = DEFAULT_SYNC_INTERVAL_SEC) -> float:
    """Resolve MilestoneSyncer interval from MILESTONE_SYNC_SEC env var (minimum 1.0s)."""
    raw = (os.environ.get("MILESTONE_SYNC_SEC") or "").strip()
    if raw:
        try:
            return max(1.0, float(raw))
        except ValueError as err:
            print(f"[retrain] Invalid MILESTONE_SYNC_SEC={raw!r}; using default {default}s ({err})", flush=True)
    return max(1.0, float(default))


ALLOWED_COMMERCIAL_LICENSES = frozenset(
    {
        "cc0",
        "cc0-1.0",
        "public domain",
        "public-domain",
        "publicdomain",
        "cc-by",
        "cc-by-3.0",
        "cc-by-4.0",
        "cc-by/cc0",
        "odc-by",
        "odc-by-1.0",
        "mit",
        "apache-2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "bsd-3-clause/pd",
        "commercial-licensed",
        "rawchunks-consented",
        "rawchunks-cleanroom-commercial",
    }
)

FORBIDDEN_PROVENANCE_TOKENS = (
    "musdb",
    "voxceleb",
    "voxblink",
    "cn-celeb",
    "tidyvoicex",
    "tidyvoice-x",
    "tidyvoice_x",
    "common_voice",
    "commonvoice",
    "moisesdb",
    "medleydb",
    "maestro",
    "slakh2100",
    "slakh",
    "lakh",
    "lmd_full",
    "lmd_matched",
    "ikala",
    "crowdioset",
    "deezer",
    "jazzsamba",
    "duality-kara2",
    "duality_kara2",
    "htdemucs",
    "bs-roformer-ep317",
    "opensinger",
    "gtsinger",
    "dns4_it",
    "acestep_synth",
    "acestep-synth",
    "cc-by-nc",
    "-nc-",
    "noncommercial",
    "non-commercial",
    "cc-by-sa",
    "cc-by-nd",
    "gpl",
    "lgpl",
    "agpl",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_corpus_provenance(manifest: dict[str, Any]) -> dict[str, Any]:
    """Enforce Gate 4 clean-room commercial corpus rules before any training step runs."""
    sources = manifest.get("provenance") or manifest.get("sources") or []
    if not isinstance(sources, list) or not sources:
        raise ValueError("Gate 4 provenance audit failed: manifest must declare non-empty commercial-clean provenance list")
    verified_names: list[str] = []
    for entry in sources:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid provenance entry: {entry!r}")
        name = str(entry.get("corpus_id") or entry.get("source") or entry.get("name") or "").strip()
        lic = str(entry.get("license") or "").strip()
        combined = f"{name} {lic} {entry.get('url', '')} {entry.get('notes', '')}".lower()
        for bad in FORBIDDEN_PROVENANCE_TOKENS:
            if bad in combined:
                raise ValueError(
                    f"Gate 4 provenance violation: forbidden corpus/license token '{bad}' in source '{name}' ({lic})"
                )
        if lic.lower() not in ALLOWED_COMMERCIAL_LICENSES:
            raise ValueError(
                f"Gate 4 provenance violation: unapproved license '{lic}' on source '{name}'; "
                f"allowed: {sorted(ALLOWED_COMMERCIAL_LICENSES)}"
            )
        verified_names.append(f"{name}:{lic}")
    return {"verified": True, "sources": verified_names, "audit_tag": "+".join(verified_names)}


def resolve_prepared_root(gcs_mount: Path, work_dir: Path, subdir: str) -> Path:
    """Resolve fast local NVMe prepared store (`/mnt/nvme/<subdir>`), GCS FUSE, or local work_dir."""
    nvme_root = Path(os.environ.get("NVME_SCRATCH_DIR", "/mnt/nvme"))
    nvme_cand = nvme_root / subdir
    if nvme_cand.is_dir():
        print(f"[retrain] Using local NVMe prepared store: {nvme_cand}", flush=True)
        return nvme_cand
    if gcs_mount.is_dir():
        root = gcs_mount / subdir
        print(f"[retrain] Using GCS FUSE prepared store: {root}", flush=True)
        return root
    root = work_dir / subdir
    print(f"[retrain] NVMe/GCS mounts absent; using local store: {root}", flush=True)
    return root


# --- Blackwell sm_120 Runtime, DDP, EMA & Warmup Scheduler ---

def configure_blackwell_runtime() -> dict[str, Any]:
    """Configure PyTorch for Blackwell RTX PRO 6000 (sm_120) TF32/BF16 + FlashAttention-2 SDPA."""
    import torch

    os.environ.setdefault("ACESTEP_GCS_TRANSPORT", "https")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    info: dict[str, Any] = {"cuda": bool(torch.cuda.is_available()), "bf16": False, "tf32": False}
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        info["bf16"] = bool(torch.cuda.is_bf16_supported())
        info["tf32"] = True
        info["device_name"] = torch.cuda.get_device_name(0)
    return info


def init_ddp() -> tuple[int, int, int]:
    """Initialize PyTorch DDP when launched under torchrun (`WORLD_SIZE > 1`); returns `(rank, local_rank, world_size)`."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        import torch
        import torch.distributed as dist

        if not dist.is_initialized():
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=60))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def cleanup_ddp() -> None:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
    except ImportError as err:
        print(f"[retrain] torch.distributed unavailable during cleanup: {err}", flush=True)


def ddp_barrier(world_size: int = 1) -> None:
    """Synchronize all DDP ranks when `world_size > 1`; 100% no-op on single-GPU runs."""
    if int(world_size) <= 1:
        return
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def ddp_should_stop(
    budget: "SliceBudget",
    *,
    world_size: int = 1,
    device: Any = None,
) -> bool:
    """Synchronized stop decision across all DDP ranks via `dist.all_reduce(MAX)`.

    Prevents NCCL deadlocks when only rank 0 detects GCP Spot preemption, SIGTERM,
    or wall-clock budget expiry. 100% no-op passthrough when `world_size <= 1`.
    """
    local_stop = bool(budget.should_handoff())
    if int(world_size) <= 1:
        return local_stop
    import torch
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return local_stop
    backend = dist.get_backend()
    if backend == "nccl":
        if device is not None and str(device).startswith("cuda"):
            target_dev = torch.device(device)
        elif torch.cuda.is_available():
            target_dev = torch.device("cuda", torch.cuda.current_device())
        else:
            target_dev = torch.device("cpu")
    else:
        target_dev = torch.device("cpu")
    flag = torch.tensor([1 if local_stop else 0], dtype=torch.int32, device=target_dev)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(int(flag.item()) > 0)


def unwrap_model(model: Any) -> Any:
    """Unwrap `torch.compile` (`_orig_mod`) and DDP (`.module`) wrappers in any nesting order."""
    m = model
    seen: set[int] = set()
    while id(m) not in seen:
        seen.add(id(m))
        if hasattr(m, "_orig_mod"):
            m = m._orig_mod
        elif hasattr(m, "module"):
            m = m.module
        else:
            break
    return m


def maybe_compile_model(model: Any, *, enabled: Optional[bool] = None) -> Any:
    """Optionally apply `torch.compile` when CUDA + RETRAIN_COMPILE=1 are active."""
    import torch

    should = (
        bool(enabled)
        if enabled is not None
        else (os.environ.get("RETRAIN_COMPILE", "0").strip().lower() in ("1", "true", "yes"))
    )
    if should and torch.cuda.is_available() and hasattr(torch, "compile"):
        return torch.compile(model, mode="default")
    return model


class ModelEMA:
    """Exponential Moving Average (EMA) parameter shadow with warmup-ramped decay."""

    def __init__(self, model: Any, *, decay: float = 0.999) -> None:
        import torch

        self.decay = float(decay)
        self.updates = 0
        raw = unwrap_model(model)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone().float() for k, v in raw.state_dict().items()
        }

    def _effective_decay(self) -> float:
        ramp = (1.0 + float(self.updates)) / (10.0 + float(self.updates))
        return min(self.decay, ramp)

    def update(self, model: Any) -> None:
        import torch

        self.updates += 1
        d = self._effective_decay()
        raw = unwrap_model(model)
        with torch.no_grad():
            for k, v in raw.state_dict().items():
                if k not in self.shadow:
                    self.shadow[k] = v.detach().clone().float()
                elif v.is_floating_point():
                    src = v.detach().to(device=self.shadow[k].device, dtype=torch.float32)
                    self.shadow[k].mul_(d).add_(src, alpha=1.0 - d)
                else:
                    self.shadow[k].copy_(v.detach().to(device=self.shadow[k].device))

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "updates": self.updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.updates = int(state.get("updates", 0))
        loaded_shadow = state.get("shadow") or {}
        for k, v in loaded_shadow.items():
            if k in self.shadow:
                self.shadow[k] = v.detach().to(device=self.shadow[k].device, dtype=self.shadow[k].dtype)
            else:
                self.shadow[k] = v.detach().clone()

    def apply_to(self, target_model: Any) -> Any:
        raw = unwrap_model(target_model)
        cur = raw.state_dict()
        casted = {
            k: self.shadow[k].to(device=cur[k].device, dtype=cur[k].dtype)
            for k in cur
            if k in self.shadow
        }
        raw.load_state_dict(casted, strict=True)
        return raw

    def export_state_dict(self, model: Any) -> dict[str, Any]:
        raw = unwrap_model(model)
        cur = raw.state_dict()
        return {
            k: self.shadow[k].detach().to(device="cpu", dtype=cur[k].dtype).clone()
            for k in cur
            if k in self.shadow
        }

    @contextlib.contextmanager
    def applied_to(self, target_model: Any) -> Iterator[Any]:
        """Temporarily swap EMA weights onto `target_model` without duplicating GPU VRAM."""
        raw = unwrap_model(target_model)
        backup = {k: v.detach().cpu().clone() for k, v in raw.state_dict().items()}
        was_training = bool(raw.training)
        try:
            self.apply_to(raw)
            raw.eval()
            yield raw
        finally:
            cur = raw.state_dict()
            restored = {k: backup[k].to(device=cur[k].device, dtype=cur[k].dtype) for k in cur}
            raw.load_state_dict(restored, strict=True)
            if was_training:
                raw.train()

    def clone_eval_model(self, model: Any) -> Any:
        cloned = copy.deepcopy(unwrap_model(model))
        self.apply_to(cloned)
        cloned.eval()
        return cloned


def build_warmup_cosine_scheduler(
    optimizer: Any,
    *,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.02,
) -> Any:
    """Linear LR warmup from `min_lr_ratio` -> `1.0`, then cosine decay back to `min_lr_ratio`."""
    import torch

    warm = max(0, int(warmup_steps))
    total = max(1, int(total_steps))
    floor = max(1e-4, min(1.0, float(min_lr_ratio)))

    def _lr_lambda(step: int) -> float:
        if warm > 0 and step < warm:
            return floor + (1.0 - floor) * (float(step + 1) / float(warm))
        denom = max(1, total - warm)
        progress = min(1.0, max(0.0, float(step - warm) / float(denom)))
        return floor + 0.5 * (1.0 - floor) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


# --- Quality Promotion Gates ---

def verify_promotion_gates(
    model_id: str,
    metrics: Mapping[str, float],
    gates: Mapping[str, tuple[str, float]],
) -> dict[str, Any]:
    """Fail-closed Gate 4 quality verifier blocking `/latest/` publication if any metric misses its studio bar.

    Each gate entry maps `metric_name -> (op, threshold)` where `op` is `"ge"` (`>=`) or `"le"` (`<=`).
    """
    failures: list[str] = []
    checked: dict[str, dict[str, Any]] = {}
    for name, (op, thresh) in gates.items():
        if op not in ("ge", "le"):
            raise ValueError(f"Unsupported gate comparator '{op}' on {model_id}:{name}")
        val = metrics.get(name)
        if val is None or not math.isfinite(float(val)):
            failures.append(f"{name}=MISSING/NaN (required {op} {thresh})")
            checked[name] = {"value": None, "op": op, "threshold": float(thresh), "passed": False}
            continue
        fval = float(val)
        fthresh = float(thresh)
        ok = (fval >= fthresh) if op == "ge" else (fval <= fthresh)
        checked[name] = {"value": round(fval, 6), "op": op, "threshold": fthresh, "passed": ok}
        if not ok:
            failures.append(f"{name}={fval:.4f} failed {op} {fthresh:.4f}")
    if failures:
        raise RuntimeError(
            f"Gate 4 quality promotion FAILED for '{model_id}' (refusing /latest/ publish): "
            + "; ".join(failures)
        )
    return {"passed": True, "model_id": model_id, "gates": checked}


# --- Wall-Clock Budget & GCP Spot Preemption Watchdog ---

def _is_gcp_spot_preempted(timeout_sec: float = 1.0) -> bool:
    req = urllib.request.Request(
        SPOT_PREEMPT_METADATA_URL,
        headers={"Metadata-Flavor": "Google"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = resp.read().decode("utf-8", errors="ignore").strip().upper()
            return body == "TRUE"
    except Exception:
        return False


class SliceBudget:
    """Graceful Cloud Run wall-clock budget + SIGTERM + 5s GCP Spot preemption metadata watchdog."""

    def __init__(
        self,
        max_wall_sec: int = DEFAULT_MAX_WALL_SEC,
        start_mono: Optional[float] = None,
        *,
        enable_spot_watchdog: bool = False,
        spot_poll_sec: float = 5.0,
    ) -> None:
        self.max_wall_sec = int(max_wall_sec)
        self.start_mono = time.monotonic() if start_mono is None else float(start_mono)
        self._stop_requested = threading.Event()
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None
        self._spot_poll_sec = max(1.0, float(spot_poll_sec))
        self.stop_reason: str = ""
        if enable_spot_watchdog:
            self.start_spot_watchdog()

    def install_signal_handlers(self) -> None:
        def _handle(signum: int, _frame: Any) -> None:
            self.stop_reason = f"signal:{signum}"
            print(f"[retrain] Received signal {signum}; scheduling clean checkpoint flush for exit {EXIT_CODE_RESUME}", flush=True)
            self._stop_requested.set()

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, _handle)
            except (ValueError, OSError) as sig_err:
                print(f"[retrain] Skipping signal handler for {sig} outside main thread: {sig_err}", flush=True)

    def start_spot_watchdog(self) -> None:
        if self._watchdog_thread is not None:
            return

        def _poll() -> None:
            while not self._watchdog_stop.wait(self._spot_poll_sec):
                if _is_gcp_spot_preempted(timeout_sec=1.0):
                    self.stop_reason = "gcp_spot_preempted"
                    print(
                        f"[retrain] GCP Spot preemption detected via metadata server; "
                        f"flushing checkpoint for clean exit {EXIT_CODE_RESUME}!",
                        flush=True,
                    )
                    self._stop_requested.set()
                    return

        self._watchdog_thread = threading.Thread(target=_poll, name="spot-preempt-watchdog", daemon=True)
        self._watchdog_thread.start()

    def stop_watchdog(self) -> None:
        self._watchdog_stop.set()
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=2.0)

    def elapsed(self) -> float:
        return time.monotonic() - self.start_mono

    def should_handoff(self) -> bool:
        if self._stop_requested.is_set():
            return True
        if self.max_wall_sec > 0 and self.elapsed() >= float(self.max_wall_sec):
            self.stop_reason = f"wall_budget:{self.max_wall_sec}s"
            return True
        return False

    def should_stop(self, *, world_size: int = 1, device: Any = None) -> bool:
        """DDP-safe stop check synchronized across all ranks (`dist.all_reduce(MAX)` when `world_size > 1`)."""
        return ddp_should_stop(self, world_size=world_size, device=device)


def _is_file_settled(
    path: Path,
    prev_obs: Optional[tuple[int, float]],
    *,
    now: float,
    min_settle_sec: float,
) -> tuple[bool, Optional[tuple[int, float]]]:
    try:
        st = path.stat()
    except OSError:
        return False, None
    if st.st_size <= 0:
        return False, None
    obs = (int(st.st_size), float(st.st_mtime))
    if min_settle_sec <= 0.0:
        return True, obs
    settled = (prev_obs == obs) and ((now - st.st_mtime) >= min_settle_sec)
    return settled, obs


_ACTIVE_SYNCERS_LOCK = threading.Lock()
_ACTIVE_SYNCERS: dict[Path, "MilestoneSyncer"] = {}


def _notify_active_syncer(directory: Path) -> bool:
    """Wake any running MilestoneSyncer watching `directory` so new checkpoints/evals flush immediately."""
    key = Path(directory).resolve()
    with _ACTIVE_SYNCERS_LOCK:
        syncer = _ACTIVE_SYNCERS.get(key)
    if syncer is not None:
        syncer.trigger_sync()
        return True
    return False


class MilestoneSyncer:
    """15s background daemon syncing `latest_ckpt.pt`, `best_ckpt.pt`, student checkpoints, milestones, and `eval_history.jsonl` to GCS."""

    def __init__(
        self,
        *,
        bucket: Any,
        out_dir: Path,
        gcs_prefix: str,
        interval_sec: Optional[float] = None,
    ) -> None:
        self.bucket = bucket
        self.out_dir = Path(out_dir)
        self.gcs_prefix = gcs_prefix.strip("/")
        self.interval_sec = (
            resolve_sync_interval_sec() if interval_sec is None else max(1.0, float(interval_sec))
        )
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._sync_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._uploaded_obs: dict[str, tuple[int, float]] = {}
        self._pending_obs: dict[str, tuple[int, float]] = {}

    def sync_once(self, *, min_settle_sec: float = 0.0) -> int:
        if self.bucket is None or not self.out_dir.is_dir():
            return 0
        with self._sync_lock:
            synced = 0
            now = time.time()
            ckpt_prefix = f"{self.gcs_prefix}/checkpoints"
            candidates = (
                sorted(self.out_dir.glob("*.pt"))
                + sorted(self.out_dir.glob("*.safetensors"))
                + sorted(self.out_dir.glob("*.onnx"))
                + sorted(self.out_dir.glob("*.npy"))
                + sorted(self.out_dir.glob("eval_history.jsonl"))
            )
            for path in candidates:
                if path.name.endswith(".part"):
                    continue
                settled, cur_obs = _is_file_settled(
                    path,
                    self._pending_obs.get(path.name),
                    now=now,
                    min_settle_sec=min_settle_sec,
                )
                if cur_obs is None:
                    self._pending_obs.pop(path.name, None)
                    continue
                self._pending_obs[path.name] = cur_obs
                if self._uploaded_obs.get(path.name) == cur_obs:
                    continue
                if not settled:
                    continue
                if path.name == "latest_ckpt.pt":
                    blob_name = f"{ckpt_prefix}/resume/latest_ckpt.pt"
                elif path.name == "best_ckpt.pt":
                    blob_name = f"{ckpt_prefix}/best/best_ckpt.pt"
                elif path.name == "student_latest_ckpt.pt":
                    blob_name = f"{ckpt_prefix}/resume/student_latest_ckpt.pt"
                elif path.name == "student_best_ckpt.pt":
                    blob_name = f"{ckpt_prefix}/best/student_best_ckpt.pt"
                elif path.name == "eval_history.jsonl":
                    blob_name = f"{self.gcs_prefix}/eval_history.jsonl"
                else:
                    blob_name = f"{ckpt_prefix}/milestones/{path.name}"
                try:
                    self.bucket.blob(blob_name).upload_from_filename(str(path), timeout=600)
                    self._uploaded_obs[path.name] = cur_obs
                    synced += 1
                    print(f"[retrain-sync] Synced {path.name} -> gs://{self.bucket.name}/{blob_name}", flush=True)
                except Exception as exc:
                    print(f"[retrain-sync] Warning uploading {path.name}: {exc}", flush=True)
            return synced

    def trigger_sync(self) -> None:
        """Request immediate background upload flush (used right after atomic checkpoint save or eval append)."""
        self._wake.set()

    def start(self) -> None:
        if self.bucket is None:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        key = self.out_dir.resolve()
        with _ACTIVE_SYNCERS_LOCK:
            _ACTIVE_SYNCERS[key] = self

        def _loop() -> None:
            while not self._stop.is_set():
                woken = self._wake.wait(self.interval_sec)
                if self._stop.is_set():
                    break
                if woken:
                    self._wake.clear()
                    self.sync_once(min_settle_sec=0.0)
                else:
                    self.sync_once(min_settle_sec=2.0)
            self.sync_once(min_settle_sec=0.0)

        self._thread = threading.Thread(target=_loop, name="retrain-gcs-sync", daemon=True)
        self._thread.start()

    def stop_and_flush(self, timeout: float = 300.0) -> None:
        key = self.out_dir.resolve()
        with _ACTIVE_SYNCERS_LOCK:
            if _ACTIVE_SYNCERS.get(key) is self:
                _ACTIVE_SYNCERS.pop(key, None)
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        else:
            self.sync_once(min_settle_sec=0.0)


def append_eval_history(out_dir: Path, record: dict[str, Any]) -> Path:
    """Append structured JSON evaluation metrics to `eval_history.jsonl` and trigger immediate sync flush."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = out_dir / "eval_history.jsonl"
    payload = {"ts": round(time.time(), 3), **record}
    with hist_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, sort_keys=True) + "\n")
    _notify_active_syncer(out_dir)
    return hist_path


def save_checkpoint_atomic(state: dict[str, Any], path: Path) -> Path:
    """Write a torch checkpoint atomically via `.part` -> `os.replace` and trigger immediate sync flush."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    torch.save(state, str(tmp))
    os.replace(tmp, path)
    _notify_active_syncer(path.parent)
    return path


def load_checkpoint_safe(path: Path) -> Optional[dict[str, Any]]:
    """Load resume checkpoint strictly with `weights_only=True`."""
    if not path.is_file():
        return None
    import torch

    return torch.load(str(path), map_location="cpu", weights_only=True)


def _download_blob_atomic(bucket: Any, blob_name: str, dest: Path, label: str) -> bool:
    if dest.is_file() or bucket is None:
        return False
    blob = bucket.blob(blob_name)
    if not blob.exists():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    blob.download_to_filename(str(tmp))
    os.replace(tmp, dest)
    print(f"[retrain] Restored {label} from gs://{bucket.name}/{blob.name}", flush=True)
    return True


def restore_resume_checkpoint(bucket: Any, gcs_prefix: str, local_ckpt: Path) -> Optional[dict[str, Any]]:
    """Download resume checkpoint plus companion `best_ckpt.pt` and `eval_history.jsonl` from GCS if absent locally."""
    if bucket is not None:
        prefix = gcs_prefix.strip("/")
        out_dir = local_ckpt.parent
        if local_ckpt.name == "student_latest_ckpt.pt":
            _download_blob_atomic(
                bucket,
                f"{prefix}/checkpoints/resume/student_latest_ckpt.pt",
                local_ckpt,
                "student resume checkpoint",
            )
            _download_blob_atomic(
                bucket,
                f"{prefix}/checkpoints/best/student_best_ckpt.pt",
                out_dir / "student_best_ckpt.pt",
                "student best checkpoint",
            )
        else:
            _download_blob_atomic(
                bucket,
                f"{prefix}/checkpoints/resume/latest_ckpt.pt",
                local_ckpt,
                "resume checkpoint",
            )
            _download_blob_atomic(
                bucket,
                f"{prefix}/checkpoints/best/best_ckpt.pt",
                out_dir / "best_ckpt.pt",
                "best checkpoint",
            )
            _download_blob_atomic(
                bucket,
                f"{prefix}/eval_history.jsonl",
                out_dir / "eval_history.jsonl",
                "eval history",
            )
    return load_checkpoint_safe(local_ckpt)


def ddp_restore_resume_checkpoint(
    bucket: Any,
    gcs_prefix: str,
    local_ckpt: Path,
    *,
    is_main: bool,
    world_size: int = 1,
) -> Optional[dict[str, Any]]:
    """DDP-synchronized resume restore: rank 0 downloads -> barrier -> non-main ranks load -> barrier."""
    if int(world_size) <= 1:
        return restore_resume_checkpoint(bucket, gcs_prefix, local_ckpt) if is_main else load_checkpoint_safe(local_ckpt)
    ckpt = restore_resume_checkpoint(bucket, gcs_prefix, local_ckpt) if is_main else None
    ddp_barrier(world_size)
    if not is_main:
        ckpt = load_checkpoint_safe(local_ckpt)
    ddp_barrier(world_size)
    return ckpt


def ddp_save_checkpoint_atomic(
    state: Any,
    path: Path,
    *,
    is_main: bool,
    world_size: int = 1,
) -> Optional[Path]:
    """DDP-synchronized rank-0 atomic checkpoint save with entry/exit `dist.barrier()`."""
    ddp_barrier(world_size)
    saved: Optional[Path] = None
    if is_main:
        payload = state() if callable(state) else state
        saved = save_checkpoint_atomic(payload, path)
    ddp_barrier(world_size)
    return saved


def publish_clean_artifact_bundle(
    *,
    bucket: Any,
    out_dir: Path,
    gcs_prefix: str,
    model_id: str,
    primary_file: Path,
    extra_files: Sequence[Path] = (),
    repo_url: str,
    code_license: str = "MIT",
    training_data_audit: str,
    metrics: Optional[Mapping[str, float]] = None,
    quality_gates: Optional[Mapping[str, tuple[str, float]]] = None,
) -> dict[str, Any]:
    """Verify quality gates (when declared), hash artifacts, and publish to GCS `/latest/`."""
    gate_report: Optional[dict[str, Any]] = None
    if quality_gates is not None:
        gate_report = verify_promotion_gates(model_id, metrics or {}, quality_gates)

    out_dir.mkdir(parents=True, exist_ok=True)
    bucket_name = getattr(bucket, "name", DEFAULT_BUCKET) if bucket is not None else DEFAULT_BUCKET
    latest_prefix = f"{gcs_prefix.strip('/')}/latest"
    all_files = [primary_file, *extra_files]
    file_hashes: dict[str, dict[str, Any]] = {}
    for fpath in all_files:
        if not fpath.is_file():
            raise FileNotFoundError(f"Expected clean-room export missing: {fpath}")
        digest = sha256_file(fpath)
        file_hashes[fpath.name] = {"sha256": digest, "bytes": fpath.stat().st_size}
        if bucket is not None:
            bucket.blob(f"{latest_prefix}/{fpath.name}").upload_from_filename(str(fpath), timeout=600)
            print(f"[retrain] Published gs://{bucket_name}/{latest_prefix}/{fpath.name} sha256={digest}", flush=True)

    primary_sha = file_hashes[primary_file.name]["sha256"]
    manifest_entry = {
        "model_id": model_id,
        "gcs_prefix": f"gs://{bucket_name}/{latest_prefix}/{primary_file.name}",
        "repo_url": repo_url,
        "commit_sha": "rawchunks-gate4-cleanroom",
        "sha256": primary_sha,
        "code_license": code_license,
        "weight_license": "Rawchunks-CleanRoom-Commercial",
        "training_data_audit": training_data_audit,
        "commercial_clean": True,
        "clean_room_retrain_required": False,
    }
    sha_doc: dict[str, Any] = {
        "commercial_clean": True,
        "model_id": model_id,
        "training_data_audit": training_data_audit,
        "files": file_hashes,
        "weights_manifest_entry": manifest_entry,
    }
    if metrics is not None:
        sha_doc["eval_metrics"] = {k: float(v) for k, v in metrics.items()}
    if gate_report is not None:
        sha_doc["quality_gates"] = gate_report
    sha_path = out_dir / "sha256.json"
    sha_path.write_text(json.dumps(sha_doc, indent=2), encoding="utf-8")
    entry_path = out_dir / "weights-manifest-entry.json"
    entry_path.write_text(json.dumps(manifest_entry, indent=2), encoding="utf-8")
    if bucket is not None:
        bucket.blob(f"{latest_prefix}/sha256.json").upload_from_filename(str(sha_path), timeout=120)
        bucket.blob(f"{latest_prefix}/weights-manifest-entry.json").upload_from_filename(str(entry_path), timeout=120)
    return sha_doc


# --- Zero-LGPL Audio Helpers (PSF struct/wave + BSD-3 scipy + MIT miniaudio/dsp) ---

def _parse_wav_header_offsets(fh: io.BufferedReader) -> tuple[int, int, int, int, int, int]:
    """Parse RIFF/WAVE header without loading full data payload -> `(fmt_tag, ch, sr, bits, data_offset, data_size)`."""
    head = fh.read(12)
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        raise ValueError("Not a RIFF/WAVE audio file")
    fmt_tag = channels = sample_rate = bits = 0
    data_offset = data_size = -1
    while True:
        chdr = fh.read(8)
        if len(chdr) < 8:
            break
        cid = chdr[:4]
        csize = struct.unpack_from("<I", chdr, 4)[0]
        if cid == b"fmt " and csize >= 16:
            fbuf = fh.read(csize)
            fmt_tag, channels, sample_rate, _br, _ba, bits = struct.unpack_from("<HHIIHH", fbuf, 0)
            if fmt_tag == 0xFFFE and len(fbuf) >= 40:
                fmt_tag = struct.unpack_from("<H", fbuf, 24)[0]
            if csize & 1:
                fh.seek(1, os.SEEK_CUR)
        elif cid == b"data":
            data_offset = fh.tell()
            data_size = csize
            break
        else:
            fh.seek(csize + (csize & 1), os.SEEK_CUR)
    if data_offset < 0 or channels <= 0 or sample_rate <= 0 or bits <= 0:
        raise ValueError("Incomplete RIFF/WAVE header")
    return fmt_tag, channels, sample_rate, bits, data_offset, data_size


def _decode_wav_pcm(payload: bytes, fmt_tag: int, ch: int, bits: int) -> np.ndarray:
    bpf = ch * (bits // 8)
    usable = (len(payload) // bpf) * bpf
    data = payload[:usable]
    if fmt_tag == 3 and bits == 32:
        arr = np.frombuffer(data, dtype="<f4").astype(np.float32, copy=True)
    elif fmt_tag == 1 and bits == 16:
        arr = np.frombuffer(data, dtype="<i2").astype(np.float32) * (1.0 / 32768.0)
    elif fmt_tag == 1 and bits == 24:
        u8 = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3)
        pad = np.zeros((u8.shape[0], 4), dtype=np.uint8)
        pad[:, 1:4] = u8
        arr = pad.view("<i4").reshape(-1).astype(np.float32) * (1.0 / 2147483648.0)
    elif fmt_tag == 1 and bits == 32:
        arr = np.frombuffer(data, dtype="<i4").astype(np.float32) * (1.0 / 2147483648.0)
    else:
        raise ValueError(f"Unsupported WAV encoding: tag={fmt_tag}, bits={bits}")
    return arr.reshape(-1, ch)


def read_audio_info(source: Union[str, Path]) -> tuple[int, int, int]:
    """Read `(num_frames, sample_rate, nchannels)` in O(1) without decoding audio payload (zero-LGPL WAV/FLAC)."""
    path = Path(source)
    with path.open("rb") as fh:
        head = fh.read(12)
        if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
            fh.seek(0)
            _fmt_tag, ch, sr, bits, _data_off, data_size = _parse_wav_header_offsets(fh)
            bpf = ch * (bits // 8)
            return data_size // bpf, sr, ch
    try:
        import miniaudio

        info = miniaudio.get_file_info(str(path))
        return int(info.num_frames), int(info.sample_rate), int(info.nchannels)
    except ImportError:
        full, sr = read_audio(path, always_2d=True)
        return int(full.shape[0]), int(sr), int(full.shape[1])


def read_audio_crop(
    source: Union[str, Path],
    *,
    start_frame: int = 0,
    num_frames: Optional[int] = None,
    start_sec: Optional[float] = None,
    duration_sec: Optional[float] = None,
    always_2d: bool = True,
) -> tuple[np.ndarray, int]:
    """Fast O(1) byte-range WAV + MIT miniaudio FLAC seek-read cropper (avoids decoding full 4-min files)."""
    path = Path(source)
    with path.open("rb") as fh:
        head = fh.read(12)
        if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
            fh.seek(0)
            fmt_tag, ch, sr, bits, data_off, data_size = _parse_wav_header_offsets(fh)
            bpf = ch * (bits // 8)
            total_frames = data_size // bpf
            s0_raw = int(round(float(start_sec) * sr)) if start_sec is not None else int(start_frame)
            s0 = max(0, min(s0_raw, total_frames))
            if duration_sec is not None:
                want = max(0, min(int(round(float(duration_sec) * sr)), total_frames - s0))
            elif num_frames is not None:
                want = max(0, min(int(num_frames), total_frames - s0))
            else:
                want = total_frames - s0
            fh.seek(data_off + s0 * bpf)
            payload = fh.read(want * bpf)
            arr = _decode_wav_pcm(payload, fmt_tag, ch, bits)
            if ch == 1 and not always_2d:
                return np.ascontiguousarray(arr[:, 0], dtype=np.float32), sr
            return np.ascontiguousarray(arr, dtype=np.float32), sr

    try:
        import miniaudio

        info = miniaudio.get_file_info(str(path))
        sr = int(info.sample_rate)
        ch = int(info.nchannels)
        total_frames = int(info.num_frames)
        s0_raw = int(round(float(start_sec) * sr)) if start_sec is not None else int(start_frame)
        if total_frames > 0:
            s0 = max(0, min(s0_raw, total_frames))
            if duration_sec is not None:
                want_opt: Optional[int] = max(0, min(int(round(float(duration_sec) * sr)), total_frames - s0))
            elif num_frames is not None:
                want_opt = max(0, min(int(num_frames), total_frames - s0))
            else:
                want_opt = total_frames - s0
        else:
            s0 = max(0, s0_raw)
            if duration_sec is not None:
                want_opt = max(0, int(round(float(duration_sec) * sr)))
            elif num_frames is not None:
                want_opt = max(0, int(num_frames))
            else:
                want_opt = None

        if want_opt == 0:
            arr = np.zeros((0, ch), dtype=np.float32)
        else:
            chunk_sz = 65536 if want_opt is None else max(1, min(want_opt, 65536))
            gen = miniaudio.stream_file(
                str(path),
                output_format=miniaudio.SampleFormat.FLOAT32,
                nchannels=ch,
                sample_rate=sr,
                frames_to_read=chunk_sz,
                seek_frame=s0,
            )
            try:
                parts: list[np.ndarray] = []
                rem = want_opt
                for chunk in gen:
                    c = np.frombuffer(chunk, dtype=np.float32).reshape(-1, ch)
                    if c.shape[0] == 0:
                        break
                    if rem is None:
                        parts.append(c.copy())
                    else:
                        take = min(rem, c.shape[0])
                        parts.append(c[:take].copy())
                        rem -= take
                        if rem <= 0:
                            break
                arr = np.concatenate(parts, axis=0) if parts else np.zeros((0, ch), dtype=np.float32)
            finally:
                gen.close()
        if ch == 1 and not always_2d:
            return np.ascontiguousarray(arr[:, 0], dtype=np.float32), sr
        return np.ascontiguousarray(arr, dtype=np.float32), sr
    except ImportError:
        full, sr = read_audio(path, always_2d=True)
        s0_raw = int(round(float(start_sec) * sr)) if start_sec is not None else int(start_frame)
        s0 = max(0, min(s0_raw, full.shape[0]))
        if duration_sec is not None:
            n_want = max(0, int(round(float(duration_sec) * sr)))
            sl = full[s0 : s0 + n_want]
        elif num_frames is not None:
            sl = full[s0 : s0 + max(0, int(num_frames))]
        else:
            sl = full[s0:]
        if sl.shape[1] == 1 and not always_2d:
            return np.ascontiguousarray(sl[:, 0], dtype=np.float32), sr
        return np.ascontiguousarray(sl, dtype=np.float32), sr


def read_audio(source: Union[str, Path, bytes], *, always_2d: bool = True) -> tuple[np.ndarray, int]:
    """Decode WAV natively (zero libsndfile/ffmpeg) or FLAC via MIT miniaudio -> ([T, C] float32, sr)."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
            with io.BytesIO(raw) as bio:
                fmt_tag, ch, sr, bits, data_off, data_size = _parse_wav_header_offsets(bio)  # type: ignore[arg-type]
                arr = _decode_wav_pcm(raw[data_off : data_off + data_size], fmt_tag, ch, bits)
            if ch == 1 and not always_2d:
                return np.ascontiguousarray(arr[:, 0], dtype=np.float32), sr
            return np.ascontiguousarray(arr, dtype=np.float32), sr
        import miniaudio

        dec = miniaudio.decode(raw, output_format=miniaudio.SampleFormat.FLOAT32)
        arr = np.frombuffer(dec.samples, dtype=np.float32).reshape(-1, int(dec.nchannels))
        if not always_2d and arr.shape[1] == 1:
            return np.ascontiguousarray(arr[:, 0], dtype=np.float32), int(dec.sample_rate)
        return np.ascontiguousarray(arr, dtype=np.float32), int(dec.sample_rate)

    path = Path(source)
    with path.open("rb") as fh:
        head = fh.read(12)
        if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
            fh.seek(0)
            fmt_tag, ch, sr, bits, data_off, data_size = _parse_wav_header_offsets(fh)
            fh.seek(data_off)
            arr = _decode_wav_pcm(fh.read(data_size), fmt_tag, ch, bits)
            if ch == 1 and not always_2d:
                return np.ascontiguousarray(arr[:, 0], dtype=np.float32), sr
            return np.ascontiguousarray(arr, dtype=np.float32), sr
    try:
        import miniaudio

        dec = miniaudio.decode_file(str(path), output_format=miniaudio.SampleFormat.FLOAT32)
        arr = np.frombuffer(dec.samples, dtype=np.float32).reshape(-1, int(dec.nchannels))
        if not always_2d and arr.shape[1] == 1:
            return np.ascontiguousarray(arr[:, 0], dtype=np.float32), int(dec.sample_rate)
        return np.ascontiguousarray(arr, dtype=np.float32), int(dec.sample_rate)
    except ImportError:
        import torchaudio

        wav, sr = torchaudio.load(str(path))
        arr = wav.float().cpu().numpy().T
        if not always_2d and arr.shape[1] == 1:
            arr = arr[:, 0]
        return np.ascontiguousarray(arr, dtype=np.float32), int(sr)


@lru_cache(maxsize=64)
def _get_polyphase_fir(max_rate: int) -> np.ndarray:
    from scipy.signal import firwin

    half_len = 64 * int(max_rate)
    return firwin(2 * half_len + 1, 0.95 / float(max_rate), window=("kaiser", 12.0))


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int, *, axis: int = -1) -> np.ndarray:
    """Zero-LGPL HQ polyphase FIR resampling (64-tap/phase Kaiser beta=12.0, <-110 dB stopband)."""
    src_i, dst_i = int(src_sr), int(dst_sr)
    arr = np.ascontiguousarray(audio, dtype=np.float32)
    if src_i == dst_i or arr.size == 0:
        return arr
    from scipy.signal import resample_poly

    g = math.gcd(src_i, dst_i)
    up, down = dst_i // g, src_i // g
    max_rate = max(up, down)
    if max_rate <= 256:
        fir = _get_polyphase_fir(max_rate)
        out = resample_poly(arr, up, down, axis=axis, window=fir)
    else:
        out = resample_poly(arr, up, down, axis=axis, window=("kaiser", 12.0))
    return np.ascontiguousarray(out, dtype=np.float32)
