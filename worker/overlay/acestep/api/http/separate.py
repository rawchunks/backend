"""Durable queued Demucs and BS-RoFormer separation through the shared GPU executor."""
from __future__ import annotations

import asyncio
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
import contextlib
import contextvars
from fractions import Fraction
import hashlib
import inspect
import json
import math
from numbers import Real
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from threading import RLock
import time
from typing import Any, Callable, Iterator, Literal, Optional
import urllib.error
import urllib.parse

try:
    import demucs.api  # type: ignore[import-not-found]
except ImportError:
    demucs = None  # type: ignore[assignment]
from fastapi import Depends, Header, HTTPException, Request
try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]
from pydantic import BaseModel, Field
import torch

from acestep.api.gpu import is_shared_gpu_busy, run_gpu
from acestep.api.http.cancel import (
    JobCancelledError,
    cancel_context,
    check_active_job_cancelled,
    clear_cancelled,
    is_cancelled,
)
from acestep.api.jobs.durable import QueueFull
from acestep.api.media import (
    audio_cache_enabled,
    cache_audio_files,
    fetch_cached_url,
    parse_audio_query_path,
    restore_cached_audio,
)
from acestep.api.net import DownloadError, MAX_AUDIO_BYTES, public_url
from acestep.api.worker_runtime import run_job_http_wait

_DEMUCS_LOCK = RLock()
_ROFORMER_LOCK = RLock()
_MSST_LOCKS_GUARD = RLock()
_MSST_LOCKS: dict[str, RLock] = {}
_SEP_STREAMS: dict[str, Any] = {}
_WIPS_CLIENT_LOCK = RLock()
_demucs_separator = None
_roformer_separator = None
_roformer_model_key = None
_msst_models: dict[str, Any] = {}
_wips_client: Any = None
_wips_client_uri: str = ""
_ISOLATE_404_RETRY_DELAYS = (0.4, 0.8, 1.6)


def _msst_lock(mode: str) -> RLock:
    """Return a dedicated per-mode lock so 6stem, drum_kit, dereverb, and debleed run concurrently."""
    lock = _MSST_LOCKS.get(mode)
    if lock is not None:
        return lock
    with _MSST_LOCKS_GUARD:
        lock = _MSST_LOCKS.get(mode)
        if lock is None:
            lock = RLock()
            _MSST_LOCKS[mode] = lock
        return lock


def _get_sep_stream(engine: str = "roformer") -> Any:
    """Return a dedicated lock-guarded non-blocking CUDA stream per separator engine/mode."""
    if not (
        torch.cuda.is_available()
        and hasattr(torch.cuda, "Stream")
        and hasattr(torch.cuda, "stream")
    ):
        return None
    key = str(engine or "roformer").strip() or "roformer"
    stream = _SEP_STREAMS.get(key)
    if stream is None:
        with _MSST_LOCKS_GUARD:
            stream = _SEP_STREAMS.get(key)
            if stream is None:
                stream = torch.cuda.Stream()
                _SEP_STREAMS[key] = stream
    return stream


def _wait_current_stream(stream: Any) -> None:
    """Order *stream* strictly after the caller's current CUDA stream (zero cross-stream read races)."""
    if (
        stream is not None
        and hasattr(stream, "wait_stream")
        and hasattr(torch.cuda, "current_stream")
    ):
        stream.wait_stream(torch.cuda.current_stream())


def _is_offline_mode() -> bool:
    return os.getenv("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")


@contextlib.contextmanager
def _cancellable_lock(lock: RLock, poll_sec: float = 0.05) -> Iterator[None]:
    """Acquire *lock* while polling active job cancellation every ``poll_sec`` (<1s abort)."""
    check_active_job_cancelled()
    while not lock.acquire(timeout=poll_sec):
        check_active_job_cancelled()
    try:
        check_active_job_cancelled()
        yield
    finally:
        lock.release()

_HTDEMUCS_CHECKPOINT_NAME = "955717e8-8726e21a.th"
_HTDEMUCS_SAFETENSORS_NAME = "955717e8.safetensors"
_HTDEMUCS_CHECKPOINT_SHA256 = "d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd"
_HTDEMUCS_ALLOWED_KLASS = "demucs.htdemucs.HTDemucs"
_HTDEMUCS_MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024


def _sha256_file(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of *path* in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _is_safetensors_file(path: Path) -> bool:
    """Return True when *path* has a valid safetensors binary header and JSON structure."""
    try:
        size = path.stat().st_size
        if size <= 8:
            return False
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                return False
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > size - 8 or header_len > _HTDEMUCS_MAX_SAFETENSORS_HEADER_BYTES:
                return False
            header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            return False
        header = json.loads(header_bytes.decode("utf-8"))
        return isinstance(header, dict) and (
            isinstance(header.get("__metadata__"), dict)
            or any(
                isinstance(entry, dict) and "dtype" in entry and "shape" in entry and "data_offsets" in entry
                for entry in header.values()
            )
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, struct.error) as exc:
        print(f"[Separate] Warning: ignoring unreadable HTDemucs safetensors candidate {path}: {exc}", file=sys.stderr)
        return False


def _decode_htdemucs_json(value: Any) -> Any:
    """Recursively decode typed JSON values from HTDemucs safetensors __metadata__."""
    if isinstance(value, dict):
        if "_type" in value:
            kind = value["_type"]
            if kind == "fraction":
                numerator = value.get("numerator")
                denominator = value.get("denominator")
                if (
                    isinstance(numerator, int)
                    and not isinstance(numerator, bool)
                    and isinstance(denominator, int)
                    and not isinstance(denominator, bool)
                    and denominator != 0
                ):
                    return Fraction(numerator, denominator)
                raise ValueError(f"Invalid HTDemucs fraction metadata: {value!r}")
            raise ValueError(f"Unsupported HTDemucs metadata _type: {kind!r}")
        return {key: _decode_htdemucs_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_htdemucs_json(item) for item in value]
    return value


def _load_htdemucs_safetensors(path: Path) -> Any:
    """Load HTDemucs weights directly from a verified .safetensors file (zero pickle / zero torch.load)."""
    expected_sha = _HTDEMUCS_CHECKPOINT_SHA256.strip().lower()
    actual_sha = _sha256_file(path)
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"HTDemucs safetensors checksum mismatch for {path}: expected {expected_sha}, got {actual_sha}"
        )

    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as fh:
        metadata = fh.metadata() or {}
        klass_name = metadata.get("klass")
        if klass_name != _HTDEMUCS_ALLOWED_KLASS:
            raise ValueError(
                f"Disallowed HTDemucs safetensors klass {klass_name!r} "
                f"(expected {_HTDEMUCS_ALLOWED_KLASS!r})"
            )
        if "structure" in metadata:
            raise ValueError("Unsupported quantized HTDemucs safetensors structure metadata")
        raw_args = metadata.get("args")
        raw_kwargs = metadata.get("kwargs")
        if not isinstance(raw_args, str) or not isinstance(raw_kwargs, str):
            raise ValueError("HTDemucs safetensors metadata missing required JSON 'args'/'kwargs'")
        args = _decode_htdemucs_json(json.loads(raw_args))
        kwargs = _decode_htdemucs_json(json.loads(raw_kwargs))
        if not isinstance(args, list) or not isinstance(kwargs, dict):
            raise ValueError("HTDemucs safetensors metadata 'args' must be a list and 'kwargs' an object")
        state_dict = {key: fh.get_tensor(key) for key in fh.keys()}

    from demucs.apply import BagOfModels  # type: ignore[import-not-found]
    from demucs.htdemucs import HTDemucs  # type: ignore[import-not-found]

    model = HTDemucs(*args, **kwargs)
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    bag = BagOfModels([model])
    bag.eval()
    return bag


def _build_demucs_separator(demucs_api: Any, bag: Any, device: str) -> Any:
    """Attach a pre-loaded BagOfModels to demucs.api.Separator without calling _load_model/torch.load."""
    separator_cls = getattr(demucs_api, "Separator", None)
    if (
        isinstance(separator_cls, type)
        and callable(getattr(separator_cls, "_load_model", None))
        and callable(getattr(separator_cls, "update_parameter", None))
    ):
        class _Separator(separator_cls):
            def _load_model(self) -> None:
                self._model = bag
                self._audio_channels = int(getattr(bag, "audio_channels", 2))
                self._samplerate = int(getattr(bag, "samplerate", 44_100))

        return _Separator(model="htdemucs", device=device, shifts=0, overlap=0.1)

    raise RuntimeError("demucs.api.Separator class is unavailable for safetensors attachment")


def _stage_torch_hub_htdemucs(ckpt: Path) -> tuple[str, Path]:
    """Link or copy a locally staged non-safetensors .th HTDemucs checkpoint into torch.hub checkpoints dir."""
    if _is_safetensors_file(ckpt):
        raise ValueError(f"Refusing to stage safetensors checkpoint {ckpt} as torch.hub .th pickle")
    hub = getattr(torch, "hub", None)
    get_dir = getattr(hub, "get_dir", None) if hub is not None else None
    if callable(get_dir):
        hub_root = Path(get_dir())
    else:
        torch_home = os.getenv("TORCH_HOME", "").strip()
        hub_root = (Path(torch_home) / "hub") if torch_home else (Path.home() / ".cache" / "torch" / "hub")
    hub_ckpts = hub_root / "checkpoints"
    hub_ckpts.mkdir(parents=True, exist_ok=True)
    target = hub_ckpts / _HTDEMUCS_CHECKPOINT_NAME
    if (
        target.resolve(strict=False) == ckpt.resolve(strict=False)
        and target.is_file()
        and target.stat().st_size > 0
        and not _is_safetensors_file(target)
    ):
        return "torch_hub", target
    if target.exists() or target.is_symlink():
        try:
            if target.is_file() and target.stat().st_size > 0 and not _is_safetensors_file(target):
                return "torch_hub", target
        except OSError as stat_exc:
            print(f"[Separate] Warning: replacing unreadable HTDemucs cache entry {target}: {stat_exc}", file=sys.stderr)
        target.unlink(missing_ok=True)
    try:
        os.symlink(ckpt, target)
    except OSError as link_exc:
        print(f"[Separate] Warning: symlink unavailable for {target}, copying instead: {link_exc}", file=sys.stderr)
        shutil.copy2(ckpt, target)
    return "torch_hub", target


def _resolve_htdemucs_cache():
    """Locate GCS-staged HTDemucs weights locally, loading .safetensors directly without pickle/symlinks."""
    safetensors_candidates: list[Path] = []
    snapshot_roots: list[Path] = []
    candidates: list[Path] = []
    explicit = os.getenv("ACESTEP_DEMUCS_DIR", "").strip()
    if explicit:
        exp_path = Path(explicit)
        if exp_path.is_file():
            safetensors_candidates.append(exp_path)
        else:
            safetensors_candidates.append(exp_path / _HTDEMUCS_SAFETENSORS_NAME)
            safetensors_candidates.append(exp_path / _HTDEMUCS_CHECKPOINT_SHA256)
            candidates.append(exp_path)
    base_roots: list[Path] = []
    for env_key in ("ACESTEP_CHECKPOINTS_DIR", "CHECKPOINTS_DIR", "HF_HOME", "TORCH_HOME"):
        root = os.getenv(env_key, "").strip()
        if root:
            base_roots.append(Path(root))
    base_roots.append(Path("/tmp/checkpoints"))
    for base in base_roots:
        safetensors_candidates.append(base / "hub" / "models--adefossez--HTDemucs" / "blobs" / _HTDEMUCS_CHECKPOINT_SHA256)
        safetensors_candidates.append(base / "models--adefossez--HTDemucs" / "blobs" / _HTDEMUCS_CHECKPOINT_SHA256)
        safetensors_candidates.append(base / "demucs" / _HTDEMUCS_SAFETENSORS_NAME)
        safetensors_candidates.append(base / "demucs" / _HTDEMUCS_CHECKPOINT_SHA256)
        snapshot_roots.append(base / "hub" / "models--adefossez--HTDemucs" / "snapshots")
        snapshot_roots.append(base / "models--adefossez--HTDemucs" / "snapshots")
        candidates.append(base / "demucs")
        candidates.append(base / "torch_hub" / "checkpoints")
        candidates.append(base / "hub" / "checkpoints")
        candidates.append(base / "checkpoints")

    hub = getattr(torch, "hub", None)
    get_dir = getattr(hub, "get_dir", None) if hub is not None else None
    if callable(get_dir):
        candidates.append(Path(get_dir()) / "checkpoints")

    seen_st: set[str] = set()
    for st_path in safetensors_candidates:
        key = str(st_path)
        if key in seen_st:
            continue
        seen_st.add(key)
        if st_path.is_file() and st_path.stat().st_size > 0 and _is_safetensors_file(st_path):
            return "safetensors", st_path

    seen_snaps: set[str] = set()
    for snap_root in snapshot_roots:
        key = str(snap_root)
        if key in seen_snaps or not snap_root.is_dir():
            continue
        seen_snaps.add(key)
        for snap_st in sorted(snap_root.glob(f"*/{_HTDEMUCS_SAFETENSORS_NAME}")):
            if snap_st.is_file() and snap_st.stat().st_size > 0 and _is_safetensors_file(snap_st):
                return "safetensors", snap_st

    seen: set[str] = set()
    for directory in candidates:
        key = str(directory)
        if key in seen or not directory.is_dir():
            continue
        seen.add(key)
        if (directory / "htdemucs.yaml").is_file() and any(directory.glob("*.th")):
            return "repo", directory
        ckpt = directory / _HTDEMUCS_CHECKPOINT_NAME
        if ckpt.is_file() and ckpt.stat().st_size > 0:
            if _is_safetensors_file(ckpt):
                return "safetensors", ckpt
            return _stage_torch_hub_htdemucs(ckpt)

    return None, None


def _is_device_like(val: Any) -> bool:
    if isinstance(val, str):
        return bool(val.strip())
    device_cls = getattr(torch, "device", None)
    if isinstance(device_cls, type) and isinstance(val, device_cls):
        return True
    dev_type = getattr(val, "type", None)
    return isinstance(dev_type, str) and bool(dev_type.strip())


def _to_torch_device(raw: Any) -> Any:
    device_cls = getattr(torch, "device", None)
    if isinstance(device_cls, type):
        return raw if isinstance(raw, device_cls) else device_cls(raw)
    if _is_device_like(raw) and not isinstance(raw, str):
        return raw
    if callable(device_cls):
        return device_cls(str(raw))
    return str(raw)


def _devices_match(actual: Any, target: Any) -> bool:
    if not _is_device_like(actual) or not _is_device_like(target):
        return False
    actual_type = getattr(actual, "type", str(actual))
    target_type = getattr(target, "type", str(target))
    if actual_type != target_type:
        return False
    target_index = getattr(target, "index", None)
    actual_index = getattr(actual, "index", None)
    return target_index is None or actual_index == target_index


def _first_module_device(module: Any) -> Any:
    if module is None:
        return None
    sub_models = getattr(module, "models", None)
    if isinstance(sub_models, _demucs_submodel_types()) and len(sub_models) > 0:
        first_sub_dev = _first_module_device(sub_models[0])
        if first_sub_dev is not None:
            return first_sub_dev
    params_fn = getattr(module, "parameters", None)
    if callable(params_fn):
        params = params_fn()
        if isinstance(params, Iterable):
            first_param = next(iter(params), None)
            param_dev = getattr(first_param, "device", None) if first_param is not None else None
            if _is_device_like(param_dev):
                return param_dev
    buffers_fn = getattr(module, "buffers", None)
    if callable(buffers_fn):
        buffers = buffers_fn()
        if isinstance(buffers, Iterable):
            first_buf = next(iter(buffers), None)
            buf_dev = getattr(first_buf, "device", None) if first_buf is not None else None
            if _is_device_like(buf_dev):
                return buf_dev
    return None


def _resolve_demucs_target_device(separator: Any, wav: Any = None) -> Any:
    sep_dev = getattr(separator, "_device", None)
    if _is_device_like(sep_dev):
        return _to_torch_device(sep_dev)
    if torch.cuda.is_available():
        return _to_torch_device("cuda")
    wav_dev = getattr(wav, "device", None) if wav is not None else None
    if _is_device_like(wav_dev):
        return _to_torch_device(wav_dev)
    return _to_torch_device("cpu")


def _pin_demucs_model_to_device(raw_model: Any, target_device: Any) -> Any:
    """Ensure BagOfModels and every inner HTDemucs sub-model stay pinned on *target_device*."""
    if raw_model is None:
        return target_device
    if hasattr(raw_model, "to"):
        cur_dev = _first_module_device(raw_model)
        if cur_dev is None or not _devices_match(cur_dev, target_device):
            raw_model.to(target_device)
    if hasattr(raw_model, "eval"):
        raw_model.eval()
    raw_sub_models = getattr(raw_model, "models", None)
    if isinstance(raw_sub_models, _demucs_submodel_types()):
        for sub_model in raw_sub_models:
            if hasattr(sub_model, "to"):
                sub_dev = _first_module_device(sub_model)
                if sub_dev is None or not _devices_match(sub_dev, target_device):
                    sub_model.to(target_device)
            if hasattr(sub_model, "eval"):
                sub_model.eval()
    return _first_module_device(raw_model) or target_device


def _require_demucs_api() -> Any:
    global demucs
    if demucs is None:
        import demucs.api as _demucs_api  # type: ignore[import-not-found]

        demucs = sys.modules["demucs"]
        return _demucs_api
    return demucs.api


def get_separator():
    global _demucs_separator
    with _DEMUCS_LOCK:
        if _demucs_separator is None:
            demucs_api = _require_demucs_api()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            cache_kind, cache_path = _resolve_htdemucs_cache()
            if cache_kind == "safetensors" and cache_path is not None:
                bag = _load_htdemucs_safetensors(cache_path)
                sep = _build_demucs_separator(demucs_api, bag, device)
            elif cache_kind == "repo" and cache_path is not None:
                sep = demucs_api.Separator(model="htdemucs", repo=cache_path, device=device)
            elif cache_kind is None and _is_offline_mode():
                raise FileNotFoundError(
                    "Offline HTDemucs checkpoint not staged locally; refusing external download."
                )
            else:
                sep = demucs_api.Separator(model="htdemucs", device=device)
            if hasattr(sep, "update_parameter"):
                sep.update_parameter(shifts=0, overlap=0.1)
            raw_model = getattr(sep, "_model", None)
            target_device = _resolve_demucs_target_device(sep)
            actual_device = _pin_demucs_model_to_device(raw_model, target_device)
            source_label = cache_kind or "download"
            sep._htdemucs_source = source_label
            _demucs_separator = sep
            print(
                f"[Separate] HTDemucs separator loaded (source={source_label}, "
                f"target={target_device}, model_device={actual_device})",
                flush=True,
            )
        return _demucs_separator


def warmup_demucs_separator(separator: Any) -> None:
    """Warm up HTDemucs batched CUDA kernels and GPU 44.1->48 kHz resampler while preserving CUDA residency."""
    if separator is None or not torch.cuda.is_available():
        return
    try:
        sr = int(getattr(separator, "samplerate", 44_100) or 44_100)
        target_device = _resolve_demucs_target_device(separator)
        raw_model = getattr(separator, "_model", None)
        _pin_demucs_model_to_device(raw_model, target_device)
        dummy = torch.zeros((2, sr), device=target_device, dtype=torch.float32)
        use_amp = (
            getattr(target_device, "type", str(target_device)) == "cuda"
            and hasattr(torch, "amp")
            and hasattr(torch.amp, "autocast")
        )
        amp_dtype = (
            torch.bfloat16
            if (use_amp and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()
        with torch.inference_mode(), amp_ctx:
            sep: Any = None
            if _has_direct_demucs_model(separator):
                sep = _separate_demucs_gpu_batched(separator, dummy, sr)
            elif hasattr(separator, "separate_tensor"):
                _, sep = separator.separate_tensor(dummy, sr)
                _pin_demucs_model_to_device(raw_model, target_device)
            first = next(iter(sep.values()), None) if isinstance(sep, dict) else None
            if first is not None and sr != 48_000 and hasattr(first, "detach"):
                import torchaudio

                _ = torchaudio.functional.resample(first.detach().float(), sr, 48_000)
        torch.cuda.synchronize()
        actual_device = _first_module_device(raw_model)
        source_label = getattr(separator, "_htdemucs_source", "unknown")
        print(
            f"[Separate] HTDemucs GPU warmup verified (source={source_label}, "
            f"target={target_device}, model_device={actual_device})",
            flush=True,
        )
    except Exception as exc:
        print(f"[Separate] Warning: HTDemucs GPU warmup skipped: {exc}", file=sys.stderr)


def _candidate_roformer_dirs() -> list[Path]:
    candidates: list[Path] = []
    explicit = os.getenv("ACESTEP_ROFORMER_DIR", "").strip()
    if explicit:
        candidates.append(Path(explicit))
    for env_key in ("ACESTEP_CHECKPOINTS_DIR", "CHECKPOINTS_DIR", "HF_HOME"):
        root = os.getenv(env_key, "").strip()
        if root:
            candidates.append(Path(root) / "roformer")
    candidates.append(Path("/tmp/checkpoints/roformer"))
    candidates.append(Path("/checkpoints/roformer"))
    deduped: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        key = str(path)
        if key not in seen:
            seen.add(key)
            deduped.append(path)
    return deduped


def _default_roformer_dir() -> Path:
    explicit = os.getenv("ACESTEP_ROFORMER_DIR", "").strip()
    if explicit:
        return Path(explicit)
    for env_key in ("ACESTEP_CHECKPOINTS_DIR", "CHECKPOINTS_DIR", "HF_HOME"):
        root = os.getenv(env_key, "").strip()
        if root:
            return Path(root) / "roformer"
    return Path("/checkpoints/roformer")


def _resolve_roformer_dir(model_dir: Optional[Path], model_file: str) -> Path:
    if model_dir is not None:
        return Path(model_dir)
    for candidate in _candidate_roformer_dirs():
        ckpt = candidate / model_file
        if ckpt.is_file() and ckpt.stat().st_size > 0:
            return candidate
    return _default_roformer_dir()


def _ensure_offline_roformer_metadata(resolved_dir: Path, model_file: str) -> None:
    """Ensure local download_checks.json exists when weights + config are staged offline."""
    checks_path = resolved_dir / "download_checks.json"
    if checks_path.is_file() and checks_path.stat().st_size > 0:
        return
    yaml_name = Path(model_file).with_suffix(".yaml").name
    if not (resolved_dir / yaml_name).is_file():
        return
    payload = {
        "vr_download_list": {},
        "mdx_download_list": {},
        "demucs_download_list": {},
        "mdx23c_download_list": {},
        "roformer_download_list": {
            f"Roformer Model: {Path(model_file).stem}": {
                model_file: yaml_name,
            }
        },
    }
    checks_path.write_text(json.dumps(payload), encoding="utf-8")


def get_roformer_separator(
    model_dir: Optional[Path] = None,
    model_file: Optional[str] = None,
    work_dir: Optional[Path] = None,
    single_stem: Optional[str] = None,
):
    """Return a GPU-resident BS-RoFormer separator singleton, loading weights only once per process."""
    global _roformer_separator, _roformer_model_key
    from audio_separator.separator import Separator

    resolved_file = str(model_file or os.getenv("ACESTEP_ROFORMER_MODEL", "model_bs_roformer_ep_317_sdr_12.9755.ckpt"))
    resolved_dir = _resolve_roformer_dir(model_dir, resolved_file)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    resolved_work_dir = Path(work_dir) if work_dir is not None else Path(os.getenv("ACESTEP_TMPDIR", "/tmp"))
    offline = _is_offline_mode()
    if offline:
        local_ckpt = resolved_dir / resolved_file
        if not local_ckpt.is_file() or local_ckpt.stat().st_size <= 0:
            raise FileNotFoundError(
                f"Offline separator checkpoint '{resolved_file}' is not staged in {resolved_dir}"
            )
        _ensure_offline_roformer_metadata(resolved_dir, resolved_file)
    key = (str(resolved_dir.resolve()), resolved_file)
    with _ROFORMER_LOCK:
        if _roformer_separator is None or _roformer_model_key != key:
            cuda = bool(torch.cuda.is_available())
            bf16_supported = (
                cuda
                and hasattr(torch.cuda, "is_bf16_supported")
                and bool(torch.cuda.is_bf16_supported())
            )
            raw_fp16 = os.getenv("ACESTEP_ROFORMER_FP16")
            if raw_fp16 is not None:
                use_native_fp16 = cuda and raw_fp16.strip().lower() in ("1", "true", "yes")
            else:
                # On BF16-capable GPUs (Blackwell RTX PRO 6000), prefer BF16 autocast over native FP16
                # so STFT/LayerNorm stay numerically exact in FP32 while Tensor Cores run native BF16.
                use_native_fp16 = cuda and not bf16_supported
            roformer_batch_size = max(
                1,
                int(os.getenv("ACESTEP_ROFORMER_BATCH_SIZE", "16" if cuda else "4")),
            )
            roformer_overlap = max(
                1,
                int(os.getenv("ACESTEP_ROFORMER_OVERLAP", "2")),
            )
            mdxc_params = {
                "segment_size": 256,
                "override_model_segment_size": False,
                "batch_size": roformer_batch_size,
                "overlap": roformer_overlap,
                "pitch_shift": 0,
            }
            try:
                sig_param = inspect.signature(Separator.__init__).parameters.get("mdxc_params")
                if sig_param is not None and isinstance(sig_param.default, dict):
                    mdxc_params = {
                        **sig_param.default,
                        "batch_size": roformer_batch_size,
                        "overlap": roformer_overlap,
                    }
            except (TypeError, ValueError) as exc:
                print(f"[Separate] Warning: could not inspect Separator mdxc_params defaults: {exc}", file=sys.stderr)
            sep_kwargs = {
                "model_file_dir": str(resolved_dir),
                "output_dir": str(resolved_work_dir),
                "output_format": "WAV",
                "output_single_stem": single_stem,
                "sample_rate": 44100,
                "use_autocast": bool(cuda and not use_native_fp16),
                "use_native_fp16": use_native_fp16,
                "mdxc_params": mdxc_params,
            }
            separator = Separator(**sep_kwargs)
            if offline and callable(getattr(separator, "download_file_if_not_exists", None)):

                def _offline_download_guard(url: str, output_path: str, *args: Any, **kwargs: Any) -> Any:
                    target = Path(output_path)
                    if target.is_file() and target.stat().st_size > 0:
                        return str(target)
                    staged = resolved_dir / target.name
                    if staged.is_file() and staged.stat().st_size > 0:
                        if staged.resolve() != target.resolve():
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(staged, target)
                        return str(target)
                    raise FileNotFoundError(
                        f"Offline separator asset '{target.name}' is not staged in {resolved_dir}"
                    )

                separator.download_file_if_not_exists = _offline_download_guard
            separator.load_model(model_filename=resolved_file)
            loaded_instance = getattr(separator, "model_instance", None)
            if cuda and loaded_instance is not None:
                _enable_blackwell_flash_attention(getattr(loaded_instance, "model_run", None))
            clear_gpu_fn = getattr(loaded_instance, "clear_gpu_cache", None) if loaded_instance is not None else None
            if callable(clear_gpu_fn) and not getattr(clear_gpu_fn, "_rawchunks_locked", False):

                def safe_clear_gpu_cache(*args, **kwargs):
                    if is_shared_gpu_busy():
                        return None
                    return clear_gpu_fn(*args, **kwargs)

                safe_clear_gpu_cache._rawchunks_locked = True
                loaded_instance.clear_gpu_cache = safe_clear_gpu_cache
            _roformer_separator = separator
            _roformer_model_key = key
        _roformer_separator.output_dir = str(resolved_work_dir)
        _roformer_separator.output_single_stem = single_stem
        model_instance = getattr(_roformer_separator, "model_instance", None)
        if model_instance is not None:
            model_instance.output_dir = str(resolved_work_dir)
            model_instance.output_single_stem = single_stem
        return _roformer_separator


class IsolateRequest(BaseModel):
    src_audio_path: str
    stem_type: Optional[
        Literal[
            "all",
            "vocals",
            "lead",
            "backing",
            "drums",
            "bass",
            "guitar",
            "piano",
            "other",
            "instrumental",
            "kick",
            "snare",
            "toms",
            "hihat",
            "cymbals",
            "room_residual",
            "dry",
            "reverb",
            "clean",
            "bleed",
        ]
    ] = "all"
    model: Optional[
        Literal[
            "htdemucs",
            "bs_roformer",
            "hybrid",
            "stems_cpp",
            "duality_kara2",
            "6stem",
            "drum_kit",
            "dereverb",
            "debleed",
        ]
    ] = "6stem"
    mimo_passes: int = Field(default=2, ge=1, le=3)
    audio_format: Optional[Literal["wav", "wav32", "flac", "mp3"]] = "flac"
    wait: bool = True


def _is_clean_room_only() -> bool:
    return os.getenv("ACESTEP_CLEAN_ROOM_ONLY", "").strip().lower() in ("1", "true", "yes")


def _assert_model_allowed(model: Optional[str]) -> str:
    """Fail closed with HTTP 503 on permanently blocked or non-clean-room separation models."""
    resolved = (model or "6stem").strip()
    if resolved == "duality_kara2":
        raise HTTPException(503, "This separation mode is temporarily unavailable")
    if _is_clean_room_only() and resolved not in _MSST_MODE_CONFIG:
        raise HTTPException(503, "This separation mode is temporarily unavailable")
    return resolved


def is_roformer_ready() -> bool:
    """Zero-allocation check reporting whether MIT BS-RoFormer is allowed and loaded/staged."""
    if _is_clean_room_only():
        return False
    if _roformer_separator is not None:
        return True
    model_file = os.getenv("ACESTEP_ROFORMER_MODEL", "model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    resolved_dir = _resolve_roformer_dir(None, model_file)
    local_ckpt = resolved_dir / model_file
    return bool(local_ckpt.is_file() and local_ckpt.stat().st_size > 0)


def is_demucs_ready() -> bool:
    """Zero-allocation check reporting whether MIT HTDemucs is allowed and loaded/staged."""
    if _is_clean_room_only():
        return False
    if _demucs_separator is not None:
        return True
    cache_kind, _ = _resolve_htdemucs_cache()
    return cache_kind is not None


def is_msst_ready(mode: str) -> bool:
    """Zero-allocation check reporting whether a clean-room MSST separator mode is loaded/staged."""
    if mode not in _MSST_MODE_CONFIG:
        return False
    if mode in _msst_models:
        return True
    ckpt_path = resolve_msst_checkpoint_path(mode)
    return bool(ckpt_path.is_file() and ckpt_path.stat().st_size > 0)


def _assert_model_ready(model: Optional[str]) -> str:
    """Pre-admission guard returning sanitized HTTP 503 when a requested model checkpoint is unstaged."""
    resolved = _assert_model_allowed(model)
    if resolved in _MSST_MODE_CONFIG:
        if not is_msst_ready(resolved):
            raise HTTPException(503, "This separation mode is temporarily unavailable")
    elif resolved == "bs_roformer" and _is_offline_mode():
        if not is_roformer_ready():
            raise HTTPException(503, "This separation mode is temporarily unavailable")
    elif resolved == "htdemucs" and _is_offline_mode():
        if not is_demucs_ready():
            raise HTTPException(503, "This separation mode is temporarily unavailable")
    elif resolved == "hybrid" and _is_offline_mode():
        if not (is_roformer_ready() and is_demucs_ready()):
            raise HTTPException(503, "This separation mode is temporarily unavailable")
    return resolved


def resolve_vocal_isolation_model() -> str:
    """Resolve the active vocal-isolation separator: clean-room MSST 6stem when staged or required, else BS-RoFormer."""
    if _is_clean_room_only() or is_msst_ready("6stem"):
        return "6stem"
    return "bs_roformer"


def execute_vocal_isolation(
    temp_dir: Path,
    source: Path,
    job_id: str,
    *,
    need_instrumental: bool = False,
    audio_format: str = "wav",
) -> dict[str, Any]:
    """Run vocal isolation via clean-room MSST 6stem when staged or required, else MIT BS-RoFormer."""
    model = resolve_vocal_isolation_model()
    _assert_model_ready(model)
    if model == "6stem":
        return _execute_msst_mimo(
            temp_dir,
            source,
            job_id,
            "vocals",
            "6stem",
            audio_format=audio_format,
            mimo_passes=2,
        )
    return _execute_bs_roformer(
        temp_dir,
        source,
        job_id,
        "all" if need_instrumental else "vocals",
        audio_format=audio_format,
    )


_MSST_MODE_CONFIG: dict[str, dict[str, Any]] = {
    "6stem": {
        "model_id": "msst-6stem-clean",
        "filename": "msst_6stem_clean.safetensors",
        "stems": ("vocals", "drums", "bass", "guitar", "piano", "other"),
        "residual_stem": None,
    },
    "drum_kit": {
        "model_id": "msst-drumkit-5piece-clean",
        "filename": "msst_drumkit_5piece_clean.safetensors",
        "stems": ("kick", "snare", "toms", "hihat", "cymbals"),
        "residual_stem": "room_residual",
    },
    "dereverb": {
        "model_id": "msst-dereverb-clean",
        "filename": "msst_dereverb_clean.safetensors",
        "stems": ("dry",),
        "residual_stem": "reverb",
    },
    "debleed": {
        "model_id": "msst-debleed-clean",
        "filename": "msst_debleed_clean.safetensors",
        "stems": ("clean",),
        "residual_stem": "bleed",
    },
}

_DRUM_MIDI_NOTES: dict[str, int] = {
    "kick": 36,
    "snare": 38,
    "toms": 45,
    "hihat": 42,
    "cymbals": 49,
}

_DRUM_MIN_GAP_SEC: dict[str, float] = {
    "kick": 0.065,
    "snare": 0.065,
    "toms": 0.070,
    "hihat": 0.040,
    "cymbals": 0.090,
}

_FORBIDDEN_LICENSE_TOKENS = ("gpl", "lgpl", "agpl", "cc-by-nc", "noncommercial")


def _default_msst_dir() -> Path:
    explicit = os.getenv("ACESTEP_MSST_DIR", "").strip()
    if explicit:
        return Path(explicit)
    ckpt_root = os.getenv("ACESTEP_CHECKPOINTS_DIR", "").strip()
    if ckpt_root:
        return Path(ckpt_root) / "msst"
    return Path("/checkpoints/msst")


def _resolve_weights_manifest_path(manifest_path: Optional[Path] = None) -> Optional[Path]:
    if manifest_path is not None:
        return Path(manifest_path)
    env_path = os.getenv("ACESTEP_WEIGHTS_MANIFEST", "").strip()
    if env_path:
        return Path(env_path)
    here = Path(__file__).resolve()
    candidates: list[Path] = []
    for depth in (3, 4, 5):  # /app/ACE-Step-1.5/weights.json, backend/worker/weights.json, backend/weights.json
        if len(here.parents) > depth:
            candidates.append(here.parents[depth] / "weights.json")
    candidates.extend((Path("/app/ACE-Step-1.5/weights.json"), Path("/app/weights.json")))
    return next((p for p in candidates if p.is_file()), None)


def load_weights_manifest(manifest_path: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    """Load Gate 4 weights.json indexed by model_id."""
    resolved = _resolve_weights_manifest_path(manifest_path)
    if resolved is None or not resolved.is_file():
        return {}
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    models = raw.get("models") if isinstance(raw, dict) else None
    if isinstance(models, list):
        return {str(m["model_id"]): dict(m) for m in models if isinstance(m, dict) and m.get("model_id")}
    if isinstance(models, dict):
        return {str(k): dict(v) for k, v in models.items() if isinstance(v, dict)}
    return {}


def _is_hex64(value: str) -> bool:
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())


def verify_clean_room_checkpoint(
    model_id: str,
    ckpt_path: Path,
    *,
    manifest_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Enforce Gate 4 commercial-clean provenance & SHA-256 integrity before loading a separator checkpoint."""
    manifest = load_weights_manifest(manifest_path)
    entry = manifest.get(model_id)
    if entry is None:
        raise RuntimeError(f"Checkpoint '{model_id}' is missing from weights.json")
    if entry.get("commercial_clean") is not True or entry.get("clean_room_retrain_required") is True:
        raise RuntimeError(f"Checkpoint '{model_id}' is not cleared as commercial_clean in weights.json")
    lic_blob = f"{entry.get('code_license', '')} {entry.get('weight_license', '')}".lower()
    if any(tok in lic_blob for tok in _FORBIDDEN_LICENSE_TOKENS):
        raise RuntimeError(f"Checkpoint '{model_id}' has forbidden license metadata: {lic_blob.strip()}")
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Clean-room checkpoint '{model_id}' not staged at {ckpt_path}; "
            "run Gate 4 clean-room retrain (worker/retrain/msst.py) and publish to GCS."
        )
    expected_sha = str(entry.get("sha256") or "").strip().lower()
    sibling_sha_json = ckpt_path.parent / "sha256.json"
    if not _is_hex64(expected_sha) and sibling_sha_json.is_file():
        try:
            sha_doc = json.loads(sibling_sha_json.read_text(encoding="utf-8"))
            files_map = sha_doc.get("files") if isinstance(sha_doc, dict) else None
            if isinstance(files_map, dict) and ckpt_path.name in files_map:
                cand = str((files_map[ckpt_path.name] or {}).get("sha256") or "").strip().lower()
                if _is_hex64(cand):
                    expected_sha = cand
        except Exception as exc:
            print(f"[Separate] Warning: ignoring unreadable sibling digest {sibling_sha_json.name}: {exc}", file=sys.stderr)
    if not _is_hex64(expected_sha):
        raise RuntimeError(
            f"Missing verified 64-hex SHA-256 digest for clean-room checkpoint '{model_id}' "
            f"(checked weights.json and sibling {sibling_sha_json}); refusing unverified load."
        )
    h = hashlib.sha256()
    with ckpt_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    actual_sha = h.hexdigest().lower()
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"SHA-256 mismatch for clean-room checkpoint '{model_id}': expected {expected_sha}, got {actual_sha}"
        )
    return entry


def mimo_iterative_project(
    mix: Any,
    initial_stems: dict[str, Any],
    *,
    passes: int = 2,
    residual_stem: Optional[str] = None,
    refine_fn: Optional[Callable[[dict[str, Any], Any, int], dict[str, Any]]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> tuple[dict[str, Any], float]:
    """Iterative Sony MIMO mixture-consistent projection enforcing Σ stems == mix (< -90 dBFS null).

    Args:
        mix: Stereo mixture array of shape [2, T].
        initial_stems: Mapping of stem name -> [2, T] initial neural estimate.
        passes: Number of MIMO consistency iterations (1 = fast single-pass, 2 = iterative MIMO).
        residual_stem: Optional explicit residual stem name (e.g. ``"room_residual"`` for drum_kit,
            ``"reverb"`` for dereverb, ``"bleed"`` for debleed). When None, residual is redistributed
            across active stems via Wiener energy weights.
        refine_fn: Optional neural 2nd-pass MIMO refinement callback ``(stems, residual, pass_idx) -> stems``.
        cancel_check: Optional cooperative cancellation callback invoked between passes.

    Returns:
        Tuple of ``(projected_stems_float32, residual_null_db)`` where ``residual_null_db < -90.0``.
    """
    mix64 = np.ascontiguousarray(mix, dtype=np.float64)
    if mix64.ndim == 1:
        mix64 = np.stack([mix64, mix64], axis=0)
    target_len = int(mix64.shape[-1])
    stem_names = [k for k in initial_stems.keys() if k != residual_stem]
    if not stem_names:
        raise ValueError("mimo_iterative_project requires at least one stem")

    def _align64(arr: Any) -> Any:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 1:
            a = np.stack([a, a], axis=0)
        elif a.shape[0] != 2 and a.shape[1] == 2:
            a = a.T
        if a.shape[-1] > target_len:
            a = a[:, :target_len]
        elif a.shape[-1] < target_len:
            a = np.pad(a, ((0, 0), (0, target_len - a.shape[-1])), mode="constant")
        return np.ascontiguousarray(a, dtype=np.float64)

    current: dict[str, Any] = {name: _align64(initial_stems[name]) for name in stem_names}
    n_passes = max(1, int(passes))
    eps = 1e-12
    for pass_idx in range(n_passes):
        if cancel_check is not None:
            cancel_check()
        summed = np.zeros_like(mix64)
        for name in stem_names:
            summed += current[name]
        residual = mix64 - summed
        if pass_idx > 0 and refine_fn is not None and residual_stem is None:
            refined = refine_fn(
                {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in current.items()},
                np.ascontiguousarray(residual, dtype=np.float32),
                pass_idx,
            )
            current = {name: _align64(refined[name]) for name in stem_names if name in refined}
            summed = np.zeros_like(mix64)
            for name in stem_names:
                summed += current[name]
            residual = mix64 - summed
        if residual_stem is not None:
            continue
        # Energy-weighted MIMO mixture projection guaranteeing Σ stems == mix at every sample
        energy_sum = np.full_like(mix64, eps * float(len(stem_names)))
        energies: dict[str, Any] = {}
        for name in stem_names:
            e = current[name] * current[name] + eps
            energies[name] = e
            energy_sum += e - eps
        for name in stem_names:
            current[name] = current[name] + (energies[name] / energy_sum) * residual

    out_f32: dict[str, Any] = {
        name: np.ascontiguousarray(current[name], dtype=np.float32) for name in stem_names
    }
    if residual_stem is not None:
        sum_f64 = np.zeros_like(mix64)
        for name in stem_names:
            sum_f64 += out_f32[name].astype(np.float64)
        out_f32[residual_stem] = np.ascontiguousarray(mix64 - sum_f64, dtype=np.float32)
    else:
        # Absorb any final float32 quantization residual into the strongest stem per sample
        sum_f64 = np.zeros_like(mix64)
        for name in stem_names:
            sum_f64 += out_f32[name].astype(np.float64)
        q_err = mix64 - sum_f64
        strongest = max(stem_names, key=lambda n: float(np.mean(out_f32[n].astype(np.float64) ** 2)))
        out_f32[strongest] = np.ascontiguousarray(
            out_f32[strongest].astype(np.float64) + q_err,
            dtype=np.float32,
        )

    recon = np.zeros_like(mix64)
    for arr in out_f32.values():
        recon += arr.astype(np.float64)
    diff = mix64 - recon
    mix_rms = float(np.sqrt(np.mean(mix64 * mix64))) if mix64.size else 0.0
    diff_rms = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
    if mix_rms <= 1e-12:
        null_db = -140.0
    elif diff_rms <= 1e-12:
        null_db = -140.0
    else:
        null_db = round(20.0 * math.log10(diff_rms / mix_rms), 2)
    return out_f32, null_db


def extract_separated_stem_drum_onsets(
    projected: dict[str, Any],
    *,
    stem_names: tuple[str, ...] = ("kick", "snare", "toms", "hihat", "cymbals"),
    sample_rate: int = 48000,
    hop_length: int = 512,
    n_frames: int = 0,
) -> tuple[Any, Any]:
    """Derive frame-aligned `[K, Tf]` onset probabilities and velocities from separated 5-piece drum stems.

    Uses exact cumulative-sum windowed RMS and positive attack flux with a sliding local median floor,
    fusing seamlessly with the neural Separate-and-Detect onset head on non-SoundFont real-world drum timbres.
    """
    if np is None or sample_rate <= 0 or hop_length <= 0 or n_frames <= 0:
        return None, None
    probs = np.zeros((len(stem_names), n_frames), dtype=np.float32)
    vels = np.zeros((len(stem_names), n_frames), dtype=np.float32)
    win = max(64, hop_length * 2)
    frame_sec = float(hop_length) / float(sample_rate)
    med_frames = max(9, int(round(0.45 / frame_sec)) | 1)
    min_env = {"kick": 0.020, "snare": 0.018, "toms": 0.020, "hihat": 0.010, "cymbals": 0.018}
    min_flux = {"kick": 0.012, "snare": 0.012, "toms": 0.012, "hihat": 0.006, "cymbals": 0.010}

    for ki, name in enumerate(stem_names):
        arr = projected.get(name)
        if arr is None:
            continue
        mono = np.asarray(arr, dtype=np.float32)
        if mono.size == 0:
            continue
        if mono.ndim == 2:
            mono = mono.mean(axis=0)
        sq = mono * mono
        cs = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
        idx = np.arange(n_frames, dtype=np.int64) * hop_length
        s0 = np.clip(idx - (win // 2), 0, mono.size)
        s1 = np.clip(idx + (win // 2), 0, mono.size)
        denom = np.maximum(1, s1 - s0)
        env = np.sqrt(np.maximum(0.0, (cs[s1] - cs[s0]) / denom)).astype(np.float32)
        e_floor = min_env.get(name, 0.020)
        f_floor = min_flux.get(name, 0.012)
        if float(env.max()) < e_floor:
            continue
        flux = np.maximum(0.0, np.diff(env, prepend=0.0)).astype(np.float32)
        if float(flux.max()) < f_floor:
            continue
        eff_med = min(med_frames, n_frames if (n_frames % 2 == 1) else max(1, n_frames - 1))
        if eff_med >= 3:
            padded = np.pad(flux, eff_med // 2, mode="edge")
            bg = np.median(np.lib.stride_tricks.sliding_window_view(padded, eff_med), axis=-1).astype(np.float32)
        else:
            bg = np.zeros_like(flux)
        active = flux[flux >= f_floor]
        if active.size == 0:
            continue
        scale = max(float(np.percentile(active, 95)), f_floor * 2.0)
        norm_flux = np.clip((flux - bg) / scale, 0.0, 1.0)
        gate = (env >= e_floor) & (flux >= f_floor) & (norm_flux >= 0.35)
        probs[ki] = np.where(gate, np.clip(0.45 + 0.54 * norm_flux, 0.0, 0.99), 0.0).astype(np.float32)
        active_env = env[env >= e_floor]
        e_ref = max(float(np.percentile(active_env, 98)) if active_env.size else 0.1, 0.05)
        vels[ki] = np.clip(env / e_ref, 0.15, 1.0).astype(np.float32)
    return probs, vels


def decode_neural_drum_onsets(
    onset_probs: Any,
    velocity_pred: Any,
    *,
    sample_rate: int = 48000,
    hop_length: int = 512,
    stem_names: tuple[str, ...] = ("kick", "snare", "toms", "hihat", "cymbals"),
    threshold: float = 0.45,
    bpm: Optional[float] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> list[dict[str, Any]]:
    """Decode Separate-and-Detect BSRoFormer neural drum onset probabilities `[K, Tf]` into MIDI events."""
    if np is None or sample_rate <= 0 or hop_length <= 0:
        return []
    probs = np.asarray(onset_probs, dtype=np.float32)
    vels = np.asarray(velocity_pred, dtype=np.float32)
    if probs.ndim == 3:
        probs = probs[0]
        vels = vels[0]
    if probs.ndim != 2 or probs.shape[1] == 0:
        return []
    frame_sec = float(hop_length) / float(sample_rate)
    n_frames = int(probs.shape[1])

    est_bpm = float(bpm) if (bpm is not None and float(bpm) > 20.0) else 0.0
    if est_bpm <= 0.0 and n_frames >= 8:
        combined = probs.sum(axis=0).astype(np.float32)
        centered = combined - float(combined.mean())
        min_lag = max(1, int(round((60.0 / 200.0) / frame_sec)))
        max_lag = min(n_frames // 2, int(round((60.0 / 60.0) / frame_sec)))
        if max_lag > min_lag + 2:
            ac = np.correlate(centered, centered, mode="full")[n_frames - 1 :]
            best_lag = int(min_lag + int(np.argmax(ac[min_lag : max_lag + 1])))
            est_bpm = 60.0 / max(best_lag * frame_sec, 1e-4)
        else:
            est_bpm = 120.0
    beat_sec = 60.0 / max(est_bpm, 20.0)

    events: list[dict[str, Any]] = []
    for ki, piece in enumerate(stem_names):
        if ki >= probs.shape[0] or piece not in _DRUM_MIDI_NOTES:
            continue
        if cancel_check is not None:
            cancel_check()
        p_vec = probs[ki]
        v_vec = vels[ki] if ki < vels.shape[0] else np.full_like(p_vec, 0.75)
        min_gap_frames = max(1, int(round(_DRUM_MIN_GAP_SEC.get(piece, 0.05) / frame_sec)))
        last_idx = -min_gap_frames
        for fi in range(n_frames):
            prob = float(p_vec[fi])
            if prob < threshold:
                continue
            left = float(p_vec[fi - 1]) if fi > 0 else -1.0
            right = float(p_vec[fi + 1]) if fi + 1 < n_frames else -1.0
            if prob >= left and prob >= right and (fi - last_idx) >= min_gap_frames:
                last_idx = fi
                t_sec = round(float(fi) * frame_sec, 4)
                vel = max(1, min(127, int(round(1.0 + 126.0 * max(0.0, min(1.0, float(v_vec[fi])))))))
                beat_phase = round((t_sec / beat_sec) % 1.0, 4)
                events.append(
                    {
                        "time_sec": t_sec,
                        "velocity": vel,
                        "piece": piece,
                        "midi_note": _DRUM_MIDI_NOTES[piece],
                        "confidence": round(prob, 4),
                        "beat_phase": beat_phase,
                    }
                )
    events.sort(key=lambda e: (e["time_sec"], e["midi_note"]))
    return events


def _resolve_stems_cpp() -> tuple[Optional[Path], Optional[Path]]:
    """Locate optional stems.cpp native GGML/GGUF binary and checkpoint on the worker."""
    explicit_bin = os.getenv("ACESTEP_STEMS_CPP_BIN", "").strip()
    binary = Path(explicit_bin) if explicit_bin else None
    if binary is None or not binary.is_file():
        discovered = shutil.which("stems-cli") or shutil.which("stems")
        binary = Path(discovered) if discovered else None
    if binary is None or not binary.is_file():
        return None, None
    explicit_model = os.getenv("ACESTEP_STEMS_CPP_MODEL", "").strip()
    model_path = Path(explicit_model) if explicit_model else None
    if model_path is None or not model_path.is_file():
        ckpt_dir = _default_roformer_dir()
        ggufs = sorted(ckpt_dir.glob("*.gguf")) if ckpt_dir.is_dir() else []
        model_path = ggufs[0] if ggufs else None
    if model_path is None or not model_path.is_file():
        return None, None
    return binary, model_path


def _write_stem_audio(
    out_path: Path,
    data,
    samplerate: int,
    audio_format: str = "flac",
    *,
    bit_depth: Optional[int] = None,
) -> Path:
    from acestep.audio_utils import write_audio_array

    fmt = (audio_format or "flac").strip().lower()
    resolved_bits = 16 if (bit_depth is None and fmt == "flac") else bit_depth
    return write_audio_array(
        out_path,
        data,
        sample_rate=samplerate,
        audio_format=fmt,
        bit_depth=resolved_bits,
    )


def _compute_stem_peaks(
    audio: Any,
    sample_rate: int,
    *,
    bins: int = 512,
    channels_first: bool = False,
) -> dict[str, Any]:
    """Compute 512-bin bipolar peaks matching backend/editing/audio.ts:extractWavBipolarPeaks."""
    count = max(1, min(2048, int(bins)))
    sr = max(1, int(sample_rate))
    if np is not None:
        if hasattr(audio, "detach"):
            raw = audio.detach().cpu().numpy()
        else:
            raw = np.asarray(audio)
        if raw.ndim == 0 or not np.issubdtype(raw.dtype, np.number):
            return {"mins": [0.0] * count, "maxs": [0.0] * count, "duration": 0.0}
        if raw.dtype == np.int16:
            arr = raw.astype(np.float32) * (1.0 / 32768.0)
        else:
            arr = np.clip(raw.astype(np.float32, copy=False), -1.0, 1.0)
        if arr.ndim == 1:
            tc = arr[:, None]
        elif channels_first:
            tc = arr.T
        else:
            tc = arr
        frames = int(tc.shape[0])
        channels = int(tc.shape[1]) if tc.ndim == 2 else 1
        duration = round(frames / float(sr), 4)
        if frames <= 0 or channels <= 0:
            return {"mins": [0.0] * count, "maxs": [0.0] * count, "duration": duration}
        # Vectorized block reduction matching [start, end) bin bounds with <= 64 strided frames per bin.
        starts = (np.arange(count, dtype=np.int64) * frames) // count
        ends = np.maximum(starts + 1, np.minimum(frames, ((np.arange(1, count + 1, dtype=np.int64)) * frames) // count))
        spans = ends - starts
        steps = np.maximum(1, spans // 64)
        if frames >= count * 64 and bool(np.all(steps == steps[0])):
            step = int(steps[0])
            sub = tc[::step]
            sub_len = int(sub.shape[0])
            s_min = sub.min(axis=1)
            s_max = sub.max(axis=1)
            idx = np.clip(starts // step, 0, max(0, sub_len - 1))
            mins_arr = np.minimum(0.0, np.minimum.reduceat(s_min, idx))
            maxs_arr = np.maximum(0.0, np.maximum.reduceat(s_max, idx))
            return {
                "mins": [round(float(v), 4) for v in mins_arr.tolist()],
                "maxs": [round(float(v), 4) for v in maxs_arr.tolist()],
                "duration": duration,
            }
        mins_out: list[float] = []
        maxs_out: list[float] = []
        for b in range(count):
            s = int(starts[b])
            e = int(ends[b])
            st = int(steps[b])
            blk = tc[s:e:st]
            if blk.size == 0:
                mins_out.append(0.0)
                maxs_out.append(0.0)
            else:
                mins_out.append(round(float(min(0.0, float(blk.min()))), 4))
                maxs_out.append(round(float(max(0.0, float(blk.max()))), 4))
        return {"mins": mins_out, "maxs": maxs_out, "duration": duration}

    # Pure-Python fallback when NumPy is absent
    data = audio
    if channels_first and len(data) > 0 and isinstance(data[0], (list, tuple)):
        ch_count = len(data)
        frames = len(data[0])
        tc_list = [[float(data[c][f]) for c in range(ch_count)] for f in range(frames)]
    else:
        frames = len(data)
        tc_list = [list(row) if isinstance(row, (list, tuple)) else [float(row)] for row in data]
    duration = round(frames / float(sr), 4)
    if frames <= 0:
        return {"mins": [0.0] * count, "maxs": [0.0] * count, "duration": duration}
    mins_py: list[float] = []
    maxs_py: list[float] = []
    for b in range(count):
        s = (b * frames) // count
        e = max(s + 1, min(frames, ((b + 1) * frames) // count))
        st = max(1, (e - s) // 64)
        lo = 0.0
        hi = 0.0
        for f in range(s, e, st):
            for v in tc_list[f]:
                fv = max(-1.0, min(1.0, float(v)))
                if fv < lo:
                    lo = fv
                if fv > hi:
                    hi = fv
        mins_py.append(round(lo, 4))
        maxs_py.append(round(hi, 4))
    return {"mins": mins_py, "maxs": maxs_py, "duration": duration}


_STEM_HOP_SEC = 0.5
_MAX_STEM_ONSETS = 512
_ONSET_STEMS = frozenset({"drums", "bass"})
_VOCAL_STEMS = frozenset({"vocals", "lead", "backing", "backing_vocals"})


def _to_decimated_mono_float32(
    audio: Any,
    sr: int,
    channels_first: bool,
    target_sr: float = 12000.0,
) -> tuple[np.ndarray, float, float]:
    """Fused stereo-to-mono + integer box-average decimation directly on tensor/array."""
    decim = max(1, int(round(sr / target_sr))) if sr > 0 else 1

    if hasattr(audio, "detach"):
        t = audio.detach()
        is_i16 = t.dtype == torch.int16
        if t.ndim == 1:
            n_samples = int(t.shape[0])
            if n_samples == 0 or sr <= 0:
                return np.empty(0, dtype=np.float32), float(sr), 0.0
            n_dec = n_samples // decim
            if decim > 1 and n_dec > 0:
                t_low = t[: n_dec * decim].reshape(n_dec, decim).float().mean(dim=1)
                sr_low = float(sr) / float(decim)
            else:
                t_low = t.float()
                sr_low = float(sr)
        elif t.ndim == 2:
            if channels_first:
                c, n_samples = int(t.shape[0]), int(t.shape[1])
                if n_samples == 0 or sr <= 0:
                    return np.empty(0, dtype=np.float32), float(sr), 0.0
                n_dec = n_samples // decim
                if decim > 1 and n_dec > 0:
                    t_low = t[:, : n_dec * decim].reshape(c, n_dec, decim).float().mean(dim=(0, 2))
                    sr_low = float(sr) / float(decim)
                else:
                    t_low = t.float().mean(dim=0)
                    sr_low = float(sr)
            else:
                n_samples, c = int(t.shape[0]), int(t.shape[1])
                if n_samples == 0 or sr <= 0:
                    return np.empty(0, dtype=np.float32), float(sr), 0.0
                n_dec = n_samples // decim
                if decim > 1 and n_dec > 0:
                    t_low = t[: n_dec * decim].reshape(n_dec, decim * c).float().mean(dim=1)
                    sr_low = float(sr) / float(decim)
                else:
                    t_low = t.float().mean(dim=1)
                    sr_low = float(sr)
        else:
            flat = t.reshape(-1)
            n_samples = int(flat.shape[0])
            t_low = flat.float()
            sr_low = float(sr)
        if is_i16:
            t_low = t_low * (1.0 / 32768.0)
        return np.ascontiguousarray(t_low.cpu().numpy(), dtype=np.float32), sr_low, n_samples / float(sr)

    arr = np.asarray(audio)
    if arr.ndim == 0 or not np.issubdtype(arr.dtype, np.number):
        return np.empty(0, dtype=np.float32), float(sr), 0.0
    scale = (1.0 / 32768.0) if arr.dtype == np.int16 else 1.0
    if arr.ndim == 1:
        n_samples = int(arr.shape[0])
        if n_samples == 0 or sr <= 0:
            return np.empty(0, dtype=np.float32), float(sr), 0.0
        n_dec = n_samples // decim
        if decim > 1 and n_dec > 0:
            y_low = arr[: n_dec * decim].reshape(n_dec, decim).mean(axis=1, dtype=np.float32)
            sr_low = float(sr) / float(decim)
        else:
            y_low = arr.astype(np.float32, copy=False)
            sr_low = float(sr)
    elif arr.ndim == 2:
        if channels_first:
            c, n_samples = int(arr.shape[0]), int(arr.shape[1])
            if n_samples == 0 or sr <= 0:
                return np.empty(0, dtype=np.float32), float(sr), 0.0
            n_dec = n_samples // decim
            if decim > 1 and n_dec > 0:
                y_low = arr[:, : n_dec * decim].reshape(c, n_dec, decim).mean(axis=(0, 2), dtype=np.float32)
                sr_low = float(sr) / float(decim)
            else:
                y_low = arr.mean(axis=0, dtype=np.float32)
                sr_low = float(sr)
        else:
            n_samples, c = int(arr.shape[0]), int(arr.shape[1])
            if n_samples == 0 or sr <= 0:
                return np.empty(0, dtype=np.float32), float(sr), 0.0
            n_dec = n_samples // decim
            if decim > 1 and n_dec > 0:
                y_low = arr[: n_dec * decim].reshape(n_dec, decim * c).mean(axis=1, dtype=np.float32)
                sr_low = float(sr) / float(decim)
            else:
                y_low = arr.mean(axis=1, dtype=np.float32)
                sr_low = float(sr)
    else:
        flat = arr.reshape(-1)
        n_samples = int(flat.shape[0])
        y_low = flat.astype(np.float32, copy=False)
        sr_low = float(sr)

    if scale != 1.0:
        y_low = y_low * np.float32(scale)
    return np.ascontiguousarray(y_low, dtype=np.float32), sr_low, (n_samples / float(sr) if sr > 0 else 0.0)


def _detect_transient_onsets(
    y_low: np.ndarray,
    sr_low: float,
    stem_name: str,
    peak_rms: float,
) -> list[dict[str, float]]:
    """Vectorized band-limited log-magnitude spectral flux transient peak detector."""
    win = 256
    hop = 256
    if peak_rms < 0.005 or len(y_low) < win + hop:
        return []

    frames = np.lib.stride_tricks.sliding_window_view(y_low, win)[::hop]
    n_frames = int(frames.shape[0])
    if n_frames < 3:
        return []

    hann = np.hanning(win).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames * hann[None, :], axis=1)).astype(np.float32)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr_low)
    if stem_name == "bass":
        band_mask = (freqs >= 25.0) & (freqs <= 260.0)
        min_gap_sec = 0.18
    else:
        band_mask = (freqs >= 35.0) & (freqs <= 5000.0)
        min_gap_sec = 0.12

    if not np.any(band_mask):
        band_mask = np.ones_like(freqs, dtype=bool)

    log_mag = np.log1p(10.0 * mag[:, band_mask])
    flux = np.zeros(n_frames, dtype=np.float32)
    flux[1:] = np.mean(np.maximum(0.0, log_mag[1:] - log_mag[:-1]), axis=1)

    radius = 5
    cs = np.cumsum(np.pad(flux, (1, 0), mode="constant"), dtype=np.float64)
    idx = np.arange(n_frames)
    lo = np.maximum(0, idx - radius)
    hi = np.minimum(n_frames, idx + radius + 1)
    local_mean = ((cs[hi] - cs[lo]) / np.maximum(1, hi - lo)).astype(np.float32)
    novelty = np.maximum(0.0, flux - local_mean)

    p98 = float(np.percentile(novelty, 98)) if n_frames > 0 else 0.0
    if not math.isfinite(p98) or p98 <= 1e-6:
        return []
    nov_norm = np.clip(novelty / p98, 0.0, 1.0)

    is_peak = np.zeros(n_frames, dtype=bool)
    is_peak[1:-1] = (
        (nov_norm[1:-1] >= nov_norm[:-2])
        & (nov_norm[1:-1] > nov_norm[2:])
        & (nov_norm[1:-1] >= 0.28)
    )
    cand_indices = np.flatnonzero(is_peak)
    if len(cand_indices) == 0:
        return []

    frame_sec = hop / sr_low
    picked: list[tuple[float, float]] = []
    for f_idx in cand_indices:
        t_sec = float(f_idx) * frame_sec
        strength = float(nov_norm[f_idx])
        if picked and (t_sec - picked[-1][0]) < min_gap_sec:
            if strength > picked[-1][1]:
                picked[-1] = (t_sec, strength)
        else:
            picked.append((t_sec, strength))

    if len(picked) > _MAX_STEM_ONSETS:
        picked = sorted(
            sorted(picked, key=lambda item: item[1], reverse=True)[:_MAX_STEM_ONSETS],
            key=lambda item: item[0],
        )

    return [{"t": round(t, 3), "strength": round(s, 3)} for t, s in picked]


def _extract_vocal_contour(
    y_low: np.ndarray,
    sr_low: float,
    rms_raw: np.ndarray,
    rms_norm: np.ndarray,
    hop_sec: float,
    peak_rms: float,
) -> dict[str, Any]:
    """Compute vocal activity spans + 0.5s-hop F0 pitch and vocal register contour."""
    n_hops = len(rms_norm)
    if peak_rms < 0.005 or n_hops == 0 or len(y_low) == 0:
        return {
            "activity": [],
            "f0Hz": [None] * n_hops,
            "register": ["silent"] * n_hops,
            "dominantRegister": None,
        }

    # 1. Vocal activity spans at 50 ms resolution, merging pauses < 0.35s
    sub_hop = max(1, int(round(0.05 * sr_low)))
    n_sub = len(y_low) // sub_hop
    activity: list[dict[str, float]] = []
    if n_sub > 0:
        sub_rms = np.sqrt(np.mean(y_low[: n_sub * sub_hop].reshape(n_sub, sub_hop) ** 2, axis=1))
        sub_p95 = max(float(np.percentile(sub_rms, 95)), 0.005)
        sub_norm = np.clip(sub_rms / sub_p95, 0.0, 1.0)
        active = (sub_rms >= 0.008) & (sub_norm >= 0.12)
        sub_dt = sub_hop / sr_low

        raw_spans: list[tuple[int, int]] = []
        in_span = False
        start_i = 0
        for i, flag in enumerate(active):
            if flag and not in_span:
                start_i = i
                in_span = True
            elif not flag and in_span:
                raw_spans.append((start_i, i))
                in_span = False
        if in_span:
            raw_spans.append((start_i, n_sub))

        merged_spans: list[tuple[int, int]] = []
        max_gap_sub = int(round(0.35 / sub_dt))
        min_len_sub = max(1, int(round(0.15 / sub_dt)))
        for s_i, e_i in raw_spans:
            if merged_spans and (s_i - merged_spans[-1][1]) <= max_gap_sub:
                merged_spans[-1] = (merged_spans[-1][0], e_i)
            else:
                merged_spans.append((s_i, e_i))

        for s_i, e_i in merged_spans:
            if (e_i - s_i) < min_len_sub:
                continue
            activity.append({
                "startSec": round(s_i * sub_dt, 3),
                "endSec": round(e_i * sub_dt, 3),
                "energy": round(float(np.mean(sub_norm[s_i:e_i])), 3),
            })

    # 2. Batched FFT autocorrelation F0 + singer's formant belt contour per 0.5s hop
    win = 512
    n_fft = 1024
    sub_per_hop = 5
    hop_low = max(1, int(round(hop_sec * sr_low)))
    padded = y_low if len(y_low) >= win else np.pad(y_low, (0, win - len(y_low)), mode="constant")
    max_start = len(padded) - win

    offsets = np.linspace(0.0, max(0.0, float(hop_low - win)), num=sub_per_hop, dtype=np.float32)
    hop_starts = np.arange(n_hops, dtype=np.int64) * hop_low
    frame_starts = np.clip((hop_starts[:, None] + offsets[None, :].astype(np.int64)), 0, max_start).reshape(-1)
    idx_grid = frame_starts[:, None] + np.arange(win, dtype=np.int64)[None, :]
    frames = padded[idx_grid]
    frames = frames - np.mean(frames, axis=1, keepdims=True)

    hann = np.hanning(win).astype(np.float32)
    spec = np.fft.rfft(frames * hann[None, :], n=n_fft, axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    ac = np.fft.irfft(power, n=n_fft, axis=1).astype(np.float32)

    min_lag = max(2, int(math.floor(sr_low / 1100.0)))
    max_lag = min(win - 2, int(math.ceil(sr_low / 75.0)))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr_low)
    fund_mask = (freqs >= 150.0) & (freqs <= 1000.0)
    belt_mask = (freqs >= 2000.0) & (freqs <= 4200.0)
    fund_energy = np.sum(power[:, fund_mask], axis=1)
    belt_energy = np.sum(power[:, belt_mask], axis=1)
    belt_ratio = belt_energy / np.maximum(fund_energy, 1e-12)

    ac0 = np.maximum(ac[:, :1], 1e-12)
    ac_slice = ac[:, min_lag : max_lag + 1] / ac0
    # Vectorized interior local-maximum mask in lag range
    if ac_slice.shape[1] >= 3:
        local_max = np.zeros_like(ac_slice, dtype=bool)
        local_max[:, 1:-1] = (ac_slice[:, 1:-1] >= ac_slice[:, :-2]) & (ac_slice[:, 1:-1] > ac_slice[:, 2:])
    else:
        local_max = np.zeros_like(ac_slice, dtype=bool)

    row_peaks = np.where(local_max, ac_slice, -1.0)
    row_max = np.max(row_peaks, axis=1)
    qualifies = local_max & (ac_slice >= np.maximum(0.35, 0.85 * row_max[:, None]))
    has_voiced = np.any(qualifies, axis=1)
    first_rel_lag = np.argmax(qualifies, axis=1)

    frame_f0 = np.full(len(frame_starts), np.nan, dtype=np.float32)
    voiced_indices = np.flatnonzero(has_voiced)
    for fi in voiced_indices:
        rel = int(first_rel_lag[fi])
        lag = min_lag + rel
        if 0 < rel < ac_slice.shape[1] - 1:
            y0 = float(ac_slice[fi, rel - 1])
            y1 = float(ac_slice[fi, rel])
            y2 = float(ac_slice[fi, rel + 1])
            denom = y0 - 2.0 * y1 + y2
            shift = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
            shift = max(-0.5, min(0.5, shift))
            lag_exact = float(lag) + shift
        else:
            lag_exact = float(lag)
        if lag_exact > 0.0:
            frame_f0[fi] = float(sr_low / lag_exact)

    frame_f0 = frame_f0.reshape(n_hops, sub_per_hop)
    belt_ratio = belt_ratio.reshape(n_hops, sub_per_hop)

    f0_list: list[Optional[float]] = []
    reg_list: list[str] = []
    reg_counts: dict[str, int] = {"low": 0, "mid": 0, "high": 0, "belt": 0}
    for h in range(n_hops):
        voiced_mask = np.isfinite(frame_f0[h])
        if float(rms_norm[h]) < 0.08 or float(rms_raw[h]) < 0.008 or int(np.sum(voiced_mask)) < 2:
            f0_list.append(None)
            reg_list.append("silent")
            continue
        f0_med = float(np.median(frame_f0[h, voiced_mask]))
        belt_med = float(np.median(belt_ratio[h, voiced_mask]))
        if float(rms_norm[h]) >= 0.75 and (
            (f0_med >= 350.0 and float(rms_raw[h]) >= 0.12)
            or (f0_med >= 240.0 and belt_med >= 0.25)
        ):
            reg = "belt"
        elif f0_med < 190.0:
            reg = "low"
        elif f0_med < 370.0:
            reg = "mid"
        else:
            reg = "high"
        f0_list.append(round(f0_med, 1))
        reg_list.append(reg)
        reg_counts[reg] += 1

    dominant = max(reg_counts.items(), key=lambda item: item[1])[0] if any(reg_counts.values()) else None
    return {
        "activity": activity,
        "f0Hz": f0_list,
        "register": reg_list,
        "dominantRegister": dominant,
    }


def _compute_stem_metrics(
    stem_name: str,
    audio: Any,
    sr: int,
    *,
    channels_first: bool = True,
    hop_sec: float = _STEM_HOP_SEC,
) -> dict[str, Any]:
    """Compute vectorized per-stem acoustic curves directly in RAM (<25ms/stem)."""
    norm_name = str(stem_name or "other").strip().lower()
    hop_sec = max(0.1, min(2.0, float(hop_sec or _STEM_HOP_SEC)))
    if np is None:
        return {
            "stem": norm_name,
            "hopSec": round(hop_sec, 3),
            "durationSec": 0.0,
            "peakRms": 0.0,
            "activeRatio": 0.0,
            "rms": [],
        }
    y_low, sr_low, duration_sec = _to_decimated_mono_float32(audio, sr, channels_first=channels_first)
    n_low = int(y_low.shape[0])
    if n_low == 0 or sr_low <= 0.0:
        return {
            "stem": norm_name,
            "hopSec": round(hop_sec, 3),
            "durationSec": 0.0,
            "peakRms": 0.0,
            "activeRatio": 0.0,
            "rms": [],
        }

    hop_samples = max(1, int(round(hop_sec * sr_low)))
    n_full = n_low // hop_samples
    rem = n_low - n_full * hop_samples

    if n_full > 0:
        blocks = y_low[: n_full * hop_samples].reshape(n_full, hop_samples)
        rms_blocks = np.sqrt(np.mean(blocks * blocks, axis=1, dtype=np.float32))
    else:
        rms_blocks = np.empty(0, dtype=np.float32)

    if rem >= max(1, int(0.05 * sr_low)) or n_full == 0:
        tail = y_low[n_full * hop_samples :]
        tail_val = math.sqrt(float(np.mean(tail * tail, dtype=np.float32))) if len(tail) > 0 else 0.0
        rms_raw = np.concatenate([rms_blocks, np.array([tail_val], dtype=np.float32)])
    else:
        rms_raw = rms_blocks

    peak_rms = float(np.max(rms_raw)) if len(rms_raw) > 0 else 0.0
    scale = float(np.percentile(rms_raw, 98)) if len(rms_raw) >= 10 else peak_rms
    norm_ref = scale if (math.isfinite(scale) and scale >= 0.005) else 0.005
    rms_norm = np.clip(rms_raw / norm_ref, 0.0, 1.0)
    active_ratio = float(np.mean((rms_norm >= 0.15) & (rms_raw >= 0.005))) if len(rms_raw) > 0 else 0.0

    curve: dict[str, Any] = {
        "stem": norm_name,
        "hopSec": round(hop_sec, 3),
        "durationSec": round(duration_sec, 3),
        "peakRms": round(peak_rms, 4),
        "activeRatio": round(active_ratio, 3),
        "rms": [round(float(v), 3) for v in rms_norm],
    }

    if norm_name in _ONSET_STEMS:
        curve["onsets"] = _detect_transient_onsets(y_low, sr_low, norm_name, peak_rms)
    if norm_name in _VOCAL_STEMS:
        curve.update(_extract_vocal_contour(y_low, sr_low, rms_raw, rms_norm, hop_sec, peak_rms))

    return curve


def _execute_stems_cpp(temp_dir: Path, source: Path, job_id: str, stem_type: str, audio_format: str = "flac"):
    """Fast-path native C++/GGML GGUF separation via stems.cpp when installed on worker."""
    binary, model_path = _resolve_stems_cpp()
    if binary is None or model_path is None:
        return None
    from acestep.audio_utils import read_audio_array, resample_audio

    work_dir = Path(tempfile.mkdtemp(prefix=f"stemscpp-{job_id}-", dir=str(temp_dir)))
    stems = {}
    paths = []
    stem_metrics: dict[str, Any] = {}
    stem_peaks: dict[str, Any] = {}
    try:
        subprocess.run(
            [str(binary), "-m", str(model_path), "-i", str(source), "-o", str(work_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=180,
        )
        produced = sorted(work_dir.glob("*.wav"))
        wanted = (
            ["vocals", "drums", "bass", "other", "instrumental"]
            if stem_type in ("all", None)
            else [stem_type]
        )
        matched_items = []
        for name in wanted:
            match = next((p for p in produced if name in p.stem.lower()), None)
            if match is not None and match.is_file():
                matched_items.append((name, match))

        def _encode_cpp_stem(item: tuple[str, Path]) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
            check_active_job_cancelled()
            name, match = item
            data, sr = read_audio_array(match, always_2d=True)
            if sr != 48000:
                data = resample_audio(data, sr, 48000, axis=0)
                sr = 48000
            clipped = np.clip(data, -1.0, 1.0)
            metrics = _compute_stem_metrics(name, clipped, sr, channels_first=False)
            peaks = _compute_stem_peaks(clipped, sr, channels_first=False)
            out_path = _write_stem_audio(temp_dir / f"{job_id}_{name}.wav", clipped, sr, audio_format)
            check_active_job_cancelled()
            return name, str(out_path), metrics, peaks

        if len(matched_items) > 1:
            ctx = contextvars.copy_context()
            with ThreadPoolExecutor(max_workers=min(5, len(matched_items))) as pool:
                written = list(pool.map(lambda it: ctx.copy().run(_encode_cpp_stem, it), matched_items))
        elif matched_items:
            written = [_encode_cpp_stem(matched_items[0])]
        else:
            written = []

        for name, out_str, metrics, peaks in written:
            stem_metrics[name] = metrics
            stem_peaks[name] = peaks
            paths.append(out_str)
            stems[name] = "/v1/audio?" + urllib.parse.urlencode({"path": out_str})
        if not stems:
            return None
        return {
            "task_id": job_id,
            "status": "ready",
            "stems": stems,
            "peaks": stem_peaks,
            "audio_paths": paths,
            "metas": {
                "caption": ",".join(stems),
                "separator": "stems_cpp_gguf",
                "stem_metrics": stem_metrics,
                "stem_peaks": stem_peaks,
            },
        }
    except Exception as exc:
        print(f"[Separate] stems.cpp fast-path failed: {exc}", file=sys.stderr)
        for path in paths:
            Path(path).unlink(missing_ok=True)
        return None
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _local_source(src: str, temp_dir: Path, store=None) -> Path:
    try:
        src, parsed = parse_audio_query_path(src, strict=True)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if parsed.scheme:
        raise HTTPException(400, "Unsupported source audio scheme")
    candidate = Path(src).resolve(strict=False)
    try:
        candidate.relative_to(temp_dir.resolve())
    except ValueError as exc:
        raise HTTPException(403, "Source audio is outside the audio directory") from exc
    if not candidate.is_file() and store is not None:
        restore_cached_audio(store, candidate)
    if not candidate.is_file():
        raise HTTPException(404, "Source audio file not found")
    if candidate.stat().st_size > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Source audio exceeds size limit")
    return candidate


def _load_stereo_tensor(source: Path) -> tuple[Any, int]:
    """Decode input audio to contiguous [2, T] float32 tensor without librosa/pydub."""
    from acestep.audio_utils import read_audio_array

    data, sr = read_audio_array(source, always_2d=True)
    wav = torch.from_numpy(data.T.copy())
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    return wav.contiguous(), int(sr)


def _roformer_chunk_starts(audio_length: int, chunk_size: int, step: int) -> list[int]:
    """Match MDXCSeparator._roformer_chunk_starts without repeating the tail chunk."""
    starts: list[int] = []
    for offset in range(0, audio_length, step):
        if offset + chunk_size >= audio_length:
            tail_start = max(audio_length - chunk_size, 0)
            if not starts or starts[-1] != tail_start:
                starts.append(tail_start)
            break
        starts.append(offset)
    return starts


def _enable_blackwell_flash_attention(model: Any) -> None:
    """Enable FlashAttention + cuDNN SDPA on sm_80+ GPUs (upstream attend.py hardcodes major==8, minor==0)."""
    if model is None or not torch.cuda.is_available():
        return
    try:
        props = torch.cuda.get_device_properties(torch.device("cuda"))
        if props.major < 8:
            return
        from audio_separator.separator.uvr_lib_v5.roformer.attend import FlashAttentionConfig

        fast_cfg = FlashAttentionConfig(True, True, True)
        for module in model.modules():
            if hasattr(module, "cuda_config") and getattr(module, "flash", False):
                module.cuda_config = fast_cfg
    except Exception as exc:
        print(f"[Separate] Warning: Blackwell FlashAttention setup skipped: {exc}", file=sys.stderr)


def _resolve_roformer_chunk_size(inst: Any, cfg: Any) -> int:
    """Resolve BS-RoFormer native chunk_size (preferring cfg.audio.chunk_size, e.g. 352800 = 8.0s)."""
    cfg_audio = getattr(cfg, "audio", None)
    cfg_chunk_size = int(getattr(cfg_audio, "chunk_size", None) or 0)
    if cfg_chunk_size > 0:
        return cfg_chunk_size
    cfg_model = getattr(cfg, "model", None)
    cfg_infer = getattr(cfg, "inference", None)
    stft_hop_len = int(
        getattr(cfg_model, "stft_hop_length", None)
        or getattr(cfg_audio, "hop_length", None)
        or 441
    )
    dim_t = int(getattr(cfg_infer, "dim_t", None) or getattr(inst, "segment_size", 256))
    return max(1, stft_hop_len * max(1, dim_t - 1))


def _run_roformer_batch(inst: Any, model: Any, batch: Any) -> Any:
    """Run one batched RoFormer forward pass in Blackwell BF16/FP16 autocast with regional-compile fallback."""
    use_autocast = (
        batch.device.type == "cuda"
        and not getattr(inst, "is_native_fp16", False)
        and hasattr(torch, "amp")
        and hasattr(torch.amp, "autocast")
    )
    amp_dtype = (
        torch.bfloat16
        if (use_autocast and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_autocast else contextlib.nullcontext()
    try:
        with amp_ctx:
            return model(batch)
    except Exception:
        if not getattr(inst, "is_torch_compiled", False):
            raise
        disable_fn = getattr(inst, "_disable_model_compilation", None)
        if callable(disable_fn):
            disable_fn()
        with amp_ctx:
            return model(batch)


def warmup_roformer_separator(separator: Any) -> None:
    """Run a 1-chunk dummy forward pass + GPU resample so cuFFT & FlashAttention plans are warm."""
    inst = getattr(separator, "model_instance", None)
    model = getattr(inst, "model_run", None) if inst is not None else None
    cfg = getattr(inst, "model_data_cfgdict", None) if inst is not None else None
    if inst is None or model is None or cfg is None or not getattr(inst, "is_roformer", False):
        return
    try:
        import torchaudio

        device = next(model.parameters()).device
        chunk_size = _resolve_roformer_chunk_size(inst, cfg)
        model_sr = int(getattr(getattr(cfg, "audio", None), "sample_rate", None) or 44100)
        with _ROFORMER_LOCK, torch.inference_mode():
            sep_stream = _get_sep_stream("roformer") if device.type == "cuda" else None
            stream_ctx = torch.cuda.stream(sep_stream) if sep_stream is not None else contextlib.nullcontext()
            _wait_current_stream(sep_stream)
            with stream_ctx:
                dummy = torch.zeros((1, 2, chunk_size), dtype=torch.float32, device=device)
                _ = _run_roformer_batch(inst, model, dummy)
                del dummy
                if model_sr != 48000:
                    wav48 = torch.zeros((2, 4800), dtype=torch.float32, device=device)
                    wav44 = torchaudio.functional.resample(wav48, 48000, model_sr)
                    _ = torchaudio.functional.resample(wav44, model_sr, 48000)
                    del wav48, wav44
            if sep_stream is not None:
                sep_stream.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize()
    except Exception as exc:
        print(f"[API Server] Warning: BS-RoFormer warmup pass skipped: {exc}")


def _tukey_cola_window(chunk_size: int, overlap_samples: int, device: Any) -> Any:
    """Build a symmetric constant-overlap-add Tukey window (w[k] + w[k - step] == 1.0)."""
    import math

    w = torch.ones(chunk_size, dtype=torch.float32, device=device)
    ov = min(chunk_size // 2, max(0, int(overlap_samples)))
    if ov <= 0:
        return w
    t = (torch.arange(ov, dtype=torch.float32, device=device) + 0.5) / ov
    w[:ov] = 0.5 * (1.0 - torch.cos(math.pi * t))
    w[chunk_size - ov :] = 0.5 * (1.0 + torch.cos(math.pi * t))
    return w


def _resolve_roformer_schedule(chunk_size: int, model_sr: int, device: Any) -> tuple[int, Any, bool]:
    """Return ``(step, window, is_tukey_cola)`` for BS-RoFormer chunked overlap-add.

    Defaults to a 1.0s constant-overlap-add Tukey window (``step = chunk_size - ov``,
    giving 30 chunks / 2 batches of 16 for a 210s track @ 8.0s chunks). Honors explicit
    ``ACESTEP_ROFORMER_OVERLAP`` divisor if explicitly configured.
    """
    explicit_overlap = (os.getenv("ACESTEP_ROFORMER_OVERLAP") or "").strip()
    if explicit_overlap:
        overlap = max(1, int(explicit_overlap))
        step = max(1, chunk_size // overlap)
        window = torch.hamming_window(chunk_size, periodic=False, dtype=torch.float32, device=device)
        return step, window, False
    overlap_sec = max(0.05, float(os.getenv("ACESTEP_ROFORMER_OVERLAP_SEC", "1.0")))
    ov = min(chunk_size // 2, max(1, int(round(overlap_sec * model_sr))))
    step = max(1, chunk_size - ov)
    window = _tukey_cola_window(chunk_size, ov, device=device)
    return step, window, True


def _run_roformer_gpu_batched(
    inst: Any,
    source: Path,
    stem_type: str,
    audio_format: str,
    *,
    capture_inst_44k: Optional[list[Any]] = None,
) -> dict[str, Any]:
    """Direct GPU-batched BS-RoFormer separation: GPU resample + batch_size=16 + GPU residual."""
    import math
    import torchaudio

    model = inst.model_run
    cfg = inst.model_data_cfgdict
    device = next(model.parameters()).device

    cfg_audio = getattr(cfg, "audio", None)
    cfg_train = getattr(cfg, "training", None)

    model_sr = int(getattr(cfg_audio, "sample_rate", None) or 44100)
    chunk_size = _resolve_roformer_chunk_size(inst, cfg)
    batch_size = max(
        1,
        int(os.getenv("ACESTEP_ROFORMER_BATCH_SIZE", "16" if device.type == "cuda" else "4")),
    )

    from acestep.audio_utils import read_audio_array

    data_tc, sr = read_audio_array(source, always_2d=True)
    check_active_job_cancelled()

    sep_stream = _get_sep_stream("roformer") if device.type == "cuda" else None
    stream_ctx = torch.cuda.stream(sep_stream) if sep_stream is not None else contextlib.nullcontext()
    _wait_current_stream(sep_stream)
    with torch.inference_mode(), stream_ctx:
        step, window, is_tukey = _resolve_roformer_schedule(chunk_size, model_sr, device)
        wav_gpu = torch.from_numpy(np.ascontiguousarray(data_tc, dtype=np.float32)).to(device=device, non_blocking=True)
        del data_tc
        if wav_gpu.ndim == 1:
            mix_gpu = wav_gpu.unsqueeze(0).repeat(2, 1)
        elif wav_gpu.shape[1] == 1:
            mix_gpu = wav_gpu.T.repeat(2, 1).contiguous()
        else:
            mix_gpu = wav_gpu[:, :2].T.contiguous()
        del wav_gpu
        if sr != model_sr:
            mix_44k = torchaudio.functional.resample(mix_gpu, sr, model_sr)
            del mix_gpu
        else:
            mix_44k = mix_gpu

        norm_thresh = float(getattr(inst, "normalization_threshold", 0.9) or 0.9)
        maxv = float(mix_44k.abs().max().item()) if mix_44k.numel() > 0 else 0.0
        scale = (norm_thresh / maxv) if (math.isfinite(maxv) and maxv > norm_thresh) else 1.0
        mix_in = mix_44k * scale if scale != 1.0 else mix_44k

        orig_len = int(mix_in.shape[-1])
        if orig_len < chunk_size:
            mix_padded = torch.nn.functional.pad(mix_in, (0, chunk_size - orig_len))
        else:
            mix_padded = mix_in
        padded_len = int(mix_padded.shape[-1])

        starts = _roformer_chunk_starts(padded_len, chunk_size, step)
        num_chunks = len(starts)
        ov = max(0, chunk_size - step) if is_tukey else 0
        if is_tukey and ov > 0:
            w_first = window.clone()
            w_first[:ov] = 1.0
            w_last = window.clone()
            w_last[chunk_size - ov :] = 1.0
            w_only = torch.ones(chunk_size, dtype=torch.float32, device=device)
        else:
            w_first = w_last = w_only = window

        result = torch.zeros((2, padded_len), dtype=torch.float32, device=device)
        counter = torch.zeros((1, padded_len), dtype=torch.float32, device=device)

        instruments = list(getattr(cfg_train, "instruments", None) or ["Vocals"])
        vocal_idx = next((i for i, n in enumerate(instruments) if "vocal" in str(n).lower()), 0)

        for b_start in range(0, num_chunks, batch_size):
            check_active_job_cancelled()
            batch_starts = starts[b_start : b_start + batch_size]
            batch = torch.stack([mix_padded[:, s : s + chunk_size] for s in batch_starts], dim=0)
            out = _run_roformer_batch(inst, model, batch)
            if out.ndim == 4:
                out = out[:, vocal_idx]
            out = out.float()
            for idx, s in enumerate(batch_starts):
                chunk_idx = b_start + idx
                if num_chunks == 1:
                    w = w_only
                elif chunk_idx == 0:
                    w = w_first
                elif chunk_idx == num_chunks - 1:
                    w = w_last
                else:
                    w = window
                safe_len = min(chunk_size, int(out.shape[-1]), padded_len - s)
                if safe_len > 0:
                    result[:, s : s + safe_len] += out[idx, :, :safe_len] * w[:safe_len]
                    counter[:, s : s + safe_len] += w[:safe_len]
            del batch, out

        vocals_44k = (result / counter.clamp_(min=1e-10))[:, :orig_len]
        if scale != 1.0:
            vocals_44k = vocals_44k / scale
        del result, counter, mix_padded
        if mix_in is not mix_44k:
            del mix_in

        target_names = (
            ["vocals"]
            if stem_type in ("vocals", "lead")
            else (["instrumental"] if stem_type == "instrumental" else ["vocals", "instrumental"])
        )
        raw_stems_44k: dict[str, Any] = {}
        if "vocals" in target_names:
            raw_stems_44k["vocals"] = vocals_44k
        if "instrumental" in target_names:
            raw_stems_44k["instrumental"] = mix_44k - vocals_44k
            if capture_inst_44k is not None:
                capture_inst_44k.append((raw_stems_44k["instrumental"].detach(), model_sr))
        del mix_44k
        if "vocals" not in raw_stems_44k:
            del vocals_44k

        fmt = (audio_format or "wav").lower()
        cpu_stems: dict[str, Any] = {}
        ordered_tensors = [raw_stems_44k.pop(name) for name in target_names]
        if model_sr != 48000 and len(ordered_tensors) > 1:
            stacked_44k = torch.stack(ordered_tensors, dim=0)
            del ordered_tensors
            stacked_48k = torchaudio.functional.resample(stacked_44k, model_sr, 48000)
            del stacked_44k
            resampled_list = [stacked_48k[idx] for idx in range(len(target_names))]
            del stacked_48k
        else:
            resampled_list = []
            for stem_t in ordered_tensors:
                if model_sr != 48000:
                    resampled_list.append(torchaudio.functional.resample(stem_t, model_sr, 48000))
                else:
                    resampled_list.append(stem_t)
            del ordered_tensors

        for name, stem_48k in zip(target_names, resampled_list):
            check_active_job_cancelled()
            stem_48k = stem_48k.clamp(-1.0, 1.0)
            if fmt in ("wav", "wav16"):
                cpu_stems[name] = (stem_48k.T.contiguous() * 32767.0).round().to(torch.int16).cpu().numpy()
            else:
                cpu_stems[name] = stem_48k.T.contiguous().cpu().numpy()
            del stem_48k
        if sep_stream is not None:
            sep_stream.synchronize()
        return cpu_stems


def _write_roformer_cpu_stems(
    temp_dir: Path,
    job_id: str,
    cpu_stems: dict[str, Any],
    audio_format: str,
) -> dict[str, Any]:
    """Compute metrics/peaks and encode GPU-separated BS-RoFormer CPU stem arrays concurrently."""
    paths: list[str] = []
    stems: dict[str, str] = {}
    items = list(cpu_stems.items())

    def _write_direct(item: tuple[str, Any]) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
        check_active_job_cancelled()
        name, arr = item
        metrics = _compute_stem_metrics(name, arr, 48000, channels_first=False)
        peaks = _compute_stem_peaks(arr, 48000, channels_first=False)
        out_path = _write_stem_audio(temp_dir / f"{job_id}_{name}.wav", arr, 48000, audio_format)
        check_active_job_cancelled()
        return name, str(out_path), metrics, peaks

    try:
        if len(items) > 1:
            ctx = contextvars.copy_context()
            with ThreadPoolExecutor(max_workers=len(items)) as pool:
                written = list(pool.map(lambda it: ctx.copy().run(_write_direct, it), items))
        elif items:
            written = [_write_direct(items[0])]
        else:
            written = []
        stem_metrics: dict[str, Any] = {}
        stem_peaks: dict[str, Any] = {}
        for name, out_str, metrics, peaks in written:
            paths.append(out_str)
            stems[name] = "/v1/audio?" + urllib.parse.urlencode({"path": out_str})
            stem_metrics[name] = metrics
            stem_peaks[name] = peaks
        return {
            "task_id": job_id,
            "status": "ready",
            "stems": stems,
            "peaks": stem_peaks,
            "audio_paths": paths,
            "metas": {
                "caption": ",".join(stems),
                "separator": "bs_roformer",
                "stem_metrics": stem_metrics,
                "stem_peaks": stem_peaks,
            },
        }
    except BaseException:
        for path in paths:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError as unlink_exc:
                print(f"[Separate] Warning: failed to clean partial stem {path}: {unlink_exc}", file=sys.stderr)
        raise


def _execute_bs_roformer(temp_dir: Path, source: Path, job_id: str, stem_type: str, audio_format: str = "flac"):
    """Run GPU-resident BS-RoFormer ep.317 (12.98 dB vocal SDR) with direct GPU batching."""
    import torchaudio
    from acestep.audio_utils import read_audio_array

    model_dir = _default_roformer_dir()
    model_dir.mkdir(parents=True, exist_ok=True)
    model_file = os.getenv("ACESTEP_ROFORMER_MODEL", "model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    single = "Vocals" if stem_type in ("vocals", "lead") else ("Instrumental" if stem_type == "instrumental" else None)
    stems = {}
    paths = []
    work_dir: Optional[Path] = None
    try:
        cpu_stems: Optional[dict[str, Any]] = None
        output_files: list[str] = []
        with _cancellable_lock(_ROFORMER_LOCK):
            check_active_job_cancelled()
            separator = get_roformer_separator(model_dir, model_file, temp_dir, single)
            inst = getattr(separator, "model_instance", None)
            if (
                inst is not None
                and getattr(inst, "is_roformer", False)
                and getattr(inst, "model_run", None) is not None
                and getattr(inst, "model_data_cfgdict", None) is not None
            ):
                cpu_stems = _run_roformer_gpu_batched(inst, source, stem_type, audio_format)
            else:
                work_dir = Path(tempfile.mkdtemp(prefix=f"roformer-{job_id}-", dir=str(temp_dir)))
                separator.output_dir = str(work_dir)
                output_files = separator.separate(str(source))
        check_active_job_cancelled()

        if cpu_stems is not None:
            return _write_roformer_cpu_stems(temp_dir, job_id, cpu_stems, audio_format)
        else:
            assert work_dir is not None
            produced = [Path(p) if Path(p).is_absolute() else (work_dir / p) for p in output_files]
            target_names = (
                ["vocals"]
                if stem_type in ("vocals", "lead")
                else (["instrumental"] if stem_type == "instrumental" else ["vocals", "instrumental"])
            )
            matched_items = []
            for name in target_names:
                match = next((p for p in produced if name in p.name.lower()), produced[0] if len(produced) == 1 else None)
                if match is None or not match.is_file():
                    raise RuntimeError(f"BS-RoFormer did not produce {name}")
                matched_items.append((name, match))

            def _convert_and_write(item: tuple[str, Path]) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
                check_active_job_cancelled()
                name, match = item
                data, sr = read_audio_array(match, always_2d=True)
                if sr != 48000:
                    wav = torchaudio.functional.resample(torch.from_numpy(data.T), sr, 48000)
                    data = wav.clamp(-1.0, 1.0).numpy().T
                else:
                    data = data.clip(-1.0, 1.0)
                metrics = _compute_stem_metrics(name, data, 48000, channels_first=False)
                peaks = _compute_stem_peaks(data, 48000, channels_first=False)
                out_path = _write_stem_audio(temp_dir / f"{job_id}_{name}.wav", data, 48000, audio_format)
                check_active_job_cancelled()
                return name, str(out_path), metrics, peaks

            if len(matched_items) > 1:
                ctx = contextvars.copy_context()
                with ThreadPoolExecutor(max_workers=len(matched_items)) as pool:
                    written = list(pool.map(lambda it: ctx.copy().run(_convert_and_write, it), matched_items))
            else:
                written = [_convert_and_write(matched_items[0])]

        stem_metrics: dict[str, Any] = {}
        stem_peaks: dict[str, Any] = {}
        for name, out_str, metrics, peaks in written:
            paths.append(out_str)
            stems[name] = "/v1/audio?" + urllib.parse.urlencode({"path": out_str})
            stem_metrics[name] = metrics
            stem_peaks[name] = peaks
        return {
            "task_id": job_id,
            "status": "ready",
            "stems": stems,
            "peaks": stem_peaks,
            "audio_paths": paths,
            "metas": {
                "caption": ",".join(stems),
                "separator": "bs_roformer",
                "stem_metrics": stem_metrics,
                "stem_peaks": stem_peaks,
            },
        }
    except BaseException:
        for path in paths:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError as unlink_exc:
                print(f"[Separate] Warning: failed to clean partial stem {path}: {unlink_exc}", file=sys.stderr)
        raise
    finally:
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)


def _execute_duality_kara2(
    temp_dir: Path,
    source: Path,
    job_id: str,
    stem_type: str,
    audio_format: str = "flac",
) -> dict[str, Any]:
    """H3: Permanently hard-blocked — never invokes tainted duality-kara2."""
    _ = (temp_dir, source, job_id, stem_type, audio_format)
    _assert_model_allowed("duality_kara2")
    raise HTTPException(503, "Requested separation model is disabled")


_TorchModule = getattr(getattr(torch, "nn", None), "Module", object)


def _bs_roformer_band_widths(n_freqs: int, max_bands: int = 62) -> tuple[int, ...]:
    total = int(n_freqs)
    if total <= 0:
        raise ValueError(f"n_freqs must be positive, got {n_freqs}")
    n_bands = max(4, min(int(max_bands), total))
    rem = total - n_bands
    if rem == 0:
        return tuple([1] * n_bands)
    weights = np.array([((i + 0.5) / float(n_bands)) ** 2.15 for i in range(n_bands)], dtype=np.float64)
    weights = weights / float(weights.sum())
    exact = weights * float(rem)
    extras = np.floor(exact).astype(np.int64)
    deficit = int(rem - int(extras.sum()))
    if deficit > 0:
        frac_order = np.argsort(-(exact - extras))
        extras[frac_order[:deficit]] += 1
    return tuple(int(1 + e) for e in extras.tolist())


class _RMSNorm(_TorchModule):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


def _apply_rope_1d(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    seq_len, head_dim = int(q.shape[-2]), int(q.shape[-1])
    half = head_dim // 2
    if half == 0:
        return q, k
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / float(half)))
    pos = torch.arange(seq_len, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(q.dtype)[None, None, :, :]
    sin = freqs.sin().to(q.dtype)[None, None, :, :]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., :half]
        x2 = x[..., half : 2 * half]
        y = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return torch.cat([y, x[..., 2 * half :]], dim=-1) if head_dim > 2 * half else y

    return _rot(q), _rot(k)


class _RoFormerBlock(_TorchModule):
    def __init__(self, dim: int, heads: int = 8, ff_mult: int = 4) -> None:
        super().__init__()
        self.heads = int(heads)
        self.head_dim = dim // self.heads
        self.norm1 = _RMSNorm(dim)
        self.qkv = torch.nn.Linear(dim, dim * 3, bias=False)
        self.proj = torch.nn.Linear(dim, dim, bias=False)
        self.norm2 = _RMSNorm(dim)
        hidden = dim * int(ff_mult)
        self.ff_in = torch.nn.Linear(dim, hidden * 2, bias=False)
        self.ff_out = torch.nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, seq_len, dim = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(n, seq_len, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = _apply_rope_1d(qkv[0], qkv[1])
        attn = torch.nn.functional.scaled_dot_product_attention(q, k, qkv[2], is_causal=False)
        x = x + self.proj(attn.transpose(1, 2).reshape(n, seq_len, dim))
        u, gate = self.ff_in(self.norm2(x)).chunk(2, dim=-1)
        return x + self.ff_out(u * torch.nn.functional.silu(gate))


class _AxialRoFormerLayer(_TorchModule):
    def __init__(self, dim: int, heads: int = 8, ff_mult: int = 4) -> None:
        super().__init__()
        self.time_block = _RoFormerBlock(dim, heads=heads, ff_mult=ff_mult)
        self.freq_block = _RoFormerBlock(dim, heads=heads, ff_mult=ff_mult)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, k_bands, d = x.shape
        xt = self.time_block(x.permute(0, 2, 1, 3).reshape(b * k_bands, t, d)).reshape(b, k_bands, t, d).permute(0, 2, 1, 3)
        return self.freq_block(xt.reshape(b * t, k_bands, d)).reshape(b, t, k_bands, d)


class _BandMaskEstimator(_TorchModule):
    def __init__(self, dim: int, out_dim: int, *, use_glu: bool = True) -> None:
        super().__init__()
        self.use_glu = bool(use_glu)
        self.norm = _RMSNorm(dim)
        self.fc1 = torch.nn.Linear(dim, dim * 2 if self.use_glu else dim)
        self.fc2 = torch.nn.Linear(dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        if self.use_glu:
            u, gate = self.fc1(h).chunk(2, dim=-1)
            return self.fc2(u * torch.nn.functional.silu(gate))
        return self.fc2(torch.nn.functional.silu(self.fc1(h)))


class BSRoFormerSeparator(_TorchModule):
    """Commercial-clean MIT Band-Split RoFormer separator (1:1 architecture match with worker/retrain/msst.py)."""

    supports_mimo_refine = True

    def __init__(
        self,
        n_stems: int,
        n_fft: int = 2048,
        hop_length: int = 512,
        dim: int = 512,
        depth: int = 12,
        heads: int = 8,
        max_bands: int = 62,
        enable_onset_head: bool = False,
        ff_mult: int = 4,
        mask_glu: bool = True,
        chunk_samples: int = 48000 * 8,
    ) -> None:
        super().__init__()
        self.n_stems = int(n_stems)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_freqs = self.n_fft // 2 + 1
        self.dim = int(dim)
        self.depth = int(depth)
        self.heads = int(heads)
        self.ff_mult = int(ff_mult)
        self.max_bands = int(max_bands)
        self.mask_glu = bool(mask_glu)
        self.enable_onset_head = bool(enable_onset_head)
        self.chunk_samples = int(chunk_samples)
        self.band_widths = _bs_roformer_band_widths(self.n_freqs, max_bands=self.max_bands)
        self.n_bands = len(self.band_widths)
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)
        self.band_in = torch.nn.ModuleList(
            [torch.nn.Sequential(_RMSNorm(bw * 4), torch.nn.Linear(bw * 4, self.dim)) for bw in self.band_widths]
        )
        self.layers = torch.nn.ModuleList(
            [_AxialRoFormerLayer(self.dim, heads=self.heads, ff_mult=self.ff_mult) for _ in range(max(1, self.depth))]
        )
        self.final_norm = _RMSNorm(self.dim)
        self.mask_estimators = torch.nn.ModuleList(
            [
                _BandMaskEstimator(self.dim, self.n_stems * bw * 4, use_glu=self.mask_glu)
                for bw in self.band_widths
            ]
        )
        if self.enable_onset_head:
            self.onset_conv = torch.nn.Sequential(
                torch.nn.Conv1d(self.dim, self.dim, kernel_size=3, padding=1),
                torch.nn.SiLU(),
                torch.nn.Conv1d(self.dim, self.dim, kernel_size=3, padding=1),
                torch.nn.SiLU(),
            )
            self.onset_logits_proj = torch.nn.Conv1d(self.dim, self.n_stems, kernel_size=1)
            self.onset_velocity_proj = torch.nn.Conv1d(self.dim, self.n_stems, kernel_size=1)
            self.onset_stem_proj = torch.nn.Conv1d(self.n_stems * 3, self.dim, kernel_size=3, padding=1)
            torch.nn.init.zeros_(self.onset_stem_proj.weight)
            torch.nn.init.zeros_(self.onset_stem_proj.bias)
        else:
            self.onset_conv = None
            self.onset_logits_proj = None
            self.onset_velocity_proj = None
            self.onset_stem_proj = None

    @staticmethod
    def _extract_stem_onset_features(
        out_r: torch.Tensor,
        out_i: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        mag_f = torch.sqrt(out_r.detach().float().pow(2) + out_i.detach().float().pow(2) + 1e-8).mean(dim=2)
        log_e = torch.log1p(mag_f.pow(2).mean(dim=2).sqrt() * 10.0)
        log_spec = torch.log1p(mag_f * 10.0)
        spec_flux = torch.nn.functional.pad(
            torch.nn.functional.relu(log_spec[..., 1:] - log_spec[..., :-1]).mean(dim=2),
            (1, 0),
        )
        e_jump = torch.nn.functional.pad(
            torch.nn.functional.relu(log_e[..., 1:] - log_e[..., :-1]),
            (1, 0),
        )
        return torch.cat([log_e, spec_flux, e_jump], dim=1).to(dtype=dtype)

    def forward_with_onsets(
        self,
        wav: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        b, c, t_len = wav.shape
        flat = wav.reshape(b * c, t_len).float()
        spec = torch.stft(
            flat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window.to(device=wav.device, dtype=torch.float32),
            return_complex=True,
        )
        f_bins, tf = int(spec.shape[-2]), int(spec.shape[-1])
        ri = torch.view_as_real(spec).reshape(b, c, f_bins, tf, 2).permute(0, 3, 2, 1, 4).to(wav.dtype)
        ri_flat = ri.reshape(b, tf, f_bins, 4)
        band_tokens = []
        offset = 0
        for bw, proj in zip(self.band_widths, self.band_in):
            band_tokens.append(proj(ri_flat[:, :, offset : offset + bw, :].reshape(b, tf, bw * 4)))
            offset += bw
        h = torch.stack(band_tokens, dim=2)
        for layer in self.layers:
            h = layer(h)
        h = self.final_norm(h)
        mask_bands = [
            est(h[:, :, bi, :]).reshape(b, tf, self.n_stems, bw, 2, 2)
            for bi, (bw, est) in enumerate(zip(self.band_widths, self.mask_estimators))
        ]
        masks = torch.cat(mask_bands, dim=3)
        src = ri.unsqueeze(2)
        mr, mi = masks[..., 0], masks[..., 1]
        sr_t, si_t = src[..., 0], src[..., 1]
        out_r = (mr * sr_t - mi * si_t).permute(0, 2, 4, 3, 1).contiguous()
        out_i = (mr * si_t + mi * sr_t).permute(0, 2, 4, 3, 1).contiguous()
        out_c = torch.complex(out_r.float(), out_i.float()).reshape(b * self.n_stems * 2, f_bins, tf)
        out_wav = torch.istft(
            out_c,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window.to(device=wav.device, dtype=torch.float32),
            length=t_len,
        ).reshape(b, self.n_stems, 2, t_len)
        if not self.enable_onset_head or self.onset_conv is None:
            return out_wav, None, None
        temporal = h.mean(dim=2).transpose(1, 2).contiguous()
        if self.onset_stem_proj is not None:
            temporal = temporal + self.onset_stem_proj(
                self._extract_stem_onset_features(out_r, out_i, dtype=h.dtype)
            )
        feat = self.onset_conv(temporal)
        return out_wav, self.onset_logits_proj(feat), torch.sigmoid(self.onset_velocity_proj(feat))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        out_wav, _, _ = self.forward_with_onsets(wav)
        return out_wav


_extract_stem_onset_features = BSRoFormerSeparator._extract_stem_onset_features


def resolve_msst_checkpoint_path(mode: str, *, model_dir: Optional[Path] = None) -> Path:
    """Resolve canonical Gate 4 MSST checkpoint path: `<msst_dir>/<mode>/latest/<filename>`."""
    if mode not in _MSST_MODE_CONFIG:
        raise ValueError(f"Unsupported MSST/MIMO mode: {mode}")
    cfg = _MSST_MODE_CONFIG[mode]
    resolved_dir = Path(model_dir) if model_dir is not None else _default_msst_dir()
    return resolved_dir / mode / "latest" / cfg["filename"]


def get_msst_separator(mode: str, *, model_dir: Optional[Path] = None, manifest_path: Optional[Path] = None) -> Any:
    """Load and cache a Gate-4-verified clean-room MIT BSRoFormer MSST/MIMO separator checkpoint."""
    if mode not in _MSST_MODE_CONFIG:
        raise ValueError(f"Unsupported MSST/MIMO mode: {mode}")
    cfg = _MSST_MODE_CONFIG[mode]
    ckpt_path = resolve_msst_checkpoint_path(mode, model_dir=model_dir)
    with _cancellable_lock(_msst_lock(mode)):
        cached = _msst_models.get(mode)
        if cached is not None:
            return cached
        verify_clean_room_checkpoint(cfg["model_id"], ckpt_path, manifest_path=manifest_path)
        from safetensors.torch import load_file

        state = load_file(str(ckpt_path), device="cpu")
        meta_path = ckpt_path.with_suffix(".json")
        arch_cfg = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        n_stems = len(cfg["stems"])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = BSRoFormerSeparator(
            n_stems=n_stems,
            n_fft=int(arch_cfg.get("n_fft", 2048)),
            hop_length=int(arch_cfg.get("hop_length", 512)),
            dim=int(arch_cfg.get("dim", 512 if mode == "6stem" else 384)),
            depth=int(arch_cfg.get("depth", 12 if mode in ("6stem", "drum_kit") else 10)),
            heads=int(arch_cfg.get("heads", 8)),
            max_bands=int(arch_cfg.get("max_bands", 62)),
            enable_onset_head=bool(arch_cfg.get("enable_onset_head", mode == "drum_kit")),
            ff_mult=int(arch_cfg.get("ff_mult", 4)),
            mask_glu=bool(arch_cfg.get("mask_glu", True)),
            chunk_samples=int(arch_cfg.get("chunk_samples", 48000 * 8)),
        ).to(device).eval()
        model.load_state_dict(state, strict=True)
        _msst_models[mode] = model
        return model


def warmup_msst_separator(mode: str) -> None:
    """Load and run a 2s stereo dummy pass through clean-room MSST so weights & CUDA kernels are hot at boot."""
    if mode not in _MSST_MODE_CONFIG:
        raise ValueError(f"Unsupported MSST/MIMO mode: {mode}")
    with _msst_lock(mode):
        model = get_msst_separator(mode)
        params_fn = getattr(model, "parameters", None)
        first_param = next(iter(params_fn()), None) if callable(params_fn) else None
        device = (
            getattr(first_param, "device", None)
            if first_param is not None
            else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        )
        if device is None:
            device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        is_cuda = getattr(device, "type", str(device)) == "cuda"
        msst_stream = _get_sep_stream(mode) if is_cuda else None
        stream_ctx = torch.cuda.stream(msst_stream) if msst_stream is not None else contextlib.nullcontext()
        use_amp = is_cuda and hasattr(torch, "amp") and hasattr(torch.amp, "autocast")
        use_bf16 = (
            use_amp
            and hasattr(torch.cuda, "is_bf16_supported")
            and bool(torch.cuda.is_bf16_supported())
        )
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()
        dummy_len = 48000 * 2
        _wait_current_stream(msst_stream)
        with torch.inference_mode(), stream_ctx, amp_ctx:
            dummy = torch.zeros((1, 2, dummy_len), dtype=torch.float32, device=device)
            if (
                mode == "drum_kit"
                and bool(getattr(model, "enable_onset_head", False))
                and callable(getattr(model, "forward_with_onsets", None))
            ):
                _ = model.forward_with_onsets(dummy)
            else:
                _ = model(dummy)
            del dummy
        if msst_stream is not None:
            msst_stream.synchronize()
        elif is_cuda and hasattr(torch.cuda, "synchronize"):
            torch.cuda.synchronize()
        print(
            f"[Separate] Clean-room MSST '{mode}' warmed up on {device} "
            f"(amp={'bf16' if use_bf16 else ('fp16' if use_amp else 'fp32')})",
            flush=True,
        )


def _execute_msst_mimo(
    temp_dir: Path,
    source: Path,
    job_id: str,
    stem_type: str,
    mode: str,
    audio_format: str = "flac",
    mimo_passes: int = 2,
) -> dict[str, Any]:
    """Run clean-room MIT MSST + iterative Sony MIMO separation (<10s 1-pass / <14s 2-pass)."""
    if mode not in _MSST_MODE_CONFIG:
        raise ValueError(f"Unsupported MSST/MIMO mode: {mode}")
    cfg = _MSST_MODE_CONFIG[mode]
    stem_names: tuple[str, ...] = cfg["stems"]
    residual_stem: Optional[str] = cfg["residual_stem"]

    wav_t, sr = _load_stereo_tensor(source)
    check_active_job_cancelled()
    mix_np = wav_t.numpy()
    if sr != 48000:
        from acestep.audio_utils import resample_audio

        mix_np = resample_audio(mix_np, sr, 48000, axis=-1)
        sr = 48000

    with _cancellable_lock(_msst_lock(mode)):
        check_active_job_cancelled()
        model = get_msst_separator(mode)
        device = next(model.parameters()).device if hasattr(model, "parameters") else torch.device("cpu")
        msst_stream = _get_sep_stream(mode) if device.type == "cuda" else None
        use_bf16 = device.type == "cuda" and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
        use_amp = device.type == "cuda" and hasattr(torch, "amp") and hasattr(torch.amp, "autocast")
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

        def _stream_ctx():
            return torch.cuda.stream(msst_stream) if msst_stream is not None else contextlib.nullcontext()

        def _amp_ctx():
            return torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()

        batch_size = max(1, int(os.getenv("ACESTEP_MSST_BATCH_SIZE", "8" if device.type == "cuda" else "4")))
        chunk_len = int(getattr(model, "chunk_samples", 48000 * 8))
        step = max(1, chunk_len - 48000)  # 1s COLA overlap
        total_len = int(mix_np.shape[-1])
        starts = _roformer_chunk_starts(total_len, chunk_len, step)
        _wait_current_stream(msst_stream)
        with _stream_ctx():
            win = _tukey_cola_window(chunk_len, chunk_len - step, device=device)

        hop_length = int(getattr(model, "hop_length", 512))
        has_neural_onsets = (
            mode == "drum_kit"
            and bool(getattr(model, "enable_onset_head", False))
            and callable(getattr(model, "forward_with_onsets", None))
        )
        onset_probs_np: Optional[Any] = None
        onset_vel_np: Optional[Any] = None

        def _forward_chunks(inp_np: Any, *, collect_onsets: bool = False) -> dict[str, Any]:
            nonlocal onset_probs_np, onset_vel_np
            _wait_current_stream(msst_stream)
            with torch.inference_mode(), _stream_ctx(), _amp_ctx():
                inp_t = torch.from_numpy(np.ascontiguousarray(inp_np, dtype=np.float32)).to(device=device, non_blocking=True)
                accum = {name: torch.zeros((2, total_len), device=device, dtype=torch.float32) for name in stem_names}
                weights = torch.zeros(total_len, device=device, dtype=torch.float32)
                total_frames = (total_len // max(1, hop_length)) + 1
                onset_prob_acc = (
                    torch.zeros((len(stem_names), total_frames), device=device, dtype=torch.float32)
                    if collect_onsets
                    else None
                )
                onset_vel_acc = (
                    torch.zeros((len(stem_names), total_frames), device=device, dtype=torch.float32)
                    if collect_onsets
                    else None
                )
                onset_w_acc = (
                    torch.zeros(total_frames, device=device, dtype=torch.float32)
                    if collect_onsets
                    else None
                )
                for b_start in range(0, len(starts), batch_size):
                    check_active_job_cancelled()
                    batch_starts = starts[b_start : b_start + batch_size]
                    chunks = []
                    lens = []
                    for s0 in batch_starts:
                        s1 = min(total_len, s0 + chunk_len)
                        seg = inp_t[:, s0:s1]
                        if seg.shape[-1] < chunk_len:
                            seg = torch.nn.functional.pad(seg, (0, chunk_len - seg.shape[-1]))
                        chunks.append(seg)
                        lens.append(s1 - s0)
                    batch_t = torch.stack(chunks, dim=0)  # [B, 2, chunk_len]
                    if collect_onsets:
                        pred, onset_logits_b, onset_vel_b = model.forward_with_onsets(batch_t)
                    else:
                        pred = model(batch_t)  # dict[str, [B, 2, L]] or tensor [B, K, 2, L]
                        onset_logits_b, onset_vel_b = None, None
                    for bi, (s0, valid_len) in enumerate(zip(batch_starts, lens)):
                        w = win[:valid_len]
                        weights[s0 : s0 + valid_len] += w
                        for ki, name in enumerate(stem_names):
                            p_i = pred[name][bi, :, :valid_len] if isinstance(pred, dict) else pred[bi, ki, :, :valid_len]
                            accum[name][:, s0 : s0 + valid_len] += p_i.float() * w.unsqueeze(0)
                        if (
                            collect_onsets
                            and onset_logits_b is not None
                            and onset_vel_b is not None
                            and onset_prob_acc is not None
                            and onset_vel_acc is not None
                            and onset_w_acc is not None
                        ):
                            f0 = s0 // max(1, hop_length)
                            tf_valid = min(
                                int(onset_logits_b.shape[-1]),
                                (valid_len // max(1, hop_length)) + 1,
                                total_frames - f0,
                            )
                            if tf_valid > 0:
                                fw_idx = torch.clamp(
                                    torch.arange(tf_valid, device=device) * hop_length,
                                    max=max(0, valid_len - 1),
                                )
                                fw = w[fw_idx]
                                p_o = torch.sigmoid(onset_logits_b[bi, :, :tf_valid].float())
                                v_o = onset_vel_b[bi, :, :tf_valid].float()
                                onset_prob_acc[:, f0 : f0 + tf_valid] += p_o * fw.unsqueeze(0)
                                onset_vel_acc[:, f0 : f0 + tf_valid] += v_o * fw.unsqueeze(0)
                                onset_w_acc[f0 : f0 + tf_valid] += fw
                weights = weights.clamp_min(1e-8).unsqueeze(0)
                if collect_onsets and onset_prob_acc is not None and onset_vel_acc is not None and onset_w_acc is not None:
                    ow = onset_w_acc.clamp_min(1e-8).unsqueeze(0)
                    onset_probs_np = (onset_prob_acc / ow).cpu().numpy()
                    onset_vel_np = (onset_vel_acc / ow).cpu().numpy()
                out_map = {name: (accum[name] / weights).cpu().numpy() for name in stem_names}
            if msst_stream is not None:
                msst_stream.synchronize()
            return out_map

        raw_stems = _forward_chunks(mix_np, collect_onsets=has_neural_onsets)

        def _mimo_refine(prev_stems: dict[str, Any], residual: Any, _pass_idx: int) -> dict[str, Any]:
            if not getattr(model, "supports_mimo_refine", False):
                return prev_stems
            res_deltas = _forward_chunks(residual)
            return {name: prev_stems[name] + res_deltas[name] for name in stem_names}

        projected, null_db = mimo_iterative_project(
            mix_np,
            raw_stems,
            passes=mimo_passes,
            residual_stem=residual_stem,
            refine_fn=_mimo_refine,
            cancel_check=check_active_job_cancelled,
        )
    check_active_job_cancelled()

    all_names = list(stem_names) + ([residual_stem] if residual_stem else [])
    effective_stem = (
        "vocals"
        if stem_type == "lead" and "lead" not in all_names and "vocals" in all_names
        else stem_type
    )
    if mode == "6stem" and effective_stem == "instrumental" and "vocals" in projected:
        instrumental_np = np.ascontiguousarray(
            mix_np.astype(np.float64) - projected["vocals"].astype(np.float64),
            dtype=np.float32,
        )
        items = [("instrumental", instrumental_np)]
    else:
        wanted = all_names if effective_stem in ("all", None) else [effective_stem]
        items = [(name, projected[name]) for name in wanted if name in projected]
    if not items:
        raise RuntimeError(f"MSST/MIMO mode '{mode}' does not produce stem_type='{stem_type}'")

    midi_onsets: Optional[list[dict[str, Any]]] = None
    if mode == "drum_kit":
        n_onset_frames = (
            int(onset_probs_np.shape[-1])
            if onset_probs_np is not None
            else (int(mix_np.shape[-1]) // max(1, hop_length)) + 1
        )
        stem_probs_np, stem_vel_np = extract_separated_stem_drum_onsets(
            projected,
            stem_names=stem_names,
            sample_rate=sr,
            hop_length=hop_length,
            n_frames=n_onset_frames,
        )
        fused_probs_np = onset_probs_np
        fused_vel_np = onset_vel_np
        if stem_probs_np is not None and stem_vel_np is not None:
            if fused_probs_np is not None and fused_vel_np is not None:
                use_stem = stem_probs_np > fused_probs_np
                fused_probs_np = np.where(use_stem, stem_probs_np, fused_probs_np)
                fused_vel_np = np.where(use_stem, stem_vel_np, fused_vel_np)
            else:
                fused_probs_np = stem_probs_np
                fused_vel_np = stem_vel_np
        if fused_probs_np is not None and fused_vel_np is not None:
            midi_onsets = decode_neural_drum_onsets(
                fused_probs_np,
                fused_vel_np,
                sample_rate=sr,
                hop_length=hop_length,
                stem_names=stem_names,
                cancel_check=check_active_job_cancelled,
            )

    paths: list[str] = []
    stems: dict[str, str] = {}

    def _write_one(item: tuple[str, Any]) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
        check_active_job_cancelled()
        name, arr = item
        clipped = np.clip(arr, -1.0, 1.0).T
        metrics = _compute_stem_metrics(name, clipped, sr, channels_first=False)
        peaks = _compute_stem_peaks(clipped, sr, channels_first=False)
        out_path = _write_stem_audio(temp_dir / f"{job_id}_{name}.wav", clipped, sr, audio_format)
        check_active_job_cancelled()
        return name, str(out_path), metrics, peaks

    try:
        if len(items) > 1:
            ctx = contextvars.copy_context()
            with ThreadPoolExecutor(max_workers=min(6, len(items))) as pool:
                written = list(pool.map(lambda it: ctx.copy().run(_write_one, it), items))
        else:
            written = [_write_one(items[0])]
        stem_metrics: dict[str, Any] = {}
        stem_peaks: dict[str, Any] = {}
        for name, out_str, metrics, peaks in written:
            paths.append(out_str)
            stems[name] = "/v1/audio?" + urllib.parse.urlencode({"path": out_str})
            stem_metrics[name] = metrics
            stem_peaks[name] = peaks
        metas: dict[str, Any] = {
            "caption": ",".join(stems),
            "separator": f"msst_mimo_{mode}",
            "mimo_passes": int(mimo_passes),
            "residual_null_db": null_db,
            "stem_metrics": stem_metrics,
            "stem_peaks": stem_peaks,
        }
        if midi_onsets is not None:
            metas["midi_onsets"] = midi_onsets
        return {
            "task_id": job_id,
            "status": "ready",
            "stems": stems,
            "peaks": stem_peaks,
            "audio_paths": paths,
            "metas": metas,
        }
    except BaseException:
        for path in paths:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError as unlink_exc:
                print(f"[Separate] Warning: failed to clean partial MSST stem {path}: {unlink_exc}", file=sys.stderr)
        raise


def _demucs_submodel_types() -> tuple[type, ...]:
    """Return tuple of valid container types for BagOfModels.models (incl. torch.nn.ModuleList)."""
    nn_mod = getattr(torch, "nn", None)
    module_list_cls = getattr(nn_mod, "ModuleList", None)
    if isinstance(module_list_cls, type):
        return (list, tuple, module_list_cls)
    return (list, tuple)


def _has_direct_demucs_model(separator: Any) -> bool:
    """Return True when *separator* exposes a callable HTDemucs or BagOfModels with explicit sources."""
    raw_model = getattr(separator, "_model", None)
    if raw_model is None:
        return False
    shifts = getattr(separator, "_shifts", 0)
    if isinstance(shifts, int) and not isinstance(shifts, bool) and shifts > 0:
        return False
    sources = getattr(raw_model, "sources", None)
    if not isinstance(sources, (list, tuple)) or not sources:
        return False
    if not all(isinstance(s, str) and s for s in sources):
        return False
    sub_models = getattr(raw_model, "models", None)
    if isinstance(sub_models, _demucs_submodel_types()):
        return len(sub_models) > 0 and all(callable(m) for m in sub_models)
    return callable(raw_model)


def _separate_demucs_gpu_batched(separator: Any, wav: Any, sr: int) -> dict[str, Any]:
    """Batched GPU HTDemucs separation with exact triangular COLA overlap-add and DC conservation."""
    raw_model = separator._model
    sources = list(raw_model.sources)
    n_sources = len(sources)
    raw_sub_models = getattr(raw_model, "models", None)
    sub_models = (
        list(raw_sub_models)
        if isinstance(raw_sub_models, _demucs_submodel_types()) and len(raw_sub_models) > 0
        else [raw_model]
    )
    raw_weights = getattr(raw_model, "weights", None)

    first_model = sub_models[0]
    target_device = _resolve_demucs_target_device(separator, wav)
    _pin_demucs_model_to_device(raw_model, target_device)
    for sub_model in sub_models:
        if hasattr(sub_model, "to"):
            sub_dev = _first_module_device(sub_model)
            if sub_dev is None or not _devices_match(sub_dev, target_device):
                sub_model.to(target_device)
    model_device = target_device

    mix = wav.to(device=model_device, dtype=torch.float32)
    if mix.ndim == 1:
        mix = mix.unsqueeze(0).repeat(2, 1)
    elif mix.shape[0] == 1:
        mix = mix.repeat(2, 1)
    elif mix.shape[0] > 2:
        mix = mix[:2]
    total_len = int(mix.shape[-1])
    if total_len == 0:
        return {name: torch.zeros((2, 0), device=model_device, dtype=torch.float32) for name in sources}

    # Exact DC-conserving normalization: Σ_s (out_norm[s] * eff_std + ref_mean / S) == mix
    ref = mix.mean(dim=0)
    ref_mean = ref.mean()
    ref_std = ref.std()
    std_val = float(ref_std.item())
    if math.isfinite(std_val) and std_val > 1e-8:
        wav_norm = (mix - ref_mean) / ref_std
        eff_std = ref_std
    else:
        wav_norm = mix - ref_mean
        eff_std = torch.ones_like(ref_std)

    seg_attr = getattr(separator, "_segment", None)
    if not (isinstance(seg_attr, Real) and not isinstance(seg_attr, bool) and float(seg_attr) > 0):
        seg_attr = getattr(raw_model, "segment", None)
    if not (isinstance(seg_attr, Real) and not isinstance(seg_attr, bool) and float(seg_attr) > 0):
        seg_attr = getattr(first_model, "segment", None)
    segment_sec = (
        float(seg_attr)
        if (isinstance(seg_attr, Real) and not isinstance(seg_attr, bool) and float(seg_attr) > 0)
        else 7.8
    )
    segment_samples = max(1, int(round(segment_sec * sr)))

    ov_attr = getattr(separator, "_overlap", 0.1)
    overlap = float(ov_attr) if (isinstance(ov_attr, Real) and not isinstance(ov_attr, bool)) else 0.1
    overlap = max(0.0, min(0.5, overlap))
    stride = max(1, int(round((1.0 - overlap) * segment_samples)))

    half = segment_samples // 2
    ramp_up = torch.arange(1, half + 1, device=model_device, dtype=torch.float32)
    ramp_down = torch.arange(segment_samples - half, 0, -1, device=model_device, dtype=torch.float32)
    tri_win = torch.cat([ramp_up, ramp_down], dim=0)
    tri_win = tri_win / tri_win.max().clamp_min(1.0)

    starts = list(range(0, total_len, stride))
    batch_size = max(1, int(os.getenv("ACESTEP_DEMUCS_BATCH_SIZE", "8" if model_device.type == "cuda" else "2")))
    use_cuda_amp = (
        model_device.type == "cuda"
        and torch.cuda.is_available()
        and hasattr(torch, "amp")
        and hasattr(torch.amp, "autocast")
    )
    amp_dtype = (
        torch.bfloat16
        if (use_cuda_amp and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    final_accum = torch.zeros((n_sources, 2, total_len), device=model_device, dtype=torch.float32)
    total_model_weights = torch.zeros((n_sources, 1, 1), device=model_device, dtype=torch.float32)

    for m_idx, sub_model in enumerate(sub_models):
        accum = torch.zeros((n_sources, 2, total_len), device=model_device, dtype=torch.float32)
        sum_w = torch.zeros((total_len,), device=model_device, dtype=torch.float32)
        for b_start in range(0, len(starts), batch_size):
            check_active_job_cancelled()
            b_starts = starts[b_start : b_start + batch_size]
            chunks = []
            valid_lens = []
            for s0 in b_starts:
                s1 = min(total_len, s0 + segment_samples)
                seg = wav_norm[:, s0:s1]
                valid = s1 - s0
                if valid < segment_samples:
                    seg = torch.nn.functional.pad(seg, (0, segment_samples - valid))
                chunks.append(seg)
                valid_lens.append(valid)
            batch = torch.stack(chunks, dim=0)
            amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_cuda_amp else contextlib.nullcontext()
            with amp_ctx:
                pred = sub_model(batch).float()
            for bi, (s0, valid) in enumerate(zip(b_starts, valid_lens)):
                w = tri_win[:valid]
                accum[:, :, s0 : s0 + valid] += pred[bi, :, :, :valid] * w.view(1, 1, valid)
                sum_w[s0 : s0 + valid] += w
            del batch, pred
        out_m = accum / sum_w.clamp_min(1e-8).view(1, 1, total_len)
        if isinstance(raw_weights, (list, tuple)) and m_idx < len(raw_weights):
            w_vec = torch.tensor(raw_weights[m_idx], device=model_device, dtype=torch.float32).view(n_sources, 1, 1)
        else:
            w_vec = torch.ones((n_sources, 1, 1), device=model_device, dtype=torch.float32)
        final_accum += out_m * w_vec
        total_model_weights += w_vec

    out_norm = final_accum / total_model_weights.clamp_min(1e-8)
    out = out_norm * eff_std + (ref_mean / float(n_sources))
    return {name: out[idx] for idx, name in enumerate(sources)}


def _execute(
    temp_dir: Path,
    source: Path,
    job_id: str,
    stem_type: str,
    model: str = "6stem",
    audio_format: str = "flac",
    mimo_passes: int = 2,
    exclude_stems: Optional[set[str]] = None,
    preloaded_wav_44k: Any = None,
    preloaded_sr: Optional[int] = None,
):
    model = _assert_model_allowed(model)
    audio_format = (audio_format or "flac").strip().lower()
    if model in _MSST_MODE_CONFIG:
        return _execute_msst_mimo(temp_dir, source, job_id, stem_type or "all", model, audio_format, mimo_passes=mimo_passes)
    if model == "stems_cpp" or os.getenv("ACESTEP_USE_STEMS_CPP", "").strip().lower() in ("1", "true", "yes"):
        fast = _execute_stems_cpp(temp_dir, source, job_id, stem_type, audio_format)
        if fast is not None:
            return fast
        if model == "stems_cpp":
            model = "bs_roformer" if stem_type in ("vocals", "lead", "instrumental") else "hybrid"
    if model == "bs_roformer" and stem_type in ("all", "vocals", "lead", "instrumental", None):
        return _execute_bs_roformer(temp_dir, source, job_id, stem_type or "all", audio_format)
    if model == "hybrid":
        if stem_type in ("vocals", "lead", "instrumental"):
            return _execute_bs_roformer(temp_dir, source, job_id, stem_type, audio_format)
        if stem_type in ("all", None):
            rf_paths: list[str] = []
            kept_paths: set[str] = set()
            demucs_paths: list[str] = []
            inst_44k_gpu: Any = None
            inst_44k_sr: Optional[int] = None
            rf_cpu_stems: Optional[dict[str, Any]] = None
            model_dir = _default_roformer_dir()
            model_dir.mkdir(parents=True, exist_ok=True)
            model_file = os.getenv("ACESTEP_ROFORMER_MODEL", "model_bs_roformer_ep_317_sdr_12.9755.ckpt")
            with _cancellable_lock(_ROFORMER_LOCK):
                check_active_job_cancelled()
                rf_sep = get_roformer_separator(model_dir, model_file, temp_dir, None)
                rf_inst = getattr(rf_sep, "model_instance", None)
                if (
                    rf_inst is not None
                    and getattr(rf_inst, "is_roformer", False)
                    and getattr(rf_inst, "model_run", None) is not None
                    and getattr(rf_inst, "model_data_cfgdict", None) is not None
                ):
                    inst_box: list[Any] = []
                    rf_cpu_stems = _run_roformer_gpu_batched(
                        rf_inst, source, "all", audio_format, capture_inst_44k=inst_box
                    )
                    if inst_box:
                        inst_44k_gpu, inst_44k_sr = inst_box[0]

            try:
                check_active_job_cancelled()
                if rf_cpu_stems is not None and inst_44k_gpu is not None:
                    # Pipelined hybrid: encode BS-RoFormer vocals/instrumental on CPU concurrently while GPU runs HTDemucs.
                    ctx = contextvars.copy_context()
                    with ThreadPoolExecutor(max_workers=1) as encode_pool:
                        rf_future = encode_pool.submit(
                            ctx.copy().run,
                            _write_roformer_cpu_stems,
                            temp_dir,
                            f"{job_id}_rf",
                            rf_cpu_stems,
                            audio_format,
                        )
                        try:
                            demucs_res = _execute(
                                temp_dir,
                                source,
                                job_id,
                                "all",
                                "htdemucs",
                                audio_format,
                                exclude_stems={"vocals"},
                                preloaded_wav_44k=inst_44k_gpu,
                                preloaded_sr=inst_44k_sr,
                            )
                        except BaseException:
                            try:
                                rf_done = rf_future.result()
                                rf_paths.extend(rf_done.get("audio_paths") or [])
                            except BaseException as rf_exc:
                                print(f"[Separate] Warning: hybrid BS-RoFormer encode also aborted: {rf_exc}", file=sys.stderr)
                            raise
                        roformer_res = rf_future.result()
                        rf_paths = list(roformer_res.get("audio_paths") or [])
                else:
                    roformer_res = _execute_bs_roformer(temp_dir, source, f"{job_id}_rf", "all", audio_format)
                    rf_paths = list(roformer_res.get("audio_paths") or [])
                    check_active_job_cancelled()
                    inst_path = next((Path(p) for p in rf_paths if "instrumental" in Path(p).name.lower()), source)
                    demucs_res = _execute(
                        temp_dir,
                        inst_path if inst_path.is_file() else source,
                        job_id,
                        "all",
                        "htdemucs",
                        audio_format,
                        exclude_stems={"vocals"},
                    )
                check_active_job_cancelled()
                demucs_paths = list(demucs_res.get("audio_paths") or [])
                merged_stems = dict(demucs_res["stems"])
                merged_paths = list(demucs_paths)
                merged_metrics = dict((demucs_res.get("metas") or {}).get("stem_metrics") or {})
                merged_peaks = dict(demucs_res.get("peaks") or (demucs_res.get("metas") or {}).get("stem_peaks") or {})
                roformer_metrics = (roformer_res.get("metas") or {}).get("stem_metrics") or {}
                roformer_peaks = roformer_res.get("peaks") or (roformer_res.get("metas") or {}).get("stem_peaks") or {}
                if "vocals" in roformer_res["stems"]:
                    merged_stems["vocals"] = roformer_res["stems"]["vocals"]
                    merged_paths = [p for p in merged_paths if not Path(p).name.startswith(f"{job_id}_vocals")] + [
                        p for p in rf_paths if "vocals" in Path(p).name.lower()
                    ]
                    if "vocals" in roformer_metrics:
                        merged_metrics["vocals"] = roformer_metrics["vocals"]
                    if "vocals" in roformer_peaks:
                        merged_peaks["vocals"] = roformer_peaks["vocals"]
                if "instrumental" in roformer_res["stems"]:
                    merged_stems["instrumental"] = roformer_res["stems"]["instrumental"]
                    merged_paths.extend(p for p in rf_paths if "instrumental" in Path(p).name.lower())
                    if "instrumental" in roformer_metrics:
                        merged_metrics["instrumental"] = roformer_metrics["instrumental"]
                    if "instrumental" in roformer_peaks:
                        merged_peaks["instrumental"] = roformer_peaks["instrumental"]
                kept_paths.update(merged_paths)
                return {
                    "task_id": job_id,
                    "status": "ready",
                    "stems": merged_stems,
                    "peaks": merged_peaks,
                    "audio_paths": merged_paths,
                    "metas": {
                        "caption": ",".join(merged_stems),
                        "separator": "hybrid_bs_roformer_htdemucs",
                        "stem_metrics": merged_metrics,
                        "stem_peaks": merged_peaks,
                    },
                }
            finally:
                del inst_44k_gpu
                for p in rf_paths + demucs_paths:
                    if p not in kept_paths:
                        try:
                            Path(p).unlink(missing_ok=True)
                        except OSError as unlink_exc:
                            print(f"[Separate] Warning: failed to clean hybrid temp stem {p}: {unlink_exc}", file=sys.stderr)
    with _cancellable_lock(_DEMUCS_LOCK):
        check_active_job_cancelled()
        separator = get_separator()
        use_amp = torch.cuda.is_available() and hasattr(torch, "amp") and hasattr(torch.amp, "autocast")
        amp_dtype = (
            torch.bfloat16
            if (use_amp and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()
        no_grad_ctx = torch.no_grad() if hasattr(torch, "no_grad") else contextlib.nullcontext()

        def _demucs_cancel_cb(_info: Any = None) -> None:
            check_active_job_cancelled()

        has_cb = hasattr(separator, "update_parameter")
        if has_cb:
            try:
                separator.update_parameter(callback=_demucs_cancel_cb)
            except Exception:
                has_cb = False
        sep_stream = _get_sep_stream("demucs") if torch.cuda.is_available() else None
        stream_ctx = torch.cuda.stream(sep_stream) if sep_stream is not None else contextlib.nullcontext()
        try:
            _wait_current_stream(sep_stream)
            with no_grad_ctx, stream_ctx, amp_ctx:
                check_active_job_cancelled()
                sep_sr = int(getattr(separator, "samplerate", 44_100) or 44_100)
                if preloaded_wav_44k is not None:
                    # #451 guard: ALWAYS consume preloaded_wav_44k regardless of use_amp; NEVER fall back to source!
                    wav = preloaded_wav_44k
                    in_sr = int(preloaded_sr or sep_sr)
                    if in_sr != sep_sr:
                        import torchaudio

                        wav = torchaudio.functional.resample(wav.float(), in_sr, sep_sr)
                    check_active_job_cancelled()
                    if _has_direct_demucs_model(separator):
                        separated = _separate_demucs_gpu_batched(separator, wav, sep_sr)
                    elif hasattr(separator, "separate_tensor"):
                        _, separated = separator.separate_tensor(wav, sep_sr)
                    else:
                        raise RuntimeError("Demucs separator cannot process preloaded audio tensor")
                elif _has_direct_demucs_model(separator):
                    import torchaudio
                    from acestep.audio_utils import read_audio_array

                    data, sr = read_audio_array(source, always_2d=True)
                    check_active_job_cancelled()
                    wav = torch.from_numpy(np.ascontiguousarray(data.T, dtype=np.float32))
                    if wav.shape[0] == 1:
                        wav = wav.repeat(2, 1)
                    elif wav.shape[0] > 2:
                        wav = wav[:2]
                    if torch.cuda.is_available():
                        wav = wav.to("cuda", non_blocking=True)
                    if sr != sep_sr:
                        wav = torchaudio.functional.resample(wav, sr, sep_sr)
                    check_active_job_cancelled()
                    separated = _separate_demucs_gpu_batched(separator, wav, sep_sr)
                elif use_amp and hasattr(separator, "separate_tensor"):
                    import torchaudio
                    from acestep.audio_utils import read_audio_array

                    data, sr = read_audio_array(source, always_2d=True)
                    check_active_job_cancelled()
                    wav = torch.from_numpy(np.ascontiguousarray(data.T, dtype=np.float32)).to("cuda", non_blocking=True)
                    if wav.shape[0] == 1:
                        wav = wav.repeat(2, 1)
                    elif wav.shape[0] > 2:
                        wav = wav[:2]
                    if sr != sep_sr:
                        wav = torchaudio.functional.resample(wav, sr, sep_sr)
                    check_active_job_cancelled()
                    _, separated = separator.separate_tensor(wav, sep_sr)
                else:
                    check_active_job_cancelled()
                    _, separated = separator.separate_audio_file(str(source))
        finally:
            if sep_stream is not None:
                sep_stream.synchronize()
            if has_cb:
                try:
                    separator.update_parameter(callback=None)
                except Exception as cb_exc:
                    print(f"[Separate] Warning: failed to clear Demucs cancel callback: {cb_exc}", file=sys.stderr)
    check_active_job_cancelled()
    order = ["vocals", "drums", "bass", "other"] if stem_type in ("all", None) else [stem_type]
    if exclude_stems:
        order = [name for name in order if name not in exclude_stems]
    if stem_type == "instrumental" and all(name in separated for name in ("drums", "bass", "other")):
        separated["instrumental"] = separated["drums"] + separated["bass"] + separated["other"]
    source_sr = int(getattr(separator, "samplerate", 44_100))
    target_sr = 48_000
    stems = {}
    paths = []
    tasks = []

    present_names: list[str] = []
    for name in order:
        check_active_job_cancelled()
        if name not in separated:
            if stem_type not in ("all", None):
                raise RuntimeError(f"Separator did not produce {name}")
            continue
        present_names.append(name)

    resampled_by_name: dict[str, Any] = {}
    if source_sr != target_sr and len(present_names) > 1:
        raw_vals = [separated[n] for n in present_names]
        if all(hasattr(t, "detach") and hasattr(t, "shape") and hasattr(t, "device") for t in raw_vals):
            first_shape = raw_vals[0].shape
            first_dev = raw_vals[0].device
            if all(t.shape == first_shape and t.device == first_dev for t in raw_vals):
                import torchaudio

                with torch.inference_mode():
                    stacked = torch.stack([t.detach().float() for t in raw_vals], dim=0)
                    batched_48k = torchaudio.functional.resample(stacked, source_sr, target_sr)
                for idx, n in enumerate(present_names):
                    resampled_by_name[n] = batched_48k[idx]
                del stacked, batched_48k

    def _resample_to_target(name: str, t: Any) -> Any:
        if name in resampled_by_name:
            return resampled_by_name[name]
        if source_sr == target_sr or not hasattr(t, "detach"):
            return t
        import torchaudio

        with torch.inference_mode():
            return torchaudio.functional.resample(t.detach().float(), source_sr, target_sr)

    def _save_stem(item: tuple[str, Any, str, bool]) -> tuple[str, dict[str, Any], dict[str, Any]]:
        check_active_job_cancelled()
        name, tensor, out_path, is_tc_int16 = item
        metrics = _compute_stem_metrics(name, tensor, target_sr, channels_first=not is_tc_int16)
        peaks = _compute_stem_peaks(tensor, target_sr, channels_first=not is_tc_int16)
        check_active_job_cancelled()
        if hasattr(tensor, "detach"):
            try:
                if is_tc_int16:
                    arr = tensor.numpy()
                else:
                    arr = (
                        tensor.numpy()
                        if getattr(tensor, "dtype", None) == torch.int16
                        else tensor.detach().cpu().clamp(-1.0, 1.0).numpy()
                    )
                    if arr.ndim == 2:
                        arr = arr.T
                _write_stem_audio(Path(out_path), arr, target_sr, audio_format)
                check_active_job_cancelled()
                return name, metrics, peaks
            except JobCancelledError:
                raise
            except Exception as write_exc:
                print(
                    f"[Separate] Warning: direct stem write failed for {name}, falling back to demucs.api.save_audio: {write_exc}",
                    file=sys.stderr,
                )
        _require_demucs_api().save_audio(tensor, out_path, samplerate=target_sr)
        check_active_job_cancelled()
        return name, metrics, peaks

    ext = "flac" if audio_format == "flac" else ("mp3" if audio_format == "mp3" else "wav")
    try:
        for name in present_names:
            check_active_job_cancelled()
            tensor = _resample_to_target(name, separated[name])
            is_tc_int16 = False
            if audio_format in ("wav", "wav16") and hasattr(tensor, "detach") and getattr(tensor, "is_cuda", False):
                try:
                    t_clamped = tensor.detach().clamp(-1.0, 1.0)
                    if t_clamped.ndim == 2:
                        t_clamped = t_clamped.T.contiguous()
                        is_tc_int16 = True
                    tensor = (t_clamped * 32767.0).round().to(torch.int16).cpu()
                except Exception as cast_exc:
                    print(f"[Separate] Warning: CUDA int16 stem conversion failed for {name}: {cast_exc}", file=sys.stderr)
                    is_tc_int16 = False
            elif hasattr(tensor, "detach") and getattr(tensor, "is_cuda", False):
                tensor = tensor.detach().clamp(-1.0, 1.0).cpu()
            path = temp_dir / f"{job_id}_{name}.{ext}"
            paths.append(str(path))
            stems[name] = "/v1/audio?" + urllib.parse.urlencode({"path": str(path)})
            tasks.append((name, tensor, str(path), is_tc_int16))
        if len(tasks) > 1:
            ctx = contextvars.copy_context()
            with ThreadPoolExecutor(max_workers=min(5, len(tasks))) as pool:
                computed = list(pool.map(lambda item: ctx.copy().run(_save_stem, item), tasks))
        elif tasks:
            computed = [_save_stem(tasks[0])]
        else:
            computed = []
        stem_metrics = {name: metrics for name, metrics, _ in computed}
        stem_peaks = {name: peaks for name, _, peaks in computed}
        return {
            "task_id": job_id,
            "status": "ready",
            "stems": stems,
            "peaks": stem_peaks,
            "audio_paths": paths,
            "metas": {
                "caption": ",".join(stems),
                "stem_metrics": stem_metrics,
                "stem_peaks": stem_peaks,
            },
        }
    except BaseException:
        for path in paths:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError as unlink_exc:
                print(f"[Separate] Warning: failed to clean partial Demucs stem {path}: {unlink_exc}", file=sys.stderr)
        raise


def _get_wips_redis_client(store: Any) -> Any:
    """Return a cached Redis client for VALKEY_WIPS_SERVICE_URI when distinct from store.client."""
    global _wips_client, _wips_client_uri
    wips_uri = os.getenv("VALKEY_WIPS_SERVICE_URI", "").strip()
    if not wips_uri:
        return None
    primary_uri = (os.getenv("VALKEY_URL") or os.getenv("VALKEY_REQUESTS_SERVICE_URI") or "").strip()
    if wips_uri == primary_uri and getattr(store, "client", None) is not None:
        return None
    with _WIPS_CLIENT_LOCK:
        if _wips_client is not None and _wips_client_uri == wips_uri:
            return _wips_client
        try:
            import redis

            _wips_client = redis.Redis.from_url(
                wips_uri,
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
            )
            _wips_client_uri = wips_uri
            return _wips_client
        except Exception as exc:
            print(f"[Separate] Warning: VALKEY_WIPS_SERVICE_URI client unavailable: {exc}", file=sys.stderr)
            return None


def _extract_self_worker_audio_path(src: str, *, request_host: Optional[str] = None) -> Optional[str]:
    """Return the local audio query path when *src* is an HTTP(S) URL targeting this worker."""
    parsed = urllib.parse.urlsplit(src)
    if parsed.scheme not in ("http", "https") or parsed.path not in ("/v1/audio", "/audio") or not parsed.query:
        return None
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return None
    allowed_hosts: set[str] = set()
    api_url = os.getenv("ACESTEP_API_URL", "").strip()
    if api_url:
        api_host = (urllib.parse.urlsplit(api_url).hostname or "").strip().lower().rstrip(".")
        if api_host:
            allowed_hosts.add(api_host)
    if request_host:
        req_host = request_host.strip().lower().rstrip(".")
        if req_host:
            allowed_hosts.add(req_host)
    if host not in allowed_hosts:
        return None
    local_path, _ = parse_audio_query_path(src, strict=True)
    return local_path or None


def _lookup_valkey_local_hint(src: str, store: Any) -> Optional[str]:
    """Check worker/WIP Valkey hints for an in-flight audio URL's local worker path."""
    clients = []
    store_client = getattr(store, "client", None)
    if store_client is not None:
        clients.append(store_client)
    wips_client = _get_wips_redis_client(store)
    if wips_client is not None:
        clients.append(wips_client)
    for client in clients:
        try:
            direct = client.get(f"r2:worker-path:{src}")
            if isinstance(direct, bytes):
                direct = direct.decode("utf-8", errors="ignore")
            if isinstance(direct, str) and direct.strip():
                return direct.strip()
        except Exception as exc:
            print(f"[Separate] Warning: r2:worker-path lookup failed: {exc}", file=sys.stderr)
        try:
            inflight = client.get(f"r2:inflight:{src}")
            if isinstance(inflight, bytes):
                inflight = inflight.decode("utf-8", errors="ignore")
            if isinstance(inflight, str) and inflight.strip():
                inflight_str = inflight.strip()
                parsed_hint = urllib.parse.urlsplit(inflight_str)
                if parsed_hint.path in ("/v1/audio", "/audio") and parsed_hint.query:
                    extracted, _ = parse_audio_query_path(inflight_str, strict=True)
                    if extracted:
                        return extracted
                elif not parsed_hint.scheme:
                    return inflight_str
        except Exception as exc:
            print(f"[Separate] Warning: r2:inflight lookup failed: {exc}", file=sys.stderr)
    return None


def _resolve_inflight_local_source(
    src: str,
    temp_dir: Path,
    store: Any,
    *,
    request_host: Optional[str] = None,
) -> Optional[Path]:
    """Resolve an HTTP(S) audio URL locally when it targets this worker or has a valid in-flight Valkey hint."""
    try:
        self_path = _extract_self_worker_audio_path(src, request_host=request_host)
    except ValueError as exc:
        print(f"[Separate] Invalid self-worker audio query: {exc}", file=sys.stderr)
        return None
    if self_path:
        try:
            return _local_source(self_path, temp_dir, store)
        except HTTPException as exc:
            if exc.status_code == 403:
                raise
            print(f"[Separate] Self-worker audio path unavailable ({exc.status_code}): {exc.detail}", file=sys.stderr)
            return None

    hint_path = _lookup_valkey_local_hint(src, store)
    if not hint_path:
        return None
    try:
        return _local_source(hint_path, temp_dir, store)
    except HTTPException as exc:
        print(f"[Separate] Ignoring unusable local audio hint ({exc.status_code}): {exc.detail}", file=sys.stderr)
        return None


def _fetch_remote_source(
    src: str,
    input_path: Path,
    temp_dir: Path,
    store: Any,
    job_id: str,
) -> Path:
    """Resolve a remote source audio URL, preferring in-flight local hints and retrying transient HTTP 404s."""
    local = _resolve_inflight_local_source(src, temp_dir, store)
    if local is not None:
        return local

    delays = (0.0,) + _ISOLATE_404_RETRY_DELAYS
    total_attempts = len(delays)
    for attempt, delay in enumerate(delays):
        if delay > 0.0:
            if is_cancelled(store, job_id):
                raise JobCancelledError("Cancelled by user")
            time.sleep(delay)
            if is_cancelled(store, job_id):
                raise JobCancelledError("Cancelled by user")
            local = _resolve_inflight_local_source(src, temp_dir, store)
            if local is not None:
                return local
        try:
            return fetch_cached_url(src, temp_target=input_path, max_files=16)
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            print(
                f"[Separate] Source audio returned HTTP 404 for job {job_id} "
                f"(attempt {attempt + 1}/{total_attempts})",
                file=sys.stderr,
            )
            if attempt + 1 >= total_attempts:
                raise DownloadError(404, "Source audio not found") from exc
    raise DownloadError(404, "Source audio not found")


async def execute_separation_job(state, store, job_id: str, req: dict):
    await asyncio.to_thread(store.mark_running, job_id)
    temp_dir = Path(state.temp_audio_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    src = req["src_audio_path"]
    remote = urllib.parse.urlsplit(src).scheme in ("http", "https")
    # Raw task IDs never form filesystem names; caller idempotency keys are
    # accepted by the queue only when safe for public task identifiers.
    shm_dir = (
        Path("/dev/shm")
        if remote and not os.getenv("K_SERVICE") and os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)
        else temp_dir
    )
    input_path = shm_dir / f"{job_id}_input.audio"
    try:
        if await asyncio.to_thread(is_cancelled, store, job_id):
            raise JobCancelledError("Cancelled by user")
        if remote:
            source = await asyncio.to_thread(_fetch_remote_source, src, input_path, temp_dir, store, job_id)
        else:
            source = await asyncio.to_thread(_local_source, src, temp_dir, store)
        if await asyncio.to_thread(is_cancelled, store, job_id):
            raise JobCancelledError("Cancelled by user")

        def _execute_cancellable():
            with cancel_context(store, job_id):
                return _execute(
                    temp_dir,
                    source,
                    job_id,
                    req.get("stem_type", "all"),
                    req.get("model") or "6stem",
                    req.get("audio_format") or "flac",
                    mimo_passes=int(req.get("mimo_passes", 2) or 2),
                )

        result = await run_gpu(
            state,
            _execute_cancellable,
            shared=True,
        )
        if await asyncio.to_thread(is_cancelled, store, job_id):
            raise JobCancelledError("Cancelled by user")
        if audio_cache_enabled():
            audio_paths = result.get("audio_paths") or []
            if audio_paths:
                await asyncio.to_thread(cache_audio_files, store, audio_paths, max_workers=5)
        await asyncio.to_thread(store.mark_succeeded, job_id, result)
    except JobCancelledError:
        await asyncio.to_thread(store.mark_failed, job_id, "Cancelled by user")
    except HTTPException as exc:
        detail = str(exc.detail) if exc.detail else "Separation unavailable"
        await asyncio.to_thread(store.mark_failed, job_id, f"HTTP_{exc.status_code}:{detail}")
        raise
    except asyncio.CancelledError:
        if await asyncio.to_thread(is_cancelled, store, job_id):
            await asyncio.to_thread(store.mark_failed, job_id, "Cancelled by user")
        else:
            print(
                f"[Separate] Task {job_id} interrupted by asyncio.CancelledError without user cancellation",
                file=sys.stderr,
                flush=True,
            )
        raise
    except Exception as exc:
        err_msg = str(exc).strip() or type(exc).__name__
        print(
            f"[Separate] Job {job_id} failed: {type(exc).__name__}: {err_msg}",
            file=sys.stderr,
            flush=True,
        )
        await asyncio.to_thread(store.mark_failed, job_id, err_msg)
        raise
    finally:
        clear_cancelled(job_id)
        if remote:
            try:
                input_path.unlink(missing_ok=True)
            except OSError as unlink_exc:
                print(f"[Separate] Warning: failed to remove temp input {input_path}: {unlink_exc}", file=sys.stderr)


def register_separate_route(app, verify_api_key, wrap_response, store):
    @app.post("/isolate")
    @app.post("/v1/isolate")
    async def separate_endpoint(
        req: IsolateRequest,
        request: Request,
        idempotency_key: Optional[str] = Header(None),
        _: None = Depends(verify_api_key),
    ):
        if not req.src_audio_path:
            raise HTTPException(400, "src_audio_path is required")
        _assert_model_ready(req.model)
        src = req.src_audio_path
        temp_dir = Path(request.app.state.temp_audio_dir)
        if urllib.parse.urlsplit(src).scheme not in ("http", "https"):
            await asyncio.to_thread(_local_source, src, temp_dir, store)
        else:
            try:
                self_path = _extract_self_worker_audio_path(src, request_host=request.url.hostname)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            if self_path is not None:
                await asyncio.to_thread(_local_source, self_path, temp_dir, store)
                req = req.model_copy(update={"src_audio_path": self_path})
            else:
                try:
                    await asyncio.to_thread(public_url, src)
                except DownloadError as exc:
                    raise HTTPException(exc.status_code, exc.detail) from exc
                except HTTPException:
                    raise
                except Exception as exc:
                    raise HTTPException(500, f"Separation failed: {exc}") from exc
        try:
            record, _ = await asyncio.to_thread(
                app.state.job_queue.admit,
                req,
                kind="separate",
                job_id=idempotency_key,
            )
        except QueueFull as exc:
            raise HTTPException(429, "Server busy: queue is full") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if not req.wait:
            return wrap_response({"task_id": record.job_id, "status": record.status})
        wait_timeout = float(os.environ.get("ACESTEP_ISOLATE_WAIT_TIMEOUT_SEC") or "90.0")
        waited, timed_out = await run_job_http_wait(app.state, store, record.job_id, wait_timeout)
        if timed_out:
            cur = waited or record
            return wrap_response({"task_id": record.job_id, "status": cur.status})
        record = waited or record
        if record.status == "failed":
            err_msg = str(record.error or "").strip()
            if err_msg.startswith("HTTP_503:"):
                detail = err_msg.split(":", 1)[1].strip()
                if not detail or any(tok in detail for tok in ("/", "\\", "\n", "Traceback", "gs://", "http://", "https://")):
                    detail = "Separation service unavailable"
                raise HTTPException(503, detail)
            if not err_msg or len(err_msg) > 160 or any(
                tok in err_msg for tok in ("/", "\\", "\n", "Traceback", "File \"", "gs://", "http://", "https://")
            ):
                raise HTTPException(500, "Separation failed")
            raise HTTPException(500, err_msg)
        return wrap_response(record.result)
