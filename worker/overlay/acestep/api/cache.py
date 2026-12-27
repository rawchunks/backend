"""TorchInductor, Triton, and PyTorch Mega-Cache hydration and GCS persistence."""
from __future__ import annotations

import os
import tarfile
import time
from typing import Any
from urllib.parse import quote

from acestep.api.gcs import _cached_gcs_token, _parse_gcs_uri, _stage_objects_grpc


def load_megacache_artifacts(compile_root: str) -> bool:
    """Hydrate PyTorch Mega-Cache artifacts into Inductor/Triton cache before graph compilation."""
    if not compile_root:
        return False
    artifact_path = os.path.join(compile_root, "megacache.bin")
    if not os.path.isfile(artifact_path):
        return False
    try:
        import torch

        compiler = getattr(torch, "compiler", None)
        load_fn = getattr(compiler, "load_cache_artifacts", None) if compiler is not None else None
        if not callable(load_fn):
            return False
        t0 = time.monotonic()
        with open(artifact_path, "rb") as fh:
            blob = fh.read()
        if not blob:
            return False
        info = load_fn(blob)
        if info is None:
            print("[API Server] Mega-Cache artifact rejected or incompatible; will regenerate after warmup", flush=True)
            return False
        print(
            f"[API Server] Loaded PyTorch Mega-Cache ({len(blob) / (1024 * 1024):.1f} MB) "
            f"in {time.monotonic() - t0:.2f}s",
            flush=True,
        )
        return True
    except Exception as exc:
        print(f"[API Server] Mega-Cache load skipped: {exc}", flush=True)
        return False


def hydrate_compile_cache_from_gcs(compile_root: str) -> bool:
    parsed = _parse_gcs_uri(os.getenv("ACESTEP_COMPILE_CACHE_GCS", ""))
    if not parsed or not compile_root:
        return False
    bucket, obj = parsed
    tar_path = os.path.join(os.path.dirname(compile_root), f"compile_cache_{os.getpid()}.tar")
    try:
        import httpx

        t0 = time.monotonic()
        token = _cached_gcs_token()
        meta_url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{quote(obj, safe='')}"
        meta_resp = httpx.get(
            meta_url,
            params={"fields": "size"},
            headers={"Authorization": f"Bearer {token}"},
            timeout=30.0,
        )
        if meta_resp.status_code == 404:
            print(f"[API Server] Compile cache not found at gs://{bucket}/{obj} (will publish after warmup)")
            return False
        meta_resp.raise_for_status()
        total_size = int((meta_resp.json() or {}).get("size") or 0)
        if total_size <= 0:
            return False

        os.makedirs(compile_root, exist_ok=True)
        use_grpc = (os.getenv("ACESTEP_GCS_TRANSPORT") or "https").strip().lower() == "grpc"
        grpc_threshold = 32 * 1024 * 1024
        if use_grpc and total_size >= grpc_threshold:
            os.environ.setdefault("GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS", "true")
            fd = os.open(tar_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
            try:
                os.ftruncate(fd, total_size)
                _stage_objects_grpc(bucket, [(obj, total_size)], {obj: fd})
            finally:
                os.close(fd)
            transport_used = "grpc"
        else:
            media_url = f"{meta_url}?alt=media"
            with httpx.stream("GET", media_url, headers={"Authorization": f"Bearer {token}"}, timeout=120.0) as resp:
                resp.raise_for_status()
                with open(tar_path, "wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            transport_used = "https"

        extract_kwargs: dict[str, Any] = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        with tarfile.open(tar_path, "r:*") as tf:
            tf.extractall(compile_root, **extract_kwargs)
        elapsed = max(time.monotonic() - t0, 0.001)
        print(
            f"[API Server] Hydrated compile cache via {transport_used} "
            f"({total_size / (1024 * 1024):.1f} MB in {elapsed:.2f}s) "
            f"from gs://{bucket}/{obj} -> {compile_root}",
            flush=True,
        )
        return True
    except Exception as exc:
        print(f"[API Server] Compile cache hydrate skipped: {exc}")
        return False
    finally:
        try:
            if os.path.exists(tar_path):
                os.remove(tar_path)
        except OSError:
            pass


def save_megacache_artifacts(compile_root: str) -> bool:
    """Serialize PyTorch Mega-Cache artifacts into ``compile_root/megacache.bin``."""
    if not compile_root or not os.path.isdir(compile_root):
        return False
    try:
        import torch

        compiler = getattr(torch, "compiler", None)
        save_fn = getattr(compiler, "save_cache_artifacts", None) if compiler is not None else None
        if not callable(save_fn):
            return False
        saved = save_fn()
        if saved is None:
            return False
        artifact_bytes = saved[0] if isinstance(saved, tuple) else saved
        if not isinstance(artifact_bytes, (bytes, bytearray)) or len(artifact_bytes) == 0:
            return False
        tmp_mc = os.path.join(compile_root, f".megacache_{os.getpid()}.tmp")
        with open(tmp_mc, "wb") as fh:
            fh.write(artifact_bytes)
        os.replace(tmp_mc, os.path.join(compile_root, "megacache.bin"))
        return True
    except Exception as exc:
        print(f"[API Server] Mega-Cache save skipped: {exc}", flush=True)
        return False


def publish_compile_cache_to_gcs(compile_root: str, *, save_megacache: bool = True) -> None:
    parsed = _parse_gcs_uri(os.getenv("ACESTEP_COMPILE_CACHE_GCS", ""))
    if not parsed or not compile_root or not os.path.isdir(compile_root):
        return
    bucket, obj = parsed
    tar_path = os.path.join(os.path.dirname(compile_root), f"compile_cache_{os.getpid()}.tar")
    try:
        import httpx

        if save_megacache:
            save_megacache_artifacts(compile_root)

        with tarfile.open(tar_path, "w") as tf:
            for name in ("inductor", "triton", "megacache.bin", ".cache/flashinfer"):
                sub = os.path.join(compile_root, name)
                if os.path.exists(sub):
                    tf.add(sub, arcname=name)
        size = os.path.getsize(tar_path)
        if size <= 10240:
            os.remove(tar_path)
            return
        token = _cached_gcs_token()
        url = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?uploadType=media&name={quote(obj, safe='')}"
        with open(tar_path, "rb") as fh:
            resp = httpx.post(
                url,
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/x-tar"},
                content=fh,
                timeout=300.0,
            )
            resp.raise_for_status()
        print(f"[API Server] Published compile cache ({size / (1024 * 1024):.1f} MB) -> gs://{bucket}/{obj}", flush=True)
    except Exception as exc:
        print(f"[API Server] Compile cache publish skipped: {exc}")
    finally:
        try:
            if os.path.exists(tar_path):
                os.remove(tar_path)
        except OSError:
            pass


def configure_compile_cache(
    app: Any,
    *,
    cache_root: str,
    tmp_root: str,
    checkpoints_root: str,
    checkpoints_writable: bool,
) -> tuple[str, str]:
    """Configure Inductor/Triton cache directories, runtime knobs, and hydrate cached artifacts."""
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
        or (os.path.join(persistent_compile_root, "inductor") if persistent_compile_root else os.path.join(cache_root, "inductor"))
    ).strip()

    compile_parent = os.path.dirname(inductor_cache_root)
    flashinfer_cache_dir = os.path.join(compile_parent, ".cache", "flashinfer")
    for path in (cache_root, tmp_root, triton_cache_root, inductor_cache_root, flashinfer_cache_dir):
        try:
            os.makedirs(path, exist_ok=True)
        except Exception:
            pass

    os.environ["TRITON_CACHE_DIR"] = triton_cache_root
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_cache_root
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", compile_parent)
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE", "0")
    os.environ.setdefault("TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE", "1")
    try:
        from torch._inductor import config as inductor_config

        inductor_config.fx_graph_cache = True
        if hasattr(inductor_config, "fx_graph_remote_cache"):
            inductor_config.fx_graph_remote_cache = False
        if hasattr(inductor_config, "bundle_triton_into_fx_graph_cache"):
            inductor_config.bundle_triton_into_fx_graph_cache = True
        if hasattr(inductor_config, "autotune_local_cache"):
            inductor_config.autotune_local_cache = True
        if hasattr(inductor_config, "compile_threads"):
            inductor_config.compile_threads = min(16, max(4, os.cpu_count() or 8))
    except Exception:
        pass
    try:
        from torch._functorch import config as functorch_config

        if hasattr(functorch_config, "enable_autograd_cache"):
            functorch_config.enable_autograd_cache = True
    except Exception:
        pass
    try:
        from torch._inductor.runtime import cache_dir_utils

        if hasattr(cache_dir_utils.cache_dir, "cache_clear"):
            cache_dir_utils.cache_dir.cache_clear()
    except Exception:
        pass
    try:
        import triton

        knobs = getattr(triton, "knobs", None)
        cache_knobs = getattr(knobs, "cache", None) if knobs is not None else None
        if cache_knobs is not None and hasattr(cache_knobs, "dir"):
            cache_knobs.dir = triton_cache_root
    except Exception:
        pass

    app.state._compile_cache_hydrated = hydrate_compile_cache_from_gcs(compile_parent)
    app.state._megacache_hydrated = load_megacache_artifacts(compile_parent)
    app.state._compile_cache_root = compile_parent
    app.state._compile_cache_count_before = (
        sum(len(files) for _, _, files in os.walk(compile_parent)) if os.path.isdir(compile_parent) else 0
    )
    return triton_cache_root, inductor_cache_root
