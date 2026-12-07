"""Startup model initialization orchestration for API server lifespan."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import os
from pathlib import Path
import threading
from typing import Any, Callable

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from acestep.model_downloader import get_checkpoints_dir
from acestep.gpu_config import (
    VRAM_AUTO_OFFLOAD_THRESHOLD_GB,
    get_gpu_config,
    set_global_gpu_config,
)
from acestep.api import cache, gcs, kernels, nanovllm
from acestep.api.startup_llm_init import initialize_llm_at_startup


def do_model_initialization(
    *,
    app: Any,
    handler: Any,
    llm_handler: Any,
    handler2: Any,
    handler3: Any,
    config_path2: str,
    config_path3: str,
    get_project_root: Callable[[], str],
    get_model_name: Callable[[str], str],
    ensure_model_downloaded: Callable[[str, str], str],
    env_bool: Callable[[str, bool], bool],
) -> None:
    """Download and load DiT, VAE, and optional LLM models.

    This is the actual model initialization logic, callable both at startup
    (when ``ACESTEP_NO_INIT=false``) and lazily on first request.
    """

    gpu_config = app.state.gpu_config
    gpu_memory_gb = gpu_config.gpu_memory_gb
    auto_offload = gpu_memory_gb > 0 and gpu_memory_gb < VRAM_AUTO_OFFLOAD_THRESHOLD_GB

    compile_root = getattr(app.state, "_compile_cache_root", None)
    compile_files_before = (
        sum(len(f) for _, _, f in os.walk(compile_root))
        if (compile_root and os.path.isdir(compile_root))
        else 0
    )
    print("[API Server] Initializing models...")
    if auto_offload:
        print("[API Server] Auto-enabling CPU offload (GPU < 16GB)")
    elif gpu_memory_gb > 0:
        print("[API Server] CPU offload disabled by default (GPU >= 16GB)")
    else:
        print("[API Server] No GPU detected, running on CPU")

    project_root = get_project_root()
    config_path = os.getenv("ACESTEP_CONFIG_PATH", "acestep-v15-turbo")
    device = os.getenv("ACESTEP_DEVICE", "auto")
    use_flash_attention = env_bool("ACESTEP_USE_FLASH_ATTENTION", True)

    offload_to_cpu_env = os.getenv("ACESTEP_OFFLOAD_TO_CPU")
    if offload_to_cpu_env is not None:
        offload_to_cpu = env_bool("ACESTEP_OFFLOAD_TO_CPU", False)
    else:
        offload_to_cpu = auto_offload
        if auto_offload:
            print("[API Server] Auto-setting offload_to_cpu=True based on GPU memory")

    offload_dit_to_cpu = env_bool("ACESTEP_OFFLOAD_DIT_TO_CPU", False)
    compile_model = (
        False
        if (torch is not None and torch.cuda.is_available())
        else env_bool("ACESTEP_COMPILE_MODEL", False)
    )

    checkpoint_dir = str(get_checkpoints_dir())
    os.makedirs(checkpoint_dir, exist_ok=True)

    init_kwargs = {
        "project_root": project_root,
        "device": device,
        "use_flash_attention": use_flash_attention,
        "compile_model": compile_model,
        "offload_to_cpu": offload_to_cpu,
        "offload_dit_to_cpu": offload_dit_to_cpu,
    }
    gcs_bucket = os.getenv("ACESTEP_GCS_BUCKET", "").strip()
    active_slots = [
        (slot_handler, slot_config, suffix, get_model_name(slot_config))
        for slot_handler, slot_config, suffix in (
            (handler, config_path, ""),
            (handler2, config_path2, "2"),
            (handler3, config_path3, "3"),
        )
        if slot_config
    ]
    staged_models: set[str] = set()
    if gcs_bucket:
        os.makedirs(checkpoint_dir, exist_ok=True)
        lm_name = get_model_name(os.getenv("ACESTEP_LM_MODEL_PATH", "acestep-5Hz-lm-1.7B")) or "acestep-5Hz-lm-1.7B"
        shared_prefixes = ["vae", "scragvae", "Qwen3-Embedding-0.6B", lm_name, "roformer", "demucs", "modules", "hub"]
        first_model = active_slots[0][3] if active_slots else ""
        if first_model and first_model not in shared_prefixes:
            shared_prefixes.append(first_model)
            staged_models.add(first_model)
        gcs.stage_gcs_prefixes(gcs_bucket, shared_prefixes, checkpoint_dir)

    prefetch_pool = ThreadPoolExecutor(max_workers=1) if (gcs_bucket and len(active_slots) > 1) else None
    prefetch_future = None
    prefetch_model = ""
    try:
        for idx, (slot_handler, slot_config, suffix, model_name) in enumerate(active_slots):
            initialized_attr = f"_initialized{suffix}"
            error_attr = f"_init_error{suffix}"
            setattr(app.state, initialized_attr, False)
            setattr(app.state, error_attr, None)
            print(f"[API Server] Loading DiT slot {suffix or '1'}: {model_name}", flush=True)
            try:
                if slot_handler is None:
                    raise RuntimeError(f"No handler for configured model {slot_config}")
                if prefetch_future is not None and prefetch_model == model_name:
                    prefetch_future.result()
                    staged_models.add(model_name)
                    prefetch_future = None
                    prefetch_model = ""
                elif gcs_bucket and model_name and model_name not in staged_models:
                    gcs.stage_gcs_prefixes(gcs_bucket, [model_name], checkpoint_dir)
                    staged_models.add(model_name)
                if model_name:
                    ensure_model_downloaded(model_name, checkpoint_dir)
                if not suffix:
                    ensure_model_downloaded("vae", checkpoint_dir)
                slot_init_kwargs = dict(init_kwargs)
                if suffix and handler is not None and hasattr(handler, "__dict__"):
                    primary_vars = vars(handler)
                    if primary_vars.get("vae") is not None:
                        slot_init_kwargs["shared_vae"] = primary_vars["vae"]
                    if primary_vars.get("text_encoder") is not None and primary_vars.get("text_tokenizer") is not None:
                        slot_init_kwargs["shared_text_encoder"] = primary_vars["text_encoder"]
                        slot_init_kwargs["shared_text_tokenizer"] = primary_vars["text_tokenizer"]
                status_msg, ok = slot_handler.initialize_service(config_path=slot_config, **slot_init_kwargs)
                if not ok:
                    raise RuntimeError(status_msg)
                if gcs_bucket and model_name:
                    from acestep.api.adapters import checkpoint_fingerprint

                    fps = getattr(app.state, "checkpoint_fingerprints", None)
                    if not isinstance(fps, dict):
                        fps = {}
                        app.state.checkpoint_fingerprints = fps
                    fp = checkpoint_fingerprint(Path(checkpoint_dir) / model_name)
                    fps[slot_config] = fp
                    fps[model_name] = fp
                    gcs.evict_staged_weights(os.path.join(checkpoint_dir, model_name))
                    staged_models.discard(model_name)
                # Overlap GCS download of Slot N+1 with Slot N warmup now that Slot N's 18.58 GiB shards are evicted.
                if prefetch_pool is not None and idx + 1 < len(active_slots):
                    next_model = active_slots[idx + 1][3]
                    if next_model and next_model not in staged_models:
                        prefetch_model = next_model
                        prefetch_future = prefetch_pool.submit(
                            gcs.stage_gcs_prefixes, gcs_bucket, [next_model], checkpoint_dir
                        )
                slot_handler._lora_hot_cache_enabled = env_bool("ACESTEP_LORA_HOT_CACHE", True)
                if getattr(slot_handler, "gpu_config", None) is not None:
                    slot_handler.gpu_config.save_memory_mode = env_bool("ACESTEP_SAVE_MEMORY", True)
                if suffix and handler is not None:
                    reassigned = False
                    if getattr(handler, "vae", None) is not None and getattr(slot_handler, "vae", None) is not handler.vae:
                        slot_handler.vae = handler.vae
                        reassigned = True
                    if getattr(handler, "text_encoder", None) is not None and getattr(slot_handler, "text_encoder", None) is not handler.text_encoder:
                        slot_handler.text_encoder = handler.text_encoder
                        reassigned = True
                    if getattr(handler, "text_tokenizer", None) is not None and getattr(slot_handler, "text_tokenizer", None) is not handler.text_tokenizer:
                        slot_handler.text_tokenizer = handler.text_tokenizer
                        reassigned = True
                    if reassigned:
                        gc.collect()
                        if torch is not None and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                if getattr(slot_handler, "model", None) is not None:
                    if hasattr(slot_handler.model, "_orig_mod"):
                        slot_handler.model = slot_handler.model._orig_mod
                    if torch is not None and model_name in ("acestep-v15-xl-sft", "acestep-v15-xl-base"):
                        from acestep.core.generation.handler.lora.adapter import attach_static_lora_slot

                        attached_slot = attach_static_lora_slot(slot_handler, slot_model=model_name)
                        if attached_slot is not None:
                            print(
                                f"[API Server] StaticLoRASlot attached to {model_name} "
                                f"({len(attached_slot.modules)} projections, max_rank={attached_slot.max_rank})",
                                flush=True,
                            )
                    kernels.install_windowed_cfg_acceleration(slot_handler.model)
                    if env_bool("ACESTEP_COMPILE_MODEL", True):
                        kernels.install_fused_dit_kernels(slot_handler.model)
                    kernels.warmup_handler_pipeline(slot_handler)
                if not suffix:
                    kernels.compile_and_warmup_vae_decoder(slot_handler)
                elif suffix == "3" and gpu_memory_gb < 64.0:
                    kernels.install_cpu_parked_decoder(slot_handler)
                elif suffix == "3":
                    print(
                        f"[API Server] Slot 3 ({model_name}) kept fully GPU-resident ({gpu_memory_gb:.1f} GB VRAM)",
                        flush=True,
                    )
            except Exception as exc:
                setattr(app.state, error_attr, str(exc))
                raise
            setattr(app.state, initialized_attr, True)
            print(f"[API Server] DiT slot {suffix or '1'} loaded: {model_name}", flush=True)
    finally:
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=True, cancel_futures=True)

    app.state._service_init_kwargs = init_kwargs
    app.state._checkpoint_dir = checkpoint_dir
    app.state._ensure_model_downloaded = ensure_model_downloaded

    initialize_llm_at_startup(
        app=app,
        llm_handler=llm_handler,
        gpu_config=gpu_config,
        device=device,
        offload_to_cpu=offload_to_cpu,
        checkpoint_dir=checkpoint_dir,
        get_model_name=get_model_name,
        ensure_model_downloaded=ensure_model_downloaded,
        env_bool=env_bool,
    )
    if gcs_bucket:
        lm_name = get_model_name(os.getenv("ACESTEP_LM_MODEL_PATH", "acestep-5Hz-lm-1.7B")) or "acestep-5Hz-lm-1.7B"
        for dir_to_evict in (lm_name, "Qwen3-Embedding-0.6B"):
            gcs.evict_staged_weights(os.path.join(checkpoint_dir, dir_to_evict))
    # nanovllm's ModelRunner.__init__ calls torch.set_default_device("cpu") instead of None,
    # leaving a DeviceContext(cpu) on PyTorch's global TorchFunctionMode stack that invalidates
    # every TorchDynamo compiled graph (all DiT layers + VAE) warmed up before LLM init.
    if torch is not None and hasattr(torch, "set_default_device"):
        torch.set_default_device(None)
    nanovllm.install_fast_nanovllm(llm_handler)
    nanovllm.warmup_llm_pipeline(llm_handler)
    if torch is not None and hasattr(torch, "set_default_device"):
        torch.set_default_device(None)

    if env_bool("ACESTEP_INIT_DEMUCS", True):
        try:
            from acestep.api.http.separate import get_separator

            get_separator()
            print("[API Server] Demucs htdemucs separator warm-loaded")
        except Exception as exc:
            print(f"[API Server] Warning: Demucs warm-load skipped: {exc}")

    if env_bool("ACESTEP_INIT_ROFORMER", True):
        roformer_dir = os.getenv("ACESTEP_ROFORMER_DIR", "").strip() or os.path.join(checkpoint_dir, "roformer")
        roformer_model = os.getenv("ACESTEP_ROFORMER_MODEL", "model_bs_roformer_ep_317_sdr_12.9755.ckpt")
        if os.path.isfile(os.path.join(roformer_dir, roformer_model)):
            try:
                from acestep.api.http.separate import get_roformer_separator

                os.environ.setdefault("ACESTEP_ROFORMER_DIR", roformer_dir)
                get_roformer_separator(model_dir=Path(roformer_dir), model_file=roformer_model)
                print("[API Server] BS-RoFormer ep.317 separator warm-loaded on GPU")
            except Exception as exc:
                print(f"[API Server] Warning: BS-RoFormer warm-load skipped: {exc}")

    try:
        from acestep.api.gpu import ensure_all_handlers_threadsafe

        ensure_all_handlers_threadsafe(app.state)
    except Exception:
        pass

    print("[API Server] All models initialized successfully!")
    if compile_root and os.getenv("ACESTEP_COMPILE_CACHE_GCS"):
        compile_files_after = (
            sum(len(f) for _, _, f in os.walk(compile_root)) if os.path.isdir(compile_root) else 0
        )
        if (
            not getattr(app.state, "_compile_cache_hydrated", False)
            or not getattr(app.state, "_megacache_hydrated", False)
            or compile_files_after > compile_files_before
        ):
            cache.save_megacache_artifacts(compile_root)
            threading.Thread(
                target=cache.publish_compile_cache_to_gcs,
                args=(compile_root,),
                kwargs={"save_megacache": False},
                daemon=True,
            ).start()


def initialize_models_at_startup(
    *,
    app: Any,
    handler: Any,
    llm_handler: Any,
    handler2: Any,
    handler3: Any,
    config_path2: str,
    config_path3: str,
    get_project_root: Callable[[], str],
    get_model_name: Callable[[str], str],
    ensure_model_downloaded: Callable[[str, str], str],
    env_bool: Callable[[str, bool], bool],
) -> None:
    """Detect GPU configuration and optionally initialize models at startup.

    By default models are NOT loaded at startup (lazy-loaded on first request).
    Set ``ACESTEP_NO_INIT=false`` to force eager loading at startup.
    """
    os.environ.setdefault("ACESTEP_VAE_DECODE_CHUNK_SIZE", "1536")
    os.environ.setdefault("ACESTEP_MPS_DECODE_OFFLOAD", "false")
    os.environ.setdefault("ACESTEP_SAVE_MEMORY", "true")
    if torch is not None and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    no_init = env_bool("ACESTEP_NO_INIT", True)
    gpu_config = get_gpu_config()
    gpu_config.save_memory_mode = env_bool("ACESTEP_SAVE_MEMORY", True)
    set_global_gpu_config(gpu_config)
    app.state.gpu_config = gpu_config

    gpu_memory_gb = gpu_config.gpu_memory_gb

    print(f"\n{'='*60}")
    print("[API Server] GPU Configuration Detected:")
    print(f"{'='*60}")
    print(f"  GPU Memory: {gpu_memory_gb:.2f} GB")
    print(f"  Configuration Tier: {gpu_config.tier}")
    print(f"  Max Duration (with LM): {gpu_config.max_duration_with_lm}s")
    print(f"  Max Duration (without LM): {gpu_config.max_duration_without_lm}s")
    print(f"  Max Batch Size (with LM): {gpu_config.max_batch_size_with_lm}")
    print(f"  Max Batch Size (without LM): {gpu_config.max_batch_size_without_lm}")
    print(f"  Default LM Init: {gpu_config.init_lm_default}")
    print(f"  Available LM Models: {gpu_config.available_lm_models or 'None'}")
    print(f"{'='*60}\n")

    # Store init kwargs on app.state so lazy initialization can reuse them
    app.state._model_init_kwargs = dict(
        handler=handler,
        llm_handler=llm_handler,
        handler2=handler2,
        handler3=handler3,
        config_path2=config_path2,
        config_path3=config_path3,
        get_project_root=get_project_root,
        get_model_name=get_model_name,
        ensure_model_downloaded=ensure_model_downloaded,
        env_bool=env_bool,
    )

    if no_init:
        print("[API Server] Models will be lazy-loaded on first request")
        print("[API Server] Set ACESTEP_NO_INIT=false to load models at startup")
        print("[API Server] Server is ready to accept requests (models not loaded yet)")
        return

    print("[API Server] Eager model loading enabled (ACESTEP_NO_INIT=false)")
    do_model_initialization(
        app=app,
        **app.state._model_init_kwargs,
    )
