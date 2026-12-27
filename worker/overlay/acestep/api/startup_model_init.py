"""Startup model initialization orchestration for API server lifespan."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
import gc
import os
from pathlib import Path
import threading
import time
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


def _resolve_lm_model_name(get_model_name: Callable[[str], str], gpu_memory_gb: float = 96.0) -> str:
    """Resolve 5Hz LM model name, defaulting unconditionally to MIT acestep-5Hz-lm-4B."""
    _ = gpu_memory_gb
    raw = (os.getenv("ACESTEP_LM_MODEL_PATH") or "").strip()
    if raw:
        return get_model_name(raw) or raw
    default_lm = "acestep-5Hz-lm-4B"
    return get_model_name(default_lm) or default_lm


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
    os.environ.setdefault("ACESTEP_CHECKPOINTS_DIR", checkpoint_dir)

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
    boot_t0 = time.monotonic()
    staged_models: set[str] = set()
    vae_checkpoint = (os.getenv("ACESTEP_VAE_CHECKPOINT") or "").strip()
    use_custom_vae = bool(vae_checkpoint and vae_checkpoint.lower() not in ("official", "vae"))
    lm_name = _resolve_lm_model_name(get_model_name, gpu_memory_gb)
    if not (os.getenv("ACESTEP_LM_MODEL_PATH") or "").strip():
        os.environ["ACESTEP_LM_MODEL_PATH"] = lm_name

    # Keep strictly ONE active stage_gcs_prefixes call at a time (max_workers=1) so
    # Cloud Run VPC egress (~188 MB/s aggregate) is never starved by 150+ competing TLS
    # streams. Stage only Slot 1's minimal prerequisites synchronously (~10.7 GiB vs
    # 20.87 GiB), then stream Slot 2 -> Slot 3 -> LM/MSST/voice -> HSVC serially in the
    # background while the GPU loads & warms each DiT slot.
    prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gcs-prefetch") if gcs_bucket else None
    dit_futures: dict[str, Future[Any]] = {}
    deferred_shared_future: Future[Any] | None = None
    hsvc_future: Future[Any] | None = None
    tokenizer_thread: threading.Thread | None = None

    def _start_tokenizer_preload() -> None:
        nonlocal tokenizer_thread
        if (
            tokenizer_thread is None
            and llm_handler is not None
            and callable(getattr(llm_handler, "preload_tokenizer", None))
            and os.path.isdir(os.path.join(checkpoint_dir, lm_name))
        ):
            tokenizer_thread = threading.Thread(
                target=llm_handler.preload_tokenizer,
                args=(checkpoint_dir, lm_name),
                kwargs={"max_duration": int(getattr(gpu_config, "max_duration_with_lm", 240))},
                name="lm-tokenizer-preload",
                daemon=True,
            )
            tokenizer_thread.start()

    try:
        if gcs_bucket and prefetch_pool is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)
            vae_prefixes = (
                [vae_checkpoint]
                if (use_custom_vae and not os.path.isabs(vae_checkpoint))
                else ([] if use_custom_vae else ["vae"])
            )
            msst_latest_prefixes = [
                "msst/6stem/latest",
                "msst/drum_kit/latest",
                "msst/dereverb/latest",
                "msst/debleed/latest",
            ]
            first_model = active_slots[0][3] if active_slots else ""
            slot1_prefixes = [*vae_prefixes, "Qwen3-Embedding-0.6B"]
            if first_model and first_model not in slot1_prefixes:
                slot1_prefixes.append(first_model)
                staged_models.add(first_model)
            gcs.stage_gcs_prefixes(
                gcs_bucket,
                slot1_prefixes,
                checkpoint_dir,
                exclude_prefixes=("voice/duality-kara2/",),
            )

            # Enqueue Slot 2 -> Slot 3 -> LM/MSST/voice -> HSVC strictly serially on 1 worker.
            for _, _, _, m_name in active_slots[1:]:
                if m_name and m_name not in staged_models and m_name not in dit_futures:
                    dit_futures[m_name] = prefetch_pool.submit(
                        gcs.stage_gcs_prefixes,
                        gcs_bucket,
                        [m_name],
                        checkpoint_dir,
                    )

            deferred_prefixes = [lm_name, *msst_latest_prefixes, "cleanroom/livesynth/latest", "voice"]

            def _stage_deferred_and_preload_tokenizer() -> None:
                gcs.stage_gcs_prefixes(
                    gcs_bucket,
                    deferred_prefixes,
                    checkpoint_dir,
                    exclude_prefixes=("voice/duality-kara2/",),
                )
                # Overlap ~31s pure-CPU 5Hz LM tokenizer + FSM build with remaining DiT warmup.
                _start_tokenizer_preload()

            deferred_shared_future = prefetch_pool.submit(_stage_deferred_and_preload_tokenizer)

            def _stage_hsvc_artifacts() -> None:
                for uri_env, default_uri, local_sub in (
                    ("HSVC_BASE_GCS", "gs://rawchunks-acestep-us-central1/hsvc-clean/checkpoints/latest/", "voice/hsvc-base"),
                    ("HSVC_REF_ENC_GCS", "gs://rawchunks-acestep-us-central1/hsvc-clean/ref_enc/latest/", "voice/ref_enc"),
                ):
                    parsed = gcs._parse_gcs_uri(os.getenv(uri_env, default_uri))
                    if parsed is not None:
                        bucket_name, prefix_path = parsed
                        if prefix_path.endswith(".pth"):
                            prefix_path = os.path.dirname(prefix_path)
                        if prefix_path:
                            try:
                                gcs.stage_gcs_prefixes(bucket_name, [prefix_path], os.path.join(checkpoint_dir, local_sub))
                            except Exception as exc:
                                print(f"[API Server] Optional voice artifact {uri_env} not staged yet: {exc}", flush=True)

            hsvc_future = prefetch_pool.submit(_stage_hsvc_artifacts)
        else:
            _start_tokenizer_preload()

        for idx, (slot_handler, slot_config, suffix, model_name) in enumerate(active_slots):
            initialized_attr = f"_initialized{suffix}"
            error_attr = f"_init_error{suffix}"
            setattr(app.state, initialized_attr, False)
            setattr(app.state, error_attr, None)
            print(f"[API Server] Loading DiT slot {suffix or '1'}: {model_name}", flush=True)
            try:
                if slot_handler is None:
                    raise RuntimeError(f"No handler for configured model {slot_config}")
                if model_name and model_name in dit_futures:
                    dit_futures.pop(model_name).result()
                    staged_models.add(model_name)
                elif gcs_bucket and model_name and model_name not in staged_models:
                    gcs.stage_gcs_prefixes(gcs_bucket, [model_name], checkpoint_dir)
                    staged_models.add(model_name)
                if model_name:
                    ensure_model_downloaded(model_name, checkpoint_dir)
                if not suffix and not use_custom_vae:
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
                    if not bool(getattr(getattr(slot_handler.model, "config", None), "is_turbo", False)):
                        kernels.install_avcache_acceleration(slot_handler.model)
                    kernels.warmup_handler_pipeline(slot_handler)
                if suffix == "3" and gpu_memory_gb < 64.0:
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

        if deferred_shared_future is not None:
            deferred_shared_future.result()
            if not os.path.isdir(os.path.join(checkpoint_dir, lm_name)):
                raise FileNotFoundError(
                    f"Configured 5Hz LM checkpoint '{lm_name}' not found in gs://{gcs_bucket}/{lm_name}/ "
                    "(stage weights via backend/worker/stage.py before deploying)."
                )
        if hsvc_future is not None:
            hsvc_future.result()
    finally:
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=True, cancel_futures=True)

    app.state._service_init_kwargs = init_kwargs
    app.state._checkpoint_dir = checkpoint_dir
    app.state._ensure_model_downloaded = ensure_model_downloaded

    if tokenizer_thread is not None and tokenizer_thread.is_alive():
        tokenizer_thread.join()

    nanovllm.configure_kv_memory_utilization(llm_handler)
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
        lm_name = _resolve_lm_model_name(get_model_name, gpu_memory_gb)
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

    # Compile & warm VAE decoder AFTER nanovllm init + set_default_device(None) so
    # nanovllm's DeviceContext(cpu) never invalidates the compiled Triton VAE graph.
    if getattr(handler, "vae", None) is not None:
        kernels.compile_and_warmup_vae_decoder(handler)
        for extra_handler in (handler2, handler3):
            if extra_handler is not None and getattr(extra_handler, "vae", None) is not handler.vae:
                extra_handler.vae = handler.vae

    try:
        from acestep.api.http import watermark as watermark_mod

        if watermark_mod.is_watermark_enabled():
            gen = watermark_mod.get_generator()
            wm_warmup_sec = max(1, int(getattr(watermark_mod, "DEFAULT_CHUNK_SECONDS", 60)))
            if torch is not None and gen is not None:
                wm_dev = "cuda" if torch.cuda.is_available() else "cpu"
                dummy_wm = torch.zeros((2, 48000 * wm_warmup_sec), device=wm_dev, dtype=torch.float32)
                _ = watermark_mod.watermark_waveform(dummy_wm, sample_rate=48000, generator=gen)
                del dummy_wm
                # Warm batched b=2 60s chunk shape (exact 180s b=2 VAE chunk pipeline shape)
                # so cuDNN conv plans and cached GPU resamplers never JIT on the first request.
                if torch.cuda.is_available():
                    dummy_wm_b2 = torch.zeros((2, 2, 48000 * wm_warmup_sec), device=wm_dev, dtype=torch.float32)
                    _ = watermark_mod.watermark_batch(dummy_wm_b2, sample_rate=48000, generator=gen)
                    del dummy_wm_b2
                    torch.cuda.synchronize()
            print(f"[API Server] AudioSeal 0.2.1 watermark generator warm-loaded on GPU ({wm_warmup_sec}s chunk, b=1,2)")
    except Exception as exc:
        print(f"[API Server] Warning: AudioSeal warm-load skipped: {exc}")

    if env_bool("ACESTEP_INIT_MSST", True):
        try:
            from acestep.api.http import separate as separate_mod

            for msst_mode in ("6stem", "drum_kit", "dereverb", "debleed"):
                if separate_mod.is_msst_ready(msst_mode):
                    try:
                        separate_mod.warmup_msst_separator(msst_mode)
                        print(
                            f"[API Server] Clean-room MSST '{msst_mode}' separator warm-loaded and warmed up on GPU",
                            flush=True,
                        )
                    except Exception as mode_exc:
                        print(
                            f"[API Server] Warning: Clean-room MSST '{msst_mode}' warm-load skipped: {mode_exc}",
                            flush=True,
                        )
                else:
                    print(
                        f"[API Server] Clean-room MSST '{msst_mode}' checkpoint not staged; skipping startup warmup",
                        flush=True,
                    )
        except Exception as exc:
            print(f"[API Server] Warning: Clean-room MSST warm-load skipped: {exc}", flush=True)

    if env_bool("ACESTEP_INIT_LIVESYNTH", True):
        try:
            from acestep.api.http import synth as synth_mod

            if synth_mod.is_livesynth_ready():
                synth_mod.warmup_livesynth()
                print(
                    "[API Server] Clean-room LiveSynth 'livesynth-clean' warm-loaded in BF16 on GPU",
                    flush=True,
                )
            else:
                print(
                    "[API Server] Clean-room LiveSynth checkpoint not staged; skipping startup warmup",
                    flush=True,
                )
        except Exception as exc:
            print(f"[API Server] Warning: Clean-room LiveSynth warm-load skipped: {exc}", flush=True)

    if env_bool("ACESTEP_INIT_SWAPPER", True):
        try:
            from acestep.api.http import swap as swap_mod

            if swap_mod.is_hsvc_staged():
                swapper = swap_mod.get_swapper()
                import numpy as np

                t_grid = np.arange(48000 * 2, dtype=np.float32) / 48000.0
                dummy_2s = (0.1 * np.sin(2.0 * np.pi * 220.0 * t_grid)).astype(np.float32)
                base_model = getattr(swapper, "_base_model", None)
                base_cfg = getattr(base_model, "config", None)
                target_sr = int(getattr(base_cfg, "sample_rate", 48000))
                hop_in = int(getattr(base_cfg, "hop_in", 480))
                swapper_device = getattr(swapper, "device", "cpu")

                def _warmup_swapper() -> None:
                    if hasattr(swapper, "_extract_features_swiftf0"):
                        feats = swapper._extract_features_swiftf0(
                            dummy_2s,
                            48000,
                            target_sr,
                            hop_in,
                            index_rate=0.0,
                            return_v4=True,
                        )
                        if (
                            getattr(swapper, "oneshot_ready", False)
                            and getattr(swapper, "ref_encoder", None) is not None
                            and base_model is not None
                            and hasattr(swapper, "_synthesize")
                        ):
                            with swap_mod._autocast_for_module(swapper.ref_encoder, swapper_device):
                                ref_timbre = swapper.ref_encoder.encode_audio(dummy_2s, 48000)
                            _ = swapper._synthesize(
                                base_model,
                                feats,
                                pitch_shift_st=0.0,
                                ref_timbre=ref_timbre,
                            )

                cuda_ready = (
                    torch is not None
                    and torch.cuda.is_available()
                    and hasattr(torch.cuda, "stream")
                )
                swap_stream = swap_mod._get_swap_stream() if (cuda_ready and hasattr(swap_mod, "_get_swap_stream")) else None
                if swap_stream is not None:
                    if hasattr(swap_stream, "wait_stream") and hasattr(torch.cuda, "current_stream"):
                        swap_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(swap_stream):
                        _warmup_swapper()
                    swap_stream.synchronize()
                else:
                    _warmup_swapper()
                if torch is not None and torch.cuda.is_available() and hasattr(torch.cuda, "synchronize"):
                    torch.cuda.synchronize()
                print(
                    f"[API Server] HSVC Swapper warm-loaded on GPU "
                    f"(oneshot_ready={bool(getattr(swapper, 'oneshot_ready', False))}) "
                    f"[dtype={getattr(base_model, '_hsvc_compute_dtype', 'unknown')}]",
                    flush=True,
                )
        except Exception as exc:
            print(f"[API Server] Warning: HSVC Swapper warm-load skipped: {exc}", flush=True)

    if env_bool("ACESTEP_INIT_ISOLATOR", True):
        try:
            from acestep.api.http import clean as clean_mod

            if clean_mod.default_inworld_model_path().is_file():
                clean_mod.warmup_inworld_isolator()
                print(
                    f"[API Server] Inworld VoiceIsolator & SwiftF0 pool ({clean_mod.SWIFTF0_POOL_SIZE} sessions) warm-loaded on GPU",
                    flush=True,
                )
        except Exception as exc:
            print(f"[API Server] Warning: Inworld VoiceIsolator warm-load skipped: {exc}", flush=True)

    try:
        from acestep.api.gpu import ensure_all_handlers_threadsafe

        ensure_all_handlers_threadsafe(app.state)
    except Exception as exc:
        print(f"[API Server] Warning: Handler thread-safety wrapper skipped: {exc}")

    # Final post-init tiled_decode warmup AFTER AudioSeal, MSST, and
    # ensure_all_handlers_threadsafe(), executed on app.state.executor so the compiled
    # VAE + pipelined AudioSeal graph is verified on the exact worker thread as live jobs.
    if (
        torch is not None
        and torch.cuda.is_available()
        and getattr(handler, "vae", None) is not None
        and hasattr(handler, "tiled_decode")
    ):
        def _final_vae_executor_warmup() -> None:
            vae_param = next(handler.vae.parameters())
            vae_dtype = getattr(handler.vae, "dtype", vae_param.dtype)
            load_ctx_fn = getattr(handler, "_load_model_context", None)
            load_ctx = load_ctx_fn("vae") if callable(load_ctx_fn) else contextlib.nullcontext()
            wm_pipe_ctx = contextlib.nullcontext
            try:
                from acestep.api.http import watermark as wm_mod

                if wm_mod.is_watermark_enabled() and hasattr(wm_mod, "chunk_watermark_pipeline_context"):
                    wm_pipe_ctx = lambda: wm_mod.chunk_watermark_pipeline_context(sample_rate=48000)
            except Exception:
                pass
            with torch.inference_mode():
                with load_ctx:
                    for bsz in (1, 2):
                        z_1500 = torch.zeros((bsz, 64, 1500), device=vae_param.device, dtype=vae_dtype)
                        if callable(getattr(handler.vae, "decode", None)):
                            _ = handler.vae.decode(z_1500)
                        _ = handler.tiled_decode(z_1500, offload_wav_to_cpu=False)
                        del z_1500
                    # Warm exact 180s b=2 SLA shape with chunk-pipelined AudioSeal active.
                    z_4500_b2 = torch.zeros((2, 64, 4500), device=vae_param.device, dtype=vae_dtype)
                    with wm_pipe_ctx():
                        _ = handler.tiled_decode(z_4500_b2, offload_wav_to_cpu=False)
                    del z_4500_b2
                    pred_latents = torch.zeros((1, 5250, 64), device=vae_param.device, dtype=torch.float32)
                    pred_latents_for_decode = pred_latents.transpose(1, 2).contiguous().to(vae_dtype)
                    del pred_latents
                    _ = handler.tiled_decode(pred_latents_for_decode, offload_wav_to_cpu=False)
                    del pred_latents_for_decode
            torch.cuda.synchronize()

        try:
            executor = getattr(app.state, "executor", None)
            on_executor_thread = threading.current_thread() in (getattr(executor, "_threads", None) or ())
            if executor is not None and not on_executor_thread:
                executor.submit(_final_vae_executor_warmup).result()
            else:
                _final_vae_executor_warmup()
            print(
                "[API Server] Final post-init executor VAE warmup verified "
                "([1,64,1500], [2,64,1500], [2,64,4500]+AudioSeal, [1,64,5250])"
            )
        except Exception as exc:
            print(f"[API Server] Warning: Final post-init executor VAE warmup skipped: {exc}")

    print(f"[API Server] All models initialized successfully in {time.monotonic() - boot_t0:.1f}s!", flush=True)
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
