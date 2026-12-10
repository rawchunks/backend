"""FX trace thread-safety, DiT/VAE Triton compilation, CFG acceleration, and startup warmups."""
from __future__ import annotations

import builtins
from functools import update_wrapper
import os
import sys
from threading import RLock, get_ident
import types
from typing import Any, Callable, Optional

_FX_WRAP_LOCK = RLock()
_FX_TRACE_LOCK: RLock | None = None
_FX_TRACE_OWNER_TID: int | None = None


def _get_fx_trace_lock() -> RLock:
    global _FX_TRACE_LOCK
    if _FX_TRACE_LOCK is None:
        try:
            from torch._dynamo import convert_frame

            lock = getattr(convert_frame, "compile_lock", None)
            if lock is not None:
                _FX_TRACE_LOCK = lock
                return _FX_TRACE_LOCK
        except Exception as exc:
            print(f"[Kernels] Using fallback FX trace lock: {exc}", file=sys.stderr)
        _FX_TRACE_LOCK = RLock()
    return _FX_TRACE_LOCK


def _wrap_fx_callable_for_thread(new_fn: Any, orig_fn: Any, owner_tid: int) -> Any:
    def _thread_scoped(*args: Any, **kwargs: Any) -> Any:
        if get_ident() == owner_tid:
            return new_fn(*args, **kwargs)
        return orig_fn(*args, **kwargs)

    try:
        update_wrapper(_thread_scoped, new_fn)
    except Exception as exc:
        print(f"[Kernels] Skipping wrapper metadata copy: {exc}", file=sys.stderr)
    return _thread_scoped


def install_fx_trace_thread_safety(symbolic_trace_mod: Any = None, fx_mod: Any = None) -> bool:
    """Scope ``torch.fx._symbolic_trace`` global patches to the active tracing thread.

    PyTorch 2.10's ``Tracer.trace()`` monkey-patches ``torch.nn.Module.__call__`` and
    ``__getattr__`` process-wide via ``_Patcher``. Under multi-threaded HTTP execution,
    a one-time Dynamo/FX recompile on one slot would otherwise hijack concurrent
    ``nn.Module`` calls on other threads into the active ``PythonKeyTracer``.
    """
    with _FX_WRAP_LOCK:
        if symbolic_trace_mod is None:
            try:
                import torch.fx as _fx
                from torch.fx import _symbolic_trace as _st
            except Exception:
                return False
            symbolic_trace_mod = _st
            if fx_mod is None:
                fx_mod = _fx

        if getattr(symbolic_trace_mod, "_rawchunks_fx_threadsafe", False):
            return True

        tracer_cls = getattr(symbolic_trace_mod, "Tracer", None)
        patcher_cls = getattr(symbolic_trace_mod, "_Patcher", None)
        if tracer_cls is None or patcher_cls is None:
            return False

        orig_trace = getattr(tracer_cls, "trace", None)
        if callable(orig_trace) and not getattr(orig_trace, "_rawchunks_locked", False):
            def _guarded_trace(self_tracer: Any, *args: Any, **kwargs: Any) -> Any:
                global _FX_TRACE_OWNER_TID
                lock = _get_fx_trace_lock()
                with lock:
                    prev_tid = _FX_TRACE_OWNER_TID
                    _FX_TRACE_OWNER_TID = get_ident()
                    try:
                        return orig_trace(self_tracer, *args, **kwargs)
                    finally:
                        _FX_TRACE_OWNER_TID = prev_tid

            _guarded_trace._rawchunks_locked = True
            tracer_cls.trace = _guarded_trace

        orig_patch_method = getattr(patcher_cls, "patch_method", None)
        if callable(orig_patch_method) and not getattr(orig_patch_method, "_rawchunks_locked", False):
            def _scoped_patch_method(
                self_patcher: Any,
                cls: type,
                name: str,
                new_fn: Any,
                deduplicate: bool = True,
            ) -> Any:
                orig_fn = getattr(cls, name)
                if deduplicate and getattr(orig_fn, "__fx_already_patched", False):
                    return None
                if callable(orig_fn) and callable(new_fn):
                    scoped = _wrap_fx_callable_for_thread(new_fn, orig_fn, get_ident())
                    return orig_patch_method(self_patcher, cls, name, scoped, deduplicate=deduplicate)
                return orig_patch_method(self_patcher, cls, name, new_fn, deduplicate=deduplicate)

            _scoped_patch_method._rawchunks_locked = True
            patcher_cls.patch_method = _scoped_patch_method

        orig_patch = getattr(patcher_cls, "patch", None)
        if callable(orig_patch) and not getattr(orig_patch, "_rawchunks_locked", False):
            def _scoped_patch(
                self_patcher: Any,
                frame_dict: dict[str, Any],
                name: str,
                new_fn: Any,
                deduplicate: bool = True,
            ) -> Any:
                if name in frame_dict:
                    orig_fn = frame_dict[name]
                    if deduplicate and getattr(orig_fn, "__fx_already_patched", False):
                        return None
                elif hasattr(builtins, name):
                    orig_fn = getattr(builtins, name)
                else:
                    return orig_patch(self_patcher, frame_dict, name, new_fn, deduplicate=deduplicate)
                if callable(orig_fn) and callable(new_fn):
                    scoped = _wrap_fx_callable_for_thread(new_fn, orig_fn, get_ident())
                    return orig_patch(self_patcher, frame_dict, name, scoped, deduplicate=deduplicate)
                return orig_patch(self_patcher, frame_dict, name, new_fn, deduplicate=deduplicate)

            _scoped_patch._rawchunks_locked = True
            patcher_cls.patch = _scoped_patch

        for fn_name in ("is_fx_tracing", "is_fx_symbolic_tracing"):
            orig_flag_fn = getattr(symbolic_trace_mod, fn_name, None)
            if callable(orig_flag_fn) and not getattr(orig_flag_fn, "_rawchunks_locked", False):
                def _make_scoped_flag(orig_fn: Callable[[], bool]) -> Callable[[], bool]:
                    def _scoped_flag() -> bool:
                        owner = _FX_TRACE_OWNER_TID
                        if owner is not None and get_ident() != owner:
                            return False
                        return orig_fn()

                    _scoped_flag._rawchunks_locked = True
                    return _scoped_flag

                scoped_flag_fn = _make_scoped_flag(orig_flag_fn)
                setattr(symbolic_trace_mod, fn_name, scoped_flag_fn)
                if fx_mod is not None and getattr(fx_mod, fn_name, None) is orig_flag_fn:
                    setattr(fx_mod, fn_name, scoped_flag_fn)

        symbolic_trace_mod._rawchunks_fx_threadsafe = True
        return True


try:
    import torch

    install_fx_trace_thread_safety()
    _compile_dynamic = torch.compile(dynamic=True)
except ImportError:
    torch = None  # type: ignore[assignment]
    _compile_dynamic = lambda fn: fn


@_compile_dynamic
def _fused_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    input_dtype = x.dtype
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return weight * x.to(input_dtype)


def normalize_cfg_interval_end(shift: Any, cfg_interval_end: Any) -> float:
    """Enforce cfg_interval_end == 1.0 whenever shift >= 2.5 to prevent high-noise CFG truncation."""
    cfg_end = float(1.0 if cfg_interval_end is None else cfg_interval_end)
    if float(shift or 1.0) >= 2.5 and cfg_end < 1.0:
        return 1.0
    return cfg_end


def _prepopulate_cross_attn_cache(
    decoder: Any,
    past_key_values: Any,
    encoder_hidden_states: Optional[torch.Tensor],
) -> None:
    """Pre-populate cross-attention K/V cache for all DiT layers before layer execution."""
    if past_key_values is None or encoder_hidden_states is None:
        return
    cross_cache = getattr(past_key_values, "cross_attention_cache", None)
    is_updated = getattr(past_key_values, "is_updated", None)
    if cross_cache is None or len(cross_cache) > 0:
        return
    layers = getattr(decoder, "layers", None)
    if not layers or not hasattr(decoder, "condition_embedder"):
        return
    embedded_enc = decoder.condition_embedder(encoder_hidden_states)
    bsz, tgt_len = embedded_enc.shape[:-1]
    for layer in layers:
        if not getattr(layer, "use_cross_attention", False) or not hasattr(layer, "cross_attn"):
            continue
        cross_attn = layer.cross_attn
        target_shape = (bsz, tgt_len, -1, cross_attn.head_dim)
        key_states = cross_attn.k_norm(cross_attn.k_proj(embedded_enc).view(target_shape)).transpose(1, 2)
        value_states = cross_attn.v_proj(embedded_enc).view(target_shape).transpose(1, 2)
        cross_cache.update(key_states, value_states, cross_attn.layer_idx)
        if is_updated is not None:
            is_updated[cross_attn.layer_idx] = True


def install_windowed_cfg_acceleration(model: Any) -> None:
    """Skip unconditional CFG half-batch evaluation on timesteps outside [cfg_interval_start, cfg_interval_end]."""
    if torch is None:
        return
    decoder = getattr(model, "decoder", None)
    if decoder is None or getattr(decoder, "_windowed_cfg_installed", False):
        return
    if not hasattr(model, "generate_audio") or not hasattr(decoder, "forward"):
        return

    orig_generate_audio = model.generate_audio
    orig_decoder_forward = decoder.forward

    def _check_cancel() -> None:
        try:
            from acestep.api.http.cancel import check_active_job_cancelled
        except ImportError:
            return
        check_active_job_cancelled()

    def _fast_decoder_forward(
        self_decoder: Any,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_r: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        encoder_hidden_states: Optional[torch.Tensor],
        encoder_attention_mask: Optional[torch.Tensor],
        context_latents: Optional[torch.Tensor],
        use_cache: Optional[bool] = None,
        past_key_values: Optional[Any] = None,
        **kwargs: Any,
    ) -> Any:
        from transformers.cache_utils import DynamicCache, EncoderDecoderCache

        _check_cancel()
        effective_use_cache = use_cache if use_cache is not None else getattr(self_decoder.config, "use_cache", True)
        cfg_window = getattr(self_decoder, "_cfg_window", None)
        if cfg_window is not None and hidden_states.shape[0] >= 2 and hidden_states.shape[0] % 2 == 0:
            cfg_start, cfg_end = cfg_window
            t_val = float(timestep[0].item()) if torch.is_tensor(timestep) else float(timestep)
            if t_val < cfg_start or t_val > cfg_end:
                half = hidden_states.shape[0] // 2
                if effective_use_cache:
                    main_kv_id = id(past_key_values) if past_key_values is not None else None
                    if (
                        getattr(self_decoder, "_cond_kv_cache", None) is None
                        or getattr(self_decoder, "_last_main_kv_id", None) != main_kv_id
                    ):
                        self_decoder._cond_kv_cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
                        self_decoder._last_main_kv_id = main_kv_id
                    cond_kv = self_decoder._cond_kv_cache
                else:
                    cond_kv = EncoderDecoderCache(DynamicCache(), DynamicCache())
                sliced_enc = encoder_hidden_states[:half] if encoder_hidden_states is not None else None
                if effective_use_cache:
                    _prepopulate_cross_attn_cache(self_decoder, cond_kv, sliced_enc)
                cond_out = orig_decoder_forward(
                    hidden_states=hidden_states[:half],
                    timestep=timestep[:half] if torch.is_tensor(timestep) else timestep,
                    timestep_r=timestep_r[:half] if torch.is_tensor(timestep_r) else timestep_r,
                    attention_mask=attention_mask[:half] if attention_mask is not None else None,
                    encoder_hidden_states=sliced_enc,
                    encoder_attention_mask=encoder_attention_mask[:half] if encoder_attention_mask is not None else None,
                    context_latents=context_latents[:half] if context_latents is not None else None,
                    use_cache=use_cache,
                    past_key_values=cond_kv,
                    **kwargs,
                )
                vt_cond = cond_out[0]
                return (torch.cat([vt_cond, vt_cond], dim=0), past_key_values) + cond_out[2:]
        if effective_use_cache:
            if past_key_values is None:
                past_key_values = EncoderDecoderCache(DynamicCache(), DynamicCache())
            _prepopulate_cross_attn_cache(self_decoder, past_key_values, encoder_hidden_states)
        return orig_decoder_forward(
            hidden_states=hidden_states,
            timestep=timestep,
            timestep_r=timestep_r,
            attention_mask=attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            context_latents=context_latents,
            use_cache=use_cache,
            past_key_values=past_key_values,
            **kwargs,
        )

    def _fast_generate_audio(self_model: Any, *args: Any, **kwargs: Any) -> Any:
        cfg_start = float(kwargs.get("cfg_interval_start", 0.0))
        shift = float(kwargs.get("shift", 1.0) or 1.0)
        cfg_end = normalize_cfg_interval_end(shift, kwargs.get("cfg_interval_end", 1.0))
        if cfg_end == 1.0 and float(kwargs.get("cfg_interval_end", 1.0)) < 1.0:
            kwargs["cfg_interval_end"] = 1.0
        guidance = float(kwargs.get("diffusion_guidance_scale", kwargs.get("diffusion_guidance_sale", 7.0)))
        if guidance > 1.0 and (cfg_start > 0.0 or cfg_end < 1.0):
            self_model.decoder._cfg_window = (cfg_start, cfg_end)
            self_model.decoder._cond_kv_cache = None
            self_model.decoder._last_main_kv_id = None
        else:
            self_model.decoder._cfg_window = None
        try:
            return orig_generate_audio(*args, **kwargs)
        finally:
            self_model.decoder._cfg_window = None
            self_model.decoder._cond_kv_cache = None
            self_model.decoder._last_main_kv_id = None

    decoder.forward = types.MethodType(_fast_decoder_forward, decoder)
    register_pre = getattr(decoder, "register_forward_pre_hook", None)
    if callable(register_pre) and not getattr(decoder, "_cancel_pre_hook_installed", False):
        def _cancel_pre_hook(_mod: Any, _inputs: Any) -> None:
            _check_cancel()

        register_pre(_cancel_pre_hook)
        decoder._cancel_pre_hook_installed = True
    decoder._cancel_guarded = True
    model.generate_audio = types.MethodType(_fast_generate_audio, model)
    if hasattr(model, "prepare_condition") and not getattr(model, "_fast_prepare_condition_installed", False):
        orig_prepare_condition = model.prepare_condition

        @torch.no_grad()
        def _fast_prepare_condition(
            self_model: Any,
            text_hidden_states: torch.Tensor,
            text_attention_mask: torch.Tensor,
            lyric_hidden_states: torch.Tensor,
            lyric_attention_mask: torch.Tensor,
            refer_audio_acoustic_hidden_states_packed: torch.Tensor,
            refer_audio_order_mask: torch.Tensor,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor,
            silence_latent: torch.Tensor,
            src_latents: torch.Tensor,
            chunk_masks: torch.Tensor,
            is_covers: torch.Tensor,
            precomputed_lm_hints_25Hz: Optional[torch.Tensor] = None,
            audio_codes: Optional[torch.Tensor] = None,
        ) -> Any:
            if (
                precomputed_lm_hints_25Hz is None
                and audio_codes is None
                and is_covers is not None
                and not bool((is_covers > 0).any())
                and hasattr(self_model, "encoder")
            ):
                dtype = hidden_states.dtype
                encoder_hidden_states, encoder_attention_mask = self_model.encoder(
                    text_hidden_states=text_hidden_states,
                    text_attention_mask=text_attention_mask,
                    lyric_hidden_states=lyric_hidden_states,
                    lyric_attention_mask=lyric_attention_mask,
                    refer_audio_acoustic_hidden_states_packed=refer_audio_acoustic_hidden_states_packed,
                    refer_audio_order_mask=refer_audio_order_mask,
                )
                context_latents = torch.cat([src_latents, chunk_masks.to(dtype)], dim=-1)
                return encoder_hidden_states, encoder_attention_mask, context_latents
            return orig_prepare_condition(
                text_hidden_states=text_hidden_states,
                text_attention_mask=text_attention_mask,
                lyric_hidden_states=lyric_hidden_states,
                lyric_attention_mask=lyric_attention_mask,
                refer_audio_acoustic_hidden_states_packed=refer_audio_acoustic_hidden_states_packed,
                refer_audio_order_mask=refer_audio_order_mask,
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                silence_latent=silence_latent,
                src_latents=src_latents,
                chunk_masks=chunk_masks,
                is_covers=is_covers,
                precomputed_lm_hints_25Hz=precomputed_lm_hints_25Hz,
                audio_codes=audio_codes,
            )

        model.prepare_condition = types.MethodType(_fast_prepare_condition, model)
        model._fast_prepare_condition_installed = True
    decoder._windowed_cfg_installed = True


def install_fused_dit_kernels(model: Any) -> None:
    """Compile whole DiT layers with dynamic=True and pre-populated cross-attention cache."""
    if torch is None or not torch.cuda.is_available():
        return
    decoder = getattr(model, "decoder", None)
    if decoder is None or getattr(decoder, "_fused_dit_kernels_installed", False):
        return
    layers = getattr(decoder, "layers", None)
    if not layers:
        return
    install_fx_trace_thread_safety()
    try:
        torch._dynamo.config.capture_scalar_outputs = True
        if hasattr(torch._dynamo.config, "automatic_dynamic_shapes"):
            torch._dynamo.config.automatic_dynamic_shapes = True
        torch._dynamo.config.cache_size_limit = 256
        if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
            torch._dynamo.config.accumulated_cache_size_limit = 1024

        mod = sys.modules.get(decoder.__class__.__module__)
        if mod is not None and hasattr(mod, "apply_rotary_pos_emb") and not getattr(mod, "_rope_compiled", False):
            orig_rope = mod.apply_rotary_pos_emb
            mod.apply_rotary_pos_emb = torch.compile(orig_rope, dynamic=True)
            mod._rope_compiled = True

        def _norm_forward(self_norm: Any, x: torch.Tensor) -> torch.Tensor:
            return _fused_rms_norm(x, self_norm.weight, self_norm.variance_epsilon)

        for layer in layers:
            if not getattr(layer, "_layer_compiled", False):
                layer.forward = torch.compile(layer.forward, dynamic=True)
                layer._layer_compiled = True
        if hasattr(decoder, "norm_out") and getattr(decoder.norm_out, "weight", None) is not None:
            decoder.norm_out.forward = types.MethodType(_norm_forward, decoder.norm_out)

        decoder._fused_dit_kernels_installed = True
        print("[API Server] Whole-layer DiT Triton kernels installed (dynamic=True)")
    except Exception as exc:
        print(f"[API Server] Warning: DiT fused kernel compilation skipped: {exc}")


def _build_warmup_kwargs(
    *,
    silence_latent: Any,
    bsz: int,
    t_len: int,
    text_len: int,
    lyric_len: int,
    text_dim: int,
    with_lm_hints: bool,
    is_turbo: bool,
    device: Any,
    dtype: Any,
    include_dcw_scalers: bool = True,
) -> dict[str, Any]:
    text_hs = torch.zeros((bsz, text_len, text_dim), device=device, dtype=dtype)
    lyric_hs = torch.zeros((bsz, lyric_len, text_dim), device=device, dtype=dtype)
    src_latents = silence_latent[:, :t_len, :].expand(bsz, t_len, -1).to(device=device, dtype=dtype).contiguous()
    chunk_masks = torch.ones((bsz, t_len, 64), device=device, dtype=dtype)
    kwargs: dict[str, Any] = {
        "text_hidden_states": text_hs,
        "text_attention_mask": torch.ones((bsz, text_len), device=device, dtype=torch.bool),
        "lyric_hidden_states": lyric_hs,
        "lyric_attention_mask": torch.ones((bsz, lyric_len), device=device, dtype=torch.bool),
        "refer_audio_acoustic_hidden_states_packed": torch.zeros((bsz, 750, 64), device=device, dtype=dtype),
        "refer_audio_order_mask": torch.arange(bsz, device=device, dtype=torch.long),
        "src_latents": src_latents,
        "silence_latent": src_latents,
        "chunk_masks": chunk_masks,
        "is_covers": torch.full((bsz,), with_lm_hints, device=device, dtype=torch.bool),
        "precomputed_lm_hints_25Hz": src_latents if with_lm_hints else None,
        "infer_steps": 2,
        "infer_method": "ode",
        "dcw_enabled": is_turbo,
        "use_progress_bar": False,
    }
    if include_dcw_scalers:
        kwargs["dcw_scaler"] = 0.02 if with_lm_hints else 0.05
        kwargs["dcw_high_scaler"] = 0.06 if with_lm_hints else 0.02
    if is_turbo:
        kwargs["diffusion_guidance_scale"] = 1.0
    else:
        kwargs["diffusion_guidance_scale"] = 7.0
        kwargs["cfg_interval_start"] = 0.0
        kwargs["cfg_interval_end"] = 1.0
        kwargs["use_adg"] = False
    return kwargs


def warmup_handler_pipeline(slot_handler: Any) -> None:
    """Run a 2-step end-to-end DiT generate_audio warmup so the first user request never compiles."""
    if torch is None or not torch.cuda.is_available():
        return
    model = getattr(slot_handler, "model", None)
    silence_latent = getattr(slot_handler, "silence_latent", None)
    if model is None or silence_latent is None or not hasattr(model, "generate_audio"):
        return
    try:
        param = next(model.parameters())
        device, dtype = param.device, param.dtype
        text_dim = int(getattr(model.config, "text_hidden_dim", 1024))
        is_turbo = bool(getattr(model.config, "is_turbo", False))
        # Cover both seq_len > sliding_window (128 -> t_len > 256) and seq_len <= 128
        # (t_len=250, 10s clip) so FlashAttention-2's sliding-window branch never recompiles at runtime.
        warmup_shapes = (
            (
                (1, 4500, 128, 512, True),
                (2, 4500, 128, 512, True),
                (1, 1500, 128, 512, True),
                (2, 1500, 128, 512, True),
                (1, 1500, 64, 32, False),
                (2, 1500, 64, 32, False),
                (1, 250, 64, 32, False),
                (2, 250, 64, 32, False),
            )
            if is_turbo
            else (
                (1, 4500, 128, 512, True),
                (2, 4500, 128, 512, True),
                (1, 1500, 128, 512, True),
                (2, 1500, 128, 512, True),
                (1, 1500, 64, 32, False),
                (1, 250, 64, 32, False),
            )
        )
        with torch.inference_mode():
            for bsz, t_len, text_len, lyric_len, with_lm_hints in warmup_shapes:
                warmup_kwargs = _build_warmup_kwargs(
                    silence_latent=silence_latent,
                    bsz=bsz,
                    t_len=t_len,
                    text_len=text_len,
                    lyric_len=lyric_len,
                    text_dim=text_dim,
                    with_lm_hints=with_lm_hints,
                    is_turbo=is_turbo,
                    device=device,
                    dtype=dtype,
                )
                _ = model.generate_audio(**warmup_kwargs)
                del warmup_kwargs
            slot = getattr(getattr(model, "decoder", None), "_static_lora_slot", None)
            if slot is not None and not is_turbo:
                slot.warm_active()
                try:
                    for bsz, t_len in ((1, 1500), (2, 1500), (1, 250)):
                        lora_kwargs = _build_warmup_kwargs(
                            silence_latent=silence_latent,
                            bsz=bsz,
                            t_len=t_len,
                            text_len=64,
                            lyric_len=32,
                            text_dim=text_dim,
                            with_lm_hints=True,
                            is_turbo=False,
                            device=device,
                            dtype=dtype,
                            include_dcw_scalers=False,
                        )
                        _ = model.generate_audio(**lora_kwargs)
                        del lora_kwargs
                    print(f"[API Server] StaticLoRASlot Graph 2 warmed up ({slot.slot_model or 'slot'}, bsz=1,2)", flush=True)
                finally:
                    slot.deactivate()
        torch.cuda.synchronize()
        print("[API Server] End-to-end 2-step DiT generate_audio pipeline warmed up")
    except Exception as exc:
        print(f"[API Server] Warning: End-to-end DiT pipeline warmup skipped: {exc}")


def compile_and_warmup_vae_decoder(slot_handler: Any) -> None:
    """Compile AutoencoderOobleck.decoder with dynamic shapes and warm up Triton kernels at startup."""
    if torch is None or not torch.cuda.is_available():
        return
    vae = getattr(slot_handler, "vae", None)
    if vae is None:
        return
    try:
        if hasattr(vae, "_orig_mod"):
            vae = vae._orig_mod
            slot_handler.vae = vae
        if not getattr(vae, "_contiguous_decode_wrapped", False):
            orig_vae_decode = vae.decode

            def _contiguous_vae_decode(self_vae: Any, z: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                return orig_vae_decode(z.contiguous(), *args, **kwargs)

            vae.decode = types.MethodType(_contiguous_vae_decode, vae)
            vae._contiguous_decode_wrapped = True
        if not hasattr(vae.decoder, "_orig_mod"):
            install_fx_trace_thread_safety()
            vae.decoder = torch.compile(vae.decoder, dynamic=True)
        vae_param = next(vae.parameters())
        if hasattr(slot_handler, "_get_auto_decode_chunk_size"):
            chunk_size = int(slot_handler._get_auto_decode_chunk_size())
        else:
            chunk_size = int(os.getenv("ACESTEP_VAE_DECODE_CHUNK_SIZE", "768"))
        with torch.inference_mode():
            for latent_len in (chunk_size, 1500):
                for bsz in (1, 2):
                    dummy = torch.zeros((bsz, 64, latent_len), device=vae_param.device, dtype=vae_param.dtype)
                    _ = vae.decode(dummy)
                    del dummy
            if hasattr(slot_handler, "tiled_decode"):
                for latent_len in (1500, 4500):
                    for bsz in (1, 2):
                        dummy_full = torch.zeros((bsz, 64, latent_len), device=vae_param.device, dtype=vae_param.dtype)
                        _ = slot_handler.tiled_decode(dummy_full, chunk_size=chunk_size, offload_wav_to_cpu=False)
                        del dummy_full
            if hasattr(slot_handler, "tiled_encode"):
                dummy_wav = torch.zeros((1, 2, 48000 * 10), device=vae_param.device, dtype=vae_param.dtype)
                _ = slot_handler.tiled_encode(dummy_wav, offload_latent_to_cpu=False)
                del dummy_wav
        torch.cuda.synchronize()
        print(f"[API Server] VAE decoder/encoder compiled (dynamic=True, fixed_chunk_size={chunk_size}) and tiled_decode/encode warmed up on GPU")
    except Exception as exc:
        print(f"[API Server] Warning: VAE decoder compile/warmup skipped: {exc}")


def install_cpu_parked_decoder(slot_handler: Any) -> None:
    """Park secondary DAW-only DiT decoder (slot 3 xl-base) in host RAM so Turbo/SFT retain >12 GiB free VRAM."""
    if torch is None or not torch.cuda.is_available():
        return
    model = getattr(slot_handler, "model", None)
    decoder = getattr(model, "decoder", None)
    if model is None or decoder is None or getattr(slot_handler, "_cpu_parked_decoder_installed", False):
        return
    try:
        import contextlib
        import gc
        import threading

        gpu_device = next(decoder.parameters()).device
        if gpu_device.type != "cuda":
            return
        decoder.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

        depth_lock = threading.Lock()
        depth = 0
        moved_on_gpu = False

        @contextlib.contextmanager
        def _decoder_on_gpu():
            nonlocal depth, moved_on_gpu
            with depth_lock:
                depth += 1
                if depth == 1:
                    torch.cuda.empty_cache()
                    if next(decoder.parameters()).device != gpu_device:
                        decoder.to(gpu_device, non_blocking=True)
                        torch.cuda.synchronize()
                        moved_on_gpu = True
            try:
                yield
            finally:
                with depth_lock:
                    depth -= 1
                    if depth == 0 and moved_on_gpu:
                        decoder.to("cpu")
                        torch.cuda.empty_cache()
                        moved_on_gpu = False

        if hasattr(slot_handler, "_verify_decoder_device_dtype"):
            slot_handler._verify_decoder_device_dtype = lambda: None

        orig_service = getattr(slot_handler, "_run_generate_music_service_with_progress", None)
        if orig_service is not None:
            def _service_with_gpu_decoder(*args: Any, **kwargs: Any) -> Any:
                with _decoder_on_gpu():
                    return orig_service(*args, **kwargs)

            slot_handler._run_generate_music_service_with_progress = _service_with_gpu_decoder

        orig_generate_audio = getattr(model, "generate_audio", None)
        if orig_generate_audio is not None:
            def _generate_audio_with_gpu_decoder(self_m: Any, *args: Any, **kwargs: Any) -> Any:
                with _decoder_on_gpu():
                    return orig_generate_audio(*args, **kwargs)

            model.generate_audio = types.MethodType(_generate_audio_with_gpu_decoder, model)

        slot_handler._cpu_parked_decoder_installed = True
        print("[API Server] Slot 3 (xl-base) decoder parked in host RAM; swaps onto GPU on demand before VAE decode")
    except Exception as exc:
        print(f"[API Server] Warning: Slot 3 CPU-parked decoder setup skipped: {exc}")
