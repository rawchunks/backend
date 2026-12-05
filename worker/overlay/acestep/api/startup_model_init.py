"""Startup model initialization orchestration for API server lifespan."""

from __future__ import annotations

import os
import sys
import types
from typing import Any, Callable, Optional

try:
    import torch
    import torch.nn.functional as F
    try:
        from acestep.api.gpu import install_fx_trace_thread_safety
        install_fx_trace_thread_safety()
    except Exception:
        pass
    _compile_dynamic = torch.compile(dynamic=True)
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _compile_dynamic = lambda fn: fn

from acestep.model_downloader import get_checkpoints_dir
from acestep.gpu_config import (
    VRAM_AUTO_OFFLOAD_THRESHOLD_GB,
    get_gpu_config,
    set_global_gpu_config,
)
from acestep.api.startup_llm_init import initialize_llm_at_startup


@_compile_dynamic
def _fused_pre_self_attn(
    hidden_states: torch.Tensor,
    scale_shift_table: torch.Tensor,
    temb: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
):
    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
        scale_shift_table + temb
    ).chunk(6, dim=1)
    input_dtype = hidden_states.dtype
    variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
    norm_hs = weight * (hidden_states * torch.rsqrt(variance + eps)).to(input_dtype)
    modulated = (norm_hs * (1.0 + scale_msa) + shift_msa).type_as(hidden_states)
    return modulated, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa


@_compile_dynamic
def _fused_post_self_pre_cross(
    hidden_states: torch.Tensor,
    attn_output: torch.Tensor,
    gate_msa: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
):
    hs = (hidden_states + attn_output * gate_msa).type_as(hidden_states)
    input_dtype = hs.dtype
    variance = hs.to(torch.float32).pow(2).mean(-1, keepdim=True)
    norm_hs = (weight * (hs * torch.rsqrt(variance + eps)).to(input_dtype)).type_as(hs)
    return hs, norm_hs


@_compile_dynamic
def _fused_post_cross_pre_mlp(
    hidden_states: torch.Tensor,
    cross_attn_output: torch.Tensor,
    c_shift_msa: torch.Tensor,
    c_scale_msa: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
):
    hs = hidden_states + cross_attn_output
    input_dtype = hs.dtype
    variance = hs.to(torch.float32).pow(2).mean(-1, keepdim=True)
    norm_hs = weight * (hs * torch.rsqrt(variance + eps)).to(input_dtype)
    modulated = (norm_hs * (1.0 + c_scale_msa) + c_shift_msa).type_as(hs)
    return hs, modulated


@_compile_dynamic
def _fused_final_add(
    hidden_states: torch.Tensor,
    ff_output: torch.Tensor,
    c_gate_msa: torch.Tensor,
) -> torch.Tensor:
    return (hidden_states + ff_output * c_gate_msa).type_as(hidden_states)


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


@_compile_dynamic
def _fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def _prepopulate_cross_attn_cache(
    decoder: Any,
    past_key_values: Any,
    encoder_hidden_states: Optional[torch.Tensor],
) -> None:
    """Pre-populate cross-attention K/V cache for all DiT layers before layer execution.

    Ensuring ``len(cross_attention_cache) == num_layers`` and ``is_updated[layer_idx] = True``
    on step 0 prevents duplicate K/V concatenation and prevents TorchDynamo from specializing
    step 0 on ``is_updated`` (False) and recompiling on step 1 when ``is_updated`` becomes True.
    """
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


def _install_windowed_cfg_acceleration(model: Any) -> None:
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
        cfg_end = float(kwargs.get("cfg_interval_end", 1.0))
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


def _install_fused_dit_kernels(model: Any) -> None:
    """Compile whole DiT layers with dynamic=True and pre-populated cross-attention cache."""
    if torch is None or not torch.cuda.is_available():
        return
    decoder = getattr(model, "decoder", None)
    if decoder is None or getattr(decoder, "_fused_dit_kernels_installed", False):
        return
    layers = getattr(decoder, "layers", None)
    if not layers:
        return
    try:
        from acestep.api.gpu import install_fx_trace_thread_safety
        install_fx_trace_thread_safety()
    except Exception:
        pass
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


def _warmup_handler_pipeline(slot_handler: Any) -> None:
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
                (1, 1500, 64, 32, False),
                (2, 1500, 64, 32, False),
                (1, 250, 64, 32, False),
                (2, 250, 64, 32, False),
            )
            if is_turbo
            else (
                (1, 4500, 128, 512, True),
                (2, 4500, 128, 512, True),
                (1, 1500, 64, 32, False),
                (1, 250, 64, 32, False),
            )
        )
        with torch.inference_mode():
            for bsz, t_len, text_len, lyric_len, with_lm_hints in warmup_shapes:
                text_hs = torch.zeros((bsz, text_len, text_dim), device=device, dtype=dtype)
                lyric_hs = torch.zeros((bsz, lyric_len, text_dim), device=device, dtype=dtype)
                src_latents = silence_latent[:, :t_len, :].expand(bsz, t_len, -1).to(device=device, dtype=dtype).contiguous()
                chunk_masks = torch.ones((bsz, t_len, 64), device=device, dtype=dtype)
                # Match real service_generate_execute.py call exactly (text/lyric masks are bool,
                # attention_mask omitted so generate_audio builds bf16 attention_mask, dcw only on turbo,
                # APG default use_adg=False) so TorchDynamo hits 100% cache on Request #1.
                warmup_kwargs: dict[str, Any] = {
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
                    "dcw_scaler": 0.02 if with_lm_hints else 0.05,
                    "dcw_high_scaler": 0.06 if with_lm_hints else 0.02,
                    "use_progress_bar": False,
                }
                if is_turbo:
                    warmup_kwargs["diffusion_guidance_scale"] = 1.0
                else:
                    # Match production backend/generation & backend/editing calls (cfg_interval=[0.0, 1.0],
                    # default float schedule from infer_steps without synthetic timesteps) so Request #1
                    # hits 100% cache with zero runtime Dynamo/FX recompilation.
                    warmup_kwargs["diffusion_guidance_scale"] = 7.0
                    warmup_kwargs["cfg_interval_start"] = 0.0
                    warmup_kwargs["cfg_interval_end"] = 1.0
                    warmup_kwargs["use_adg"] = False
                _ = model.generate_audio(**warmup_kwargs)
                del text_hs, lyric_hs, src_latents, chunk_masks
            slot = getattr(getattr(model, "decoder", None), "_static_lora_slot", None)
            if slot is not None and not is_turbo:
                slot.warm_active()
                try:
                    for bsz, t_len in ((1, 1500), (2, 1500), (1, 250)):
                        text_len, lyric_len = 64, 32
                        text_hs = torch.zeros((bsz, text_len, text_dim), device=device, dtype=dtype)
                        lyric_hs = torch.zeros((bsz, lyric_len, text_dim), device=device, dtype=dtype)
                        src_latents = silence_latent[:, :t_len, :].expand(bsz, t_len, -1).to(device=device, dtype=dtype).contiguous()
                        chunk_masks = torch.ones((bsz, t_len, 64), device=device, dtype=dtype)
                        _ = model.generate_audio(
                            text_hidden_states=text_hs,
                            text_attention_mask=torch.ones((bsz, text_len), device=device, dtype=torch.bool),
                            lyric_hidden_states=lyric_hs,
                            lyric_attention_mask=torch.ones((bsz, lyric_len), device=device, dtype=torch.bool),
                            refer_audio_acoustic_hidden_states_packed=torch.zeros((bsz, 750, 64), device=device, dtype=dtype),
                            refer_audio_order_mask=torch.arange(bsz, device=device, dtype=torch.long),
                            src_latents=src_latents,
                            silence_latent=src_latents,
                            chunk_masks=chunk_masks,
                            is_covers=torch.ones((bsz,), device=device, dtype=torch.bool),
                            precomputed_lm_hints_25Hz=src_latents,
                            infer_steps=2,
                            infer_method="ode",
                            dcw_enabled=False,
                            use_progress_bar=False,
                            diffusion_guidance_scale=7.0,
                            cfg_interval_start=0.0,
                            cfg_interval_end=1.0,
                            use_adg=False,
                        )
                        del text_hs, lyric_hs, src_latents, chunk_masks
                    print(f"[API Server] StaticLoRASlot Graph 2 warmed up ({slot.slot_model or 'slot'}, bsz=1,2)", flush=True)
                finally:
                    slot.deactivate()
        torch.cuda.synchronize()
        print("[API Server] End-to-end 2-step DiT generate_audio pipeline warmed up")
    except Exception as exc:
        print(f"[API Server] Warning: End-to-end DiT pipeline warmup skipped: {exc}")


def _compile_and_warmup_vae_decoder(slot_handler: Any) -> None:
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
            try:
                from acestep.api.gpu import install_fx_trace_thread_safety
                install_fx_trace_thread_safety()
            except Exception:
                pass
            vae.decoder = torch.compile(vae.decoder, dynamic=True)
        vae_param = next(vae.parameters())
        chunk_size = int(os.getenv("ACESTEP_VAE_DECODE_CHUNK_SIZE", "768"))
        with torch.inference_mode():
            for bsz in (1, 2):
                for frames in sorted({256, chunk_size}):
                    dummy = torch.zeros((bsz, 64, frames), device=vae_param.device, dtype=vae_param.dtype)
                    _ = vae.decode(dummy)
                    del dummy
            if hasattr(slot_handler, "tiled_decode"):
                for bsz in (1, 2):
                    dummy_full = torch.zeros((bsz, 64, 4500), device=vae_param.device, dtype=vae_param.dtype)
                    _ = slot_handler.tiled_decode(dummy_full, chunk_size=chunk_size, offload_wav_to_cpu=False)
                    del dummy_full
            if hasattr(slot_handler, "tiled_encode"):
                dummy_wav = torch.zeros((1, 2, 48000 * 10), device=vae_param.device, dtype=vae_param.dtype)
                _ = slot_handler.tiled_encode(dummy_wav, offload_latent_to_cpu=False)
                del dummy_wav
        torch.cuda.synchronize()
        print(f"[API Server] VAE decoder/encoder compiled (dynamic=True, chunk_size={chunk_size}) and tiled_decode/encode warmed up on GPU")
    except Exception as exc:
        print(f"[API Server] Warning: VAE decoder compile/warmup skipped: {exc}")


def _install_cpu_parked_decoder(slot_handler: Any) -> None:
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

        gpu_device = next(decoder.parameters()).device
        if gpu_device.type != "cuda":
            return
        decoder.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

        depth = 0

        @contextlib.contextmanager
        def _decoder_on_gpu():
            nonlocal depth
            depth += 1
            moved = False
            if depth == 1:
                torch.cuda.empty_cache()
                if next(decoder.parameters()).device != gpu_device:
                    decoder.to(gpu_device, non_blocking=True)
                    torch.cuda.synchronize()
                    moved = True
            try:
                yield
            finally:
                depth -= 1
                if depth == 0 and moved:
                    decoder.to("cpu")
                    torch.cuda.empty_cache()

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


def _install_fast_nanovllm(llm_handler: Any) -> None:
    """Eliminate per-token nanovllm GPU->CPU debug/penalty syncs, tqdm overhead, and 217K lm_head waste during audio code generation."""
    if torch is None or not torch.cuda.is_available():
        return
    llm = getattr(llm_handler, "llm", None)
    runner = getattr(llm, "model_runner", None)
    if llm is None or runner is None or getattr(runner, "_fast_nanovllm_installed", False):
        return
    try:
        import torch.nn.functional as F
        from nanovllm.utils.context import get_context, reset_context
        from acestep.constrained_logits_processor import FSMState

        orig_generate_impl = llm._generate_impl

        def _quiet_generate_impl(self_e: Any, prompts: Any, sampling_params: Any, use_tqdm: bool = False, unconditional_prompts: Any = None):
            return orig_generate_impl(prompts, sampling_params, use_tqdm=False, unconditional_prompts=unconditional_prompts)

        llm._generate_impl = types.MethodType(_quiet_generate_impl, llm)

        def _fast_prepare_sample(self_r: Any, seqs: list[Any], is_cfg_batch: bool = False):
            target_seqs = seqs[: len(seqs) // 2] if is_cfg_batch else seqs
            num_seqs = len(target_seqs)
            top_ks_is_zero = True
            top_ps_is_one = True
            rep_is_one = True
            for i, seq in enumerate(target_seqs):
                self_r._cpu_temperatures[i] = seq.temperature
                self_r._cpu_cfg_scales[i] = seq.cfg_scale
                self_r._cpu_top_ks[i] = seq.top_k if seq.top_k is not None else 0
                if seq.top_k is not None and seq.top_k > 0:
                    top_ks_is_zero = False
                self_r._cpu_top_ps[i] = seq.top_p if seq.top_p is not None else 1.0
                if seq.top_p is not None and seq.top_p < 1.0:
                    top_ps_is_one = False
                self_r._cpu_repetition_penalties[i] = seq.repetition_penalty if seq.repetition_penalty is not None else 1.0
                if seq.repetition_penalty is not None and seq.repetition_penalty != 1.0:
                    rep_is_one = False
            temperatures = self_r._cpu_temperatures[:num_seqs].cuda(non_blocking=True)
            cfg_scales = self_r._cpu_cfg_scales[:num_seqs].cuda(non_blocking=True)
            top_ks = self_r._cpu_top_ks[:num_seqs].cuda(non_blocking=True) if not top_ks_is_zero else None
            top_ps = self_r._cpu_top_ps[:num_seqs].cuda(non_blocking=True) if not top_ps_is_one else None
            repetition_penalties = self_r._cpu_repetition_penalties[:num_seqs].cuda(non_blocking=True) if not rep_is_one else None
            return temperatures, cfg_scales, top_ks, top_ps, repetition_penalties

        @torch.inference_mode()
        def _run_model_hidden(self_r: Any, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool) -> torch.Tensor:
            if is_prefill or self_r.enforce_eager or input_ids.size(0) > 512:
                return self_r.model(input_ids, positions)
            bs = input_ids.size(0)
            context = get_context()
            max_num_blocks = self_r.graph_vars["block_tables"].size(1)
            if (
                context.block_tables.size(1) > max_num_blocks
                or context.block_tables.size(0) != bs
                or context.slot_mapping.size(0) != bs
                or context.context_lens.size(0) != bs
            ):
                return self_r.model(input_ids, positions)
            graph = self_r.graphs[next(x for x in self_r.graph_bs if x >= bs)]
            graph_vars = self_r.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs].fill_(-1)
            graph_vars["block_tables"][:bs, : context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return graph_vars["outputs"][:bs]

        @torch.inference_mode()
        def _fast_run_model(self_r: Any, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool) -> torch.Tensor:
            return self_r.model.compute_logits(_run_model_hidden(self_r, input_ids, positions, is_prefill))

        audio_start = None
        audio_count = 0
        audio_lm_weight = None
        eos_id = None
        eos_lm_weight = None
        proc_init = getattr(llm_handler, "constrained_processor", None)
        lm_head = getattr(runner.model, "lm_head", None)
        lm_weight = getattr(lm_head, "weight", None)
        if proc_init is not None and lm_weight is not None and getattr(lm_head, "tp_size", 1) == 1:
            raw_ids = sorted(getattr(proc_init, "audio_code_token_ids", ()) or ())
            if raw_ids and raw_ids == list(range(raw_ids[0], raw_ids[0] + len(raw_ids))):
                audio_start = raw_ids[0]
                audio_count = len(raw_ids)
                audio_lm_weight = lm_weight.narrow(0, audio_start, audio_count)
                eos_id = getattr(proc_init, "eos_token_id", None)
                if eos_id is not None and 0 <= eos_id < lm_weight.size(0):
                    eos_lm_weight = lm_weight.narrow(0, eos_id, 1)

        orig_run = runner.run

        @torch.inference_mode()
        def _fast_run(self_r: Any, seqs: list[Any], is_prefill: bool):
            if (
                not is_prefill
                and self_r.rank == 0
                and audio_lm_weight is not None
                and len(seqs) >= 2
                and len(seqs) % 2 == 0
                and seqs[0].cfg_scale > 1.0
                and seqs[0].paired_seq is not None
            ):
                num_cond = len(seqs) // 2
                cond_seqs = seqs[:num_cond]
                if all(
                    s.cfg_scale > 1.0
                    and s.paired_seq is not None
                    and not getattr(s, "is_unconditional", False)
                    and getattr(getattr(s, "logits_processor", None), "enabled", False)
                    and getattr(getattr(s, "logits_processor", None), "state", None) == FSMState.CODES_GENERATION
                    and (s.repetition_penalty is None or s.repetition_penalty == 1.0)
                    for s in cond_seqs
                ):
                    procs = [s.logits_processor for s in cond_seqs]
                    target_codes_list = [getattr(p, "target_codes", None) for p in procs]
                    codes_counts = [getattr(p, "codes_count", 0) for p in procs]
                    proc_eos_list = [getattr(p, "eos_token_id", eos_id) for p in procs]
                    done_flags = [
                        tc is not None and pe is not None and cc >= tc
                        for tc, pe, cc in zip(target_codes_list, proc_eos_list, codes_counts)
                    ]
                    if all(done_flags):
                        out_tokens = []
                        updated_procs: set[int] = set()
                        for s, pe in zip(cond_seqs, proc_eos_list):
                            if s.logits_processor_update_state is not None:
                                proc_id = id(s.logits_processor)
                                if proc_id not in updated_procs:
                                    s.logits_processor_update_state(pe)
                                    updated_procs.add(proc_id)
                            out_tokens.append(pe)
                        return out_tokens

                    input_ids, positions = self_r.prepare_decode(seqs)
                    hidden = _run_model_hidden(self_r, input_ids, positions, False)
                    reset_context()
                    logits_all = F.linear(hidden, audio_lm_weight)
                    any_include_eos = any(
                        tc is None and pe is not None and eos_lm_weight is not None
                        for tc, pe in zip(target_codes_list, proc_eos_list)
                    )
                    if any_include_eos:
                        logits_all = torch.cat((logits_all, F.linear(hidden, eos_lm_weight)), dim=-1)
                    cond_logits = logits_all[:num_cond]
                    uncond_logits = logits_all[num_cond:]
                    if num_cond == 1:
                        cfg_scale = float(cond_seqs[0].cfg_scale)
                        logits_cfg = uncond_logits + cfg_scale * (cond_logits - uncond_logits)
                    else:
                        cfg_scales = torch.tensor(
                            [float(s.cfg_scale) for s in cond_seqs],
                            device=cond_logits.device,
                            dtype=cond_logits.dtype,
                        ).unsqueeze(-1)
                        logits_cfg = uncond_logits + cfg_scales * (cond_logits - uncond_logits)
                    if any_include_eos:
                        for i, (tc, pe) in enumerate(zip(target_codes_list, proc_eos_list)):
                            if tc is not None or pe is None:
                                logits_cfg[i, audio_count] = float("-inf")
                    codes_temps = [getattr(p, "codes_temperature", None) for p in procs]
                    use_sampler = any(
                        (s.top_k is not None and s.top_k > 0)
                        or (s.top_p is not None and s.top_p < 1.0)
                        for s in cond_seqs
                    )
                    if use_sampler:
                        for i, ct in enumerate(codes_temps):
                            if ct is not None:
                                logits_cfg[i].div_(max(float(ct), 1e-6))
                        temperatures, _, top_ks, top_ps, _ = _fast_prepare_sample(self_r, seqs, is_cfg_batch=True)
                        picked_list = self_r.sampler(
                            logits_cfg, temperatures, top_ks=top_ks, top_ps=top_ps, repetition_penalties=None
                        ).tolist()
                    else:
                        logits_f = logits_cfg.float()
                        eff_temps = [
                            float(s.temperature) * (max(float(ct), 1e-6) if ct is not None else 1.0)
                            for s, ct in zip(cond_seqs, codes_temps)
                        ]
                        if any(t != 1.0 for t in eff_temps):
                            t_tensor = torch.tensor(
                                [max(t, 1e-6) for t in eff_temps],
                                device=logits_f.device,
                                dtype=logits_f.dtype,
                            ).unsqueeze(-1)
                            logits_f.div_(t_tensor)
                        probs = torch.softmax(logits_f, dim=-1)
                        picked_list = probs.div_(
                            torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
                        ).argmax(dim=-1).tolist()
                    out_tokens = []
                    updated_procs: set[int] = set()
                    for s, picked, done, tc, pe in zip(
                        cond_seqs, picked_list, done_flags, target_codes_list, proc_eos_list
                    ):
                        if done:
                            token_id = pe
                        elif any_include_eos and tc is None and picked == audio_count:
                            token_id = pe
                        else:
                            token_id = audio_start + int(picked)
                        if s.logits_processor_update_state is not None:
                            proc_id = id(s.logits_processor)
                            if proc_id not in updated_procs:
                                s.logits_processor_update_state(token_id)
                                updated_procs.add(proc_id)
                        out_tokens.append(token_id)
                    return out_tokens
            return orig_run(seqs, is_prefill)

        # Unwrap nanovllm Sampler (and any compiled helper methods) from @torch.compile:
        # PyTorch 2.10 TorchInductor SplitScan fails codegen for dynamic-batch cumsum over 217K vocab (batch_size>=2 with top_p<1.0).
        sampler_unwrapped = False
        sampler_obj = getattr(runner, "sampler", None)
        if sampler_obj is not None:
            if hasattr(sampler_obj, "_orig_mod"):
                sampler_obj = sampler_obj._orig_mod
                runner.sampler = sampler_obj
                sampler_unwrapped = True
            for attr_name in ("forward", "_apply_top_p", "_apply_top_k", "_sample"):
                cls_fn = getattr(type(sampler_obj), attr_name, None)
                orig_fn = cls_fn
                while orig_fn is not None:
                    inner = getattr(orig_fn, "_torchdynamo_orig_callable", None) or getattr(orig_fn, "__wrapped__", None)
                    if inner is None or inner is orig_fn:
                        break
                    orig_fn = inner
                if orig_fn is not None and orig_fn is not cls_fn:
                    setattr(sampler_obj, attr_name, types.MethodType(orig_fn, sampler_obj))
                    sampler_unwrapped = True
                    continue
                inst_fn = getattr(sampler_obj, attr_name, None)
                orig_inst = inst_fn
                while orig_inst is not None:
                    inner = getattr(orig_inst, "_torchdynamo_orig_callable", None) or getattr(orig_inst, "__wrapped__", None)
                    if inner is None or inner is orig_inst:
                        break
                    orig_inst = inner
                if orig_inst is not None and orig_inst is not inst_fn:
                    setattr(sampler_obj, attr_name, orig_inst)
                    sampler_unwrapped = True

        runner.prepare_sample = types.MethodType(_fast_prepare_sample, runner)
        runner.run_model = types.MethodType(_fast_run_model, runner)
        runner.run = types.MethodType(_fast_run, runner)
        runner._fast_nanovllm_installed = True
        print(
            f"[API Server] Fast nanovllm decode installed "
            f"(zero-sync run_model/prepare_sample, tqdm=off, audio_lm_head={audio_count}@{audio_start}, sampler_eager={sampler_unwrapped})"
        )
    except Exception as exc:
        print(f"[API Server] Warning: Fast nanovllm acceleration skipped: {exc}")


def _warmup_llm_pipeline(llm_handler: Any) -> None:
    """Warm up 5Hz LM Phase 1 (CoT) and Phase 2 (codes) for batch_size 1 and 2 with top_p=0.9."""
    if llm_handler is None or not getattr(llm_handler, "llm_initialized", False):
        return
    try:
        for bsz, seeds in ((1, [42]), (2, [42, 43])):
            llm_handler.generate_with_stop_condition(
                caption="Warmup ambient synth pad",
                lyrics="[Instrumental]",
                infer_type="llm_dit",
                temperature=0.85,
                top_p=0.9,
                cfg_scale=2.0,
                target_duration=1.0,
                use_cot_metas=True,
                use_cot_caption=False,
                use_cot_language=False,
                batch_size=bsz,
                seeds=seeds,
            )
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
        print("[API Server] 5Hz LM Phase 1 + Phase 2 pipeline warmed up (batch_size=1,2, top_p=0.9)")
    except Exception as exc:
        print(f"[API Server] Warning: 5Hz LM warmup skipped: {exc}")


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
    compile_files_before = sum(len(f) for _, _, f in os.walk(compile_root)) if (compile_root and os.path.isdir(compile_root)) else 0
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
    compile_model = False if (torch is not None and torch.cuda.is_available()) else env_bool("ACESTEP_COMPILE_MODEL", False)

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
    stage_gcs_prefixes = None
    evict_staged_weights = None
    if gcs_bucket:
        from acestep.api.lifespan_runtime import stage_gcs_prefixes as _stage_gcs, evict_staged_weights as _evict_staged
        stage_gcs_prefixes = _stage_gcs
        evict_staged_weights = _evict_staged
        os.makedirs(checkpoint_dir, exist_ok=True)
        lm_name = get_model_name(os.getenv("ACESTEP_LM_MODEL_PATH", "acestep-5Hz-lm-1.7B")) or "acestep-5Hz-lm-1.7B"
        shared_prefixes = ["vae", "scragvae", "Qwen3-Embedding-0.6B", lm_name, "roformer", "demucs", "modules", "hub"]
        first_model = active_slots[0][3] if active_slots else ""
        if first_model and first_model not in shared_prefixes:
            shared_prefixes.append(first_model)
            staged_models.add(first_model)
        stage_gcs_prefixes(gcs_bucket, shared_prefixes, checkpoint_dir)

    from concurrent.futures import ThreadPoolExecutor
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
                elif gcs_bucket and model_name and model_name not in staged_models and stage_gcs_prefixes is not None:
                    stage_gcs_prefixes(gcs_bucket, [model_name], checkpoint_dir)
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
                if gcs_bucket and model_name and evict_staged_weights is not None:
                    from acestep.api.adapters import checkpoint_fingerprint
                    from pathlib import Path
                    fps = getattr(app.state, "checkpoint_fingerprints", None)
                    if not isinstance(fps, dict):
                        fps = {}
                        app.state.checkpoint_fingerprints = fps
                    fp = checkpoint_fingerprint(Path(checkpoint_dir) / model_name)
                    fps[slot_config] = fp
                    fps[model_name] = fp
                    evict_staged_weights(os.path.join(checkpoint_dir, model_name))
                    staged_models.discard(model_name)
                # Overlap GCS download of Slot N+1 with Slot N warmup now that Slot N's 18.58 GiB shards are evicted.
                if (
                    prefetch_pool is not None
                    and stage_gcs_prefixes is not None
                    and idx + 1 < len(active_slots)
                ):
                    next_model = active_slots[idx + 1][3]
                    if next_model and next_model not in staged_models:
                        prefetch_model = next_model
                        prefetch_future = prefetch_pool.submit(
                            stage_gcs_prefixes, gcs_bucket, [next_model], checkpoint_dir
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
                        import gc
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
                    _install_windowed_cfg_acceleration(slot_handler.model)
                    if env_bool("ACESTEP_COMPILE_MODEL", True):
                        _install_fused_dit_kernels(slot_handler.model)
                    _warmup_handler_pipeline(slot_handler)
                if not suffix:
                    _compile_and_warmup_vae_decoder(slot_handler)
                elif suffix == "3" and gpu_memory_gb < 64.0:
                    _install_cpu_parked_decoder(slot_handler)
                elif suffix == "3":
                    print(f"[API Server] Slot 3 ({model_name}) kept fully GPU-resident ({gpu_memory_gb:.1f} GB VRAM)", flush=True)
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
            evict_staged_weights(os.path.join(checkpoint_dir, dir_to_evict))
    # nanovllm's ModelRunner.__init__ calls torch.set_default_device("cpu") instead of None,
    # leaving a DeviceContext(cpu) on PyTorch's global TorchFunctionMode stack that invalidates
    # every TorchDynamo compiled graph (all DiT layers + VAE) warmed up before LLM init.
    if torch is not None and hasattr(torch, "set_default_device"):
        torch.set_default_device(None)
    _install_fast_nanovllm(llm_handler)
    _warmup_llm_pipeline(llm_handler)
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
                from pathlib import Path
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
        compile_files_after = sum(len(f) for _, _, f in os.walk(compile_root)) if os.path.isdir(compile_root) else 0
        if (
            not getattr(app.state, "_compile_cache_hydrated", False)
            or not getattr(app.state, "_megacache_hydrated", False)
            or compile_files_after > compile_files_before
        ):
            import threading
            from acestep.api.lifespan_runtime import publish_compile_cache_to_gcs, save_megacache_artifacts
            save_megacache_artifacts(compile_root)
            threading.Thread(
                target=publish_compile_cache_to_gcs,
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
    if torch.cuda.is_available():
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
