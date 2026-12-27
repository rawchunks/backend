"""FX trace thread-safety, DiT/VAE Triton compilation, CFG acceleration, and startup warmups."""
from __future__ import annotations

import builtins
import contextlib
from dataclasses import dataclass
from functools import update_wrapper
import math
import os
import sys
from threading import RLock, get_ident
import types
from typing import Any, Callable, Iterator, Optional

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


def _build_cfg_t_schedule(
    *,
    infer_steps: Any,
    shift: float,
    timesteps: Any,
    cover_noise_strength: float = 0.0,
    sampler_mode: str = "euler",
    is_turbo: bool = False,
) -> Optional[list[float]]:
    """Build CPU float timestep schedule matching AceStepConditionGenerationModel.generate_audio.

    Returns ``None`` whenever the step sequence cannot be determined statically with 100% certainty
    (e.g. Heun 2-eval predictor-corrector, non-zero cover_noise_strength truncation, turbo discrete
    tables, or omitted infer_steps) so ``_fast_decoder_forward`` reads ``timestep`` directly.
    """
    if str(sampler_mode or "euler").lower() != "euler":
        return None
    if float(cover_noise_strength or 0.0) > 0.0:
        return None
    if timesteps is not None:
        raw = timesteps.detach().cpu().tolist() if torch is not None and torch.is_tensor(timesteps) else list(timesteps)
        vals = [float(v) for v in raw]
        if len(vals) >= 2 and vals[-1] == 0.0:
            vals = vals[:-1]
        return vals if vals else None
    if is_turbo or infer_steps is None:
        return None
    steps = int(infer_steps)
    if steps < 1:
        return None
    alpha = max(1e-3, float(shift or 1.0))
    sched: list[float] = []
    for i in range(steps):
        lin = 1.0 - (float(i) / float(steps))
        t_val = (alpha * lin) / (1.0 + (alpha - 1.0) * lin) if abs(alpha - 1.0) > 1e-6 else lin
        sched.append(float(t_val))
    return sched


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
        cfg_t_val = kwargs.pop("cfg_t_val", None)
        t_sched = getattr(self_decoder, "_cfg_t_schedule", None)
        step_idx = int(getattr(self_decoder, "_cfg_step_idx", 0))
        sched_t_val: Optional[float] = None
        if t_sched is not None and step_idx < len(t_sched):
            sched_t_val = float(t_sched[step_idx])
            self_decoder._cfg_step_idx = step_idx + 1

        effective_use_cache = use_cache if use_cache is not None else getattr(self_decoder.config, "use_cache", True)
        cfg_window = getattr(self_decoder, "_cfg_window", None)
        if cfg_window is not None and hidden_states.shape[0] >= 2 and hidden_states.shape[0] % 2 == 0:
            cfg_start, cfg_end = cfg_window
            if cfg_t_val is not None:
                t_val = float(cfg_t_val)
            elif not torch.is_tensor(timestep):
                t_val = float(timestep)
            elif sched_t_val is not None:
                t_val = sched_t_val
            else:
                t_val = float(timestep.reshape(-1)[0].item())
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
        explicit_t_sched = kwargs.pop("cfg_t_schedule", None)
        cfg_start = float(kwargs.get("cfg_interval_start", 0.0))
        shift = float(kwargs.get("shift", 1.0) or 1.0)
        cfg_end = normalize_cfg_interval_end(shift, kwargs.get("cfg_interval_end", 1.0))
        if cfg_end == 1.0 and float(kwargs.get("cfg_interval_end", 1.0)) < 1.0:
            kwargs["cfg_interval_end"] = 1.0
        guidance = float(kwargs.get("diffusion_guidance_scale", kwargs.get("diffusion_guidance_sale", 7.0)))
        if guidance > 1.0 and (cfg_start > 0.0 or cfg_end < 1.0):
            self_model.decoder._cfg_window = (cfg_start, cfg_end)
            if explicit_t_sched is not None:
                self_model.decoder._cfg_t_schedule = [float(v) for v in explicit_t_sched]
            else:
                is_turbo = bool(getattr(getattr(self_model, "config", None), "is_turbo", False))
                self_model.decoder._cfg_t_schedule = _build_cfg_t_schedule(
                    infer_steps=kwargs.get("infer_steps"),
                    shift=shift,
                    timesteps=kwargs.get("timesteps"),
                    cover_noise_strength=float(kwargs.get("cover_noise_strength", 0.0) or 0.0),
                    sampler_mode=str(kwargs.get("sampler_mode", "euler") or "euler"),
                    is_turbo=is_turbo,
                )
            self_model.decoder._cfg_step_idx = 0
            self_model.decoder._cond_kv_cache = None
            self_model.decoder._last_main_kv_id = None
        else:
            self_model.decoder._cfg_window = None
            self_model.decoder._cfg_t_schedule = None
            self_model.decoder._cfg_step_idx = 0
        try:
            return orig_generate_audio(*args, **kwargs)
        finally:
            self_model.decoder._cfg_window = None
            self_model.decoder._cfg_t_schedule = None
            self_model.decoder._cfg_step_idx = 0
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
                layer._rawchunks_orig_forward = layer.forward
                layer.forward = torch.compile(layer.forward, dynamic=True)
                layer._layer_compiled = True
        if hasattr(decoder, "norm_out") and getattr(decoder.norm_out, "weight", None) is not None:
            decoder.norm_out.forward = types.MethodType(_norm_forward, decoder.norm_out)

        decoder._fused_dit_kernels_installed = True
        print("[API Server] Whole-layer DiT Triton kernels installed (dynamic=True)")
    except Exception as exc:
        print(f"[API Server] Warning: DiT fused kernel compilation skipped: {exc}")


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


@dataclass
class AVCacheConfig:
    """Clean-room AVCache (arXiv:2612.11383) residual-error-gated DiT block delta cache settings."""

    enabled: bool = True
    threshold: float = 0.085
    max_consecutive_skips: int = 2
    min_steps: int = 12
    warmup_steps: int = 2
    tail_steps: int = 2

    @classmethod
    def from_env(cls) -> "AVCacheConfig":
        enabled = _env_flag("ACESTEP_AVCACHE_ENABLED", True)
        try:
            thr = float(os.getenv("ACESTEP_AVCACHE_THRESHOLD", "0.085"))
        except ValueError:
            thr = 0.085
        try:
            max_skip = int(os.getenv("ACESTEP_AVCACHE_MAX_SKIP", "2"))
        except ValueError:
            max_skip = 2
        return cls(
            enabled=enabled,
            threshold=max(0.01, min(0.35, thr)),
            max_consecutive_skips=max(1, min(4, max_skip)),
        )


@dataclass
class AVCacheStats:
    total_steps: int = 0
    full_steps: int = 0
    cached_steps: int = 0
    skipped_layer_calls: int = 0
    executed_layer_calls: int = 0
    last_rel_l1: float = 0.0


class AVCacheSession:
    """Per-generation adaptive feature cache reusing middle-stack DiT block deltas on low-drift steps."""

    def __init__(self, *, total_steps: int, config: AVCacheConfig) -> None:
        self.total_steps = max(0, int(total_steps))
        self.config = config
        self.stats = AVCacheStats()
        self.step_index = 0
        self.h_pre_by_key: dict[tuple[int, ...], torch.Tensor] = {}
        self.mid_delta_by_key: dict[tuple[int, ...], torch.Tensor] = {}
        self.acc_error_by_key: dict[tuple[int, ...], float] = {}
        self.consecutive_skips_by_key: dict[tuple[int, ...], int] = {}
        self._skip_active = False
        self._cur_h_pre: Optional[torch.Tensor] = None
        self._cur_key: Optional[tuple[int, ...]] = None

    def begin_middle_stack(self, hidden_states: torch.Tensor) -> tuple[bool, Optional[torch.Tensor]]:
        key = tuple(int(s) for s in hidden_states.shape)
        step = self.step_index
        self.step_index += 1
        self.stats.total_steps += 1

        in_window = (
            step >= self.config.warmup_steps
            and (self.total_steps <= 0 or step < self.total_steps - self.config.tail_steps)
        )
        prev_h = self.h_pre_by_key.get(key)
        cached_delta = self.mid_delta_by_key.get(key)
        consec = self.consecutive_skips_by_key.get(key, 0)

        if in_window and prev_h is not None and cached_delta is not None and consec < self.config.max_consecutive_skips:
            cur_f = hidden_states.detach().float()
            prev_f = prev_h.float()
            diff_l1 = (cur_f - prev_f).abs().mean()
            ref_l1 = prev_f.abs().mean().clamp_min(1e-6)
            rel_l1 = float((diff_l1 / ref_l1).item())
            self.stats.last_rel_l1 = rel_l1
            acc = self.acc_error_by_key.get(key, 0.0) + rel_l1
            if math.isfinite(acc) and acc < self.config.threshold:
                self.acc_error_by_key[key] = acc
                self.consecutive_skips_by_key[key] = consec + 1
                self.stats.cached_steps += 1
                self._skip_active = True
                self._cur_h_pre = None
                self._cur_key = key
                out = hidden_states + cached_delta.to(device=hidden_states.device, dtype=hidden_states.dtype)
                return True, out

        self._skip_active = False
        self._cur_h_pre = hidden_states.detach()
        self._cur_key = key
        self.acc_error_by_key[key] = 0.0
        self.consecutive_skips_by_key[key] = 0
        self.stats.full_steps += 1
        return False, None

    def end_middle_stack(self, hidden_states: torch.Tensor) -> None:
        if not self._skip_active and self._cur_h_pre is not None and self._cur_key is not None:
            self.h_pre_by_key[self._cur_key] = self._cur_h_pre
            self.mid_delta_by_key[self._cur_key] = (hidden_states.detach() - self._cur_h_pre).detach()
        self._cur_h_pre = None
        self._skip_active = False


def _extract_layer_hidden(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Optional[torch.Tensor]:
    if args and isinstance(args[0], torch.Tensor):
        return args[0]
    h = kwargs.get("hidden_states")
    return h if isinstance(h, torch.Tensor) else None


def _replace_layer_hidden_in_output(orig_out: Any, new_hidden: torch.Tensor) -> Any:
    if isinstance(orig_out, tuple):
        return (new_hidden,) + orig_out[1:]
    return new_hidden


@contextlib.contextmanager
def avcache_context(
    decoder: Any,
    *,
    total_steps: int,
    config: Optional[AVCacheConfig] = None,
) -> Iterator[Optional[AVCacheSession]]:
    """Activate clean-room AVCache adaptive feature caching on a decoder for one generation run."""
    cfg = config if config is not None else AVCacheConfig.from_env()
    if (
        decoder is None
        or not cfg.enabled
        or int(total_steps) < int(cfg.min_steps)
        or not getattr(decoder, "_avcache_installed", False)
    ):
        yield None
        return
    session = AVCacheSession(total_steps=int(total_steps), config=cfg)
    prev_session = getattr(decoder, "_avcache_session", None)
    decoder._avcache_session = session
    try:
        yield session
    finally:
        decoder._avcache_session = prev_session
        decoder._avcache_last_stats = session.stats


def install_avcache_acceleration(model: Any) -> bool:
    """Install zero-weight clean-room AVCache (arXiv:2612.11383) block delta reuse on non-turbo DiT decoders."""
    if torch is None:
        return False
    decoder = getattr(model, "decoder", None)
    if decoder is None or getattr(decoder, "_avcache_installed", False):
        return bool(getattr(decoder, "_avcache_installed", False))
    layers = getattr(decoder, "layers", None)
    if not layers or len(layers) < 4:
        return False

    n_layers = len(layers)
    k_pre = max(1, n_layers // 8)
    k_post = max(1, n_layers // 8)
    mid_end = n_layers - k_post
    if mid_end <= k_pre:
        return False

    def _wrap_mid_layer(layer_obj: Any, layer_idx: int) -> None:
        inner_forward = layer_obj.forward

        def _avcache_layer_forward(*args: Any, **kwargs: Any) -> Any:
            session: Optional[AVCacheSession] = getattr(decoder, "_avcache_session", None)
            if session is None:
                return inner_forward(*args, **kwargs)
            h_in = _extract_layer_hidden(args, kwargs)
            if h_in is None:
                return inner_forward(*args, **kwargs)

            if layer_idx == k_pre:
                hit, cached_out = session.begin_middle_stack(h_in)
                if hit and cached_out is not None:
                    session.stats.skipped_layer_calls += 1
                    sample_tail = getattr(decoder, "_avcache_sample_tail", None)
                    return (cached_out,) + sample_tail if sample_tail is not None else cached_out
                out = inner_forward(*args, **kwargs)
                session.stats.executed_layer_calls += 1
                decoder._avcache_sample_tail = out[1:] if isinstance(out, tuple) else None
                if layer_idx == mid_end - 1:
                    h_out = out[0] if isinstance(out, tuple) else out
                    if isinstance(h_out, torch.Tensor):
                        session.end_middle_stack(h_out)
                return out

            if session._skip_active:
                session.stats.skipped_layer_calls += 1
                if layer_idx == mid_end - 1:
                    session._skip_active = False
                sample_tail = getattr(decoder, "_avcache_sample_tail", None)
                return (h_in,) + sample_tail if sample_tail is not None else h_in

            out = inner_forward(*args, **kwargs)
            session.stats.executed_layer_calls += 1
            if layer_idx == mid_end - 1:
                h_out = out[0] if isinstance(out, tuple) else out
                if isinstance(h_out, torch.Tensor):
                    session.end_middle_stack(h_out)
            return out

        layer_obj._avcache_inner_forward = inner_forward
        layer_obj.forward = _avcache_layer_forward

    for idx in range(k_pre, mid_end):
        _wrap_mid_layer(layers[idx], idx)

    decoder._avcache_installed = True
    decoder._avcache_span = (k_pre, mid_end)

    is_turbo = bool(getattr(getattr(model, "config", None), "is_turbo", False))
    if not is_turbo and hasattr(model, "generate_audio") and not getattr(model, "_avcache_generate_wrapped", False):
        orig_gen = model.generate_audio

        def _avcache_generate_audio(self_m: Any, *args: Any, **kwargs: Any) -> Any:
            steps = int(kwargs.get("infer_steps") or 0)
            if steps <= 0 and kwargs.get("timesteps") is not None:
                ts = kwargs["timesteps"]
                steps = max(0, len(ts) - 1) if hasattr(ts, "__len__") else 0
            # Do not activate AVCache if DirectAudioEdit KV preservation is active for exact seam attention.
            if getattr(self_m.decoder, "_dae_kv_active", False):
                return orig_gen(*args, **kwargs)
            with avcache_context(self_m.decoder, total_steps=steps):
                return orig_gen(*args, **kwargs)

        model.generate_audio = types.MethodType(_avcache_generate_audio, model)
        model._avcache_generate_wrapped = True
    print(
        f"[API Server] Clean-room AVCache installed on DiT middle stack "
        f"(layers[{k_pre}:{mid_end}]/{n_layers}, enabled={AVCacheConfig.from_env().enabled})",
        flush=True,
    )
    return True


def _find_self_attn_kv_modules(decoder: Any) -> list[tuple[int, Any, Any]]:
    """Locate per-layer self-attention (k_proj, v_proj) modules without touching cross-attention."""
    layers = getattr(decoder, "layers", None)
    if not layers:
        return []
    found: list[tuple[int, Any, Any]] = []
    for idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None) or getattr(layer, "attn1", None)
        if attn is None:
            continue
        k_mod = getattr(attn, "k_proj", None) or getattr(attn, "to_k", None)
        v_mod = getattr(attn, "v_proj", None) or getattr(attn, "to_v", None)
        if isinstance(k_mod, torch.nn.Module) and isinstance(v_mod, torch.nn.Module):
            found.append((idx, k_mod, v_mod))
    return found


class DirectAudioEditKVPreserver:
    """Clean-room DirectAudioEdit (arXiv:2606.07356) inversion-free source K/V preserver for section repaint.

    Preserves exact source self-attention Keys & Values on untouched temporal positions
    (``preserve_mask = 1 - edit_mask``) in either paired-batch ``[src, tar]`` or sequential
    ``source -> target`` diffusion passes with zero inversion overhead.
    """

    def __init__(self, decoder: Any, edit_mask: torch.Tensor) -> None:
        self.decoder = decoder
        m = edit_mask.detach().float()
        while m.ndim < 3:
            m = m.unsqueeze(-1)
        # preserve_mask: [1_or_B, T, 1], 1.0 on untouched source bars, 0.0 inside edited span.
        self.preserve_mask = (1.0 - m.clamp(0.0, 1.0)).contiguous()
        self.mode: str = "off"
        self._cache: dict[tuple[int, str], torch.Tensor] = {}
        self._handles: list[Any] = []
        self._saved_forwards: list[tuple[Any, Any]] = []
        self.stats: dict[str, int] = {"paired_blends": 0, "source_captures": 0, "target_blends": 0}

    def set_mode(self, mode: str) -> None:
        if mode not in ("off", "paired", "source", "target"):
            raise ValueError(f"Unsupported DirectAudioEditKVPreserver mode: {mode}")
        self.mode = mode
        if mode == "source":
            self._cache.clear()

    def _aligned_mask(self, y: torch.Tensor) -> Optional[torch.Tensor]:
        if y.ndim < 3:
            return None
        t_len = int(y.shape[1])
        pm = self.preserve_mask
        if int(pm.shape[1]) != t_len:
            return None
        pm = pm.to(device=y.device, dtype=y.dtype)
        while pm.ndim < y.ndim:
            pm = pm.unsqueeze(-1)
        return pm

    def _make_hook(self, layer_idx: int, kind: str) -> Callable[[Any, Any, Any], Any]:
        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
            if self.mode == "off" or not isinstance(out, torch.Tensor) or out.ndim < 3:
                return out
            if self.mode == "paired":
                if int(out.shape[0]) < 2 or int(out.shape[0]) % 2 != 0:
                    return out
                pm = self._aligned_mask(out)
                if pm is None:
                    return out
                y_src, y_tar = out.chunk(2, dim=0)
                pm_b = int(pm.shape[0])
                tar_b = int(y_tar.shape[0])
                if pm_b not in (1, tar_b):
                    if pm_b > 0 and tar_b % pm_b == 0:
                        pm = pm.repeat(tar_b // pm_b, *([1] * (pm.ndim - 1)))
                    else:
                        pm = pm[:1]
                y_tar_new = pm * y_src.detach() + (1.0 - pm) * y_tar
                self.stats["paired_blends"] += 1
                return torch.cat([y_src, y_tar_new], dim=0)

            if self.mode == "source":
                pm = self._aligned_mask(out)
                if pm is not None:
                    self._cache[(layer_idx, kind)] = out.detach()
                    self.stats["source_captures"] += 1
                return out

            if self.mode == "target":
                y_src = self._cache.get((layer_idx, kind))
                if y_src is None or y_src.shape[1:] != out.shape[1:]:
                    return out
                pm = self._aligned_mask(out)
                if pm is None:
                    return out
                bsz_out = int(out.shape[0])
                bsz_src = int(y_src.shape[0])
                if bsz_src != bsz_out:
                    if bsz_src > 0 and bsz_out % bsz_src == 0:
                        reps = bsz_out // bsz_src
                        y_src = y_src.repeat(reps, *([1] * (y_src.ndim - 1)))
                    else:
                        return out
                pm_b = int(pm.shape[0])
                if pm_b not in (1, bsz_out):
                    if pm_b > 0 and bsz_out % pm_b == 0:
                        pm = pm.repeat(bsz_out // pm_b, *([1] * (pm.ndim - 1)))
                    else:
                        pm = pm[:1]
                self.stats["target_blends"] += 1
                return pm * y_src.to(device=out.device, dtype=out.dtype) + (1.0 - pm) * out
            return out

        return _hook

    def attach(self) -> None:
        layers = getattr(self.decoder, "layers", None) or ()
        # Temporarily bypass torch.compile layer wrappers so K/V hooks execute with zero Dynamo recompiles.
        for layer in layers:
            orig_fwd = getattr(layer, "_rawchunks_orig_forward", None)
            if callable(orig_fwd) and layer.forward is not orig_fwd:
                self._saved_forwards.append((layer, layer.forward))
                layer.forward = orig_fwd
        for layer_idx, k_mod, v_mod in _find_self_attn_kv_modules(self.decoder):
            self._handles.append(k_mod.register_forward_hook(self._make_hook(layer_idx, "k")))
            self._handles.append(v_mod.register_forward_hook(self._make_hook(layer_idx, "v")))
        self.decoder._dae_kv_active = True

    def detach(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()
        for layer, prev_fwd in reversed(self._saved_forwards):
            layer.forward = prev_fwd
        self._saved_forwards.clear()
        self._cache.clear()
        self.mode = "off"
        self.decoder._dae_kv_active = False


@contextlib.contextmanager
def direct_audio_edit_kv_context(
    decoder: Any,
    *,
    edit_mask: Optional[torch.Tensor],
    enabled: Optional[bool] = None,
) -> Iterator[Optional[DirectAudioEditKVPreserver]]:
    """Attach clean-room DirectAudioEdit source K/V preservation hooks for the duration of a repaint pass."""
    is_enabled = _env_flag("ACESTEP_DIRECT_AUDIO_EDIT_KV", True) if enabled is None else bool(enabled)
    if decoder is None or edit_mask is None or not is_enabled:
        yield None
        return
    if not _find_self_attn_kv_modules(decoder):
        yield None
        return
    preserver = DirectAudioEditKVPreserver(decoder, edit_mask)
    preserver.attach()
    try:
        yield preserver
    finally:
        preserver.detach()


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
        # Cover all dynamic=True branches (bsz==1 vs bsz>=2, seq>128 vs seq<=128,
        # LM hints True vs False) plus exact 180s b=2 SLA shape without redundant passes.
        warmup_shapes = (
            (2, 4500, 128, 512, True),
            (1, 1500, 128, 512, True),
            (2, 1500, 64, 32, False),
            (1, 250, 64, 32, False),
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
                    for bsz, t_len in ((2, 1500), (1, 250)):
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
            for bsz in (1, 2):
                dummy = torch.zeros((bsz, 64, chunk_size), device=vae_param.device, dtype=vae_param.dtype)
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
