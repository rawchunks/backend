"""Execution helpers for service generation diffusion and DirectAudioEdit (arXiv:2606.07356)."""

import random
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from loguru import logger

from .generate_music import (
    _check_cancel,
    apply_direct_audio_edit_step,
    build_bar_localized_edit_mask,
)


def _extract_bound_value(bound: Any) -> Optional[float]:
    if isinstance(bound, (list, tuple)):
        bound = bound[0] if bound else None
    if bound is None:
        return None
    val = float(bound)
    return None if val < 0.0 else val


def _build_shifted_timesteps(
    infer_steps: int,
    shift: float,
    timesteps: Optional[torch.Tensor],
    *,
    device: Any,
    dtype: Any,
) -> torch.Tensor:
    if timesteps is not None:
        t = timesteps.to(device=device, dtype=torch.float32)
        if t.numel() >= 2:
            if float(t[-1].item()) > 0.0:
                t = torch.cat([t, torch.zeros((1,), device=device, dtype=torch.float32)], dim=0)
            return t.to(dtype=dtype)
    steps = max(1, int(infer_steps))
    lin = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    alpha = max(1e-3, float(shift or 1.0))
    if abs(alpha - 1.0) > 1e-6:
        lin = (alpha * lin) / (1.0 + (alpha - 1.0) * lin)
    lin[0] = 1.0
    lin[-1] = 0.0
    return lin.to(dtype=dtype)


def _make_step_generators(
    seed: Any,
    batch_size: int,
    device: torch.device,
) -> Optional[List[Optional[torch.Generator]]]:
    if seed is None:
        return None
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if isinstance(seed, list):
        gens: List[Optional[torch.Generator]] = []
        for s in seed:
            if s is None or (isinstance(s, int) and s < 0):
                gens.append(None)
            else:
                gens.append(torch.Generator(device=dev).manual_seed(int(s)))
        if len(gens) < batch_size:
            gens.extend([None] * (batch_size - len(gens)))
        return gens[:batch_size]
    if isinstance(seed, int) and seed < 0:
        return None
    return [torch.Generator(device=dev).manual_seed(int(seed) + i) for i in range(batch_size)]


def _draw_shared_noise(
    shape: Tuple[int, ...],
    generators: Optional[List[Optional[torch.Generator]]],
    *,
    device: Any,
    dtype: Any,
) -> torch.Tensor:
    if not generators:
        return torch.randn(shape, device=device, dtype=dtype)
    bsz = shape[0]
    parts = []
    for i in range(bsz):
        gen = generators[i] if i < len(generators) else None
        if gen is None:
            parts.append(torch.randn(shape[1:], device=device, dtype=dtype))
        else:
            parts.append(torch.randn(shape[1:], generator=gen, device=device, dtype=dtype))
    return torch.stack(parts, dim=0)


class ServiceGenerateExecuteMixin:
    """Run diffusion execution for normalized service-generation requests."""

    def _unpack_service_processed_data(self, processed_data: Tuple[Any, ...]) -> Dict[str, Any]:
        """Convert batch preprocessing tuple into a keyed payload."""
        (
            keys,
            text_inputs,
            src_latents,
            target_latents,
            text_hidden_states,
            text_attention_mask,
            lyric_hidden_states,
            lyric_attention_mask,
            _audio_attention_mask,
            refer_audio_acoustic_hidden_states_packed,
            refer_audio_order_mask,
            chunk_mask,
            spans,
            is_covers,
            _audio_codes,
            lyric_token_idss,
            precomputed_lm_hints_25Hz,
            non_cover_text_hidden_states,
            non_cover_text_attention_masks,
            repaint_mask,
        ) = processed_data
        return {
            "keys": keys,
            "text_inputs": text_inputs,
            "src_latents": src_latents,
            "target_latents": target_latents,
            "text_hidden_states": text_hidden_states,
            "text_attention_mask": text_attention_mask,
            "lyric_hidden_states": lyric_hidden_states,
            "lyric_attention_mask": lyric_attention_mask,
            "refer_audio_acoustic_hidden_states_packed": refer_audio_acoustic_hidden_states_packed,
            "refer_audio_order_mask": refer_audio_order_mask,
            "chunk_mask": chunk_mask,
            "spans": spans,
            "is_covers": is_covers,
            "lyric_token_idss": lyric_token_idss,
            "precomputed_lm_hints_25Hz": precomputed_lm_hints_25Hz,
            "non_cover_text_hidden_states": non_cover_text_hidden_states,
            "non_cover_text_attention_masks": non_cover_text_attention_masks,
            "repaint_mask": repaint_mask,
        }

    def _resolve_service_seed_param(self, seed_list: Optional[List[int]]) -> Any:
        """Return model seed parameter: per-item seed list or random single seed."""
        if seed_list is not None:
            return seed_list
        return random.randint(0, 2**32 - 1)

    def _resolve_service_dcw_enabled(self, generate_kwargs: Dict[str, Any]) -> bool:
        """Return an explicit or loaded-model DCW value for backend execution."""
        dcw_enabled = generate_kwargs.get("dcw_enabled")
        if dcw_enabled is not None:
            return bool(dcw_enabled)
        config = getattr(self, "config", None)
        return bool(getattr(config, "is_turbo", False))

    def _build_service_generate_kwargs(
        self,
        payload: Dict[str, Any],
        seed_param: Any,
        infer_steps: int,
        guidance_scale: float,
        audio_cover_strength: float,
        cover_noise_strength: float,
        infer_method: str,
        use_adg: bool,
        cfg_interval_start: float,
        cfg_interval_end: float,
        shift: float,
        timesteps: Optional[List[float]],
        repaint_crossfade_frames: int = 10,
        repaint_injection_ratio: float = 0.5,
        sampler_mode: str = "euler",
        velocity_norm_threshold: float = 0.0,
        velocity_ema_factor: float = 0.0,
        dcw_enabled: Optional[bool] = None,
        dcw_mode: str = "double",
        dcw_scaler: float = 0.05,
        dcw_high_scaler: float = 0.02,
        dcw_wavelet: str = "haar",
        retake_seed: Any = None,
        retake_variance: float = 0.0,
    ) -> Dict[str, Any]:
        """Build kwargs passed to model generation backends."""
        repaint_mask = payload.get("repaint_mask")
        clean_src_latents = payload.get("target_latents") if repaint_mask is not None else None

        kwargs = {
            "text_hidden_states": payload["text_hidden_states"],
            "text_attention_mask": payload["text_attention_mask"],
            "lyric_hidden_states": payload["lyric_hidden_states"],
            "lyric_attention_mask": payload["lyric_attention_mask"],
            "refer_audio_acoustic_hidden_states_packed": payload["refer_audio_acoustic_hidden_states_packed"],
            "refer_audio_order_mask": payload["refer_audio_order_mask"],
            "src_latents": payload["src_latents"],
            "chunk_masks": payload["chunk_mask"],
            "is_covers": payload["is_covers"],
            "silence_latent": self.silence_latent,
            "seed": seed_param,
            "non_cover_text_hidden_states": payload["non_cover_text_hidden_states"],
            "non_cover_text_attention_mask": payload["non_cover_text_attention_masks"],
            "precomputed_lm_hints_25Hz": payload["precomputed_lm_hints_25Hz"],
            "audio_cover_strength": audio_cover_strength,
            "cover_noise_strength": cover_noise_strength,
            "infer_method": infer_method,
            "infer_steps": infer_steps,
            "diffusion_guidance_scale": guidance_scale,
            "use_adg": use_adg,
            "cfg_interval_start": cfg_interval_start,
            "cfg_interval_end": cfg_interval_end,
            "shift": shift,
            "repaint_mask": repaint_mask,
            "clean_src_latents": clean_src_latents,
            "repaint_crossfade_frames": repaint_crossfade_frames,
            "repaint_injection_ratio": repaint_injection_ratio,
            "sampler_mode": sampler_mode,
            "velocity_norm_threshold": velocity_norm_threshold,
            "velocity_ema_factor": velocity_ema_factor,
            "dcw_enabled": dcw_enabled,
            "dcw_mode": dcw_mode,
            "dcw_scaler": dcw_scaler,
            "dcw_high_scaler": dcw_high_scaler,
            "dcw_wavelet": dcw_wavelet,
            "retake_seed": retake_seed,
            "retake_variance": retake_variance,
        }
        if timesteps is not None:
            kwargs["timesteps"] = torch.tensor(timesteps, dtype=torch.float32, device=self.device)
        return kwargs

    def _run_direct_audio_edit_diffusion(
        self,
        *,
        payload: Dict[str, Any],
        generate_kwargs: Dict[str, Any],
        seed_param: Any,
        flow_edit_ctx: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run bar-localized DirectAudioEdit (arXiv:2606.07356) prediction-contrast diffusion loop.

        On every step t inside [n_min, n_max], evaluates v_source and v_target under shared noise ε
        and invokes ``apply_direct_audio_edit_step`` with ``edit_mask`` so untouched bars maintain
        exact 0.0 velocity drift.
        """
        task_type = str(flow_edit_ctx.get("task_type") or "repaint")
        # For repaint, payload["src_latents"] has the repaint window replaced with silence_latent;
        # read unmasked true source latents from payload["target_latents"] so untouched bars maintain
        # exact 0.0 velocity drift and v_source evaluates against true source audio.
        target_latents = payload.get("target_latents")
        if task_type == "repaint" and isinstance(target_latents, torch.Tensor):
            real_src_latents = target_latents
        else:
            real_src_latents = payload["src_latents"]
        bsz, seq, ch = real_src_latents.shape
        device, dtype = real_src_latents.device, real_src_latents.dtype
        n_min = max(0.0, min(1.0, float(flow_edit_ctx.get("n_min", 0.0))))
        n_max = max(n_min, min(1.0, float(flow_edit_ctx.get("n_max", 1.0))))
        n_avg = max(1, int(flow_edit_ctx.get("n_avg", 1)))
        contrast_scale = float(flow_edit_ctx.get("contrast_scale", 1.0))

        edit_bounds = flow_edit_ctx.get("edit_bounds") or (None, None)
        start_s = _extract_bound_value(edit_bounds[0]) if len(edit_bounds) >= 1 else None
        end_s = _extract_bound_value(edit_bounds[1]) if len(edit_bounds) >= 2 else None
        edit_mask = build_bar_localized_edit_mask(
            seq,
            frame_rate_hz=25.0,
            start_sec=start_s,
            end_sec=end_s,
            sections=flow_edit_ctx.get("sections"),
            bpm=flow_edit_ctx.get("bpm"),
            crossfade_frames=int(flow_edit_ctx.get("repaint_crossfade_frames", 0) or 0),
            device=device,
            dtype=dtype,
        )

        # Build source-branch text/lyric embeddings (target branch is already encoded in payload).
        if (
            flow_edit_ctx.get("source_text_hidden_states") is not None
            and flow_edit_ctx.get("source_lyric_hidden_states") is not None
        ):
            src_text_hs = flow_edit_ctx["source_text_hidden_states"].to(device=device, dtype=dtype)
            src_text_am = flow_edit_ctx.get("source_text_attention_mask", payload["text_attention_mask"]).to(
                device=device, dtype=dtype
            )
            src_lyric_hs = flow_edit_ctx["source_lyric_hidden_states"].to(device=device, dtype=dtype)
            src_lyric_am = flow_edit_ctx.get("source_lyric_attention_mask", payload["lyric_attention_mask"]).to(
                device=device, dtype=dtype
            )
        else:
            from .service_generate_flow_edit_source import embed_source, tokenize_source

            src_text_ids, src_text_am, src_lyric_ids, src_lyric_am = tokenize_source(
                self,
                source_caption=str(flow_edit_ctx.get("source_caption") or ""),
                source_lyrics=str(flow_edit_ctx.get("source_lyrics") or ""),
                vocal_languages=flow_edit_ctx.get("vocal_languages"),
                metas=flow_edit_ctx.get("metas"),
                instructions=flow_edit_ctx.get("instructions"),
                batch_size=bsz,
            )
            src_text_hs, src_lyric_hs = embed_source(self, src_text_ids, src_lyric_ids)
            src_text_am = src_text_am.to(device=device, dtype=dtype)
            src_lyric_am = src_lyric_am.to(device=device, dtype=dtype)

        if task_type == "text2music":
            sil = self.silence_latent.to(device=device, dtype=dtype)
            available = sil.shape[1]
            if seq <= available:
                sil_slice = sil[0, :seq, :]
            else:
                repeats = (seq + available - 1) // available
                sil_slice = sil[0].repeat(repeats, 1)[:seq, :]
            ctx_input = sil_slice.unsqueeze(0).expand(bsz, seq, ch).contiguous()
            is_covers_arg = torch.zeros(bsz, dtype=torch.long, device=device)
            src_hints_arg = None
            tar_hints_arg = payload.get("precomputed_lm_hints_25Hz")
        else:
            ctx_input = real_src_latents
            is_covers_arg = payload["is_covers"]
            src_hints_arg = None
            tar_hints_arg = payload.get("precomputed_lm_hints_25Hz")

        attn_mask = torch.ones((bsz, seq), device=device, dtype=dtype)
        guidance_scale = float(generate_kwargs.get("diffusion_guidance_scale", 1.0) or 1.0)
        cfg_start = float(generate_kwargs.get("cfg_interval_start", 0.0) or 0.0)
        cfg_end = float(generate_kwargs.get("cfg_interval_end", 1.0) or 1.0)
        null_cond_emb = getattr(self.model, "null_condition_emb", None)
        do_cfg = guidance_scale > 1.0 and null_cond_emb is not None

        t_sched = _build_shifted_timesteps(
            int(generate_kwargs.get("infer_steps", 8) or 8),
            float(generate_kwargs.get("shift", 1.0) or 1.0),
            generate_kwargs.get("timesteps"),
            device=device,
            dtype=dtype,
        )
        t_sched_cpu = [float(v) for v in t_sched.detach().cpu().tolist()]
        infer_steps = max(0, len(t_sched_cpu) - 1)
        n_min_step = int(infer_steps * n_min)
        n_max_step = max(n_min_step + 1, int(infer_steps * n_max)) if infer_steps > 0 else 0
        fwd_seed = generate_kwargs.get("retake_seed")
        if fwd_seed is None:
            fwd_seed = seed_param
        generators = _make_step_generators(fwd_seed, bsz, device)

        total_start = time.time()
        steps_executed = 0
        with torch.inference_mode():
            with self._load_model_context("model"):
                src_enc_hs, src_enc_am, src_ctx = self.model.prepare_condition(
                    text_hidden_states=src_text_hs,
                    text_attention_mask=src_text_am,
                    lyric_hidden_states=src_lyric_hs,
                    lyric_attention_mask=src_lyric_am,
                    refer_audio_acoustic_hidden_states_packed=payload["refer_audio_acoustic_hidden_states_packed"],
                    refer_audio_order_mask=payload["refer_audio_order_mask"],
                    hidden_states=ctx_input,
                    attention_mask=attn_mask,
                    silence_latent=self.silence_latent,
                    src_latents=ctx_input,
                    chunk_masks=payload["chunk_mask"],
                    is_covers=is_covers_arg,
                    precomputed_lm_hints_25Hz=src_hints_arg,
                )
                tar_enc_hs, tar_enc_am, tar_ctx = self.model.prepare_condition(
                    text_hidden_states=payload["text_hidden_states"],
                    text_attention_mask=payload["text_attention_mask"],
                    lyric_hidden_states=payload["lyric_hidden_states"],
                    lyric_attention_mask=payload["lyric_attention_mask"],
                    refer_audio_acoustic_hidden_states_packed=payload["refer_audio_acoustic_hidden_states_packed"],
                    refer_audio_order_mask=payload["refer_audio_order_mask"],
                    hidden_states=ctx_input,
                    attention_mask=attn_mask,
                    silence_latent=self.silence_latent,
                    src_latents=ctx_input,
                    chunk_masks=payload["chunk_mask"],
                    is_covers=is_covers_arg,
                    precomputed_lm_hints_25Hz=tar_hints_arg,
                )

                from transformers.cache_utils import DynamicCache, EncoderDecoderCache

                can_batch_pair = (
                    src_enc_hs.shape == tar_enc_hs.shape
                    and src_enc_am.shape == tar_enc_am.shape
                    and src_ctx.shape == tar_ctx.shape
                )
                pair_enc_hs = pair_enc_am = pair_ctx = pair_attn = None
                pair_kv_cache = None
                pair_cfg_enc_hs = pair_cfg_enc_am = pair_cfg_ctx = pair_cfg_attn = None
                pair_cfg_kv_cache = None
                src_kv_cache = tar_kv_cache = None
                src_cfg_kv_cache = tar_cfg_kv_cache = None
                src_cfg_enc_hs = src_cfg_enc_am = src_cfg_ctx = None
                tar_cfg_enc_hs = tar_cfg_enc_am = tar_cfg_ctx = None
                cfg_attn_mask = None

                if can_batch_pair:
                    pair_enc_hs = torch.cat([src_enc_hs, tar_enc_hs], dim=0)
                    pair_enc_am = torch.cat([src_enc_am, tar_enc_am], dim=0)
                    pair_ctx = torch.cat([src_ctx, tar_ctx], dim=0)
                    pair_attn = torch.cat([attn_mask, attn_mask], dim=0)
                    pair_kv_cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
                    if do_cfg:
                        null_hs = null_cond_emb.to(device=device, dtype=src_enc_hs.dtype).expand_as(src_enc_hs)
                        pair_cfg_enc_hs = torch.cat([src_enc_hs, null_hs, tar_enc_hs, null_hs], dim=0)
                        pair_cfg_enc_am = torch.cat([src_enc_am, src_enc_am, tar_enc_am, tar_enc_am], dim=0)
                        pair_cfg_ctx = torch.cat([src_ctx, src_ctx, tar_ctx, tar_ctx], dim=0)
                        pair_cfg_attn = torch.cat([attn_mask, attn_mask, attn_mask, attn_mask], dim=0)
                        pair_cfg_kv_cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
                else:
                    src_kv_cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
                    tar_kv_cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
                    if do_cfg:
                        src_null_hs = null_cond_emb.to(device=device, dtype=src_enc_hs.dtype).expand_as(src_enc_hs)
                        tar_null_hs = null_cond_emb.to(device=device, dtype=tar_enc_hs.dtype).expand_as(tar_enc_hs)
                        src_cfg_enc_hs = torch.cat([src_enc_hs, src_null_hs], dim=0)
                        src_cfg_enc_am = torch.cat([src_enc_am, src_enc_am], dim=0)
                        src_cfg_ctx = torch.cat([src_ctx, src_ctx], dim=0)
                        tar_cfg_enc_hs = torch.cat([tar_enc_hs, tar_null_hs], dim=0)
                        tar_cfg_enc_am = torch.cat([tar_enc_am, tar_enc_am], dim=0)
                        tar_cfg_ctx = torch.cat([tar_ctx, tar_ctx], dim=0)
                        cfg_attn_mask = torch.cat([attn_mask, attn_mask], dim=0)
                        src_cfg_kv_cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
                        tar_cfg_kv_cache = EncoderDecoderCache(DynamicCache(), DynamicCache())

                def _decoder_velocity(
                    zt: torch.Tensor,
                    t_val: float,
                    enc_hs: torch.Tensor,
                    enc_am: torch.Tensor,
                    ctx: torch.Tensor,
                    apply_cfg_now: bool,
                    *,
                    kv_cache: Any,
                    cfg_enc_hs: Optional[torch.Tensor] = None,
                    cfg_enc_am: Optional[torch.Tensor] = None,
                    cfg_ctx: Optional[torch.Tensor] = None,
                ) -> torch.Tensor:
                    if do_cfg and apply_cfg_now:
                        x_in = torch.cat([zt, zt], dim=0)
                        t_vec = torch.full((x_in.shape[0],), t_val, device=device, dtype=dtype)
                        raw = self.model.decoder(
                            hidden_states=x_in,
                            timestep=t_vec,
                            timestep_r=t_vec,
                            attention_mask=cfg_attn_mask,
                            encoder_hidden_states=cfg_enc_hs,
                            encoder_attention_mask=cfg_enc_am,
                            context_latents=cfg_ctx,
                            use_cache=True,
                            past_key_values=kv_cache,
                        )
                        pred = raw[0] if isinstance(raw, tuple) else raw
                        v_cond, v_uncond = pred.chunk(2, dim=0)
                        return v_uncond + guidance_scale * (v_cond - v_uncond)
                    t_vec = torch.full((zt.shape[0],), t_val, device=device, dtype=dtype)
                    raw = self.model.decoder(
                        hidden_states=zt,
                        timestep=t_vec,
                        timestep_r=t_vec,
                        attention_mask=attn_mask,
                        encoder_hidden_states=enc_hs,
                        encoder_attention_mask=enc_am,
                        context_latents=ctx,
                        use_cache=True,
                        past_key_values=kv_cache,
                    )
                    return raw[0] if isinstance(raw, tuple) else raw

                z_edit = real_src_latents.clone()
                from acestep.api.kernels import direct_audio_edit_kv_context

                use_kv_preserve = task_type == "repaint"
                with direct_audio_edit_kv_context(
                    self.model.decoder,
                    edit_mask=edit_mask if use_kv_preserve else None,
                ) as kv_preserver:
                    for step_idx in range(infer_steps):
                        _check_cancel()
                        if step_idx < n_min_step or step_idx >= n_max_step:
                            continue
                        t_curr_f = t_sched_cpu[step_idx]
                        dt = t_sched_cpu[step_idx + 1] - t_curr_f
                        apply_cfg_now = do_cfg and (cfg_start <= t_curr_f <= cfg_end)

                        v_src_sum = torch.zeros_like(z_edit)
                        v_tar_sum = torch.zeros_like(z_edit)
                        for _ in range(n_avg):
                            eps = _draw_shared_noise(real_src_latents.shape, generators, device=device, dtype=dtype)
                            z_src_t = (1.0 - t_curr_f) * real_src_latents + t_curr_f * eps
                            z_tar_t = z_edit + z_src_t - real_src_latents
                            if can_batch_pair:
                                if kv_preserver is not None:
                                    kv_preserver.set_mode("paired")
                                if apply_cfg_now:
                                    x_pair = torch.cat([z_src_t, z_src_t, z_tar_t, z_tar_t], dim=0)
                                    t_pair = torch.full((x_pair.shape[0],), t_curr_f, device=device, dtype=dtype)
                                    raw_pair = self.model.decoder(
                                        hidden_states=x_pair,
                                        timestep=t_pair,
                                        timestep_r=t_pair,
                                        attention_mask=pair_cfg_attn,
                                        encoder_hidden_states=pair_cfg_enc_hs,
                                        encoder_attention_mask=pair_cfg_enc_am,
                                        context_latents=pair_cfg_ctx,
                                        use_cache=True,
                                        past_key_values=pair_cfg_kv_cache,
                                    )
                                    pred_pair = raw_pair[0] if isinstance(raw_pair, tuple) else raw_pair
                                    v_src_c, v_src_u, v_tar_c, v_tar_u = pred_pair.chunk(4, dim=0)
                                    v_src = v_src_u + guidance_scale * (v_src_c - v_src_u)
                                    v_tar = v_tar_u + guidance_scale * (v_tar_c - v_tar_u)
                                else:
                                    x_pair = torch.cat([z_src_t, z_tar_t], dim=0)
                                    t_pair = torch.full((x_pair.shape[0],), t_curr_f, device=device, dtype=dtype)
                                    raw_pair = self.model.decoder(
                                        hidden_states=x_pair,
                                        timestep=t_pair,
                                        timestep_r=t_pair,
                                        attention_mask=pair_attn,
                                        encoder_hidden_states=pair_enc_hs,
                                        encoder_attention_mask=pair_enc_am,
                                        context_latents=pair_ctx,
                                        use_cache=True,
                                        past_key_values=pair_kv_cache,
                                    )
                                    pred_pair = raw_pair[0] if isinstance(raw_pair, tuple) else raw_pair
                                    v_src, v_tar = pred_pair.chunk(2, dim=0)
                            else:
                                if kv_preserver is not None:
                                    kv_preserver.set_mode("source")
                                v_src = _decoder_velocity(
                                    z_src_t,
                                    t_curr_f,
                                    src_enc_hs,
                                    src_enc_am,
                                    src_ctx,
                                    apply_cfg_now,
                                    kv_cache=src_cfg_kv_cache if apply_cfg_now else src_kv_cache,
                                    cfg_enc_hs=src_cfg_enc_hs,
                                    cfg_enc_am=src_cfg_enc_am,
                                    cfg_ctx=src_cfg_ctx,
                                )
                                if kv_preserver is not None:
                                    kv_preserver.set_mode("target")
                                v_tar = _decoder_velocity(
                                    z_tar_t,
                                    t_curr_f,
                                    tar_enc_hs,
                                    tar_enc_am,
                                    tar_ctx,
                                    apply_cfg_now,
                                    kv_cache=tar_cfg_kv_cache if apply_cfg_now else tar_kv_cache,
                                    cfg_enc_hs=tar_cfg_enc_hs,
                                    cfg_enc_am=tar_cfg_enc_am,
                                    cfg_ctx=tar_cfg_ctx,
                                )
                            if kv_preserver is not None:
                                kv_preserver.set_mode("off")
                            v_src_sum = v_src_sum + v_src
                            v_tar_sum = v_tar_sum + v_tar

                        v_src_avg = v_src_sum / float(n_avg)
                        v_tar_avg = v_tar_sum / float(n_avg)
                        z_edit = apply_direct_audio_edit_step(
                            z_edit,
                            v_tar_avg,
                            v_src_avg,
                            dt=dt,
                            edit_mask=edit_mask,
                            scale=contrast_scale,
                        )
                        steps_executed += 1
                kv_blends = (
                    int(kv_preserver.stats["paired_blends"] + kv_preserver.stats["target_blends"])
                    if kv_preserver is not None
                    else 0
                )

        elapsed = time.time() - total_start
        time_costs = {
            "diffusion_time_cost": elapsed,
            "diffusion_per_step_time_cost": elapsed / max(1, steps_executed),
            "total_time_cost": elapsed,
        }
        outputs = {
            "target_latents": z_edit,
            "direct_audio_edit_steps": steps_executed,
            "direct_audio_edit_kv_blends": kv_blends,
            "time_costs": time_costs,
        }
        return outputs, tar_enc_hs, tar_enc_am, tar_ctx

    def _execute_service_generate_diffusion(
        self,
        payload: Dict[str, Any],
        generate_kwargs: Dict[str, Any],
        seed_param: Any,
        infer_method: str,
        shift: float,
        audio_cover_strength: float,
        retake_seed: Any = None,
        retake_variance: float = 0.0,
        flow_edit_ctx: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute condition preparation and diffusion using DirectAudioEdit, MLX, or PyTorch backend."""
        generate_kwargs = {
            **generate_kwargs,
            "dcw_enabled": self._resolve_service_dcw_enabled(generate_kwargs),
        }

        if flow_edit_ctx is not None and (flow_edit_ctx.get("direct_audio_edit") or flow_edit_ctx.get("morph")):
            logger.info(
                "[service_generate] DirectAudioEdit (arXiv:2606.07356) contrast diffusion active (task={})",
                flow_edit_ctx.get("task_type"),
            )
            return self._run_direct_audio_edit_diffusion(
                payload=payload,
                generate_kwargs=generate_kwargs,
                seed_param=seed_param,
                flow_edit_ctx=flow_edit_ctx,
            )

        dit_backend = (
            "MLX (native)" if (getattr(self, "use_mlx_dit", False) and getattr(self, "mlx_decoder", None) is not None) else f"PyTorch ({self.device})"
        )
        logger.info(f"[service_generate] Generating audio... (DiT backend: {dit_backend})")
        with torch.inference_mode():
            with self._load_model_context("model"):
                encoder_hidden_states, encoder_attention_mask, context_latents = self.model.prepare_condition(
                    text_hidden_states=payload["text_hidden_states"],
                    text_attention_mask=payload["text_attention_mask"],
                    lyric_hidden_states=payload["lyric_hidden_states"],
                    lyric_attention_mask=payload["lyric_attention_mask"],
                    refer_audio_acoustic_hidden_states_packed=payload["refer_audio_acoustic_hidden_states_packed"],
                    refer_audio_order_mask=payload["refer_audio_order_mask"],
                    hidden_states=payload["src_latents"],
                    attention_mask=torch.ones(
                        payload["src_latents"].shape[0],
                        payload["src_latents"].shape[1],
                        device=payload["src_latents"].device,
                        dtype=payload["src_latents"].dtype,
                    ),
                    silence_latent=self.silence_latent,
                    src_latents=payload["src_latents"],
                    chunk_masks=payload["chunk_mask"],
                    is_covers=payload["is_covers"],
                    precomputed_lm_hints_25Hz=payload["precomputed_lm_hints_25Hz"],
                )

                if getattr(self, "use_mlx_dit", False) and getattr(self, "mlx_decoder", None) is not None:
                    dcw_enabled = generate_kwargs["dcw_enabled"]
                    if dcw_enabled and generate_kwargs.get("dcw_wavelet", "haar") != "haar":
                        logger.info(
                            "[service_generate] DCW enabled on MLX path with "
                            "wavelet='{}'; non-Haar wavelets use the PyTorch "
                            "bridge and fall back to native Haar only if the "
                            "bridge dependencies are unavailable.",
                            generate_kwargs.get("dcw_wavelet"),
                        )
                    try:
                        enc_hs_nc, enc_am_nc, ctx_nc = None, None, None
                        if audio_cover_strength < 1.0 and payload["non_cover_text_hidden_states"] is not None:
                            non_is_covers = torch.zeros_like(payload["is_covers"])
                            sil_exp = self.silence_latent[:, :payload["src_latents"].shape[1], :].expand(
                                payload["src_latents"].shape[0], -1, -1
                            )
                            enc_hs_nc, enc_am_nc, ctx_nc = self.model.prepare_condition(
                                text_hidden_states=payload["non_cover_text_hidden_states"],
                                text_attention_mask=payload["non_cover_text_attention_masks"],
                                lyric_hidden_states=payload["lyric_hidden_states"],
                                lyric_attention_mask=payload["lyric_attention_mask"],
                                refer_audio_acoustic_hidden_states_packed=payload["refer_audio_acoustic_hidden_states_packed"],
                                refer_audio_order_mask=payload["refer_audio_order_mask"],
                                hidden_states=sil_exp,
                                attention_mask=torch.ones(
                                    sil_exp.shape[0], sil_exp.shape[1], device=sil_exp.device, dtype=sil_exp.dtype
                                ),
                                silence_latent=self.silence_latent,
                                src_latents=sil_exp,
                                chunk_masks=payload["chunk_mask"],
                                is_covers=non_is_covers,
                            )

                        null_cond_emb = getattr(self.model, "null_condition_emb", None)

                        outputs = self._mlx_run_diffusion(
                            encoder_hidden_states=encoder_hidden_states,
                            encoder_attention_mask=encoder_attention_mask,
                            context_latents=context_latents,
                            src_latents=payload["src_latents"],
                            seed=seed_param,
                            infer_method=infer_method,
                            shift=shift,
                            timesteps=generate_kwargs.get("timesteps"),
                            infer_steps=generate_kwargs.get("infer_steps"),
                            guidance_scale=generate_kwargs.get("diffusion_guidance_scale", 1.0),
                            null_condition_emb=null_cond_emb,
                            cfg_interval_start=generate_kwargs.get("cfg_interval_start", 0.0),
                            cfg_interval_end=generate_kwargs.get("cfg_interval_end", 1.0),
                            audio_cover_strength=audio_cover_strength,
                            encoder_hidden_states_non_cover=enc_hs_nc,
                            encoder_attention_mask_non_cover=enc_am_nc,
                            context_latents_non_cover=ctx_nc,
                            sampler_mode=generate_kwargs.get("sampler_mode", "euler"),
                            velocity_norm_threshold=generate_kwargs.get("velocity_norm_threshold", 0.0),
                            velocity_ema_factor=generate_kwargs.get("velocity_ema_factor", 0.0),
                            dcw_enabled=dcw_enabled,
                            dcw_mode=generate_kwargs.get("dcw_mode", "double"),
                            dcw_scaler=generate_kwargs.get("dcw_scaler", 0.05),
                            dcw_high_scaler=generate_kwargs.get("dcw_high_scaler", 0.02),
                            dcw_wavelet=generate_kwargs.get("dcw_wavelet", "haar"),
                            retake_seed=retake_seed,
                            retake_variance=retake_variance,
                            repaint_mask=generate_kwargs.get("repaint_mask"),
                            clean_src_latents=generate_kwargs.get("clean_src_latents"),
                            repaint_crossfade_frames=generate_kwargs.get("repaint_crossfade_frames", 10),
                            repaint_injection_ratio=generate_kwargs.get("repaint_injection_ratio", 0.5),
                        )
                        _tc = outputs.get("time_costs", {})
                        logger.info(
                            "[service_generate] DiT diffusion complete via MLX ({:.2f}s total, {:.3f}s/step).",
                            _tc.get("diffusion_time_cost", 0),
                            _tc.get("diffusion_per_step_time_cost", 0),
                        )
                    except Exception as exc:
                        logger.warning("[service_generate] MLX diffusion failed ({}); falling back to PyTorch.", exc)
                        outputs = self.model.generate_audio(**generate_kwargs)
                else:
                    from acestep.api.gpu import _wrap_decoder_cancel
                    from acestep.api.http.cancel import check_active_job_cancelled

                    _wrap_decoder_cancel(self)
                    check_active_job_cancelled()
                    logger.info("[service_generate] DiT diffusion via PyTorch ({})...", self.device)
                    outputs = self.model.generate_audio(**generate_kwargs)
                    check_active_job_cancelled()

        return outputs, encoder_hidden_states, encoder_attention_mask, context_latents
