"""Top-level ``generate_music`` orchestration mixin.

This module provides the public ``generate_music`` entry point extracted from
``AceStepHandler`` so orchestration stays separate from lower-level helpers.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import gc
import math
import os
import time
import traceback
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
from loguru import logger

from acestep.constants import DEFAULT_DIT_INSTRUCTION
from acestep.core.generation.handler.repaint_waveform_splice import (
    apply_repaint_waveform_splice,
)
from acestep.gpu_config import (
    DIT_INFERENCE_VRAM_PER_BATCH,
    VRAM_SAFETY_MARGIN_GB,
    get_dit_type_from_path,
    get_effective_free_vram_gb,
)

_ACTIVE_GENERATION_EXTRAS: ContextVar[Any] = ContextVar("acestep_generation_extras", default=None)


@contextmanager
def generation_extras_context(extras: Any) -> Iterator[None]:
    """Propagate overlay GenerationExtras across unpatched upstream generate_music."""
    token = _ACTIVE_GENERATION_EXTRAS.set(extras)
    try:
        yield
    finally:
        _ACTIVE_GENERATION_EXTRAS.reset(token)


def build_bar_localized_edit_mask(
    num_frames: int,
    *,
    frame_rate_hz: float = 25.0,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    sections: Optional[Sequence[Dict[str, Any]]] = None,
    bpm: Optional[float] = None,
    beats_per_bar: int = 4,
    crossfade_frames: int = 0,
    device: Any = None,
    dtype: Any = None,
) -> torch.Tensor:
    """Build a [1, num_frames, 1] temporal mask for bar-localized DirectAudioEdit (arXiv:2606.07356, Jun 5, 2026) contrast.

    Returns 1.0 inside edited spans and 0.0 outside so untouched bars incur exact 0.0 velocity drift.
    """
    n = max(1, int(num_frames))
    mask = torch.zeros((1, n, 1), device=device, dtype=dtype or torch.float32)
    spans: List[Tuple[int, int]] = []
    if start_sec is not None and end_sec is not None and float(end_sec) > float(start_sec):
        s_idx = max(0, min(n, int(round(float(start_sec) * frame_rate_hz))))
        e_idx = max(s_idx, min(n, int(round(float(end_sec) * frame_rate_hz))))
        if e_idx > s_idx:
            spans.append((s_idx, e_idx))
    elif sections:
        sec_per_bar = (60.0 / float(bpm)) * float(max(1, beats_per_bar)) if (bpm and float(bpm) > 0) else 2.0
        for sec in sections:
            if not isinstance(sec, dict):
                continue
            s_sec = sec.get("start_sec")
            e_sec = sec.get("end_sec")
            if s_sec is None:
                s_sec = float(sec.get("start_bar", 0)) * sec_per_bar
            if e_sec is None:
                e_sec = float(sec.get("end_bar", int(sec.get("start_bar", 0)) + 1)) * sec_per_bar
            s_idx = max(0, min(n, int(round(float(s_sec) * frame_rate_hz))))
            e_idx = max(s_idx, min(n, int(round(float(e_sec) * frame_rate_hz))))
            if e_idx > s_idx:
                spans.append((s_idx, e_idx))
    if not spans:
        mask.fill_(1.0)
        return mask
    cf = max(0, int(crossfade_frames))
    for s_idx, e_idx in spans:
        mask[:, s_idx:e_idx, :] = 1.0
        if cf > 0:
            ramp_in_start = max(0, s_idx - cf)
            ramp_in_len = s_idx - ramp_in_start
            if ramp_in_len > 0:
                t = torch.linspace(0.0, 1.0, ramp_in_len + 2, device=mask.device, dtype=mask.dtype)[1:-1]
                ramp = 0.5 * (1.0 - torch.cos(t * math.pi))
                mask[:, ramp_in_start:s_idx, 0] = torch.maximum(mask[:, ramp_in_start:s_idx, 0], ramp.unsqueeze(0))
            ramp_out_end = min(n, e_idx + cf)
            ramp_out_len = ramp_out_end - e_idx
            if ramp_out_len > 0:
                t = torch.linspace(0.0, 1.0, ramp_out_len + 2, device=mask.device, dtype=mask.dtype)[1:-1]
                ramp = 0.5 * (1.0 + torch.cos(t * math.pi))
                mask[:, e_idx:ramp_out_end, 0] = torch.maximum(mask[:, e_idx:ramp_out_end, 0], ramp.unsqueeze(0))
    return mask


def direct_audio_edit_velocity(
    v_target: torch.Tensor,
    v_source: torch.Tensor,
    *,
    edit_mask: Optional[torch.Tensor] = None,
    scale: float = 1.0,
) -> torch.Tensor:
    """Clean-room DirectAudioEdit (arXiv:2606.07356, Jun 5, 2026) contrast velocity v = v_src + gamma*(v_tgt - v_src)*mask."""
    delta_v = direct_audio_edit_contrast(v_target, v_source, edit_mask=edit_mask, scale=scale)
    return v_source + delta_v


def direct_audio_edit_contrast(
    v_target: torch.Tensor,
    v_source: torch.Tensor,
    *,
    edit_mask: Optional[torch.Tensor] = None,
    scale: float = 1.0,
) -> torch.Tensor:
    """Clean-room DirectAudioEdit (arXiv:2606.07356, Jun 5, 2026) prediction contrast Δv = scale * (v_target - v_source) * edit_mask.

    Under shared noise ε at flow timestep t, untouched bars (edit_mask == 0) receive strictly zero
    contrast velocity so unedited source regions stay drift-free.
    """
    delta_v = (v_target - v_source) * float(scale)
    if edit_mask is not None:
        m = edit_mask.to(device=delta_v.device, dtype=delta_v.dtype)
        while m.ndim < delta_v.ndim:
            m = m.unsqueeze(-1)
        delta_v = delta_v * m
    return delta_v


def apply_direct_audio_edit_step(
    z_edit: torch.Tensor,
    v_target: torch.Tensor,
    v_source: torch.Tensor,
    dt: float,
    *,
    edit_mask: Optional[torch.Tensor] = None,
    scale: float = 1.0,
) -> torch.Tensor:
    """Advance edited latent by DirectAudioEdit (arXiv:2606.07356) Euler step z_{t-dt} = z_t + dt * Δv with zero drift outside edit_mask."""
    delta_v = direct_audio_edit_contrast(v_target, v_source, edit_mask=edit_mask, scale=scale)
    return z_edit + float(dt) * delta_v


def _check_cancel() -> None:
    try:
        from acestep.api.http.cancel import check_active_job_cancelled
    except ImportError:
        return
    check_active_job_cancelled()


def _is_job_cancelled_error(exc: BaseException) -> bool:
    try:
        from acestep.api.http.cancel import JobCancelledError
    except ImportError:
        return False
    return isinstance(exc, JobCancelledError)


def _measure_tensor_rms_gpu(
    wav: torch.Tensor,
    sample_rate: int,
    region: Optional[Tuple[float, float]] = None,
) -> float:
    """Noise-gated RMS (-50 dBFS) matching backend/editing/audio.ts:measureWaveRmsAndPeak."""
    total_frames = int(wav.shape[-1])
    if total_frames <= 0 or wav.numel() == 0:
        return 0.0
    if region is not None:
        start_frame = max(0, min(total_frames, int(math.floor(max(0.0, region[0]) * sample_rate))))
        end_frame = max(start_frame, min(total_frames, int(math.ceil(max(0.0, region[1]) * sample_rate))))
    else:
        start_frame, end_frame = 0, total_frames
    span = end_frame - start_frame
    if span <= 0:
        return 0.0
    stride = max(1, span // 48000)
    sliced = wav[..., start_frame:end_frame:stride].float().abs()
    mask = sliced >= 0.00316  # -50 dBFS noise floor gate
    active_count = int(mask.sum().item())
    if active_count <= 0:
        return 0.0
    sum_sq = float((sliced[mask] ** 2).sum().item())
    return math.sqrt(sum_sq / active_count)


def _match_loudness_gpu(
    pred_wavs: torch.Tensor,
    src_wavs: Optional[torch.Tensor],
    sample_rate: int,
    *,
    repainting_starts: Optional[Sequence[Optional[float]]] = None,
    repainting_ends: Optional[Sequence[Optional[float]]] = None,
    ramp_sec: float = 0.025,
    target_ratio: float = 1.0,
    min_gain: float = 0.5,
    max_gain: float = 4.0,
) -> Tuple[torch.Tensor, bool]:
    """GPU PyTorch loudness match mirroring backend/editing/audio.ts:matchLoudness (<2ms)."""
    if src_wavs is None or pred_wavs is None or pred_wavs.numel() == 0 or src_wavs.numel() == 0:
        return pred_wavs, False
    device = pred_wavs.device
    orig_dtype = pred_wavs.dtype
    ref_tensor = src_wavs
    if ref_tensor.dim() == 2:
        ref_tensor = ref_tensor.unsqueeze(0)
    ref_tensor = ref_tensor.to(device=device, dtype=torch.float32)

    knee = 0.891      # -1.0 dBFS
    ceiling = 0.97    # -0.26 dBFS
    headroom = ceiling - knee
    batch_size = int(pred_wavs.shape[0])
    out_wavs = pred_wavs.clone()
    matched_any = False

    for b_idx in range(batch_size):
        gen_b = pred_wavs[b_idx].float()
        ref_b = ref_tensor[min(b_idx, int(ref_tensor.shape[0]) - 1)]
        total_frames = int(gen_b.shape[-1])
        if total_frames <= 0:
            continue

        region: Optional[Tuple[float, float]] = None
        if repainting_starts is not None and repainting_ends is not None:
            s_val = repainting_starts[b_idx] if b_idx < len(repainting_starts) else repainting_starts[0]
            e_val = repainting_ends[b_idx] if b_idx < len(repainting_ends) else repainting_ends[0]
            s_sec = max(0.0, float(s_val or 0.0))
            e_sec = float(total_frames / sample_rate) if (e_val is None or float(e_val) < 0) else float(e_val)
            if e_sec > s_sec:
                region = (s_sec, e_sec)

        gen_rms = _measure_tensor_rms_gpu(gen_b, sample_rate, region)
        if gen_rms <= 0.003:
            continue
        ref_rms = _measure_tensor_rms_gpu(ref_b, sample_rate, region)
        if ref_rms <= 0.003 and region is not None:
            ref_rms = _measure_tensor_rms_gpu(ref_b, sample_rate, None)
        if ref_rms <= 0.003:
            continue

        matched_any = True
        raw_gain = (ref_rms * target_ratio) / gen_rms
        gain = max(min_gain, min(max_gain, raw_gain))
        if abs(gain - 1.0) < 0.03:
            continue

        if region is not None:
            start_frame = max(0, min(total_frames, int(math.floor(max(0.0, region[0]) * sample_rate))))
            end_frame = max(start_frame, min(total_frames, int(math.ceil(max(0.0, region[1]) * sample_rate))))
            span = end_frame - start_frame
            if span <= 0:
                continue
            ramp_frames = (
                min(int(round(ramp_sec * sample_rate)), span // 4)
                if (sample_rate >= 1000 and ramp_sec > 0)
                else 0
            )
            left_ramp = ramp_frames if start_frame > 0 else 0
            right_ramp = ramp_frames if end_frame < total_frames else 0

            eff_gain = torch.full((1, span), gain, device=device, dtype=torch.float32)
            if left_ramp > 0:
                idx = torch.arange(1, left_ramp + 1, device=device, dtype=torch.float32)
                alpha = 0.5 * (1.0 - torch.cos(math.pi * idx / (left_ramp + 1)))
                eff_gain[:, :left_ramp] = 1.0 + (gain - 1.0) * alpha
            if right_ramp > 0:
                idx = torch.arange(1, right_ramp + 1, device=device, dtype=torch.float32)
                alpha = 0.5 * (1.0 - torch.cos(math.pi * idx / (right_ramp + 1))).flip(0)
                eff_gain[:, -right_ramp:] = 1.0 + (gain - 1.0) * alpha

            scaled = gen_b[:, start_frame:end_frame] * eff_gain
            abs_val = scaled.abs()
            shaped = torch.sign(scaled) * (knee + headroom * torch.tanh((abs_val - knee) / headroom))
            limited = torch.where(abs_val > knee, shaped, scaled).clamp(-1.0, 1.0)
            out_wavs[b_idx, :, start_frame:end_frame] = limited.to(orig_dtype)
        else:
            scaled = gen_b * gain
            abs_val = scaled.abs()
            shaped = torch.sign(scaled) * (knee + headroom * torch.tanh((abs_val - knee) / headroom))
            limited = torch.where(abs_val > knee, shaped, scaled).clamp(-1.0, 1.0)
            out_wavs[b_idx] = limited.to(orig_dtype)

    return out_wavs, matched_any


def _resolve_repaint_config(
    mode: str = "balanced",
    strength: Optional[float] = 0.5,
    explicit_wav_crossfade_sec: Optional[float] = 0.0,
    explicit_latent_crossfade_frames: Optional[int] = None,
) -> tuple:
    """Convert repaint mode and strength into concrete numeric parameters.

    Higher *strength* means more aggressive repainting (less source preservation).
    Honors positive caller-supplied ``explicit_wav_crossfade_sec`` clamped to a
    click-safe [0.015s, 0.50s] range so waveform splices never hard-cut at 0.0s.

    Returns:
        Tuple of ``(injection_ratio, crossfade_frames, wav_crossfade_sec)``.
    """
    strength = 0.5 if strength is None else max(0.0, min(1.0, float(strength)))
    has_explicit_wav = explicit_wav_crossfade_sec is not None and float(explicit_wav_crossfade_sec) > 0.0
    clamped_explicit_wav = max(0.015, min(0.50, float(explicit_wav_crossfade_sec))) if has_explicit_wav else 0.0
    if mode == "aggressive":
        cf_frames = int(explicit_latent_crossfade_frames) if explicit_latent_crossfade_frames is not None else 0
        wav_cf = clamped_explicit_wav if has_explicit_wav else 0.025
        return 0.0, max(0, cf_frames), wav_cf
    if mode == "conservative":
        cf_frames = int(explicit_latent_crossfade_frames) if explicit_latent_crossfade_frames is not None else 25
        wav_cf = clamped_explicit_wav if has_explicit_wav else 0.05
        return 1.0, max(0, cf_frames), wav_cf
    inv = 1.0 - strength
    default_cf = round(25 * inv)
    cf_frames = int(explicit_latent_crossfade_frames) if explicit_latent_crossfade_frames is not None else default_cf
    wav_cf = clamped_explicit_wav if has_explicit_wav else max(0.015, 0.05 * inv)
    return inv, max(0, cf_frames), wav_cf


def _apply_bit_exact_repaint_splice(
    pred_wavs: torch.Tensor,
    src_wavs: torch.Tensor,
    repainting_starts: list[Any],
    repainting_ends: list[Any],
    *,
    sample_rate: int = 48000,
    crossfade_duration: float = 0.025,
) -> torch.Tensor:
    """Bit-exact untouched-region PCM splice with interior raised-cosine crossfades.

    Guarantees that samples strictly outside ``[start_idx, end_idx)`` are copied
    bit-for-bit from ``src_wavs`` (exact 0.0 diff / -inf dBFS) with raised-cosine
    crossfades confined strictly inside ``[start_idx, start_idx + cf)`` and
    ``[end_idx - cf, end_idx)`` so neither watermarking nor repainting contaminates
    untouched audio.
    """
    if pred_wavs.dim() != 3:
        return pred_wavs
    batch_size, channels, pred_len = pred_wavs.shape
    src_tensor = src_wavs.to(device=pred_wavs.device, dtype=pred_wavs.dtype)
    if src_tensor.dim() == 2:
        src_tensor = src_tensor.unsqueeze(0)
    src_len = int(src_tensor.shape[-1])
    cf_target = max(0, int(round(max(0.0, float(crossfade_duration)) * sample_rate)))

    out_items: list[torch.Tensor] = []
    max_out_len = 0
    for b_idx in range(batch_size):
        src_b = src_tensor[b_idx if b_idx < src_tensor.shape[0] else 0]
        if src_b.shape[0] != channels:
            src_b = src_b[:channels] if src_b.shape[0] > channels else src_b.repeat((channels + src_b.shape[0] - 1) // src_b.shape[0], 1)[:channels]
        pred_b = pred_wavs[b_idx]

        s_raw = repainting_starts[b_idx] if b_idx < len(repainting_starts) else 0.0
        e_raw = repainting_ends[b_idx] if b_idx < len(repainting_ends) else -1.0
        s_sec = max(0.0, float(s_raw if s_raw is not None else 0.0))
        e_sec = float(e_raw if e_raw is not None else -1.0)

        start_idx = max(0, min(src_len, int(round(s_sec * sample_rate))))
        if e_sec < 0.0:
            end_idx = max(start_idx, pred_len)
        else:
            end_idx = max(start_idx, int(round(e_sec * sample_rate)))

        is_extend = end_idx > src_len
        out_len = max(src_len, min(pred_len, end_idx)) if is_extend else src_len
        out_b = torch.zeros((channels, out_len), device=pred_wavs.device, dtype=pred_wavs.dtype)

        # 1. Bit-exact copy of untouched prefix [0..start_idx)
        if start_idx > 0:
            out_b[:, :start_idx] = src_b[:, :start_idx]

        # 2. Bit-exact copy of untouched suffix [end_idx..src_len)
        if not is_extend and end_idx < src_len:
            out_b[:, end_idx:src_len] = src_b[:, end_idx:src_len]

        # 3. Copy edited/extended interior [start_idx..splice_end)
        splice_end = min(out_len, pred_len, end_idx)
        region_len = max(0, splice_end - start_idx)
        if region_len > 0:
            out_b[:, start_idx:splice_end] = pred_b[:, start_idx:splice_end]

            # Interior raised-cosine leading crossfade strictly inside [start_idx, start_idx + left_cf)
            if start_idx > 0 and cf_target > 0 and start_idx < src_len:
                left_cf = min(cf_target, region_len // 2, src_len - start_idx)
                if left_cf > 0:
                    t = (torch.arange(left_cf, device=pred_wavs.device, dtype=pred_wavs.dtype) + 0.5) / float(left_cf)
                    fade_in = 0.5 * (1.0 - torch.cos(t * 3.141592653589793))
                    out_b[:, start_idx : start_idx + left_cf] = (
                        src_b[:, start_idx : start_idx + left_cf] * (1.0 - fade_in)
                        + pred_b[:, start_idx : start_idx + left_cf] * fade_in
                    )

            # Interior raised-cosine trailing crossfade strictly inside [splice_end - right_cf, splice_end)
            if not is_extend and splice_end < src_len and cf_target > 0:
                right_cf = min(cf_target, region_len // 2, splice_end - start_idx)
                if right_cf > 0:
                    t = (torch.arange(right_cf, device=pred_wavs.device, dtype=pred_wavs.dtype) + 0.5) / float(right_cf)
                    fade_out = 0.5 * (1.0 + torch.cos(t * 3.141592653589793))
                    tail_start = splice_end - right_cf
                    out_b[:, tail_start:splice_end] = (
                        pred_b[:, tail_start:splice_end] * fade_out
                        + src_b[:, tail_start:splice_end] * (1.0 - fade_out)
                    )

        out_items.append(out_b)
        max_out_len = max(max_out_len, out_len)

    if all(item.shape[-1] == max_out_len for item in out_items):
        return torch.stack(out_items, dim=0)
    padded = [
        torch.nn.functional.pad(item, (0, max_out_len - item.shape[-1])) if item.shape[-1] < max_out_len else item
        for item in out_items
    ]
    return torch.stack(padded, dim=0)


class GenerateMusicMixin:
    """Coordinate request prep, service execution, decode, and payload assembly.

    The host class is expected to implement helper methods invoked by this
    orchestration flow.
    """

    def _verify_decoder_device_dtype(self) -> None:
        """Ensure all decoder parameters are on ``self.device`` and ``self.dtype``.

        CPU-offload round-trips can leave PEFT/LoRA adapter weights on the
        wrong device or in the wrong dtype, which silently produces NaN/Inf
        during the diffusion forward pass.  This method detects and fixes
        such mismatches before generation begins.
        """
        decoder = getattr(self.model, "decoder", None)
        if decoder is None:
            return

        wrong_device = []
        wrong_dtype = []
        for name, param in decoder.named_parameters():
            if not self._is_on_target_device(param, self.device):
                wrong_device.append(name)
            if param.is_floating_point() and param.dtype != self.dtype:
                wrong_dtype.append(name)

        if wrong_device or wrong_dtype:
            if wrong_device:
                logger.warning(
                    f"[generate_music] LoRA sanity check: {len(wrong_device)} decoder "
                    f"parameters on wrong device (expected {self.device}), fixing: "
                    f"{wrong_device[:5]}{'...' if len(wrong_device) > 5 else ''}"
                )
            if wrong_dtype:
                logger.warning(
                    f"[generate_music] LoRA sanity check: {len(wrong_dtype)} decoder "
                    f"parameters have wrong dtype (expected {self.dtype}), fixing: "
                    f"{wrong_dtype[:5]}{'...' if len(wrong_dtype) > 5 else ''}"
                )
            decoder.to(device=self.device, dtype=self.dtype)

        # Final verification — use recursive move if simple .to() wasn't enough
        still_wrong = [
            name for name, p in decoder.named_parameters()
            if not self._is_on_target_device(p, self.device)
        ]
        if still_wrong:
            logger.warning(
                f"[generate_music] {len(still_wrong)} params still on wrong device "
                f"after decoder.to(), using recursive move"
            )
            self._recursive_to_device(decoder, self.device, self.dtype)

    def _vram_preflight_check(
        self,
        actual_batch_size: int,
        audio_duration: Optional[float],
        guidance_scale: float,
    ) -> Optional[Dict[str, Any]]:
        """Check free VRAM headroom before attempting service_generate.

        Model weights are already resident in GPU memory at this point.  We
        only need to verify there is enough room for the diffusion-pass
        activations (intermediate attention maps, FFN buffers, noise tensors)
        plus a project-standard safety margin.

        Args:
            actual_batch_size: Number of samples being generated.
            audio_duration: Requested audio length in seconds, or None for default.
            guidance_scale: CFG guidance value; values > 1.0 indicate CFG is active
                and the DiT runs two forward passes per step (doubling activation memory).

        Returns:
            An error payload dict when VRAM is insufficient, or None when the
            check passes or no CUDA device is present (CPU/MPS/XPU fall through).
        """
        if not torch.cuda.is_available():
            return None

        if getattr(self, "offload_to_cpu", False):
            logger.debug(
                "[generate_music] VRAM pre-flight: skipping check "
                "(offload_to_cpu=True, models loaded one-at-a-time)"
            )
            return None

        duration_s = audio_duration or 60.0
        # Determine actual model size (XL vs standard) and CFG mode.
        config_path = ""
        if getattr(self, "last_init_params", None):
            config_path = self.last_init_params.get("config_path", "")
        dit_type = get_dit_type_from_path(config_path)
        is_xl = dit_type.startswith("xl_")
        # CFG doubles forward-pass memory: two DiT evaluations per step.
        if guidance_scale > 1.0:
            dit_key = "xl_base" if is_xl else "base"
        else:
            dit_key = "xl_turbo" if is_xl else "turbo"
        per_batch_gb = DIT_INFERENCE_VRAM_PER_BATCH.get(dit_key, 0.6)
        # Longer audio = more latent frames (5 Hz rate) = more memory.
        duration_factor = max(1.0, duration_s / 60.0)
        needed_gb = per_batch_gb * actual_batch_size * duration_factor + VRAM_SAFETY_MARGIN_GB

        free_gb = get_effective_free_vram_gb()
        logger.info(
            "[generate_music] VRAM pre-flight: {:.2f} GB free, ~{:.2f} GB needed "
            "(batch={}, duration={:.0f}s, mode={}).",
            free_gb, needed_gb, actual_batch_size, duration_s, dit_key,
        )

        if free_gb >= needed_gb:
            return None

        msg = (
            f"Insufficient free VRAM: need ~{needed_gb:.1f} GB, "
            f"only {free_gb:.1f} GB available. "
            f"Reduce batch size (currently {actual_batch_size}) "
            f"or audio duration (currently {duration_s:.0f}s)."
        )
        logger.warning("[generate_music] VRAM pre-flight failed: {}", msg)
        return {
            "audios": [],
            "status_message": f"Error: {msg}",
            "extra_outputs": {},
            "success": False,
            "error": msg,
        }

    def _resolve_dcw_enabled(self, dcw_enabled: Optional[bool]) -> bool:
        """Resolve an explicit or model-aware DCW setting.

        Args:
            dcw_enabled: Explicit caller choice, or ``None`` for the model
                family default.

        Returns:
            The explicit choice, or the loaded configuration's Turbo setting.
        """
        if dcw_enabled is not None:
            return bool(dcw_enabled)
        return bool(self.is_turbo_model())

    def _decode_generate_music_pred_latents(
        self,
        pred_latents: torch.Tensor,
        progress: Any,
        use_tiled_decode: bool,
        time_costs: Dict[str, Any],
        enable_watermark_pipeline: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
        """Fast GPU-resident VAE decode with optional chunk-overlapped AudioSeal pipelining."""
        if progress:
            progress(0.8, desc="Decoding audio...")
        logger.info("[generate_music] Decoding latents with VAE...")
        start_time = time.time()
        offload = bool(getattr(self, "offload_to_cpu", False))
        wm_pipelined = False
        with torch.inference_mode():
            with self._load_model_context("vae"):
                pred_latents_for_decode = pred_latents.transpose(1, 2).contiguous().to(self.vae.dtype)
                del pred_latents
                if offload:
                    self._empty_cache()

                using_mlx_vae = getattr(self, "use_mlx_vae", False) and getattr(self, "mlx_vae", None) is not None
                vae_cpu = False
                vae_device = None
                if not using_mlx_vae:
                    vae_cpu = os.environ.get("ACESTEP_VAE_ON_CPU", "0").lower() in ("1", "true", "yes")
                    if vae_cpu:
                        vae_device = next(self.vae.parameters()).device
                        self.vae = self.vae.cpu()
                        pred_latents_for_decode = pred_latents_for_decode.cpu()
                        self._empty_cache()
                try:
                    if use_tiled_decode:
                        wm_ctx_fn = None
                        if enable_watermark_pipeline and not offload and not using_mlx_vae and not vae_cpu and torch.cuda.is_available():
                            try:
                                from acestep.api.http.watermark import (
                                    chunk_watermark_pipeline_context,
                                    is_watermark_enabled,
                                )

                                if is_watermark_enabled():
                                    wm_ctx_fn = chunk_watermark_pipeline_context
                            except ImportError:
                                wm_ctx_fn = None
                        if wm_ctx_fn is not None:
                            with wm_ctx_fn(sample_rate=self.sample_rate) as wm_pipe:
                                pred_wavs = self.tiled_decode(pred_latents_for_decode, offload_wav_to_cpu=False)
                            wm_pipelined = bool(wm_pipe.applied)
                        else:
                            pred_wavs = self.tiled_decode(pred_latents_for_decode, offload_wav_to_cpu=False)
                    elif using_mlx_vae:
                        try:
                            pred_wavs = self._mlx_vae_decode(pred_latents_for_decode)
                        except Exception as exc:
                            logger.warning(
                                f"[generate_music] MLX direct decode failed ({exc}), falling back to PyTorch"
                            )
                            decoder_output = self.vae.decode(pred_latents_for_decode)
                            pred_wavs = decoder_output.sample
                            del decoder_output
                    else:
                        decoder_output = self.vae.decode(pred_latents_for_decode)
                        pred_wavs = decoder_output.sample
                        del decoder_output
                finally:
                    if vae_cpu and vae_device is not None:
                        self.vae = self.vae.to(vae_device)
                    if offload:
                        self._empty_cache()
                del pred_latents_for_decode
                # Sync-free peak normalization: dividing by clamp(min=1.0) is bit-exact
                # identity when peak <= 1.0 and avoids a GPU->CPU bool sync.
                peak = pred_wavs.abs().amax(dim=[1, 2], keepdim=True)
                pred_wavs = pred_wavs / peak.clamp(min=1.0)
                if wm_pipelined:
                    pred_wavs = pred_wavs.clamp(-1.0, 1.0)
                if pred_wavs.dtype != torch.float32:
                    pred_wavs = pred_wavs.float()
        if offload:
            gc.collect()
            self._empty_cache()
        end_time = time.time()
        time_costs["vae_decode_time_cost"] = end_time - start_time
        if wm_pipelined:
            time_costs["watermark_pipelined"] = True
            time_costs["watermark_time_cost"] = 0.0
        time_costs["total_time_cost"] = time_costs["total_time_cost"] + time_costs["vae_decode_time_cost"]
        time_costs["offload_time_cost"] = self.current_offload_cost
        return pred_wavs, None, time_costs

    def generate_music(
        self,
        captions: str,
        global_caption: str = "",
        lyrics: str = "",
        bpm: Optional[int] = None,
        key_scale: str = "",
        time_signature: str = "",
        vocal_language: str = "en",
        inference_steps: int = 8,
        guidance_scale: float = 7.0,
        use_random_seed: bool = True,
        seed: Optional[Union[str, float, int]] = -1,
        reference_audio=None,
        audio_duration: Optional[float] = None,
        batch_size: Optional[int] = None,
        src_audio=None,
        audio_code_string: Union[str, List[str]] = "",
        repainting_start: float = 0.0,
        repainting_end: Optional[float] = None,
        instruction: str = DEFAULT_DIT_INSTRUCTION,
        audio_cover_strength: float = 1.0,
        cover_noise_strength: float = 0.0,
        task_type: str = "text2music",
        use_adg: bool = False,
        cfg_interval_start: float = 0.0,
        cfg_interval_end: float = 1.0,
        shift: float = 1.0,
        infer_method: str = "ode",
        sampler_mode: str = "euler",
        velocity_norm_threshold: float = 0.0,
        velocity_ema_factor: float = 0.0,
        dcw_enabled: Optional[bool] = None,
        dcw_mode: str = "double",
        dcw_scaler: float = 0.05,
        dcw_high_scaler: float = 0.02,
        dcw_wavelet: str = "haar",
        use_tiled_decode: bool = True,
        timesteps: Optional[List[float]] = None,
        latent_shift: float = 0.0,
        latent_rescale: float = 1.0,
        chunk_mask_mode: str = "auto",
        repaint_latent_crossfade_frames: Optional[int] = None,
        repaint_wav_crossfade_sec: float = 0.0,
        repaint_mode: str = "balanced",
        repaint_strength: float = 0.5,
        source_repaint_latents: Optional[torch.Tensor] = None,
        retake_seed: Optional[Union[str, float, int]] = None,
        retake_variance: float = 0.0,
        flow_edit_morph: bool = False,
        flow_edit_source_caption: str = "",
        flow_edit_source_lyrics: str = "",
        flow_edit_n_min: float = 0.0,
        flow_edit_n_max: float = 1.0,
        flow_edit_n_avg: int = 1,
        sections: Optional[List[Dict[str, Any]]] = None,
        midi_events: Optional[List[Dict[str, Any]]] = None,
        lego_context_track_ids: Optional[List[str]] = None,
        music_layout: Optional[Dict[str, Any]] = None,
        progress=None,
    ) -> Dict[str, Any]:
        """Generate audio from text/reference inputs and return response payload.

        Args:
            captions: Text prompt describing requested music.
            lyrics: Lyric text used for conditioning.
            reference_audio: Optional reference-audio payload.
            src_audio: Optional source audio for repaint/cover.
            inference_steps: Diffusion step count.
            guidance_scale: CFG guidance value.
            seed: Optional explicit seed from caller/UI.
            infer_method: Diffusion method name.
            dcw_enabled: Enable Differential Correction in Wavelet domain.
                ``None`` selects the default for the loaded model family.
            dcw_mode: DCW mode — ``"low"`` / ``"high"`` / ``"double"`` / ``"pix"``.
            dcw_scaler: Low-band (or single-band) correction strength; modulated
                by ``t_curr`` inside the sampler, so the effective strength decays
                from ``dcw_scaler`` at ``t=1`` to 0 at ``t=0``.
            dcw_high_scaler: High-band strength — only used in ``"double"`` mode.
            dcw_wavelet: PyWavelets basis, e.g. ``"haar"`` / ``"db4"`` / ``"sym8"``.
                On the MLX path only ``"haar"`` is implemented natively; other
                bases warn once and fall back to Haar.
            timesteps: Optional custom timestep schedule.
            use_tiled_decode: Whether tiled VAE decode is used.
            latent_shift: Additive latent post-processing value.
            latent_rescale: Multiplicative latent post-processing value.
            source_repaint_latents: Optional cached source latents used for
                generated-source repaint instead of repaint-time VAE encoding.
            progress: Optional callback taking ``(ratio, desc=...)``.

        Returns:
            Dict[str, Any]: Standard payload with generated audio tensors, status,
            intermediate outputs, success flag, and optional error text.

        Raises:
            No exceptions are re-raised. Runtime failures are converted into the
            returned error payload.
        """
        progress = self._resolve_generate_music_progress(progress)
        _extras_var = globals().get("_ACTIVE_GENERATION_EXTRAS")
        extras = _extras_var.get() if _extras_var is not None else None
        if extras is not None:
            if source_repaint_latents is None:
                source_repaint_latents = getattr(extras, "source_repaint_latents", None)
            if retake_seed is None:
                retake_seed = getattr(extras, "retake_seed", None)
            if not retake_variance:
                retake_variance = float(getattr(extras, "retake_variance", 0.0) or 0.0)
            if not flow_edit_morph:
                flow_edit_morph = bool(getattr(extras, "flow_edit_morph", False))
            if not flow_edit_source_caption:
                flow_edit_source_caption = getattr(extras, "flow_edit_source_caption", "") or ""
            if not flow_edit_source_lyrics:
                flow_edit_source_lyrics = getattr(extras, "flow_edit_source_lyrics", "") or ""
            if flow_edit_n_min == 0.0:
                flow_edit_n_min = float(getattr(extras, "flow_edit_n_min", 0.0) or 0.0)
            if flow_edit_n_max == 1.0:
                ext_n_max = getattr(extras, "flow_edit_n_max", 1.0)
                if ext_n_max is not None:
                    flow_edit_n_max = float(ext_n_max)
            if flow_edit_n_avg == 1:
                flow_edit_n_avg = int(getattr(extras, "flow_edit_n_avg", 1) or 1)
            if not audio_code_string:
                ext_codes = getattr(extras, "audio_code_string", "") or ""
                if ext_codes:
                    audio_code_string = ext_codes
            if sections is None:
                sections = getattr(extras, "sections", None)
            if midi_events is None:
                midi_events = getattr(extras, "midi_events", None)
            if lego_context_track_ids is None:
                lego_context_track_ids = getattr(extras, "lego_context_track_ids", None)
            if music_layout is None:
                music_layout = getattr(extras, "music_layout", None)
        if music_layout is None and (sections or midi_events or lego_context_track_ids):
            from acestep.api.job_generation_setup import (
                apply_layout_tokens_to_lyrics,
                build_music_layout_plan,
            )

            music_layout = build_music_layout_plan(
                list(sections) if sections else None,
                midi_events=list(midi_events) if midi_events else None,
                lego_context_track_ids=list(lego_context_track_ids) if lego_context_track_ids else None,
                audio_code_string=audio_code_string if isinstance(audio_code_string, str) else "",
                bpm=bpm,
                key_scale=str(key_scale or ""),
            )
            lyrics = apply_layout_tokens_to_lyrics(lyrics, music_layout)
        elif music_layout is not None:
            from acestep.api.job_generation_setup import apply_layout_tokens_to_lyrics

            lyrics = apply_layout_tokens_to_lyrics(lyrics, music_layout)
        if self.model is None or self.vae is None or self.text_tokenizer is None or self.text_encoder is None:
            readiness_error = self._validate_generate_music_readiness()
            return readiness_error

        task_type, instruction = self._resolve_generate_music_task(
            task_type=task_type,
            audio_code_string=audio_code_string,
            instruction=instruction,
        )

        # Preserve explicit reference conditioning strength for text2music;
        # neutralize stale cover state when no reference audio was supplied.
        audio_cover_strength, cover_noise_strength = self._neutralize_cover_only_params(
            task_type=task_type,
            audio_cover_strength=audio_cover_strength,
            cover_noise_strength=cover_noise_strength,
            reference_audio=reference_audio,
        )
        if (
            cover_noise_strength > 0.0
            and getattr(getattr(self, "model", None), "config", None) is not None
            and int(getattr(self.model.config, "hidden_size", 0) or 0) >= 2048
        ):
            logger.info(
                "[generate_music] XL model detected: clamping cover_noise_strength {:.2f} -> 0.0 "
                "to prevent out-of-distribution renoise energy collapse (issue #1329).",
                cover_noise_strength,
            )
            cover_noise_strength = 0.0

        # Turbo models bake guidance into the distillation process and do not
        # use CFG.  Forcing guidance_scale to 1.0 avoids double-application of
        # guidance that produces noise or NaN/Inf on float16 (see issue #927).
        if self.is_turbo_model() and guidance_scale != 1.0:
            logger.info(
                "[generate_music] Turbo model detected: overriding "
                "guidance_scale {:.1f} -> 1.0 (turbo does not use CFG).",
                guidance_scale,
            )
            guidance_scale = 1.0
        elif not self.is_turbo_model() and guidance_scale > 1.0 and cfg_interval_start <= 0.0 and cfg_interval_end >= 1.0:
            _os = __import__("os")
            cfg_interval_start = float(_os.environ.get("ACESTEP_CFG_INTERVAL_START", "0.0"))
            cfg_interval_end = float(_os.environ.get("ACESTEP_CFG_INTERVAL_END", "1.0"))
        if float(shift or 1.0) >= 2.5 and cfg_interval_end < 1.0:
            cfg_interval_end = 1.0
        dcw_enabled = self._resolve_dcw_enabled(dcw_enabled)

        # When LoRA is active, verify all decoder parameters are on the
        # expected device and dtype.  CPU-offload round-trips can leave PEFT
        # adapter weights on the wrong device, causing NaN in the diffusion
        # forward pass.  The check is cheap and prevents a hard-to-debug
        # generation failure.
        if getattr(self, "lora_loaded", False) and getattr(self, "use_lora", False):
            self._verify_decoder_device_dtype()

        logger.info("[generate_music] Starting generation...")
        if progress:
            progress(0.51, desc="Preparing inputs...")
        logger.info("[generate_music] Preparing inputs...")

        runtime = self._prepare_generate_music_runtime(
            batch_size=batch_size,
            audio_duration=audio_duration,
            repainting_end=repainting_end,
            seed=seed,
            use_random_seed=use_random_seed,
            retake_seed=retake_seed,
            retake_variance=retake_variance,
        )
        actual_batch_size = runtime["actual_batch_size"]
        actual_seed_list = runtime["actual_seed_list"]
        seed_value_for_ui = runtime["seed_value_for_ui"]
        actual_retake_seed_list = runtime["actual_retake_seed_list"]
        retake_seed_value_for_ui = runtime["retake_seed_value_for_ui"]
        audio_duration = runtime["audio_duration"]
        repainting_end = runtime["repainting_end"]

        def _check_cancel_local() -> None:
            try:
                from acestep.api.http.cancel import check_active_job_cancelled
            except ImportError:
                return
            check_active_job_cancelled()

        def _clear_exact_pcm16_local() -> None:
            try:
                from acestep.audio_utils import clear_exact_pcm16_save
            except ImportError:
                return
            clear_exact_pcm16_save()

        try:
            _clear_exact_pcm16_local()
            _check_cancel_local()
            refer_audios, processed_src_audio, audio_error = self._prepare_reference_and_source_audio(
                reference_audio=reference_audio,
                src_audio=src_audio,
                audio_code_string=audio_code_string,
                actual_batch_size=actual_batch_size,
                task_type=task_type,
                flow_edit_morph=flow_edit_morph,
            )
            if audio_error is not None:
                return audio_error

            # Cover/repaint/lego/extract/complete + text2music+morph: lock duration to source audio.
            _windowed_full_src: Optional[torch.Tensor] = None
            _win_start_idx: int = 0
            _win_end_idx: int = 0
            if processed_src_audio is not None and (
                task_type in ("cover", "cover-nofsq", "repaint", "lego", "extract", "complete")
                or (task_type == "text2music" and flow_edit_morph)
            ):
                full_src_samples = int(processed_src_audio.shape[-1])
                full_src_duration = full_src_samples / self.sample_rate
                if task_type == "complete":
                    audio_duration = max(float(audio_duration or 0.0), full_src_duration)
                else:
                    audio_duration = full_src_duration
                # Feed the full song as locked read-only context up to 240s so
                # the 4B XL DiT preserves full musical/vocal continuity and 1:1
                # alignment with the user's edited lyrics. Only window songs
                # exceeding 240s, keeping >= 45s context on each side.
                if (
                    task_type in ("repaint", "lego")
                    and full_src_duration > 240.0
                    and repainting_start is not None
                    and repainting_end is not None
                ):
                    req_start = float(repainting_start)
                    req_end = float(repainting_end)
                    if 0.0 <= req_start < req_end <= full_src_duration + 0.05:
                        pad_sec = max(45.0, float(os.environ.get("ACESTEP_REPAINT_CONTEXT_PAD_SEC", "45.0")))
                        frame_samples = max(1, int(self.sample_rate // 25))
                        win_start_sec = max(0.0, req_start - pad_sec)
                        win_end_sec = min(full_src_duration, req_end + pad_sec)
                        if (win_end_sec - win_start_sec) > 240.0:
                            center = 0.5 * (req_start + req_end)
                            win_start_sec = max(0.0, min(req_start, center - 120.0))
                            win_end_sec = min(full_src_duration, win_start_sec + 240.0)
                        win_start_samples = (int(win_start_sec * self.sample_rate) // frame_samples) * frame_samples
                        win_end_samples = min(
                            full_src_samples,
                            ((int(win_end_sec * self.sample_rate) + frame_samples - 1) // frame_samples) * frame_samples,
                        )
                        if (win_end_samples - win_start_samples) < (full_src_samples - int(4.0 * self.sample_rate)):
                            _windowed_full_src = processed_src_audio
                            _win_start_idx = win_start_samples
                            _win_end_idx = win_end_samples
                            win_start_sec = _win_start_idx / self.sample_rate
                            processed_src_audio = _windowed_full_src[..., _win_start_idx:_win_end_idx]
                            audio_duration = (_win_end_idx - _win_start_idx) / self.sample_rate
                            repainting_start = max(0.0, req_start - win_start_sec)
                            repainting_end = min(audio_duration, req_end - win_start_sec)
                            logger.info(
                                "[generate_music] Long-track (>240s) context-windowed {} edit: {:.2f}s -> [{:.2f}s, {:.2f}s] ({:.2f}s window, local [{:.2f}s, {:.2f}s])",
                                task_type,
                                full_src_duration,
                                win_start_sec,
                                _win_end_idx / self.sample_rate,
                                audio_duration,
                                repainting_start,
                                repainting_end,
                            )

            # DirectAudioEdit + FlowEdit prediction contrast Δv = v_target - v_source:
            # supported across text2music, cover, cover-nofsq, and bar-localized repaint.
            if flow_edit_morph and task_type not in ("text2music", "cover", "cover-nofsq", "repaint"):
                logger.warning(
                    "[generate_music] flow_edit_morph=True but task_type={!r}; "
                    "DirectAudioEdit contrast applies to text2music / cover / cover-nofsq / repaint, ignoring.",
                    task_type,
                )

            if (
                task_type in ("repaint", "lego")
                and repainting_end is not None
                and float(repainting_end) > float(repainting_start or 0.0)
            ):
                chunk_mask_mode = "explicit"

            service_inputs = self._prepare_generate_music_service_inputs(
                actual_batch_size=actual_batch_size,
                processed_src_audio=processed_src_audio,
                audio_duration=audio_duration,
                captions=captions,
                global_caption=global_caption,
                lyrics=lyrics,
                vocal_language=vocal_language,
                instruction=instruction,
                bpm=bpm,
                key_scale=key_scale,
                time_signature=time_signature,
                task_type=task_type,
                audio_code_string=audio_code_string,
                repainting_start=repainting_start,
                repainting_end=repainting_end,
                chunk_mask_mode=chunk_mask_mode,
            )
            if torch.cuda.is_available():
                skip_preflight = os.environ.get(
                    "ACESTEP_SKIP_VRAM_PREFLIGHT", "",
                ).lower() in ("1", "true", "yes")
                if skip_preflight:
                    logger.warning(
                        "[generate_music] VRAM pre-flight check skipped via "
                        "ACESTEP_SKIP_VRAM_PREFLIGHT=1. If generation OOMs, "
                        "unset this variable to re-enable the safety check."
                    )
                else:
                    vram_error = self._vram_preflight_check(
                        actual_batch_size=actual_batch_size,
                        audio_duration=audio_duration,
                        guidance_scale=guidance_scale,
                    )
                    if vram_error is not None:
                        gc.collect()
                        torch.cuda.empty_cache()
                        vram_error = self._vram_preflight_check(
                            actual_batch_size=actual_batch_size,
                            audio_duration=audio_duration,
                            guidance_scale=guidance_scale,
                        )
                        if vram_error is not None:
                            return vram_error

            if task_type == "repaint":
                injection_ratio, resolved_cf_frames, resolved_wav_cf = (
                    _resolve_repaint_config(
                        repaint_mode,
                        repaint_strength,
                        explicit_wav_crossfade_sec=repaint_wav_crossfade_sec,
                        explicit_latent_crossfade_frames=repaint_latent_crossfade_frames,
                    )
                )
            else:
                injection_ratio, resolved_cf_frames, resolved_wav_cf = (
                    0.0, 0, 0.0
                )

            _check_cancel_local()
            service_run = self._run_generate_music_service_with_progress(
                progress=progress,
                actual_batch_size=actual_batch_size,
                audio_duration=audio_duration,
                inference_steps=inference_steps,
                timesteps=timesteps,
                service_inputs=service_inputs,
                refer_audios=refer_audios,
                guidance_scale=guidance_scale,
                actual_seed_list=actual_seed_list,
                audio_cover_strength=audio_cover_strength,
                cover_noise_strength=cover_noise_strength,
                use_adg=use_adg,
                cfg_interval_start=cfg_interval_start,
                cfg_interval_end=cfg_interval_end,
                shift=shift,
                infer_method=infer_method,
                sampler_mode=sampler_mode,
                velocity_norm_threshold=velocity_norm_threshold,
                velocity_ema_factor=velocity_ema_factor,
                dcw_enabled=dcw_enabled,
                dcw_mode=dcw_mode,
                dcw_scaler=dcw_scaler,
                dcw_high_scaler=dcw_high_scaler,
                dcw_wavelet=dcw_wavelet,
                repaint_crossfade_frames=resolved_cf_frames,
                repaint_injection_ratio=injection_ratio,
                source_repaint_latents=source_repaint_latents,
                task_type=task_type,
                actual_retake_seed_list=actual_retake_seed_list,
                retake_variance=retake_variance,
                flow_edit_morph=flow_edit_morph,
                flow_edit_source_caption=flow_edit_source_caption,
                flow_edit_source_lyrics=flow_edit_source_lyrics,
                flow_edit_n_min=flow_edit_n_min,
                flow_edit_n_max=flow_edit_n_max,
                flow_edit_n_avg=flow_edit_n_avg,
                sections=sections,
                midi_events=midi_events,
                lego_context_track_ids=lego_context_track_ids,
                music_layout=music_layout,
                bpm=bpm,
            )
            outputs = service_run["outputs"]
            infer_steps_for_progress = service_run["infer_steps_for_progress"]

            pred_latents, time_costs = self._prepare_generate_music_decode_state(
                outputs=outputs,
                infer_steps_for_progress=infer_steps_for_progress,
                actual_batch_size=actual_batch_size,
                audio_duration=audio_duration,
                latent_shift=latent_shift,
                latent_rescale=latent_rescale,
            )
            _check_cancel_local()
            decode_kwargs: Dict[str, Any] = {
                "pred_latents": pred_latents,
                "progress": progress,
                "use_tiled_decode": use_tiled_decode,
                "time_costs": time_costs,
            }
            if task_type == "text2music" and use_tiled_decode and torch.cuda.is_available():
                decode_kwargs["enable_watermark_pipeline"] = True
            pred_wavs, pred_latents_cpu, time_costs = self._decode_generate_music_pred_latents(
                **decode_kwargs,
            )
            watermarked_in_decode = bool(time_costs.get("watermark_pipelined", False))
            _check_cancel_local()
            repainting_start_batch = service_inputs.get("repainting_start_batch")
            repainting_end_batch = service_inputs.get("repainting_end_batch")
            do_wav_splice = (
                task_type == "repaint"
                and repainting_start_batch is not None
                and repainting_end_batch is not None
            )
            worker_loudness_matched = False
            worker_spliced = False
            watermarked_in_splice = False
            if do_wav_splice and service_inputs.get("target_wavs_tensor") is not None:
                pred_wavs, worker_loudness_matched = _match_loudness_gpu(
                    pred_wavs=pred_wavs,
                    src_wavs=service_inputs.get("target_wavs_tensor"),
                    sample_rate=self.sample_rate,
                    repainting_starts=repainting_start_batch,
                    repainting_ends=repainting_end_batch,
                )
                # Apply active watermark strictly BEFORE bit-exact splice so untouched
                # [0..start) and [end..duration) regions remain exact 0.0 diff (-inf dBFS).
                _check_cancel_local()
                from acestep.api.http.watermark import apply_active_watermark

                wm_start = time.time()
                pred_wavs = apply_active_watermark(pred_wavs, sample_rate=self.sample_rate)
                time_costs["watermark_time_cost"] = time.time() - wm_start
                time_costs["total_time_cost"] = time_costs.get("total_time_cost", 0.0) + time_costs["watermark_time_cost"]
                watermarked_in_splice = True
                pred_wavs = _apply_bit_exact_repaint_splice(
                    pred_wavs=pred_wavs,
                    src_wavs=service_inputs["target_wavs_tensor"],
                    repainting_starts=repainting_start_batch,
                    repainting_ends=repainting_end_batch,
                    sample_rate=self.sample_rate,
                    crossfade_duration=resolved_wav_cf,
                )
                worker_spliced = True
            elif task_type in ("cover", "cover-nofsq", "complete") and service_inputs.get("target_wavs_tensor") is not None:
                pred_wavs, worker_loudness_matched = _match_loudness_gpu(
                    pred_wavs=pred_wavs,
                    src_wavs=service_inputs.get("target_wavs_tensor"),
                    sample_rate=self.sample_rate,
                )
            elif (
                task_type in ("lego", "extract")
                and repainting_start_batch is not None
                and repainting_end_batch is not None
            ):
                total_samples = pred_wavs.shape[-1]
                fade_samples = max(1, int(0.015 * self.sample_rate))
                isolated = torch.zeros_like(pred_wavs)
                for b_idx in range(pred_wavs.shape[0]):
                    s_sec = repainting_start_batch[b_idx] if b_idx < len(repainting_start_batch) else 0.0
                    e_sec = repainting_end_batch[b_idx] if b_idx < len(repainting_end_batch) else None
                    s_idx = max(0, min(total_samples, int(round(float(s_sec or 0.0) * self.sample_rate))))
                    e_idx = total_samples if e_sec is None or float(e_sec) < 0 else max(s_idx, min(total_samples, int(round(float(e_sec) * self.sample_rate))))
                    if e_idx > s_idx:
                        seg = pred_wavs[b_idx, :, s_idx:e_idx].clone()
                        seg_len = e_idx - s_idx
                        f_len = min(fade_samples, seg_len // 4)
                        if f_len > 1:
                            t = torch.linspace(0.0, 1.0, f_len, device=seg.device, dtype=seg.dtype)
                            fade_in = 0.5 * (1.0 - torch.cos(t * 3.141592653589793))
                            fade_out = 0.5 * (1.0 + torch.cos(t * 3.141592653589793))
                            seg[:, :f_len] = seg[:, :f_len] * fade_in
                            seg[:, -f_len:] = seg[:, -f_len:] * fade_out
                        isolated[b_idx, :, s_idx:e_idx] = seg
                pred_wavs = isolated
            if _windowed_full_src is not None:
                full_samples = int(_windowed_full_src.shape[-1])
                win_len = min(int(pred_wavs.shape[-1]), max(0, full_samples - _win_start_idx))
                if task_type == "lego":
                    full_pred = torch.zeros(
                        (pred_wavs.shape[0], pred_wavs.shape[1], full_samples),
                        device=pred_wavs.device,
                        dtype=pred_wavs.dtype,
                    )
                else:
                    base_src = _windowed_full_src.to(device=pred_wavs.device, dtype=pred_wavs.dtype)
                    if base_src.dim() == 2:
                        base_src = base_src.unsqueeze(0)
                    full_pred = base_src.expand(pred_wavs.shape[0], -1, -1).clone()
                if win_len > 0:
                    full_pred[:, :, _win_start_idx : _win_start_idx + win_len] = pred_wavs[:, :, :win_len]
                pred_wavs = full_pred
                del _windowed_full_src
            if not watermarked_in_splice and not watermarked_in_decode:
                if task_type != "extract":
                    _check_cancel_local()
                    from acestep.api.http.watermark import apply_active_watermark

                    wm_start = time.time()
                    pred_wavs = apply_active_watermark(pred_wavs, sample_rate=self.sample_rate)
                    time_costs["watermark_time_cost"] = time.time() - wm_start
                    time_costs["total_time_cost"] = time_costs.get("total_time_cost", 0.0) + time_costs["watermark_time_cost"]
            # Clear GPU tensor references from the mutable outputs dict before
            # building payload so intermediate GPU tensors are not copied to CPU.
            _gpu_keys = (
                "src_latents", "target_latents_input", "chunk_masks",
                "latent_masks", "encoder_hidden_states",
                "encoder_attention_mask", "context_latents",
                "lyric_token_idss",
            )
            for _k in _gpu_keys:
                outputs.pop(_k, None)
            del pred_latents_cpu
            result = self._build_generate_music_success_payload(
                outputs=outputs,
                pred_wavs=pred_wavs,
                pred_latents_cpu=None,
                time_costs=time_costs,
                seed_value_for_ui=seed_value_for_ui,
                actual_batch_size=actual_batch_size,
                progress=progress,
                retake_seed_value_for_ui=retake_seed_value_for_ui,
                retake_variance=retake_variance,
            )
            if worker_loudness_matched:
                result.setdefault("extra_outputs", {})["worker_loudness_matched"] = True
            if worker_spliced:
                result.setdefault("extra_outputs", {})["worker_spliced"] = True
                try:
                    from acestep.audio_utils import arm_exact_pcm16_save, read_audio_info
                except ImportError as exc:
                    logger.debug(f"[generate_music] Exact PCM16 helper unavailable: {exc}")
                else:
                    candidate = src_audio[0] if isinstance(src_audio, (list, tuple)) and src_audio else src_audio
                    is_pcm16 = False
                    if isinstance(candidate, (str, os.PathLike)) and os.path.isfile(candidate):
                        try:
                            src_info = read_audio_info(candidate)
                            is_pcm16 = (
                                src_info.bits_per_sample == 16
                                and src_info.subtype == "PCM_16"
                                and src_info.samplerate == int(self.sample_rate)
                            )
                        except Exception as exc:
                            logger.debug(f"[generate_music] Could not inspect source WAV metadata: {exc}")
                    else:
                        target_wav = service_inputs.get("target_wavs_tensor")
                        if (
                            target_wav is not None
                            and isinstance(target_wav, torch.Tensor)
                            and getattr(target_wav, "dtype", None) == getattr(torch, "int16", None)
                        ):
                            is_pcm16 = True
                    if is_pcm16:
                        audios_out = result.get("audios") or []
                        for item in audios_out:
                            tensor_out = item.get("tensor") if isinstance(item, dict) else None
                            if tensor_out is not None:
                                try:
                                    setattr(tensor_out, "_rawchunks_exact_pcm16", True)
                                except AttributeError as exc:
                                    logger.debug(f"[generate_music] Could not tag spliced tensor for exact PCM16: {exc}")
                        arm_exact_pcm16_save(len(audios_out), self.sample_rate)
                        result.setdefault("extra_outputs", {})["worker_exact_pcm16"] = True
            del outputs, pred_wavs
            if getattr(self, "offload_to_cpu", False):
                gc.collect()
                self._empty_cache()
            return result
        except Exception as exc:
            if _is_job_cancelled_error(exc):
                logger.info("[generate_music] Generation cancelled mid-run; releasing intermediates")
                raise
            error_msg = f"Error: {exc!s}\n{traceback.format_exc()}"
            logger.exception("[generate_music] Generation failed")
            return {
                "audios": [],
                "status_message": error_msg,
                "extra_outputs": {},
                "success": False,
                "error": f"{exc!s}",
            }
