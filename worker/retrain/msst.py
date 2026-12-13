"""Gate 4 Clean-Room Frontier Band-Split RoFormer (BS-RoFormer) + Sony MIMO Separator Trainer.

Trains commercial-clean MIT Band-Split RoFormer (`BSRoFormerSeparator`) models on strictly
commercial-clean corpora (`SPDMX`, `GuitarSet`, `PaRIRset`, `OpenSLR-28`, staged dry studio
vocals from `VocalSet`/`JaCRC`/`Lem Singing`/`ccMixter` — ZERO MUSDB18/MedleyDB/MoisesDB):
  - 128M Flagship 6-stem (`dim=512, depth=12, heads=8, ff_mult=4, 62 psychoacoustic bands`),
    73.5M 5-piece drum kit (`dim=384, depth=12`), 58M dereverb/debleed (`dim=384, depth=10`)
  - Gated SwiGLU per-band complex ratio mask estimators & exact 8s train/infer RoPE chunks
  - Multi-resolution complex + log-magnitude STFT (256..4096) + clamped SI-SDR + MIMO 2-pass
    residual refinement + per-stem SPDMX `hf_cutoff_hz=8000` spectral loss masking
  - Online mixture-consistent stereo pan/width/EQ aug (`Σ stems == mix`), real dry studio vocal
    cross-mixing, PaRIRset/OpenSLR-28 stereo dereverb & acoustic bleed pair synthesizers
  - `Beyond SDR` (arXiv:2609.04224) drum p-centre transient loss & `Separate-and-Detect`
    (arXiv:2608.01093) ground-truth SPDMX MIDI onset & velocity head
  - EMA (`0.999`), linear warmup + cosine LR, BF16/TF32 + DDP (`torchrun`), held-out song-level
    cSDR/SI-SDR/p-centre/F1 validation, and fail-closed studio promotion gates
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from common import (
    DEFAULT_MAX_WALL_SEC,
    EXIT_CODE_RESUME,
    MilestoneSyncer,
    ModelEMA,
    SliceBudget,
    append_eval_history,
    build_warmup_cosine_scheduler,
    cleanup_ddp,
    configure_blackwell_runtime,
    ddp_barrier,
    ddp_restore_resume_checkpoint,
    ddp_save_checkpoint_atomic,
    init_ddp,
    load_checkpoint_safe,
    maybe_compile_model,
    publish_clean_artifact_bundle,
    read_audio,
    read_audio_crop,
    read_audio_info,
    resample_audio,
    resolve_gcs_bucket,
    resolve_num_workers,
    resolve_prepared_root,
    restore_resume_checkpoint,
    save_checkpoint_atomic,
    unwrap_model,
    validate_corpus_provenance,
)
from corpora import validate_manifest_for_target

MODE_STEMS: dict[str, tuple[str, ...]] = {
    "6stem": ("vocals", "drums", "bass", "guitar", "piano", "other"),
    "drum_kit": ("kick", "snare", "toms", "hihat", "cymbals"),
    "dereverb": ("dry",),
    "debleed": ("clean",),
}

MODE_MODEL_IDS: dict[str, tuple[str, str]] = {
    "6stem": ("msst-6stem-clean", "msst_6stem_clean.safetensors"),
    "drum_kit": ("msst-drumkit-5piece-clean", "msst_drumkit_5piece_clean.safetensors"),
    "dereverb": ("msst-dereverb-clean", "msst_dereverb_clean.safetensors"),
    "debleed": ("msst-debleed-clean", "msst_debleed_clean.safetensors"),
}

MODE_ARCH_DEFAULTS: dict[str, dict[str, int]] = {
    "6stem": {"dim": 512, "depth": 12, "heads": 8, "ff_mult": 4, "max_bands": 62},
    "drum_kit": {"dim": 384, "depth": 12, "heads": 8, "ff_mult": 4, "max_bands": 62},
    "dereverb": {"dim": 384, "depth": 10, "heads": 8, "ff_mult": 4, "max_bands": 62},
    "debleed": {"dim": 384, "depth": 10, "heads": 8, "ff_mult": 4, "max_bands": 62},
}

MODE_QUALITY_GATES: dict[str, dict[str, tuple[str, float]]] = {
    "6stem": {
        "vocals_sdr_db": ("ge", 11.5),
        "mean_sdr_db": ("ge", 9.0),
        "mimo_null_db": ("le", -24.0),
    },
    "drum_kit": {
        "mean_sdr_db": ("ge", 10.5),
        "pcentre_shift_ms": ("le", 2.0),
        "drum_onset_f1": ("ge", 0.92),
    },
    "dereverb": {
        "dry_sisdr_db": ("ge", 14.0),
        "sisdr_gain_db": ("ge", 10.0),
    },
    "debleed": {
        "clean_sdr_db": ("ge", 16.0),
        "sdr_gain_db": ("ge", 11.0),
    },
}

DRUM_MIDI_NOTES: dict[str, int] = {
    "kick": 36,
    "snare": 38,
    "toms": 45,
    "hihat": 42,
    "cymbals": 49,
}

DRUM_PIECE_INDEX: dict[str, int] = {name: i for i, name in enumerate(MODE_STEMS["drum_kit"])}


def build_psychoacoustic_band_widths(n_freqs: int, max_bands: int = 62) -> tuple[int, ...]:
    """Partition `n_freqs` STFT bins into EXACTLY `min(max_bands, n_freqs)` ERB-like subbands summing to `n_freqs`.

    Never loses low-frequency bands to rounding deduplication: every band gets >= 1 bin with fine
    1–2 bin resolution in sub-bass/vocal fundamentals (20 Hz–2 kHz) and broader high-frequency bands.
    """
    total = int(n_freqs)
    if total <= 0:
        raise ValueError(f"n_freqs must be positive, got {n_freqs}")
    n_bands = max(4, min(int(max_bands), total))
    remaining = total - n_bands
    if remaining == 0:
        return tuple([1] * n_bands)
    weights = np.array([((i + 0.5) / float(n_bands)) ** 2.15 for i in range(n_bands)], dtype=np.float64)
    weights = weights / float(weights.sum())
    exact = weights * float(remaining)
    extra = np.floor(exact).astype(np.int64)
    deficit = int(remaining - int(extra.sum()))
    if deficit > 0:
        frac_order = np.argsort(-(exact - extra))
        extra[frac_order[:deficit]] += 1
    widths = [int(1 + e) for e in extra.tolist()]
    assert len(widths) == n_bands and sum(widths) == total
    return tuple(widths)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


def _apply_rope_1d(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply exact 1D Rotary Position Embeddings on `[B, H, L, D]` queries and keys."""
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
        if head_dim > 2 * half:
            return torch.cat([y, x[..., 2 * half :]], dim=-1)
        return y

    return _rot(q), _rot(k)


class RoFormerBlock(nn.Module):
    """Pre-norm 1D Rotary Self-Attention + SwiGLU FFN block (FlashAttention-2 native via PyTorch SDPA)."""

    def __init__(self, dim: int, heads: int = 8, ff_mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        self.heads = int(heads)
        self.head_dim = dim // self.heads
        self.dropout = float(dropout)
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        hidden = dim * int(ff_mult)
        self.ff_in = nn.Linear(dim, hidden * 2, bias=False)
        self.ff_out = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(n, seq_len, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = _apply_rope_1d(qkv[0], qkv[1])
        attn = F.scaled_dot_product_attention(
            q,
            k,
            qkv[2],
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn = attn.transpose(1, 2).reshape(n, seq_len, dim)
        x = x + self.proj(attn)
        u, gate = self.ff_in(self.norm2(x)).chunk(2, dim=-1)
        return x + self.ff_out(u * F.silu(gate))


class AxialRoFormerLayer(nn.Module):
    """Dual-axis BS-RoFormer layer: time-axis rotary attention followed by frequency-band rotary attention."""

    def __init__(self, dim: int, heads: int = 8, ff_mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.time_block = RoFormerBlock(dim, heads=heads, ff_mult=ff_mult, dropout=dropout)
        self.freq_block = RoFormerBlock(dim, heads=heads, ff_mult=ff_mult, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, k_bands, d = x.shape
        xt = x.permute(0, 2, 1, 3).reshape(b * k_bands, t, d)
        xt = self.time_block(xt).reshape(b, k_bands, t, d).permute(0, 2, 1, 3)
        xf = xt.reshape(b * t, k_bands, d)
        xf = self.freq_block(xf).reshape(b, t, k_bands, d)
        return xf


class GLUMaskEstimator(nn.Module):
    """Per-band SwiGLU complex ratio mask estimator matching frontier BS-RoFormer capacity."""

    def __init__(self, dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, gate = self.fc1(self.norm(x)).chunk(2, dim=-1)
        return self.fc2(u * F.silu(gate))


class BSRoFormerSeparator(nn.Module):
    """Commercial-clean MIT Band-Split RoFormer (BS-RoFormer) + MIMO refinement + Separate-and-Detect drum head."""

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
        ff_mult: int = 4,
        chunk_samples: int = 48000 * 8,
        enable_onset_head: bool = False,
        grad_checkpoint: bool = False,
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
        self.chunk_samples = int(chunk_samples)
        self.enable_onset_head = bool(enable_onset_head)
        self.grad_checkpoint = bool(grad_checkpoint)
        self.band_widths = build_psychoacoustic_band_widths(self.n_freqs, max_bands=self.max_bands)
        self.n_bands = len(self.band_widths)

        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)
        self.band_in = nn.ModuleList(
            [
                nn.Sequential(
                    RMSNorm(bw * 4),
                    nn.Linear(bw * 4, self.dim),
                )
                for bw in self.band_widths
            ]
        )
        self.layers = nn.ModuleList(
            [AxialRoFormerLayer(self.dim, heads=self.heads, ff_mult=self.ff_mult) for _ in range(max(1, self.depth))]
        )
        self.final_norm = RMSNorm(self.dim)
        self.mask_estimators = nn.ModuleList(
            [GLUMaskEstimator(self.dim, self.n_stems * bw * 4) for bw in self.band_widths]
        )
        if self.enable_onset_head:
            self.onset_conv = nn.Sequential(
                nn.Conv1d(self.dim, self.dim, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv1d(self.dim, self.dim, kernel_size=3, padding=1),
                nn.SiLU(),
            )
            self.onset_logits_proj = nn.Conv1d(self.dim, self.n_stems, kernel_size=1)
            self.onset_velocity_proj = nn.Conv1d(self.dim, self.n_stems, kernel_size=1)
            self.onset_stem_proj = nn.Conv1d(self.n_stems * 3, self.dim, kernel_size=3, padding=1)
            nn.init.zeros_(self.onset_stem_proj.weight)
            nn.init.zeros_(self.onset_stem_proj.bias)
        else:
            self.onset_conv = None
            self.onset_logits_proj = None
            self.onset_velocity_proj = None
            self.onset_stem_proj = None

    def _encode_bands(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        b, c, t_len = wav.shape
        flat = wav.reshape(b * c, t_len).float()
        win = self.window.to(device=wav.device, dtype=torch.float32)
        spec = torch.stft(
            flat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=win,
            return_complex=True,
        )
        f_bins, tf = int(spec.shape[-2]), int(spec.shape[-1])
        ri = torch.view_as_real(spec).reshape(b, c, f_bins, tf, 2).permute(0, 3, 2, 1, 4).to(wav.dtype)
        ri_flat = ri.reshape(b, tf, f_bins, 4)

        band_tokens: list[torch.Tensor] = []
        offset = 0
        for bw, proj in zip(self.band_widths, self.band_in):
            sl = ri_flat[:, :, offset : offset + bw, :].reshape(b, tf, bw * 4)
            band_tokens.append(proj(sl))
            offset += bw
        h = torch.stack(band_tokens, dim=2)  # [B, Tf, K_bands, D]
        for layer in self.layers:
            if self.grad_checkpoint and self.training and h.requires_grad:
                h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
        h = self.final_norm(h)
        return h, ri, f_bins, tf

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
        spec_flux = F.pad(F.relu(log_spec[..., 1:] - log_spec[..., :-1]).mean(dim=2), (1, 0))
        e_jump = F.pad(F.relu(log_e[..., 1:] - log_e[..., :-1]), (1, 0))
        return torch.cat([log_e, spec_flux, e_jump], dim=1).to(dtype=dtype)

    def _reconstruct_stems_with_stft(
        self, h: torch.Tensor, src_ri: torch.Tensor, t_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, tf = int(h.shape[0]), int(h.shape[1])
        mask_bands = [
            est(h[:, :, bi, :]).reshape(b, tf, self.n_stems, bw, 2, 2)
            for bi, (bw, est) in enumerate(zip(self.band_widths, self.mask_estimators))
        ]
        masks = torch.cat(mask_bands, dim=3)  # [B, Tf, K, F, 2, 2]
        src = src_ri.unsqueeze(2)
        mr, mi = masks[..., 0], masks[..., 1]
        sr_t, si_t = src[..., 0], src[..., 1]
        out_r = (mr * sr_t - mi * si_t).permute(0, 2, 4, 3, 1).contiguous()
        out_i = (mr * si_t + mi * sr_t).permute(0, 2, 4, 3, 1).contiguous()
        out_c = torch.complex(out_r.float(), out_i.float()).reshape(b * self.n_stems * 2, self.n_freqs, tf)
        win = self.window.to(device=h.device, dtype=torch.float32)
        out_wav = torch.istft(
            out_c,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=win,
            length=t_len,
        )
        return out_wav.reshape(b, self.n_stems, 2, t_len), out_r, out_i

    def _reconstruct_stems(self, h: torch.Tensor, src_ri: torch.Tensor, t_len: int) -> torch.Tensor:
        out_wav, _, _ = self._reconstruct_stems_with_stft(h, src_ri, t_len)
        return out_wav

    def forward_with_onsets(
        self,
        wav: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        t_len = int(wav.shape[-1])
        h, src_ri, _f_bins, _tf = self._encode_bands(wav)
        stems, out_r, out_i = self._reconstruct_stems_with_stft(h, src_ri, t_len)
        if not self.enable_onset_head or self.onset_conv is None:
            return stems, None, None
        temporal = h.mean(dim=2).transpose(1, 2).contiguous()
        if self.onset_stem_proj is not None:
            temporal = temporal + self.onset_stem_proj(
                self._extract_stem_onset_features(out_r, out_i, dtype=h.dtype)
            )
        feat = self.onset_conv(temporal)
        onset_logits = self.onset_logits_proj(feat)
        velocity_pred = torch.sigmoid(self.onset_velocity_proj(feat))
        return stems, onset_logits, velocity_pred

    def forward(
        self,
        wav: torch.Tensor,
        *,
        return_onsets: bool = False,
    ) -> Any:
        stems, onset_logits, velocity_pred = self.forward_with_onsets(wav)
        if return_onsets:
            return stems, onset_logits, velocity_pred
        return stems


_extract_stem_onset_features = BSRoFormerSeparator._extract_stem_onset_features


def extract_peak_frames_1d(
    curve: np.ndarray,
    *,
    threshold: float = 0.45,
    min_gap_frames: int = 1,
) -> np.ndarray:
    """Extract 1D local-maxima peak frame indices above `threshold` with refractory spacing."""
    p_row = np.asarray(curve, dtype=np.float32).reshape(-1)
    n_frames = int(p_row.shape[0])
    gap = max(1, int(min_gap_frames))
    peaks: list[int] = []
    last_idx = -gap
    for fi in range(n_frames):
        val = float(p_row[fi])
        if val < threshold or (fi - last_idx) < gap:
            continue
        prev_v = float(p_row[fi - 1]) if fi > 0 else 0.0
        next_v = float(p_row[fi + 1]) if fi + 1 < n_frames else 0.0
        if val >= prev_v and val >= next_v:
            last_idx = fi
            peaks.append(fi)
    return np.asarray(peaks, dtype=np.int64)


def apply_wiener_mimo_projection(
    raw_stems: np.ndarray,
    mix: np.ndarray,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Optional inference-only energy-weighted Wiener residual projection enforcing Σ stems == mix."""
    stems_f = np.asarray(raw_stems, dtype=np.float64)
    mix_f = np.asarray(mix, dtype=np.float64)
    summed = stems_f.sum(axis=0)
    res = mix_f - summed
    e_sum = np.sum(stems_f ** 2, axis=0) + float(eps)
    proj = stems_f + ((stems_f ** 2) / e_sum[None, ...]) * res[None, ...]
    return np.ascontiguousarray(proj, dtype=np.float32)


def decode_neural_drum_onsets(
    onset_logits: torch.Tensor,
    velocity_pred: Optional[torch.Tensor] = None,
    *,
    stem_names: Sequence[str] = MODE_STEMS["drum_kit"],
    sample_rate: int = 48000,
    hop_length: int = 512,
    threshold: float = 0.45,
    min_gap_sec: float = 0.045,
) -> list[dict[str, Any]]:
    """Decode Separate-and-Detect neural onset logits [K, Tf] (or [1, K, Tf]) into MIDI events."""
    logits = onset_logits[0] if onset_logits.ndim == 3 else onset_logits
    probs = torch.sigmoid(logits.float()).detach().cpu().numpy()
    vels = (
        (velocity_pred[0] if velocity_pred.ndim == 3 else velocity_pred).float().detach().cpu().numpy()
        if velocity_pred is not None
        else probs
    )
    frame_sec = float(hop_length) / float(sample_rate)
    min_gap_frames = max(1, int(round(min_gap_sec / frame_sec)))
    events: list[dict[str, Any]] = []
    for ki, piece in enumerate(stem_names):
        if ki >= probs.shape[0]:
            break
        p_row = probs[ki]
        v_row = vels[ki]
        for fi in extract_peak_frames_1d(p_row, threshold=threshold, min_gap_frames=min_gap_frames).tolist():
            val = float(p_row[fi])
            vel_midi = max(24, min(127, int(round(float(v_row[fi]) * 127.0))))
            events.append(
                {
                    "piece": piece,
                    "midi_note": DRUM_MIDI_NOTES.get(piece, 38),
                    "time_sec": round(fi * frame_sec, 4),
                    "velocity": vel_midi,
                    "confidence": round(val, 4),
                }
            )
    events.sort(key=lambda e: (e["time_sec"], e["midi_note"]))
    return events


def compute_beyond_sdr_drum_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    sample_rate: int = 48000,
    frame_ms: float = 10.0,
) -> torch.Tensor:
    """Beyond SDR (arXiv:2609.04224) perceptual drum p-centre transient & attack-slope alignment loss."""
    b, k, c, t_len = pred.shape
    hop = max(32, int(round(sample_rate * (frame_ms / 1000.0))))
    win = hop * 2
    if t_len < win + hop:
        return torch.zeros((), device=pred.device, dtype=torch.float32)
    p_mono = pred.float().mean(dim=2).reshape(b * k, 1, t_len)
    t_mono = target.float().mean(dim=2).reshape(b * k, 1, t_len)
    p_env = torch.sqrt(F.avg_pool1d(p_mono * p_mono, kernel_size=win, stride=hop).clamp_min(1e-8))
    t_env = torch.sqrt(F.avg_pool1d(t_mono * t_mono, kernel_size=win, stride=hop).clamp_min(1e-8))
    p_log = torch.log1p(25.0 * p_env)
    t_log = torch.log1p(25.0 * t_env)
    p_attack = F.relu(p_log[..., 1:] - p_log[..., :-1])
    t_attack = F.relu(t_log[..., 1:] - t_log[..., :-1])
    p_centre_weight = 1.0 + 4.0 * t_attack.detach()
    attack_l1 = (torch.abs(p_attack - t_attack) * p_centre_weight).mean()
    env_l1 = F.l1_loss(p_log, t_log)
    return attack_l1 + 0.5 * env_l1


def compute_clamped_sisdr_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-7,
    max_db: float = 30.0,
) -> torch.Tensor:
    """Differentiable positive-polarity scale-invariant SDR loss (silent-stem safe, immune to sign-flip trap)."""
    p = pred.float().reshape(-1, pred.shape[-1])
    t = target.float().reshape(-1, target.shape[-1])
    t_energy = (t * t).mean(dim=-1)
    active = t_energy > 1e-6
    if not bool(active.any()):
        return torch.zeros((), device=pred.device, dtype=torch.float32)
    p_a = p[active] - p[active].mean(dim=-1, keepdim=True)
    t_a = t[active] - t[active].mean(dim=-1, keepdim=True)
    dot = (p_a * t_a).sum(dim=-1, keepdim=True)
    t_norm2 = (t_a * t_a).sum(dim=-1, keepdim=True).clamp_min(eps)
    # Clamp projection scale >= 0 so inverted polarity (dot < 0) is never rewarded as high SI-SDR.
    alpha = (dot / t_norm2).clamp_min(0.0)
    proj = alpha * t_a
    noise = p_a - proj
    ratio = (proj * proj).sum(dim=-1).clamp_min(eps) / (noise * noise).sum(dim=-1).clamp_min(eps)
    sisdr_db = (10.0 * torch.log10(ratio)).clamp(-max_db, max_db)
    neg_pen = F.relu(-dot / t_norm2).squeeze(-1).clamp_max(2.0)
    return (-sisdr_db.mean() / max_db) + 0.5 * neg_pen.mean()


def compute_clamped_sdr_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-7,
    max_db: float = 30.0,
) -> torch.Tensor:
    """Differentiable scale-faithful SDR loss (10*log10(||t||^2 / ||p - t||^2), silent-stem safe)."""
    p = pred.float().reshape(-1, pred.shape[-1])
    t = target.float().reshape(-1, target.shape[-1])
    t_energy = (t * t).mean(dim=-1)
    active = t_energy > 1e-6
    if not bool(active.any()):
        return torch.zeros((), device=pred.device, dtype=torch.float32)
    p_a = p[active]
    t_a = t[active]
    sig = (t_a * t_a).sum(dim=-1).clamp_min(eps)
    err = ((p_a - t_a) ** 2).sum(dim=-1).clamp_min(eps)
    sdr_db = (10.0 * torch.log10(sig / err)).clamp(-max_db, max_db)
    return -sdr_db.mean() / max_db


def compute_mimo_separator_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mix: torch.Tensor,
    *,
    enforce_mixture_sum: bool = True,
    mimo_weight: float = 0.5,
    sisdr_weight: float = 0.25,
    sdr_weight: float = 0.0,
    wav_weight: float = 1.0,
    drum_pcentre_weight: float = 0.0,
    onset_logits: Optional[torch.Tensor] = None,
    onset_targets: Optional[torch.Tensor] = None,
    velocity_pred: Optional[torch.Tensor] = None,
    velocity_targets: Optional[torch.Tensor] = None,
    onset_weight: float = 0.25,
    onset_pos_weight: float = 4.0,
    onset_valid_mask: Optional[torch.Tensor] = None,
    stem_hf_cutoffs: Optional[torch.Tensor] = None,
    sample_rate: int = 48000,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Frontier multi-resolution complex+logmag STFT (256..4096) + SI-SDR + MIMO + HF-masked + Beyond-SDR + onset loss."""
    b, k, c, t_len = pred.shape
    pred_f = pred.float()
    target_f = target.float()
    if stem_hf_cutoffs is not None and bool((stem_hf_cutoffs > 0.0).any()):
        # Band-limit pred & target strictly to [0, hf_cutoff_hz] for stems upsampled from 16 kHz
        # (e.g. SPDMX MIDI-DDSP strings/brass/winds), giving exact 0.0 gradient above hf_cutoff_hz.
        rfft_freqs = torch.fft.rfftfreq(t_len, d=1.0 / float(sample_rate), device=pred.device, dtype=torch.float32)
        cut_wav = stem_hf_cutoffs.to(device=pred.device, dtype=torch.float32)
        cut_wav = torch.where(cut_wav <= 0.0, torch.full_like(cut_wav, float(sample_rate)), cut_wav)
        wav_fmask = (rfft_freqs.view(1, 1, 1, -1) <= cut_wav.view(b, k, 1, 1)).to(torch.float32)
        pred_wav = torch.fft.irfft(torch.fft.rfft(pred_f, dim=-1) * wav_fmask, n=t_len, dim=-1)
        target_wav = torch.fft.irfft(torch.fft.rfft(target_f, dim=-1) * wav_fmask, n=t_len, dim=-1)
    else:
        pred_wav = pred_f
        target_wav = target_f

    l1_wav = F.l1_loss(pred_wav, target_wav)
    sisdr_loss = compute_clamped_sisdr_loss(pred_wav, target_wav) if sisdr_weight > 0.0 else torch.zeros((), device=pred.device)
    sdr_loss = compute_clamped_sdr_loss(pred_wav, target_wav) if sdr_weight > 0.0 else torch.zeros((), device=pred.device)

    p_flat = pred_wav.reshape(b * k * c, t_len)
    t_flat = target_wav.reshape(b * k * c, t_len)
    stft_complex_loss = torch.zeros((), device=pred.device, dtype=torch.float32)
    stft_logmag_loss = torch.zeros((), device=pred.device, dtype=torch.float32)
    n_res = 0
    for n_fft in (256, 512, 1024, 2048, 4096):
        if t_len < n_fft:
            continue
        win = torch.hann_window(n_fft, device=pred.device, dtype=torch.float32)
        ps = torch.stft(p_flat, n_fft=n_fft, hop_length=n_fft // 4, window=win, return_complex=True)
        ts = torch.stft(t_flat, n_fft=n_fft, hop_length=n_fft // 4, window=win, return_complex=True)
        n_bins, n_tf = int(ps.shape[-2]), int(ps.shape[-1])
        ps_r = ps.reshape(b, k, c, n_bins, n_tf)
        ts_r = ts.reshape(b, k, c, n_bins, n_tf)

        diff_ri = (ps_r.real - ts_r.real).abs() + (ps_r.imag - ts_r.imag).abs()
        diff_lm = (torch.log(ps_r.abs() + 1e-3) - torch.log(ts_r.abs() + 1e-3)).abs()

        if stem_hf_cutoffs is not None:
            # Mask STFT bins above per-stem hf_cutoff_hz (e.g. 8000 Hz on SPDMX MIDI-DDSP strings/brass/winds)
            freqs = torch.linspace(0.0, float(sample_rate) * 0.5, n_bins, device=pred.device, dtype=torch.float32)
            cut = stem_hf_cutoffs.to(device=pred.device, dtype=torch.float32)
            cut = torch.where(cut <= 0.0, torch.full_like(cut, float(sample_rate)), cut)
            fmask = (freqs.view(1, 1, 1, n_bins, 1) <= cut.view(b, k, 1, 1, 1)).to(torch.float32)
            denom = fmask.sum().clamp_min(1.0) * float(c * n_tf)
            stft_complex_loss = stft_complex_loss + (diff_ri * fmask).sum() / denom
            stft_logmag_loss = stft_logmag_loss + (diff_lm * fmask).sum() / denom
        else:
            stft_complex_loss = stft_complex_loss + diff_ri.mean()
            stft_logmag_loss = stft_logmag_loss + diff_lm.mean()
        n_res += 1

    if n_res > 0:
        stft_complex_loss = stft_complex_loss / float(n_res)
        stft_logmag_loss = stft_logmag_loss / float(n_res)
    stft_loss = stft_complex_loss + 0.5 * stft_logmag_loss

    mimo_err = (
        F.l1_loss(pred.float().sum(dim=1), mix.float())
        if enforce_mixture_sum
        else torch.zeros((), device=pred.device, dtype=torch.float32)
    )
    pcentre_loss = (
        compute_beyond_sdr_drum_loss(pred, target, sample_rate=sample_rate)
        if drum_pcentre_weight > 0.0
        else torch.zeros((), device=pred.device, dtype=torch.float32)
    )
    onset_loss = torch.zeros((), device=pred.device, dtype=torch.float32)
    if onset_logits is not None and onset_targets is not None:
        pos_w = torch.tensor(float(onset_pos_weight), device=pred.device, dtype=torch.float32)
        if onset_valid_mask is not None:
            sample_mask = onset_valid_mask.to(device=pred.device, dtype=torch.float32).view(b, 1, 1)
            bce_elem = F.binary_cross_entropy_with_logits(
                onset_logits.float(), onset_targets.float(), pos_weight=pos_w, reduction="none"
            )
            denom = sample_mask.expand_as(bce_elem).sum()
            if float(denom.item()) > 0.0:
                onset_loss = (bce_elem * sample_mask).sum() / denom
                if velocity_pred is not None and velocity_targets is not None:
                    active_mask = ((onset_targets.float() >= 0.5) & (sample_mask > 0.5)).float()
                    vel_err = (
                        F.smooth_l1_loss(velocity_pred.float(), velocity_targets.float(), reduction="none")
                        * active_mask
                    )
                    onset_loss = onset_loss + vel_err.sum() / active_mask.sum().clamp_min(1.0)
            else:
                # Keep all onset-head params connected to autograd with exact zero grad so DDP never hangs.
                onset_loss = onset_logits.float().sum() * 0.0 + (
                    velocity_pred.float().sum() * 0.0 if velocity_pred is not None else 0.0
                )
        else:
            onset_loss = F.binary_cross_entropy_with_logits(
                onset_logits.float(), onset_targets.float(), pos_weight=pos_w
            )
            if velocity_pred is not None and velocity_targets is not None:
                active_mask = (onset_targets.float() >= 0.5).float()
                vel_err = (
                    F.smooth_l1_loss(velocity_pred.float(), velocity_targets.float(), reduction="none")
                    * active_mask
                )
                onset_loss = onset_loss + vel_err.sum() / active_mask.sum().clamp_min(1.0)

    total = (
        float(wav_weight) * l1_wav
        + 0.75 * stft_loss
        + float(sisdr_weight) * sisdr_loss
        + float(sdr_weight) * sdr_loss
        + float(mimo_weight) * mimo_err
        + float(drum_pcentre_weight) * pcentre_loss
        + float(onset_weight) * onset_loss
    )
    return total, {
        "loss_total": float(total.detach().item()),
        "loss_wav": float(l1_wav.detach().item()),
        "loss_stft": float(stft_loss.detach().item()),
        "loss_sisdr": float(sisdr_loss.detach().item()),
        "loss_sdr": float(sdr_loss.detach().item()),
        "loss_mimo": float(mimo_err.detach().item()),
        "loss_pcentre": float(pcentre_loss.detach().item()),
        "loss_onset": float(onset_loss.detach().item()),
    }


def _resolve_drum_midi_metadata(
    rec: Mapping[str, Any],
) -> tuple[Sequence[Mapping[str, Any]], Optional[float]]:
    """Return `(drum_onsets, midi_duration_sec)` from inline fields or bounded-LRU MIDI parse."""
    inline = rec.get("drum_onsets")
    if (isinstance(inline, (list, tuple)) and inline) or ("drum_onsets" in rec and inline is not None):
        raw_md = rec.get("midi_duration_sec")
        midi_dur = float(raw_md) if raw_md is not None else None
        return inline, midi_dur
    midi_p = rec.get("midi_path")
    if isinstance(midi_p, (str, Path)) and str(midi_p) and Path(midi_p).is_file():
        retrain_dir = str(Path(__file__).resolve().parent)
        if retrain_dir not in sys.path:
            sys.path.insert(0, retrain_dir)
        from stage import load_midi_annotations_cached

        parsed, _ = load_midi_annotations_cached(midi_p)
        raw_md = parsed.get("duration_sec")
        midi_dur = float(raw_md) if raw_md is not None else None
        return parsed.get("drum_onsets") or (), midi_dur
    return (), None


def _resolve_drum_onsets(rec: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    """Return inline `drum_onsets` when present, else lazily parse `midi_path` via bounded LRU cache."""
    events, _midi_dur = _resolve_drum_midi_metadata(rec)
    return events


def build_drum_onset_targets_from_midi(
    drum_events: Sequence[Mapping[str, Any]],
    n_stft_frames: int,
    *,
    crop_start_sec: float = 0.0,
    chunk_sec: Optional[float] = None,
    boundary_margin_sec: float = 0.05,
    hop_length: int = 512,
    sample_rate: int = 48000,
    n_pieces: int = 5,
    sigma_frames: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode exact SPDMX ground-truth MIDI drum onsets & velocities into `[K, Tf]` soft targets."""
    onsets = np.zeros((n_pieces, n_stft_frames), dtype=np.float32)
    velocities = np.zeros((n_pieces, n_stft_frames), dtype=np.float32)
    frame_sec = float(hop_length) / float(sample_rate)
    start = float(crop_start_sec)
    eff_dur = float(chunk_sec) if chunk_sec is not None else float(n_stft_frames) * frame_sec
    crop_end_sec = start + max(0.0, eff_dur - max(0.0, float(boundary_margin_sec)))
    for ev in drum_events:
        t = float(ev.get("time_sec", -1.0))
        if not math.isfinite(t) or t < start or t >= crop_end_sec:
            continue
        piece = str(ev.get("piece") or "").strip().lower()
        ki = DRUM_PIECE_INDEX.get(piece)
        if ki is None or ki >= n_pieces:
            continue
        f_exact = (t - start) / frame_sec
        fi = int(round(f_exact))
        vel = max(0.05, min(1.0, float(ev.get("velocity", 96)) / 127.0))
        for df in (-1, 0, 1):
            idx = fi + df
            if 0 <= idx < n_stft_frames:
                val = 1.0 if df == 0 else math.exp(-0.5 * ((float(df) / sigma_frames) ** 2))
                if val > onsets[ki, idx]:
                    onsets[ki, idx] = float(val)
                if df == 0:
                    velocities[ki, idx] = max(velocities[ki, idx], vel)
    return onsets, velocities


def sanitize_drum_midi_targets(
    drum_events: Sequence[Mapping[str, Any]],
    target_stems: np.ndarray,
    n_stft_frames: int,
    *,
    crop_start_sec: float = 0.0,
    chunk_sec: Optional[float] = None,
    hop_length: int = 512,
    sample_rate: int = 48000,
    sigma_frames: float = 0.45,
    track_dur_sec: Optional[float] = None,
    midi_duration_sec: Optional[float] = None,
    boundary_margin_sec: float = 0.05,
    silent_rms_thresh: float = 1e-4,
    local_window_sec: float = 0.025,
    min_audible_hits_for_drift: int = 4,
    min_local_match_ratio: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Sanitize SPDMX drum MIDI onsets against physical stem waveforms & track duration.

    Enforces four physical invariants identically across train & eval:
    1. Track-level MIDI/audio sync: rejects MIDI (`has_midi=False`) when
       `|track_dur_sec - midi_duration_sec| > max(3.0, 0.05 * max(track_dur_sec, midi_duration_sec))`.
    2. Crop boundary guard: admits only `crop_start_sec <= t < crop_start_sec + chunk_sec - 0.05`.
    3. Silent/absent stem masking: strictly zeroes any piece with `piece_rms < 1e-4`.
    4. Local waveform energy & positive audio-flux transient verification (±25 ms): drops phantom
       hits failing `win_peak >= max(1e-3, 0.15 * piece_rms)` or
       `win_flux >= max(1e-4, 0.25 * rms_flux_k)`, and rejects MIDI for the crop (`has_midi=False`)
       if `>= 4` hits on audible pieces achieve `< 75%` local transient match (tempo drift/desync).
    """
    target_arr = np.asarray(target_stems, dtype=np.float32)
    n_pieces = int(target_arr.shape[0])
    n_samples = int(target_arr.shape[-1])
    sr = int(sample_rate)
    eff_chunk_sec = float(chunk_sec) if chunk_sec is not None else (float(n_samples) / float(sr))
    zero_on = np.zeros((n_pieces, n_stft_frames), dtype=np.float32)
    zero_vel = np.zeros((n_pieces, n_stft_frames), dtype=np.float32)

    if not drum_events or n_samples <= 0 or sr <= 0:
        return zero_on, zero_vel, False

    if midi_duration_sec is not None and track_dur_sec is not None:
        md = float(midi_duration_sec)
        td = float(track_dur_sec)
        if math.isfinite(md) and md > 0.0 and math.isfinite(td) and td > 0.0:
            tol = max(3.0, 0.05 * max(td, md))
            if abs(td - md) > tol:
                return zero_on, zero_vel, False

    start = float(crop_start_sec)
    end_guard = start + max(0.0, eff_chunk_sec - max(0.0, float(boundary_margin_sec)))
    piece_rms = np.array(
        [float(np.sqrt(np.mean(target_arr[ki].astype(np.float64) ** 2))) for ki in range(n_pieces)],
        dtype=np.float64,
    )
    half_win = max(1, int(round(float(local_window_sec) * float(sr))))
    flux_hop = 256
    flux_win = 512
    flux_pad = flux_win // 2
    flux_half_win = max(1, int(round(float(local_window_sec) * float(sr) / float(flux_hop))))
    piece_flux: dict[int, np.ndarray] = {}
    piece_rms_flux: dict[int, float] = {}
    for ki in range(n_pieces):
        if float(piece_rms[ki]) < float(silent_rms_thresh):
            continue
        mono_k = (
            target_arr[ki].mean(axis=0).astype(np.float64)
            if target_arr.ndim >= 3
            else target_arr[ki].astype(np.float64)
        )
        padded_k = np.pad(mono_k, (flux_pad, flux_pad), mode="constant")
        frames_k = np.lib.stride_tricks.sliding_window_view(padded_k, flux_win)[::flux_hop]
        env_k = np.sqrt(np.mean(frames_k * frames_k, axis=1))
        flux_k = np.maximum(0.0, np.diff(env_k, prepend=env_k[:1]))
        piece_flux[ki] = flux_k
        piece_rms_flux[ki] = float(np.sqrt(np.mean(flux_k * flux_k)))

    verified_events: list[Mapping[str, Any]] = []
    audible_total = 0
    audible_matched = 0
    for ev in drum_events:
        t = float(ev.get("time_sec", -1.0))
        if not math.isfinite(t) or t < start or t >= end_guard:
            continue
        piece = str(ev.get("piece") or "").strip().lower()
        ki = DRUM_PIECE_INDEX.get(piece)
        if ki is None or ki >= n_pieces:
            continue
        rms_k = float(piece_rms[ki])
        if rms_k < float(silent_rms_thresh):
            continue
        audible_total += 1
        t_rel = t - start
        center = int(round(t_rel * float(sr)))
        lo = max(0, center - half_win)
        hi = min(n_samples, center + half_win + 1)
        win_peak = float(np.max(np.abs(target_arr[ki, ..., lo:hi]))) if hi > lo else 0.0
        flux_k = piece_flux[ki]
        rms_flux_k = piece_rms_flux[ki]
        f_center = int(round(t_rel * float(sr) / float(flux_hop)))
        f_lo = max(0, f_center - flux_half_win)
        f_hi = min(int(flux_k.shape[0]), f_center + flux_half_win + 1)
        win_flux = float(np.max(flux_k[f_lo:f_hi])) if f_hi > f_lo else 0.0
        if win_peak >= max(1e-3, 0.15 * rms_k) and win_flux >= max(1e-4, 0.25 * rms_flux_k):
            audible_matched += 1
            verified_events.append(ev)

    if audible_total >= int(min_audible_hits_for_drift) and (
        float(audible_matched) / float(audible_total) < float(min_local_match_ratio)
    ):
        return zero_on, zero_vel, False

    on_arr, vel_arr = build_drum_onset_targets_from_midi(
        verified_events,
        n_stft_frames,
        crop_start_sec=start,
        chunk_sec=eff_chunk_sec,
        boundary_margin_sec=boundary_margin_sec,
        hop_length=hop_length,
        sample_rate=sr,
        n_pieces=n_pieces,
        sigma_frames=sigma_frames,
    )
    for ki in range(n_pieces):
        if float(piece_rms[ki]) < float(silent_rms_thresh):
            on_arr[ki] = 0.0
            vel_arr[ki] = 0.0
    return on_arr, vel_arr, True


def build_drum_onset_targets_from_stems(
    target_stems: torch.Tensor,
    n_stft_frames: int,
    *,
    hop_length: int = 512,
    sample_rate: int = 48000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive frame-aligned `[B, K, Tf]` onset & velocity targets from isolated drum stems when MIDI is absent."""
    b, k, _c, t_len = target_stems.shape
    mono = target_stems.float().mean(dim=2).reshape(b * k, 1, t_len)
    env = torch.sqrt(F.avg_pool1d(mono * mono, kernel_size=hop_length * 2, stride=hop_length, padding=hop_length).clamp_min(1e-8))
    env = F.interpolate(env, size=n_stft_frames, mode="linear", align_corners=False).reshape(b, k, n_stft_frames)
    flux = F.relu(env[:, :, 1:] - env[:, :, :-1])
    flux = F.pad(flux, (1, 0))
    peak = flux.amax(dim=-1, keepdim=True).clamp_min(1e-4)
    norm_flux = flux / peak
    is_local_max = (norm_flux >= F.pad(norm_flux[:, :, :-1], (1, 0))) & (norm_flux >= F.pad(norm_flux[:, :, 1:], (0, 1)))
    onsets = ((norm_flux >= 0.35) & is_local_max & (env >= 0.02)).to(torch.float32)
    velocities = (env / env.amax(dim=-1, keepdim=True).clamp_min(1e-4)).clamp(0.0, 1.0)
    return onsets, velocities


# --- Online Stereo Dereverb / Bleed / Real-Vocal Cross-Mixing Augmenters ---

def _convolve_stereo_rir(dry_stereo: np.ndarray, rir_stereo: np.ndarray, *, drr_db: float = 3.0) -> np.ndarray:
    """Convolve `[2, T]` dry audio with `[2, L_rir]` stereo RIR at exact controlled Direct-to-Reverb Ratio."""
    t_len = dry_stereo.shape[-1]
    rir = rir_stereo / max(float(np.sqrt(np.mean(rir_stereo ** 2))), 1e-6)
    wet_l = fftconvolve(dry_stereo[0], rir[0], mode="full")[:t_len]
    wet_r = fftconvolve(dry_stereo[1], rir[1], mode="full")[:t_len]
    wet = np.stack([wet_l, wet_r], axis=0).astype(np.float32)
    dry_rms = max(float(np.sqrt(np.mean(dry_stereo ** 2))), 1e-6)
    wet_rms = max(float(np.sqrt(np.mean(wet ** 2))), 1e-6)
    rev_scale = (dry_rms / wet_rms) * (10.0 ** (-float(drr_db) / 20.0))
    return np.ascontiguousarray(dry_stereo + rev_scale * wet, dtype=np.float32)


def _synthesize_bleed_mix(
    clean_stereo: np.ndarray,
    bleed_source: np.ndarray,
    *,
    sample_rate: int = 48000,
    snr_db: float = 12.0,
    lpf_hz: float = 4200.0,
    rng: Optional[random.Random] = None,
) -> np.ndarray:
    """Synthesize realistic studio mic/headphone bleed (`clean + delayed low-passed bleed` at `snr_db`)."""
    sos = butter(4, min(lpf_hz, sample_rate * 0.45), btype="low", fs=sample_rate, output="sos")
    filtered = sosfilt(sos, bleed_source, axis=-1).astype(np.float32)
    r = rng if rng is not None else random
    delay = r.randint(int(0.002 * sample_rate), int(0.025 * sample_rate))
    shifted = np.pad(filtered, ((0, 0), (delay, 0)), mode="constant")[:, : clean_stereo.shape[-1]]
    clean_rms = max(float(np.sqrt(np.mean(clean_stereo ** 2))), 1e-6)
    bleed_rms = max(float(np.sqrt(np.mean(shifted ** 2))), 1e-6)
    gain = (clean_rms / bleed_rms) * (10.0 ** (-float(snr_db) / 20.0))
    return np.ascontiguousarray(clean_stereo + gain * shifted, dtype=np.float32)


def _resolve_existing_stem_paths(raw: Any) -> list[str]:
    """Normalize a stem path or list of isolated track paths into existing local files."""
    if isinstance(raw, (list, tuple)):
        return [str(p) for p in raw if p and Path(str(p)).is_file()]
    if raw and Path(str(raw)).is_file():
        return [str(raw)]
    return []


def validate_msst_manifest_items(
    items: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    stem_names: tuple[str, ...],
    shared_vocal_pool: Sequence[str] = (),
    require_distinct_stems: int = 1,
) -> None:
    """Fail-closed guard verifying every MSST item has real target stem audio (prevents all-zero collapse)."""
    if not items:
        raise ValueError(f"MSST '{mode}' dataset cannot be empty")
    if mode in ("dereverb", "debleed"):
        target_key = stem_names[0]
        for idx, rec in enumerate(items):
            src = rec.get("audio_path") or (rec.get("stems") or {}).get(target_key)
            if not _resolve_existing_stem_paths(src):
                raise ValueError(
                    f"MSST '{mode}' item '{rec.get('song_id', idx)}' is missing an existing source audio file "
                    f"(expected 'audio_path' or stems['{target_key}'])"
                )
        return

    has_shared_vocals = any(p and Path(str(p)).is_file() for p in shared_vocal_pool)
    covered_stems: set[str] = set()
    for idx, rec in enumerate(items):
        stems_map: Mapping[str, Any] = rec.get("stems") or {}
        item_stems: list[str] = []
        for name in stem_names:
            if _resolve_existing_stem_paths(stems_map.get(name)):
                item_stems.append(name)
            elif mode == "6stem" and name == "vocals":
                rec_pool = rec.get("vocal_pool") or ()
                if has_shared_vocals or any(p and Path(str(p)).is_file() for p in rec_pool):
                    item_stems.append(name)
        if not item_stems:
            raise ValueError(
                f"MSST '{mode}' item '{rec.get('song_id', idx)}' has zero existing target stems matching {stem_names} "
                f"(found stem keys: {sorted(stems_map.keys())}; combined 'drums' tracks cannot feed '{mode}')"
            )
        covered_stems.update(item_stems)

    if len(covered_stems) < int(require_distinct_stems):
        raise ValueError(
            f"MSST '{mode}' dataset only covers {len(covered_stems)} distinct target stem(s) {sorted(covered_stems)}; "
            f"at least {int(require_distinct_stems)} distinct non-empty stems from {stem_names} are required"
        )


class MultitrackStemDataset(Dataset):
    """Commercial-clean 48 kHz 8s stereo dataset with mixture-consistent aug, real vocal mixing, & RIR/bleed synthesis."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        stem_names: tuple[str, ...],
        *,
        mode: str = "6stem",
        sample_rate: int = 48000,
        chunk_sec: float = 8.0,
        hop_length: int = 512,
        augment: bool = True,
        return_midi_targets: bool = False,
        shared_rirs: Sequence[str] = (),
        shared_vocal_pool: Sequence[str] = (),
    ) -> None:
        validate_msst_manifest_items(
            items,
            mode=mode,
            stem_names=stem_names,
            shared_vocal_pool=shared_vocal_pool,
            require_distinct_stems=1,
        )
        self.items = items
        self.stem_names = stem_names
        self.mode = mode
        self.sample_rate = int(sample_rate)
        self.chunk_samples = int(round(chunk_sec * self.sample_rate))
        self.hop_length = int(hop_length)
        self.n_stft_frames = (self.chunk_samples // self.hop_length) + 1
        self.augment = bool(augment)
        self.return_midi_targets = bool(return_midi_targets)
        self.shared_rirs = tuple(shared_rirs)
        self.shared_vocal_pool = tuple(shared_vocal_pool)

    def __len__(self) -> int:
        return len(self.items)

    def _load_stereo_crop(
        self,
        path: str,
        start_sec: float,
        *,
        allow_pan: bool = True,
        apply_aug: Optional[bool] = None,
        shared_aug: Optional[tuple[float, float, bool, Optional[float]]] = None,
    ) -> np.ndarray:
        # True O(1) byte-range seek for WAV crops (avoids decoding full 4-minute multitracks)
        crop_dur = float(self.chunk_samples) / float(self.sample_rate) + 0.05
        wav, sr = read_audio_crop(path, start_sec=start_sec, duration_sec=crop_dur, always_2d=True)
        if wav.shape[0] == 0 and start_sec > 0.0:
            wav, sr = read_audio_crop(path, start_sec=0.0, duration_sec=crop_dur, always_2d=True)
        if sr != self.sample_rate:
            wav = resample_audio(wav, sr, self.sample_rate, axis=0)
        do_aug = self.augment if apply_aug is None else bool(apply_aug)
        if wav.shape[1] == 1:
            if shared_aug is not None and shared_aug[3] is not None:
                angle = shared_aug[3]
                wav = np.stack([wav[:, 0] * math.cos(angle), wav[:, 0] * math.sin(angle)], axis=1)
            elif allow_pan and do_aug:
                pan = random.uniform(-0.55, 0.55)
                angle = (pan + 1.0) * (math.pi * 0.25)
                wav = np.stack([wav[:, 0] * math.cos(angle), wav[:, 0] * math.sin(angle)], axis=1)
            else:
                wav = np.repeat(wav, 2, axis=1)
        elif wav.shape[1] > 2:
            wav = wav[:, :2]
        stereo = wav.T
        n = stereo.shape[-1]
        if n >= self.chunk_samples:
            seg = stereo[:, : self.chunk_samples]
        else:
            seg = np.pad(stereo, ((0, 0), (0, self.chunk_samples - n)), mode="constant")
        if shared_aug is not None:
            gain, sign, swap_lr, _ = shared_aug
            seg = seg * gain * sign
            if swap_lr:
                seg = seg[::-1].copy()
        elif do_aug:
            gain = 10.0 ** (random.uniform(-6.0, 6.0) / 20.0)
            seg = seg * gain
            if random.random() < 0.5:
                seg = -seg
            if random.random() < 0.5:
                seg = seg[::-1].copy()
        return np.ascontiguousarray(seg, dtype=np.float32)

    def _draw_shared_pair_aug(self) -> Optional[tuple[float, float, bool, Optional[float]]]:
        if not self.augment:
            return None
        gain = 10.0 ** (random.uniform(-6.0, 6.0) / 20.0)
        sign = -1.0 if random.random() < 0.5 else 1.0
        swap_lr = random.random() < 0.5
        return (gain, sign, swap_lr, None)

    def _load_rir(self, rir_paths: Sequence[str], *, rng: Optional[random.Random] = None) -> Optional[np.ndarray]:
        if not rir_paths:
            return None
        r = rng if rng is not None else random
        chosen = r.choice(rir_paths)
        if not Path(chosen).is_file():
            return None
        rir, sr = read_audio(chosen, always_2d=True)
        if sr != self.sample_rate:
            rir = resample_audio(rir, sr, self.sample_rate, axis=0)
        if rir.shape[1] == 1:
            rir = np.repeat(rir, 2, axis=1)
        return np.ascontiguousarray(rir[: self.sample_rate * 2, :2].T, dtype=np.float32)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.items[idx]
        chunk_dur = float(self.chunk_samples) / float(self.sample_rate)
        dur = max(float(rec.get("duration") or chunk_dur), chunk_dur)
        max_start_sec = max(0.0, dur - chunk_dur)
        start_sec = 0.0 if (rec.get("prechunked") or not self.augment) else random.uniform(0.0, max_start_sec)
        val_rng = None if self.augment else random.Random(idx * 2654435761 + 0x517CC1B7)

        hf_cutoffs_map: Mapping[str, Any] = rec.get("hf_cutoffs") or {}
        hf_vec = np.zeros((len(self.stem_names),), dtype=np.float32)

        if self.mode == "dereverb":
            dry_path = rec.get("audio_path") or (rec.get("stems") or {}).get("dry")
            has_mix_path = bool(rec.get("mix_path") and Path(str(rec["mix_path"])).is_file())
            rir = self._load_rir(rec.get("rirs") or self.shared_rirs, rng=val_rng)
            if rir is not None:
                dry = self._load_stereo_crop(str(dry_path), start_sec) if dry_path and Path(str(dry_path)).is_file() else np.zeros((2, self.chunk_samples), dtype=np.float32)
                drr = (val_rng.uniform(-6.0, 18.0) if val_rng is not None else random.uniform(-6.0, 18.0))
                wet = _convolve_stereo_rir(dry, rir, drr_db=drr)
            elif has_mix_path:
                # Apply identical gain/sign/L-R augmentation to both paired files so scale & polarity stay locked.
                pair_aug = self._draw_shared_pair_aug()
                dry = (
                    self._load_stereo_crop(str(dry_path), start_sec, allow_pan=False, shared_aug=pair_aug)
                    if dry_path and Path(str(dry_path)).is_file()
                    else np.zeros((2, self.chunk_samples), dtype=np.float32)
                )
                wet = self._load_stereo_crop(str(rec["mix_path"]), start_sec, allow_pan=False, shared_aug=pair_aug)
            else:
                dry = self._load_stereo_crop(str(dry_path), start_sec) if dry_path and Path(str(dry_path)).is_file() else np.zeros((2, self.chunk_samples), dtype=np.float32)
                wet = dry.copy()
            return torch.from_numpy(wet), torch.from_numpy(dry[None, ...]), torch.from_numpy(hf_vec)

        if self.mode == "debleed":
            clean_path = rec.get("audio_path") or (rec.get("stems") or {}).get("clean")
            if rec.get("mix_path") and Path(str(rec["mix_path"])).is_file():
                # Apply identical gain/sign/L-R augmentation to both paired files so clean and bleed_mix stay scale- and phase-locked.
                pair_aug = self._draw_shared_pair_aug()
                clean = (
                    self._load_stereo_crop(str(clean_path), start_sec, allow_pan=False, shared_aug=pair_aug)
                    if clean_path and Path(str(clean_path)).is_file()
                    else np.zeros((2, self.chunk_samples), dtype=np.float32)
                )
                bleed_mix = self._load_stereo_crop(str(rec["mix_path"]), start_sec, allow_pan=False, shared_aug=pair_aug)
            else:
                clean = self._load_stereo_crop(str(clean_path), start_sec) if clean_path and Path(str(clean_path)).is_file() else np.zeros((2, self.chunk_samples), dtype=np.float32)
                r = val_rng if val_rng is not None else random
                if len(self.items) > 1:
                    other_idx = r.randrange(len(self.items) - 1)
                    if other_idx >= idx:
                        other_idx += 1
                else:
                    other_idx = 0
                other_rec = self.items[other_idx]
                other_p = other_rec.get("audio_path") or (other_rec.get("stems") or {}).get("clean")
                bleed_src = self._load_stereo_crop(str(other_p), 0.0) if other_p and Path(str(other_p)).is_file() else np.zeros_like(clean)
                bleed_mix = _synthesize_bleed_mix(
                    clean,
                    bleed_src,
                    sample_rate=self.sample_rate,
                    snr_db=r.uniform(6.0, 26.0),
                    rng=r,
                )
            return torch.from_numpy(bleed_mix), torch.from_numpy(clean[None, ...]), torch.from_numpy(hf_vec)

        stems_map: Mapping[str, Any] = rec.get("stems") or {}
        targets: list[np.ndarray] = []
        loaded_stems = 0
        loaded_stem_paths: list[str] = []
        for si, name in enumerate(self.stem_names):
            valid_paths = _resolve_existing_stem_paths(stems_map.get(name))
            if valid_paths:
                loaded_stem_paths.extend(valid_paths)
                if len(valid_paths) == 1:
                    stem_arr = self._load_stereo_crop(valid_paths[0], start_sec)
                else:
                    stem_arr = np.zeros((2, self.chunk_samples), dtype=np.float32)
                    for vp_i in valid_paths:
                        stem_arr += self._load_stereo_crop(vp_i, start_sec)
                loaded_stems += 1
            elif name == "vocals" and (rec.get("vocal_pool") or self.shared_vocal_pool):
                # Online real studio dry vocal cross-mixing (deterministic when augment=False)
                r = val_rng if val_rng is not None else random
                vocal_candidates = rec.get("vocal_pool") or self.shared_vocal_pool
                vp = r.choice(vocal_candidates)
                if Path(vp).is_file():
                    stem_arr = self._load_stereo_crop(vp, 0.0)
                    rir = self._load_rir(rec.get("rirs") or self.shared_rirs, rng=val_rng)
                    if rir is not None and r.random() < 0.6:
                        stem_arr = _convolve_stereo_rir(stem_arr, rir, drr_db=r.uniform(6.0, 18.0))
                    loaded_stems += 1
                else:
                    stem_arr = np.zeros((2, self.chunk_samples), dtype=np.float32)
            else:
                stem_arr = np.zeros((2, self.chunk_samples), dtype=np.float32)
            targets.append(stem_arr)
            if name in hf_cutoffs_map and hf_cutoffs_map[name]:
                hf_vec[si] = float(hf_cutoffs_map[name])

        if loaded_stems == 0:
            raise RuntimeError(
                f"MSST '{self.mode}' item '{rec.get('song_id', idx)}' loaded zero target stems matching {self.stem_names} "
                f"(found stem keys: {sorted(stems_map.keys())})"
            )

        target_arr = np.stack(targets, axis=0)
        # ALWAYS reconstruct mix from augmented stems so Σ stems == mix is 100% exact!
        mix_arr = np.ascontiguousarray(target_arr.sum(axis=0), dtype=np.float32)
        if self.return_midi_targets:
            drum_ev, midi_dur_sec = _resolve_drum_midi_metadata(rec)
            if drum_ev:
                track_dur_sec: Optional[float] = None
                if midi_dur_sec is not None and loaded_stem_paths:
                    durs: list[float] = []
                    for sp in loaded_stem_paths:
                        nf, sr_i, _ = read_audio_info(sp)
                        if nf > 0 and sr_i > 0:
                            durs.append(float(nf) / float(sr_i))
                    if durs:
                        track_dur_sec = max(durs)
                on_arr, vel_arr, has_midi_ok = sanitize_drum_midi_targets(
                    drum_ev,
                    target_arr,
                    self.n_stft_frames,
                    crop_start_sec=start_sec,
                    chunk_sec=chunk_dur,
                    hop_length=self.hop_length,
                    sample_rate=self.sample_rate,
                    track_dur_sec=track_dur_sec,
                    midi_duration_sec=midi_dur_sec,
                )
                has_midi = 1 if has_midi_ok else 0
            else:
                on_arr = np.zeros((len(self.stem_names), self.n_stft_frames), dtype=np.float32)
                vel_arr = np.zeros((len(self.stem_names), self.n_stft_frames), dtype=np.float32)
                has_midi = 0
            return (
                torch.from_numpy(mix_arr),
                torch.from_numpy(target_arr),
                torch.from_numpy(hf_vec),
                torch.from_numpy(on_arr),
                torch.from_numpy(vel_arr),
                torch.tensor(has_midi, dtype=torch.bool),
            )
        return torch.from_numpy(mix_arr), torch.from_numpy(target_arr), torch.from_numpy(hf_vec)


# --- Held-Out Validation Metrics (cSDR, SI-SDR, MIMO Null, p-Centre Shift, Drum Onset F1) ---

def compute_sdr_db(est: np.ndarray, ref: np.ndarray, *, eps: float = 1e-8) -> float:
    ref_e = float(np.sum(ref.astype(np.float64) ** 2))
    if ref_e < 1e-7:
        return float("nan")
    err_e = float(np.sum((est.astype(np.float64) - ref.astype(np.float64)) ** 2))
    return float(10.0 * math.log10((ref_e + eps) / (err_e + eps)))


def compute_sisdr_db(est: np.ndarray, ref: np.ndarray, *, eps: float = 1e-8) -> float:
    r = ref.astype(np.float64).reshape(-1)
    e = est.astype(np.float64).reshape(-1)
    r_e = float(np.dot(r, r))
    if r_e < 1e-7:
        return float("nan")
    dot = float(np.dot(e, r))
    alpha = max(0.0, dot / (r_e + eps))
    proj = alpha * r
    noise = e - proj
    return float(10.0 * math.log10((float(np.dot(proj, proj)) + eps) / (float(np.dot(noise, noise)) + eps)))


def compute_pcentre_shift_ms(est: np.ndarray, ref: np.ndarray, *, sample_rate: int = 48000) -> float:
    """Measure average absolute perceptual p-centre transient timing drift in milliseconds."""
    hop = max(32, int(round(sample_rate * 0.005)))  # 5 ms envelope grid
    win = hop * 2
    r_m = ref.mean(axis=0) if ref.ndim == 2 else ref
    e_m = est.mean(axis=0) if est.ndim == 2 else est
    n = min(len(r_m), len(e_m))
    if n < win * 4:
        return 0.0
    rf = np.lib.stride_tricks.sliding_window_view(r_m[:n], win)[::hop]
    ef = np.lib.stride_tricks.sliding_window_view(e_m[:n], win)[::hop]
    r_att = np.maximum(0.0, np.diff(np.sqrt(np.mean(rf ** 2, axis=1) + 1e-8)))
    e_att = np.maximum(0.0, np.diff(np.sqrt(np.mean(ef ** 2, axis=1) + 1e-8)))
    peak_r = float(np.max(r_att))
    if peak_r < 1e-4:
        return 0.0
    # Cross-correlation lag around ±25 ms
    max_lag = 5
    best_lag = 0
    best_corr = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = r_att[: len(r_att) - lag], e_att[lag:]
        else:
            a, b = r_att[-lag:], e_att[: len(e_att) + lag]
        if a.size == 0:
            continue
        c = float(np.dot(a, b)) / (float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8)
        if c > best_corr:
            best_corr = c
            best_lag = lag
    return abs(best_lag) * 5.0


def evaluate_msst(
    model: BSRoFormerSeparator,
    val_loader: DataLoader,
    *,
    mode: str,
    device: str,
    max_batches: int = 64,
) -> dict[str, float]:
    """Run held-out song-level separation validation computing cSDR, SI-SDR, MIMO null, and drum metrics."""
    stem_names = MODE_STEMS[mode]
    model.eval()
    per_stem_sdr: dict[str, list[float]] = {n: [] for n in stem_names}
    per_stem_sisdr: dict[str, list[float]] = {n: [] for n in stem_names}
    mix_sisdr_in: list[float] = []
    mix_sdr_in: list[float] = []
    null_dbs: list[float] = []
    pcentre_shifts: list[float] = []
    onset_f1s: list[float] = []
    onset_eval_skipped_desynced = 0

    with torch.no_grad():
        for bi, batch in enumerate(val_loader):
            if bi >= max_batches:
                break
            mix_b, target_b, _hf_b = batch[0], batch[1], batch[2]
            midi_on_b = batch[3] if len(batch) >= 6 else None
            has_midi_b = batch[5] if len(batch) >= 6 else None
            mix_b = mix_b.to(device)
            use_amp = device.startswith("cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                if mode == "drum_kit" and getattr(model, "enable_onset_head", False):
                    pred_b, onset_logits_b, vel_pred_b = model.forward_with_onsets(mix_b)
                else:
                    pred_b = model(mix_b)
                    onset_logits_b = vel_pred_b = None
            pred_np = pred_b.float().cpu().numpy()
            tgt_np = target_b.float().cpu().numpy()
            mix_np = mix_b.float().cpu().numpy()
            if mode == "drum_kit" and onset_logits_b is not None:
                import mir_eval

                stem_on_ref: Optional[torch.Tensor] = None
                if midi_on_b is None or has_midi_b is None:
                    stem_on_ref, _ = build_drum_onset_targets_from_stems(
                        target_b, int(onset_logits_b.shape[-1]), hop_length=model.hop_length
                    )
                frame_sec = float(model.hop_length) / 48000.0
                min_gap_frames = max(1, int(round(0.045 / frame_sec)))
                for i in range(pred_np.shape[0]):
                    if midi_on_b is not None and has_midi_b is not None:
                        if not bool(has_midi_b[i]):
                            onset_eval_skipped_desynced += 1
                            continue
                        ref_grid = midi_on_b[i].detach().cpu().numpy()
                    else:
                        assert stem_on_ref is not None
                        ref_grid = stem_on_ref[i].detach().cpu().numpy()
                    pred_events = decode_neural_drum_onsets(
                        onset_logits_b[i],
                        vel_pred_b[i] if vel_pred_b is not None else None,
                        stem_names=stem_names,
                        sample_rate=48000,
                        hop_length=model.hop_length,
                    )
                    total_tp = 0
                    total_ref = 0
                    total_est = 0
                    for ki, piece in enumerate(stem_names):
                        if ki >= ref_grid.shape[0]:
                            break
                        ref_peaks = extract_peak_frames_1d(
                            ref_grid[ki], threshold=0.5, min_gap_frames=min_gap_frames
                        )
                        ref_times_k = ref_peaks.astype(np.float64) * frame_sec
                        est_times_k = np.array(
                            [e["time_sec"] for e in pred_events if e["piece"] == piece],
                            dtype=np.float64,
                        )
                        total_ref += int(ref_times_k.size)
                        total_est += int(est_times_k.size)
                        if ref_times_k.size > 0 and est_times_k.size > 0:
                            matched = mir_eval.util.match_events(ref_times_k, est_times_k, window=0.05)
                            total_tp += len(matched)
                    if total_ref == 0 and total_est == 0:
                        onset_f1s.append(1.0)
                    elif total_ref == 0 or total_est == 0:
                        onset_f1s.append(0.0)
                    else:
                        onset_f1s.append(float(2.0 * total_tp / float(total_ref + total_est)))
            for i in range(pred_np.shape[0]):
                for ki, name in enumerate(stem_names):
                    ref_energy = float(np.sum(tgt_np[i, ki].astype(np.float64) ** 2))
                    if ref_energy < 1e-7:
                        continue
                    sdr = compute_sdr_db(pred_np[i, ki], tgt_np[i, ki])
                    sisdr = compute_sisdr_db(pred_np[i, ki], tgt_np[i, ki])
                    if math.isfinite(sdr):
                        per_stem_sdr[name].append(sdr)
                    if math.isfinite(sisdr):
                        per_stem_sisdr[name].append(sisdr)
                    if mode == "drum_kit":
                        pc = compute_pcentre_shift_ms(pred_np[i, ki], tgt_np[i, ki])
                        if math.isfinite(pc):
                            pcentre_shifts.append(pc)
                if mode == "dereverb":
                    in_s = compute_sisdr_db(mix_np[i], tgt_np[i, 0])
                    if math.isfinite(in_s):
                        mix_sisdr_in.append(in_s)
                elif mode == "debleed":
                    in_sdr = compute_sdr_db(mix_np[i], tgt_np[i, 0])
                    if math.isfinite(in_sdr):
                        mix_sdr_in.append(in_sdr)
                if mode == "6stem":
                    # Measure true raw pre-Wiener mixture-consistency residual (NEVER tautological post-Wiener projection!)
                    raw_sum = pred_np[i].sum(axis=0, dtype=np.float64)
                    diff = raw_sum - mix_np[i].astype(np.float64)
                    mix_rms = float(np.sqrt(np.mean(mix_np[i].astype(np.float64) ** 2))) + 1e-12
                    diff_rms = float(np.sqrt(np.mean(diff ** 2)))
                    null_val = -140.0 if diff_rms <= 1e-12 else 20.0 * math.log10(diff_rms / mix_rms)
                    if math.isfinite(null_val):
                        null_dbs.append(null_val)

    metrics: dict[str, float] = {}
    stem_means: list[float] = []
    for name in stem_names:
        if per_stem_sdr[name]:
            m_sdr = float(np.median(per_stem_sdr[name]))
            if math.isfinite(m_sdr):
                metrics[f"{name}_sdr_db"] = round(m_sdr, 4)
                stem_means.append(m_sdr)
        if per_stem_sisdr[name]:
            m_sisdr = float(np.median(per_stem_sisdr[name]))
            if math.isfinite(m_sisdr):
                metrics[f"{name}_sisdr_db"] = round(m_sisdr, 4)
    if stem_means:
        mean_sdr = float(np.mean(stem_means))
        if math.isfinite(mean_sdr):
            metrics["mean_sdr_db"] = round(mean_sdr, 4)
    if null_dbs:
        metrics["mimo_null_db"] = round(float(np.median(null_dbs)), 2)
    if mode == "drum_kit" and pcentre_shifts:
        metrics["pcentre_shift_ms"] = round(float(np.mean(pcentre_shifts)), 3)
    if mode == "drum_kit" and onset_f1s:
        metrics["drum_onset_f1"] = round(float(np.mean(onset_f1s)), 4)
    if mode == "drum_kit" and onset_eval_skipped_desynced > 0:
        metrics["onset_eval_skipped_desynced"] = float(onset_eval_skipped_desynced)
    if mode == "dereverb" and "dry_sisdr_db" in metrics and mix_sisdr_in:
        metrics["sisdr_gain_db"] = round(metrics["dry_sisdr_db"] - float(np.median(mix_sisdr_in)), 4)
    if mode == "debleed" and "clean_sdr_db" in metrics and mix_sdr_in:
        metrics["sdr_gain_db"] = round(metrics["clean_sdr_db"] - float(np.median(mix_sdr_in)), 4)
    model.train()
    return metrics


def run_msst_backward_step(
    model: nn.Module,
    mix_b: torch.Tensor,
    target_b: torch.Tensor,
    *,
    mode: str,
    hf_b: Optional[torch.Tensor] = None,
    midi_on_b: Optional[torch.Tensor] = None,
    midi_vel_b: Optional[torch.Tensor] = None,
    has_midi_b: Optional[torch.Tensor] = None,
    do_mimo_2pass: bool = False,
    use_amp: bool = False,
) -> dict[str, float]:
    """Run one MSST forward/backward step, splitting 2-pass MIMO via DDP `no_sync()` to halve VRAM and avoid buffer version clashes."""
    is_drum_kit = mode == "drum_kit"
    enforce_sum = mode == "6stem"
    run_p2 = bool(do_mimo_2pass and enforce_sum)
    ddp_mod = model._orig_mod if hasattr(model, "_orig_mod") else model
    pass1_ctx = ddp_mod.no_sync() if (run_p2 and isinstance(ddp_mod, DDP)) else contextlib.nullcontext()

    with pass1_ctx:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            base = unwrap_model(model)
            if is_drum_kit:
                pred, onset_logits, vel_pred = model(mix_b, return_onsets=True)
            else:
                pred = model(mix_b)
                onset_logits = vel_pred = None
            onset_tgt = vel_tgt = None
            onset_valid_mask = None
            if is_drum_kit and onset_logits is not None:
                tf_len = int(onset_logits.shape[-1])
                if midi_on_b is not None and midi_vel_b is not None and has_midi_b is not None:
                    m_on = (
                        F.interpolate(midi_on_b, size=tf_len, mode="linear", align_corners=False)
                        if midi_on_b.shape[-1] != tf_len
                        else midi_on_b
                    )
                    m_vel = (
                        F.interpolate(midi_vel_b, size=tf_len, mode="linear", align_corners=False)
                        if midi_vel_b.shape[-1] != tf_len
                        else midi_vel_b
                    )
                    onset_tgt = m_on
                    vel_tgt = m_vel
                    onset_valid_mask = has_midi_b
                else:
                    onset_tgt, vel_tgt = build_drum_onset_targets_from_stems(
                        target_b, tf_len, hop_length=base.hop_length
                    )
            loss_p1, metrics = compute_mimo_separator_loss(
                pred,
                target_b,
                mix_b,
                enforce_mixture_sum=enforce_sum,
                sisdr_weight=0.1 if mode == "debleed" else 0.25,
                sdr_weight=0.5 if mode == "debleed" else 0.15,
                wav_weight=2.0 if mode == "debleed" else 1.0,
                drum_pcentre_weight=0.35 if is_drum_kit else 0.0,
                onset_logits=onset_logits,
                onset_targets=onset_tgt,
                velocity_pred=vel_pred,
                velocity_targets=vel_tgt,
                onset_weight=1.0 if is_drum_kit else 0.25,
                onset_valid_mask=onset_valid_mask,
                stem_hf_cutoffs=hf_b,
            )
        pred_detached = pred.detach() if run_p2 else None
        del pred, onset_logits, vel_pred
        loss_p1.backward()
        del loss_p1

    if run_p2 and pred_detached is not None:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            residual = mix_b - pred_detached.sum(dim=1)
            delta = model(residual)
            loss_p2, _ = compute_mimo_separator_loss(
                pred_detached + delta,
                target_b,
                mix_b,
                enforce_mixture_sum=True,
                stem_hf_cutoffs=hf_b,
            )
        (0.35 * loss_p2).backward()
        del pred_detached, residual, delta, loss_p2

    return metrics


def split_disjoint_aux_pool(
    paths: Sequence[str],
    *,
    explicit_val_paths: Sequence[str] = (),
    val_frac: float = 0.1,
    salt: str = "",
    group_by_parent: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Deterministically partition auxiliary RIR/vocal pools into strictly disjoint (train, val) tuples."""
    unique_all = list(dict.fromkeys(str(p) for p in paths if p))
    if explicit_val_paths:
        val_set = set(str(p) for p in explicit_val_paths if p)
        val_out = tuple(dict.fromkeys(str(p) for p in explicit_val_paths if p))
        train_out = tuple(p for p in unique_all if p not in val_set)
        return train_out, val_out
    if len(unique_all) < 2:
        return tuple(unique_all), ()

    groups: dict[str, list[str]] = {}
    for p in unique_all:
        key = Path(p).parent.name if group_by_parent and Path(p).parent.name else p
        groups.setdefault(key, []).append(p)
    if len(groups) < 2:
        groups = {p: [p] for p in unique_all}

    def _bucket_score(gkey: str) -> float:
        digest = hashlib.sha256(f"{salt}:{gkey}".encode("utf-8")).hexdigest()[:8]
        return int(digest, 16) / float(0xFFFFFFFF)

    ranked = sorted(groups.keys(), key=lambda g: (_bucket_score(g), g))
    val_keys = {g for g in ranked if _bucket_score(g) < val_frac}
    if not val_keys:
        val_keys = {ranked[0]}
    elif len(val_keys) == len(ranked):
        val_keys.remove(ranked[-1])

    train_out_l: list[str] = []
    val_out_l: list[str] = []
    for g in ranked:
        if g in val_keys:
            val_out_l.extend(groups[g])
        else:
            train_out_l.extend(groups[g])
    return tuple(train_out_l), tuple(val_out_l)


def _msst_item_identity_keys(rec: Mapping[str, Any]) -> set[str]:
    keys: set[str] = set()
    for field in ("song_id", "audio_path", "mix_path", "id"):
        val = rec.get(field)
        if isinstance(val, str) and val.strip():
            keys.add(f"{field}:{val.strip()}")
    return keys


def _assert_zero_msst_split_leakage(
    train_items: Sequence[Mapping[str, Any]],
    val_items: Sequence[Mapping[str, Any]],
    train_rirs: Sequence[str],
    val_rirs: Sequence[str],
    train_vocals: Sequence[str],
    val_vocals: Sequence[str],
) -> None:
    """Fail-closed check ensuring zero shared songs, RIRs, or vocals between train and val."""
    train_ids = {k for rec in train_items for k in _msst_item_identity_keys(rec)}
    val_ids = {k for rec in val_items for k in _msst_item_identity_keys(rec)}
    overlap_items = train_ids & val_ids
    if overlap_items:
        raise ValueError(f"MSST train/val song leakage detected: {sorted(overlap_items)[:5]}")
    overlap_rirs = set(train_rirs) & set(val_rirs)
    if overlap_rirs:
        raise ValueError(f"MSST train/val RIR leakage detected: {sorted(overlap_rirs)[:5]}")
    overlap_vocals = set(train_vocals) & set(val_vocals)
    if overlap_vocals:
        raise ValueError(f"MSST train/val vocal pool leakage detected: {sorted(overlap_vocals)[:5]}")


def _msst_checkpoint_score(mode: str, val_m: Mapping[str, float]) -> float:
    """Gate-aware checkpoint score: `+100.0` tier when ALL `MODE_QUALITY_GATES[mode]` pass, plus primary quality score."""
    if mode not in MODE_QUALITY_GATES:
        raise ValueError(f"Unsupported MSST mode for checkpoint scoring: {mode}")
    if mode == "drum_kit":
        mean_sdr = float(val_m.get("mean_sdr_db", float("nan")))
        if not math.isfinite(mean_sdr):
            return -1e9
        onset_f1 = float(val_m.get("drum_onset_f1", float("nan")))
        primary = mean_sdr + (10.0 * onset_f1 if math.isfinite(onset_f1) else 0.0)
    elif mode == "dereverb":
        primary = float(val_m.get("dry_sisdr_db", val_m.get("mean_sdr_db", float("nan"))))
        if not math.isfinite(primary):
            return -1e9
    elif mode == "debleed":
        primary = float(val_m.get("clean_sdr_db", val_m.get("mean_sdr_db", float("nan"))))
        if not math.isfinite(primary):
            return -1e9
    else:
        primary = float(val_m.get("mean_sdr_db", float("nan")))
        if not math.isfinite(primary):
            return -1e9

    gates = MODE_QUALITY_GATES[mode]
    passes_all = bool(gates)
    for key, (op, thr) in gates.items():
        if key not in val_m:
            passes_all = False
            break
        val = float(val_m[key])
        if not math.isfinite(val) or (op == "ge" and val < thr) or (op == "le" and val > thr):
            passes_all = False
            break
    return (100.0 if passes_all else 0.0) + primary


_ONSET_STEM_PROJ_KEYS: tuple[str, str] = ("onset_stem_proj.weight", "onset_stem_proj.bias")


def _load_msst_resume_state(
    raw_model: BSRoFormerSeparator,
    ema: ModelEMA,
    optim: torch.optim.Optimizer,
    sched: Any,
    ckpt: Mapping[str, Any],
    *,
    is_main: bool,
    mode: str,
    best_ckpt: Optional[Path] = None,
) -> tuple[int, float]:
    """Load MSST resume checkpoint strictly, or perform one-time zero-init `onset_stem_proj` warm-resume."""
    ckpt_model = ckpt.get("model")
    if not isinstance(ckpt_model, Mapping):
        raise RuntimeError(f"[retrain-msst:{mode}] Resume checkpoint missing valid 'model' state_dict")

    expected_keys = set(raw_model.state_dict().keys())
    ckpt_keys = set(ckpt_model.keys())
    missing = expected_keys - ckpt_keys
    unexpected = ckpt_keys - expected_keys

    if not missing and not unexpected:
        raw_model.load_state_dict(ckpt_model, strict=True)
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        if "optim" in ckpt:
            optim.load_state_dict(ckpt["optim"])
        if "sched" in ckpt:
            sched.load_state_dict(ckpt["sched"])
        step = int(ckpt.get("step", 0))
        best_score = float(ckpt.get("best_score", -1e9))
        return step, best_score

    if (
        raw_model.enable_onset_head
        and raw_model.onset_stem_proj is not None
        and missing == set(_ONSET_STEM_PROJ_KEYS)
        and not unexpected
    ):
        incompatible = raw_model.load_state_dict(ckpt_model, strict=False)
        if set(incompatible.missing_keys) != set(_ONSET_STEM_PROJ_KEYS) or incompatible.unexpected_keys:
            raise RuntimeError(
                f"[retrain-msst:{mode}] Unexpected state_dict mismatch during onset_stem_proj warm-resume: "
                f"missing={sorted(incompatible.missing_keys)} unexpected={sorted(incompatible.unexpected_keys)}"
            )
        nn.init.zeros_(raw_model.onset_stem_proj.weight)
        nn.init.zeros_(raw_model.onset_stem_proj.bias)

        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        raw_sd = raw_model.state_dict()
        for key in _ONSET_STEM_PROJ_KEYS:
            target_dev = ema.shadow[key].device if key in ema.shadow else raw_sd[key].device
            ema.shadow[key] = raw_sd[key].detach().to(device=target_dev, dtype=torch.float32).clone()

        preserved_params = 0
        if "optim" in ckpt:
            named_params = list(raw_model.named_parameters())
            if [name for name, _ in named_params[-2:]] != list(_ONSET_STEM_PROJ_KEYS):
                raise RuntimeError(
                    f"[retrain-msst:{mode}] Expected last two model parameters to be {list(_ONSET_STEM_PROJ_KEYS)}, "
                    f"got {[name for name, _ in named_params[-2:]]}"
                )
            old_opt = ckpt["optim"]
            old_groups = old_opt.get("param_groups") if isinstance(old_opt, Mapping) else None
            if not isinstance(old_groups, list) or len(old_groups) != 1 or len(optim.param_groups) != 1:
                raise RuntimeError(
                    f"[retrain-msst:{mode}] Cannot warm-resume AdamW state: expected single param_group, "
                    f"got ckpt={len(old_groups) if isinstance(old_groups, list) else None} cur={len(optim.param_groups)}"
                )
            old_group = old_groups[0]
            cur_params = optim.param_groups[0]["params"]
            n_cur = len(cur_params)
            n_old = n_cur - len(_ONSET_STEM_PROJ_KEYS)
            old_param_ids = list(old_group.get("params") or ())
            if len(old_param_ids) != n_old or old_param_ids != list(range(n_old)):
                raise RuntimeError(
                    f"[retrain-msst:{mode}] Cannot warm-resume AdamW state: expected {n_old} contiguous old params, "
                    f"got {len(old_param_ids)}"
                )
            old_state_map = old_opt.get("state") or {}
            extra_opt_keys = set(old_state_map.keys()) - set(range(n_old))
            if extra_opt_keys:
                raise RuntimeError(
                    f"[retrain-msst:{mode}] Unexpected AdamW state indices in pre-upgrade checkpoint: {sorted(extra_opt_keys)[:5]}"
                )
            merged_state = {i: old_state_map[i] for i in range(n_old) if i in old_state_map}
            merged_group = {**old_group, "params": list(range(n_cur))}
            optim.load_state_dict({"state": merged_state, "param_groups": [merged_group]})
            preserved_params = len(merged_state)

        if "sched" in ckpt:
            sched.load_state_dict(ckpt["sched"])

        step = int(ckpt.get("step", 0))
        best_score = -1e9
        if is_main and best_ckpt is not None and best_ckpt.is_file():
            best_ckpt.unlink()
        if is_main:
            print(
                f"[retrain-msst:{mode}] Warm-resumed pre-onset_stem_proj checkpoint at step {step} "
                f"(preserved {preserved_params} AdamW states, zero-init onset_stem_proj, reset best_score=-1e9)",
                flush=True,
            )
        return step, best_score

    raise RuntimeError(
        f"[retrain-msst:{mode}] Incompatible checkpoint state_dict: "
        f"missing={sorted(missing)} unexpected={sorted(unexpected)}"
    )


def train_msst(
    *,
    mode: str,
    manifest_path: Path,
    out_dir: Path,
    bucket: Any = None,
    gcs_prefix: str = "cleanroom/msst",
    publish_prefix: str = "msst",
    steps: int = 300000,
    batch_size: int = 16,
    lr: float = 3e-4,
    warmup_steps: int = 2000,
    ema_decay: float = 0.999,
    mimo_2pass_prob: float = 0.4,
    save_every: int = 2000,
    eval_every: int = 5000,
    max_wall_sec: int = DEFAULT_MAX_WALL_SEC,
    dim: Optional[int] = None,
    depth: Optional[int] = None,
    heads: Optional[int] = None,
    ff_mult: Optional[int] = None,
    max_bands: Optional[int] = None,
    chunk_sec: float = 8.0,
    grad_checkpoint: bool = True,
    enforce_quality_gates: bool = True,
    device: Optional[str] = None,
) -> dict[str, Any]:
    if mode not in MODE_STEMS:
        raise ValueError(f"Unsupported MSST retrain mode: {mode}")
    configure_blackwell_runtime()
    rank, local_rank, world_size = init_ddp()
    is_main = rank == 0

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prov = validate_corpus_provenance(manifest)
    # Unconditional Gate 4 manifest validation (zero bypasses)
    validate_manifest_for_target(manifest, target=mode)
    train_items = list(manifest.get("train") or [])
    val_items = list(manifest.get("val") or [])
    if not train_items:
        raise RuntimeError(f"No train items in clean-room manifest: {manifest_path}")

    arch = MODE_ARCH_DEFAULTS[mode]
    m_dim = int(dim if dim is not None else arch["dim"])
    m_depth = int(depth if depth is not None else arch["depth"])
    m_heads = int(heads if heads is not None else arch["heads"])
    m_ff = int(ff_mult if ff_mult is not None else arch["ff_mult"])
    m_bands = int(max_bands if max_bands is not None else arch["max_bands"])

    stem_names = MODE_STEMS[mode]
    model_id, out_filename = MODE_MODEL_IDS[mode]
    dev = device or (f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    is_drum_kit = mode == "drum_kit"

    raw_model = BSRoFormerSeparator(
        n_stems=len(stem_names),
        dim=m_dim,
        depth=m_depth,
        heads=m_heads,
        ff_mult=m_ff,
        max_bands=m_bands,
        chunk_samples=int(round(chunk_sec * 48000)),
        enable_onset_head=is_drum_kit,
        grad_checkpoint=grad_checkpoint,
    ).to(dev)
    ema = ModelEMA(raw_model, decay=ema_decay)

    model: nn.Module = raw_model
    if world_size > 1:
        model = DDP(
            model,
            device_ids=[local_rank] if dev.startswith("cuda") else None,
            broadcast_buffers=False,
        )
    model = maybe_compile_model(model)

    optim = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=1e-4)
    sched = build_warmup_cosine_scheduler(optim, warmup_steps=warmup_steps, total_steps=steps, min_lr_ratio=0.02)

    local_ckpt = out_dir / "latest_ckpt.pt"
    best_ckpt = out_dir / "best_ckpt.pt"
    step = 0
    best_score = -1e9
    ckpt = ddp_restore_resume_checkpoint(bucket, f"{gcs_prefix}/{mode}", local_ckpt, is_main=is_main, world_size=world_size)
    if ckpt is not None:
        unwrap_model(model).load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        if "optim" in ckpt:
            optim.load_state_dict(ckpt["optim"])
        if "sched" in ckpt:
            sched.load_state_dict(ckpt["sched"])
        step = int(ckpt.get("step", 0))
        best_score = float(ckpt.get("best_score", -1e9))
        if is_main:
            print(f"[retrain-msst:{mode}] Resumed from step {step}/{steps} (best={best_score:.3f})", flush=True)

    raw_rirs = tuple(manifest.get("rirs") or ())
    raw_val_rirs = tuple(manifest.get("val_rirs") or ())
    raw_vocals = tuple(manifest.get("vocal_pool") or ())
    raw_val_vocals = tuple(manifest.get("val_vocal_pool") or ())
    train_rirs, val_rirs = split_disjoint_aux_pool(
        raw_rirs,
        explicit_val_paths=raw_val_rirs,
        val_frac=0.1,
        salt=f"msst:{mode}:rir",
        group_by_parent=False,
    )
    train_vocals, val_vocals = split_disjoint_aux_pool(
        raw_vocals,
        explicit_val_paths=raw_val_vocals,
        val_frac=0.1,
        salt=f"msst:{mode}:vocal",
        group_by_parent=True,
    )
    _assert_zero_msst_split_leakage(train_items, val_items, train_rirs, val_rirs, train_vocals, val_vocals)
    validate_msst_manifest_items(
        train_items,
        mode=mode,
        stem_names=stem_names,
        shared_vocal_pool=train_vocals,
        require_distinct_stems=2 if is_drum_kit else 1,
    )
    if val_items:
        validate_msst_manifest_items(
            val_items,
            mode=mode,
            stem_names=stem_names,
            shared_vocal_pool=val_vocals,
            require_distinct_stems=2 if is_drum_kit else 1,
        )
    train_ds = MultitrackStemDataset(
        train_items,
        stem_names,
        mode=mode,
        chunk_sec=chunk_sec,
        hop_length=raw_model.hop_length,
        augment=True,
        return_midi_targets=is_drum_kit,
        shared_rirs=train_rirs,
        shared_vocal_pool=train_vocals,
    )
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    num_workers = resolve_num_workers(dev, default_cap=8)
    loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, max(1, len(train_ds))),
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=dev.startswith("cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )
    val_eval_items = sorted(
        val_items,
        key=lambda rec: (str(rec.get("song_id") or ""), str(rec.get("audio_path") or ""), str(rec.get("id") or "")),
    )
    if len(val_eval_items) > 1:
        random.Random(42).shuffle(val_eval_items)
    val_loader = (
        DataLoader(
            MultitrackStemDataset(
                val_eval_items,
                stem_names,
                mode=mode,
                chunk_sec=chunk_sec,
                hop_length=raw_model.hop_length,
                augment=False,
                return_midi_targets=is_drum_kit,
                shared_rirs=val_rirs,
                shared_vocal_pool=val_vocals,
            ),
            batch_size=min(4, max(1, len(val_eval_items))),
            shuffle=False,
            num_workers=(2 if dev.startswith("cuda") else 0),
        )
        if val_eval_items
        else None
    )

    budget = SliceBudget(max_wall_sec=max_wall_sec, enable_spot_watchdog=is_main)
    budget.install_signal_handlers()
    syncer = MilestoneSyncer(bucket=bucket, out_dir=out_dir, gcs_prefix=f"{gcs_prefix}/{mode}") if is_main else None
    if syncer is not None:
        syncer.start()

    enforce_sum = mode == "6stem"
    handed_off = False
    last_metrics: dict[str, float] = {}
    last_val_metrics: dict[str, float] = {}
    epoch = 0
    t_log = time.monotonic()
    steps_since_log = 0
    if is_main:
        print(
            f"[retrain-msst:{mode}] Starting BS-RoFormer training: dim={m_dim} depth={m_depth} bands={m_bands} "
            f"train={len(train_items)} val={len(val_items)} train_rirs={len(train_rirs)} val_rirs={len(val_rirs)} "
            f"step={step}/{steps} batch_size={batch_size} grad_checkpoint={grad_checkpoint} device={dev}",
            flush=True,
        )
    try:
        model.train()
        while step < steps:
            if sampler is not None:
                sampler.set_epoch(epoch)
            epoch += 1
            for batch in loader:
                if step >= steps:
                    break
                if budget.should_stop(world_size=world_size, device=dev):
                    ddp_save_checkpoint_atomic(
                        lambda: {
                            "step": step,
                            "best_score": best_score,
                            "model": unwrap_model(model).state_dict(),
                            "ema": ema.state_dict(),
                            "optim": optim.state_dict(),
                            "sched": sched.state_dict(),
                        },
                        local_ckpt,
                        is_main=is_main,
                        world_size=world_size,
                    )
                    handed_off = True
                    break
                mix_b = batch[0].to(dev, non_blocking=True)
                target_b = batch[1].to(dev, non_blocking=True)
                hf_b = batch[2].to(dev, non_blocking=True)
                midi_on_b = batch[3].to(dev, non_blocking=True) if len(batch) >= 6 else None
                midi_vel_b = batch[4].to(dev, non_blocking=True) if len(batch) >= 6 else None
                has_midi_b = batch[5].to(dev, non_blocking=True) if len(batch) >= 6 else None
                optim.zero_grad(set_to_none=True)
                use_amp = dev.startswith("cuda")
                # Sony MIMO 2-pass neural residual refinement training (deterministic per-step seed for DDP parity)
                step_mimo_rng = random.Random(step * 2654435761 + 0x9E3779B9)
                do_mimo_2pass = bool(enforce_sum and mimo_2pass_prob > 0.0 and step_mimo_rng.random() < mimo_2pass_prob)
                last_metrics = run_msst_backward_step(
                    model,
                    mix_b,
                    target_b,
                    mode=mode,
                    hf_b=hf_b,
                    midi_on_b=midi_on_b,
                    midi_vel_b=midi_vel_b,
                    has_midi_b=has_midi_b,
                    do_mimo_2pass=do_mimo_2pass,
                    use_amp=use_amp,
                )
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optim.step()
                sched.step()
                ema.update(model)
                step += 1
                steps_since_log += 1

                if is_main and (step in (1, 10) or step % 25 == 0):
                    dt = max(time.monotonic() - t_log, 1e-6)
                    sps = steps_since_log / dt
                    mem_gb = (torch.cuda.memory_allocated(dev) / (1024 ** 3)) if dev.startswith("cuda") else 0.0
                    cur_lr = float(optim.param_groups[0]["lr"])
                    print(
                        f"[retrain-msst:{mode}] step={step}/{steps} loss={last_metrics.get('loss_total', 0.0):.4f} "
                        f"wav={last_metrics.get('loss_wav', 0.0):.4f} stft={last_metrics.get('loss_stft', 0.0):.4f} "
                        f"sisdr={last_metrics.get('loss_sisdr', 0.0):.4f} lr={cur_lr:.2e} "
                        f"steps/s={sps:.2f} vram_gb={mem_gb:.2f}",
                        flush=True,
                    )
                    t_log = time.monotonic()
                    steps_since_log = 0

                if step == 250 or step % save_every == 0 or step == steps:
                    ddp_save_checkpoint_atomic(
                        lambda: {
                            "step": step,
                            "best_score": best_score,
                            "model": unwrap_model(model).state_dict(),
                            "ema": ema.state_dict(),
                            "optim": optim.state_dict(),
                            "sched": sched.state_dict(),
                        },
                        local_ckpt,
                        is_main=is_main,
                        world_size=world_size,
                    )
                if step % eval_every == 0 or step == steps:
                    if is_main:
                        val_m: dict[str, float] = {}
                        if val_loader is not None:
                            eval_net = ema.clone_eval_model(model).to(dev)
                            val_m = evaluate_msst(eval_net, val_loader, mode=mode, device=dev)
                            last_val_metrics = val_m
                            primary_key = "mean_sdr_db" if mode in ("6stem", "drum_kit") else ("dry_sisdr_db" if mode == "dereverb" else "clean_sdr_db")
                            score = float(val_m.get(primary_key, -1e9))
                            if score > best_score:
                                best_score = score
                                save_checkpoint_atomic(
                                    {"step": step, "best_score": best_score, "model": eval_net.state_dict(), "val_metrics": val_m},
                                    best_ckpt,
                                )
                            del eval_net
                        append_eval_history(out_dir, {"mode": mode, "step": step, **last_metrics, **{f"val_{k}": v for k, v in val_m.items()}})
                        print(f"[retrain-msst:{mode}] eval step={step}/{steps} metrics={val_m}", flush=True)
                    ddp_barrier(world_size)
            if handed_off:
                break
    finally:
        budget.stop_watchdog()
        if syncer is not None:
            syncer.stop_and_flush()
        cleanup_ddp()

    if handed_off:
        print(f"[retrain-msst:{mode}] Clean slice/preemption handoff at step {step}; exiting {EXIT_CODE_RESUME}", flush=True)
        sys.exit(EXIT_CODE_RESUME)

    if not is_main:
        return {}

    from safetensors.torch import save_file

    export_net = ema.clone_eval_model(model).cpu()
    if best_ckpt.is_file():
        best_state = load_checkpoint_safe(best_ckpt)
        if best_state is not None and "model" in best_state:
            export_net.load_state_dict(best_state["model"], strict=True)
            if isinstance(best_state.get("val_metrics"), dict):
                last_val_metrics = best_state["val_metrics"]

    export_path = out_dir / out_filename
    save_file({k: v.detach().cpu().contiguous() for k, v in export_net.state_dict().items()}, str(export_path))
    arch_path = export_path.with_suffix(".json")
    arch_path.write_text(
        json.dumps(
            {
                "architecture": "BSRoFormerSeparator",
                "mode": mode,
                "stems": list(stem_names),
                "n_fft": export_net.n_fft,
                "hop_length": export_net.hop_length,
                "dim": export_net.dim,
                "depth": export_net.depth,
                "heads": export_net.heads,
                "ff_mult": export_net.ff_mult,
                "max_bands": export_net.max_bands,
                "mask_glu": True,
                "band_widths": list(export_net.band_widths),
                "chunk_samples": export_net.chunk_samples,
                "enable_onset_head": export_net.enable_onset_head,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return publish_clean_artifact_bundle(
        bucket=bucket,
        out_dir=out_dir,
        gcs_prefix=f"{publish_prefix.strip('/')}/{mode}",
        model_id=model_id,
        primary_file=export_path,
        extra_files=(arch_path,),
        repo_url="https://github.com/ZFTurbo/Music-Source-Separation-Training",
        training_data_audit=prov["audit_tag"],
        metrics=last_val_metrics if last_val_metrics else None,
        quality_gates=MODE_QUALITY_GATES[mode] if enforce_quality_gates else None,
    )


def _env_grad_checkpoint_default() -> bool:
    raw = os.environ.get("RETRAIN_GRAD_CHECKPOINT")
    if raw is None or not raw.strip():
        return True
    val = raw.strip().lower()
    if val in ("0", "false", "no", "off"):
        return False
    if val in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"Invalid RETRAIN_GRAD_CHECKPOINT value: {raw!r} (expected 0/1/true/false)")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gate 4 Clean-Room Frontier BSRoFormer MSST/MIMO Separator Trainer.")
    parser.add_argument("--mode", choices=sorted(MODE_STEMS.keys()), default=os.environ.get("RETRAIN_MSST_MODE", "6stem"))
    parser.add_argument("--bucket", type=str, default=resolve_gcs_bucket())
    parser.add_argument("--gcs-prefix", type=str, default=os.environ.get("RETRAIN_GCS_PREFIX", "cleanroom/msst"))
    parser.add_argument("--publish-prefix", type=str, default=os.environ.get("RETRAIN_PUBLISH_PREFIX", "msst"))
    parser.add_argument("--gcs-mount", type=Path, default=Path(os.environ.get("GCS_MOUNT_DIR", "/mnt/gcs")))
    parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get("RETRAIN_WORK_DIR", "/mnt/nvme/cleanroom-msst")))
    parser.add_argument("--steps", type=int, default=int(os.environ.get("PRETRAIN_STEPS", "300000")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("PRETRAIN_BATCH_SIZE", "16")))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("PRETRAIN_LR", "3e-4")))
    parser.add_argument("--warmup-steps", type=int, default=int(os.environ.get("PRETRAIN_WARMUP_STEPS", "2000")))
    parser.add_argument("--save-every", type=int, default=int(os.environ.get("PRETRAIN_SAVE_EVERY", "2000")))
    parser.add_argument("--eval-every", type=int, default=int(os.environ.get("PRETRAIN_EVAL_EVERY", "5000")))
    parser.add_argument("--max-wall-sec", type=int, default=int(os.environ.get("PRETRAIN_MAX_WALL_SEC", "0")))
    parser.add_argument(
        "--grad-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=_env_grad_checkpoint_default(),
        help="Enable activation gradient checkpointing in BSRoFormer layers (disable via --no-grad-checkpoint or RETRAIN_GRAD_CHECKPOINT=0).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)

    from google.cloud import storage

    bucket = storage.Client().bucket(args.bucket) if args.bucket else None
    prepared_root = resolve_prepared_root(args.gcs_mount, args.work_dir, f"{args.gcs_prefix}/{args.mode}/prepared")
    train_msst(
        mode=args.mode,
        manifest_path=prepared_root / "manifest.json",
        out_dir=args.work_dir / "checkpoints" / args.mode,
        bucket=bucket,
        gcs_prefix=args.gcs_prefix,
        publish_prefix=args.publish_prefix,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        save_every=args.save_every,
        eval_every=args.eval_every,
        max_wall_sec=args.max_wall_sec,
        grad_checkpoint=args.grad_checkpoint,
    )


if __name__ == "__main__":
    main()
