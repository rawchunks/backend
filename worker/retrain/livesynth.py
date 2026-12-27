"""Gate 4 Clean-Room Frontier `LiveSynth` (190M BF16 Causal Transformer + Vocos VAE, arXiv:2610.13054).

Trains a zero-shot streaming neural instrument cloner (`livesynth-clean`, MIT) strictly on
commercial-clean multi-instrument corpora (`SPDMX`, `NSynth`, consented studio stems —
ZERO Slakh2100, ZERO Lakh MIDI, ZERO MAESTRO, ZERO NC/SA/ND data):
  - `VocosAudioVAE`: 48 kHz continuous latent audio autoencoder (`latent_dim=64`, `hop=960` = exact
    50 Hz frame rate) with ConvNeXt-1D + direct magnitude/unit-phase ISTFT synthesis (zero checkerboard!)
  - `TimbreReferenceEncoder`: encodes any 3-second 48 kHz found-sound clip into 16 timbre
    cross-attention tokens + 256-d L2-normalized timbre identity embedding
  - Strictly causal 190M BF16 Rectified-Flow Transformer (`dim=1024, depth=12, heads=16`) with
    causal RoPE self-attention (FlashAttention-2 native), timbre cross-attention, flow-time AdaLN,
    and continuous MIDI/MPE conditioning (`[pitch_norm, velocity, pitch_bend, pressure, slide, gate]`)
  - Joint Rectified-Flow velocity matching + multi-resolution STFT waveform loss + timbre cosine loss
  - Held-out unseen-instrument validation, strict causality check, EMA (`0.999`), DDP (`torchrun`),
    Spot watchdog, and fail-closed promotion gates
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Optional, Sequence

import numpy as np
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

SYNTH_SR = 48000
SYNTH_N_FFT = 2048
SYNTH_HOP = 960  # exact 50 Hz latent frame rate at 48 kHz
SYNTH_FPS = SYNTH_SR / float(SYNTH_HOP)
LATENT_DIM = 64
MPE_DIM = 6  # [pitch_norm, velocity, pitch_bend_semi, pressure, slide_cc74, active_gate]
TIMBRE_EMB_DIM = 256
VAE_FREE_BITS = 0.25
TIMBRE_TEMPERATURE = 0.07

ONE_OCTAVE_MAX_SEMITONES = 12
ONE_OCTAVE_MAX_VELOCITY_DIFF = 25
ONE_OCTAVE_MIN_PITCH = 36
ONE_OCTAVE_MAX_PITCH = 96
MIN_ONE_OCTAVE_EVAL_PAIRS = 64

LIVESYNTH_QUALITY_GATES: dict[str, tuple[str, float]] = {
    "synth_mrstft_l1": ("le", 0.85),
    "mrstft_l1": ("le", 0.50),
    "same_inst_cos": ("ge", 0.65),
    "same_inst_cos_1oct": ("ge", 0.62),
    "diff_inst_cos": ("le", 0.15),
    "timbre_margin": ("ge", 0.55),
    "roc_auc": ("ge", 0.92),
    "z1_std": ("ge", 0.50),
    "causality_max_diff": ("le", 1e-4),
}


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype)
        return x * inv * self.weight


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
        x1, x2 = x[..., :half], x[..., half : 2 * half]
        y = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return torch.cat([y, x[..., 2 * half :]], dim=-1) if head_dim > 2 * half else y

    return _rot(q), _rot(k)


class _VocosConvNeXtBlock(nn.Module):
    """Vocos ConvNeXt-1D backbone block (k=7 depthwise + inverted bottleneck + residual gamma)."""

    def __init__(self, dim: int, *, kernel_size: int = 7, expand: int = 3) -> None:
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * expand)
        self.pw2 = nn.Linear(dim * expand, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        h = self.dw(x).transpose(1, 2)
        h = self.pw2(F.gelu(self.pw1(self.norm(h)))) * self.gamma
        return x + h.transpose(1, 2)


class VocosAudioVAE(nn.Module):
    """48 kHz Continuous Latent Audio VAE (`latent_dim=64`, 50 Hz) with Vocos ConvNeXt + direct ISTFT head."""

    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        hidden_dim: int = 384,
        n_fft: int = SYNTH_N_FFT,
        hop_length: int = SYNTH_HOP,
        enc_layers: int = 3,
        dec_layers: int = 5,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_bins = self.n_fft // 2 + 1
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)

        self.enc_in = nn.Conv1d(self.n_bins * 2, self.hidden_dim, kernel_size=5, padding=2)
        self.enc_blocks = nn.Sequential(*[_VocosConvNeXtBlock(self.hidden_dim) for _ in range(enc_layers)])
        self.enc_norm = nn.LayerNorm(self.hidden_dim)
        self.enc_mu = nn.Linear(self.hidden_dim, self.latent_dim)
        self.enc_logvar = nn.Linear(self.hidden_dim, self.latent_dim)

        self.dec_in = nn.Conv1d(self.latent_dim, self.hidden_dim, kernel_size=5, padding=2)
        self.dec_blocks = nn.Sequential(*[_VocosConvNeXtBlock(self.hidden_dim) for _ in range(dec_layers)])
        self.dec_norm = nn.LayerNorm(self.hidden_dim)
        self.istft_head = nn.Linear(self.hidden_dim, self.n_bins * 3)  # [log_mag, cos_phase, sin_phase]

    def encode(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # wav: [B, T] -> (z, mu, logvar) each [B, Tf, latent_dim]
        win = self.window.to(device=wav.device, dtype=torch.float32)
        spec = torch.stft(wav.float(), n_fft=self.n_fft, hop_length=self.hop_length, window=win, return_complex=True)
        ri = torch.cat([spec.real, spec.imag], dim=1).to(wav.dtype)  # [B, 2*F, Tf]
        h = self.enc_norm(self.enc_blocks(self.enc_in(ri)).transpose(1, 2))
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h).clamp(-8.0, 4.0)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        return z, mu, logvar

    def decode(self, z: torch.Tensor, *, length: Optional[int] = None) -> torch.Tensor:
        # z: [B, Tf, latent_dim] -> wav: [B, T]
        h = self.dec_norm(self.dec_blocks(self.dec_in(z.transpose(1, 2))).transpose(1, 2))
        out = self.istft_head(h).transpose(1, 2).float()  # [B, 3*F, Tf]
        log_mag, p_cos, p_sin = out.chunk(3, dim=1)
        mag = torch.exp(log_mag.clamp(-10.0, 5.0))
        norm = torch.sqrt(p_cos * p_cos + p_sin * p_sin + 1e-8)
        spec = torch.complex(mag * (p_cos / norm), mag * (p_sin / norm))
        win = self.window.to(device=z.device, dtype=torch.float32)
        return torch.istft(spec, n_fft=self.n_fft, hop_length=self.hop_length, window=win, length=length)


class TimbreReferenceEncoder(nn.Module):
    """Encodes a 3-second reference clip into 16 timbre cross-attention tokens + 256-d timbre embedding."""

    def __init__(self, latent_dim: int = LATENT_DIM, model_dim: int = 1024, n_tokens: int = 16) -> None:
        super().__init__()
        self.n_tokens = int(n_tokens)
        mid = max(128, model_dim // 2)
        self.net = nn.Sequential(
            nn.Conv1d(latent_dim, mid, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(mid, model_dim, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(model_dim, model_dim, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.norm = _RMSNorm(model_dim)
        self.emb_proj = nn.Linear(model_dim, TIMBRE_EMB_DIM)

    def forward(self, ref_z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # ref_z: [B, Tr, latent_dim] -> (tokens [B, n_tokens, model_dim], emb [B, 256])
        h = self.net(ref_z.transpose(1, 2))
        tokens = self.norm(F.adaptive_avg_pool1d(h, self.n_tokens).transpose(1, 2))
        emb = F.normalize(self.emb_proj(tokens.mean(dim=1)), p=2, dim=-1)
        return tokens, emb


class _CausalCrossAttnBlock(nn.Module):
    """Strictly causal RoPE self-attention + timbre cross-attention + flow-time AdaLN + SwiGLU FFN."""

    def __init__(self, dim: int, heads: int = 16, ff_mult: float = 2.0) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.norm1 = _RMSNorm(self.dim)
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=False)
        self.o_self = nn.Linear(self.dim, self.dim, bias=False)

        self.norm_cross = _RMSNorm(self.dim)
        self.q_cross = nn.Linear(self.dim, self.dim, bias=False)
        self.kv_cross = nn.Linear(self.dim, self.dim * 2, bias=False)
        self.o_cross = nn.Linear(self.dim, self.dim, bias=False)

        self.norm2 = _RMSNorm(self.dim)
        hidden = max(64, int(round(self.dim * float(ff_mult))))
        self.ff_in = nn.Linear(self.dim, hidden * 2, bias=False)
        self.ff_out = nn.Linear(hidden, self.dim, bias=False)
        self.ada_proj = nn.Linear(self.dim, self.dim * 2)
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)

    def forward(self, x: torch.Tensor, timbre_tokens: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        scale, shift = self.ada_proj(t_emb).unsqueeze(1).chunk(2, dim=-1)
        h1 = self.norm1(x) * (1.0 + scale) + shift
        qkv = self.qkv(h1).reshape(b, t, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = _apply_rope_1d(qkv[0], qkv[1])
        attn_self = F.scaled_dot_product_attention(q, k, qkv[2], is_causal=True)
        x = x + self.o_self(attn_self.transpose(1, 2).reshape(b, t, d))

        q_c = self.q_cross(self.norm_cross(x)).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        kv_c = self.kv_cross(timbre_tokens).reshape(b, timbre_tokens.shape[1], 2, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attn_c = F.scaled_dot_product_attention(q_c, kv_c[0], kv_c[1], is_causal=False)
        x = x + self.o_cross(attn_c.transpose(1, 2).reshape(b, t, d))

        u, gate = self.ff_in(self.norm2(x)).chunk(2, dim=-1)
        return x + self.ff_out(u * F.silu(gate))


class LiveSynthModel(nn.Module):
    """Flagship ~190M BF16 Causal Transformer + Vocos Audio VAE (`arXiv:2610.13054`) for zero-shot instrument cloning."""

    def __init__(
        self,
        *,
        latent_dim: int = LATENT_DIM,
        dim: int = 1024,
        depth: int = 12,
        heads: int = 16,
        ff_mult: float = 2.0,
        vae_hidden: int = 384,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.dim = int(dim)
        self.depth = int(depth)
        self.heads = int(heads)
        self.ff_mult = float(ff_mult)
        self.vae_hidden = int(vae_hidden)
        self.grad_checkpoint = bool(grad_checkpoint)

        self.vae = VocosAudioVAE(latent_dim=self.latent_dim, hidden_dim=self.vae_hidden)
        self.timbre_encoder = TimbreReferenceEncoder(latent_dim=self.latent_dim, model_dim=self.dim)
        self.in_proj = nn.Linear(self.latent_dim + MPE_DIM, self.dim)
        self.time_mlp = nn.Sequential(nn.Linear(1, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim))
        self.blocks = nn.ModuleList(
            [_CausalCrossAttnBlock(self.dim, heads=self.heads, ff_mult=self.ff_mult) for _ in range(self.depth)]
        )
        self.final_norm = _RMSNorm(self.dim)
        self.vel_head = nn.Linear(self.dim, self.latent_dim)
        self.register_buffer("latent_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("latent_scale_initialized", torch.zeros((), dtype=torch.bool))

    def _get_latent_scale(
        self,
        z_detached: Optional[torch.Tensor] = None,
        *,
        ema_decay: float = 0.99,
    ) -> torch.Tensor:
        """Maintain EMA unit-variance latent scale so flow-matching targets match N(0, I) noise."""
        if self.training and z_detached is not None:
            with torch.no_grad():
                batch_std = z_detached.float().std().clamp(min=1e-2, max=1e2)
                if not bool(self.latent_scale_initialized.item()):
                    self.latent_scale.copy_(batch_std)
                    self.latent_scale_initialized.fill_(True)
                else:
                    self.latent_scale.mul_(ema_decay).add_(batch_std * (1.0 - ema_decay))
        return self.latent_scale.clamp(min=1e-2)

    def predict_velocity(
        self,
        z_t: torch.Tensor,
        mpe_cond: torch.Tensor,
        timbre_tokens: torch.Tensor,
        flow_t: torch.Tensor,
    ) -> torch.Tensor:
        """Strictly causal rectified-flow velocity predictor `v_theta(z_t, t | mpe, timbre)`."""
        t_emb = self.time_mlp(flow_t.reshape(-1, 1).to(z_t.dtype))
        h = self.in_proj(torch.cat([z_t, mpe_cond.to(z_t.dtype)], dim=-1))
        for blk in self.blocks:
            if self.grad_checkpoint and self.training and h.requires_grad:
                h = torch.utils.checkpoint.checkpoint(blk, h, timbre_tokens, t_emb, use_reentrant=False)
            else:
                h = blk(h, timbre_tokens, t_emb)
        return self.vel_head(self.final_norm(h))

    def forward(
        self,
        target_wav: torch.Tensor,
        ref_wav: torch.Tensor,
        mpe_cond: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Full DDP-compatible forward pass for joint Vocos VAE + Rectified-Flow + Contrastive Timbre training."""
        z1, mu, logvar = self.vae.encode(target_wav)
        with torch.no_grad():
            ref_z, _, _ = self.vae.encode(ref_wav)
        # Strictly detach VAE latents before flow-matching & timbre encoding so loss_fm/loss_timbre never collapse z1.
        z1_det = z1.detach()
        ref_z_det = ref_z.detach()
        scale = self._get_latent_scale(z1_det).to(device=z1.device, dtype=z1.dtype)
        z1_norm = z1_det / scale
        ref_z_norm = ref_z_det / scale

        timbre_tok, ref_emb = self.timbre_encoder(ref_z_norm)
        _, tgt_emb = self.timbre_encoder(z1_norm)

        b = z1.shape[0]
        tf = min(z1.shape[1], mpe_cond.shape[1])
        z1_c = z1_norm[:, :tf].detach()
        mpe_c = mpe_cond[:, :tf]
        z0 = torch.randn_like(z1_c)
        flow_t = torch.rand((b,), device=z1.device, dtype=z1.dtype)
        t_b = flow_t.view(b, 1, 1)
        z_t = (1.0 - t_b) * z0 + t_b * z1_c
        v_target = z1_c - z0
        v_pred = self.predict_velocity(z_t, mpe_c, timbre_tok, flow_t)
        recon_wav = self.vae.decode(z1, length=int(target_wav.shape[-1]))
        return {
            "v_pred": v_pred,
            "v_target": v_target,
            "recon_wav": recon_wav,
            "mu": mu,
            "logvar": logvar,
            "z1": z1_det,
            "z1_norm": z1_c,
            "ref_emb": ref_emb,
            "tgt_emb": tgt_emb,
            "timbre_tok": timbre_tok,
        }

    @torch.no_grad()
    def synthesize(
        self,
        ref_wav: torch.Tensor,
        mpe_cond: torch.Tensor,
        *,
        euler_steps: int = 8,
    ) -> torch.Tensor:
        """Zero-shot clone `ref_wav` timbre and perform expressive `mpe_cond` MIDI/MPE -> 48 kHz waveform."""
        ref_z, _, _ = self.vae.encode(ref_wav)
        scale = self._get_latent_scale().to(device=ref_z.device, dtype=ref_z.dtype)
        timbre_tok, _ = self.timbre_encoder(ref_z / scale)
        b, tf, _ = mpe_cond.shape
        z = torch.randn((b, tf, self.latent_dim), device=mpe_cond.device, dtype=mpe_cond.dtype)
        n_steps = max(1, int(euler_steps))
        dt = 1.0 / float(n_steps)
        for si in range(n_steps):
            t_val = torch.full((b,), float(si) * dt, device=mpe_cond.device, dtype=mpe_cond.dtype)
            v = self.predict_velocity(z, mpe_cond, timbre_tok, t_val)
            z = z + dt * v
        return self.vae.decode(z * scale, length=tf * SYNTH_HOP)


def compute_mrstft_l1(pred_wav: torch.Tensor, target_wav: torch.Tensor) -> torch.Tensor:
    """Multi-resolution log-magnitude STFT L1 loss across (256, 512, 1024, 2048) FFT windows."""
    pred = pred_wav.float()
    tgt = target_wav.float()
    mrstft = torch.zeros((), device=tgt.device, dtype=torch.float32)
    n_res = 0
    for n_fft in (256, 512, 1024, 2048):
        if tgt.shape[-1] < n_fft:
            continue
        win = torch.hann_window(n_fft, device=tgt.device, dtype=torch.float32)
        ps = torch.stft(pred, n_fft=n_fft, hop_length=n_fft // 4, window=win, return_complex=True).abs()
        ts = torch.stft(tgt, n_fft=n_fft, hop_length=n_fft // 4, window=win, return_complex=True).abs()
        mrstft = mrstft + F.l1_loss(torch.log1p(10.0 * ps), torch.log1p(10.0 * ts))
        n_res += 1
    if n_res > 0:
        mrstft = mrstft / float(n_res)
    return mrstft


def compute_contrastive_timbre_loss(
    ref_emb: torch.Tensor,
    tgt_emb: torch.Tensor,
    instrument_ids: Optional[torch.Tensor] = None,
    *,
    tau: float = TIMBRE_TEMPERATURE,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Symmetric batch InfoNCE + positive-alignment contrastive timbre loss separating instruments."""
    ref_n = F.normalize(ref_emb.float(), p=2, dim=-1)
    tgt_n = F.normalize(tgt_emb.float(), p=2, dim=-1)
    b = int(ref_n.shape[0])
    sim = ref_n @ tgt_n.T
    eye = torch.eye(b, device=sim.device, dtype=torch.bool)
    pos_diag = torch.diagonal(sim)
    same_inst_cos = pos_diag.mean()
    loss_align = (1.0 - pos_diag).mean()

    if instrument_ids is not None and int(instrument_ids.shape[0]) == b:
        inst = instrument_ids.to(device=sim.device).reshape(b)
        same_mask = (inst[:, None] == inst[None, :]) | eye
    else:
        same_mask = eye
    neg_mask = ~same_mask

    if b > 1 and bool(neg_mask.any()):
        # Mask off-diagonal same-instrument pairs so duplicates in a batch are never treated as negatives.
        same_other = same_mask & ~eye
        logits_r2t = (sim / float(tau)).masked_fill(same_other, -1e4)
        logits_t2r = (sim.T / float(tau)).masked_fill(same_other, -1e4)
        targets = torch.arange(b, device=sim.device, dtype=torch.long)
        valid_rows = neg_mask.any(dim=1)
        loss_r2t = F.cross_entropy(logits_r2t[valid_rows], targets[valid_rows])
        loss_t2r = F.cross_entropy(logits_t2r[valid_rows], targets[valid_rows])
        loss_nce = 0.5 * (loss_r2t + loss_t2r)
        diff_inst_cos = sim[neg_mask].mean()
    else:
        loss_nce = torch.zeros((), device=sim.device, dtype=torch.float32)
        diff_inst_cos = torch.zeros((), device=sim.device, dtype=torch.float32)

    loss = loss_nce + 0.5 * loss_align
    same_val = float(same_inst_cos.detach().item())
    diff_val = float(diff_inst_cos.detach().item())
    return loss, {
        "loss_timbre": float(loss.detach().item()),
        "loss_timbre_nce": float(loss_nce.detach().item()),
        "timbre_cosine": same_val,
        "same_inst_cos": same_val,
        "diff_inst_cos": diff_val,
        "timbre_margin": same_val - diff_val,
    }


def compute_livesynth_loss(
    model_or_outputs: Any,
    target_wav: torch.Tensor,
    ref_wav: Optional[torch.Tensor] = None,
    mpe_cond: Optional[torch.Tensor] = None,
    *,
    instrument_ids: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute joint Rectified-Flow velocity + MR-STFT + waveform L1 + free-bits KL + contrastive timbre loss."""
    if isinstance(model_or_outputs, dict):
        out = model_or_outputs
    else:
        if ref_wav is None or mpe_cond is None:
            raise ValueError("ref_wav and mpe_cond are required when passing a model directly")
        out = model_or_outputs(target_wav, ref_wav, mpe_cond)

    loss_fm = F.mse_loss(out["v_pred"].float(), out["v_target"].float())
    recon = out["recon_wav"].float()
    tgt = target_wav.float()
    mrstft = compute_mrstft_l1(recon, tgt)
    loss_wav = F.l1_loss(recon, tgt)

    mu = out["mu"].float()
    logvar = out["logvar"].float()
    kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
    kl = torch.clamp(kl_per_dim.mean(dim=(0, 1)), min=VAE_FREE_BITS).mean()

    loss_timbre, timbre_m = compute_contrastive_timbre_loss(
        out["ref_emb"],
        out["tgt_emb"],
        instrument_ids=instrument_ids,
    )
    z1_ref = out.get("z1")
    z1_std = float((z1_ref if z1_ref is not None else mu).float().std().detach().item())

    total = loss_fm + 2.0 * mrstft + 1.0 * loss_wav + 1e-4 * kl + 0.5 * loss_timbre
    return total, {
        "loss_total": float(total.detach().item()),
        "loss_fm": float(loss_fm.detach().item()),
        "mrstft_l1": float(mrstft.detach().item()),
        "loss_wav": float(loss_wav.detach().item()),
        "loss_kl": float(kl.detach().item()),
        "z1_std": z1_std,
        **timbre_m,
    }


def verify_livesynth_causality(model: LiveSynthModel, *, device: str = "cpu") -> float:
    """Verify strictly causal velocity prediction: perturbing future frames `>= T/2` causes zero past drift."""
    model.eval()
    t_len = 24
    half = t_len // 2
    z1 = torch.randn((1, t_len, model.latent_dim), device=device)
    z2 = z1.clone()
    z2[:, half:] = torch.randn((1, t_len - half, model.latent_dim), device=device)
    mpe1 = torch.randn((1, t_len, MPE_DIM), device=device)
    mpe2 = mpe1.clone()
    mpe2[:, half:] = torch.randn((1, t_len - half, MPE_DIM), device=device)
    timbre = torch.randn((1, 16, model.dim), device=device)
    ft = torch.tensor([0.5], device=device)
    with torch.no_grad():
        v1 = model.predict_velocity(z1, mpe1, timbre, ft)
        v2 = model.predict_velocity(z2, mpe2, timbre, ft)
    return float((v1[:, :half] - v2[:, :half]).abs().max().item())


def _resolve_synth_notes(rec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return inline `notes` when present, else lazily parse `midi_path` (slicing by `track` if set)."""
    inline = rec.get("notes")
    if inline:
        return [dict(n) for n in inline]
    midi_p = rec.get("midi_path")
    if isinstance(midi_p, (str, Path)) and str(midi_p) and Path(midi_p).is_file():
        retrain_dir = str(Path(__file__).resolve().parent)
        if retrain_dir not in sys.path:
            sys.path.insert(0, retrain_dir)
        from stage import load_midi_annotations_cached

        parsed, tracks_by_idx = load_midi_annotations_cached(midi_p)
        if rec.get("track") is not None:
            tr = tracks_by_idx.get(int(rec["track"]))
            return [dict(n) for n in (tr["notes"] if tr is not None else ())]
        return [dict(n) for n in (parsed.get("notes") or ())]
    return [
        {
            "pitch": int(rec.get("pitch", 60)),
            "start_sec": 0.0,
            "end_sec": float(rec.get("duration", 3.0)),
            "velocity": int(rec.get("velocity", 96)),
        }
    ]


def _record_instrument_key(rec: Mapping[str, Any]) -> str:
    """Resolve canonical per-instrument identity key for contrastive timbre batching & cross-note pairing."""
    inst_str = str(rec.get("instrument_str") or "").strip().lower()
    if inst_str:
        return inst_str
    midi_prog = rec.get("midi_program")
    if midi_prog is not None and not isinstance(midi_prog, bool):
        fam = str(rec.get("instrument_family_str") or rec.get("instrument") or "other").strip().lower()
        return f"{fam}:gm{int(midi_prog):03d}"
    fam = str(rec.get("instrument_family_str") or rec.get("instrument") or "").strip().lower()
    if fam and fam != "mix":
        return fam
    song_id = str(rec.get("song_id") or "").strip().lower()
    if song_id and rec.get("track") is not None:
        return f"{song_id}:track{int(rec['track'])}"
    return str(rec.get("audio_path") or "")


def _record_pitch(rec: Mapping[str, Any]) -> Optional[int]:
    """Return canonical MIDI pitch for single-note records (e.g. NSynth), else None for multi-note stems."""
    raw_pitch = rec.get("pitch")
    if raw_pitch is not None and not isinstance(raw_pitch, bool):
        return int(raw_pitch)
    notes = rec.get("notes")
    if isinstance(notes, Sequence) and not isinstance(notes, (str, bytes)) and len(notes) == 1:
        first = notes[0]
        if isinstance(first, Mapping):
            note_pitch = first.get("pitch")
            if note_pitch is not None and not isinstance(note_pitch, bool):
                return int(note_pitch)
    return None


def _record_velocity(rec: Mapping[str, Any]) -> Optional[int]:
    """Return canonical MIDI velocity for single-note records (e.g. NSynth), else None."""
    raw_vel = rec.get("velocity")
    if raw_vel is not None and not isinstance(raw_vel, bool):
        return int(raw_vel)
    notes = rec.get("notes")
    if isinstance(notes, Sequence) and not isinstance(notes, (str, bytes)) and len(notes) == 1:
        first = notes[0]
        if isinstance(first, Mapping):
            note_vel = first.get("velocity")
            if note_vel is not None and not isinstance(note_vel, bool):
                return int(note_vel)
    return None


def compute_roc_auc(
    pos_scores: Sequence[float] | np.ndarray,
    neg_scores: Sequence[float] | np.ndarray,
) -> float:
    """Compute exact Mann-Whitney / trapezoidal ROC-AUC with average-rank tie handling (zero external deps)."""
    pos = np.asarray(pos_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_scores, dtype=np.float64).reshape(-1)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    n_pos = int(pos.size)
    n_neg = int(neg.size)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    n_total = int(sorted_scores.size)
    ranks = np.empty(n_total, dtype=np.float64)
    i = 0
    while i < n_total:
        j = i + 1
        while j < n_total and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (float(i + 1) + float(j))
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(ranks[sorted_labels == 1].sum())
    u_stat = pos_rank_sum - (float(n_pos) * float(n_pos + 1) * 0.5)
    return float(u_stat / (float(n_pos) * float(n_neg)))


def encode_polyphonic_mpe(
    notes: Sequence[Mapping[str, Any]],
    *,
    n_frames: int,
    start_sec: float = 0.0,
    fps: float = SYNTH_FPS,
) -> np.ndarray:
    """Encode monophonic or polyphonic MIDI/MPE notes into `[n_frames, 6]` without destructive chord overwrites.

    Single-note frames produce exact `[pitch_norm, velocity, pitch_bend, pressure, slide, 1.0]`.
    Polyphonic frames (K >= 2 simultaneous notes) aggregate order-independently:
      - ch0: velocity-weighted mean pitch `(mean_p - 21) / 88`
      - ch1: energy-preserving combined velocity `min(1, sqrt(sum((v/127)^2)))`
      - ch2: weighted pitch_bend + voicing interval span `(max_p - min_p) / 88`
      - ch3: weighted pressure + polyphony density `min(1, pres + 0.1*(K-1))`
      - ch4: weighted slide + chord pitch dispersion `min(1, slide + std_p / 24)`
      - ch5: active gate `1.0`
    """
    mpe = np.zeros((int(n_frames), MPE_DIM), dtype=np.float32)
    if n_frames <= 0 or not notes:
        return mpe
    chunk_sec = float(n_frames) / float(fps)
    count = np.zeros((n_frames,), dtype=np.int32)
    w_sum = np.zeros((n_frames,), dtype=np.float64)
    wp_sum = np.zeros((n_frames,), dtype=np.float64)
    wp2_sum = np.zeros((n_frames,), dtype=np.float64)
    v2_sum = np.zeros((n_frames,), dtype=np.float64)
    wbend_sum = np.zeros((n_frames,), dtype=np.float64)
    wpres_sum = np.zeros((n_frames,), dtype=np.float64)
    wslide_sum = np.zeros((n_frames,), dtype=np.float64)
    p_min = np.full((n_frames,), np.inf, dtype=np.float64)
    p_max = np.full((n_frames,), -np.inf, dtype=np.float64)

    for note in notes:
        raw_t0 = float(note.get("start_sec", 0.0))
        raw_t1 = float(note.get("end_sec", raw_t0 + 2.0))
        t0 = raw_t0 - float(start_sec)
        t1 = raw_t1 - float(start_sec)
        if t1 <= 0.0 or t0 >= chunk_sec:
            continue
        f0 = max(0, min(n_frames - 1, int(round(max(0.0, t0) * fps))))
        f1 = max(f0 + 1, min(n_frames, int(round(min(chunk_sec, t1) * fps))))
        pitch = float(note.get("pitch", 60))
        vel_norm = max(0.0, float(note.get("velocity", 96)) / 127.0)
        w = max(vel_norm, 1e-6)
        bend = float(note.get("pitch_bend", 0.0))
        pres = float(note.get("pressure", 0.5))
        slide = float(note.get("slide", 0.5))

        sl = slice(f0, f1)
        count[sl] += 1
        w_sum[sl] += w
        wp_sum[sl] += w * pitch
        wp2_sum[sl] += w * pitch * pitch
        v2_sum[sl] += vel_norm * vel_norm
        wbend_sum[sl] += w * bend
        wpres_sum[sl] += w * pres
        wslide_sum[sl] += w * slide
        p_min[sl] = np.minimum(p_min[sl], pitch)
        p_max[sl] = np.maximum(p_max[sl], pitch)

    active = count > 0
    if not bool(active.any()):
        return mpe
    w_a = w_sum[active]
    mean_p = wp_sum[active] / w_a
    var_p = np.maximum(0.0, (wp2_sum[active] / w_a) - (mean_p * mean_p))
    std_p = np.sqrt(var_p)
    span_p = np.maximum(0.0, p_max[active] - p_min[active])
    k_extra = np.maximum(0.0, (count[active] - 1).astype(np.float64))

    mpe[active, 0] = ((mean_p - 21.0) / 88.0).astype(np.float32)
    mpe[active, 1] = np.minimum(1.0, np.sqrt(v2_sum[active])).astype(np.float32)
    mpe[active, 2] = ((wbend_sum[active] / w_a) + (span_p / 88.0)).astype(np.float32)
    mpe[active, 3] = np.minimum(1.0, (wpres_sum[active] / w_a) + 0.1 * k_extra).astype(np.float32)
    mpe[active, 4] = np.minimum(1.0, (wslide_sum[active] / w_a) + (std_p / 24.0)).astype(np.float32)
    mpe[active, 5] = 1.0
    return mpe


def stratify_records_by_instrument(
    records: Sequence[dict[str, Any]],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Group records by instrument key, deterministically shuffle each group, and round-robin interleave."""
    if len(records) <= 1:
        return list(records)
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault(_record_instrument_key(rec), []).append(rec)
    rng = random.Random(int(seed))
    keys = sorted(groups.keys())
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(groups[key])
    ordered: list[dict[str, Any]] = []
    active = keys
    round_idx = 0
    while active:
        next_active: list[str] = []
        for key in active:
            grp = groups[key]
            ordered.append(grp[round_idx])
            if round_idx + 1 < len(grp):
                next_active.append(key)
        active = next_active
        round_idx += 1
    return ordered


class LiveSynthDataset(Dataset):
    """Clean-room 48 kHz instrument audio + matched timbre reference + 50 Hz MIDI/MPE conditioning dataset."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        *,
        chunk_sec: float = 4.0,
        return_inst_id: bool = False,
        return_1oct_ref: bool = False,
        augment: bool = False,
    ) -> None:
        self.items = items
        self.chunk_samples = int(round(chunk_sec * SYNTH_SR))
        self.n_frames = (self.chunk_samples // SYNTH_HOP) + 1
        self.return_inst_id = bool(return_inst_id)
        self.return_1oct_ref = bool(return_1oct_ref)
        self.augment = bool(augment)

        key_to_id: dict[str, int] = {}
        self.inst_ids: list[int] = []
        self.by_inst: dict[int, list[int]] = {}
        self.pitches: list[Optional[int]] = []
        self.velocities: list[Optional[int]] = []
        for idx, rec in enumerate(items):
            key = _record_instrument_key(rec)
            if key not in key_to_id:
                key_to_id[key] = len(key_to_id)
            iid = key_to_id[key]
            self.inst_ids.append(iid)
            self.by_inst.setdefault(iid, []).append(idx)
            self.pitches.append(_record_pitch(rec))
            self.velocities.append(_record_velocity(rec))

        self.ref_1oct_indices: list[Optional[int]] = (
            self._build_1oct_ref_indices() if self.return_1oct_ref else []
        )

    def _build_1oct_ref_indices(self) -> list[Optional[int]]:
        """Precompute deterministic velocity-matched, musical-register (36..96) same-instrument <=12st distinct-file peers."""
        out: list[Optional[int]] = [None] * len(self.items)
        for peers in self.by_inst.values():
            pitched = [
                (
                    int(self.pitches[i]),
                    self.velocities[i],
                    str(self.items[i].get("audio_path") or ""),
                    i,
                )
                for i in peers
                if self.pitches[i] is not None
                and ONE_OCTAVE_MIN_PITCH <= int(self.pitches[i]) <= ONE_OCTAVE_MAX_PITCH
            ]
            if len(pitched) < 2:
                continue
            pitched.sort(key=lambda e: (e[0], -1 if e[1] is None else int(e[1]), e[2], e[3]))
            p_vals = [entry[0] for entry in pitched]
            for rank_pos, (pitch_i, vel_i, path_i, idx_i) in enumerate(pitched):
                lo = bisect.bisect_left(p_vals, pitch_i - ONE_OCTAVE_MAX_SEMITONES)
                hi = bisect.bisect_right(p_vals, pitch_i + ONE_OCTAVE_MAX_SEMITONES)
                cross_band: list[tuple[int, int, int, str, int]] = []
                cross_any: list[tuple[int, int, int, str, int]] = []
                same_pitch: list[tuple[int, str, int]] = []
                for j in range(lo, hi):
                    pitch_j, vel_j, path_j, idx_j = pitched[j]
                    if idx_j == idx_i or (path_i and path_j == path_i):
                        continue
                    dp = abs(pitch_j - pitch_i)
                    dv = abs(int(vel_j) - int(vel_i)) if (vel_i is not None and vel_j is not None) else 0
                    if dp > 0:
                        cand = (dv, dp, pitch_j, path_j, idx_j)
                        cross_any.append(cand)
                        if dv <= ONE_OCTAVE_MAX_VELOCITY_DIFF:
                            cross_band.append(cand)
                    else:
                        same_pitch.append((dv, path_j, idx_j))
                chosen_cross = cross_band if cross_band else cross_any
                if chosen_cross:
                    chosen_cross.sort()
                    best_dv = chosen_cross[0][0]
                    best_tier = [c for c in chosen_cross if c[0] == best_dv]
                    out[idx_i] = best_tier[rank_pos % len(best_tier)][4]
                elif same_pitch:
                    same_pitch.sort()
                    best_dv = same_pitch[0][0]
                    best_tier = [c for c in same_pitch if c[0] == best_dv]
                    out[idx_i] = best_tier[rank_pos % len(best_tier)][2]
        return out

    def __len__(self) -> int:
        return len(self.items)

    def _load_full_mono_48k(self, path: str) -> np.ndarray:
        wav, sr = read_audio(path, always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SYNTH_SR:
            wav = resample_audio(wav, sr, SYNTH_SR, axis=-1)
        return np.ascontiguousarray(wav, dtype=np.float32)

    def _audio_length_48k(self, path: str) -> tuple[int, int, int]:
        raw_frames, sr, _ch = read_audio_info(path)
        if raw_frames <= 0 or sr <= 0:
            return 0, raw_frames, sr
        total_48k = raw_frames if sr == SYNTH_SR else int(math.floor(float(raw_frames) * (float(SYNTH_SR) / float(sr))))
        return total_48k, raw_frames, sr

    def _slice_window(self, wav: np.ndarray, start_sample: int) -> np.ndarray:
        n = int(wav.size)
        if n <= 0:
            return np.zeros((self.chunk_samples,), dtype=np.float32)
        s0 = max(0, min(int(start_sample), max(0, n - self.chunk_samples)))
        seg = wav[s0 : s0 + self.chunk_samples]
        if seg.size >= self.chunk_samples:
            return np.ascontiguousarray(seg[: self.chunk_samples], dtype=np.float32)
        return np.pad(seg, (0, self.chunk_samples - seg.size), mode="constant").astype(np.float32)

    def _load_mono_48k_at_sample(self, path: str, start_sample: int, *, raw_sr: Optional[int] = None) -> np.ndarray:
        s0_48k = max(0, int(start_sample))
        if raw_sr == SYNTH_SR:
            wav, sr = read_audio_crop(path, start_frame=s0_48k, num_frames=self.chunk_samples, always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr == SYNTH_SR:
                return self._slice_window(wav, 0)
            wav = resample_audio(wav, sr, SYNTH_SR, axis=-1)
            return self._slice_window(wav, 0)
        start_sec = float(s0_48k) / float(SYNTH_SR)
        chunk_sec = float(self.chunk_samples) / float(SYNTH_SR)
        pre_pad = 0.02 if start_sec > 0.0 else 0.0
        read_start = max(0.0, start_sec - pre_pad)
        actual_pre = start_sec - read_start
        read_dur = chunk_sec + actual_pre + 0.04
        wav, sr = read_audio_crop(path, start_sec=read_start, duration_sec=read_dur, always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SYNTH_SR:
            wav = resample_audio(wav, sr, SYNTH_SR, axis=-1)
        trim = max(0, int(round(actual_pre * SYNTH_SR)))
        if trim > 0 and trim < wav.size:
            wav = wav[trim:]
        return self._slice_window(wav, 0)

    def _load_mono_48k(self, path: str, *, start_sec: float = 0.0) -> np.ndarray:
        start_sample = max(0, int(round(float(start_sec) * SYNTH_SR)))
        return self._load_mono_48k_at_sample(path, start_sample)

    def _resolve_ref_path(self, idx: int, rec: Mapping[str, Any], inst_id: int) -> str:
        audio_path = str(rec["audio_path"])
        explicit_ref = rec.get("ref_audio_path")
        if explicit_ref and str(explicit_ref) != audio_path:
            return str(explicit_ref)
        peers = self.by_inst.get(inst_id, ())
        distinct_peers = [p for p in peers if p != idx and str(self.items[p].get("audio_path") or "") != audio_path]
        if distinct_peers:
            if self.augment:
                pick = distinct_peers[random.randrange(len(distinct_peers))]
            else:
                # Deterministic cross-track pairing without self-selection
                pos = peers.index(idx) if idx in peers else 0
                pick = distinct_peers[pos % len(distinct_peers)]
            return str(self.items[pick]["audio_path"])
        return str(explicit_ref or audio_path)

    def _pick_training_start_sample(
        self,
        total_samples: int,
        notes: Sequence[Mapping[str, Any]],
        *,
        require_non_overlap_partner: bool,
    ) -> int:
        chunk_n = self.chunk_samples
        max_start = total_samples - chunk_n
        if max_start <= 0:
            return 0
        if require_non_overlap_partner and total_samples < 3 * chunk_n:
            # Valid start intervals admitting a strictly non-overlapping chunk_n partner: [0, L-2C] U [C, L-C]
            left_hi = total_samples - 2 * chunk_n
            right_lo = chunk_n
            n_left = left_hi + 1
            n_right = max_start - right_lo + 1
            pick_off = random.randrange(n_left + n_right)
            return pick_off if pick_off < n_left else right_lo + (pick_off - n_left)

        s0 = random.randint(0, max_start)
        if notes:
            chunk_sec = float(chunk_n) / float(SYNTH_SR)
            t0 = float(s0) / float(SYNTH_SR)
            t1 = t0 + chunk_sec
            has_overlap = any(
                float(n.get("end_sec", float(n.get("start_sec", 0.0)) + 2.0)) > t0
                and float(n.get("start_sec", 0.0)) < t1
                for n in notes
            )
            if not has_overlap:
                chosen_note = notes[random.randrange(len(notes))]
                anchor_sec = max(0.0, float(chosen_note.get("start_sec", 0.0)) - random.uniform(0.0, 0.5 * chunk_sec))
                s0 = max(0, min(max_start, int(round(anchor_sec * SYNTH_SR))))
        return s0

    def _pick_non_overlapping_ref_start(self, total_samples: int, tgt_start: int) -> int:
        chunk_n = self.chunk_samples
        intervals: list[tuple[int, int]] = []
        if tgt_start >= chunk_n:
            intervals.append((0, tgt_start - chunk_n))
        right_lo = tgt_start + chunk_n
        right_hi = total_samples - chunk_n
        if right_lo <= right_hi:
            intervals.append((right_lo, right_hi))
        if not intervals:
            return max(0, total_samples - chunk_n) if tgt_start == 0 else 0
        if not self.augment:
            # Deterministic non-overlapping window (right neighbor when tgt starts at 0)
            return intervals[-1][0]
        total_choices = sum(hi - lo + 1 for lo, hi in intervals)
        pick = random.randrange(total_choices)
        for lo, hi in intervals:
            span = hi - lo + 1
            if pick < span:
                return lo + pick
            pick -= span
        return intervals[-1][0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        rec = self.items[idx]
        inst_id = self.inst_ids[idx]
        audio_path = str(rec["audio_path"])
        ref_path = self._resolve_ref_path(idx, rec, inst_id)
        notes = _resolve_synth_notes(rec)

        total_n, _raw_frames, raw_sr = self._audio_length_48k(audio_path)
        if total_n > 0:
            same_file_long = (ref_path == audio_path) and (total_n >= 2 * self.chunk_samples)
            if self.augment and total_n > self.chunk_samples:
                tgt_start = self._pick_training_start_sample(
                    total_n,
                    notes,
                    require_non_overlap_partner=same_file_long,
                )
            else:
                tgt_start = 0

            tgt = self._load_mono_48k_at_sample(audio_path, tgt_start, raw_sr=raw_sr)
            start_sec = float(tgt_start) / float(SYNTH_SR)

            if same_file_long:
                ref_start = self._pick_non_overlapping_ref_start(total_n, tgt_start)
                ref = self._load_mono_48k_at_sample(audio_path, ref_start, raw_sr=raw_sr)
            elif ref_path != audio_path:
                ref_total_n, _ref_raw, ref_sr = self._audio_length_48k(ref_path)
                if ref_total_n > 0:
                    if self.augment and ref_total_n > self.chunk_samples:
                        ref_start = random.randint(0, ref_total_n - self.chunk_samples)
                    else:
                        ref_start = 0
                    ref = self._load_mono_48k_at_sample(ref_path, ref_start, raw_sr=ref_sr)
                else:
                    ref_full = self._load_full_mono_48k(ref_path)
                    if self.augment and int(ref_full.size) > self.chunk_samples:
                        ref_start = random.randint(0, int(ref_full.size) - self.chunk_samples)
                    else:
                        ref_start = 0
                    ref = self._slice_window(ref_full, ref_start)
            else:
                ref = tgt.copy()
        else:
            tgt_full = self._load_full_mono_48k(audio_path)
            total_n = int(tgt_full.size)
            same_file_long = (ref_path == audio_path) and (total_n >= 2 * self.chunk_samples)
            if self.augment and total_n > self.chunk_samples:
                tgt_start = self._pick_training_start_sample(
                    total_n,
                    notes,
                    require_non_overlap_partner=same_file_long,
                )
            else:
                tgt_start = 0

            tgt = self._slice_window(tgt_full, tgt_start)
            start_sec = float(tgt_start) / float(SYNTH_SR)

            if same_file_long:
                ref_start = self._pick_non_overlapping_ref_start(total_n, tgt_start)
                ref = self._slice_window(tgt_full, ref_start)
            elif ref_path != audio_path:
                ref_full = self._load_full_mono_48k(ref_path)
                if self.augment and int(ref_full.size) > self.chunk_samples:
                    ref_start = random.randint(0, int(ref_full.size) - self.chunk_samples)
                else:
                    ref_start = 0
                ref = self._slice_window(ref_full, ref_start)
            else:
                ref = tgt.copy()

        mpe = encode_polyphonic_mpe(notes, n_frames=self.n_frames, start_sec=start_sec, fps=SYNTH_FPS)
        if self.return_1oct_ref:
            peer_idx = self.ref_1oct_indices[idx] if idx < len(self.ref_1oct_indices) else None
            if peer_idx is not None:
                ref_1oct = self._load_mono_48k(str(self.items[peer_idx]["audio_path"]))
                has_1oct = True
            else:
                ref_1oct = np.zeros(self.chunk_samples, dtype=np.float32)
                has_1oct = False
            return (
                torch.from_numpy(tgt),
                torch.from_numpy(ref),
                torch.from_numpy(mpe),
                torch.tensor(inst_id, dtype=torch.long),
                torch.from_numpy(ref_1oct),
                torch.tensor(has_1oct, dtype=torch.bool),
            )
        if self.return_inst_id:
            return (
                torch.from_numpy(tgt),
                torch.from_numpy(ref),
                torch.from_numpy(mpe),
                torch.tensor(inst_id, dtype=torch.long),
            )
        return torch.from_numpy(tgt), torch.from_numpy(ref), torch.from_numpy(mpe)


@torch.no_grad()
def evaluate_livesynth(
    model: LiveSynthModel,
    val_loader: DataLoader,
    *,
    device: str,
    max_batches: int = 32,
    euler_steps: int = 8,
    min_1oct_pairs: int = MIN_ONE_OCTAVE_EVAL_PAIRS,
) -> dict[str, float]:
    """Evaluate real end-to-end `model.synthesize()` MR-STFT L1, VAE recon, z1_std, cross-octave and <=12-semitone timbre separation."""
    model.eval()
    raw_model = unwrap_model(model)
    recon_mrstfts: list[float] = []
    synth_mrstfts: list[float] = []
    z1_stds: list[float] = []
    all_ref_embs: list[torch.Tensor] = []
    all_tgt_embs: list[torch.Tensor] = []
    all_inst_ids: list[torch.Tensor] = []
    all_1oct_cos: list[torch.Tensor] = []
    has_explicit_inst = True
    seen_samples = 0
    use_amp = device.startswith("cuda")

    def _encode_timbre_emb(wav_batch: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            z_ref, _, _ = raw_model.vae.encode(wav_batch)
            scale = raw_model._get_latent_scale().to(device=z_ref.device, dtype=z_ref.dtype)
            _, emb = raw_model.timbre_encoder(z_ref / scale)
        return F.normalize(emb.float().cpu(), p=2, dim=-1)

    for bi, batch in enumerate(val_loader):
        if bi >= max_batches:
            break
        ref_1oct_b: Optional[torch.Tensor] = None
        has_1oct_b: Optional[torch.Tensor] = None
        if len(batch) >= 6:
            tgt_b, ref_b, mpe_b, inst_b, ref_1oct_b, has_1oct_b = (
                batch[0],
                batch[1],
                batch[2],
                batch[3],
                batch[4],
                batch[5],
            )
            all_inst_ids.append(inst_b.detach().cpu().long().reshape(-1))
        elif len(batch) >= 4:
            tgt_b, ref_b, mpe_b, inst_b = batch[0], batch[1], batch[2], batch[3]
            all_inst_ids.append(inst_b.detach().cpu().long().reshape(-1))
        else:
            tgt_b, ref_b, mpe_b = batch[0], batch[1], batch[2]
            has_explicit_inst = False
        seen_samples += int(tgt_b.shape[0])
        tgt_b = tgt_b.to(device, non_blocking=True)
        ref_b = ref_b.to(device, non_blocking=True)
        mpe_b = mpe_b.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(tgt_b, ref_b, mpe_b)
            synth_wav = model.synthesize(ref_b, mpe_b, euler_steps=euler_steps)
        recon_l1 = float(compute_mrstft_l1(out["recon_wav"].float(), tgt_b.float()).item())
        min_len = min(int(synth_wav.shape[-1]), int(tgt_b.shape[-1]))
        synth_l1 = float(compute_mrstft_l1(synth_wav[..., :min_len].float(), tgt_b[..., :min_len].float()).item())
        z1_std = float(out["z1"].float().std().item())
        recon_mrstfts.append(recon_l1)
        synth_mrstfts.append(synth_l1)
        z1_stds.append(z1_std)
        ref_emb_n = F.normalize(out["ref_emb"].float().cpu(), p=2, dim=-1)
        tgt_emb_n = F.normalize(out["tgt_emb"].float().cpu(), p=2, dim=-1)
        all_ref_embs.append(ref_emb_n)
        all_tgt_embs.append(tgt_emb_n)

        if ref_1oct_b is not None and has_1oct_b is not None:
            valid_mask = has_1oct_b.detach().cpu().bool().reshape(-1)
            if bool(valid_mask.any()):
                ref_1oct_valid = ref_1oct_b[valid_mask.to(ref_1oct_b.device)].to(device, non_blocking=True)
                ref_1oct_emb_n = _encode_timbre_emb(ref_1oct_valid)
                all_1oct_cos.append((ref_1oct_emb_n * tgt_emb_n[valid_mask]).sum(dim=-1))

    # Top up dedicated <=12-semitone pairs deterministically when mixed corpora yield < min_1oct_pairs in max_batches.
    n_1oct = sum(int(t.numel()) for t in all_1oct_cos)
    ds = getattr(val_loader, "dataset", None)
    if (
        n_1oct < int(min_1oct_pairs)
        and isinstance(ds, LiveSynthDataset)
        and ds.return_1oct_ref
        and seen_samples < len(ds)
    ):
        needed = int(min_1oct_pairs) - n_1oct
        extra_indices = [
            idx for idx in range(seen_samples, len(ds)) if ds.ref_1oct_indices[idx] is not None
        ][:needed]
        bs = max(1, int(getattr(val_loader, "batch_size", None) or 8))
        for start in range(0, len(extra_indices), bs):
            chunk = extra_indices[start : start + bs]
            tgt_chunk = torch.stack(
                [torch.from_numpy(ds._load_mono_48k(str(ds.items[idx]["audio_path"]))) for idx in chunk],
                dim=0,
            ).to(device, non_blocking=True)
            ref1_chunk = torch.stack(
                [
                    torch.from_numpy(ds._load_mono_48k(str(ds.items[int(ds.ref_1oct_indices[idx])]["audio_path"])))
                    for idx in chunk
                ],
                dim=0,
            ).to(device, non_blocking=True)
            all_1oct_cos.append((_encode_timbre_emb(ref1_chunk) * _encode_timbre_emb(tgt_chunk)).sum(dim=-1))

    model.train()
    if not synth_mrstfts:
        return {}

    ref_mat = torch.cat(all_ref_embs, dim=0)
    tgt_mat = torch.cat(all_tgt_embs, dim=0)
    sim = ref_mat @ tgt_mat.T
    n = int(sim.shape[0])
    eye = torch.eye(n, dtype=torch.bool)
    same_cos = float(torch.diagonal(sim).mean().item())
    if has_explicit_inst and all_inst_ids:
        inst_vec = torch.cat(all_inst_ids, dim=0)
        neg_mask = ~(inst_vec[:, None] == inst_vec[None, :])
    else:
        neg_mask = ~eye
    diff_cos = float(sim[neg_mask].mean().item()) if bool(neg_mask.any()) else 0.0
    pos_scores = torch.diagonal(sim).numpy()
    neg_scores = sim[neg_mask].numpy() if bool(neg_mask.any()) else np.empty((0,), dtype=np.float32)
    roc_auc = compute_roc_auc(pos_scores, neg_scores)
    result: dict[str, float] = {
        "synth_mrstft_l1": round(float(np.mean(synth_mrstfts)), 5),
        "mrstft_l1": round(float(np.mean(recon_mrstfts)), 5),
        "timbre_cosine": round(same_cos, 5),
        "same_inst_cos": round(same_cos, 5),
        "diff_inst_cos": round(diff_cos, 5),
        "timbre_margin": round(same_cos - diff_cos, 5),
        "z1_std": round(float(np.mean(z1_stds)), 5),
    }
    if math.isfinite(roc_auc):
        result["roc_auc"] = round(roc_auc, 5)
    if all_1oct_cos:
        cos_1oct_vec = torch.cat(all_1oct_cos, dim=0)
        result["same_inst_cos_1oct"] = round(float(cos_1oct_vec.mean().item()), 5)
        result["same_inst_cos_1oct_n"] = float(int(cos_1oct_vec.numel()))
    return result


def train_livesynth(
    *,
    manifest_path: Path,
    out_dir: Path,
    bucket: Any = None,
    gcs_prefix: str = "cleanroom/livesynth",
    steps: int = 200000,
    batch_size: int = 16,
    lr: float = 2e-4,
    warmup_steps: int = 3000,
    ema_decay: float = 0.999,
    dim: int = 1024,
    depth: int = 12,
    heads: int = 16,
    ff_mult: float = 2.0,
    save_every: int = 2500,
    eval_every: int = 5000,
    max_wall_sec: int = DEFAULT_MAX_WALL_SEC,
    grad_checkpoint: bool = True,
    enforce_quality_gates: bool = True,
    device: Optional[str] = None,
) -> dict[str, Any]:
    configure_blackwell_runtime()
    rank, local_rank, world_size = init_ddp()
    is_main = rank == 0

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prov = validate_corpus_provenance(manifest)
    validate_manifest_for_target(manifest, target="livesynth")
    train_items = list(manifest.get("train") or [])
    val_items = list(manifest.get("val") or [])
    if not train_items:
        raise RuntimeError(f"No train items in livesynth manifest: {manifest_path}")

    dev = device or (f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_model = LiveSynthModel(
        dim=dim,
        depth=depth,
        heads=heads,
        ff_mult=ff_mult,
        grad_checkpoint=grad_checkpoint,
    ).to(dev)
    ema = ModelEMA(raw_model, decay=ema_decay)
    model: nn.Module = raw_model
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if dev.startswith("cuda") else None)
    model = maybe_compile_model(model)

    optim = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=1e-4)
    sched = build_warmup_cosine_scheduler(optim, warmup_steps=warmup_steps, total_steps=steps, min_lr_ratio=0.02)

    local_ckpt = out_dir / "latest_ckpt.pt"
    best_ckpt = out_dir / "best_ckpt.pt"
    step = 0
    best_stft = 1e9
    ckpt = ddp_restore_resume_checkpoint(bucket, gcs_prefix, local_ckpt, is_main=is_main, world_size=world_size)
    if ckpt is not None:
        unwrap_model(model).load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        if "optim" in ckpt:
            optim.load_state_dict(ckpt["optim"])
        if "sched" in ckpt:
            sched.load_state_dict(ckpt["sched"])
        step = int(ckpt.get("step", 0))
        best_stft = float(ckpt.get("best_stft", 1e9))

    train_ds = LiveSynthDataset(train_items, return_inst_id=True, augment=True)
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    num_workers = resolve_num_workers(dev, default_cap=6)
    loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, max(1, len(train_ds))),
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=dev.startswith("cuda"),
        persistent_workers=(num_workers > 0),
    )
    val_eval_items = stratify_records_by_instrument(val_items)
    val_loader = (
        DataLoader(
            LiveSynthDataset(val_eval_items, return_inst_id=True, return_1oct_ref=True, augment=False),
            batch_size=min(8, max(1, len(val_eval_items))),
            shuffle=False,
            num_workers=(4 if num_workers > 0 else 0),
            pin_memory=dev.startswith("cuda"),
        )
        if val_eval_items
        else None
    )

    budget = SliceBudget(max_wall_sec=max_wall_sec, enable_spot_watchdog=is_main)
    budget.install_signal_handlers()
    syncer = MilestoneSyncer(bucket=bucket, out_dir=out_dir, gcs_prefix=gcs_prefix) if is_main else None
    if syncer is not None:
        syncer.start()

    handed_off = False
    last_train_m: dict[str, float] = {}
    last_val_metrics: dict[str, float] = {}
    epoch = 0
    try:
        model.train()
        while step < steps:
            if sampler is not None:
                sampler.set_epoch(epoch)
            epoch += 1
            for tgt_b, ref_b, mpe_b, inst_b in loader:
                if step >= steps:
                    break
                if budget.should_stop(world_size=world_size, device=dev):
                    ddp_save_checkpoint_atomic(
                        lambda: {
                            "step": step,
                            "best_stft": best_stft,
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
                tgt_b = tgt_b.to(dev, non_blocking=True)
                ref_b = ref_b.to(dev, non_blocking=True)
                mpe_b = mpe_b.to(dev, non_blocking=True)
                inst_b = inst_b.to(dev, non_blocking=True)
                optim.zero_grad(set_to_none=True)
                use_amp = dev.startswith("cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    outputs = model(tgt_b, ref_b, mpe_b)
                    loss, last_train_m = compute_livesynth_loss(outputs, tgt_b, instrument_ids=inst_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optim.step()
                sched.step()
                ema.update(model)
                step += 1

                if step % save_every == 0 or step == steps:
                    ddp_save_checkpoint_atomic(
                        lambda: {
                            "step": step,
                            "best_stft": best_stft,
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
                            val_m = evaluate_livesynth(eval_net, val_loader, device=dev)
                            last_val_metrics = val_m
                            cur_stft = float(val_m.get("synth_mrstft_l1", val_m.get("mrstft_l1", 1e9)))
                            if cur_stft < best_stft:
                                best_stft = cur_stft
                                save_checkpoint_atomic(
                                    {"step": step, "best_stft": best_stft, "model": eval_net.state_dict(), "val_metrics": val_m},
                                    best_ckpt,
                                )
                            del eval_net
                        append_eval_history(
                            out_dir,
                            {"model": "livesynth-clean", "step": step, **last_train_m, **{f"val_{k}": v for k, v in val_m.items()}},
                        )
                    ddp_barrier(world_size)
            if handed_off:
                break
    finally:
        budget.stop_watchdog()
        if syncer is not None:
            syncer.stop_and_flush()
        cleanup_ddp()

    if handed_off:
        sys.exit(EXIT_CODE_RESUME)

    if not is_main:
        return {}

    export_net = ema.clone_eval_model(model).cpu().eval()
    if best_ckpt.is_file():
        best_state = load_checkpoint_safe(best_ckpt)
        if best_state is not None and "model" in best_state:
            export_net.load_state_dict(best_state["model"], strict=True)
            if isinstance(best_state.get("val_metrics"), dict):
                last_val_metrics = dict(best_state["val_metrics"])

    required_eval_keys = [k for k in LIVESYNTH_QUALITY_GATES if k != "causality_max_diff"]
    if val_loader is not None and any(k not in last_val_metrics for k in required_eval_keys):
        export_net = export_net.to(dev)
        last_val_metrics = evaluate_livesynth(export_net, val_loader, device=dev)
        export_net = export_net.cpu().eval()

    last_val_metrics["causality_max_diff"] = round(verify_livesynth_causality(export_net, device="cpu"), 8)

    from safetensors.torch import save_file

    st_path = out_dir / "livesynth_clean.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in export_net.state_dict().items()}, str(st_path))
    cfg_path = st_path.with_suffix(".json")
    cfg_path.write_text(
        json.dumps(
            {
                "architecture": "LiveSynthModel",
                "sample_rate": SYNTH_SR,
                "hop_length": SYNTH_HOP,
                "latent_dim": export_net.latent_dim,
                "dim": export_net.dim,
                "depth": export_net.depth,
                "heads": export_net.heads,
                "ff_mult": export_net.ff_mult,
                "vae_hidden": export_net.vae_hidden,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return publish_clean_artifact_bundle(
        bucket=bucket,
        out_dir=out_dir,
        gcs_prefix=gcs_prefix,
        model_id="livesynth-clean",
        primary_file=st_path,
        extra_files=(cfg_path,),
        repo_url="https://github.com/Rawchunks/livesynth-clean",
        training_data_audit=prov["audit_tag"],
        metrics=last_val_metrics if last_val_metrics else None,
        quality_gates=LIVESYNTH_QUALITY_GATES if enforce_quality_gates else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 4 Clean-Room Frontier LiveSynth (190M) Causal Synth Trainer.")
    parser.add_argument("--bucket", type=str, default=resolve_gcs_bucket())
    parser.add_argument("--gcs-prefix", type=str, default=os.environ.get("RETRAIN_GCS_PREFIX", "cleanroom/livesynth"))
    parser.add_argument("--gcs-mount", type=Path, default=Path(os.environ.get("GCS_MOUNT_DIR", "/mnt/gcs")))
    parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get("RETRAIN_WORK_DIR", "/mnt/nvme/cleanroom-livesynth")))
    parser.add_argument("--steps", type=int, default=int(os.environ.get("PRETRAIN_STEPS", "200000")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("PRETRAIN_BATCH_SIZE", "16")))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("PRETRAIN_LR", "2e-4")))
    parser.add_argument("--warmup-steps", type=int, default=int(os.environ.get("PRETRAIN_WARMUP_STEPS", "3000")))
    parser.add_argument("--dim", type=int, default=int(os.environ.get("LIVESYNTH_DIM", "1024")))
    parser.add_argument("--depth", type=int, default=int(os.environ.get("LIVESYNTH_DEPTH", "12")))
    parser.add_argument("--heads", type=int, default=int(os.environ.get("LIVESYNTH_HEADS", "16")))
    parser.add_argument("--ff-mult", type=float, default=float(os.environ.get("LIVESYNTH_FF_MULT", "2.0")))
    parser.add_argument("--save-every", type=int, default=int(os.environ.get("PRETRAIN_SAVE_EVERY", "2500")))
    parser.add_argument("--eval-every", type=int, default=int(os.environ.get("PRETRAIN_EVAL_EVERY", "5000")))
    parser.add_argument("--max-wall-sec", type=int, default=int(os.environ.get("PRETRAIN_MAX_WALL_SEC", "0")))
    args = parser.parse_args()

    from google.cloud import storage

    bucket = storage.Client().bucket(args.bucket) if args.bucket else None
    prepared_root = resolve_prepared_root(args.gcs_mount, args.work_dir, f"{args.gcs_prefix}/prepared")
    train_livesynth(
        manifest_path=prepared_root / "manifest.json",
        out_dir=args.work_dir / "checkpoints",
        bucket=bucket,
        gcs_prefix=args.gcs_prefix,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        ff_mult=args.ff_mult,
        save_every=args.save_every,
        eval_every=args.eval_every,
        max_wall_sec=args.max_wall_sec,
    )


if __name__ == "__main__":
    main()
