"""Zero-shot neural instrument synthesis route (`livesynth-clean`, 190M BF16 Causal Transformer + Vocos VAE).

Serves `POST /v1/synth/render` on the bounded `utility_lane` with strict Gate 4 SHA-256
provenance verification, dedicated CUDA stream + lock isolation, native BF16 inference,
and MIT zero-LGPL audio I/O.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import math
import os
from pathlib import Path
from threading import RLock
import time
from typing import Any, Mapping, Optional, Sequence
import wave

from fastapi import Depends, HTTPException, Request
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
import torch
import torch.nn as nn
import torch.nn.functional as F

from acestep.audio_utils import resample_audio
from acestep.api.http import separate as separate_http
from acestep.api.worker_runtime import get_lane_semaphore

SYNTH_SR = 48000
SYNTH_N_FFT = 2048
SYNTH_HOP = 960  # exact 50 Hz latent frame rate at 48 kHz
SYNTH_FPS = SYNTH_SR / float(SYNTH_HOP)
LATENT_DIM = 64
MPE_DIM = 6  # [pitch_norm, velocity, pitch_bend_semi, pressure, slide_cc74, active_gate]
TIMBRE_EMB_DIM = 256
LIVESYNTH_MODEL_ID = "livesynth-clean"
LIVESYNTH_FILENAME = "livesynth_clean.safetensors"
MAX_REF_AUDIO_BYTES = 24 * 1024 * 1024
MAX_REF_SECONDS = 10.0
MIN_RENDER_SECONDS = 0.25
MAX_RENDER_SECONDS = 30.0

_livesynth_lock = RLock()
_LIVESYNTH_MODEL: Optional[Any] = None
_LIVESYNTH_STREAM: Optional[Any] = None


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
        self.istft_head = nn.Linear(self.hidden_dim, self.n_bins * 3)

    def encode(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        win = self.window.to(device=wav.device, dtype=torch.float32)
        spec = torch.stft(wav.float(), n_fft=self.n_fft, hop_length=self.hop_length, window=win, return_complex=True)
        param_dtype = self.enc_in.weight.dtype
        ri = torch.cat([spec.real, spec.imag], dim=1).to(param_dtype)
        h = self.enc_norm(self.enc_blocks(self.enc_in(ri)).transpose(1, 2))
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h).clamp(-8.0, 4.0)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        return z, mu, logvar

    def decode(self, z: torch.Tensor, *, length: Optional[int] = None) -> torch.Tensor:
        param_dtype = self.dec_in.weight.dtype
        h = self.dec_norm(self.dec_blocks(self.dec_in(z.to(param_dtype).transpose(1, 2))).transpose(1, 2))
        out = self.istft_head(h).transpose(1, 2).float()
        log_mag, p_cos, p_sin = out.chunk(3, dim=1)
        mag = torch.exp(log_mag.clamp(-10.0, 5.0))
        norm = torch.sqrt(p_cos * p_cos + p_sin * p_sin + 1e-8)
        spec = torch.complex(mag * (p_cos / norm), mag * (p_sin / norm))
        win = self.window.to(device=z.device, dtype=torch.float32)
        return torch.istft(spec, n_fft=self.n_fft, hop_length=self.hop_length, window=win, length=length)


class TimbreReferenceEncoder(nn.Module):
    """Encodes a reference clip into 16 timbre cross-attention tokens + 256-d timbre identity embedding."""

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
        kv_c = self.kv_cross(timbre_tokens).reshape(
            b, timbre_tokens.shape[1], 2, self.heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        attn_c = F.scaled_dot_product_attention(q_c, kv_c[0], kv_c[1], is_causal=False)
        x = x + self.o_cross(attn_c.transpose(1, 2).reshape(b, t, d))

        u, gate = self.ff_in(self.norm2(x)).chunk(2, dim=-1)
        return x + self.ff_out(u * F.silu(gate))


class LiveSynthModel(nn.Module):
    """Clean-room 190M BF16 Causal Transformer + Vocos Audio VAE (`livesynth-clean`, arXiv:2610.13054)."""

    def __init__(
        self,
        *,
        latent_dim: int = LATENT_DIM,
        dim: int = 1024,
        depth: int = 12,
        heads: int = 16,
        ff_mult: float = 2.0,
        vae_hidden: int = 384,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.dim = int(dim)
        self.depth = int(depth)
        self.heads = int(heads)
        self.ff_mult = float(ff_mult)
        self.vae_hidden = int(vae_hidden)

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

    def predict_velocity(
        self,
        z_t: torch.Tensor,
        mpe_cond: torch.Tensor,
        timbre_tokens: torch.Tensor,
        flow_t: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_mlp(flow_t.reshape(-1, 1).to(z_t.dtype))
        h = self.in_proj(torch.cat([z_t, mpe_cond.to(z_t.dtype)], dim=-1))
        for blk in self.blocks:
            h = blk(h, timbre_tokens, t_emb)
        return self.vel_head(self.final_norm(h))

    @torch.inference_mode()
    def synthesize(
        self,
        ref_wav: torch.Tensor,
        mpe_cond: torch.Tensor,
        *,
        euler_steps: int = 8,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Zero-shot clone `ref_wav` timbre and perform expressive `mpe_cond` MIDI/MPE -> 48 kHz waveform."""
        param_dtype = self.in_proj.weight.dtype
        ref_z, _, _ = self.vae.encode(ref_wav)
        scale = self.latent_scale.float().clamp(min=1e-2).to(device=ref_z.device, dtype=param_dtype)
        timbre_tok, _ = self.timbre_encoder(ref_z.to(param_dtype) / scale)
        b, tf, _ = mpe_cond.shape
        mpe_t = mpe_cond.to(device=ref_z.device, dtype=param_dtype)
        if seed is not None:
            gen = torch.Generator(device=ref_z.device).manual_seed(int(seed))
            z = torch.randn((b, tf, self.latent_dim), generator=gen, device=ref_z.device, dtype=param_dtype)
        else:
            z = torch.randn((b, tf, self.latent_dim), device=ref_z.device, dtype=param_dtype)
        n_steps = max(1, int(euler_steps))
        dt = 1.0 / float(n_steps)
        for si in range(n_steps):
            t_val = torch.full((b,), float(si) * dt, device=ref_z.device, dtype=param_dtype)
            v = self.predict_velocity(z, mpe_t, timbre_tok, t_val)
            z = z + dt * v
        return self.vae.decode(z * scale, length=tf * SYNTH_HOP)


def _normalize_velocity(raw_vel: Any) -> float:
    """Accept normalized [0.0, 1.0] or MIDI (1.0, 127.0] velocities cleanly."""
    v = float(raw_vel)
    if not math.isfinite(v) or v <= 0.0:
        return 0.0
    if v <= 1.0:
        return v
    return min(1.0, v / 127.0)


def encode_polyphonic_mpe(
    notes: Sequence[Mapping[str, Any]],
    *,
    n_frames: int,
    start_sec: float = 0.0,
    fps: float = SYNTH_FPS,
) -> np.ndarray:
    """Encode monophonic or polyphonic MIDI/MPE notes into `[n_frames, 6]` matching LiveSynth training."""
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
        if note.get("duration_sec") is not None:
            raw_t1 = raw_t0 + max(0.01, float(note["duration_sec"]))
        else:
            raw_t1 = float(note.get("end_sec", raw_t0 + 2.0))
        t0 = raw_t0 - float(start_sec)
        t1 = raw_t1 - float(start_sec)
        if t1 <= 0.0 or t0 >= chunk_sec:
            continue
        f0 = max(0, min(n_frames - 1, int(round(max(0.0, t0) * fps))))
        f1 = max(f0 + 1, min(n_frames, int(round(min(chunk_sec, t1) * fps))))
        pitch = float(note.get("pitch", 60))
        vel_norm = _normalize_velocity(note.get("velocity", 0.75))
        w = max(vel_norm, 1e-6)
        bend_raw = note.get("bend_semitones")
        if bend_raw is None:
            bend_raw = note.get("pitch_bend", 0.0)
        bend = max(-24.0, min(24.0, float(bend_raw or 0.0)))
        pres = max(0.0, min(1.0, float(note.get("pressure") if note.get("pressure") is not None else 0.5)))
        slide = max(0.0, min(1.0, float(note.get("slide") if note.get("slide") is not None else 0.5)))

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


def resolve_livesynth_checkpoint_path(*, checkpoint_dir: Optional[Path] = None) -> Path:
    """Resolve canonical Gate 4 checkpoint path `<checkpoints>/cleanroom/livesynth/latest/livesynth_clean.safetensors`."""
    explicit = os.getenv("ACESTEP_LIVESYNTH_CHECKPOINT", "").strip()
    if explicit:
        return Path(explicit)
    root = Path(checkpoint_dir) if checkpoint_dir is not None else Path(
        os.getenv("ACESTEP_CHECKPOINTS_DIR", "").strip() or "/tmp/checkpoints"
    )
    return root / "cleanroom" / "livesynth" / "latest" / LIVESYNTH_FILENAME


def is_livesynth_ready(*, checkpoint_dir: Optional[Path] = None) -> bool:
    """Zero-allocation check reporting whether `livesynth-clean` is resident or staged."""
    if _LIVESYNTH_MODEL is not None:
        return True
    ckpt_path = resolve_livesynth_checkpoint_path(checkpoint_dir=checkpoint_dir)
    return bool(ckpt_path.is_file() and ckpt_path.stat().st_size > 0)


def _get_livesynth_stream() -> Optional[Any]:
    global _LIVESYNTH_STREAM
    if not (torch.cuda.is_available() and hasattr(torch.cuda, "Stream") and hasattr(torch.cuda, "stream")):
        return None
    if _LIVESYNTH_STREAM is None:
        with _livesynth_lock:
            if _LIVESYNTH_STREAM is None:
                _LIVESYNTH_STREAM = torch.cuda.Stream()
    return _LIVESYNTH_STREAM


def _keep_fp32_aux_buffers(model: LiveSynthModel, device: Any) -> None:
    """Keep Hann STFT window and latent_scale in FP32 even when transformer weights are native BF16."""
    model.vae.window = model.vae.window.to(device=device, dtype=torch.float32)
    model.latent_scale = model.latent_scale.to(device=device, dtype=torch.float32)


def get_livesynth_model(
    *,
    checkpoint_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    device: Optional[str] = None,
) -> LiveSynthModel:
    """Load and cache Gate-4-verified `livesynth-clean` in native BF16 under `_livesynth_lock`."""
    global _LIVESYNTH_MODEL
    with _livesynth_lock:
        if _LIVESYNTH_MODEL is not None and checkpoint_dir is None and manifest_path is None and device is None:
            return _LIVESYNTH_MODEL
        ckpt_path = resolve_livesynth_checkpoint_path(checkpoint_dir=checkpoint_dir)
        separate_http.verify_clean_room_checkpoint(
            LIVESYNTH_MODEL_ID,
            ckpt_path,
            manifest_path=manifest_path,
        )
        from safetensors.torch import load_file

        state = load_file(str(ckpt_path), device="cpu")
        meta_path = ckpt_path.with_suffix(".json")
        arch_cfg = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        resolved_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        use_bf16 = (
            str(resolved_dev).startswith("cuda")
            and hasattr(torch.cuda, "is_bf16_supported")
            and bool(torch.cuda.is_bf16_supported())
        )
        param_dtype = torch.bfloat16 if use_bf16 else torch.float32
        model = LiveSynthModel(
            latent_dim=int(arch_cfg.get("latent_dim", LATENT_DIM)),
            dim=int(arch_cfg.get("dim", 1024)),
            depth=int(arch_cfg.get("depth", 12)),
            heads=int(arch_cfg.get("heads", 16)),
            ff_mult=float(arch_cfg.get("ff_mult", 2.0)),
            vae_hidden=int(arch_cfg.get("vae_hidden", 384)),
        )
        model.load_state_dict(state, strict=True)
        del state
        model = model.to(device=resolved_dev, dtype=param_dtype).eval()
        _keep_fp32_aux_buffers(model, resolved_dev)
        for param in model.parameters():
            param.requires_grad_(False)
        if checkpoint_dir is None and manifest_path is None and device is None:
            _LIVESYNTH_MODEL = model
        print(
            f"[Synth] Loaded clean-room '{LIVESYNTH_MODEL_ID}' on {resolved_dev} "
            f"(dtype={'bf16' if use_bf16 else 'fp32'}, dim={model.dim}, depth={model.depth})",
            flush=True,
        )
        return model


def warmup_livesynth(*, checkpoint_dir: Optional[Path] = None) -> None:
    """Load `livesynth-clean` and execute a 1-second BF16 warmup pass on its dedicated CUDA stream."""
    with _livesynth_lock:
        model = get_livesynth_model(checkpoint_dir=checkpoint_dir)
        dev = next(model.parameters()).device
        stream = _get_livesynth_stream() if dev.type == "cuda" else None
        stream_ctx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
        with torch.inference_mode(), stream_ctx:
            ref_dummy = torch.zeros((1, SYNTH_SR), device=dev, dtype=torch.float32)
            mpe_dummy = torch.zeros((1, int(SYNTH_FPS), MPE_DIM), device=dev, dtype=torch.float32)
            mpe_dummy[:, :, 0] = (60.0 - 21.0) / 88.0
            mpe_dummy[:, :, 1] = 0.75
            mpe_dummy[:, :, 5] = 1.0
            _ = model.synthesize(ref_dummy, mpe_dummy, euler_steps=4, seed=42)
        if stream is not None:
            stream.synchronize()
        elif dev.type == "cuda" and hasattr(torch.cuda, "synchronize"):
            torch.cuda.synchronize()


def _decode_ref_audio_b64(ref_audio_b64: str) -> tuple[np.ndarray, int]:
    """Decode base64-encoded audio (WAV/FLAC/MP3/OGG) into mono 48 kHz float32 waveform."""
    raw_b64 = (ref_audio_b64 or "").strip()
    if "," in raw_b64[:64] and raw_b64[:5].lower() == "data:":
        raw_b64 = raw_b64.split(",", 1)[1].strip()
    raw_b64 = "".join(raw_b64.split())
    if not raw_b64:
        raise HTTPException(400, "ref_audio_b64 is required")
    try:
        raw_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        raise HTTPException(400, f"Invalid base64 ref_audio_b64: {exc}") from exc
    if not raw_bytes:
        raise HTTPException(400, "ref_audio_b64 decoded to empty audio")
    if len(raw_bytes) > MAX_REF_AUDIO_BYTES:
        raise HTTPException(413, f"ref_audio_b64 exceeds {MAX_REF_AUDIO_BYTES // (1024 * 1024)} MiB limit")

    # Fast in-memory PCM16 WAV decode when RIFF/WAVE header is present; otherwise use MIT read_audio_array(bytes).
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                sr = int(wf.getframerate())
                ch = int(wf.getnchannels())
                sw = int(wf.getsampwidth())
                pcm = wf.readframes(wf.getnframes())
            if sw == 2:
                arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                if sr != SYNTH_SR:
                    arr = resample_audio(arr, sr, SYNTH_SR, axis=-1)
                return np.ascontiguousarray(arr[: int(MAX_REF_SECONDS * SYNTH_SR)], dtype=np.float32), SYNTH_SR
        except wave.Error:
            pass

    from acestep.audio_utils import read_audio_array

    try:
        arr, sr = read_audio_array(raw_bytes, always_2d=False)
    except Exception as exc:
        raise HTTPException(400, f"Could not decode ref_audio_b64: {exc}") from exc
    arr_np = np.asarray(arr, dtype=np.float32)
    if arr_np.ndim == 2:
        arr_np = arr_np.mean(axis=1 if arr_np.shape[1] <= 8 else 0)
    arr_np = arr_np.reshape(-1)
    if arr_np.size == 0:
        raise HTTPException(400, "Reference audio contains zero samples")
    if int(sr) != SYNTH_SR:
        arr_np = resample_audio(arr_np, int(sr), SYNTH_SR, axis=-1)
    return np.ascontiguousarray(arr_np[: int(MAX_REF_SECONDS * SYNTH_SR)], dtype=np.float32), SYNTH_SR


def _encode_wav_pcm16_bytes(mono_f32: np.ndarray, sample_rate: int = SYNTH_SR) -> bytes:
    """Encode mono float32 audio into deterministic 1-channel 16-bit PCM WAV bytes via PSF `wave`."""
    clipped = np.ascontiguousarray(np.clip(mono_f32.reshape(-1), -1.0, 1.0), dtype=np.float32)
    pcm16 = np.clip(np.rint(clipped * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class SynthNote(BaseModel):
    pitch: float = Field(..., ge=0.0, le=127.0)
    start_sec: float = Field(..., ge=0.0, le=MAX_RENDER_SECONDS)
    duration_sec: float = Field(..., gt=0.0, le=MAX_RENDER_SECONDS)
    velocity: float = Field(..., ge=0.0, le=127.0)
    bend_semitones: Optional[float] = Field(default=0.0, ge=-24.0, le=24.0)
    pressure: Optional[float] = Field(default=0.5, ge=0.0, le=1.0)
    slide: Optional[float] = Field(default=0.5, ge=0.0, le=1.0)

    model_config = ConfigDict(populate_by_name=True)


class SynthRenderRequest(BaseModel):
    ref_audio_b64: str
    notes: list[SynthNote] = Field(..., min_length=1, max_length=2048)
    duration_sec: Optional[float] = Field(default=None, ge=MIN_RENDER_SECONDS, le=MAX_RENDER_SECONDS)
    sample_rate: Optional[int] = Field(default=SYNTH_SR, ge=8000, le=192000)
    euler_steps: int = Field(default=8, ge=4, le=32)
    seed: Optional[int] = Field(default=None)

    model_config = ConfigDict(populate_by_name=True)


SynthRenderRequest.model_rebuild()


def render_synth_sync(
    req: SynthRenderRequest,
    *,
    model: Optional[LiveSynthModel] = None,
) -> dict[str, Any]:
    """Execute zero-shot `livesynth-clean` synthesis synchronously under `_livesynth_lock`."""
    t0 = time.monotonic()
    ref_mono, _ = _decode_ref_audio_b64(req.ref_audio_b64)
    if ref_mono.size < SYNTH_HOP:
        ref_mono = np.pad(ref_mono, (0, SYNTH_HOP - ref_mono.size), mode="constant")

    note_dicts = [n.model_dump() for n in req.notes]
    max_note_end = max(float(n["start_sec"]) + float(n["duration_sec"]) for n in note_dicts)
    target_dur = (
        float(req.duration_sec)
        if req.duration_sec is not None
        else min(MAX_RENDER_SECONDS, max(MIN_RENDER_SECONDS, max_note_end + 0.35))
    )
    n_frames = max(1, int(math.ceil(target_dur * SYNTH_FPS)))
    mpe_np = encode_polyphonic_mpe(note_dicts, n_frames=n_frames, start_sec=0.0, fps=SYNTH_FPS)

    with _livesynth_lock:
        active_model = model if model is not None else get_livesynth_model()
        dev = next(active_model.parameters()).device
        stream = _get_livesynth_stream() if dev.type == "cuda" else None
        stream_ctx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
        if stream is not None and hasattr(stream, "wait_stream") and hasattr(torch.cuda, "current_stream"):
            stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), stream_ctx:
            ref_t = torch.from_numpy(ref_mono).to(device=dev, dtype=torch.float32).unsqueeze(0)
            mpe_t = torch.from_numpy(mpe_np).to(device=dev, dtype=torch.float32).unsqueeze(0)
            wav_t = active_model.synthesize(
                ref_t,
                mpe_t,
                euler_steps=int(req.euler_steps),
                seed=req.seed,
            )
            peak = wav_t.abs().amax().clamp(min=1.0)
            wav_t = (wav_t / peak).clamp(-1.0, 1.0)
            wav_np = wav_t[0].float().cpu().numpy()
        if stream is not None:
            stream.synchronize()

    target_samples = max(1, int(round(target_dur * SYNTH_SR)))
    if wav_np.shape[0] > target_samples:
        wav_np = wav_np[:target_samples]
    elif wav_np.shape[0] < target_samples:
        wav_np = np.pad(wav_np, (0, target_samples - wav_np.shape[0]), mode="constant")

    out_sr = int(req.sample_rate or SYNTH_SR)
    if out_sr != SYNTH_SR:
        wav_np = np.ascontiguousarray(resample_audio(wav_np, SYNTH_SR, out_sr, axis=-1), dtype=np.float32)

    wav_bytes = _encode_wav_pcm16_bytes(wav_np, sample_rate=out_sr)
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    return {
        "audio_b64": base64.b64encode(wav_bytes).decode("ascii"),
        "sample_rate": out_sr,
        "duration_sec": round(float(wav_np.shape[0]) / float(out_sr), 4),
        "elapsed_ms": elapsed_ms,
    }


def register_synth_route(app: Any, verify_api_key: Any, wrap_response: Any) -> None:
    """Register `POST /v1/synth/render` on the bounded `utility_lane`."""

    @app.post("/v1/synth/render")
    async def synth_render_endpoint(
        req: SynthRenderRequest,
        request: Request,
        _: None = Depends(verify_api_key),
    ):
        if not is_livesynth_ready():
            raise HTTPException(503, "Neural synthesizer checkpoint is not staged yet")
        lane_sem = get_lane_semaphore(request.app.state, "synth_render")
        async with lane_sem:
            try:
                result = await asyncio.to_thread(render_synth_sync, req)
            except HTTPException:
                raise
            except FileNotFoundError as exc:
                raise HTTPException(503, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        return wrap_response(result)
