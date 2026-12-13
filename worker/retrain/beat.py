"""Gate 4 Clean-Room Frontier `BeatThisLive` (26.3M Large) Causal Beat/Downbeat Trainer + FP16/INT8 ONNX Exporter.

Trains a strictly causal MIT framewise beat & downbeat transformer (`BeatThisLive`, default
`dim=512, depth=6, heads=16`, ~26.3M params) on commercial-clean rhythm corpora (`SPDMX`, `GuitarSet`,
consented studio tracks — ZERO NC/SA/ND data):
  - Fixed `n_fft=2048` @ 22.05 kHz (`f_min=30 Hz`, `f_max=11 kHz`, Slaney-normalized, zero empty mel bins)
  - Bounded 30s (`1500`-frame) strictly causal sliding-window RoPE attention (`past_diff == 0.0`)
  - Future-shift target alignment (`label_shift_frames=2`, +40 ms causal compensation) + shift-tolerant BCE
  - 30s training crops with `±20%` tempo/rubato speed augmentation, RIR convolution, and SpecAugment
  - Real `mir_eval.beat` (70 ms) Beat & Downbeat F1 validation + FP16/INT8 ONNX parity checks
  - EMA (`0.999`), linear warmup + cosine LR, BF16/TF32 + DDP (`torchrun`), Spot watchdog, and fail-closed gates
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Iterator, Mapping, Optional, Sequence, Union

import numpy as np
from scipy.signal import fftconvolve
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler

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

BEAT_SAMPLE_RATE = 22050
BEAT_N_FFT = 2048
BEAT_HOP = 441  # exact 50 Hz frame rate
BEAT_FPS = BEAT_SAMPLE_RATE / float(BEAT_HOP)
N_MELS = 128
BEAT_MAX_CONTEXT_FRAMES = 1500  # 30.0s bounded causal streaming context

BEAT_QUALITY_GATES: dict[str, tuple[str, float]] = {
    "beat_f1": ("ge", 0.88),
    "downbeat_f1": ("ge", 0.78),
    "fp16_f1_drop": ("le", 0.005),
    "onnx_max_diff": ("le", 1e-4),
}

BEAT_METERS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 12)
RHYTHM_STRATUM_ORDER: tuple[str, ...] = ("mix", "stem", "acoustic")
RHYTHM_STRATUM_WEIGHTS: dict[str, float] = {
    "mix": 0.55,
    "stem": 0.25,
    "acoustic": 0.20,
}


def _onnx_export_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {"opset_version": 17, "do_constant_folding": True}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    return kwargs


class _PerFrameChannelRMSNorm2d(nn.Module):
    """Strictly per-frame channel RMSNorm over `[B, C, F, T]` (zero cross-time future leakage)."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.float().pow(2).mean(dim=1, keepdim=True) + self.eps).to(x.dtype)
        return x * inv_rms * self.weight


class _RMSNorm1d(nn.Module):
    """Per-token RMSNorm over `[B, T, D]` (strictly causal, zero cross-time dependency)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype)
        return x * inv_rms * self.weight


class CausalFrontend2dBlock(nn.Module):
    """Strictly causal 2D partial-frequency downsampling conv block (left-only time padding)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_f: int = 3,
        kernel_t: int = 3,
        stride_f: int = 2,
    ) -> None:
        super().__init__()
        self.pad_t = int(kernel_t) - 1
        self.pad_f = int(kernel_f) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_f, kernel_t),
            stride=(stride_f, 1),
            padding=0,
            bias=False,
        )
        self.norm = _PerFrameChannelRMSNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, F, T] -> pad last dim (T) strictly on the left
        y = F.pad(x, (self.pad_t, 0, self.pad_f, self.pad_f))
        return F.gelu(self.norm(self.conv(y)))


class CausalRotaryAttention(nn.Module):
    """ONNX-opset-17-native strictly causal bounded-window multi-head self-attention with dynamic RoPE."""

    def __init__(self, dim: int, heads: int = 16, max_context_frames: int = BEAT_MAX_CONTEXT_FRAMES) -> None:
        super().__init__()
        if dim % heads != 0 or (dim // heads) % 2 != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads} with even head_dim")
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.max_context_frames = max(1, int(max_context_frames))
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=False)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=False)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = self.head_dim // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        b, t, _ = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, T, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        pos = torch.arange(t, device=x.device, dtype=torch.float32)
        freqs = pos.unsqueeze(-1) * self.inv_freq.to(device=x.device, dtype=torch.float32).unsqueeze(0)
        cos = torch.cos(freqs).to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        sin = torch.sin(freqs).to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        q = self._apply_rope(q, cos, sin)
        k = self._apply_rope(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        idx = torch.arange(t, device=x.device, dtype=torch.int64)
        q_idx = idx.unsqueeze(1)
        k_idx = idx.unsqueeze(0)
        # Strict causal + bounded 30s sliding window: mask k > q AND (q - k) >= max_context_frames
        invalid_mask = ((k_idx > q_idx) | ((q_idx - k_idx) >= self.max_context_frames)).unsqueeze(0).unsqueeze(0)
        mask_val = torch.tensor(-1e4, device=x.device, dtype=scores.dtype)
        scores = torch.where(invalid_mask, mask_val, scores)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, self.dim)
        return self.out_proj(out)


class CausalTransformerBlock(nn.Module):
    """Pre-RMSNorm causal transformer block with bounded RoPE attention + SwiGLU feed-forward."""

    def __init__(
        self,
        dim: int,
        heads: int = 16,
        mlp_mult: int = 4,
        max_context_frames: int = BEAT_MAX_CONTEXT_FRAMES,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = _RMSNorm1d(dim)
        self.attn = CausalRotaryAttention(dim, heads=heads, max_context_frames=max_context_frames)
        self.norm2 = _RMSNorm1d(dim)
        hidden = int(dim * mlp_mult)
        self.ff_in = nn.Linear(dim, hidden * 2, bias=False)
        self.ff_out = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x)))
        h = self.ff_in(self.norm2(x))
        a, b = h.chunk(2, dim=-1)
        return x + self.drop(self.ff_out(F.silu(a) * b))


class BeatThisLive(nn.Module):
    """MIT `BeatThisLive` Large (~26.3M) strictly causal mel-spectrogram transformer (`[B, T, 128] -> [B, T, 2]`).

    Combines a left-padded 2D partial-frequency downsampling frontend with bounded-window causal
    RoPE self-attention blocks so output frame `t` depends strictly on input frames `<= t`.
    """

    def __init__(
        self,
        n_mels: int = N_MELS,
        dim: int = 512,
        depth: int = 6,
        heads: int = 16,
        max_context_frames: int = BEAT_MAX_CONTEXT_FRAMES,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_mels = int(n_mels)
        self.dim = int(dim)
        self.depth = int(depth)
        self.heads = int(heads)
        self.max_context_frames = int(max_context_frames)
        self.dropout = float(dropout)
        self.frontend = nn.Sequential(
            CausalFrontend2dBlock(1, 32, kernel_f=3, kernel_t=3, stride_f=2),
            CausalFrontend2dBlock(32, 64, kernel_f=3, kernel_t=3, stride_f=2),
            CausalFrontend2dBlock(64, 128, kernel_f=3, kernel_t=3, stride_f=2),
        )
        f_out = max(1, self.n_mels // 8)
        self.proj_in = nn.Linear(128 * f_out, self.dim, bias=False)
        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(
                    self.dim,
                    heads=self.heads,
                    max_context_frames=self.max_context_frames,
                    dropout=self.dropout,
                )
                for _ in range(self.depth)
            ]
        )
        self.final_norm = _RMSNorm1d(self.dim)
        self.head = nn.Linear(self.dim, 2)  # [beat_logit, downbeat_logit]
        with torch.no_grad():
            # Calibrated 50 Hz log-odds priors (~120 BPM beat 1/25, 4/4 downbeat 1/100) avoid step-0 bias shock
            self.head.bias.copy_(torch.tensor([-3.0, -4.4], dtype=self.head.bias.dtype))

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        # log_mel: [B, T, n_mels] -> [B, 1, n_mels, T]
        x = log_mel.transpose(1, 2).unsqueeze(1)
        h = self.frontend(x)  # [B, 128, F/8, T]
        b, c, f, t = h.shape
        seq = self.proj_in(h.permute(0, 3, 1, 2).reshape(b, t, c * f))
        for blk in self.blocks:
            seq = blk(seq)
        return self.head(self.final_norm(seq))


class _Fp16OnnxWrapper(nn.Module):
    """Wraps an FP16 `BeatThisLive` graph with FP32 I/O casts for universal ORT/WebGPU execution."""

    def __init__(self, model_fp16: BeatThisLive) -> None:
        super().__init__()
        self.model = model_fp16

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        return self.model(log_mel.to(torch.float16)).to(torch.float32)


_MEL_FB_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def build_beat_mel_filterbank(
    sr: int = BEAT_SAMPLE_RATE,
    n_fft: int = BEAT_N_FFT,
    n_mels: int = N_MELS,
    f_min: float = 30.0,
    f_max: float = 11000.0,
) -> np.ndarray:
    """Build exact Slaney area-normalized 128-bin mel filterbank at `n_fft=2048` (zero empty low-freq bins)."""
    key = (int(sr), int(n_fft), int(n_mels))
    if key in _MEL_FB_CACHE:
        return _MEL_FB_CACHE[key]
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    hi_hz = min(float(f_max), float(sr) * 0.5)
    lo_mel = 2595.0 * np.log10(1.0 + max(0.0, float(f_min)) / 700.0)
    hi_mel = 2595.0 * np.log10(1.0 + hi_hz / 700.0)
    mel_pts = np.linspace(lo_mel, hi_mel, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for m in range(n_mels):
        lo, c, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - lo) / max(c - lo, 1e-6)
        dn = (hi - freqs) / max(hi - c, 1e-6)
        w = np.maximum(0.0, np.minimum(up, dn))
        if float(w.sum()) <= 0.0:
            nearest = int(np.argmin(np.abs(freqs - c)))
            w[nearest] = 1.0
        # Slaney area normalization keeps energy density constant across narrow bass and wide treble bins
        w = w * (2.0 / max(hi - lo, 1e-6))
        fb[m] = w.astype(np.float32)
    _MEL_FB_CACHE[key] = fb
    return fb


def _compute_log_mel_50hz(mono: np.ndarray, sr: int) -> np.ndarray:
    """Zero-LGPL centered Slaney log-mel spectrogram at exact 50 Hz (`n_fft=2048, hop=441 @ 22.05 kHz`, zero empty bins)."""
    if sr != BEAT_SAMPLE_RATE:
        mono = resample_audio(mono, sr, BEAT_SAMPLE_RATE, axis=-1)
    mono = np.asarray(mono, dtype=np.float32).reshape(-1)
    # Center-pad by half an STFT window (`BEAT_N_FFT // 2 = 1024` samples = `46.44 ms`) so
    # frame `fi` is centered at exact sample `fi * BEAT_HOP` (`t = fi / BEAT_FPS`), avoiding
    # the `-46.4 ms` window-start offset against centered ground-truth beat timestamps.
    half_win = BEAT_N_FFT // 2
    padded = np.pad(mono, (half_win, half_win), mode="constant")
    win = np.hanning(BEAT_N_FFT).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(padded, BEAT_N_FFT)[::BEAT_HOP] * win
    mag2 = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).astype(np.float32)
    fb = build_beat_mel_filterbank(BEAT_SAMPLE_RATE, BEAT_N_FFT, N_MELS)
    mel = mag2 @ fb.T
    return np.log1p(1000.0 * np.maximum(mel, 0.0)).astype(np.float32)


def shift_tolerant_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    pos_weight: float = 1.0,
    downbeat_pos_weight: Optional[float] = None,
    downbeat_loss_weight: float = 3.0,
    tolerance_frames: int = 2,
) -> torch.Tensor:
    """Calibrated shift-tolerant binary cross-entropy (`±tolerance_frames`; `train_beat` uses ±3 = ±60 ms).

    Uses calibrated positive weights (`1.0` default for both beat and downbeat) so Bayes-optimal
    probabilities satisfy `sigmoid(z*) = q` centered at `0.50` without off-bar logit inflation.
    `downbeat_loss_weight` scales both positive and negative downbeat terms equally, balancing
    gradient share into the shared causal trunk while keeping probability calibration exact.
    """
    tol = max(1, int(tolerance_frames))
    k = 2 * tol + 1
    logits_f = logits.float()
    targets_f = targets.float()
    pooled_logits = F.max_pool1d(logits_f.transpose(1, 2), kernel_size=k, stride=1, padding=tol).transpose(1, 2)
    dilated_targets = F.max_pool1d(targets_f.transpose(1, 2), kernel_size=k, stride=1, padding=tol).transpose(1, 2)
    pw_beat = max(1e-3, float(pos_weight))
    pw_db = max(1e-3, float(pos_weight if downbeat_pos_weight is None else downbeat_pos_weight))
    pw = torch.tensor([pw_beat, pw_db], device=logits_f.device, dtype=torch.float32)
    pos_mask = (targets_f >= 0.5).to(torch.float32)
    neg_mask = (dilated_targets < 0.5).to(torch.float32)
    pos_bce = F.binary_cross_entropy_with_logits(pooled_logits, torch.ones_like(targets_f), reduction="none") * pos_mask * pw
    neg_bce = F.binary_cross_entropy_with_logits(logits_f, torch.zeros_like(targets_f), reduction="none") * neg_mask
    ch_num = (pos_bce + neg_bce).sum(dim=(0, 1))
    ch_den = (pos_mask * pw + neg_mask).sum(dim=(0, 1)).clamp_min(1.0)
    ch_loss = ch_num / ch_den
    w_db = max(0.0, float(downbeat_loss_weight))
    return (ch_loss[0] + w_db * ch_loss[1]) / (1.0 + w_db)


def _decode_peak_centers(
    probs: np.ndarray,
    *,
    fps: float = BEAT_FPS,
    threshold: float = 0.50,
    min_gap_sec: float = 0.20,
    nms_radius_frames: int = 3,
) -> list[tuple[float, float]]:
    """True `±nms_radius_frames` local-maximum peak picker with plateau centering and score-ordered NMS."""
    p = np.asarray(probs, dtype=np.float32).reshape(-1)
    n = int(p.size)
    if n == 0:
        return []
    r = max(1, int(nms_radius_frames))
    padded = np.pad(p, (r, r), mode="constant", constant_values=-np.inf)
    win_max = np.lib.stride_tricks.sliding_window_view(padded, 2 * r + 1).max(axis=1)
    is_peak = (p >= float(threshold)) & (p >= win_max)
    peak_indices = np.flatnonzero(is_peak)
    if peak_indices.size == 0:
        return []

    candidates: list[tuple[float, float]] = []
    run_start = int(peak_indices[0])
    run_prev = run_start
    for raw_idx in peak_indices[1:]:
        idx = int(raw_idx)
        if idx == run_prev + 1:
            run_prev = idx
        else:
            candidates.append((0.5 * float(run_start + run_prev), float(p[run_start])))
            run_start = idx
            run_prev = idx
    candidates.append((0.5 * float(run_start + run_prev), float(p[run_start])))

    min_gap = float(max(1, int(round(float(min_gap_sec) * float(fps)))))
    accepted: list[tuple[float, float]] = []
    for center, prob in sorted(candidates, key=lambda item: (-item[1], item[0])):
        if all(abs(center - prev_c) >= min_gap for prev_c, _ in accepted):
            accepted.append((center, prob))
    accepted.sort(key=lambda item: item[0])
    return accepted


def decode_beat_peaks(
    probs: np.ndarray,
    *,
    fps: float = BEAT_FPS,
    threshold: float = 0.50,
    min_gap_sec: float = 0.20,
    nms_radius_frames: int = 3,
    label_shift_frames: int = 2,
) -> np.ndarray:
    """Decode 1D calibrated framewise beat/downbeat probabilities via `±3`-frame local-max NMS into timestamps (seconds)."""
    peaks = _decode_peak_centers(
        probs,
        fps=fps,
        threshold=threshold,
        min_gap_sec=min_gap_sec,
        nms_radius_frames=nms_radius_frames,
    )
    if not peaks:
        return np.zeros((0,), dtype=np.float64)
    shift = float(int(label_shift_frames))
    inv_fps = 1.0 / float(fps)
    return np.asarray([max(0.0, (center - shift) * inv_fps) for center, _ in peaks], dtype=np.float64)


def _build_bar_phase_hmm(meters: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact row-stochastic `(log_init, log_trans, is_downbeat_state)` for beat-synchronous meter-phase Viterbi."""
    clean_meters = tuple(dict.fromkeys(int(m) for m in meters if int(m) >= 2))
    if not clean_meters:
        raise ValueError("meters must contain at least one integer >= 2")
    state_meta: list[tuple[int, int]] = []
    meter_to_start: dict[int, int] = {}
    for m in clean_meters:
        meter_to_start[m] = len(state_meta)
        for pos in range(m):
            state_meta.append((m, pos))
    n_states = len(state_meta)
    is_db = np.asarray([pos == 0 for _m, pos in state_meta], dtype=bool)

    p_per_meter = 1.0 / float(len(clean_meters))
    init_p = np.zeros(n_states, dtype=np.float64)
    for s_idx, (m, _pos) in enumerate(state_meta):
        init_p[s_idx] = p_per_meter / float(m)

    trans = np.zeros((n_states, n_states), dtype=np.float64)
    p_slip = 0.003
    p_switch = 0.015
    for s_idx, (m, pos) in enumerate(state_meta):
        base = meter_to_start[m]
        nxt = base + ((pos + 1) % m)
        used = 0.0
        # Inserted-beat slip (stay at non-downbeat phase; forbids back-to-back downbeats)
        if pos > 0:
            trans[s_idx, s_idx] += p_slip
            used += p_slip
        # Missed-beat slip (advance 2 positions; forbids `(m, 0) -> (m, 0)` back-to-back downbeats)
        skip_pos = (pos + 2) % m
        skip_dst = base + skip_pos
        if not (pos == 0 and skip_pos == 0) and skip_dst != nxt and skip_dst != s_idx:
            trans[s_idx, skip_dst] += p_slip
            used += p_slip
        # Real mid-song meter change strictly at bar boundary
        if pos == m - 1:
            for m2 in clean_meters:
                if m2 != m:
                    trans[s_idx, meter_to_start[m2]] += p_switch
                    used += p_switch
        trans[s_idx, nxt] += max(1e-6, 1.0 - used)

    neg_inf = -1e9
    log_init = np.where(init_p > 0.0, np.log(np.maximum(init_p, 1e-30)), neg_inf)
    log_trans = np.where(trans > 0.0, np.log(np.maximum(trans, 1e-30)), neg_inf)
    return log_init, log_trans, is_db


def decode_beats_and_downbeats(
    beat_probs: np.ndarray,
    downbeat_probs: np.ndarray,
    *,
    fps: float = BEAT_FPS,
    beat_threshold: float = 0.50,
    downbeat_threshold: float = 0.35,
    min_beat_gap_sec: float = 0.20,
    nms_radius_frames: int = 3,
    beat_lock_radius_frames: int = 1,
    label_shift_frames: int = 2,
    meters: Sequence[int] = BEAT_METERS,
    causal: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode calibrated beats via `±3`-frame local-max NMS and lock downbeats onto beats via meter-phase Viterbi DP."""
    bp = np.asarray(beat_probs, dtype=np.float32).reshape(-1)
    dp_arr = np.asarray(downbeat_probs, dtype=np.float32).reshape(-1)
    peaks = _decode_peak_centers(
        bp,
        fps=fps,
        threshold=beat_threshold,
        min_gap_sec=min_beat_gap_sec,
        nms_radius_frames=nms_radius_frames,
    )
    if not peaks:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    shift = float(int(label_shift_frames))
    inv_fps = 1.0 / float(fps)
    beat_times = np.asarray([max(0.0, (center - shift) * inv_fps) for center, _ in peaks], dtype=np.float64)
    n_db = int(dp_arr.size)
    if n_db == 0:
        return beat_times, np.zeros((0,), dtype=np.float64)

    lock_r = max(0, int(beat_lock_radius_frames))
    sync_probs = np.empty(len(peaks), dtype=np.float64)
    for idx, (center, _) in enumerate(peaks):
        lo = max(0, int(math.floor(center)) - lock_r)
        hi = min(n_db - 1, int(math.ceil(center)) + lock_r)
        sync_probs[idx] = float(np.max(dp_arr[lo : hi + 1])) if lo <= hi else 0.0

    if not causal and float(np.max(sync_probs)) < 0.05:
        return beat_times, np.zeros((0,), dtype=np.float64)

    eps = 1e-6
    p_clamped = np.clip(sync_probs, eps, 1.0 - eps)
    thr_clamped = min(1.0 - eps, max(eps, float(downbeat_threshold)))
    if abs(thr_clamped - 0.5) > 1e-9:
        z = np.log(p_clamped / (1.0 - p_clamped)) - math.log(thr_clamped / (1.0 - thr_clamped))
        p_eff = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    else:
        p_eff = p_clamped
    log_p = np.log(np.clip(p_eff, eps, 1.0 - eps))
    log_1mp = np.log(np.clip(1.0 - p_eff, eps, 1.0 - eps))

    log_init, log_trans, is_db = _build_bar_phase_hmm(meters)
    n_beats = len(peaks)
    n_states = int(log_init.size)
    dp_table = np.empty((n_beats, n_states), dtype=np.float64)
    backptr = np.zeros((n_beats, n_states), dtype=np.int32)

    dp_table[0] = log_init + np.where(is_db, log_p[0], log_1mp[0])
    state_arange = np.arange(n_states)
    for k in range(1, n_beats):
        scores = dp_table[k - 1][:, None] + log_trans
        best_prev = np.argmax(scores, axis=0)
        dp_table[k] = scores[best_prev, state_arange] + np.where(is_db, log_p[k], log_1mp[k])
        backptr[k] = best_prev

    if causal:
        states = np.argmax(dp_table, axis=1)
        active_mask = np.maximum.accumulate(sync_probs) >= 0.05
        return beat_times, beat_times[is_db[states] & active_mask]

    states = np.empty(n_beats, dtype=np.int32)
    states[n_beats - 1] = int(np.argmax(dp_table[n_beats - 1]))
    for k in range(n_beats - 2, -1, -1):
        states[k] = backptr[k + 1, states[k + 1]]

    return beat_times, beat_times[is_db[states]]


def _beat_f_measure(ref_times: Sequence[float], est_times: Sequence[float], *, window_sec: float = 0.07) -> float:
    """Compute standard 70 ms beat F-measure using `mir_eval.beat.f_measure` (pure numpy fallback if absent)."""
    ref = np.sort(np.asarray(ref_times, dtype=np.float64))
    est = np.sort(np.asarray(est_times, dtype=np.float64))
    if ref.size == 0 or est.size == 0:
        return 0.0
    try:
        import mir_eval.beat

        return float(mir_eval.beat.f_measure(ref, est, f_measure_threshold=window_sec))
    except ImportError:
        matched_r = 0
        used = np.zeros(est.size, dtype=bool)
        for r in ref:
            diffs = np.abs(est - r)
            diffs[used] = 1e9
            j = int(np.argmin(diffs))
            if diffs[j] <= window_sec:
                used[j] = True
                matched_r += 1
        prec = matched_r / float(est.size)
        rec = matched_r / float(ref.size)
        return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0


def quantize_tempo_sr(sr: int, tempo_factor: float, *, step_hz: int = 100) -> tuple[int, float]:
    """Quantize tempo-stretched sample rate to an exact multiple of `step_hz` (100 Hz) and return `(new_sr_int, actual_ratio)`."""
    alpha = max(0.80, min(1.20, float(tempo_factor)))
    step = max(1, int(step_hz))
    new_sr_int = max(8000, int(round((float(sr) / alpha) / float(step))) * step)
    actual_ratio = float(sr) / float(new_sr_int)
    return new_sr_int, actual_ratio


def _tempo_stretch_waveform_and_times(
    mono: np.ndarray,
    sr: int,
    beats: Sequence[float],
    downbeats: Sequence[float],
    tempo_factor: float,
    *,
    target_sr: Optional[int] = None,
) -> tuple[np.ndarray, list[float], list[float]]:
    """Exact deterministic tempo/speed stretch (`±20%`) quantized to 100 Hz with zero beat/downbeat timing drift."""
    dst_base_sr = int(target_sr) if target_sr is not None else int(sr)
    alpha = max(0.80, min(1.20, float(tempo_factor)))
    if abs(alpha - 1.0) < 1e-3:
        out_wav = resample_audio(mono, sr, dst_base_sr, axis=-1) if int(sr) != dst_base_sr else mono
        return out_wav, [float(t) for t in beats], [float(t) for t in downbeats]
    new_sr_int, actual_ratio = quantize_tempo_sr(dst_base_sr, alpha, step_hz=100)
    if new_sr_int == dst_base_sr:
        out_wav = resample_audio(mono, sr, dst_base_sr, axis=-1) if int(sr) != dst_base_sr else mono
        return out_wav, [float(t) for t in beats], [float(t) for t in downbeats]
    stretched = resample_audio(mono, sr, new_sr_int, axis=-1)
    scaled_beats = [float(t) / actual_ratio for t in beats]
    scaled_downbeats = [float(t) / actual_ratio for t in downbeats]
    return stretched, scaled_beats, scaled_downbeats


def _active_audio_end_sec(wav: np.ndarray, sr: int, *, amp_threshold: float = 1e-4) -> float:
    """Return exact timestamp (sec) immediately after the last sample with `|wav| > amp_threshold`."""
    arr = np.asarray(wav)
    n_samples = int(arr.shape[0]) if arr.ndim >= 1 else 0
    if n_samples == 0 or int(sr) <= 0:
        return 0.0
    thr = float(amp_threshold)
    block = max(1, int(sr))
    end = n_samples
    while end > 0:
        start = max(0, end - block)
        chunk = arr[start:end]
        if chunk.ndim > 1:
            active = np.any(np.abs(chunk) > thr, axis=1)
        else:
            active = np.abs(chunk) > thr
        nz = np.flatnonzero(active)
        if nz.size > 0:
            return float(start + int(nz[-1]) + 1) / float(sr)
        end = start
    return 0.0


def _sanitize_beat_annotations(
    beats: Sequence[float],
    downbeats: Sequence[float],
    *,
    active_audio_end: float,
    midi_dur: Optional[float] = None,
    max_time_sig_num: Optional[int] = None,
    eof_margin_sec: float = 0.15,
) -> Optional[tuple[list[float], list[float]]]:
    """Deterministic physical-integrity guard for rhythm annotations (applied identically to train & eval).

    - Rejects physically desynced MIDI/audio tracks (`abs(active_audio_end - midi_dur) > max(3.0, 0.05 * max(...))`)
      when `midi_dur > 0` (catches multi-track FluidSynth tempo collisions and multi-minute digital-silence tails).
    - Rejects barless/unmeasured scores (`max_time_sig_num >= 16` or `median_beats_per_bar >= 15.0`, e.g. `16/4..64/4`).
    - Clips beats and downbeats strictly to `0.0 <= t < active_audio_end - eof_margin_sec` (stripping trailing silence).
    - Preserves fast `> 220 BPM` compound eighth-note grids and inline-annotation fixtures (`midi_dur=None`).
    """
    act_end = float(active_audio_end)
    if not math.isfinite(act_end) or act_end <= 0.0:
        return None
    if midi_dur is not None:
        md = float(midi_dur)
        if math.isfinite(md) and md > 0.0:
            tol = max(3.0, 0.05 * max(act_end, md))
            if abs(act_end - md) > tol:
                return None
    if max_time_sig_num is not None and int(max_time_sig_num) >= 16:
        return None

    cutoff = act_end - max(0.0, float(eof_margin_sec))
    if cutoff <= 0.0:
        return None

    raw_b = np.asarray([float(t) for t in beats], dtype=np.float64)
    raw_b = raw_b[np.isfinite(raw_b) & (raw_b >= 0.0) & (raw_b < cutoff)]
    if raw_b.size == 0:
        return None
    raw_b.sort()

    raw_db = np.asarray([float(t) for t in downbeats], dtype=np.float64)
    raw_db = raw_db[np.isfinite(raw_db) & (raw_db >= 0.0) & (raw_db < cutoff)]
    if raw_db.size > 0:
        raw_db.sort()

    if raw_db.size >= 2 and raw_b.size >= 2:
        db_pos = np.searchsorted(raw_b, raw_db - 1e-3, side="left")
        bar_lens = np.diff(db_pos)
        bar_lens = bar_lens[bar_lens > 0]
        if bar_lens.size > 0 and float(np.median(bar_lens)) >= 15.0:
            return None
    elif raw_db.size == 1 and raw_b.size >= 15:
        tail_beats = int(np.sum(raw_b >= raw_db[0] - 1e-3))
        if tail_beats >= 15:
            return None

    return raw_b.tolist(), raw_db.tolist()


def _resolve_rhythm_metadata(
    rec: Mapping[str, Any],
) -> tuple[list[float], list[float], Optional[float], Optional[int]]:
    """Return `(beats, downbeats, midi_dur, max_time_sig_num)` from inline fields or bounded-LRU MIDI parse."""
    if rec.get("beats") is not None or rec.get("downbeats") is not None:
        raw_midi_dur = rec.get("midi_duration_sec")
        midi_dur = float(raw_midi_dur) if raw_midi_dur is not None else None
        raw_max_ts = rec.get("max_time_sig_num")
        max_ts = int(raw_max_ts) if raw_max_ts is not None else None
        return (
            [float(t) for t in (rec.get("beats") or ())],
            [float(t) for t in (rec.get("downbeats") or ())],
            midi_dur,
            max_ts,
        )
    midi_p = rec.get("midi_path")
    if isinstance(midi_p, (str, Path)) and str(midi_p) and Path(midi_p).is_file():
        retrain_dir = str(Path(__file__).resolve().parent)
        if retrain_dir not in sys.path:
            sys.path.insert(0, retrain_dir)
        from stage import load_midi_annotations_cached

        parsed, _ = load_midi_annotations_cached(midi_p)
        raw_dur = parsed.get("duration_sec")
        midi_dur = float(raw_dur) if raw_dur is not None else None
        raw_max_ts = parsed.get("max_time_sig_num")
        max_ts = int(raw_max_ts) if raw_max_ts is not None else None
        return (
            [float(t) for t in (parsed.get("beats") or ())],
            [float(t) for t in (parsed.get("downbeats") or ())],
            midi_dur,
            max_ts,
        )
    return [], [], None, None


def _resolve_beats_and_downbeats(rec: Mapping[str, Any]) -> tuple[list[float], list[float]]:
    """Return inline `(beats, downbeats)` when present, else lazily parse `midi_path` via bounded LRU cache."""
    beats, downbeats, _midi_dur, _max_ts = _resolve_rhythm_metadata(rec)
    return beats, downbeats


class RhythmCorpusDataset(Dataset):
    """30s (1500-frame) causal rhythm dataset with `±20%` tempo stretch, RIR, SpecAugment & future-shift targets."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        *,
        seq_frames: int = BEAT_MAX_CONTEXT_FRAMES,
        label_shift_frames: int = 2,
        augment: bool = True,
        rir_paths: Sequence[str] = (),
    ) -> None:
        self.items = items
        self.seq_frames = int(seq_frames)
        self.label_shift_frames = int(label_shift_frames)
        self.augment = bool(augment)
        self.rir_paths = [p for p in rir_paths if Path(p).is_file()]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        n_items = len(self.items)
        max_attempts = 16 if self.augment else min(n_items, 16)
        target_sec = float(self.seq_frames) / float(BEAT_FPS)
        crop_dur_sec = (target_sec * 1.22 + 1.4) if self.augment else (target_sec + 0.25)

        wav: Optional[np.ndarray] = None
        sr = BEAT_SAMPLE_RATE
        beats: list[float] = []
        downbeats: list[float] = []
        cur_idx = int(idx) % n_items

        for attempt in range(max(1, max_attempts)):
            if attempt > 0:
                if n_items <= 1:
                    break
                if self.augment:
                    cur_idx = (cur_idx + random.randint(1, n_items - 1)) % n_items
                else:
                    cur_idx = (int(idx) + attempt) % n_items
            rec = self.items[cur_idx]
            audio_path = str(rec["audio_path"])
            raw_beats, raw_downbeats, midi_dur, max_ts_num = _resolve_rhythm_metadata(rec)

            total_frames, info_sr, _ch = read_audio_info(audio_path)
            if total_frames > 0 and info_sr > 0:
                header_dur = float(total_frames) / float(info_sr)
                if (
                    _sanitize_beat_annotations(
                        raw_beats,
                        raw_downbeats,
                        active_audio_end=header_dur,
                        midi_dur=midi_dur,
                        max_time_sig_num=max_ts_num,
                    )
                    is None
                ):
                    continue

            crop_frames = max(1, int(math.ceil(crop_dur_sec * float(info_sr)))) if info_sr > 0 else 0
            cropped = False
            crop_start_sec = 0.0
            if total_frames > 0 and crop_frames > 0 and total_frames > crop_frames:
                start_frame = random.randint(0, total_frames - crop_frames) if self.augment else 0
                cand_wav, cand_sr = read_audio_crop(audio_path, start_frame=start_frame, num_frames=crop_frames, always_2d=False)
                crop_start_sec = float(start_frame) / float(cand_sr)
                cropped = True
            else:
                cand_wav, cand_sr = read_audio(audio_path, always_2d=False)
                if total_frames <= 0 and cand_wav.shape[0] > 0 and cand_sr > 0:
                    full_active_end = _active_audio_end_sec(cand_wav, cand_sr)
                    if (
                        _sanitize_beat_annotations(
                            raw_beats,
                            raw_downbeats,
                            active_audio_end=full_active_end,
                            midi_dur=midi_dur,
                            max_time_sig_num=max_ts_num,
                        )
                        is None
                    ):
                        continue
                crop_frames = max(1, int(math.ceil(crop_dur_sec * float(cand_sr))))
                if cand_wav.shape[0] > crop_frames:
                    start_frame = random.randint(0, int(cand_wav.shape[0]) - crop_frames) if self.augment else 0
                    cand_wav = cand_wav[start_frame : start_frame + crop_frames]
                    crop_start_sec = float(start_frame) / float(cand_sr)
                    cropped = True
            if cand_wav.ndim > 1:
                cand_wav = cand_wav.mean(axis=1)

            crop_active_end = _active_audio_end_sec(cand_wav, cand_sr)
            if cropped:
                if crop_active_end <= 0.15:
                    continue
                crop_cutoff = crop_active_end - 0.15
                cand_beats = [
                    float(t) - crop_start_sec
                    for t in raw_beats
                    if math.isfinite(float(t)) and crop_start_sec <= float(t) < crop_start_sec + crop_cutoff
                ]
                cand_downbeats = [
                    float(t) - crop_start_sec
                    for t in raw_downbeats
                    if math.isfinite(float(t)) and crop_start_sec <= float(t) < crop_start_sec + crop_cutoff
                ]
                if not cand_beats:
                    continue
            else:
                sanitized = _sanitize_beat_annotations(
                    raw_beats,
                    raw_downbeats,
                    active_audio_end=crop_active_end,
                    midi_dur=midi_dur,
                    max_time_sig_num=max_ts_num,
                )
                if sanitized is None:
                    continue
                cand_beats, cand_downbeats = sanitized

            wav = cand_wav
            sr = cand_sr
            beats = cand_beats
            downbeats = cand_downbeats
            break

        if wav is None:
            return (
                torch.zeros((self.seq_frames, N_MELS), dtype=torch.float32),
                torch.zeros((self.seq_frames, 2), dtype=torch.float32),
            )

        if self.augment:
            if random.random() < 0.75:
                wav, beats, downbeats = _tempo_stretch_waveform_and_times(
                    wav, sr, beats, downbeats, random.uniform(0.80, 1.20), target_sr=BEAT_SAMPLE_RATE
                )
                sr = BEAT_SAMPLE_RATE
            elif sr != BEAT_SAMPLE_RATE:
                wav = resample_audio(wav, sr, BEAT_SAMPLE_RATE, axis=-1)
                sr = BEAT_SAMPLE_RATE
            if self.rir_paths and random.random() < 0.30:
                rir, rsr = read_audio(random.choice(self.rir_paths), always_2d=False)
                if rir.ndim > 1:
                    rir = rir.mean(axis=1)
                if rsr != sr:
                    rir = resample_audio(rir, rsr, sr, axis=-1)
                if rir.size > 0:
                    # Trim RIR pre-delay to direct-path peak (0.0 ms timing shift) and normalize to unity L2 energy
                    peak_idx = int(np.argmax(np.abs(rir)))
                    rir = rir[peak_idx : peak_idx + sr]
                    l2 = float(np.sqrt(np.sum(rir.astype(np.float64) ** 2)))
                    if l2 > 1e-6:
                        rir = (rir / l2).astype(np.float32)
                        wav = fftconvolve(wav, rir, mode="full")[: wav.size].astype(np.float32)
            gain = 10.0 ** (random.uniform(-6.0, 6.0) / 20.0)
            wav = (wav * gain).astype(np.float32)

        mel = _compute_log_mel_50hz(wav, sr)
        n_frames = mel.shape[0]
        target = np.zeros((n_frames, 2), dtype=np.float32)
        shift = self.label_shift_frames
        for t in beats:
            fi = int(round(float(t) * BEAT_FPS)) + shift
            if 0 <= fi < n_frames:
                target[fi, 0] = 1.0
        for t in downbeats:
            fi = int(round(float(t) * BEAT_FPS)) + shift
            if 0 <= fi < n_frames:
                target[fi, 1] = 1.0

        if n_frames >= self.seq_frames:
            s0 = random.randint(0, n_frames - self.seq_frames) if self.augment else 0
            mel = mel[s0 : s0 + self.seq_frames]
            target = target[s0 : s0 + self.seq_frames]
        else:
            pad = self.seq_frames - n_frames
            mel = np.pad(mel, ((0, pad), (0, 0)), mode="constant")
            target = np.pad(target, ((0, pad), (0, 0)), mode="constant")

        if self.augment:
            # Lightweight SpecAugment masking frequency stripes without breaking rhythmic timing
            for _ in range(2):
                fw = random.randint(1, 14)
                f0 = random.randint(0, N_MELS - fw)
                mel[:, f0 : f0 + fw] = 0.0
        return torch.from_numpy(np.ascontiguousarray(mel, dtype=np.float32)), torch.from_numpy(target)


def classify_rhythm_stratum(rec: Mapping[str, Any]) -> str:
    """Classify a rhythm manifest record into its structured stratum (`mix`, `stem`, or `acoustic`)."""
    explicit = str(rec.get("stratum") or "").strip().lower()
    if explicit in RHYTHM_STRATUM_WEIGHTS:
        return explicit
    cid = str(rec.get("corpus_id") or rec.get("source") or "").strip().lower()
    if cid and cid != "spdmx":
        return "acoustic"
    audio_name = Path(str(rec.get("audio_path") or "")).name.lower()
    if audio_name == "mix.flac" or bool(rec.get("subset_multitrack")):
        return "mix"
    if cid == "spdmx":
        return "stem"
    return "acoustic"


class DistributedRhythmBalancedSampler(Sampler[int]):
    """Deterministic, DDP-sharded corpus-balanced sampler for rhythm training (`mix`, `stem`, `acoustic`).

    Eliminates SPDMX single-stem (`0.flac`) dominance and `guitarset` under-representation by allocating
    adaptive per-rank quotas over present strata (default `55%` full mixes `mix.flac`, `25%` single stems
    `0.flac`, `20%` acoustic/real performances), with deterministic cross-rank sharding via `set_epoch`.
    """

    def __init__(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        num_replicas: int = 1,
        rank: int = 0,
        epoch_samples: Optional[int] = None,
        stratum_weights: Optional[Mapping[str, float]] = None,
        seed: int = 42,
    ) -> None:
        if not items:
            raise ValueError("DistributedRhythmBalancedSampler requires a non-empty items sequence")
        if int(num_replicas) < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if not (0 <= int(rank) < int(num_replicas)):
            raise ValueError(f"rank must satisfy 0 <= rank < num_replicas ({num_replicas}), got {rank}")

        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0

        raw_weights = dict(RHYTHM_STRATUM_WEIGHTS if stratum_weights is None else stratum_weights)
        self.stratum_to_indices: dict[str, list[int]] = {}
        for idx, rec in enumerate(items):
            st = classify_rhythm_stratum(rec)
            self.stratum_to_indices.setdefault(st, []).append(idx)

        ordered_present = [s for s in RHYTHM_STRATUM_ORDER if s in self.stratum_to_indices]
        for s in sorted(self.stratum_to_indices.keys()):
            if s not in ordered_present:
                ordered_present.append(s)
        self.active_strata: tuple[str, ...] = tuple(ordered_present)

        active_raw = {s: max(0.0, float(raw_weights.get(s, 0.0))) for s in self.active_strata}
        total_w = sum(active_raw.values())
        if total_w <= 0.0:
            self.effective_weights = {s: 1.0 / float(len(self.active_strata)) for s in self.active_strata}
        else:
            self.effective_weights = {s: active_raw[s] / total_w for s in self.active_strata}

        base_total = int(epoch_samples) if (epoch_samples is not None and int(epoch_samples) > 0) else len(items)
        self.num_samples = max(1, math.ceil(base_total / float(self.num_replicas)))
        self.total_size = self.num_samples * self.num_replicas
        self.rank_stratum_counts = self._allocate_counts(self.num_samples)

    def _allocate_counts(self, total_slots: int) -> dict[str, int]:
        exact = {s: float(total_slots) * self.effective_weights[s] for s in self.active_strata}
        counts = {s: int(math.floor(exact[s])) for s in self.active_strata}
        rem = total_slots - sum(counts.values())
        if rem > 0:
            by_frac = sorted(self.active_strata, key=lambda s: (-(exact[s] - counts[s]), s))
            for s in by_frac[:rem]:
                counts[s] += 1
        if total_slots >= len(self.active_strata):
            for s in self.active_strata:
                if counts[s] == 0 and self.effective_weights[s] > 0.0:
                    donor = max(self.active_strata, key=lambda k: (counts[k], k))
                    if counts[donor] > 1:
                        counts[donor] -= 1
                        counts[s] += 1
        return counts

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        rank_indices: list[int] = []
        for s_pos, stratum in enumerate(self.active_strata):
            per_rank_need = self.rank_stratum_counts[stratum]
            if per_rank_need <= 0:
                continue
            pool = self.stratum_to_indices[stratum]
            u = len(pool)
            need_global = per_rank_need * self.num_replicas
            global_rng = random.Random(
                (self.seed * 1000003) ^ (self.epoch * 9176) ^ ((s_pos + 1) * 2654435761)
            )
            full_passes, rem = divmod(need_global, u)
            seq: list[int] = []
            for _ in range(full_passes):
                pass_copy = list(pool)
                global_rng.shuffle(pass_copy)
                seq.extend(pass_copy)
            if rem > 0:
                rem_copy = list(pool)
                global_rng.shuffle(rem_copy)
                seq.extend(rem_copy[:rem])
            rank_indices.extend(seq[self.rank : need_global : self.num_replicas])

        mix_rng = random.Random((self.seed * 1000003) ^ (self.epoch * 192837) ^ (self.rank * 65537))
        mix_rng.shuffle(rank_indices)
        return iter(rank_indices)


def _select_stratified_val_items(
    val_items: Sequence[dict[str, Any]],
    max_items: int,
) -> list[dict[str, Any]]:
    """Deterministically select up to `max_items` unmodified validation items spanning all present strata."""
    if max_items <= 0 or len(val_items) <= max_items:
        return list(val_items)
    by_stratum: dict[str, list[dict[str, Any]]] = {}
    for rec in val_items:
        by_stratum.setdefault(classify_rhythm_stratum(rec), []).append(rec)
    ordered = [s for s in RHYTHM_STRATUM_ORDER if s in by_stratum]
    for s in sorted(by_stratum.keys()):
        if s not in ordered:
            ordered.append(s)

    quotas = {s: 0 for s in ordered}
    remaining = int(max_items)
    active = list(ordered)
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        next_active: list[str] = []
        progressed = False
        for s in active:
            avail = len(by_stratum[s]) - quotas[s]
            if avail <= 0:
                continue
            take = min(avail, share, remaining)
            quotas[s] += take
            remaining -= take
            progressed = True
            if len(by_stratum[s]) - quotas[s] > 0:
                next_active.append(s)
            if remaining == 0:
                break
        if not progressed:
            break
        active = next_active

    selected: list[dict[str, Any]] = []
    for s in ordered:
        bucket = by_stratum[s]
        k = quotas[s]
        if k >= len(bucket):
            selected.extend(bucket)
        elif k > 0:
            indices = [int(i * len(bucket) // k) for i in range(k)]
            selected.extend(bucket[i] for i in indices)
    return selected


def _causal_overlap_add_chunks(
    mel: np.ndarray,
    run_chunk: Any,
    *,
    window_frames: int = BEAT_MAX_CONTEXT_FRAMES,
    hop_frames: Optional[int] = None,
) -> np.ndarray:
    """Bounded strictly-causal sliding-window overlap-add over `[T, n_mels]` -> `[T, 2]`.

    Every forward call sees `T_chunk <= window_frames` (preventing RoPE extrapolation and O(T^2) VRAM OOM
    on 3–5+ min tracks), and each subsequent chunk crossfades strictly over the trailing half of its overlap
    so newly blended frames always receive >= overlap/2 frames of causal warmup context.
    """
    mel_np = np.asarray(mel, dtype=np.float32)
    total_frames = int(mel_np.shape[0])
    win = max(16, int(window_frames))
    hop = max(1, min(win - 1, (win // 2) if hop_frames is None else int(hop_frames)))
    if total_frames <= win:
        return np.asarray(run_chunk(mel_np), dtype=np.float32)

    starts: list[int] = []
    pos = 0
    while pos + win < total_frames:
        starts.append(pos)
        pos += hop
    tail_start = max(0, total_frames - win)
    if not starts or starts[-1] != tail_start:
        starts.append(tail_start)

    out = np.zeros((total_frames, 2), dtype=np.float32)
    max_fade = max(1, (win - hop) // 2)
    prev_end = 0
    for s0 in starts:
        e0 = min(total_frames, s0 + win)
        chunk_out = np.asarray(run_chunk(mel_np[s0:e0]), dtype=np.float32)
        if prev_end == 0:
            out[s0:e0] = chunk_out
            prev_end = e0
            continue
        ov = prev_end - s0
        if ov > 0:
            cf = max(1, min(ov // 2, max_fade)) if ov >= 2 else 1
            alpha = (0.5 * (1.0 - np.cos(np.pi * (np.arange(cf, dtype=np.float32) + 0.5) / float(cf))))[:, None]
            fade_dst_start = prev_end - cf
            fade_src_start = ov - cf
            out[fade_dst_start:prev_end] = (
                (1.0 - alpha) * out[fade_dst_start:prev_end] + alpha * chunk_out[fade_src_start:ov]
            )
        if e0 > prev_end:
            out[prev_end:e0] = chunk_out[ov:]
        prev_end = e0
    return out


def infer_beat_chunked(
    model: BeatThisLive,
    mel: np.ndarray,
    *,
    device: str = "cpu",
    window_frames: Optional[int] = None,
    hop_frames: Optional[int] = None,
) -> np.ndarray:
    """Run bounded causal overlap-add PyTorch inference returning framewise probabilities `[T, 2]`."""
    eff_win = int(window_frames) if window_frames is not None else min(
        int(getattr(model, "max_context_frames", BEAT_MAX_CONTEXT_FRAMES)),
        BEAT_MAX_CONTEXT_FRAMES,
    )
    use_amp = str(device).startswith("cuda")

    def _run(chunk_mel: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(chunk_mel, dtype=np.float32)).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x)
        return torch.sigmoid(logits.float()).cpu().numpy()[0]

    return _causal_overlap_add_chunks(mel, _run, window_frames=eff_win, hop_frames=hop_frames)


def infer_beat_onnx_chunked(
    sess: Any,
    input_name: str,
    mel: np.ndarray,
    *,
    window_frames: int = BEAT_MAX_CONTEXT_FRAMES,
    hop_frames: Optional[int] = None,
) -> np.ndarray:
    """Run bounded causal overlap-add ONNXRuntime inference returning framewise probabilities `[T, 2]`."""
    def _run(chunk_mel: np.ndarray) -> np.ndarray:
        logits = np.asarray(
            sess.run(None, {input_name: np.ascontiguousarray(chunk_mel[None, :, :], dtype=np.float32)})[0],
            dtype=np.float32,
        )[0]
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

    return _causal_overlap_add_chunks(mel, _run, window_frames=window_frames, hop_frames=hop_frames)


def evaluate_beat_tracker(
    model: BeatThisLive,
    val_items: list[dict[str, Any]],
    *,
    device: str,
    label_shift_frames: int = 2,
    max_items: int = 192,
    window_frames: Optional[int] = None,
) -> dict[str, float]:
    """Evaluate held-out Beat and Downbeat 70 ms F1 (overall + per stratum) via `mir_eval.beat`."""
    if not val_items:
        return {}
    eval_items = _select_stratified_val_items(val_items, max_items=max_items)
    model.eval()
    beat_f1s: list[float] = []
    downbeat_f1s: list[float] = []
    stratum_beat_f1s: dict[str, list[float]] = {}
    stratum_db_f1s: dict[str, list[float]] = {}
    eval_skipped_corrupt = 0

    def _eval_one(rec: Mapping[str, Any]) -> bool:
        nonlocal eval_skipped_corrupt
        wav, sr = read_audio(rec["audio_path"], always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        active_end = _active_audio_end_sec(wav, sr)
        raw_b, raw_db, midi_dur, max_ts_num = _resolve_rhythm_metadata(rec)
        sanitized = _sanitize_beat_annotations(
            raw_b,
            raw_db,
            active_audio_end=active_end,
            midi_dur=midi_dur,
            max_time_sig_num=max_ts_num,
        )
        if sanitized is None:
            eval_skipped_corrupt += 1
            return False
        ref_b, ref_db = sanitized
        mel = _compute_log_mel_50hz(wav, sr)
        if mel.shape[0] < 8:
            return False
        probs = infer_beat_chunked(model, mel, device=device, window_frames=window_frames)
        est_b, est_db = decode_beats_and_downbeats(
            probs[:, 0],
            probs[:, 1],
            label_shift_frames=label_shift_frames,
        )
        stratum = classify_rhythm_stratum(rec)
        if ref_b:
            bf1 = _beat_f_measure(ref_b, est_b)
            beat_f1s.append(bf1)
            stratum_beat_f1s.setdefault(stratum, []).append(bf1)
        if ref_db:
            df1 = _beat_f_measure(ref_db, est_db)
            downbeat_f1s.append(df1)
            stratum_db_f1s.setdefault(stratum, []).append(df1)
        return bool(ref_b)

    with torch.no_grad():
        for rec in eval_items:
            _eval_one(rec)

        present_strata = {classify_rhythm_stratum(rec) for rec in eval_items}
        missing_strata = [s for s in sorted(present_strata) if not stratum_beat_f1s.get(s)]
        if missing_strata:
            seen_ids = {id(rec) for rec in eval_items}
            for stratum in missing_strata:
                for rec in val_items:
                    if id(rec) in seen_ids or classify_rhythm_stratum(rec) != stratum:
                        continue
                    seen_ids.add(id(rec))
                    if _eval_one(rec):
                        break

    model.train()
    if eval_skipped_corrupt > 0:
        print(
            f"[retrain-beat] eval_skipped_corrupt={eval_skipped_corrupt}/{len(eval_items)} "
            f"(valid={len(beat_f1s)})",
            flush=True,
        )
        still_missing = [s for s in sorted(present_strata) if not stratum_beat_f1s.get(s)]
        if still_missing:
            raise RuntimeError(
                f"Beat evaluation has 0 valid items in stratum(s) {still_missing} after skipping "
                f"{eval_skipped_corrupt} physically corrupt record(s)"
            )
    metrics: dict[str, float] = {"eval_skipped_corrupt": float(eval_skipped_corrupt)}
    if beat_f1s:
        metrics["beat_f1"] = round(float(np.mean(beat_f1s)), 5)
    if downbeat_f1s:
        metrics["downbeat_f1"] = round(float(np.mean(downbeat_f1s)), 5)
    for stratum in RHYTHM_STRATUM_ORDER:
        if stratum_beat_f1s.get(stratum):
            metrics[f"{stratum}_beat_f1"] = round(float(np.mean(stratum_beat_f1s[stratum])), 5)
        if stratum_db_f1s.get(stratum):
            metrics[f"{stratum}_downbeat_f1"] = round(float(np.mean(stratum_db_f1s[stratum])), 5)
    return metrics


def export_beat_onnx(model: BeatThisLive, out_dir: Path) -> tuple[Path, Path, Optional[Path]]:
    """Export `BeatThisLive` causal transformer to FP32, FP16, and optional INT8 ONNX."""
    out_dir.mkdir(parents=True, exist_ok=True)
    export_kwargs = _onnx_export_kwargs()
    model_fp32 = BeatThisLive(
        n_mels=model.n_mels,
        dim=model.dim,
        depth=model.depth,
        heads=model.heads,
        max_context_frames=model.max_context_frames,
    ).cpu().eval()
    model_fp32.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()}, strict=True)

    dummy = torch.zeros((1, 250, model.n_mels), dtype=torch.float32)
    onnx_fp32 = out_dir / "beat-live.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model_fp32,
            (dummy,),
            str(onnx_fp32),
            input_names=["log_mel"],
            output_names=["beat_downbeat_logits"],
            dynamic_axes={"log_mel": {0: "batch", 1: "frames"}, "beat_downbeat_logits": {0: "batch", 1: "frames"}},
            **export_kwargs,
        )

    model_fp16 = BeatThisLive(
        n_mels=model.n_mels,
        dim=model.dim,
        depth=model.depth,
        heads=model.heads,
        max_context_frames=model.max_context_frames,
    ).cpu().eval()
    model_fp16.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()}, strict=True)
    model_fp16 = model_fp16.half()
    wrapper_fp16 = _Fp16OnnxWrapper(model_fp16).eval()
    onnx_fp16 = out_dir / "beat-live-fp16.onnx"
    with torch.no_grad():
        torch.onnx.export(
            wrapper_fp16,
            (dummy,),
            str(onnx_fp16),
            input_names=["log_mel"],
            output_names=["beat_downbeat_logits"],
            dynamic_axes={"log_mel": {0: "batch", 1: "frames"}, "beat_downbeat_logits": {0: "batch", 1: "frames"}},
            **export_kwargs,
        )

    onnx_int8: Optional[Path] = None
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        cand = out_dir / "beat-live-int8.onnx"
        quantize_dynamic(str(onnx_fp32), str(cand), weight_type=QuantType.QUInt8)
        onnx_int8 = cand
    except Exception as exc:
        print(f"[retrain-beat] Dynamic INT8 quantization skipped ({exc}); FP32 + FP16 ONNX exported.", flush=True)
    return onnx_fp32, onnx_fp16, onnx_int8


def verify_beat_onnx_fp16_parity(
    onnx_fp32: Path,
    onnx_fp16: Path,
    val_items: Sequence[dict[str, Any]] = (),
    *,
    label_shift_frames: int = 2,
    model: Optional[BeatThisLive] = None,
) -> dict[str, float]:
    """Measure exact PyTorch-vs-ONNX FP32 `onnx_max_diff`, FP32-vs-FP16 logit MAE, and beat F1 parity drop."""
    import onnxruntime as ort

    sess32 = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
    sess16 = ort.InferenceSession(str(onnx_fp16), providers=["CPUExecutionProvider"])
    inp32 = sess32.get_inputs()[0].name
    inp16 = sess16.get_inputs()[0].name

    rng = np.random.default_rng(7)
    sample = rng.standard_normal((1, 200, N_MELS)).astype(np.float32) * 0.5
    o32 = np.asarray(sess32.run(None, {inp32: sample})[0], dtype=np.float32)
    o16 = np.asarray(sess16.run(None, {inp16: sample})[0], dtype=np.float32)
    logit_mae = float(np.mean(np.abs(o32 - o16)))

    result: dict[str, float] = {"fp16_logit_mae": round(logit_mae, 6)}
    if model is not None:
        model_cpu = model.cpu().eval()
        with torch.no_grad():
            pt_out = model_cpu(torch.from_numpy(sample)).numpy()
        result["onnx_max_diff"] = round(float(np.max(np.abs(pt_out - o32))), 8)

    f1_32: list[float] = []
    f1_16: list[float] = []
    for rec in _select_stratified_val_items(list(val_items), max_items=32):
        wav, sr = read_audio(rec["audio_path"], always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        active_end = _active_audio_end_sec(wav, sr)
        raw_b, raw_db, midi_dur, max_ts_num = _resolve_rhythm_metadata(rec)
        sanitized = _sanitize_beat_annotations(
            raw_b,
            raw_db,
            active_audio_end=active_end,
            midi_dur=midi_dur,
            max_time_sig_num=max_ts_num,
        )
        if sanitized is None:
            continue
        ref_b, _ = sanitized
        mel = _compute_log_mel_50hz(wav, sr)
        p32 = infer_beat_onnx_chunked(sess32, inp32, mel)[:, 0]
        p16 = infer_beat_onnx_chunked(sess16, inp16, mel)[:, 0]
        f1_32.append(_beat_f_measure(ref_b, decode_beat_peaks(p32, label_shift_frames=label_shift_frames)))
        f1_16.append(_beat_f_measure(ref_b, decode_beat_peaks(p16, label_shift_frames=label_shift_frames)))
    fp16_drop = max(0.0, float(np.mean(f1_32) - np.mean(f1_16))) if f1_32 else 0.0
    result["fp16_f1_drop"] = round(fp16_drop, 6)
    return result


_BEAT_EVAL_GATE_KEYS: tuple[str, ...] = ("beat_f1", "downbeat_f1")


def _beat_checkpoint_score(val_m: Mapping[str, float]) -> float:
    """Score validation metrics by `beat_f1 + 1.2*downbeat_f1` with a `+10.0` all-eval-gates-pass tier."""
    beat_f1 = float(val_m.get("beat_f1", 0.0))
    downbeat_f1 = float(val_m.get("downbeat_f1", 0.0))
    passes_all = True
    for key in _BEAT_EVAL_GATE_KEYS:
        if key not in val_m:
            passes_all = False
            break
        op, thr = BEAT_QUALITY_GATES[key]
        val = float(val_m[key])
        if not math.isfinite(val) or (op == "ge" and val < thr) or (op == "le" and val > thr):
            passes_all = False
            break
    return (10.0 if passes_all else 0.0) + beat_f1 + 1.2 * downbeat_f1


def train_beat(
    *,
    manifest_path: Path,
    out_dir: Path,
    bucket: Any = None,
    gcs_prefix: str = "cleanroom/beat-this-live",
    steps: int = 120000,
    batch_size: int = 16,
    lr: float = 3e-4,
    warmup_steps: int = 2000,
    ema_decay: float = 0.999,
    dim: int = 512,
    depth: int = 6,
    heads: int = 16,
    seq_frames: int = BEAT_MAX_CONTEXT_FRAMES,
    label_shift_frames: int = 2,
    tolerance_frames: int = 3,
    downbeat_loss_weight: float = 3.0,
    save_every: int = 2000,
    eval_every: int = 2500,
    max_wall_sec: int = DEFAULT_MAX_WALL_SEC,
    enforce_quality_gates: bool = True,
    init_from: Optional[Union[Path, str]] = None,
    device: Optional[str] = None,
) -> dict[str, Any]:
    configure_blackwell_runtime()
    rank, local_rank, world_size = init_ddp()
    is_main = rank == 0

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prov = validate_corpus_provenance(manifest)
    validate_manifest_for_target(manifest, target="beat")
    train_items = list(manifest.get("train") or [])
    val_items = list(manifest.get("val") or [])
    rir_paths = list(manifest.get("rirs") or ())
    if not train_items:
        raise RuntimeError(f"No train items in rhythm manifest: {manifest_path}")

    dev = device or (f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_model = BeatThisLive(n_mels=N_MELS, dim=dim, depth=depth, heads=heads, max_context_frames=seq_frames).to(dev)
    ema = ModelEMA(raw_model, decay=ema_decay)
    model: nn.Module = raw_model
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if dev.startswith("cuda") else None)
    model = maybe_compile_model(model)

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = build_warmup_cosine_scheduler(optim, warmup_steps=warmup_steps, total_steps=steps, min_lr_ratio=0.02)

    local_ckpt = out_dir / "latest_ckpt.pt"
    best_ckpt = out_dir / "best_ckpt.pt"
    step = 0
    best_f1 = -1.0
    epoch = 0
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
        best_f1 = float(ckpt.get("best_f1", -1.0))
        epoch = int(ckpt.get("epoch", 0))
    elif init_from is not None and str(init_from).strip():
        init_path = Path(init_from)
        if not init_path.is_file():
            raise FileNotFoundError(f"Warm-start checkpoint not found: {init_path}")
        init_state = load_checkpoint_safe(init_path)
        if isinstance(init_state, Mapping) and "model" in init_state:
            weights = init_state["model"]
            src_step = init_state.get("step")
        elif isinstance(init_state, Mapping) and init_state and all(isinstance(v, torch.Tensor) for v in init_state.values()):
            weights = init_state
            src_step = None
        else:
            raise ValueError(f"Warm-start checkpoint missing 'model' state_dict: {init_path}")
        unwrap_model(model).load_state_dict(weights, strict=True)
        ema = ModelEMA(unwrap_model(model), decay=ema_decay)
        ddp_barrier(world_size)
        if is_main:
            print(
                f"[retrain-beat] Warm-started model + EMA from {init_path} "
                f"(source_step={src_step}, fresh optim/sched for {steps} steps @ lr={lr})",
                flush=True,
            )

    dataset = RhythmCorpusDataset(
        train_items,
        seq_frames=seq_frames,
        label_shift_frames=label_shift_frames,
        augment=True,
        rir_paths=rir_paths,
    )
    sampler = DistributedRhythmBalancedSampler(
        train_items,
        num_replicas=world_size,
        rank=rank,
    )
    num_workers = resolve_num_workers(dev, default_cap=6)
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, max(1, len(dataset))),
        shuffle=False,
        sampler=sampler,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=dev.startswith("cuda"),
        persistent_workers=(num_workers > 0),
    )

    budget = SliceBudget(max_wall_sec=max_wall_sec, enable_spot_watchdog=is_main)
    budget.install_signal_handlers()
    syncer = MilestoneSyncer(bucket=bucket, out_dir=out_dir, gcs_prefix=gcs_prefix) if is_main else None
    if syncer is not None:
        syncer.start()

    handed_off = False
    last_loss = 0.0
    last_val_metrics: dict[str, float] = {}
    try:
        model.train()
        while step < steps:
            sampler.set_epoch(epoch)
            epoch += 1
            for mel_b, tgt_b in loader:
                if step >= steps:
                    break
                if budget.should_stop(world_size=world_size, device=dev):
                    ddp_save_checkpoint_atomic(
                        lambda: {
                            "step": step,
                            "epoch": epoch,
                            "best_f1": best_f1,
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
                mel_b = mel_b.to(dev, non_blocking=True)
                tgt_b = tgt_b.to(dev, non_blocking=True)
                optim.zero_grad(set_to_none=True)
                use_amp = dev.startswith("cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits = model(mel_b)
                    loss = shift_tolerant_bce_loss(
                        logits,
                        tgt_b,
                        pos_weight=1.0,
                        downbeat_loss_weight=downbeat_loss_weight,
                        tolerance_frames=tolerance_frames,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optim.step()
                sched.step()
                ema.update(model)
                step += 1
                last_loss = float(loss.detach().item())

                if step % save_every == 0 or step == steps:
                    ddp_save_checkpoint_atomic(
                        lambda: {
                            "step": step,
                            "epoch": epoch,
                            "best_f1": best_f1,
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
                        if val_items:
                            eval_net = ema.clone_eval_model(model).to(dev)
                            val_m = evaluate_beat_tracker(eval_net, val_items, device=dev, label_shift_frames=label_shift_frames)
                            last_val_metrics = val_m
                            score = _beat_checkpoint_score(val_m)
                            if score > best_f1:
                                best_f1 = score
                                save_checkpoint_atomic(
                                    {"step": step, "best_f1": best_f1, "model": eval_net.state_dict(), "val_metrics": val_m},
                                    best_ckpt,
                                )
                            del eval_net
                        append_eval_history(out_dir, {"model": "beat-this-live-clean", "step": step, "loss": round(last_loss, 5), **val_m})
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

    onnx_fp32, onnx_fp16, onnx_int8 = export_beat_onnx(export_net, out_dir)
    parity = verify_beat_onnx_fp16_parity(
        onnx_fp32,
        onnx_fp16,
        val_items,
        label_shift_frames=label_shift_frames,
        model=export_net,
    )
    last_val_metrics.update(parity)

    extras: list[Path] = [onnx_fp16]
    if onnx_int8 is not None:
        extras.append(onnx_int8)
    return publish_clean_artifact_bundle(
        bucket=bucket,
        out_dir=out_dir,
        gcs_prefix=gcs_prefix,
        model_id="beat-this-live-clean",
        primary_file=onnx_fp32,
        extra_files=tuple(extras),
        repo_url="https://github.com/CPJKU/beat_this_live",
        training_data_audit=prov["audit_tag"],
        metrics=last_val_metrics if last_val_metrics else None,
        quality_gates=BEAT_QUALITY_GATES if enforce_quality_gates else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 4 Clean-Room Frontier BeatThisLive (26.3M) Causal Trainer.")
    parser.add_argument("--bucket", type=str, default=resolve_gcs_bucket())
    parser.add_argument("--gcs-prefix", type=str, default=os.environ.get("RETRAIN_GCS_PREFIX", "cleanroom/beat-this-live"))
    parser.add_argument("--gcs-mount", type=Path, default=Path(os.environ.get("GCS_MOUNT_DIR", "/mnt/gcs")))
    parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get("RETRAIN_WORK_DIR", "/mnt/nvme/cleanroom-beat")))
    parser.add_argument("--steps", type=int, default=int(os.environ.get("PRETRAIN_STEPS", "120000")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("PRETRAIN_BATCH_SIZE", "16")))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("PRETRAIN_LR", "3e-4")))
    parser.add_argument("--warmup-steps", type=int, default=int(os.environ.get("PRETRAIN_WARMUP_STEPS", "2000")))
    parser.add_argument("--dim", type=int, default=int(os.environ.get("BEAT_DIM", "512")))
    parser.add_argument("--depth", type=int, default=int(os.environ.get("BEAT_DEPTH", "6")))
    parser.add_argument("--heads", type=int, default=int(os.environ.get("BEAT_HEADS", "16")))
    parser.add_argument("--save-every", type=int, default=int(os.environ.get("PRETRAIN_SAVE_EVERY", "2000")))
    parser.add_argument("--eval-every", type=int, default=int(os.environ.get("PRETRAIN_EVAL_EVERY", "2500")))
    parser.add_argument("--max-wall-sec", type=int, default=int(os.environ.get("PRETRAIN_MAX_WALL_SEC", "0")))
    parser.add_argument("--init-from", type=str, default=os.environ.get("RETRAIN_INIT_FROM", ""))
    args = parser.parse_args()

    bucket = None
    if args.bucket:
        from google.cloud import storage

        bucket = storage.Client().bucket(args.bucket)
    prepared_root = resolve_prepared_root(args.gcs_mount, args.work_dir, f"{args.gcs_prefix}/prepared")
    train_beat(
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
        save_every=args.save_every,
        eval_every=args.eval_every,
        max_wall_sec=args.max_wall_sec,
        init_from=(Path(args.init_from) if args.init_from.strip() else None),
    )


if __name__ == "__main__":
    main()
