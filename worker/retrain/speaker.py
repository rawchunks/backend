"""Gate 4 Clean-Room Frontier `ReDimNet` (ReDimNet2-B6, ~12.3M) Speaker Verification + Clean-Room NAP Trainer.

Trains a 6-stage bidirectional 2D<->1D `ReDimNet` encoder matching PalabraAI ReDimNet2-B6 capacity
(selective `stride_t=2` temporal pooling at stages 3 & 5, ConvNeXt-1D depthwise blocks, multi-stage
weighted aggregation, attentive statistics pooling -> 192-d L2-normalized embedding) strictly on
commercial-clean consented speech/singing corpora (ZERO VoxCeleb2, ZERO TidyVoiceX, ZERO CommonVoice):
  - Pure opset-17 Conv1d `MelFrontend` with 0.97 pre-emphasis, 512-pt Hann DFT, 72-mel filterbank,
    and per-utterance CMVN — trained end-to-end on GPU directly from raw 16 kHz PCM for 100%
    train/ONNX parity (`cos >= 0.9999` inside `verify/app.py:ReDimNet2Onnx`)
  - Sub-Center AAM-Softmax (`K=3`), 3x speed perturbation (`0.9x/1.0x/1.1x`), PaRIRset/OpenSLR-28
    RIR + noise + SpecAugment, and Stage-2 Large-Margin Fine-Tuning (LMFT: 6s, `margin=0.5`, `scale=35`)
  - Fail-closed commercial-clean NAP calibration (`P = I - U_k U_k^T`, ZERO `TidyVoiceX`,
    raises `RuntimeError` if `< min_pairs`, NEVER silently falls back to `I_192`)
  - Held-out EER / minDCF + ONNXRuntime parity evaluation and fail-closed promotion gates
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterator, Mapping, Optional, Sequence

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

SPEAKER_SR = 16000
SPEAKER_N_FFT = 512
SPEAKER_HOP = 160
SPEAKER_N_MELS = 72
SPEAKER_PREEMPH = 0.97
EMBED_DIM = 192

SPEAKER_QUALITY_GATES: dict[str, tuple[str, float]] = {
    "clean_eer": ("le", 0.006),
    "noisy_eer": ("le", 0.012),
    "cross_eer_nap": ("le", 0.025),
    "onnx_min_cos": ("ge", 0.9999),
}


def _onnx_export_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {"opset_version": 17, "do_constant_folding": True}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    return kwargs


def is_unverified_multi_speaker_id(speaker_id: str) -> bool:
    """Return True for unverified multi-speaker pseudo-IDs (e.g., DNS4 book buckets or *_spk0 single-bucket IDs)."""
    low = str(speaker_id or "").strip().lower()
    if not low:
        return True
    if "dns4en_book_" in low:
        return True
    if low.endswith("_spk0") or low.endswith(":spk0"):
        return True
    if "_book_" in low:
        _, _, suffix = low.rpartition("_book_")
        if suffix and suffix.isdigit():
            return True
    return False


def _convolve_rir_unity(wav: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Trim RIR direct-path pre-delay and apply unity L2 energy convolution without RMS gain blowup."""
    if wav.size == 0 or rir.size <= 8:
        return wav
    peak_idx = int(np.argmax(np.abs(rir[: SPEAKER_SR * 2])))
    trimmed = rir[peak_idx : peak_idx + SPEAKER_SR]
    if trimmed.size <= 8:
        trimmed = rir[: SPEAKER_SR]
    energy = float(np.sqrt(np.sum(trimmed.astype(np.float64) ** 2)))
    if energy < 1e-6:
        return wav
    trimmed = (trimmed.astype(np.float64) / energy).astype(np.float32)
    return fftconvolve(wav, trimmed, mode="full")[: wav.size].astype(np.float32)


def build_mel72_basis(
    sr: int = SPEAKER_SR,
    n_fft: int = SPEAKER_N_FFT,
    n_mels: int = SPEAKER_N_MELS,
    f_min: float = 20.0,
    f_max: float = 7600.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact deterministic real Conv1d DFT/Hann basis and 72-bin triangular mel filterbank."""
    n_bins = n_fft // 2 + 1
    n = np.arange(n_fft, dtype=np.float64)
    win = np.hanning(n_fft)
    k = np.arange(n_bins, dtype=np.float64)[:, None]
    angle = (2.0 * np.pi * k * n[None, :]) / float(n_fft)
    cos_basis = (np.cos(angle) * win[None, :]).astype(np.float32)
    sin_basis = (-np.sin(angle) * win[None, :]).astype(np.float32)
    dft_basis = np.concatenate([cos_basis, sin_basis], axis=0)[:, None, :]  # [2 * n_bins, 1, n_fft]

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    hi_hz = min(float(f_max), float(sr) * 0.5)
    lo_mel = 2595.0 * np.log10(1.0 + max(0.0, float(f_min)) / 700.0)
    hi_mel = 2595.0 * np.log10(1.0 + hi_hz / 700.0)
    mel_pts = np.linspace(lo_mel, hi_mel, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for m in range(n_mels):
        lo, c, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        w = np.maximum(0.0, np.minimum((freqs - lo) / max(c - lo, 1e-6), (hi - freqs) / max(hi - c, 1e-6)))
        if float(w.sum()) <= 0.0:
            nearest = int(np.argmin(np.abs(freqs - c)))
            w[nearest] = 1.0
        fb[m] = w
    return np.ascontiguousarray(dft_basis, dtype=np.float32), np.ascontiguousarray(fb, dtype=np.float32)


class MelFrontend(nn.Module):
    """Pure opset-17 ONNX-exportable 72-mel frontend: 0.97 pre-emphasis -> Hann DFT -> 72-mel -> log -> CMVN."""

    def __init__(
        self,
        sr: int = SPEAKER_SR,
        n_fft: int = SPEAKER_N_FFT,
        hop_length: int = SPEAKER_HOP,
        n_mels: int = SPEAKER_N_MELS,
        preemph: float = SPEAKER_PREEMPH,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.n_bins = self.n_fft // 2 + 1
        self.preemph = float(preemph)
        dft_basis, mel_fb = build_mel72_basis(self.sr, self.n_fft, self.n_mels)
        # Left-pad 1 zero + kernel [-preemph, 1.0] reproduces y[0]=x[0], y[i]=x[i]-0.97*x[i-1] exactly
        pre_kernel = torch.tensor([[[-self.preemph, 1.0]]], dtype=torch.float32)
        self.register_buffer("preemph_kernel", pre_kernel)
        self.register_buffer("dft_basis", torch.from_numpy(dft_basis))
        self.register_buffer("mel_fb", torch.from_numpy(mel_fb))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: [B, T] (or [T]) -> CMVN log_mel: [B, 72, Tf]
        x = waveform.unsqueeze(0) if waveform.ndim == 1 else waveform
        x_in = F.pad(x.float().unsqueeze(1), (1, 0))
        x_pre = F.conv1d(x_in, self.preemph_kernel, stride=1, padding=0)
        spec_ri = F.conv1d(x_pre, self.dft_basis, stride=self.hop_length, padding=0)
        real = spec_ri[:, : self.n_bins, :]
        imag = spec_ri[:, self.n_bins :, :]
        mag2 = real * real + imag * imag
        mel = torch.matmul(self.mel_fb, mag2)
        log_mel = torch.log(mel.clamp_min(1e-6))
        # Per-utterance Cepstral Mean Normalization (CMVN) removes channel DC bias cleanly
        return log_mel - log_mel.mean(dim=-1, keepdim=True)


class _SEBlock2d(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(16, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class _SEBlock1d(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(24, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class _ConvNeXtBlock1d(nn.Module):
    """ReDimNet2 depthwise-separable ConvNeXt-1D + Squeeze-Excitation temporal block (opset-17 native)."""

    def __init__(self, channels: int, *, kernel_size: int = 7, dilation: int = 1, expand: int = 3) -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        hidden = channels * int(expand)
        self.dw = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=pad,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.bn = nn.BatchNorm1d(channels)
        self.pw1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.pw2 = nn.Conv1d(hidden, channels, kernel_size=1)
        self.se = _SEBlock1d(channels)
        self.gamma = nn.Parameter(torch.full((1, channels, 1), 0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn(self.dw(x))
        h = self.pw2(F.gelu(self.pw1(h)))
        return x + self.gamma * self.se(h)


class _ReDim2Stage(nn.Module):
    """Bidirectional 2D<->1D ReDimNet2 stage with selective temporal stride (`stride_t=1|2`) + ConvNeXt-1D."""

    def __init__(
        self,
        in_c2d: int,
        out_c2d: int,
        f_out: int,
        d1d: int,
        *,
        stride_f: int = 2,
        stride_t: int = 1,
        dilation: int = 1,
        num_1d_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.out_c2d = int(out_c2d)
        self.f_out = int(f_out)
        self.stride_t = int(stride_t)
        self.conv2d = nn.Sequential(
            nn.Conv2d(in_c2d, out_c2d, kernel_size=3, stride=(stride_f, stride_t), padding=1, bias=False),
            nn.BatchNorm2d(out_c2d),
            nn.SiLU(),
            nn.Conv2d(out_c2d, out_c2d, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_c2d),
        )
        self.skip2d = (
            nn.Sequential(
                nn.Conv2d(in_c2d, out_c2d, kernel_size=1, stride=(stride_f, stride_t), bias=False),
                nn.BatchNorm2d(out_c2d),
            )
            if (in_c2d != out_c2d or stride_f != 1 or stride_t != 1)
            else nn.Identity()
        )
        self.se2d = _SEBlock2d(out_c2d)
        flat_dim = self.out_c2d * self.f_out
        self.to_1d = nn.Sequential(nn.Conv1d(flat_dim, d1d, kernel_size=1, bias=False), nn.BatchNorm1d(d1d))
        self.blocks1d = nn.Sequential(
            *[_ConvNeXtBlock1d(d1d, kernel_size=7, dilation=dilation, expand=3) for _ in range(num_1d_blocks)]
        )
        self.to_2d = nn.Sequential(nn.Conv1d(d1d, flat_dim, kernel_size=1, bias=False), nn.BatchNorm1d(flat_dim))
        self.feedback_gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, h2: torch.Tensor, h1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Conv2d(k=3, s=2, p=1) yields exact ceil(T/2), matching AvgPool1d(k=2, s=2, ceil_mode=True) for all T >= 1!
        y2 = F.silu(self.se2d(self.conv2d(h2)) + self.skip2d(h2))
        if self.stride_t == 2:
            h1 = F.avg_pool1d(h1, kernel_size=2, stride=2, ceil_mode=True)
        b, c, f, t = y2.shape
        proj1d = self.to_1d(y2.reshape(b, c * f, t))
        y1 = self.blocks1d(h1 + proj1d)
        fb2d = self.to_2d(y1).reshape(b, c, f, t)
        y2 = y2 + self.feedback_gate * fb2d
        return y2, y1


class ReDimNet(nn.Module):
    """Clean-room MIT PalabraAI ReDimNet2-B6 capacity (~12.3M) speaker encoder (`[B, 72, T] -> [B, 192]`).

    6 multi-scale 2D<->1D stages with selective temporal downsampling at stages 3 and 5 (`T -> T/2 -> T/4`),
    ConvNeXt-1D depthwise blocks, learnable weighted multi-stage aggregation, and attentive stats pooling.
    """

    def __init__(self, n_mels: int = SPEAKER_N_MELS, emb_dim: int = EMBED_DIM, d1d: int = 288) -> None:
        super().__init__()
        if n_mels % 24 != 0:
            raise ValueError(f"n_mels={n_mels} must be divisible by 24")
        self.n_mels = int(n_mels)
        self.emb_dim = int(emb_dim)
        self.d1d = int(d1d)

        self.stem2d = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.init_1d = nn.Sequential(
            nn.Conv1d(self.n_mels, self.d1d, kernel_size=1, bias=False),
            nn.BatchNorm1d(self.d1d),
            nn.SiLU(),
        )
        # 6 ReDimNet2-B6 stages: F = 72 -> 36 -> 18 -> 9 -> 9 -> 3 -> 3; T = T -> T -> T/2 -> T/2 -> T/4 -> T/4
        stage_specs = (
            (32, 48, self.n_mels // 2, 2, 1, 1, 2),
            (48, 64, self.n_mels // 4, 2, 1, 2, 2),
            (64, 96, self.n_mels // 8, 2, 2, 1, 2),   # Stage 3: stride_t=2 (T -> T/2)
            (96, 128, self.n_mels // 8, 1, 1, 2, 2),
            (128, 160, self.n_mels // 24, 3, 2, 1, 2),  # Stage 5: stride_t=2 (T/2 -> T/4)
            (160, 192, self.n_mels // 24, 1, 1, 2, 2),
        )
        self.stages = nn.ModuleList(
            [
                _ReDim2Stage(c_in, c_out, f_out, self.d1d, stride_f=sf, stride_t=st, dilation=dil, num_1d_blocks=nb)
                for c_in, c_out, f_out, sf, st, dil, nb in stage_specs
            ]
        )
        self._stage_pools = (2, 2, 1, 1, 0, 0)  # Number of stride-2 temporal pools to reach T/4
        self.stage_weights = nn.Parameter(torch.ones(len(self.stages), dtype=torch.float32))
        self.mfa = nn.Sequential(
            nn.Conv1d(self.d1d * len(self.stages), self.d1d * 2, kernel_size=1, bias=False),
            nn.BatchNorm1d(self.d1d * 2),
            nn.SiLU(),
        )
        mfa_dim = self.d1d * 2
        self.attn = nn.Sequential(
            nn.Conv1d(mfa_dim, 192, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(192, mfa_dim, kernel_size=1),
        )
        self.pool_bn = nn.BatchNorm1d(mfa_dim * 2)
        self.head = nn.Linear(mfa_dim * 2, self.emb_dim)

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        # log_mel: [B, 72, T] -> L2-normalized [B, 192]
        h2 = self.stem2d(log_mel.unsqueeze(1))
        h1 = self.init_1d(log_mel)
        weights = torch.softmax(self.stage_weights, dim=0)
        aligned_outs: list[torch.Tensor] = []
        for idx, stage in enumerate(self.stages):
            h2, h1 = stage(h2, h1)
            out = h1 * weights[idx]
            for _ in range(self._stage_pools[idx]):
                out = F.avg_pool1d(out, kernel_size=2, stride=2, ceil_mode=True)
            aligned_outs.append(out)
        agg = self.mfa(torch.cat(aligned_outs, dim=1))
        w = torch.softmax(self.attn(agg), dim=-1)
        mean = (agg * w).sum(dim=-1)
        var = ((agg - mean.unsqueeze(-1)) ** 2 * w).sum(dim=-1).clamp_min(1e-6)
        pooled = self.pool_bn(torch.cat([mean, torch.sqrt(var)], dim=-1))
        return F.normalize(self.head(pooled), p=2, dim=-1)


class WaveformEncoder(nn.Module):
    """ONNX deployment wrapper matching verify/app.py: raw 16 kHz PCM [B, T] -> L2-normalized [B, 192]."""

    def __init__(self, encoder: ReDimNet, frontend: Optional[MelFrontend] = None) -> None:
        super().__init__()
        self.frontend = frontend if frontend is not None else MelFrontend()
        self.encoder = encoder

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.frontend(waveform))


def export_redimnet_onnx(
    model: ReDimNet,
    onnx_path: Path,
    *,
    frontend: Optional[MelFrontend] = None,
    sample_len: int = SPEAKER_SR * 2,
) -> Path:
    """Export `ReDimNet` with embedded 0.97 pre-emph + 72-mel + CMVN frontend accepting raw 16 kHz PCM `[B, T]`."""
    wrapper = WaveformEncoder(model.cpu().eval(), frontend=(frontend.cpu().eval() if frontend is not None else MelFrontend().eval())).eval()
    dummy = torch.zeros((1, max(SPEAKER_N_FFT * 4, int(sample_len))), dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(onnx_path),
            input_names=["waveform"],
            output_names=["embedding_192"],
            dynamic_axes={"waveform": {0: "batch", 1: "samples"}, "embedding_192": {0: "batch"}},
            **_onnx_export_kwargs(),
        )
    return onnx_path


def verify_onnx_parity(model: ReDimNet, onnx_path: Path, *, frontend: Optional[MelFrontend] = None) -> float:
    """Verify ONNXRuntime CPU output matches PyTorch `WaveformEncoder` across variable utterance lengths."""
    import onnxruntime as ort

    wrapper = WaveformEncoder(model.cpu().eval(), frontend=(frontend.cpu().eval() if frontend is not None else MelFrontend().eval())).eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    rng = np.random.default_rng(42)
    min_cos = 1.0
    for length in (16000, 27311, 48000, 96000):
        wav_np = rng.standard_normal((2, length)).astype(np.float32) * 0.2
        with torch.no_grad():
            pt_emb = wrapper(torch.from_numpy(wav_np)).numpy()
        ort_emb = np.asarray(sess.run(None, {inp_name: wav_np})[0], dtype=np.float32)
        pt_n = pt_emb / np.maximum(np.linalg.norm(pt_emb, axis=1, keepdims=True), 1e-12)
        ort_n = ort_emb / np.maximum(np.linalg.norm(ort_emb, axis=1, keepdims=True), 1e-12)
        cos = float(np.min(np.sum(pt_n * ort_n, axis=1)))
        min_cos = min(min_cos, cos)
    return float(min_cos)


class AAMSoftmaxHead(nn.Module):
    """Sub-Center Additive Angular Margin Softmax (ArcFace, `K=3` sub-centers) supporting Stage-2 LMFT updates."""

    def __init__(
        self,
        emb_dim: int,
        num_speakers: int,
        *,
        sub_centers: int = 3,
        scale: float = 30.0,
        margin: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_speakers = int(num_speakers)
        self.sub_centers = max(1, int(sub_centers))
        self.weight = nn.Parameter(torch.empty(self.num_speakers * self.sub_centers, emb_dim))
        nn.init.xavier_uniform_(self.weight)
        self.set_margin_scale(margin=margin, scale=scale)

    def set_margin_scale(self, *, margin: float, scale: float) -> None:
        self.scale = float(scale)
        self.margin = float(margin)
        self.cos_m = math.cos(self.margin)
        self.sin_m = math.sin(self.margin)
        self.th = math.cos(math.pi - self.margin)
        self.mm = math.sin(math.pi - self.margin) * self.margin

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.weight.float(), p=2, dim=-1)
        all_cos = F.linear(emb.float(), w)
        if self.sub_centers > 1:
            cosine = all_cos.reshape(emb.shape[0], self.num_speakers, self.sub_centers).amax(dim=-1)
        else:
            cosine = all_cos
        cosine = cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        sine = torch.sqrt((1.0 - cosine * cosine).clamp_min(1e-6))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = F.one_hot(labels, num_classes=self.num_speakers).to(cosine.dtype)
        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale
        return F.cross_entropy(logits, labels)


def compute_tidyvoice_nap_matrix(
    embeddings: np.ndarray,
    speaker_ids: Sequence[Any],
    condition_ids: Sequence[Any],
    *,
    rank: int = 32,
    min_pairs: int = 1,
    adaptive_rank: bool = False,
) -> np.ndarray:
    """Compute fail-closed Nuisance Attribute Projection matrix `P = I - U_k U_k^T` over cross-condition pairs.

    Calibrates strictly on commercial-clean multi-condition / multilingual same-speaker recordings
    (e.g. Lem Singing multilingual, VCTK multi-mic, VocalSet techniques, PaRIRset room conditions,
    ZERO TidyVoiceX). Fails closed (`RuntimeError`) when fewer than `min_pairs` cross-condition
    difference vectors exist — NEVER silently falls back to `I_192`.
    """
    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] < 2:
        raise ValueError("embeddings must be a 2D array [N, D] with N >= 2")
    n, dim = emb.shape
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-12)

    by_spk: dict[Any, list[tuple[Any, np.ndarray]]] = {}
    for i in range(n):
        by_spk.setdefault(speaker_ids[i], []).append((condition_ids[i], emb[i]))

    diffs: list[np.ndarray] = []
    n_multi_cond_speakers = 0
    for spk_items in by_spk.values():
        by_cond: dict[Any, list[np.ndarray]] = {}
        for cond, vec in spk_items:
            by_cond.setdefault(cond, []).append(vec)
        if len(by_cond) < 2:
            continue
        n_multi_cond_speakers += 1
        cond_means = [np.mean(vs, axis=0) for vs in by_cond.values()]
        spk_mean = np.mean(cond_means, axis=0)
        for cm in cond_means:
            diffs.append(cm - spk_mean)

    if len(diffs) < max(1, int(min_pairs)):
        raise RuntimeError(
            f"NAP calibration failed closed: found {len(diffs)} cross-condition difference vectors "
            f"(minimum required: {max(1, int(min_pairs))}). Refusing silent identity fallback."
        )

    mat = np.stack(diffs, axis=0)
    cov = (mat.T @ mat) / float(len(diffs))
    _, eigvecs = np.linalg.eigh(cov)
    req_rank = int(rank)
    if adaptive_rank and req_rank >= 8:
        req_rank = min(req_rank, max(8, n_multi_cond_speakers // 12))
    eff_rank = max(1, min(req_rank, dim - 1, len(diffs)))
    u_k = eigvecs[:, -eff_rank:]
    proj = np.eye(dim, dtype=np.float64) - (u_k @ u_k.T)
    return np.ascontiguousarray(proj, dtype=np.float32)


def select_validated_nap_matrix(
    embeddings: np.ndarray,
    speaker_ids: Sequence[Any],
    condition_ids: Sequence[Any],
    *,
    max_rank: int = 32,
    min_pairs: int = 500,
) -> tuple[np.ndarray, int]:
    """Select statistically validated NAP rank strictly inside the calibration split (ZERO test-set peeking).

    Applies adaptive speaker-ratio cap `min(max_rank, max(8, n_cal_speakers // 12))` and evaluates
    candidate ranks on a deterministic 50/50 speaker-disjoint internal split of the calibration pool
    before refitting the winning rank on 100% of the calibration pool (fail-closed if `< min_pairs`).
    """
    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] < 2:
        raise ValueError("embeddings must be a 2D array [N, D] with N >= 2")
    n, dim = emb.shape
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)

    by_spk_idx: dict[Any, list[int]] = {}
    for i in range(n):
        by_spk_idx.setdefault(speaker_ids[i], []).append(i)

    multi_spks: list[Any] = []
    total_diffs = 0
    for spk, idxs in by_spk_idx.items():
        n_conds = len({condition_ids[i] for i in idxs})
        if n_conds >= 2:
            multi_spks.append(spk)
            total_diffs += n_conds

    if total_diffs < max(1, int(min_pairs)):
        raise RuntimeError(
            f"NAP calibration failed closed: found {total_diffs} cross-condition difference vectors "
            f"across {len(multi_spks)} multi-condition speakers (minimum required: {max(1, int(min_pairs))}). "
            "Refusing silent identity fallback."
        )

    req_max = max(1, int(max_rank))
    safe_cap = min(req_max, max(8, len(multi_spks) // 12)) if req_max >= 8 else req_max
    safe_cap = max(1, min(safe_cap, dim - 1, total_diffs))
    candidates = sorted({r for r in (4, 8, 12, 16, 24, 32) if 1 <= r <= safe_cap} | {safe_cap})
    best_rank = safe_cap

    if len(multi_spks) >= 16 and len(candidates) > 1:
        ranked_spks = sorted(
            multi_spks,
            key=lambda s: (hashlib.sha256(f"nap_inner_val:{s}".encode("utf-8")).hexdigest(), str(s)),
        )
        half = len(ranked_spks) // 2
        val_spks = ranked_spks[half:]

        fit_diffs: list[np.ndarray] = []
        for spk in ranked_spks[:half]:
            by_cond: dict[Any, list[np.ndarray]] = {}
            for i in by_spk_idx[spk]:
                by_cond.setdefault(condition_ids[i], []).append(emb[i])
            cond_means = [np.mean(vs, axis=0) for vs in by_cond.values()]
            spk_mean = np.mean(cond_means, axis=0)
            for cm in cond_means:
                fit_diffs.append(cm - spk_mean)

        # Stratified inner-val subset (<= 1024 embeddings covering distinct conditions per inner-val speaker)
        val_indices: list[int] = []
        per_spk_cond_idx: dict[Any, list[int]] = {}
        for spk in val_spks:
            seen_c: dict[Any, list[int]] = {}
            for i in by_spk_idx[spk]:
                seen_c.setdefault(condition_ids[i], []).append(i)
            ordered: list[int] = []
            c_keys = sorted(seen_c.keys(), key=str)
            r_c = 0
            while len(ordered) < 4:
                added = False
                for ck in c_keys:
                    if r_c < len(seen_c[ck]):
                        ordered.append(seen_c[ck][r_c])
                        added = True
                        if len(ordered) >= 4:
                            break
                if not added:
                    break
                r_c += 1
            per_spk_cond_idx[spk] = ordered

        max_val_spks = min(len(val_spks), 256)
        for spk in val_spks[:max_val_spks]:
            val_indices.extend(per_spk_cond_idx[spk])

        if fit_diffs and len(val_indices) >= 8:
            fit_mat = np.stack(fit_diffs, axis=0)
            cov_fit = (fit_mat.T @ fit_mat) / float(len(fit_diffs))
            _, eigvecs_fit = np.linalg.eigh(cov_fit)
            val_emb = emb[val_indices]
            val_sids = np.asarray([speaker_ids[i] for i in val_indices])
            val_conds = np.asarray([condition_ids[i] for i in val_indices])
            iu, ju = np.triu_indices(len(val_indices), k=1)
            same = (val_sids[iu] == val_sids[ju]).astype(np.int64)
            diff_cond = val_conds[iu] != val_conds[ju]
            keep = (same == 0) | diff_cond
            same_k = same[keep]
            if int(same_k.sum()) > 0 and int((1 - same_k).sum()) > 0:
                best_eer = 2.0
                for cand_r in candidates:
                    eff_r = max(1, min(cand_r, dim - 1, len(fit_diffs)))
                    u_r = eigvecs_fit[:, -eff_r:]
                    proj_r = np.eye(dim, dtype=np.float64) - (u_r @ u_r.T)
                    p_emb = val_emb @ proj_r.T
                    p_emb = p_emb / np.maximum(np.linalg.norm(p_emb, axis=1, keepdims=True), 1e-12)
                    sim = (p_emb @ p_emb.T)[iu, ju][keep]
                    eer_r, _ = compute_eer_mindcf(sim, same_k)
                    if eer_r < best_eer - 1e-6:
                        best_eer = eer_r
                        best_rank = cand_r

    nap_mat = compute_tidyvoice_nap_matrix(
        emb,
        speaker_ids,
        condition_ids,
        rank=best_rank,
        min_pairs=min_pairs,
        adaptive_rank=False,
    )
    return nap_mat, int(best_rank)


def compute_eer_mindcf(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    p_target: float = 0.01,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> tuple[float, float]:
    """Compute exact Equal Error Rate (EER) and normalized minDCF over verification trial scores."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if s.size == 0 or int(y.sum()) == 0 or int((1 - y).sum()) == 0:
        return 1.0, 1.0
    order = np.argsort(s)
    y_sorted = y[order]
    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))
    # Threshold swept after each sample: samples <= threshold rejected -> FN increases, FP decreases
    fn = np.concatenate([[0.0], np.cumsum(y_sorted == 1)])
    tn = np.concatenate([[0.0], np.cumsum(y_sorted == 0)])
    fnr = fn / n_pos
    fpr = (n_neg - tn) / n_neg
    idx = int(np.argmin(np.abs(fnr - fpr)))
    eer = 0.5 * float(fnr[idx] + fpr[idx])
    dcf = c_miss * fnr * p_target + c_fa * fpr * (1.0 - p_target)
    norm = min(c_miss * p_target, c_fa * (1.0 - p_target))
    min_dcf = float(np.min(dcf) / max(norm, 1e-12))
    return eer, min_dcf


def _spec_augment_mel(log_mel: torch.Tensor, *, freq_masks: int = 2, time_masks: int = 2) -> torch.Tensor:
    """In-batch GPU SpecAugment masking frequency & time stripes during speaker training."""
    b, f_dim, t_dim = log_mel.shape
    out = log_mel.clone()
    for _ in range(freq_masks):
        w = random.randint(1, min(10, max(1, f_dim // 6)))
        f0 = random.randint(0, max(0, f_dim - w))
        out[:, f0 : f0 + w, :] = 0.0
    for _ in range(time_masks):
        w = random.randint(1, min(30, max(1, t_dim // 6)))
        t0 = random.randint(0, max(0, t_dim - w))
        out[:, :, t0 : t0 + w] = 0.0
    return out


class SpeakerWaveformDataset(Dataset):
    """Raw 16 kHz PCM waveform dataset with 3x speed perturbation, RIR convolution, and additive noise."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        spk_to_id: dict[str, int],
        *,
        crop_sec: Optional[float] = 3.0,
        augment: bool = True,
        speed_perturb: bool = True,
        rir_paths: Sequence[str] = (),
        noise_paths: Sequence[str] = (),
    ) -> None:
        self.items = items
        self.spk_to_id = spk_to_id
        self.num_base_speakers = len(spk_to_id)
        init_crop = int(round(crop_sec * SPEAKER_SR)) if crop_sec is not None else -1
        self._crop_samples_shm = multiprocessing.Value("i", init_crop)
        self.augment = bool(augment)
        self.speed_perturb = bool(speed_perturb and augment)
        self.rir_paths = [p for p in rir_paths if Path(p).is_file()]
        self.noise_paths = [p for p in noise_paths if Path(p).is_file()]

    @property
    def crop_samples(self) -> Optional[int]:
        val = int(self._crop_samples_shm.value)
        return None if val < 0 else val

    @crop_samples.setter
    def crop_samples(self, value: Optional[int]) -> None:
        raw = -1 if value is None else int(value)
        with self._crop_samples_shm.get_lock():
            self._crop_samples_shm.value = raw

    def set_crop_sec(self, crop_sec: Optional[float]) -> None:
        raw = -1 if crop_sec is None else int(round(float(crop_sec) * SPEAKER_SR))
        with self._crop_samples_shm.get_lock():
            self._crop_samples_shm.value = raw

    def __len__(self) -> int:
        return len(self.items)

    def _load_mono_16k(self, path: str) -> np.ndarray:
        wav, sr = read_audio(path, always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SPEAKER_SR:
            wav = resample_audio(wav, sr, SPEAKER_SR, axis=-1)
        return np.ascontiguousarray(wav, dtype=np.float32)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        rec = self.items[idx]
        wav = self._load_mono_16k(str(rec["audio_path"]))
        base_sid = self.spk_to_id[str(rec["speaker"])]
        sid = base_sid

        if self.speed_perturb:
            speed_idx = random.randint(0, 2)
            if speed_idx == 1:
                wav = resample_audio(wav, 10, 9, axis=-1)  # 0.9x speed -> distinct voice pitch/tract class
                sid = base_sid + self.num_base_speakers
            elif speed_idx == 2:
                wav = resample_audio(wav, 10, 11, axis=-1)  # 1.1x speed
                sid = base_sid + 2 * self.num_base_speakers

        crop_n = self.crop_samples
        if crop_n is not None:
            if wav.size >= crop_n:
                s0 = random.randint(0, wav.size - crop_n) if self.augment else 0
                wav = wav[s0 : s0 + crop_n]
            else:
                reps = (crop_n // max(1, wav.size)) + 1
                wav = np.tile(wav, reps)[:crop_n]
        elif wav.size < SPEAKER_N_FFT * 4:
            wav = np.pad(wav, (0, SPEAKER_N_FFT * 4 - wav.size), mode="constant")

        if self.augment:
            # Room impulse response augmentation (PaRIRset / OpenSLR-28)
            if self.rir_paths and random.random() < 0.45:
                rir = self._load_mono_16k(random.choice(self.rir_paths))
                wav = _convolve_rir_unity(wav, rir)
            # Additive noise augmentation (SNR 5..20 dB)
            if random.random() < 0.45:
                snr_db = random.uniform(5.0, 20.0)
                if self.noise_paths:
                    ns = self._load_mono_16k(random.choice(self.noise_paths))
                    if ns.size < wav.size:
                        ns = np.tile(ns, (wav.size // max(1, ns.size)) + 1)[: wav.size]
                    else:
                        n0 = random.randint(0, ns.size - wav.size)
                        ns = ns[n0 : n0 + wav.size]
                else:
                    ns = np.random.standard_normal(wav.size).astype(np.float32)
                sig_rms = max(float(np.sqrt(np.mean(wav ** 2))), 1e-6)
                ns_rms = max(float(np.sqrt(np.mean(ns ** 2))), 1e-6)
                wav = wav + ns * (sig_rms / ns_rms) * (10.0 ** (-snr_db / 20.0))
            gain = 10.0 ** (random.uniform(-6.0, 6.0) / 20.0)
            wav = (wav * gain).astype(np.float32)

        cond = str(rec.get("condition") or rec.get("lang") or "en")
        return torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)), sid, cond


def _is_singing_record(rec: Mapping[str, Any]) -> bool:
    role = str(rec.get("role") or rec.get("domain") or "").strip().lower()
    if "singing" in role:
        return True
    cid = str(rec.get("corpus_id") or rec.get("source") or "").strip().lower()
    return cid in ("vocalset", "lem_singing", "jacrc", "ccmixter_clean")


class DistributedSpeakerBalancedSampler(Sampler[int]):
    """Deterministic, DDP-sharded speaker-balanced PK/uniform sampler eliminating prolific-speaker dominance.

    Mathematically guarantees:
      1. Uniform expected speaker representation (`1 / count(speaker)`): a 10,000-utterance TTS speaker
         and a 10-utterance rare speaker receive equal draws (`±1` per super-epoch, ratio `~1.00x`).
      2. Zero intra-rank speaker collapse and zero cross-rank speaker duplication within each full cycle
         via super-epoch round-robin rank rotation over freshly shuffled speaker permutations.
      3. Stratified singing/speech domain balance when singing records (`domain == "singing"`) coexist
         with speech records, maintaining uniform per-speaker balance inside each domain.
      4. Strict DDP determinism via `set_epoch(epoch)`.
    """

    def __init__(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        num_replicas: int = 1,
        rank: int = 0,
        samples_per_speaker: int = 1,
        epoch_samples: Optional[int] = None,
        singing_target_frac: float = 0.08,
        seed: int = 42,
    ) -> None:
        if not items:
            raise ValueError("DistributedSpeakerBalancedSampler requires a non-empty items sequence")
        if int(num_replicas) < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if not (0 <= int(rank) < int(num_replicas)):
            raise ValueError(f"rank must satisfy 0 <= rank < num_replicas ({num_replicas}), got {rank}")
        if int(samples_per_speaker) < 1:
            raise ValueError(f"samples_per_speaker must be >= 1, got {samples_per_speaker}")

        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.samples_per_speaker = int(samples_per_speaker)
        self.singing_target_frac = max(0.0, min(0.5, float(singing_target_frac)))
        self.seed = int(seed)
        self.epoch = 0

        self.speech_spk_to_indices: dict[str, list[int]] = {}
        self.singing_spk_to_indices: dict[str, list[int]] = {}
        self.all_spk_to_indices: dict[str, list[int]] = {}
        for idx, rec in enumerate(items):
            spk = str(rec["speaker"])
            self.all_spk_to_indices.setdefault(spk, []).append(idx)
            if _is_singing_record(rec):
                self.singing_spk_to_indices.setdefault(spk, []).append(idx)
            else:
                self.speech_spk_to_indices.setdefault(spk, []).append(idx)

        self._use_domain_balance = (
            self.singing_target_frac > 0.0
            and bool(self.speech_spk_to_indices)
            and bool(self.singing_spk_to_indices)
        )
        base_total = int(epoch_samples) if (epoch_samples is not None and int(epoch_samples) > 0) else len(items)
        unit = self.num_replicas * self.samples_per_speaker
        total_slots_global = max(self.num_replicas, math.ceil(base_total / float(unit)) * self.num_replicas)
        self.slots_per_rank = total_slots_global // self.num_replicas
        self.num_samples = self.slots_per_rank * self.samples_per_speaker
        self.total_size = self.num_samples * self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_samples

    def _draw_speaker_slots_for_rank(
        self,
        spk_keys: list[str],
        num_slots: int,
        *,
        domain_salt: int,
    ) -> list[str]:
        n_spks = len(spk_keys)
        if n_spks == 0 or num_slots <= 0:
            return []
        w = self.num_replicas
        r = self.rank
        out: list[str] = []
        if n_spks >= w:
            # Shared global RNG across ranks guarantees cross-rank disjointness within every cycle
            # AND exact +-1 per-speaker balance on EVERY rank across each W-cycle super-epoch!
            global_rng = random.Random((self.seed * 1000003) ^ (self.epoch * 9176) ^ domain_salt)
            super_epoch = 0
            while len(out) < num_slots:
                base_perm = list(spk_keys)
                global_rng.shuffle(base_perm)
                for c in range(w):
                    # Speaker at base_perm[pos] maps to rank (pos + c) % w
                    start_pos = (r - c) % w
                    cycle_spks = base_perm[start_pos::w]
                    rank_cycle_rng = random.Random(
                        (self.seed * 1000003)
                        ^ (self.epoch * 9176)
                        ^ (domain_salt * 31)
                        ^ (super_epoch * 1315423911)
                        ^ (c * 2654435761)
                        ^ (r * 97531)
                    )
                    rank_cycle_rng.shuffle(cycle_spks)
                    out.extend(cycle_spks)
                    if len(out) >= num_slots:
                        break
                super_epoch += 1
        else:
            rank_rng = random.Random(
                (self.seed * 1000003) ^ (self.epoch * 9176) ^ (domain_salt * 31) ^ (r * 2654435761)
            )
            while len(out) < num_slots:
                perm = list(spk_keys)
                rank_rng.shuffle(perm)
                out.extend(perm)
        return out[:num_slots]

    def _materialize_blocks(
        self,
        spk_slots: list[str],
        spk_to_indices: Mapping[str, list[int]],
        *,
        domain_salt: int,
    ) -> list[list[int]]:
        if not spk_slots:
            return []
        k = self.samples_per_speaker
        need_counts: dict[str, int] = {}
        for spk in spk_slots:
            need_counts[spk] = need_counts.get(spk, 0) + k

        pools: dict[str, list[int]] = {}
        cursors: dict[str, int] = {}
        for spk_pos, spk in enumerate(sorted(need_counts.keys())):
            utts = spk_to_indices[spk]
            u = len(utts)
            need = need_counts[spk]
            spk_rng = random.Random(
                (self.seed * 1000003)
                ^ (self.epoch * 192837)
                ^ (self.rank * 65537)
                ^ (domain_salt * 131)
                ^ (spk_pos * 2654435761)
            )
            if need <= u:
                chosen = spk_rng.sample(utts, need)
            else:
                full_passes, rem = divmod(need, u)
                chosen = []
                for _ in range(full_passes):
                    pass_copy = list(utts)
                    spk_rng.shuffle(pass_copy)
                    chosen.extend(pass_copy)
                if rem > 0:
                    chosen.extend(spk_rng.sample(utts, rem))
            pools[spk] = chosen
            cursors[spk] = 0

        blocks: list[list[int]] = []
        for spk in spk_slots:
            c0 = cursors[spk]
            blocks.append(pools[spk][c0 : c0 + k])
            cursors[spk] = c0 + k
        return blocks

    def __iter__(self) -> Iterator[int]:
        if not self._use_domain_balance:
            spk_keys = sorted(self.all_spk_to_indices.keys())
            slots = self._draw_speaker_slots_for_rank(spk_keys, self.slots_per_rank, domain_salt=1)
            blocks = self._materialize_blocks(slots, self.all_spk_to_indices, domain_salt=1)
            return iter(idx for blk in blocks for idx in blk)

        n_sing = len(self.singing_spk_to_indices)
        n_speech = len(self.speech_spk_to_indices)
        natural_sing = float(n_sing) / float(n_sing + n_speech)
        eff_sing = max(natural_sing, self.singing_target_frac)
        sing_slots = max(1, min(self.slots_per_rank - 1, int(round(self.slots_per_rank * eff_sing)))) if self.slots_per_rank >= 2 else 0
        speech_slots = self.slots_per_rank - sing_slots

        speech_keys = sorted(self.speech_spk_to_indices.keys())
        sing_keys = sorted(self.singing_spk_to_indices.keys())
        speech_blocks = self._materialize_blocks(
            self._draw_speaker_slots_for_rank(speech_keys, speech_slots, domain_salt=11),
            self.speech_spk_to_indices,
            domain_salt=11,
        )
        sing_blocks = self._materialize_blocks(
            self._draw_speaker_slots_for_rank(sing_keys, sing_slots, domain_salt=29),
            self.singing_spk_to_indices,
            domain_salt=29,
        )

        # Stratified Bresenham interleave so every GPU batch sees balanced singing + speech voices
        merged: list[list[int]] = []
        i_sp = 0
        i_sg = 0
        total_b = len(speech_blocks) + len(sing_blocks)
        for pos in range(total_b):
            want_sg = int(math.floor(((pos + 1) * len(sing_blocks)) / float(max(1, total_b))))
            if i_sg < want_sg and i_sg < len(sing_blocks):
                merged.append(sing_blocks[i_sg])
                i_sg += 1
            elif i_sp < len(speech_blocks):
                merged.append(speech_blocks[i_sp])
                i_sp += 1
            elif i_sg < len(sing_blocks):
                merged.append(sing_blocks[i_sg])
                i_sg += 1
        return iter(idx for blk in merged for idx in blk)


def split_disjoint_nap_calibration_and_eval(
    train_items: Sequence[dict[str, Any]],
    val_items: Sequence[dict[str, Any]],
    cal_items: Sequence[dict[str, Any]] = (),
    test_items: Sequence[dict[str, Any]] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Guarantee strictly out-of-sample NAP calibration: ZERO speakers shared between NAP fit and eval set."""
    if cal_items:
        cal_list = list(cal_items)
        cal_spks = {str(r["speaker"]) for r in cal_list}
        for cand_eval in (test_items, val_items):
            if cand_eval:
                eval_list = list(cand_eval)
                eval_spks = {str(r["speaker"]) for r in eval_list}
                overlap = cal_spks & eval_spks
                if overlap:
                    raise RuntimeError(
                        f"Out-of-sample NAP leakage violation: {len(overlap)} speaker(s) shared between "
                        f"calibration and evaluation splits ({sorted(overlap)[:5]})"
                    )
                return cal_list, eval_list
        raise RuntimeError("Out-of-sample NAP requires a non-empty held-out evaluation split disjoint from calibration")

    if val_items and test_items:
        val_spks = {str(r["speaker"]) for r in val_items}
        test_spks = {str(r["speaker"]) for r in test_items}
        if val_spks.isdisjoint(test_spks):
            return list(val_items), list(test_items)

    if val_items:
        val_spks_sorted = sorted({str(r["speaker"]) for r in val_items})
        if len(val_spks_sorted) >= 4:
            ranked = sorted(
                val_spks_sorted,
                key=lambda s: (hashlib.sha256(f"nap_oos:{s}".encode("utf-8")).hexdigest(), s),
            )
            half = len(ranked) // 2
            cal_spk_set = set(ranked[:half])
            cal_out = [r for r in val_items if str(r["speaker"]) in cal_spk_set]
            eval_out = [r for r in val_items if str(r["speaker"]) not in cal_spk_set]
            if cal_out and eval_out:
                return cal_out, eval_out
        train_spks = {str(r["speaker"]) for r in train_items}
        val_spks = {str(r["speaker"]) for r in val_items}
        if train_items and train_spks.isdisjoint(val_spks):
            return list(train_items), list(val_items)

    raise RuntimeError(
        "Out-of-sample NAP calibration failed closed: cannot form speaker-disjoint calibration and evaluation sets."
    )


def _split_disjoint_rirs(
    rir_paths: Sequence[str],
    explicit_val_rirs: Sequence[str] = (),
) -> tuple[list[str], list[str]]:
    unique_rirs = list(dict.fromkeys(p for p in rir_paths if Path(p).is_file()))
    if explicit_val_rirs:
        val_valid = list(dict.fromkeys(p for p in explicit_val_rirs if Path(p).is_file()))
        val_set = set(val_valid)
        return [p for p in unique_rirs if p not in val_set], val_valid
    if len(unique_rirs) < 2:
        return unique_rirs, []
    ranked = sorted(
        unique_rirs,
        key=lambda p: (hashlib.sha256(f"speaker_rir:{p}".encode("utf-8")).hexdigest(), p),
    )
    n_val = max(1, len(ranked) // 5)
    return ranked[n_val:], ranked[:n_val]


def evaluate_speaker_verification(
    model: ReDimNet,
    frontend: MelFrontend,
    eval_items: list[dict[str, Any]],
    *,
    device: str,
    nap_matrix: Optional[np.ndarray] = None,
    rir_paths: Sequence[str] = (),
) -> dict[str, float]:
    """Evaluate clean, noisy, singing, and cross-condition speaker verification EER/minDCF on held-out speakers."""
    eval_items = [r for r in eval_items if not is_unverified_multi_speaker_id(str(r["speaker"]))]
    if len(eval_items) < 4:
        return {}
    model.eval()
    frontend.eval()
    embs_clean: list[np.ndarray] = []
    embs_noisy: list[np.ndarray] = []
    sids: list[str] = []
    conds: list[str] = []
    is_singing: list[bool] = []
    rng = np.random.default_rng(12345)

    # Stratified round-robin selection across held-out speakers (guarantees >=2 utterances per speaker
    # whenever available AND preserves all singing speakers even when held-out test exceeds 200+ speakers)
    by_spk_eval: dict[str, list[dict[str, Any]]] = {}
    for rec in eval_items:
        by_spk_eval.setdefault(str(rec["speaker"]), []).append(rec)
    all_spk_keys = sorted(by_spk_eval.keys())
    if len(all_spk_keys) > 512:
        sing_spks = [sk for sk in all_spk_keys if any(_is_singing_record(r) for r in by_spk_eval[sk])]
        speech_spks = sorted(
            [sk for sk in all_spk_keys if sk not in set(sing_spks)],
            key=lambda s: (hashlib.sha256(f"eval_spk:{s}".encode("utf-8")).hexdigest(), s),
        )
        spk_keys = sorted((sing_spks + speech_spks)[:512])
    else:
        spk_keys = all_spk_keys
    eval_cap = max(512, min(2048, len(spk_keys) * 4))
    selected_eval: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected_eval) < eval_cap:
        added = False
        for sk in spk_keys:
            recs = by_spk_eval[sk]
            if round_idx < len(recs):
                selected_eval.append(recs[round_idx])
                added = True
                if len(selected_eval) >= eval_cap:
                    break
        if not added:
            break
        round_idx += 1

    valid_rirs = [p for p in rir_paths if Path(p).is_file()]
    with torch.no_grad():
        for rec in selected_eval:
            wav, sr = read_audio(str(rec["audio_path"]), always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != SPEAKER_SR:
                wav = resample_audio(wav, sr, SPEAKER_SR, axis=-1)
            if wav.size < SPEAKER_N_FFT * 4:
                wav = np.pad(wav, (0, SPEAKER_N_FFT * 4 - wav.size), mode="constant")
            wav_t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).unsqueeze(0).to(device)
            e_c = model(frontend(wav_t)).float().cpu().numpy()[0]
            embs_clean.append(e_c)

            wav_deg = wav
            if valid_rirs:
                rir_p = valid_rirs[int(rng.integers(0, len(valid_rirs)))]
                rir, rsr = read_audio(rir_p, always_2d=False)
                if rir.ndim > 1:
                    rir = rir.mean(axis=1)
                if rsr != SPEAKER_SR:
                    rir = resample_audio(rir, rsr, SPEAKER_SR, axis=-1)
                wav_deg = _convolve_rir_unity(wav_deg, rir)
            ns = rng.standard_normal(wav_deg.size).astype(np.float32)
            sig_rms = max(float(np.sqrt(np.mean(wav_deg ** 2))), 1e-6)
            wav_n = wav_deg + ns * (sig_rms / max(float(np.sqrt(np.mean(ns ** 2))), 1e-6)) * (10.0 ** (-10.0 / 20.0))
            wav_nt = torch.from_numpy(np.ascontiguousarray(wav_n, dtype=np.float32)).unsqueeze(0).to(device)
            e_n = model(frontend(wav_nt)).float().cpu().numpy()[0]
            embs_noisy.append(e_n)
            sids.append(str(rec["speaker"]))
            conds.append(str(rec.get("condition") or rec.get("lang") or "en"))
            is_singing.append(_is_singing_record(rec))

    mat_c = np.stack(embs_clean, axis=0)
    mat_n = np.stack(embs_noisy, axis=0)
    sids_arr = np.asarray(sids)
    conds_arr = np.asarray(conds)
    sing_arr = np.asarray(is_singing, dtype=bool)

    def _pair_eer(
        a: np.ndarray,
        b: np.ndarray,
        *,
        cross_only: bool = False,
        pair_mask: Optional[np.ndarray] = None,
    ) -> Optional[tuple[float, float]]:
        n = len(sids)
        iu, ju = np.triu_indices(n, k=1)
        sim = (a @ b.T)[iu, ju]
        same = (sids_arr[iu] == sids_arr[ju]).astype(np.int64)
        keep = np.ones(sim.shape[0], dtype=bool)
        if cross_only:
            diff_cond = conds_arr[iu] != conds_arr[ju]
            keep &= (same == 0) | diff_cond
        if pair_mask is not None:
            keep &= pair_mask
        sim = sim[keep]
        same = same[keep]
        if sim.size == 0 or int(same.sum()) == 0 or int((1 - same).sum()) == 0:
            return None
        return compute_eer_mindcf(sim, same)

    n = len(sids)
    iu, ju = np.triu_indices(n, k=1)
    sing_both_mask = sing_arr[iu] & sing_arr[ju]
    cross_role_mask = sing_arr[iu] != sing_arr[ju]
    native_cross_pos = int(np.sum((sids_arr[iu] == sids_arr[ju]) & (conds_arr[iu] != conds_arr[ju])))
    has_native_cross = native_cross_pos >= 25

    clean_res = _pair_eer(mat_c, mat_c) or (1.0, 1.0)
    noisy_res = _pair_eer(mat_c, mat_n) or (1.0, 1.0)
    raw_cross_res = (
        (_pair_eer(mat_c, mat_c, cross_only=True) if has_native_cross else noisy_res)
        or noisy_res
    )
    out: dict[str, float] = {
        "clean_eer": round(clean_res[0], 5),
        "clean_mindcf": round(clean_res[1], 5),
        "noisy_eer": round(noisy_res[0], 5),
        "cross_cond_eer": round(raw_cross_res[0], 5),
    }

    sing_res = _pair_eer(mat_c, mat_c, pair_mask=sing_both_mask)
    if sing_res is not None:
        out["singing_eer"] = round(sing_res[0], 5)
    role_res = _pair_eer(mat_c, mat_c, pair_mask=cross_role_mask)
    if role_res is not None:
        out["speech_singing_eer"] = round(role_res[0], 5)

    if nap_matrix is not None:
        proj_c = mat_c @ nap_matrix.T
        proj_c = proj_c / np.maximum(np.linalg.norm(proj_c, axis=1, keepdims=True), 1e-12)
        proj_n = mat_n @ nap_matrix.T
        proj_n = proj_n / np.maximum(np.linalg.norm(proj_n, axis=1, keepdims=True), 1e-12)
        if has_native_cross:
            cross_nap_res = _pair_eer(proj_c, proj_c, cross_only=True) or (1.0, 1.0)
        else:
            cross_nap_res = _pair_eer(proj_c, proj_n, cross_only=False) or (1.0, 1.0)
        out["cross_eer_nap"] = round(cross_nap_res[0], 5)
        out["nap_eer_reduction"] = round(raw_cross_res[0] - cross_nap_res[0], 5)
        sing_nap_res = _pair_eer(proj_c, proj_c, pair_mask=sing_both_mask)
        if sing_nap_res is not None:
            out["singing_eer_nap"] = round(sing_nap_res[0], 5)
        role_nap_res = _pair_eer(proj_c, proj_c, pair_mask=cross_role_mask)
        if role_nap_res is not None:
            out["speech_singing_eer_nap"] = round(role_nap_res[0], 5)
    model.train()
    return out


def train_speaker(
    *,
    manifest_path: Path,
    out_dir: Path,
    bucket: Any = None,
    gcs_prefix: str = "cleanroom/speaker",
    steps: int = 200000,
    batch_size: int = 64,
    lr: float = 1e-3,
    warmup_steps: int = 3000,
    ema_decay: float = 0.999,
    nap_rank: int = 32,
    min_nap_pairs: int = 500,
    lmft_ratio: float = 0.15,
    save_every: int = 2500,
    eval_every: int = 5000,
    max_wall_sec: int = DEFAULT_MAX_WALL_SEC,
    enforce_quality_gates: bool = True,
    device: Optional[str] = None,
) -> dict[str, Any]:
    configure_blackwell_runtime()
    rank, local_rank, world_size = init_ddp()
    is_main = rank == 0

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prov = validate_corpus_provenance(manifest)
    validate_manifest_for_target(manifest, target="speaker")
    train_items = list(manifest.get("train") or [])
    if not train_items:
        raise RuntimeError(f"No train items in speaker manifest: {manifest_path}")
    val_items = list(manifest.get("val") or [])
    test_items = list(manifest.get("test") or [])
    raw_cal_items = list(manifest.get("calibration") or [])
    raw_rir_paths = list(manifest.get("rirs") or ())
    explicit_val_rirs = list(manifest.get("val_rirs") or ())
    train_rirs, eval_rirs = _split_disjoint_rirs(raw_rir_paths, explicit_val_rirs)
    noise_paths = list(manifest.get("noises") or ())

    speakers = sorted({str(x["speaker"]) for x in train_items})
    spk_to_id = {s: i for i, s in enumerate(speakers)}
    num_classes = max(2, len(speakers)) * 3  # 3x speed perturbation speaker classes

    verified_train_items = [r for r in train_items if not is_unverified_multi_speaker_id(str(r["speaker"]))]
    if not verified_train_items:
        raise RuntimeError(f"No verified speaker train items remain in speaker manifest: {manifest_path}")
    verified_val_items = [r for r in val_items if not is_unverified_multi_speaker_id(str(r["speaker"]))]
    verified_test_items = [r for r in test_items if not is_unverified_multi_speaker_id(str(r["speaker"]))]
    verified_cal_items = [r for r in raw_cal_items if not is_unverified_multi_speaker_id(str(r["speaker"]))]
    excluded_train = len(train_items) - len(verified_train_items)
    excluded_val = len(val_items) - len(verified_val_items)
    excluded_test = len(test_items) - len(verified_test_items)
    excluded_cal = len(raw_cal_items) - len(verified_cal_items)
    verified_speakers = len({str(x["speaker"]) for x in verified_train_items})

    dev = device or (f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    frontend = MelFrontend().to(dev)
    raw_model = ReDimNet().to(dev)
    ema = ModelEMA(raw_model, decay=ema_decay)
    model: nn.Module = raw_model
    head: nn.Module = AAMSoftmaxHead(EMBED_DIM, num_classes, sub_centers=3, scale=30.0, margin=0.2).to(dev)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if dev.startswith("cuda") else None, find_unused_parameters=True)
        head = DDP(head, device_ids=[local_rank] if dev.startswith("cuda") else None)
    model = maybe_compile_model(model)

    params = list(model.parameters()) + list(head.parameters())
    optim = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = build_warmup_cosine_scheduler(optim, warmup_steps=warmup_steps, total_steps=steps, min_lr_ratio=0.01)

    local_ckpt = out_dir / "latest_ckpt.pt"
    best_ckpt = out_dir / "best_ckpt.pt"
    step = 0
    best_eer = 1.0
    ckpt = ddp_restore_resume_checkpoint(bucket, gcs_prefix, local_ckpt, is_main=is_main, world_size=world_size)
    if ckpt is not None:
        unwrap_model(model).load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        if "head" in ckpt:
            unwrap_model(head).load_state_dict(ckpt["head"])
        if "optim" in ckpt:
            optim.load_state_dict(ckpt["optim"])
        if "sched" in ckpt:
            sched.load_state_dict(ckpt["sched"])
        step = int(ckpt.get("step", 0))
        if ckpt.get("verified_speaker_eval", False):
            best_eer = float(ckpt.get("best_eer", 1.0))
        else:
            best_eer = 1.0
            if is_main:
                print(
                    f"[retrain-speaker] Resetting best_eer=1.0 on resume from step={step} "
                    "(checkpoint missing verified_speaker_eval=True)",
                    flush=True,
                )

    lmft_start = int(steps * (1.0 - max(0.0, min(0.5, lmft_ratio)))) if steps >= 100 else steps + 1
    dataset = SpeakerWaveformDataset(
        verified_train_items,
        spk_to_id,
        crop_sec=6.0 if step >= lmft_start else 3.0,
        augment=True,
        speed_perturb=True,
        rir_paths=train_rirs,
        noise_paths=noise_paths,
    )
    sampler = DistributedSpeakerBalancedSampler(
        verified_train_items,
        num_replicas=world_size,
        rank=rank,
        samples_per_speaker=1,
        singing_target_frac=0.08,
        seed=42,
    )
    num_workers = resolve_num_workers(dev, default_cap=8)

    def _build_loader() -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=min(batch_size, max(1, len(sampler))),
            shuffle=False,
            sampler=sampler,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=dev.startswith("cuda"),
            persistent_workers=(num_workers > 0),
        )

    loader = _build_loader()

    budget = SliceBudget(max_wall_sec=max_wall_sec, enable_spot_watchdog=is_main)
    budget.install_signal_handlers()
    syncer = MilestoneSyncer(bucket=bucket, out_dir=out_dir, gcs_prefix=gcs_prefix) if is_main else None
    if syncer is not None:
        syncer.start()

    lmft_active = step >= lmft_start
    if lmft_active:
        unwrap_model(head).set_margin_scale(margin=0.5, scale=35.0)
        for pg in optim.param_groups:
            pg["lr"] = min(pg["lr"], 5e-5)

    handed_off = False
    last_loss = 0.0
    epoch = step // max(1, len(loader))
    t_log = time.monotonic()
    steps_since_log = 0
    if is_main:
        print(
            f"[retrain-speaker] Starting ReDimNet2-B6 training: train={len(verified_train_items)}/{len(train_items)} "
            f"val={len(verified_val_items)}/{len(val_items)} test={len(verified_test_items)}/{len(test_items)} "
            f"cal={len(verified_cal_items)}/{len(raw_cal_items)} "
            f"excluded_pseudo=(train:{excluded_train},val:{excluded_val},test:{excluded_test},cal:{excluded_cal}) "
            f"speakers={verified_speakers}/{len(speakers)} rirs={len(dataset.rir_paths)} "
            f"noises={len(dataset.noise_paths)} step={step}/{steps} batch_size={batch_size} device={dev}",
            flush=True,
        )
    try:
        model.train()
        head.train()
        while step < steps:
            if not lmft_active and step >= lmft_start:
                # Stage-2 Large-Margin Fine-Tuning (LMFT: 6s=96000-sample crops, margin=0.5, scale=35, lr=5e-5)
                lmft_active = True
                dataset.set_crop_sec(6.0)
                unwrap_model(head).set_margin_scale(margin=0.5, scale=35.0)
                for pg in optim.param_groups:
                    pg["lr"] = 5e-5
                loader = _build_loader()
                if is_main:
                    print(
                        f"[retrain-speaker] Entering Stage-2 LMFT at step {step} "
                        f"(6.0s / {dataset.crop_samples} smp, margin=0.5, scale=35)",
                        flush=True,
                    )
            if sampler is not None:
                sampler.set_epoch(epoch)
            epoch += 1
            for wav_b, sid_b, _cond_b in loader:
                if step >= steps:
                    break
                if budget.should_stop(world_size=world_size, device=dev):
                    ddp_save_checkpoint_atomic(
                        lambda: {
                            "step": step,
                            "best_eer": best_eer,
                            "verified_speaker_eval": True,
                            "model": unwrap_model(model).state_dict(),
                            "ema": ema.state_dict(),
                            "head": unwrap_model(head).state_dict(),
                            "optim": optim.state_dict(),
                            "sched": sched.state_dict(),
                        },
                        local_ckpt,
                        is_main=is_main,
                        world_size=world_size,
                    )
                    handed_off = True
                    break
                wav_b = wav_b.to(dev, non_blocking=True)
                sid_b = sid_b.to(dev, non_blocking=True)
                optim.zero_grad(set_to_none=True)
                with torch.no_grad():
                    mel_b = _spec_augment_mel(frontend(wav_b))
                use_amp = dev.startswith("cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    emb = model(mel_b)
                    loss = head(emb, sid_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                optim.step()
                if not lmft_active:
                    sched.step()
                ema.update(model)
                step += 1
                steps_since_log += 1
                last_loss = float(loss.detach().item())

                if is_main and (step in (1, 10) or step % 50 == 0):
                    dt = max(time.monotonic() - t_log, 1e-6)
                    sps = steps_since_log / dt
                    mem_gb = (torch.cuda.memory_allocated(dev) / (1024 ** 3)) if dev.startswith("cuda") else 0.0
                    cur_lr = float(optim.param_groups[0]["lr"])
                    print(
                        f"[retrain-speaker] step={step}/{steps} loss={last_loss:.4f} lr={cur_lr:.2e} "
                        f"steps/s={sps:.2f} vram_gb={mem_gb:.2f}",
                        flush=True,
                    )
                    t_log = time.monotonic()
                    steps_since_log = 0

                if step == 250 or step % save_every == 0 or step == steps:
                    ddp_save_checkpoint_atomic(
                        lambda: {
                            "step": step,
                            "best_eer": best_eer,
                            "verified_speaker_eval": True,
                            "model": unwrap_model(model).state_dict(),
                            "ema": ema.state_dict(),
                            "head": unwrap_model(head).state_dict(),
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
                        if verified_val_items:
                            eval_net = ema.clone_eval_model(model).to(dev)
                            val_m = evaluate_speaker_verification(eval_net, frontend, verified_val_items, device=dev, rir_paths=eval_rirs)
                            c_eer = float(val_m.get("clean_eer", 1.0))
                            if c_eer < best_eer:
                                best_eer = c_eer
                                save_checkpoint_atomic(
                                    {
                                        "step": step,
                                        "best_eer": best_eer,
                                        "verified_speaker_eval": True,
                                        "model": eval_net.state_dict(),
                                        "val_metrics": val_m,
                                    },
                                    best_ckpt,
                                )
                            del eval_net
                        append_eval_history(out_dir, {"model": "redimnet2-clean", "step": step, "aam_loss": round(last_loss, 5), **val_m})
                        print(f"[retrain-speaker] eval step={step}/{steps} loss={last_loss:.4f} metrics={val_m}", flush=True)
                    ddp_barrier(world_size)
                if not lmft_active and step >= lmft_start and step < steps:
                    # Drain 3.0s worker prefetch queue and rebuild DataLoader cleanly for Stage-2 6.0s LMFT
                    break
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

    export_net = ema.clone_eval_model(model).to(dev)
    if best_ckpt.is_file():
        best_state = load_checkpoint_safe(best_ckpt)
        if best_state is not None and "model" in best_state and best_state.get("verified_speaker_eval", False):
            export_net.load_state_dict(best_state["model"], strict=True)
    export_net.eval()

    # Strictly out-of-sample clean-room NAP calibration: NEVER fit NAP on the same test/val split being scored!
    nap_cal_items, final_eval_items = split_disjoint_nap_calibration_and_eval(
        verified_train_items,
        verified_val_items,
        verified_cal_items,
        verified_test_items,
    )
    by_spk_cal: dict[str, list[dict[str, Any]]] = {}
    for rec in nap_cal_items:
        by_spk_cal.setdefault(str(rec["speaker"]), []).append(rec)
    cal_selected: list[dict[str, Any]] = []
    r_idx = 0
    cal_spk_keys = sorted(by_spk_cal.keys())
    cal_cap = min(max(2000, len(cal_spk_keys) * 4), 4000, len(nap_cal_items))
    while len(cal_selected) < cal_cap:
        added = False
        for sk in cal_spk_keys:
            recs = by_spk_cal[sk]
            if r_idx < len(recs):
                cal_selected.append(recs[r_idx])
                added = True
                if len(cal_selected) >= cal_cap:
                    break
        if not added:
            break
        r_idx += 1

    cal_spk_to_id = {s: i for i, s in enumerate(cal_spk_keys)}
    cal_dataset = SpeakerWaveformDataset(cal_selected, cal_spk_to_id, crop_sec=None, augment=False, speed_perturb=False)
    cal_loader = DataLoader(cal_dataset, batch_size=1, shuffle=False, drop_last=False, num_workers=0)
    cal_rirs = list(train_rirs)
    cal_noises = [p for p in noise_paths if Path(p).is_file()]
    cal_rng = np.random.default_rng(2026)
    all_embs: list[np.ndarray] = []
    all_sids: list[int] = []
    all_conds: list[str] = []
    with torch.no_grad():
        for wav_b, sid_b, cond_b in cal_loader:
            emb = export_net(frontend(wav_b.to(dev))).float().cpu().numpy()
            all_embs.append(emb)
            all_sids.extend(int(s) for s in sid_b)
            all_conds.extend(str(c) for c in cond_b)
            wav_np = wav_b[0].numpy()
            if cal_rirs:
                for c_tag in ("rir_a", "rir_b"):
                    rir_p = cal_rirs[int(cal_rng.integers(0, len(cal_rirs)))]
                    rir, rsr = read_audio(rir_p, always_2d=False)
                    if rir.ndim > 1:
                        rir = rir.mean(axis=1)
                    if rsr != SPEAKER_SR:
                        rir = resample_audio(rir, rsr, SPEAKER_SR, axis=-1)
                    if rir.size > 8:
                        wet = _convolve_rir_unity(wav_np, rir)
                        wet_t = torch.from_numpy(np.ascontiguousarray(wet)).unsqueeze(0).to(dev)
                        all_embs.append(export_net(frontend(wet_t)).float().cpu().numpy())
                        all_sids.extend(int(s) for s in sid_b)
                        all_conds.extend(f"{c}_{c_tag}" for c in cond_b)
            if cal_noises:
                ns_p = cal_noises[int(cal_rng.integers(0, len(cal_noises)))]
                ns, nsr = read_audio(ns_p, always_2d=False)
                if ns.ndim > 1:
                    ns = ns.mean(axis=1)
                if nsr != SPEAKER_SR:
                    ns = resample_audio(ns, nsr, SPEAKER_SR, axis=-1)
                if ns.size >= 8:
                    if ns.size < wav_np.size:
                        ns = np.tile(ns, (wav_np.size // max(1, ns.size)) + 1)[: wav_np.size]
                    else:
                        n0 = int(cal_rng.integers(0, ns.size - wav_np.size + 1))
                        ns = ns[n0 : n0 + wav_np.size]
                    sig_rms = max(float(np.sqrt(np.mean(wav_np ** 2))), 1e-6)
                    ns_rms = max(float(np.sqrt(np.mean(ns ** 2))), 1e-6)
                    noisy = (wav_np + ns * (sig_rms / ns_rms) * (10.0 ** (-10.0 / 20.0))).astype(np.float32)
                    noisy_t = torch.from_numpy(np.ascontiguousarray(noisy)).unsqueeze(0).to(dev)
                    all_embs.append(export_net(frontend(noisy_t)).float().cpu().numpy())
                    all_sids.extend(int(s) for s in sid_b)
                    all_conds.extend(f"{c}_noise_a" for c in cond_b)
    emb_mat = np.concatenate(all_embs, axis=0)
    nap_mat, selected_nap_rank = select_validated_nap_matrix(
        emb_mat,
        all_sids,
        all_conds,
        max_rank=nap_rank,
        min_pairs=min_nap_pairs,
    )
    print(
        f"[retrain-speaker] Fitted out-of-sample NAP on {len(cal_spk_keys)} speakers "
        f"({len(cal_selected)} utterances -> {emb_mat.shape[0]} cond embeddings, selected_rank={selected_nap_rank}/{nap_rank})",
        flush=True,
    )

    final_metrics = evaluate_speaker_verification(
        export_net, frontend, final_eval_items, device=dev, nap_matrix=nap_mat, rir_paths=eval_rirs
    )
    final_metrics["nap_rank_selected"] = float(selected_nap_rank)

    from safetensors.torch import save_file

    export_cpu = export_net.cpu().eval()
    frontend_cpu = frontend.cpu().eval()
    st_path = out_dir / "redimnet2_clean.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in export_cpu.state_dict().items()}, str(st_path))
    nap_path = out_dir / "tidyvoice_nap_192.npy"
    np.save(str(nap_path), nap_mat)

    onnx_path = out_dir / "redimnet2_clean.onnx"
    export_redimnet_onnx(export_cpu, onnx_path, frontend=frontend_cpu)
    final_metrics["onnx_min_cos"] = round(verify_onnx_parity(export_cpu, onnx_path, frontend=frontend_cpu), 6)

    return publish_clean_artifact_bundle(
        bucket=bucket,
        out_dir=out_dir,
        gcs_prefix=gcs_prefix,
        model_id="redimnet2-clean",
        primary_file=st_path,
        extra_files=(nap_path, onnx_path),
        repo_url="https://github.com/PalabraAI/redimnet2",
        training_data_audit=prov["audit_tag"],
        metrics=final_metrics,
        quality_gates=SPEAKER_QUALITY_GATES if enforce_quality_gates else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 4 Clean-Room Frontier ReDimNet2-B6 + Clean-Room NAP Trainer.")
    parser.add_argument("--bucket", type=str, default=resolve_gcs_bucket())
    parser.add_argument("--gcs-prefix", type=str, default=os.environ.get("RETRAIN_GCS_PREFIX", "cleanroom/speaker"))
    parser.add_argument("--gcs-mount", type=Path, default=Path(os.environ.get("GCS_MOUNT_DIR", "/mnt/gcs")))
    parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get("RETRAIN_WORK_DIR", "/mnt/nvme/cleanroom-speaker")))
    parser.add_argument("--steps", type=int, default=int(os.environ.get("PRETRAIN_STEPS", "200000")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("PRETRAIN_BATCH_SIZE", "64")))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("PRETRAIN_LR", "1e-3")))
    parser.add_argument("--warmup-steps", type=int, default=int(os.environ.get("PRETRAIN_WARMUP_STEPS", "3000")))
    parser.add_argument("--nap-rank", type=int, default=int(os.environ.get("NAP_RANK", "32")))
    parser.add_argument("--min-nap-pairs", type=int, default=int(os.environ.get("MIN_NAP_PAIRS", "500")))
    parser.add_argument("--save-every", type=int, default=int(os.environ.get("PRETRAIN_SAVE_EVERY", "2500")))
    parser.add_argument("--eval-every", type=int, default=int(os.environ.get("PRETRAIN_EVAL_EVERY", "5000")))
    parser.add_argument("--max-wall-sec", type=int, default=int(os.environ.get("PRETRAIN_MAX_WALL_SEC", "0")))
    args = parser.parse_args()

    from google.cloud import storage

    bucket = storage.Client().bucket(args.bucket) if args.bucket else None
    prepared_root = resolve_prepared_root(args.gcs_mount, args.work_dir, f"{args.gcs_prefix}/prepared")
    train_speaker(
        manifest_path=prepared_root / "manifest.json",
        out_dir=args.work_dir / "checkpoints",
        bucket=bucket,
        gcs_prefix=args.gcs_prefix,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        nap_rank=args.nap_rank,
        min_nap_pairs=args.min_nap_pairs,
        save_every=args.save_every,
        eval_every=args.eval_every,
        max_wall_sec=args.max_wall_sec,
    )


if __name__ == "__main__":
    main()
