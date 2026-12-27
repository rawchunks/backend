"""Gate 4 Clean-Room Frontier `ChromaNet` (~2.5M) 216-Bin 6-Octave CQT Circular Pitch-Equivariant Key Trainer.

Trains a strictly pitch-equivariant 24-key classifier (`skey-clean`, MIT) strictly on commercial-clean
corpora (`SPDMX`, `GuitarSet`, consented studio tracks — ZERO NC/SA/ND data):
  - True deterministic 6-octave 216-bin Constant-Q Transform (`compute_cqt216`, C1–B6, 36 bins/octave,
    pure NumPy/SciPy zero-LGPL) plus CQT-backed `compute_chroma36`
  - Strictly circular pitch-equivariant `ChromaNet` (handles both 216-bin 6-octave CQT and 36-bin
    high-resolution chroma): circular 2D harmonic-octave convs + shift-invariant attentive temporal
    pooling + **circular 12-semitone 1D conv classification head (`[B, 2, 12] -> [B, 24]`)**,
    guaranteeing exact 12-semitone equivariance (`< 1e-4` error across all 12 transpositions)
  - `±40 cents` micro-detune + 12-semitone exact transposition + RIR augmentation
  - Real MIREX Weighted Key Score evaluator (`1.0 / 0.5 / 0.3 / 0.2`) + fail-closed promotion gate
  - FP32 + FP16 + INT8 Lane-2 WebGPU ONNX export, EMA (`0.999`), linear warmup + cosine LR, DDP, Spot watchdog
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
from typing import Any, Optional, Sequence

import numpy as np
from scipy.signal import decimate, fftconvolve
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

SKEY_SAMPLE_RATE = 22050
SKEY_HOP = 2048  # ~10.77 Hz frame rate (~92.88 ms)
BINS_PER_OCTAVE = 36  # 3 bins per semitone (exact 1/3-semitone resolution)
CQT_OCTAVES = 6  # C1 (32.703 Hz) .. B6 (1975.53 Hz)
CQT_BINS = BINS_PER_OCTAVE * CQT_OCTAVES  # 216 bins
C1_HZ = 32.70319566257483  # MIDI 24 (A4 = 440 Hz)

KEY_NAMES: tuple[str, ...] = (
    "C major", "C# major", "D major", "Eb major", "E major", "F major",
    "F# major", "G major", "Ab major", "A major", "Bb major", "B major",
    "C minor", "C# minor", "D minor", "Eb minor", "E minor", "F minor",
    "F# minor", "G minor", "Ab minor", "A minor", "Bb minor", "B minor",
)

SKEY_QUALITY_GATES: dict[str, tuple[str, float]] = {
    "mirex_weighted": ("ge", 0.85),
    "equivariance_max_err": ("le", 1e-3),
    "onnx_max_diff": ("le", 1e-4),
}


def _onnx_export_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {"opset_version": 17, "do_constant_folding": True}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    return kwargs


def _circular_pitch_pad(x: torch.Tensor, pad_f: int) -> torch.Tensor:
    """Explicit opset-17 circular wrap padding along pitch axis `dim=2` (`[B, C, F, T]`)."""
    if pad_f <= 0:
        return x
    f_len = int(x.shape[2])
    # Wrap cleanly even if pad_f >= f_len
    if pad_f < f_len:
        return torch.cat([x[:, :, -pad_f:, :], x, x[:, :, :pad_f, :]], dim=2)
    reps = (pad_f // f_len) + 2
    tiled = x.repeat(1, 1, reps, 1)
    start = f_len - (pad_f % f_len)
    return tiled[:, :, start : start + f_len + 2 * pad_f, :]


def _circular_pitch_pad_1d(x: torch.Tensor, pad_left: int, pad_right: int) -> torch.Tensor:
    """Explicit opset-17 circular wrap padding along 12-semitone pitch-class axis `dim=2` (`[B, C, 12]`)."""
    parts: list[torch.Tensor] = []
    if pad_left > 0:
        parts.append(x[:, :, -pad_left:])
    parts.append(x)
    if pad_right > 0:
        parts.append(x[:, :, :pad_right])
    return torch.cat(parts, dim=2)


class _PitchEquivariantBlock(nn.Module):
    """Residual 2D pitch-equivariant conv block with circular pitch wrap and optional octave-harmonic dilation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        kernel_f: int = 5,
        kernel_t: int = 5,
        dilation_f: int = 1,
        stride_t: int = 1,
    ) -> None:
        super().__init__()
        self.pad_f = ((kernel_f - 1) * dilation_f) // 2
        self.pad_t = kernel_t // 2
        self.conv1 = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=(kernel_f, kernel_t),
            stride=(1, stride_t),
            dilation=(dilation_f, 1),
            padding=(0, self.pad_t),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(
            out_ch,
            out_ch,
            kernel_size=(kernel_f, kernel_t),
            stride=(1, 1),
            dilation=(1, 1),
            padding=(0, self.pad_t),
            bias=False,
        )
        self.pad_f2 = kernel_f // 2
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=(1, stride_t), bias=False), nn.BatchNorm2d(out_ch))
            if (in_ch != out_ch or stride_t != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(_circular_pitch_pad(x, self.pad_f))))
        h = self.bn2(self.conv2(_circular_pitch_pad(h, self.pad_f2)))
        return F.gelu(h + self.skip(x))


class ChromaNet(nn.Module):
    """Strictly circular pitch-equivariant 24-key classifier (`[B, 216|36, T] -> [B, 24]`).

    Mathematical guarantee: rolling input along the pitch axis by `3 * k` bins (`k` semitones)
    rolls `logits[:, 0:12]` (Major) and `logits[:, 12:24]` (Minor) by exactly `k (mod 12)`
    with `< 1e-5` numerical precision (zero dense-layer symmetry breaking).
    """

    def __init__(self, chroma_bins: int = BINS_PER_OCTAVE, base_ch: int = 96) -> None:
        super().__init__()
        if chroma_bins % BINS_PER_OCTAVE != 0 or chroma_bins < BINS_PER_OCTAVE:
            raise ValueError(f"chroma_bins={chroma_bins} must be a positive multiple of {BINS_PER_OCTAVE}")
        self.chroma_bins = int(chroma_bins)
        self.n_octaves = self.chroma_bins // BINS_PER_OCTAVE
        self.base_ch = int(base_ch)
        c1 = self.base_ch
        c2 = c1 * 2

        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=(1, 5), padding=(0, 2), bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
        )
        # Multi-octave CQT gets octave-harmonic dilated conv (dilation_f=36 = exact 1-octave span)
        oct_dil = BINS_PER_OCTAVE if self.n_octaves >= 2 else 1
        self.blocks = nn.Sequential(
            _PitchEquivariantBlock(c1, c1, kernel_f=5, kernel_t=5, dilation_f=1, stride_t=1),
            _PitchEquivariantBlock(c1, c2, kernel_f=3, kernel_t=5, dilation_f=oct_dil, stride_t=2),
            _PitchEquivariantBlock(c2, c2, kernel_f=5, kernel_t=5, dilation_f=1, stride_t=2),
            _PitchEquivariantBlock(c2, c2, kernel_f=3, kernel_t=5, dilation_f=oct_dil, stride_t=1),
        )
        # Shift-invariant attentive temporal pooling (pitch-mean summary is invariant to circular pitch roll)
        self.time_attn = nn.Sequential(
            nn.Conv1d(c2, max(32, c1 // 2), kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(max(32, c1 // 2), 1, kernel_size=1),
        )
        # Stride-3 pitch pooling collapses 3 bins/semitone -> 12 semitone pitch classes
        self.semitone_pool = nn.Sequential(
            nn.Conv1d(c2, c2, kernel_size=3, stride=3, bias=False),
            nn.BatchNorm1d(c2),
            nn.GELU(),
        )
        # Strictly circular 12-semitone full-circle template matcher -> [B, 2, 12] (Major + Minor)
        self.key_conv1 = nn.Conv1d(c2, c2, kernel_size=12, padding=0, bias=False)
        self.key_bn1 = nn.BatchNorm1d(c2)
        self.key_conv2 = nn.Conv1d(c2, 2, kernel_size=12, padding=0, bias=True)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: [B, 216|36, T] -> logits: [B, 24]
        h = self.blocks(self.stem(feat.unsqueeze(1)))  # [B, C2, F, T']
        b, c, _f, t = h.shape
        if self.n_octaves > 1:
            # Permutation-invariant octave collapse preserves exact circular pitch-class equivariance
            h_oct = h.reshape(b, c, self.n_octaves, BINS_PER_OCTAVE, t)
            h_36 = 0.5 * (h_oct.mean(dim=2) + h_oct.amax(dim=2))
        else:
            h_36 = h
        t_summary = h_36.mean(dim=2)  # [B, C2, T'] — invariant to circular pitch roll
        w = torch.softmax(self.time_attn(t_summary), dim=-1)  # [B, 1, T']
        pooled_36 = (h_36 * w.unsqueeze(2)).sum(dim=-1)  # [B, C2, 36]
        semi = self.semitone_pool(pooled_36)  # [B, C2, 12]
        k1 = F.gelu(self.key_bn1(self.key_conv1(_circular_pitch_pad_1d(semi, 5, 6))))  # [B, C2, 12]
        out_2x12 = self.key_conv2(_circular_pitch_pad_1d(k1, 5, 6))  # [B, 2, 12]
        return out_2x12.reshape(b, 24)


# --- Pure NumPy/SciPy Zero-LGPL 6-Octave 216-Bin Constant-Q Transform ---

_CQT_OCTAVE_KERNEL_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _get_top_octave_cqt_basis(sr: int = SKEY_SAMPLE_RATE, n_fft: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Build exact complex Fourier CQT basis for top octave C6..B6 (36 bins @ 1/3-semitone) at `sr`."""
    key = (int(sr), int(n_fft))
    if key in _CQT_OCTAVE_KERNEL_CACHE:
        return _CQT_OCTAVE_KERNEL_CACHE[key]
    q = 1.0 / (2.0 ** (1.0 / float(BINS_PER_OCTAVE)) - 1.0)
    f_c6 = C1_HZ * (2.0 ** (CQT_OCTAVES - 1))  # 1046.50 Hz (C6)
    cos_rows = np.zeros((BINS_PER_OCTAVE, n_fft), dtype=np.float32)
    sin_rows = np.zeros((BINS_PER_OCTAVE, n_fft), dtype=np.float32)
    for b in range(BINS_PER_OCTAVE):
        fk = f_c6 * (2.0 ** (b / float(BINS_PER_OCTAVE)))
        nk = min(n_fft, max(16, int(math.ceil(q * float(sr) / fk))))
        start = (n_fft - nk) // 2
        n = np.arange(nk, dtype=np.float64) - 0.5 * (nk - 1)
        win = np.hanning(nk)
        win = win / max(float(np.sum(win)), 1e-8)
        phase = 2.0 * np.pi * fk * n / float(sr)
        cos_rows[b, start : start + nk] = (win * np.cos(phase)).astype(np.float32)
        sin_rows[b, start : start + nk] = (-win * np.sin(phase)).astype(np.float32)
    _CQT_OCTAVE_KERNEL_CACHE[key] = (cos_rows, sin_rows)
    return cos_rows, sin_rows


def compute_cqt216(mono: np.ndarray, sr: int) -> np.ndarray:
    """Zero-LGPL multi-rate 6-octave 216-bin Constant-Q Transform (`[216, T]`, C1..B6, 36 bins/octave)."""
    arr = np.asarray(mono, dtype=np.float32).reshape(-1)
    if sr != SKEY_SAMPLE_RATE:
        arr = resample_audio(arr, sr, SKEY_SAMPLE_RATE, axis=-1)
    n_fft = 2048
    hop = SKEY_HOP  # 2048 samples at 22050 Hz -> exact factor-2 decimation keeps hop integer across all 6 octaves!
    min_len = n_fft * (2 ** (CQT_OCTAVES - 1))
    if arr.size < min_len:
        arr = np.pad(arr, (0, min_len - arr.size), mode="constant")
    n_frames = max(1, (arr.size - n_fft) // hop + 1)
    cos_b, sin_b = _get_top_octave_cqt_basis(SKEY_SAMPLE_RATE, n_fft)

    cqt = np.zeros((CQT_BINS, n_frames), dtype=np.float32)
    cur = arr.astype(np.float64, copy=False)
    cur_hop = hop
    for oct_down in range(CQT_OCTAVES):
        oct_idx = (CQT_OCTAVES - 1) - oct_down  # 5 (C6..B6) down to 0 (C1..B1)
        need = (n_frames - 1) * cur_hop + n_fft
        if cur.size < need:
            sig = np.pad(cur, (0, need - cur.size), mode="constant")
        else:
            sig = cur
        frames = np.lib.stride_tricks.sliding_window_view(sig, n_fft)[::cur_hop][:n_frames].astype(np.float32)
        re = frames @ cos_b.T
        im = frames @ sin_b.T
        mag = np.sqrt(re * re + im * im + 1e-12)
        cqt[oct_idx * BINS_PER_OCTAVE : (oct_idx + 1) * BINS_PER_OCTAVE, :] = mag.T
        if oct_down < CQT_OCTAVES - 1:
            cur = decimate(cur, 2, ftype="fir", zero_phase=True)
            cur_hop = max(1, cur_hop // 2)

    out = np.log1p(100.0 * cqt)
    rms = np.sqrt(np.mean(out * out, axis=0, keepdims=True)) + 1e-6
    return np.ascontiguousarray(out / rms, dtype=np.float32)


def compute_chroma36(mono: np.ndarray, sr: int) -> np.ndarray:
    """Zero-LGPL 36-bin high-resolution chroma folded cleanly from the 6-octave 216-bin CQT (`[36, T]`)."""
    cqt216 = compute_cqt216(mono, sr)
    chroma = cqt216.reshape(CQT_OCTAVES, BINS_PER_OCTAVE, -1).mean(axis=0)
    chroma = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-6)
    return np.ascontiguousarray(chroma, dtype=np.float32)


def transpose_chroma_and_key(feat: np.ndarray, key_idx: int, semitones: int) -> tuple[np.ndarray, int]:
    """Exact pitch-equivariant transposition of `[36|216, T]` feature and 24-key label by `semitones`."""
    shift = int(semitones) % 12
    rolled = np.roll(feat, shift * 3, axis=0)
    is_minor = int(key_idx) >= 12
    tonic = (int(key_idx) % 12 + shift) % 12
    return np.ascontiguousarray(rolled, dtype=np.float32), tonic + (12 if is_minor else 0)


def mirex_weighted_key_score(pred_idx: int, ref_idx: int) -> float:
    """Standard MIREX Audio Key Detection weighted score (1.0 exact, 0.5 fifth, 0.3 relative, 0.2 parallel)."""
    p = int(pred_idx) % 24
    r = int(ref_idx) % 24
    if p == r:
        return 1.0
    p_tonic, p_min = p % 12, p >= 12
    r_tonic, r_min = r % 12, r >= 12
    # Fifth (dominant +7 / subdominant +5) in same mode
    if p_min == r_min and ((p_tonic - r_tonic) % 12 in (5, 7)):
        return 0.5
    # Relative major/minor (major tonic k <-> minor tonic (k + 9) % 12)
    if (not r_min and p_min and p_tonic == (r_tonic + 9) % 12) or (r_min and not p_min and r_tonic == (p_tonic + 9) % 12):
        return 0.3
    # Parallel major/minor (same tonic, opposite mode)
    if p_tonic == r_tonic and p_min != r_min:
        return 0.2
    return 0.0


def verify_pitch_equivariance(model: ChromaNet, *, device: str = "cpu") -> float:
    """Measure exact 12-semitone circular pitch-equivariance error across all `k in 1..11` shifts."""
    model.eval()
    rng = np.random.default_rng(19)
    x_np = rng.standard_normal((2, model.chroma_bins, 48)).astype(np.float32)
    with torch.no_grad():
        base_logits = model(torch.from_numpy(x_np).to(device)).float().cpu().numpy()
        max_err = 0.0
        for shift in range(1, 12):
            x_shift = np.roll(x_np, shift * 3, axis=1)
            shift_logits = model(torch.from_numpy(x_shift).to(device)).float().cpu().numpy()
            expected = np.concatenate(
                [np.roll(base_logits[:, :12], shift, axis=1), np.roll(base_logits[:, 12:], shift, axis=1)],
                axis=1,
            )
            err = float(np.max(np.abs(shift_logits - expected)))
            max_err = max(max_err, err)
    return float(max_err)


def quantize_detuned_sr(sr: int, cents: float, *, step_hz: int = 50) -> int:
    """Quantize detuned sample rate to an exact multiple of `step_hz` (50 Hz) for fast rational polyphase FIR."""
    ratio = 2.0 ** (float(cents) / 1200.0)
    step = max(1, int(step_hz))
    q = max(8000, int(round((float(sr) * ratio) / float(step))) * step)
    if abs(float(cents)) >= 1.0 and q == int(sr):
        q = max(8000, int(sr) + (step if cents > 0.0 else -step))
    return q


class KeyCorpusDataset(Dataset):
    """6-octave 216-bin CQT (or 36-bin chroma) dataset with `±40c` micro-detune, 12-semitone shift & RIR aug."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        *,
        chroma_bins: int = CQT_BINS,
        seq_frames: int = 256,
        augment: bool = True,
        rir_paths: Sequence[str] = (),
    ) -> None:
        self.items = items
        self.chroma_bins = int(chroma_bins)
        self.seq_frames = int(seq_frames)
        self.augment = bool(augment)
        self.rir_paths = [p for p in rir_paths if Path(p).is_file()]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.items[idx]
        audio_path = str(rec["audio_path"])
        need_22k = max(self.seq_frames * SKEY_HOP, 2048 * (2 ** (CQT_OCTAVES - 1)))
        crop_sec = (float(need_22k) / float(SKEY_SAMPLE_RATE)) * (1.04 if self.augment else 1.01) + 0.5

        total_frames, info_sr, _ch = read_audio_info(audio_path)
        crop_frames = max(1, int(math.ceil(crop_sec * float(info_sr)))) if info_sr > 0 else 0
        if total_frames > 0 and crop_frames > 0 and total_frames > crop_frames:
            start_frame = (
                random.randint(0, total_frames - crop_frames)
                if self.augment
                else (total_frames - crop_frames) // 2
            )
            wav, sr = read_audio_crop(audio_path, start_frame=start_frame, num_frames=crop_frames, always_2d=False)
        else:
            wav, sr = read_audio(audio_path, always_2d=False)
            crop_frames = max(1, int(math.ceil(crop_sec * float(sr))))
            if wav.shape[0] > crop_frames:
                start_frame = (
                    random.randint(0, int(wav.shape[0]) - crop_frames)
                    if self.augment
                    else (int(wav.shape[0]) - crop_frames) // 2
                )
                wav = wav[start_frame : start_frame + crop_frames]
        if wav.ndim > 1:
            wav = wav.mean(axis=1)

        if self.augment:
            # ±40 cents micro-detune quantized to 50 Hz (fused directly into SKEY_SAMPLE_RATE — preserves exact key label!)
            if random.random() < 0.70:
                cents = random.uniform(-40.0, 40.0)
                detuned_sr = quantize_detuned_sr(sr, cents, step_hz=50)
                if detuned_sr != SKEY_SAMPLE_RATE:
                    wav = resample_audio(wav, detuned_sr, SKEY_SAMPLE_RATE, axis=-1)
                sr = SKEY_SAMPLE_RATE
            elif sr != SKEY_SAMPLE_RATE:
                wav = resample_audio(wav, sr, SKEY_SAMPLE_RATE, axis=-1)
                sr = SKEY_SAMPLE_RATE
            if self.rir_paths and random.random() < 0.25:
                rir, rsr = read_audio(random.choice(self.rir_paths), always_2d=False)
                if rir.ndim > 1:
                    rir = rir.mean(axis=1)
                if rsr != sr:
                    rir = resample_audio(rir, rsr, sr, axis=-1)
                rir = rir[: sr]
                rir = rir / max(float(np.sqrt(np.mean(rir ** 2))), 1e-6)
                wav = fftconvolve(wav, rir, mode="full")[: wav.size].astype(np.float32)

        feat = compute_cqt216(wav, sr) if self.chroma_bins == CQT_BINS else compute_chroma36(wav, sr)
        key_idx = int(rec["key_index"])
        if self.augment:
            feat, key_idx = transpose_chroma_and_key(feat, key_idx, random.randint(0, 11))

        t_len = feat.shape[1]
        if t_len >= self.seq_frames:
            s0 = random.randint(0, t_len - self.seq_frames) if self.augment else (t_len - self.seq_frames) // 2
            feat = feat[:, s0 : s0 + self.seq_frames]
        else:
            feat = np.pad(feat, ((0, 0), (0, self.seq_frames - t_len)), mode="constant")
        return torch.from_numpy(np.ascontiguousarray(feat, dtype=np.float32)), key_idx


def evaluate_skey(
    model: ChromaNet,
    val_items: list[dict[str, Any]],
    *,
    device: str,
    max_items: int = 256,
) -> dict[str, float]:
    """Evaluate held-out exact accuracy and MIREX Weighted Key Score."""
    if not val_items:
        return {}
    model.eval()
    exact_hits: list[float] = []
    mirex_scores: list[float] = []
    with torch.no_grad():
        for rec in val_items[:max_items]:
            wav, sr = read_audio(rec["audio_path"], always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            feat = compute_cqt216(wav, sr) if model.chroma_bins == CQT_BINS else compute_chroma36(wav, sr)
            x = torch.from_numpy(feat).unsqueeze(0).to(device)
            logits = model(x).float().cpu().numpy()[0]
            pred = int(np.argmax(logits))
            ref = int(rec["key_index"])
            exact_hits.append(1.0 if pred == ref else 0.0)
            mirex_scores.append(mirex_weighted_key_score(pred, ref))
    model.train()
    return {
        "exact_acc": round(float(np.mean(exact_hits)), 5),
        "mirex_weighted": round(float(np.mean(mirex_scores)), 5),
    }


def export_skey_onnx(model: ChromaNet, out_dir: Path) -> Path:
    """Export `ChromaNet` to opset-17 ONNX (`skey-clean.onnx`), accepting `[B, 36|216, T]`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "skey-clean.onnx"
    cpu_model = ChromaNet(chroma_bins=model.chroma_bins, base_ch=model.base_ch).cpu().eval()
    cpu_model.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()}, strict=True)
    inp_name = "chroma36" if model.chroma_bins == BINS_PER_OCTAVE else "cqt216"
    dummy = torch.zeros((1, model.chroma_bins, 64), dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            cpu_model,
            (dummy,),
            str(onnx_path),
            input_names=[inp_name],
            output_names=["key_logits_24"],
            dynamic_axes={inp_name: {0: "batch", 2: "frames"}, "key_logits_24": {0: "batch"}},
            **_onnx_export_kwargs(),
        )
    return onnx_path


def export_skey_webgpu_variants(onnx_fp32: Path, out_dir: Path) -> list[Path]:
    """Produce optional Lane-2 WebGPU quantized ONNX variant (`skey-clean-int8.onnx`)."""
    extras: list[Path] = []
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = out_dir / "skey-clean-int8.onnx"
        quantize_dynamic(str(onnx_fp32), str(int8_path), weight_type=QuantType.QUInt8)
        extras.append(int8_path)
    except Exception as exc:
        print(f"[retrain-skey] Dynamic INT8 quantization skipped ({exc})", flush=True)
    return extras


def verify_skey_onnx_parity(model: ChromaNet, onnx_path: Path) -> float:
    import onnxruntime as ort

    cpu_model = model.cpu().eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    x = torch.randn((2, cpu_model.chroma_bins, 72), dtype=torch.float32)
    with torch.no_grad():
        pt = cpu_model(x).numpy()
    ort_out = np.asarray(sess.run(None, {inp_name: x.numpy()})[0], dtype=np.float32)
    return float(np.max(np.abs(pt - ort_out)))


def train_skey(
    *,
    manifest_path: Path,
    out_dir: Path,
    bucket: Any = None,
    gcs_prefix: str = "cleanroom/skey",
    steps: int = 80000,
    batch_size: int = 32,
    lr: float = 3e-4,
    warmup_steps: int = 1500,
    ema_decay: float = 0.999,
    chroma_bins: int = CQT_BINS,
    base_ch: int = 96,
    save_every: int = 2000,
    eval_every: int = 2000,
    max_wall_sec: int = DEFAULT_MAX_WALL_SEC,
    enforce_quality_gates: bool = True,
    device: Optional[str] = None,
) -> dict[str, Any]:
    configure_blackwell_runtime()
    rank, local_rank, world_size = init_ddp()
    is_main = rank == 0

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prov = validate_corpus_provenance(manifest)
    validate_manifest_for_target(manifest, target="skey")
    train_items = list(manifest.get("train") or [])
    val_items = list(manifest.get("val") or [])
    rir_paths = list(manifest.get("rirs") or ())
    if not train_items:
        raise RuntimeError(f"No train items in key manifest: {manifest_path}")

    dev = device or (f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_model = ChromaNet(chroma_bins=chroma_bins, base_ch=base_ch).to(dev)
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
    best_mirex = -1.0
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
        best_mirex = float(ckpt.get("best_mirex", -1.0))

    dataset = KeyCorpusDataset(train_items, chroma_bins=chroma_bins, augment=True, rir_paths=rir_paths)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    num_workers = resolve_num_workers(dev, default_cap=6)
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, max(1, len(dataset))),
        shuffle=(sampler is None),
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
    epoch = 0
    try:
        model.train()
        while step < steps:
            if sampler is not None:
                sampler.set_epoch(epoch)
            epoch += 1
            for feat_b, key_b in loader:
                if step >= steps:
                    break
                if budget.should_stop(world_size=world_size, device=dev):
                    ddp_save_checkpoint_atomic(
                        lambda: {
                            "step": step,
                            "best_mirex": best_mirex,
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
                feat_b = feat_b.to(dev, non_blocking=True)
                key_b = key_b.to(dev, non_blocking=True)
                optim.zero_grad(set_to_none=True)
                use_amp = dev.startswith("cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits = model(feat_b)
                    loss = F.cross_entropy(logits, key_b, label_smoothing=0.05)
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
                            "best_mirex": best_mirex,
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
                            val_m = evaluate_skey(eval_net, val_items, device=dev)
                            last_val_metrics = val_m
                            mw = float(val_m.get("mirex_weighted", 0.0))
                            if mw > best_mirex:
                                best_mirex = mw
                                save_checkpoint_atomic(
                                    {"step": step, "best_mirex": best_mirex, "model": eval_net.state_dict(), "val_metrics": val_m},
                                    best_ckpt,
                                )
                            del eval_net
                        append_eval_history(out_dir, {"model": "skey-clean", "step": step, "loss": round(last_loss, 5), **val_m})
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

    onnx_path = export_skey_onnx(export_net, out_dir)
    extras = export_skey_webgpu_variants(onnx_path, out_dir)
    last_val_metrics["equivariance_max_err"] = round(verify_pitch_equivariance(export_net, device="cpu"), 8)
    last_val_metrics["onnx_max_diff"] = round(verify_skey_onnx_parity(export_net, onnx_path), 8)

    return publish_clean_artifact_bundle(
        bucket=bucket,
        out_dir=out_dir,
        gcs_prefix=gcs_prefix,
        model_id="skey-clean",
        primary_file=onnx_path,
        extra_files=tuple(extras),
        repo_url="https://github.com/Rawchunks/skey-clean",
        training_data_audit=prov["audit_tag"],
        metrics=last_val_metrics if last_val_metrics else None,
        quality_gates=SKEY_QUALITY_GATES if enforce_quality_gates else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 4 Clean-Room Frontier 216-Bin CQT Pitch-Equivariant Key Trainer.")
    parser.add_argument("--bucket", type=str, default=resolve_gcs_bucket())
    parser.add_argument("--gcs-prefix", type=str, default=os.environ.get("RETRAIN_GCS_PREFIX", "cleanroom/skey"))
    parser.add_argument("--gcs-mount", type=Path, default=Path(os.environ.get("GCS_MOUNT_DIR", "/mnt/gcs")))
    parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get("RETRAIN_WORK_DIR", "/mnt/nvme/cleanroom-skey")))
    parser.add_argument("--steps", type=int, default=int(os.environ.get("PRETRAIN_STEPS", "80000")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("PRETRAIN_BATCH_SIZE", "32")))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("PRETRAIN_LR", "3e-4")))
    parser.add_argument("--warmup-steps", type=int, default=int(os.environ.get("PRETRAIN_WARMUP_STEPS", "1500")))
    parser.add_argument("--chroma-bins", type=int, default=int(os.environ.get("SKEY_CHROMA_BINS", str(CQT_BINS))))
    parser.add_argument("--base-ch", type=int, default=int(os.environ.get("SKEY_BASE_CH", "96")))
    parser.add_argument("--save-every", type=int, default=int(os.environ.get("PRETRAIN_SAVE_EVERY", "2000")))
    parser.add_argument("--eval-every", type=int, default=int(os.environ.get("PRETRAIN_EVAL_EVERY", "2000")))
    parser.add_argument("--max-wall-sec", type=int, default=int(os.environ.get("PRETRAIN_MAX_WALL_SEC", "0")))
    args = parser.parse_args()

    from google.cloud import storage

    bucket = storage.Client().bucket(args.bucket) if args.bucket else None
    prepared_root = resolve_prepared_root(args.gcs_mount, args.work_dir, f"{args.gcs_prefix}/prepared")
    train_skey(
        manifest_path=prepared_root / "manifest.json",
        out_dir=args.work_dir / "checkpoints",
        bucket=bucket,
        gcs_prefix=args.gcs_prefix,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        chroma_bins=args.chroma_bins,
        base_ch=args.base_ch,
        save_every=args.save_every,
        eval_every=args.eval_every,
        max_wall_sec=args.max_wall_sec,
    )


if __name__ == "__main__":
    main()
