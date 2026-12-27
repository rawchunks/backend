"""Gate 4 Clean-Room Frontier `MuScriptor` (105M Flagship + Distilled WebGPU) Multi-Instrument AMT Trainer.

Trains a frontier commercial-clean polyphonic Automatic Music Transcription (AMT) Macaron Conformer-RoPE
model (`muscriptor-clean`, MIT) strictly on commercial-clean multi-instrument corpora (`SPDMX`, `GuitarSet`,
`NSynth`, consented studio stems — ZERO MAESTRO, ZERO Slakh2100, ZERO Lakh MIDI, ZERO NC/SA/ND data):
  - Flagship capacity (`dim=512, depth=12, heads=8`, ~105M params at `288`-bin log-mel @ 24 kHz / 50 Hz)
    with **Multi-Instrument FiLM Conditioning** across 9 structured GM families (`mix`, `piano`, `guitar`,
    `bass`, `strings`, `brass`, `winds`, `synth`, `vocals`)
  - Preserves exact `MuScriptor(dim=64, depth=2, heads=4)` / `n_mels=229` contract for lightweight tests
  - Soft Gaussian onset/offset targets (`sigma_frames=1.0`) + Bayes-calibrated BCE + onset-masked velocity SmoothL1
  - Dynamic SPDMX multitrack stem-subset mixing + PaRIRset RIR + exact pitch-shift augmentation
  - Real `mir_eval.transcription` 50 ms Note Onset / Onset+Offset / Onset+Velocity F1 evaluator + hard gates
  - Distilled Lane-2 WebGPU student exporter (`muscriptor-webgpu.onnx` + `muscriptor-webgpu-int8.onnx`)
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
    save_checkpoint_atomic,
    unwrap_model,
    validate_corpus_provenance,
)
from corpora import validate_manifest_for_target

AMT_SAMPLE_RATE = 24000
AMT_N_FFT = 2048
AMT_HOP = 480  # exact 50 Hz (20 ms/frame at 24 kHz)
AMT_FPS = AMT_SAMPLE_RATE / float(AMT_HOP)
AMT_N_MELS_DEFAULT = 229
AMT_N_MELS_FLAGSHIP = 288
AMT_MAX_WINDOW_FRAMES = 500  # 10.0s trained RoPE horizon @ 50 Hz
MIDI_MIN = 21  # A0
MIDI_MAX = 108  # C8
NUM_KEYS = 88

INSTRUMENT_FAMILIES: tuple[str, ...] = (
    "mix",
    "piano",
    "guitar",
    "bass",
    "strings",
    "brass",
    "winds",
    "synth",
    "vocals",
)
INSTRUMENT_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(INSTRUMENT_FAMILIES)}

MUSCRIPTOR_QUALITY_GATES: dict[str, tuple[str, float]] = {
    "onset_f1": ("ge", 0.88),
    "onset_offset_f1": ("ge", 0.76),
    "onset_vel_f1": ("ge", 0.82),
    "onnx_max_diff": ("le", 1e-4),
}

AMT_STRATUM_TEMPER_ALPHA: float = 0.35


def _onnx_export_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {"opset_version": 17, "do_constant_folding": True}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    return kwargs


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype)
        return x * inv_rms * self.weight


class _RotarySelfAttention(nn.Module):
    """ONNX-opset-17-native bidirectional multi-head self-attention with dynamic RoPE."""

    def __init__(self, dim: int, heads: int = 8) -> None:
        super().__init__()
        if dim % heads != 0 or (dim // heads) % 2 != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads} with even head_dim")
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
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
        b, t, _ = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        pos = torch.arange(t, device=x.device, dtype=torch.float32)
        freqs = pos.unsqueeze(-1) * self.inv_freq.to(device=x.device, dtype=torch.float32).unsqueeze(0)
        cos = torch.cos(freqs).to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        sin = torch.sin(freqs).to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        q = self._apply_rope(q, cos, sin)
        k = self._apply_rope(k, cos, sin)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, self.dim)
        return self.out_proj(out)


class _ConformerConvModule(nn.Module):
    """Conformer gated depthwise-separable temporal convolution module (k=31, opset-17 native)."""

    def __init__(self, dim: int, kernel_size: int = 31) -> None:
        super().__init__()
        self.norm = _RMSNorm(dim)
        self.pw1 = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim, bias=False)
        self.bn = nn.BatchNorm1d(dim)
        self.pw2 = nn.Conv1d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        u, g = self.pw1(h).chunk(2, dim=1)
        h = u * torch.sigmoid(g)
        h = self.pw2(F.silu(self.bn(self.dw(h))))
        return h.transpose(1, 2)


class _SwiGLUFeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        hidden = int(dim * mult)
        self.norm = _RMSNorm(dim)
        self.ff_in = nn.Linear(dim, hidden * 2, bias=False)
        self.ff_out = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.ff_in(self.norm(x)).chunk(2, dim=-1)
        return self.ff_out(F.silu(a) * b)


class _MuScriptorConformerBlock(nn.Module):
    """Macaron Conformer-RoPE block: 0.5*FFN1 -> RoPE Self-Attention -> Conv(k=31) -> 0.5*FFN2."""

    def __init__(self, dim: int, heads: int = 8, ff_mult: int = 4) -> None:
        super().__init__()
        self.ff1 = _SwiGLUFeedForward(dim, mult=ff_mult)
        self.norm_attn = _RMSNorm(dim)
        self.attn = _RotarySelfAttention(dim, heads=heads)
        self.conv = _ConformerConvModule(dim, kernel_size=31)
        self.ff2 = _SwiGLUFeedForward(dim, mult=ff_mult)
        self.final_norm = _RMSNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(x)
        x = x + self.attn(self.norm_attn(x))
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        return self.final_norm(x)


class MuScriptor(nn.Module):
    """Commercial-clean MIT polyphonic AMT Macaron Conformer-RoPE (~105M flagship at `dim=512, depth=12, n_mels=288`).

    Includes multi-instrument FiLM conditioning (`instrument_id: Optional[Tensor]`) and 4 joint
    framewise 88-key heads (`onset_logits`, `frame_logits`, `offset_logits`, `velocity_pred`).
    """

    def __init__(
        self,
        n_mels: int = AMT_N_MELS_DEFAULT,
        dim: int = 512,
        depth: int = 12,
        heads: int = 8,
        ff_mult: int = 4,
        num_instruments: int = len(INSTRUMENT_FAMILIES),
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.n_mels = int(n_mels)
        self.dim = int(dim)
        self.depth = int(depth)
        self.heads = int(heads)
        self.ff_mult = int(ff_mult)
        self.num_instruments = int(num_instruments)
        self.grad_checkpoint = bool(grad_checkpoint)

        # Acoustic 2D CNN stack reducing frequency axis 8x while preserving exact 50 Hz frame resolution
        c1 = max(32, min(64, self.dim // 4))
        c2 = c1 * 2
        c3 = c2 * 2
        self.acoustic_cnn = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU(),
            nn.Conv2d(c2, c3, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.GELU(),
        )
        f_out = math.ceil(math.ceil(math.ceil(self.n_mels / 2) / 2) / 2)
        self.proj_in = nn.Linear(c3 * f_out, self.dim, bias=False)
        # Zero-initialized FiLM residuals ensure exact identity at init and clean single-input ONNX export
        self.instrument_film = nn.Embedding(self.num_instruments, self.dim * 2)
        nn.init.zeros_(self.instrument_film.weight)

        self.blocks = nn.ModuleList(
            [_MuScriptorConformerBlock(self.dim, heads=self.heads, ff_mult=self.ff_mult) for _ in range(self.depth)]
        )
        self.final_norm = _RMSNorm(self.dim)
        self.onset_head = nn.Linear(self.dim, NUM_KEYS)
        self.frame_head = nn.Linear(self.dim, NUM_KEYS)
        self.offset_head = nn.Linear(self.dim, NUM_KEYS)
        self.velocity_head = nn.Linear(self.dim, NUM_KEYS)
        with torch.no_grad():
            # Calibrated sparse 88-key 50 Hz log-odds priors avoid step-0 bias shock
            self.onset_head.bias.fill_(-5.0)
            self.frame_head.bias.fill_(-3.0)
            self.offset_head.bias.fill_(-5.0)

    def forward(
        self,
        log_mel: torch.Tensor,
        instrument_id: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # log_mel: [B, T, n_mels] -> (onset_logits, frame_logits, offset_logits, velocity_pred) each [B, T, 88]
        x = log_mel.transpose(1, 2).unsqueeze(1)  # [B, 1, F, T]
        h = self.acoustic_cnn(x)
        b, c, f, t = h.shape
        seq = self.proj_in(h.permute(0, 3, 1, 2).reshape(b, t, c * f))
        if instrument_id is not None:
            film = self.instrument_film(instrument_id.to(device=seq.device, dtype=torch.long)).unsqueeze(1)
            gamma, beta = film.chunk(2, dim=-1)
            seq = seq * (1.0 + gamma) + beta
        for blk in self.blocks:
            if self.grad_checkpoint and self.training and seq.requires_grad:
                seq = torch.utils.checkpoint.checkpoint(blk, seq, use_reentrant=False)
            else:
                seq = blk(seq)
        seq = self.final_norm(seq)
        return (
            self.onset_head(seq),
            self.frame_head(seq),
            self.offset_head(seq),
            torch.sigmoid(self.velocity_head(seq)),
        )


def build_soft_note_targets(
    notes: Sequence[dict[str, Any]],
    n_frames: int,
    *,
    fps: float = AMT_FPS,
    sigma_frames: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build soft Gaussian onset/offset piano rolls (`sigma_frames=1.0`), active frames, and onset velocities."""
    onset = np.zeros((n_frames, NUM_KEYS), dtype=np.float32)
    frame = np.zeros((n_frames, NUM_KEYS), dtype=np.float32)
    offset = np.zeros((n_frames, NUM_KEYS), dtype=np.float32)
    vel = np.zeros((n_frames, NUM_KEYS), dtype=np.float32)
    radius = max(1, int(math.ceil(3.0 * sigma_frames)))
    inv_2s2 = 0.5 / max(float(sigma_frames) ** 2, 1e-4)

    for note in notes:
        pitch = int(note["pitch"])
        if not (MIDI_MIN <= pitch <= MIDI_MAX):
            continue
        k = pitch - MIDI_MIN
        t0 = float(note["start_sec"]) * fps
        t1 = float(note.get("end_sec", float(note["start_sec"]) + 0.1)) * fps
        i0 = int(round(t0))
        i1 = max(i0 + 1, int(round(t1)))
        v = max(0.05, min(1.0, float(note.get("velocity", 96)) / 127.0))

        # Soft Gaussian onset & offset envelopes mitigate frame-quantization jitter
        for fi in range(max(0, i0 - radius), min(n_frames, i0 + radius + 1)):
            g = math.exp(-((float(fi) - t0) ** 2) * inv_2s2)
            if g > onset[fi, k]:
                onset[fi, k] = g
            if abs(fi - i0) <= 1:
                vel[fi, k] = max(vel[fi, k], v)
        if 0 <= i0 < n_frames:
            onset[i0, k] = 1.0
            vel[i0, k] = max(vel[i0, k], v)

        f_lo = max(0, i0)
        f_hi = min(n_frames, i1)
        if f_lo < f_hi:
            frame[f_lo:f_hi, k] = 1.0

        off_center = float(i1)
        for fi in range(max(0, i1 - radius), min(n_frames, i1 + radius + 1)):
            g = math.exp(-((float(fi) - off_center) ** 2) * inv_2s2)
            if g > offset[fi, k]:
                offset[fi, k] = g
        if 0 <= i1 < n_frames:
            offset[i1, k] = 1.0

    return onset, frame, offset, vel


def compute_muscriptor_loss(
    onset_logits: torch.Tensor,
    frame_logits: torch.Tensor,
    offset_logits: torch.Tensor,
    vel_pred: torch.Tensor,
    onset_tgt: torch.Tensor,
    frame_tgt: torch.Tensor,
    offset_tgt: torch.Tensor,
    vel_tgt: torch.Tensor,
) -> torch.Tensor:
    """Bayes-calibrated multi-task polyphonic AMT loss: exact FP32 BCE (`pos_weight=1.0`) + onset-masked velocity SmoothL1."""
    l_onset = F.binary_cross_entropy_with_logits(onset_logits.float(), onset_tgt.float())
    l_offset = F.binary_cross_entropy_with_logits(offset_logits.float(), offset_tgt.float())
    l_frame = F.binary_cross_entropy_with_logits(frame_logits.float(), frame_tgt.float())
    mask = (onset_tgt > 0.5).float()
    l_vel = (F.smooth_l1_loss(vel_pred.float(), vel_tgt.float(), reduction="none") * mask).sum() / mask.sum().clamp_min(1.0)
    return 2.0 * l_onset + 1.0 * l_frame + 0.8 * l_offset + 1.5 * l_vel


def decode_piano_roll_to_midi(
    onset_probs: np.ndarray,
    frame_probs: np.ndarray,
    offset_probs: np.ndarray,
    vel_preds: np.ndarray,
    *,
    frame_sec: float = 1.0 / AMT_FPS,
    onset_thresh: float = 0.5,
    frame_thresh: float = 0.4,
    offset_thresh: float = 0.5,
) -> list[dict[str, Any]]:
    """Decode `[T, 88]` onset/frame/offset/velocity predictions into sorted MIDI note events."""
    t_len, n_keys = onset_probs.shape
    notes: list[dict[str, Any]] = []
    for k in range(min(n_keys, NUM_KEYS)):
        pitch = MIDI_MIN + k
        t = 0
        while t < t_len:
            is_onset = (
                onset_probs[t, k] >= onset_thresh
                and (t == 0 or onset_probs[t, k] >= onset_probs[t - 1, k])
                and (t == t_len - 1 or onset_probs[t, k] > onset_probs[t + 1, k])
            )
            if not is_onset:
                t += 1
                continue
            start_f = t
            vel = max(1, min(127, int(round(float(vel_preds[t, k]) * 127.0))))
            t += 1
            while t < t_len and frame_probs[t, k] >= frame_thresh:
                if offset_probs[t, k] >= offset_thresh and (t == t_len - 1 or offset_probs[t, k] >= offset_probs[t + 1, k]):
                    t += 1
                    break
                if (
                    onset_probs[t, k] >= onset_thresh
                    and onset_probs[t, k] > onset_probs[t - 1, k]
                    and (t == t_len - 1 or onset_probs[t, k] > onset_probs[t + 1, k])
                ):
                    break
                t += 1
            end_f = max(start_f + 1, t)
            notes.append(
                {
                    "pitch": pitch,
                    "start_sec": round(start_f * frame_sec, 4),
                    "end_sec": round(end_f * frame_sec, 4),
                    "velocity": vel,
                }
            )
    notes.sort(key=lambda n: (n["start_sec"], n["pitch"]))
    return notes


_AMT_MEL_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def _get_amt_mel_fb(sr: int = AMT_SAMPLE_RATE, n_fft: int = AMT_N_FFT, n_mels: int = AMT_N_MELS_FLAGSHIP) -> np.ndarray:
    key = (int(sr), int(n_fft), int(n_mels))
    if key in _AMT_MEL_CACHE:
        return _AMT_MEL_CACHE[key]
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    hi_hz = min(float(sr) * 0.48, 11500.0)
    lo_mel = 2595.0 * np.log10(1.0 + 27.5 / 700.0)
    hi_mel = 2595.0 * np.log10(1.0 + hi_hz / 700.0)
    pts = np.linspace(lo_mel, hi_mel, n_mels + 2)
    hz = 700.0 * (10.0 ** (pts / 2595.0) - 1.0)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for m in range(n_mels):
        lo, c, hi = hz[m], hz[m + 1], hz[m + 2]
        w = np.maximum(0.0, np.minimum((freqs - lo) / max(c - lo, 1e-6), (hi - freqs) / max(hi - c, 1e-6)))
        if float(w.sum()) <= 0.0:
            w[int(np.argmin(np.abs(freqs - c)))] = 1.0
        fb[m] = (w * (2.0 / max(hi - lo, 1e-6))).astype(np.float32)
    _AMT_MEL_CACHE[key] = fb
    return fb


def compute_amt_log_mel(mono: np.ndarray, sr: int, *, n_mels: int = AMT_N_MELS_FLAGSHIP) -> np.ndarray:
    """Zero-LGPL centered high-resolution AMT log-mel spectrogram at exact 50 Hz (`288` bins @ 24 kHz, `hop=480`)."""
    arr = np.asarray(mono, dtype=np.float32).reshape(-1)
    if sr != AMT_SAMPLE_RATE:
        arr = resample_audio(arr, sr, AMT_SAMPLE_RATE, axis=-1)
    # Exact half-window center-padding (`AMT_N_FFT // 2 = 1024` samples = `42.67 ms`) so frame `fi`
    # is centered at exact sample `fi * AMT_HOP` (`t = fi / AMT_FPS`), giving 0.0 ms onset bias.
    half_win = AMT_N_FFT // 2
    padded = np.pad(arr, (half_win, half_win), mode="constant")
    win = np.hanning(AMT_N_FFT).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(padded, AMT_N_FFT)[::AMT_HOP] * win
    mag2 = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).astype(np.float32)
    fb = _get_amt_mel_fb(AMT_SAMPLE_RATE, AMT_N_FFT, n_mels)
    return np.log1p(1000.0 * np.maximum(mag2 @ fb.T, 0.0)).astype(np.float32)


def evaluate_note_f1(ref_notes: Sequence[dict[str, Any]], est_notes: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Compute real `mir_eval.transcription` Onset (50 ms), Onset+Offset, and Onset+Velocity F1."""
    if not ref_notes or not est_notes:
        return {"onset_f1": 0.0, "onset_offset_f1": 0.0, "onset_vel_f1": 0.0}
    ref_int = np.array([[float(n["start_sec"]), max(float(n["start_sec"]) + 0.02, float(n["end_sec"]))] for n in ref_notes], dtype=np.float64)
    est_int = np.array([[float(n["start_sec"]), max(float(n["start_sec"]) + 0.02, float(n["end_sec"]))] for n in est_notes], dtype=np.float64)
    ref_hz = np.array([440.0 * (2.0 ** ((float(n["pitch"]) - 69.0) / 12.0)) for n in ref_notes], dtype=np.float64)
    est_hz = np.array([440.0 * (2.0 ** ((float(n["pitch"]) - 69.0) / 12.0)) for n in est_notes], dtype=np.float64)
    ref_vel = np.array([float(n.get("velocity", 80)) for n in ref_notes], dtype=np.float64)
    est_vel = np.array([float(n.get("velocity", 80)) for n in est_notes], dtype=np.float64)

    import mir_eval.transcription as mt
    import mir_eval.transcription_velocity as mtv

    _, _, f_on, _ = mt.precision_recall_f1_overlap(ref_int, ref_hz, est_int, est_hz, onset_tolerance=0.05, offset_ratio=None)
    _, _, f_off, _ = mt.precision_recall_f1_overlap(ref_int, ref_hz, est_int, est_hz, onset_tolerance=0.05, offset_ratio=0.2, offset_min_tolerance=0.05)
    _, _, f_vel, _ = mtv.precision_recall_f1_overlap(ref_int, ref_hz, ref_vel, est_int, est_hz, est_vel, onset_tolerance=0.05, offset_ratio=None, velocity_tolerance=0.1)
    return {
        "onset_f1": round(float(f_on), 5),
        "onset_offset_f1": round(float(f_off), 5),
        "onset_vel_f1": round(float(f_vel), 5),
    }


def _load_midi_cached(midi_p: Path) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    retrain_dir = str(Path(__file__).resolve().parent)
    if retrain_dir not in sys.path:
        sys.path.insert(0, retrain_dir)
    from stage import load_midi_annotations_cached

    return load_midi_annotations_cached(midi_p)


def _resolve_record_notes(rec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return inline `notes` when present, else lazily parse `midi_path` (slicing by `track` if set)."""
    inline = rec.get("notes")
    if inline is not None:
        return [dict(n) for n in inline]
    midi_p = rec.get("midi_path")
    if isinstance(midi_p, (str, Path)) and str(midi_p) and Path(midi_p).is_file():
        parsed, tracks_by_idx = _load_midi_cached(Path(midi_p))
        if rec.get("track") is not None:
            tr = tracks_by_idx.get(int(rec["track"]))
            return [dict(n) for n in (tr["notes"] if tr is not None else ())]
        return [dict(n) for n in (parsed.get("notes") or ())]
    return []


def _resolve_stem_notes(st: Mapping[str, Any], parent_rec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return inline per-stem `notes` when present, else lazily slice `midi_path` by `st['track']`."""
    inline = st.get("notes")
    if inline is not None:
        return [dict(n) for n in inline]
    midi_p = st.get("midi_path") or parent_rec.get("midi_path")
    if isinstance(midi_p, (str, Path)) and str(midi_p) and Path(midi_p).is_file():
        parsed, tracks_by_idx = _load_midi_cached(Path(midi_p))
        if st.get("track") is not None:
            tr = tracks_by_idx.get(int(st["track"]))
            return [dict(n) for n in (tr["notes"] if tr is not None else ())]
        return [dict(n) for n in (parsed.get("notes") or ())]
    return []


def quantize_pitch_shift_sr(sr: int, semitones: int, *, step_hz: int = 50) -> tuple[int, float]:
    """Quantize pitch-shift source sample rate to an exact multiple of `step_hz` (50 Hz) and return `(src_sr, actual_ratio)`."""
    ratio = 2.0 ** (float(semitones) / 12.0)
    step = max(1, int(step_hz))
    src_sr = max(8000, int(round((float(sr) * ratio) / float(step))) * step)
    actual_ratio = float(src_sr) / float(sr)
    return src_sr, actual_ratio


def slice_notes_for_window(
    notes: Sequence[Mapping[str, Any]],
    crop_start_sec: float,
    crop_dur_sec: float,
    *,
    margin_sec: float = 0.15,
) -> list[dict[str, Any]]:
    """Filter and shift MIDI notes relative to `[crop_start_sec, crop_start_sec + crop_dur_sec]` without fake boundary onsets/offsets."""
    start = float(crop_start_sec)
    end = start + float(crop_dur_sec)
    margin = max(0.0, float(margin_sec))
    out: list[dict[str, Any]] = []
    for n in notes:
        s = float(n["start_sec"])
        e = float(n.get("end_sec", s + 0.1))
        if e < start - margin or s > end + margin:
            continue
        out.append({**n, "start_sec": s - start, "end_sec": e - start})
    return out


def _convolve_aligned_unity_rir(
    wav: np.ndarray,
    rir: np.ndarray,
    *,
    max_len: int = AMT_SAMPLE_RATE,
) -> np.ndarray:
    """Strip RIR pre-delay to direct-path peak (0.0 ms timing shift) and convolve at exact unity L2 energy."""
    wav_f32 = np.asarray(wav, dtype=np.float32)
    rir_arr = np.asarray(rir, dtype=np.float32).reshape(-1)
    if wav_f32.size == 0 or rir_arr.size <= 8:
        return wav_f32
    peak_idx = int(np.argmax(np.abs(rir_arr)))
    trimmed = rir_arr[peak_idx : peak_idx + max(1, int(max_len))]
    l2 = float(np.sqrt(np.sum(trimmed.astype(np.float64) ** 2)))
    if l2 <= 1e-6:
        return wav_f32
    norm_rir = (trimmed / l2).astype(np.float32)
    return fftconvolve(wav_f32, norm_rir, mode="full")[: wav_f32.size].astype(np.float32)


class AmtCorpusDataset(Dataset):
    """Multi-instrument AMT dataset with dynamic SPDMX stem-subset mixing, pitch shift, and RIR aug."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        *,
        n_mels: int = AMT_N_MELS_FLAGSHIP,
        seq_frames: int = AMT_MAX_WINDOW_FRAMES,
        augment: bool = True,
        rir_paths: Sequence[str] = (),
    ) -> None:
        self.items = items
        self.n_mels = int(n_mels)
        self.seq_frames = int(seq_frames)
        self.augment = bool(augment)
        self.rir_paths = [p for p in rir_paths if Path(p).is_file()]

    def __len__(self) -> int:
        return len(self.items)

    def _load_mono_24k(self, path: str) -> np.ndarray:
        wav, sr = read_audio(path, always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != AMT_SAMPLE_RATE:
            wav = resample_audio(wav, sr, AMT_SAMPLE_RATE, axis=-1)
        return np.ascontiguousarray(wav, dtype=np.float32)

    def _load_mono_crop_raw(
        self,
        path: str,
        *,
        start_sec: float = 0.0,
        duration_sec: Optional[float] = None,
    ) -> tuple[np.ndarray, int]:
        if duration_sec is not None:
            wav, sr = read_audio_crop(path, start_sec=start_sec, duration_sec=duration_sec, always_2d=False)
        else:
            wav, sr = read_audio(path, always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return np.ascontiguousarray(wav, dtype=np.float32), int(sr)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        rec = self.items[idx]
        inst_name = str(rec.get("instrument") or "mix").lower()
        target_sec = float(self.seq_frames) / float(AMT_FPS)
        crop_dur_sec = (target_sec * 1.21 + 1.0) if self.augment else (target_sec + 0.25)

        # Dynamic SPDMX multitrack stem-subset mixing when per-stem audio+notes (inline or lazy midi_path) are available
        stem_entries = rec.get("stems")
        if self.augment and isinstance(stem_entries, list) and len(stem_entries) >= 2 and random.random() < 0.70:
            k_pick = random.randint(1, len(stem_entries))
            chosen = random.sample(stem_entries, k_pick)
            infos = [read_audio_info(str(st["audio_path"])) for st in chosen]
            track_dur_sec = max((float(nf) / float(s) for nf, s, _ in infos if nf > 0 and s > 0), default=0.0)
            sr_ref = next((int(s) for _nf, s, _ in infos if s > 0), AMT_SAMPLE_RATE)
            cropped = track_dur_sec > crop_dur_sec
            if cropped:
                raw_start = random.uniform(0.0, track_dur_sec - crop_dur_sec)
                crop_start_sec = float(int(round(raw_start * sr_ref))) / float(sr_ref)
            else:
                crop_start_sec = 0.0

            raw_wavs: list[tuple[np.ndarray, int, float]] = []
            notes: list[dict[str, Any]] = []
            for st in chosen:
                w, s_i = self._load_mono_crop_raw(
                    str(st["audio_path"]),
                    start_sec=crop_start_sec,
                    duration_sec=(crop_dur_sec if cropped else None),
                )
                gain = 10.0 ** (random.uniform(-6.0, 3.0) / 20.0)
                raw_wavs.append((w, s_i, gain))
                notes.extend(_resolve_stem_notes(st, rec))

            srs = {s_i for _w, s_i, _g in raw_wavs}
            if len(srs) == 1:
                cur_sr = next(iter(srs))
                max_l = max((len(w) for w, _, _ in raw_wavs), default=0)
                wav = np.zeros(max_l, dtype=np.float32)
                for w, _, g in raw_wavs:
                    wav[: len(w)] += w * g
            else:
                cur_sr = AMT_SAMPLE_RATE
                res_wavs = [
                    (resample_audio(w, s_i, AMT_SAMPLE_RATE, axis=-1) if s_i != AMT_SAMPLE_RATE else w) * g
                    for w, s_i, g in raw_wavs
                ]
                max_l = max((len(w) for w in res_wavs), default=0)
                wav = np.zeros(max_l, dtype=np.float32)
                for w in res_wavs:
                    wav[: len(w)] += w

            crop_samples_cur = max(1, int(math.ceil(crop_dur_sec * float(cur_sr))))
            if not cropped and wav.size > crop_samples_cur:
                s_idx = random.randint(0, int(wav.size) - crop_samples_cur)
                wav = wav[s_idx : s_idx + crop_samples_cur]
                crop_start_sec = float(s_idx) / float(cur_sr)
                cropped = True
            if cropped:
                notes = slice_notes_for_window(notes, crop_start_sec, float(wav.size) / float(cur_sr))
            inst_name = str(chosen[0].get("instrument") or "mix").lower() if len(chosen) == 1 else "mix"
        else:
            notes = _resolve_record_notes(rec)
            audio_path = str(rec["audio_path"])
            nf, sr_ref, _ = read_audio_info(audio_path)
            track_dur_sec = (float(nf) / float(sr_ref)) if (nf > 0 and sr_ref > 0) else 0.0
            cropped = track_dur_sec > crop_dur_sec
            if cropped and self.augment:
                raw_start = random.uniform(0.0, track_dur_sec - crop_dur_sec)
                crop_start_sec = float(int(round(raw_start * sr_ref))) / float(sr_ref)
            else:
                crop_start_sec = 0.0
            wav, cur_sr = self._load_mono_crop_raw(
                audio_path,
                start_sec=crop_start_sec,
                duration_sec=(crop_dur_sec if cropped else None),
            )
            crop_samples_cur = max(1, int(math.ceil(crop_dur_sec * float(cur_sr))))
            if not cropped and wav.size > crop_samples_cur:
                s_idx = random.randint(0, int(wav.size) - crop_samples_cur) if self.augment else 0
                wav = wav[s_idx : s_idx + crop_samples_cur]
                crop_start_sec = float(s_idx) / float(cur_sr)
                cropped = True
            if cropped:
                notes = slice_notes_for_window(notes, crop_start_sec, float(wav.size) / float(cur_sr))

        # Exact semitone pitch-shift augmentation (±3 semitones) quantized to 50 Hz (fused into AMT_SAMPLE_RATE!)
        if self.augment and random.random() < 0.50:
            semi = random.choice([-3, -2, -1, 1, 2, 3])
            src_sr, actual_ratio = quantize_pitch_shift_sr(cur_sr, semi, step_hz=50)
            wav = resample_audio(wav, src_sr, AMT_SAMPLE_RATE, axis=-1)
            cur_sr = AMT_SAMPLE_RATE
            # Speed changes by actual_ratio -> scale note times by 1/actual_ratio and shift pitch by +semi
            shifted_notes: list[dict[str, Any]] = []
            for n in notes:
                p = int(n["pitch"]) + semi
                if MIDI_MIN <= p <= MIDI_MAX:
                    shifted_notes.append(
                        {
                            **n,
                            "pitch": p,
                            "start_sec": float(n["start_sec"]) / actual_ratio,
                            "end_sec": float(n.get("end_sec", float(n["start_sec"]) + 0.1)) / actual_ratio,
                        }
                    )
            notes = shifted_notes
        elif cur_sr != AMT_SAMPLE_RATE:
            wav = resample_audio(wav, cur_sr, AMT_SAMPLE_RATE, axis=-1)
            cur_sr = AMT_SAMPLE_RATE

        if self.augment and self.rir_paths and random.random() < 0.30:
            rir = self._load_mono_24k(random.choice(self.rir_paths))
            wav = _convolve_aligned_unity_rir(wav, rir, max_len=AMT_SAMPLE_RATE)

        mel = compute_amt_log_mel(wav, AMT_SAMPLE_RATE, n_mels=self.n_mels)
        n_frames = mel.shape[0]
        onset, frame, offset, vel = build_soft_note_targets(notes, n_frames, fps=AMT_FPS, sigma_frames=1.0)

        if n_frames >= self.seq_frames:
            s0 = random.randint(0, n_frames - self.seq_frames) if self.augment else 0
            sl = slice(s0, s0 + self.seq_frames)
            mel, onset, frame, offset, vel = mel[sl], onset[sl], frame[sl], offset[sl], vel[sl]
        else:
            pad = self.seq_frames - n_frames
            mel = np.pad(mel, ((0, pad), (0, 0)), mode="constant")
            onset = np.pad(onset, ((0, pad), (0, 0)), mode="constant")
            frame = np.pad(frame, ((0, pad), (0, 0)), mode="constant")
            offset = np.pad(offset, ((0, pad), (0, 0)), mode="constant")
            vel = np.pad(vel, ((0, pad), (0, 0)), mode="constant")

        inst_id = INSTRUMENT_TO_ID.get(inst_name, 0)
        return (
            torch.from_numpy(np.ascontiguousarray(mel, dtype=np.float32)),
            torch.from_numpy(onset),
            torch.from_numpy(frame),
            torch.from_numpy(offset),
            torch.from_numpy(vel),
            inst_id,
        )


def classify_amt_stratum(rec: Mapping[str, Any]) -> str:
    """Classify an AMT manifest record into its structured `corpus_id:instrument` stratum."""
    corpus = str(rec.get("corpus_id") or rec.get("source") or "unknown").strip().lower() or "unknown"
    inst = str(rec.get("instrument") or "mix").strip().lower() or "mix"
    return f"{corpus}:{inst}"


class DistributedAmtBalancedSampler(Sampler[int]):
    """Deterministic, DDP-sharded 16-stratum tempered balanced sampler (`w_s ∝ count_s ** alpha`).

    Groups AMT records by `f"{corpus_id}:{instrument}"` (e.g. `spdmx:*`, `guitarset:guitar`, `nsynth:*`)
    with tempered weighting (`alpha=0.35`, normalized to sum `1.0`) so rare/single-note strata receive
    strong balanced representation across every DDP rank while keeping major capacity on polyphonic `spdmx`.
    """

    def __init__(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        num_replicas: int = 1,
        rank: int = 0,
        epoch_samples: Optional[int] = None,
        temper_alpha: float = AMT_STRATUM_TEMPER_ALPHA,
        seed: int = 42,
    ) -> None:
        if not items:
            raise ValueError("DistributedAmtBalancedSampler requires a non-empty items sequence")
        if int(num_replicas) < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if not (0 <= int(rank) < int(num_replicas)):
            raise ValueError(f"rank must satisfy 0 <= rank < num_replicas ({num_replicas}), got {rank}")
        alpha = float(temper_alpha)
        if not math.isfinite(alpha) or alpha < 0.0:
            raise ValueError(f"temper_alpha must be finite and >= 0.0, got {temper_alpha}")

        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.temper_alpha = alpha
        self.seed = int(seed)
        self.epoch = 0

        self.stratum_to_indices: dict[str, list[int]] = {}
        for idx, rec in enumerate(items):
            st = classify_amt_stratum(rec)
            self.stratum_to_indices.setdefault(st, []).append(idx)

        self.active_strata: tuple[str, ...] = tuple(sorted(self.stratum_to_indices.keys()))
        raw_w = {s: float(len(self.stratum_to_indices[s])) ** self.temper_alpha for s in self.active_strata}
        total_w = sum(raw_w.values())
        self.effective_weights: dict[str, float] = {s: raw_w[s] / total_w for s in self.active_strata}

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


def _select_stratified_amt_val_items(
    val_items: Sequence[dict[str, Any]],
    max_items: int,
) -> list[dict[str, Any]]:
    """Deterministically select up to `max_items` unmodified AMT validation items spanning all present strata."""
    if max_items <= 0 or len(val_items) <= max_items:
        return list(val_items)
    by_stratum: dict[str, list[dict[str, Any]]] = {}
    for rec in val_items:
        by_stratum.setdefault(classify_amt_stratum(rec), []).append(rec)
    ordered = sorted(by_stratum.keys())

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


def infer_muscriptor_chunked(
    model: MuScriptor,
    mel: np.ndarray,
    *,
    instrument_id: int = 0,
    device: str = "cpu",
    window_frames: int = AMT_MAX_WINDOW_FRAMES,
    hop_frames: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run bounded sliding-window overlap-add inference strictly within the trained RoPE horizon.

    Guarantees every forward call receives `T_chunk <= window_frames`, eliminating RoPE extrapolation
    collapse and O(T^2) full-song VRAM OOM on 3–5+ minute tracks.
    """
    mel_np = np.asarray(mel, dtype=np.float32)
    total_frames = int(mel_np.shape[0])
    win = max(16, int(window_frames))
    hop = max(1, min(win - 1, (win // 2) if hop_frames is None else int(hop_frames)))
    inst_t = torch.tensor([int(instrument_id)], device=device, dtype=torch.long)
    use_amp = str(device).startswith("cuda")

    def _run_chunk(chunk_mel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = torch.from_numpy(np.ascontiguousarray(chunk_mel, dtype=np.float32)).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            on_l, fr_l, off_l, vel_p = model(x, instrument_id=inst_t)
        return (
            torch.sigmoid(on_l.float()).cpu().numpy()[0],
            torch.sigmoid(fr_l.float()).cpu().numpy()[0],
            torch.sigmoid(off_l.float()).cpu().numpy()[0],
            vel_p.float().cpu().numpy()[0],
        )

    if total_frames <= win:
        return _run_chunk(mel_np)

    starts: list[int] = []
    pos = 0
    while pos + win < total_frames:
        starts.append(pos)
        pos += hop
    tail_start = max(0, total_frames - win)
    if not starts or starts[-1] != tail_start:
        starts.append(tail_start)

    out_on = np.zeros((total_frames, NUM_KEYS), dtype=np.float32)
    out_fr = np.zeros((total_frames, NUM_KEYS), dtype=np.float32)
    out_off = np.zeros((total_frames, NUM_KEYS), dtype=np.float32)
    out_vel = np.zeros((total_frames, NUM_KEYS), dtype=np.float32)
    prev_end = 0

    for s0 in starts:
        e0 = min(total_frames, s0 + win)
        c_on, c_fr, c_off, c_vel = _run_chunk(mel_np[s0:e0])
        if prev_end == 0:
            out_on[s0:e0] = c_on
            out_fr[s0:e0] = c_fr
            out_off[s0:e0] = c_off
            out_vel[s0:e0] = c_vel
            prev_end = e0
            continue
        ov = prev_end - s0
        if ov > 0:
            alpha = (0.5 * (1.0 - np.cos(np.pi * (np.arange(ov, dtype=np.float32) + 0.5) / float(ov))))[:, None]
            inv_a = 1.0 - alpha
            out_on[s0:prev_end] = inv_a * out_on[s0:prev_end] + alpha * c_on[:ov]
            out_fr[s0:prev_end] = inv_a * out_fr[s0:prev_end] + alpha * c_fr[:ov]
            out_off[s0:prev_end] = inv_a * out_off[s0:prev_end] + alpha * c_off[:ov]
            out_vel[s0:prev_end] = inv_a * out_vel[s0:prev_end] + alpha * c_vel[:ov]
        if e0 > prev_end:
            out_on[prev_end:e0] = c_on[ov:]
            out_fr[prev_end:e0] = c_fr[ov:]
            out_off[prev_end:e0] = c_off[ov:]
            out_vel[prev_end:e0] = c_vel[ov:]
        prev_end = e0

    return out_on, out_fr, out_off, out_vel


def evaluate_muscriptor(
    model: MuScriptor,
    val_items: list[dict[str, Any]],
    *,
    device: str,
    max_items: int = 64,
    window_frames: int = AMT_MAX_WINDOW_FRAMES,
) -> dict[str, float]:
    """Evaluate held-out polyphonic AMT via `mir_eval.transcription` Onset / Offset / Velocity F1."""
    if not val_items:
        return {}
    model.eval()
    f_on_l: list[float] = []
    f_off_l: list[float] = []
    f_vel_l: list[float] = []
    with torch.no_grad():
        for rec in val_items[:max_items]:
            ref_notes = _resolve_record_notes(rec)
            if not ref_notes:
                continue
            wav, sr = read_audio(rec["audio_path"], always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            mel = compute_amt_log_mel(wav, sr, n_mels=model.n_mels)
            if mel.shape[0] < 8:
                continue
            inst_id = INSTRUMENT_TO_ID.get(str(rec.get("instrument") or "mix").lower(), 0)
            on_p, fr_p, off_p, v_np = infer_muscriptor_chunked(
                model,
                mel,
                instrument_id=inst_id,
                device=device,
                window_frames=window_frames,
            )
            est_notes = decode_piano_roll_to_midi(on_p, fr_p, off_p, v_np, frame_sec=1.0 / AMT_FPS)
            scores = evaluate_note_f1(ref_notes, est_notes)
            f_on_l.append(scores["onset_f1"])
            f_off_l.append(scores["onset_offset_f1"])
            f_vel_l.append(scores["onset_vel_f1"])
    model.train()
    if not f_on_l:
        return {}
    return {
        "onset_f1": round(float(np.mean(f_on_l)), 5),
        "onset_offset_f1": round(float(np.mean(f_off_l)), 5),
        "onset_vel_f1": round(float(np.mean(f_vel_l)), 5),
    }


def export_muscriptor_onnx(model: MuScriptor, out_dir: Path, *, filename: str = "muscriptor-clean.onnx") -> Path:
    """Export `MuScriptor` to opset-17 ONNX accepting `(log_mel [B, T, n_mels], instrument_id [B])` -> 4 `[B, T, 88]` outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / filename
    cpu_model = MuScriptor(
        n_mels=model.n_mels,
        dim=model.dim,
        depth=model.depth,
        heads=model.heads,
        ff_mult=model.ff_mult,
        num_instruments=model.num_instruments,
        grad_checkpoint=False,
    ).cpu().eval()
    cpu_model.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()}, strict=True)
    dummy_mel = torch.zeros((1, 100, cpu_model.n_mels), dtype=torch.float32)
    dummy_inst = torch.zeros((1,), dtype=torch.long)
    with torch.no_grad():
        torch.onnx.export(
            cpu_model,
            (dummy_mel, dummy_inst),
            str(onnx_path),
            input_names=["log_mel", "instrument_id"],
            output_names=["onset_logits", "frame_logits", "offset_logits", "velocity_pred"],
            dynamic_axes={
                "log_mel": {0: "batch", 1: "frames"},
                "instrument_id": {0: "batch"},
                "onset_logits": {0: "batch", 1: "frames"},
                "frame_logits": {0: "batch", 1: "frames"},
                "offset_logits": {0: "batch", 1: "frames"},
                "velocity_pred": {0: "batch", 1: "frames"},
            },
            **_onnx_export_kwargs(),
        )
    return onnx_path


def verify_muscriptor_onnx_parity(model: MuScriptor, onnx_path: Path) -> float:
    import onnxruntime as ort

    cpu_model = model.cpu().eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = torch.randn((1, 55, cpu_model.n_mels), dtype=torch.float32)
    max_diff = 0.0
    for inst_name in ("mix", "piano", "guitar"):
        inst_idx = INSTRUMENT_TO_ID.get(inst_name, 0)
        if inst_idx >= cpu_model.num_instruments:
            continue
        inst_t = torch.tensor([inst_idx], dtype=torch.long)
        with torch.no_grad():
            pt_outs = [o.numpy() for o in cpu_model(x, inst_t)]
        ort_outs = sess.run(None, {"log_mel": x.numpy(), "instrument_id": inst_t.numpy()})
        diff = float(max(np.max(np.abs(p - o)) for p, o in zip(pt_outs, ort_outs)))
        if diff > max_diff:
            max_diff = diff
    return max_diff


class DistillResumeHandoff(Exception):
    """Raised when SliceBudget/Spot watchdog requests clean preemption handoff mid-distillation."""

    def __init__(self, step: int) -> None:
        super().__init__(f"Student distillation handoff at step {step}")
        self.step = int(step)


_EVAL_GATE_KEYS: tuple[str, ...] = ("onset_f1", "onset_offset_f1", "onset_vel_f1")


def _muscriptor_checkpoint_score(val_m: Mapping[str, float]) -> float:
    """Score validation metrics by `onset_f1 + 0.5*onset_offset_f1 + 0.5*onset_vel_f1` with a `+10.0` all-gates-pass tier."""
    onset = float(val_m.get("onset_f1", 0.0))
    offset = float(val_m.get("onset_offset_f1", 0.0))
    vel = float(val_m.get("onset_vel_f1", 0.0))
    passes_all = True
    for key in _EVAL_GATE_KEYS:
        if key not in val_m:
            passes_all = False
            break
        op, thr = MUSCRIPTOR_QUALITY_GATES[key]
        val = float(val_m[key])
        if not math.isfinite(val) or (op == "ge" and val < thr) or (op == "le" and val > thr):
            passes_all = False
            break
    return (10.0 if passes_all else 0.0) + onset + 0.5 * offset + 0.5 * vel


def compute_muscriptor_distill_loss(
    s_on: torch.Tensor,
    s_fr: torch.Tensor,
    s_off: torch.Tensor,
    s_vel: torch.Tensor,
    t_on: torch.Tensor,
    t_fr: torch.Tensor,
    t_off: torch.Tensor,
    t_vel: torch.Tensor,
    on_tgt: torch.Tensor,
    fr_tgt: torch.Tensor,
    off_tgt: torch.Tensor,
    vel_tgt: torch.Tensor,
    *,
    logit_mse_weight: float = 0.10,
    logit_clamp: float = 12.0,
) -> torch.Tensor:
    """Calibrated teacher soft-BCE + clamped FP32 logit-MSE + onset-masked velocity KD combined with GT loss."""
    s_on_f = s_on.float()
    s_fr_f = s_fr.float()
    s_off_f = s_off.float()
    s_vel_f = s_vel.float()

    t_on_f = t_on.detach().float()
    t_fr_f = t_fr.detach().float()
    t_off_f = t_off.detach().float()
    t_vel_f = t_vel.detach().float()

    t_on_p = torch.sigmoid(t_on_f)
    t_fr_p = torch.sigmoid(t_fr_f)
    t_off_p = torch.sigmoid(t_off_f)

    clamp_val = float(logit_clamp)
    s_on_c = s_on_f.clamp(-clamp_val, clamp_val)
    s_fr_c = s_fr_f.clamp(-clamp_val, clamp_val)
    s_off_c = s_off_f.clamp(-clamp_val, clamp_val)
    t_on_c = t_on_f.clamp(-clamp_val, clamp_val)
    t_fr_c = t_fr_f.clamp(-clamp_val, clamp_val)
    t_off_c = t_off_f.clamp(-clamp_val, clamp_val)

    w_mse = max(0.0, float(logit_mse_weight))
    l_logit_mse = (
        2.0 * F.mse_loss(s_on_c, t_on_c)
        + 1.0 * F.mse_loss(s_fr_c, t_fr_c)
        + 0.8 * F.mse_loss(s_off_c, t_off_c)
    )

    vel_mask = ((on_tgt.float() > 0.3) | (t_on_p >= 0.20)).float()
    l_vel_kd = (
        F.smooth_l1_loss(s_vel_f, t_vel_f, reduction="none") * vel_mask
    ).sum() / vel_mask.sum().clamp_min(1.0)

    loss_kd = (
        2.0 * F.binary_cross_entropy_with_logits(s_on_f, t_on_p)
        + 1.0 * F.binary_cross_entropy_with_logits(s_fr_f, t_fr_p)
        + 0.8 * F.binary_cross_entropy_with_logits(s_off_f, t_off_p)
        + w_mse * l_logit_mse
        + 1.5 * l_vel_kd
    )
    loss_gt = compute_muscriptor_loss(s_on, s_fr, s_off, s_vel, on_tgt, fr_tgt, off_tgt, vel_tgt)
    return 0.5 * loss_kd + 0.5 * loss_gt


def export_muscriptor_webgpu_onnx(
    teacher: MuScriptor,
    out_dir: Path,
    *,
    distill_loader: Optional[DataLoader] = None,
    distill_steps: int = 0,
    device: str = "cpu",
    student_dim: int = 192,
    student_depth: int = 4,
    student_heads: int = 6,
    student_ema_decay: float = 0.995,
    distill_lr: float = 6e-4,
    distill_warmup_steps: int = 500,
    logit_mse_weight: float = 0.10,
    grad_clip: float = 1.0,
    bucket: Any = None,
    gcs_prefix: str = "cleanroom/muscriptor",
    budget: Optional[SliceBudget] = None,
    save_every: int = 1000,
    rank: int = 0,
    world_size: int = 1,
    local_rank: int = 0,
) -> tuple[Optional[Path], Optional[Path]]:
    """Distill compact Lane-2 WebGPU `MuScriptor` student (~8M) with DDP + logit-MSE KD + EMA, then export FP32 + INT8 ONNX."""
    is_main = int(rank) == 0
    ws = max(1, int(world_size))
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    ddp_barrier(ws)

    raw_student = MuScriptor(
        n_mels=teacher.n_mels,
        dim=student_dim,
        depth=student_depth,
        heads=student_heads,
        ff_mult=3,
        num_instruments=teacher.num_instruments,
        grad_checkpoint=False,
    ).to(device)
    student: nn.Module = raw_student
    student_latest_ckpt = out_dir / "student_latest_ckpt.pt"
    student_best_ckpt = out_dir / "student_best_ckpt.pt"
    student_ema: Optional[ModelEMA] = None
    step = 0
    distill_epoch = 0
    ema_loss: Optional[float] = None

    if distill_loader is not None and distill_steps > 0:
        if ws > 1:
            student = DDP(
                student,
                device_ids=[int(local_rank)] if str(device).startswith("cuda") else None,
            )
        teacher_dev = unwrap_model(teacher).to(device).eval()
        student_ema = ModelEMA(unwrap_model(student), decay=student_ema_decay)
        optim = torch.optim.AdamW(student.parameters(), lr=float(distill_lr), weight_decay=1e-4)
        warmup = min(int(distill_warmup_steps), distill_steps // 10)
        sched = build_warmup_cosine_scheduler(optim, warmup_steps=warmup, total_steps=distill_steps, min_lr_ratio=0.05)
        save_interval = max(1, int(save_every))
        use_amp = str(device).startswith("cuda")

        s_ckpt = ddp_restore_resume_checkpoint(
            bucket,
            gcs_prefix,
            student_latest_ckpt,
            is_main=is_main,
            world_size=ws,
        )
        if s_ckpt is not None:
            if "student" in s_ckpt:
                unwrap_model(student).load_state_dict(s_ckpt["student"])
            if "student_ema" in s_ckpt:
                student_ema.load_state_dict(s_ckpt["student_ema"])
            else:
                student_ema = ModelEMA(unwrap_model(student), decay=student_ema_decay)
            if "optim" in s_ckpt:
                optim.load_state_dict(s_ckpt["optim"])
            if "sched" in s_ckpt:
                sched.load_state_dict(s_ckpt["sched"])
            step = int(s_ckpt.get("step", 0))
            distill_epoch = int(s_ckpt.get("epoch", 0))
            if s_ckpt.get("ema_loss") is not None:
                ema_loss = float(s_ckpt["ema_loss"])
            if is_main:
                print(
                    f"[retrain-muscriptor] Resumed WebGPU student distillation at step {step}/{distill_steps} "
                    f"(world_size={ws}, ema_loss={ema_loss if ema_loss is not None else float('nan'):.5f})",
                    flush=True,
                )

        distill_sampler = getattr(distill_loader, "sampler", None)
        student.train()
        while step < distill_steps:
            if distill_sampler is not None and hasattr(distill_sampler, "set_epoch"):
                distill_sampler.set_epoch(distill_epoch)
            distill_epoch += 1
            for mel_b, on_b, fr_b, off_b, vel_b, inst_b in distill_loader:
                if step >= distill_steps:
                    break
                if budget is not None and budget.should_stop(world_size=ws, device=device):
                    ddp_barrier(ws)
                    if is_main:
                        raw_s = unwrap_model(student)
                        save_checkpoint_atomic(
                            {
                                "step": step,
                                "epoch": distill_epoch,
                                "ema_loss": ema_loss,
                                "student": raw_s.state_dict(),
                                "student_ema": student_ema.state_dict(),
                                "optim": optim.state_dict(),
                                "sched": sched.state_dict(),
                            },
                            student_latest_ckpt,
                        )
                    ddp_barrier(ws)
                    raise DistillResumeHandoff(step)
                mel_b = mel_b.to(device, non_blocking=use_amp)
                on_b_dev = on_b.to(device, non_blocking=use_amp)
                fr_b_dev = fr_b.to(device, non_blocking=use_amp)
                off_b_dev = off_b.to(device, non_blocking=use_amp)
                vel_b_dev = vel_b.to(device, non_blocking=use_amp)
                inst_b = inst_b.to(device, non_blocking=use_amp)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        t_on, t_fr, t_off, t_vel = teacher_dev(mel_b, instrument_id=inst_b)
                optim.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    s_on, s_fr, s_off, s_vel = student(mel_b, instrument_id=inst_b)
                loss = compute_muscriptor_distill_loss(
                    s_on,
                    s_fr,
                    s_off,
                    s_vel,
                    t_on,
                    t_fr,
                    t_off,
                    t_vel,
                    on_b_dev,
                    fr_b_dev,
                    off_b_dev,
                    vel_b_dev,
                    logit_mse_weight=logit_mse_weight,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), float(grad_clip))
                optim.step()
                sched.step()
                student_ema.update(student)
                step += 1
                cur_loss = float(loss.detach().item())
                ema_loss = cur_loss if ema_loss is None else (0.95 * ema_loss + 0.05 * cur_loss)

                if is_main and (step % min(save_interval, 500) == 0 or step == distill_steps):
                    print(
                        f"[retrain-muscriptor] WebGPU student distill step {step}/{distill_steps} "
                        f"loss={cur_loss:.5f} ema_loss={ema_loss:.5f} lr={sched.get_last_lr()[0]:.2e} world_size={ws}",
                        flush=True,
                    )

                if step % save_interval == 0 or step == distill_steps:
                    ddp_barrier(ws)
                    if is_main:
                        raw_s = unwrap_model(student)
                        save_checkpoint_atomic(
                            {
                                "step": step,
                                "epoch": distill_epoch,
                                "ema_loss": ema_loss,
                                "student": student_ema.export_state_dict(raw_s),
                            },
                            student_best_ckpt,
                        )
                        save_checkpoint_atomic(
                            {
                                "step": step,
                                "epoch": distill_epoch,
                                "ema_loss": ema_loss,
                                "student": raw_s.state_dict(),
                                "student_ema": student_ema.state_dict(),
                                "optim": optim.state_dict(),
                                "sched": sched.state_dict(),
                            },
                            student_latest_ckpt,
                        )
                    ddp_barrier(ws)

    ddp_barrier(ws)
    fp32_path: Optional[Path] = None
    int8_path: Optional[Path] = None
    if is_main:
        export_student = unwrap_model(student)
        if student_ema is not None:
            # Always export final cosine-converged EMA weights (never revert to an early noisy train-loss batch)
            student_ema.apply_to(export_student)
            if not student_best_ckpt.is_file():
                save_checkpoint_atomic(
                    {
                        "step": step,
                        "epoch": distill_epoch,
                        "ema_loss": ema_loss,
                        "student": export_student.state_dict(),
                    },
                    student_best_ckpt,
                )
        fp32_path = export_muscriptor_onnx(export_student.cpu().eval(), out_dir, filename="muscriptor-webgpu.onnx")
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            cand = out_dir / "muscriptor-webgpu-int8.onnx"
            quantize_dynamic(str(fp32_path), str(cand), weight_type=QuantType.QUInt8)
            int8_path = cand
        except Exception as exc:
            print(f"[retrain-muscriptor] WebGPU INT8 quantization skipped ({exc})", flush=True)
    ddp_barrier(ws)
    return fp32_path, int8_path


def train_muscriptor(
    *,
    manifest_path: Path,
    out_dir: Path,
    bucket: Any = None,
    gcs_prefix: str = "cleanroom/muscriptor",
    steps: int = 250000,
    batch_size: int = 16,
    lr: float = 2.5e-4,
    warmup_steps: int = 3000,
    ema_decay: float = 0.999,
    n_mels: int = AMT_N_MELS_FLAGSHIP,
    dim: int = 512,
    depth: int = 12,
    heads: int = 8,
    ff_mult: int = 4,
    distill_steps: int = 15000,
    distill_batch_size: int = 16,
    distill_lr: float = 6e-4,
    student_dim: int = 192,
    student_depth: int = 4,
    student_heads: int = 6,
    save_every: int = 2000,
    eval_every: int = 4000,
    max_wall_sec: int = DEFAULT_MAX_WALL_SEC,
    grad_checkpoint: bool = True,
    enforce_quality_gates: bool = True,
    init_from: Optional[Union[Path, str]] = None,
    distill_only_from: Optional[Union[Path, str]] = None,
    device: Optional[str] = None,
) -> dict[str, Any]:
    distill_src_str = str(distill_only_from).strip() if distill_only_from is not None else ""
    distill_only = bool(distill_src_str)
    teacher_ckpt_path = Path(distill_src_str) if distill_only else None
    if distill_only:
        assert teacher_ckpt_path is not None
        if not teacher_ckpt_path.is_file():
            raise FileNotFoundError(f"Distill-only teacher checkpoint not found: {teacher_ckpt_path}")

    configure_blackwell_runtime()
    rank, local_rank, world_size = init_ddp()
    is_main = rank == 0

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prov = validate_corpus_provenance(manifest)
    validate_manifest_for_target(manifest, target="muscriptor")
    train_items = list(manifest.get("train") or [])
    val_items = list(manifest.get("val") or [])
    rir_paths = list(manifest.get("rirs") or ())
    if not train_items:
        cleanup_ddp()
        raise RuntimeError(f"No train items in AMT manifest: {manifest_path}")

    dev = device or (f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = AmtCorpusDataset(train_items, n_mels=n_mels, augment=True, rir_paths=rir_paths)
    num_workers = resolve_num_workers(dev, default_cap=6)

    local_ckpt = out_dir / "latest_ckpt.pt"
    best_ckpt = out_dir / "best_ckpt.pt"
    step = 0
    best_f1 = -1.0
    last_loss = 0.0
    last_val_metrics: dict[str, float] = {}
    model: Optional[nn.Module] = None
    ema: Optional[ModelEMA] = None
    optim: Optional[torch.optim.Optimizer] = None
    sched: Any = None
    sampler: Optional[DistributedSampler] = None
    loader: Optional[DataLoader] = None
    teacher_net: Optional[MuScriptor] = None

    if distill_only:
        assert teacher_ckpt_path is not None
        teacher_state = load_checkpoint_safe(teacher_ckpt_path)
        if not isinstance(teacher_state, Mapping) or "model" not in teacher_state:
            cleanup_ddp()
            raise ValueError(f"Distill-only teacher checkpoint missing 'model' state_dict: {teacher_ckpt_path}")
        teacher_net = MuScriptor(
            n_mels=n_mels,
            dim=dim,
            depth=depth,
            heads=heads,
            ff_mult=ff_mult,
            grad_checkpoint=False,
        ).to(dev).eval()
        teacher_net.load_state_dict(teacher_state["model"], strict=True)
        for p in teacher_net.parameters():
            p.requires_grad_(False)
        if is_main and isinstance(teacher_state.get("val_metrics"), Mapping):
            last_val_metrics = {k: float(v) for k, v in teacher_state["val_metrics"].items()}
        ddp_barrier(world_size)
        if is_main:
            print(
                f"[retrain-muscriptor] Distill-only mode: loaded frozen teacher from {teacher_ckpt_path} "
                f"(source_step={teacher_state.get('step')}, world_size={world_size}, "
                f"distill_steps={distill_steps}, batch_size={distill_batch_size}/gpu, lr={distill_lr})",
                flush=True,
            )
    else:
        raw_model = MuScriptor(
            n_mels=n_mels,
            dim=dim,
            depth=depth,
            heads=heads,
            ff_mult=ff_mult,
            grad_checkpoint=grad_checkpoint,
        ).to(dev)
        ema = ModelEMA(raw_model, decay=ema_decay)
        model = raw_model
        if world_size > 1:
            model = DDP(model, device_ids=[local_rank] if dev.startswith("cuda") else None)
        model = maybe_compile_model(model)

        optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = build_warmup_cosine_scheduler(optim, warmup_steps=warmup_steps, total_steps=steps, min_lr_ratio=0.02)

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
        elif init_from is not None and str(init_from).strip():
            init_path = Path(init_from)
            if not init_path.is_file():
                cleanup_ddp()
                raise FileNotFoundError(f"Warm-start checkpoint not found: {init_path}")
            init_state = load_checkpoint_safe(init_path)
            if isinstance(init_state, Mapping) and "model" in init_state:
                weights = init_state["model"]
                src_step = init_state.get("step")
            elif isinstance(init_state, Mapping) and init_state and all(isinstance(v, torch.Tensor) for v in init_state.values()):
                weights = init_state
                src_step = None
            else:
                cleanup_ddp()
                raise ValueError(f"Warm-start checkpoint missing 'model' state_dict: {init_path}")
            unwrap_model(model).load_state_dict(weights, strict=True)
            ema = ModelEMA(unwrap_model(model), decay=ema_decay)
            ddp_barrier(world_size)
            if is_main:
                print(
                    f"[retrain-muscriptor] Warm-started model + EMA from {init_path} "
                    f"(source_step={src_step}, fresh optim/sched for {steps} steps @ lr={lr})",
                    flush=True,
                )

        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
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
    ddp_cleaned = False
    onnx_path: Optional[Path] = None
    wgpu_fp32: Optional[Path] = None
    wgpu_int8: Optional[Path] = None
    epoch = 0
    try:
        if not distill_only:
            assert model is not None and ema is not None and optim is not None and sched is not None and loader is not None
            model.train()
            while step < steps:
                if sampler is not None:
                    sampler.set_epoch(epoch)
                epoch += 1
                for mel_b, on_b, fr_b, off_b, vel_b, inst_b in loader:
                    if step >= steps:
                        break
                    if budget.should_stop(world_size=world_size, device=dev):
                        ddp_save_checkpoint_atomic(
                            lambda: {
                                "step": step,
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
                    on_b = on_b.to(dev, non_blocking=True)
                    fr_b = fr_b.to(dev, non_blocking=True)
                    off_b = off_b.to(dev, non_blocking=True)
                    vel_b = vel_b.to(dev, non_blocking=True)
                    inst_b = inst_b.to(dev, non_blocking=True)
                    optim.zero_grad(set_to_none=True)
                    use_amp = dev.startswith("cuda")
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        on_l, fr_l, off_l, vel_p = model(mel_b, inst_b)
                        loss = compute_muscriptor_loss(on_l, fr_l, off_l, vel_p, on_b, fr_b, off_b, vel_b)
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
                                val_m = evaluate_muscriptor(eval_net, val_items, device=dev)
                                last_val_metrics = val_m
                                score = _muscriptor_checkpoint_score(val_m)
                                if score > best_f1:
                                    best_f1 = score
                                    save_checkpoint_atomic(
                                        {"step": step, "best_f1": best_f1, "model": eval_net.state_dict(), "val_metrics": val_m},
                                        best_ckpt,
                                    )
                                del eval_net
                            append_eval_history(out_dir, {"model": "muscriptor-clean", "step": step, "loss": round(last_loss, 5), **val_m})
                        ddp_barrier(world_size)
                if handed_off:
                    break

            if not handed_off:
                ddp_barrier(world_size)
                teacher_net = ema.clone_eval_model(model).to(dev).eval()
                if best_ckpt.is_file():
                    best_state = load_checkpoint_safe(best_ckpt)
                    if best_state is not None and "model" in best_state:
                        teacher_net.load_state_dict(best_state["model"], strict=True)
                        if is_main and isinstance(best_state.get("val_metrics"), dict):
                            last_val_metrics = {k: float(v) for k, v in best_state["val_metrics"].items()}
                for p in teacher_net.parameters():
                    p.requires_grad_(False)

        if not handed_off:
            assert teacher_net is not None
            distill_loader: Optional[DataLoader] = None
            if distill_steps > 0:
                distill_sampler = DistributedAmtBalancedSampler(
                    train_items,
                    num_replicas=world_size,
                    rank=rank,
                )
                eff_distill_bs = min(max(1, int(distill_batch_size)), max(1, len(dataset)))
                distill_loader = DataLoader(
                    dataset,
                    batch_size=eff_distill_bs,
                    shuffle=False,
                    sampler=distill_sampler,
                    drop_last=False,
                    num_workers=num_workers,
                    pin_memory=dev.startswith("cuda"),
                    persistent_workers=(num_workers > 0),
                )
            try:
                wgpu_fp32, wgpu_int8 = export_muscriptor_webgpu_onnx(
                    teacher_net,
                    out_dir,
                    distill_loader=distill_loader,
                    distill_steps=distill_steps,
                    device=dev,
                    student_dim=student_dim,
                    student_depth=student_depth,
                    student_heads=student_heads,
                    distill_lr=distill_lr,
                    bucket=bucket,
                    gcs_prefix=gcs_prefix,
                    budget=budget,
                    save_every=max(1, min(save_every, 1000)),
                    rank=rank,
                    world_size=world_size,
                    local_rank=local_rank,
                )
            except DistillResumeHandoff:
                handed_off = True

        if not handed_off:
            ddp_barrier(world_size)
            cleanup_ddp()
            ddp_cleaned = True
            if is_main:
                assert teacher_net is not None
                if distill_only and not all(k in last_val_metrics for k in _EVAL_GATE_KEYS) and val_items:
                    last_val_metrics.update(evaluate_muscriptor(teacher_net, val_items, device=dev))
                existing_onnx = out_dir / "muscriptor-clean.onnx"
                if distill_only and existing_onnx.is_file():
                    onnx_path = existing_onnx
                else:
                    onnx_path = export_muscriptor_onnx(teacher_net, out_dir)
                last_val_metrics["onnx_max_diff"] = round(verify_muscriptor_onnx_parity(teacher_net, onnx_path), 8)

                student_best_ckpt = out_dir / "student_best_ckpt.pt"
                if distill_steps > 0 and val_items and student_best_ckpt.is_file():
                    s_best_state = load_checkpoint_safe(student_best_ckpt)
                    if isinstance(s_best_state, Mapping) and "student" in s_best_state:
                        eval_student = MuScriptor(
                            n_mels=n_mels,
                            dim=student_dim,
                            depth=student_depth,
                            heads=student_heads,
                            ff_mult=3,
                            num_instruments=teacher_net.num_instruments,
                            grad_checkpoint=False,
                        ).to(dev).eval()
                        eval_student.load_state_dict(s_best_state["student"], strict=True)
                        s_val_m = evaluate_muscriptor(eval_student, val_items, device=dev, max_items=64)
                        strat_val_items = _select_stratified_amt_val_items(val_items, max_items=128)
                        s_strat_m = evaluate_muscriptor(
                            eval_student,
                            strat_val_items,
                            device=dev,
                            max_items=len(strat_val_items),
                        )
                        student_summary: dict[str, float] = {}
                        if "onset_f1" in s_val_m:
                            student_summary["student_val_onset_f1"] = float(s_val_m["onset_f1"])
                            student_summary["student_val_onset_offset_f1"] = float(s_val_m["onset_offset_f1"])
                            student_summary["student_val_onset_vel_f1"] = float(s_val_m["onset_vel_f1"])
                        if "onset_f1" in s_strat_m:
                            student_summary["student_val_strat_onset_f1"] = float(s_strat_m["onset_f1"])
                            student_summary["student_val_strat_onset_offset_f1"] = float(s_strat_m["onset_offset_f1"])
                            student_summary["student_val_strat_onset_vel_f1"] = float(s_strat_m["onset_vel_f1"])
                        last_val_metrics.update(student_summary)
                        if student_summary:
                            append_eval_history(
                                out_dir,
                                {"model": "muscriptor-webgpu", "step": distill_steps, **student_summary},
                            )
                            print(
                                f"[retrain-muscriptor] WebGPU student val: "
                                f"onset={student_summary.get('student_val_onset_f1', float('nan')):.5f} "
                                f"strat_onset={student_summary.get('student_val_strat_onset_f1', float('nan')):.5f} "
                                f"(strat_n={len(strat_val_items)})",
                                flush=True,
                            )
                        del eval_student
    finally:
        budget.stop_watchdog()
        if syncer is not None:
            syncer.stop_and_flush()
        if not ddp_cleaned:
            cleanup_ddp()

    if handed_off:
        sys.exit(EXIT_CODE_RESUME)

    if not is_main:
        return {}

    assert onnx_path is not None and wgpu_fp32 is not None
    extras: list[Path] = [wgpu_fp32]
    if wgpu_int8 is not None:
        extras.append(wgpu_int8)

    return publish_clean_artifact_bundle(
        bucket=bucket,
        out_dir=out_dir,
        gcs_prefix=gcs_prefix,
        model_id="muscriptor-clean",
        primary_file=onnx_path,
        extra_files=tuple(extras),
        repo_url="https://github.com/Rawchunks/muscriptor-clean",
        training_data_audit=prov["audit_tag"],
        metrics=last_val_metrics if last_val_metrics else None,
        quality_gates=MUSCRIPTOR_QUALITY_GATES if enforce_quality_gates else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 4 Clean-Room Frontier MuScriptor (105M) Multi-Instrument AMT Trainer.")
    parser.add_argument("--bucket", type=str, default=resolve_gcs_bucket())
    parser.add_argument("--gcs-prefix", type=str, default=os.environ.get("RETRAIN_GCS_PREFIX", "cleanroom/muscriptor"))
    parser.add_argument("--gcs-mount", type=Path, default=Path(os.environ.get("GCS_MOUNT_DIR", "/mnt/gcs")))
    parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get("RETRAIN_WORK_DIR", "/mnt/nvme/cleanroom-muscriptor")))
    parser.add_argument("--steps", type=int, default=int(os.environ.get("PRETRAIN_STEPS", "250000")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("PRETRAIN_BATCH_SIZE", "16")))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("PRETRAIN_LR", "2.5e-4")))
    parser.add_argument("--warmup-steps", type=int, default=int(os.environ.get("PRETRAIN_WARMUP_STEPS", "3000")))
    parser.add_argument("--n-mels", type=int, default=int(os.environ.get("AMT_N_MELS", str(AMT_N_MELS_FLAGSHIP))))
    parser.add_argument("--dim", type=int, default=int(os.environ.get("AMT_DIM", "512")))
    parser.add_argument("--depth", type=int, default=int(os.environ.get("AMT_DEPTH", "12")))
    parser.add_argument("--heads", type=int, default=int(os.environ.get("AMT_HEADS", "8")))
    parser.add_argument("--distill-steps", type=int, default=int(os.environ.get("AMT_DISTILL_STEPS", "15000")))
    parser.add_argument("--distill-batch-size", type=int, default=int(os.environ.get("AMT_DISTILL_BATCH_SIZE", "16")))
    parser.add_argument("--distill-lr", type=float, default=float(os.environ.get("AMT_DISTILL_LR", "6e-4")))
    parser.add_argument("--save-every", type=int, default=int(os.environ.get("PRETRAIN_SAVE_EVERY", "2000")))
    parser.add_argument("--eval-every", type=int, default=int(os.environ.get("PRETRAIN_EVAL_EVERY", "4000")))
    parser.add_argument("--max-wall-sec", type=int, default=int(os.environ.get("PRETRAIN_MAX_WALL_SEC", "0")))
    parser.add_argument("--init-from", type=str, default=os.environ.get("RETRAIN_INIT_FROM", ""))
    parser.add_argument("--distill-only-from", type=str, default=os.environ.get("RETRAIN_DISTILL_ONLY_FROM", ""))
    args = parser.parse_args()

    bucket = None
    if args.bucket:
        from google.cloud import storage

        bucket = storage.Client().bucket(args.bucket)
    prepared_root = resolve_prepared_root(args.gcs_mount, args.work_dir, f"{args.gcs_prefix}/prepared")
    train_muscriptor(
        manifest_path=prepared_root / "manifest.json",
        out_dir=args.work_dir / "checkpoints",
        bucket=bucket,
        gcs_prefix=args.gcs_prefix,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        n_mels=args.n_mels,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        distill_steps=args.distill_steps,
        distill_batch_size=args.distill_batch_size,
        distill_lr=args.distill_lr,
        save_every=args.save_every,
        eval_every=args.eval_every,
        max_wall_sec=args.max_wall_sec,
        init_from=(Path(args.init_from) if args.init_from.strip() else None),
        distill_only_from=(Path(args.distill_only_from) if args.distill_only_from.strip() else None),
    )


if __name__ == "__main__":
    main()
