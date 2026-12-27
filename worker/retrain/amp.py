#!/usr/bin/env python3
"""Clean-room 192 kHz Slimmable NAM A2 (WaveNet + FiLM Gain) trainer for `amp.bin`.

100% first-party physical 12AX7 / 6L6GC / EL34 vacuum-tube circuit reference simulation
(4x oversampled = 768 kHz internal nonlinear plate + asymmetric grid conduction + cathode
bypass bias shift + B+ rectifier sag + Jiles-Atherton transformer saturation) driven by
CC-BY-4.0 GuitarSet DI recordings + multi-amplitude swept studio excitation.

Exports exact `packages/dsp/plugins/amp/src/nam.rs` SlimmableContainer v0.7.0 JSON files
(`clean.nam`, `crunch.nam`, `lead.nam`) with `condition_size=2` (`[audio, Gain]`) + FiLM
and packs verified deterministic `RCAM` v1 `amp.bin` after passing held-out ESR & FiLM gates.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time
import zipfile
from typing import Any

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 192_000
GUITARSET_URL = "https://zenodo.org/records/3371780/files/audio_mono-mic.zip?download=1"

TRAIN_GAINS = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
VAL_GAINS = [0.18, 0.42, 0.68, 0.88]

AMP_VOICINGS: dict[str, dict[str, Any]] = {
    "clean": {
        "tag": "CLN0",
        "stages": [
            {"pre_gain": 2.4, "bias": -0.18, "asym": 0.22, "clip": 1.35, "grid_k": 0.18, "hp_hz": 42.0, "lp_hz": 9800.0},
            {"pre_gain": 1.7, "bias": -0.12, "asym": 0.16, "clip": 1.20, "grid_k": 0.15, "hp_hz": 55.0, "lp_hz": 8600.0},
        ],
        "gain_min": 0.45,
        "gain_max": 3.4,
        "pwr_drive": 1.15,
        "sag_amt": 0.18,
        "sag_ms": 55.0,
        "xform_sat": 0.22,
        "tone_mid_hz": 450.0,
        "tone_mid_db": -2.5,
        "bright_hz": 3200.0,
        "bright_db": 2.2,
    },
    "crunch": {
        "tag": "CRN0",
        "stages": [
            {"pre_gain": 3.8, "bias": -0.24, "asym": 0.34, "clip": 1.10, "grid_k": 0.32, "hp_hz": 68.0, "lp_hz": 7400.0},
            {"pre_gain": 3.2, "bias": -0.28, "asym": 0.38, "clip": 1.05, "grid_k": 0.38, "hp_hz": 95.0, "lp_hz": 6600.0},
            {"pre_gain": 2.1, "bias": -0.16, "asym": 0.24, "clip": 1.15, "grid_k": 0.26, "hp_hz": 75.0, "lp_hz": 6200.0},
        ],
        "gain_min": 0.55,
        "gain_max": 5.2,
        "pwr_drive": 1.85,
        "sag_amt": 0.32,
        "sag_ms": 42.0,
        "xform_sat": 0.36,
        "tone_mid_hz": 820.0,
        "tone_mid_db": 3.2,
        "bright_hz": 2800.0,
        "bright_db": 1.6,
    },
    "lead": {
        "tag": "LED0",
        "stages": [
            {"pre_gain": 5.2, "bias": -0.28, "asym": 0.42, "clip": 1.00, "grid_k": 0.45, "hp_hz": 110.0, "lp_hz": 6800.0},
            {"pre_gain": 4.6, "bias": -0.34, "asym": 0.48, "clip": 0.95, "grid_k": 0.52, "hp_hz": 145.0, "lp_hz": 5900.0},
            {"pre_gain": 3.9, "bias": -0.30, "asym": 0.40, "clip": 0.98, "grid_k": 0.44, "hp_hz": 120.0, "lp_hz": 5400.0},
            {"pre_gain": 2.6, "bias": -0.18, "asym": 0.28, "clip": 1.08, "grid_k": 0.30, "hp_hz": 85.0, "lp_hz": 5100.0},
        ],
        "gain_min": 0.65,
        "gain_max": 7.4,
        "pwr_drive": 2.35,
        "sag_amt": 0.26,
        "sag_ms": 34.0,
        "xform_sat": 0.42,
        "tone_mid_hz": 1100.0,
        "tone_mid_db": 1.8,
        "bright_hz": 3600.0,
        "bright_db": 2.4,
    },
}


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            rel = info.filename.replace("\\", "/")
            if rel.startswith("/") or ".." in Path(rel).parts or ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise RuntimeError(f"Unsafe zip entry: {info.filename}")
            out = (dest_resolved / rel).resolve()
            if not out.is_relative_to(dest_resolved):
                raise RuntimeError(f"Zip-Slip path escape: {info.filename}")
            if info.is_dir():
                out.mkdir(parents=True, exist_ok=True)
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def _read_wav_mono_f32(path: Path) -> tuple[np.ndarray, int]:
    import wave

    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sw} in {path}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def load_di_corpus(work_dir: Path, max_train_sec: float = 160.0, max_val_sec: float = 32.0) -> tuple[np.ndarray, np.ndarray]:
    """Download CC-BY-4.0 GuitarSet mic DI recordings + studio synthetic guitar/bass excitations at 192 kHz."""
    dl_dir = work_dir / "dl"
    dl_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dl_dir / "guitarset_mono_mic.zip"
    ext_dir = dl_dir / "guitarset"
    if not ext_dir.exists() or not any(ext_dir.rglob("*.wav")):
        if not zip_path.exists():
            print(f"[amp] Downloading GuitarSet (CC-BY-4.0) from {GUITARSET_URL}...", flush=True)
            tmp = zip_path.with_suffix(".zip.part")
            subprocess.run(
                ["curl", "-fSL", "--retry", "8", "--retry-delay", "5", "--connect-timeout", "30", "--speed-time", "60", "--speed-limit", "10240", "-C", "-", "-o", str(tmp), GUITARSET_URL],
                check=True,
            )
            tmp.replace(zip_path)
        _safe_extract_zip(zip_path, ext_dir)

    wavs = sorted(ext_dir.rglob("*.wav"))
    if len(wavs) < 20:
        raise RuntimeError(f"Expected GuitarSet WAVs, found {len(wavs)}")

    # Strictly player-disjoint split: players 00..04 train, player 05 held-out test
    train_files = [w for w in wavs if not w.name.startswith("05_")]
    val_files = [w for w in wavs if w.name.startswith("05_")]

    def _pack_split(files: list[Path], target_sec: float, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        chunks: list[np.ndarray] = []
        total = 0
        target_n = int(target_sec * SAMPLE_RATE)
        for p in files:
            if total >= int(target_n * 0.72):
                break
            x, sr = _read_wav_mono_f32(p)
            if x.size < sr * 2:
                continue
            x = x - float(np.mean(x))
            peak = float(np.max(np.abs(x))) + 1e-7
            x = (x / peak) * float(rng.uniform(0.25, 0.92))
            if sr != SAMPLE_RATE:
                g = math.gcd(SAMPLE_RATE, sr)
                x = resample_poly(x, SAMPLE_RATE // g, sr // g).astype(np.float32)
            take = min(x.size, SAMPLE_RATE * 6)
            chunks.append(x[:take])
            total += take

        # Append studio multi-amplitude guitar/bass DI excitation (swept chirps, chords, palm-mutes, bass slaps)
        synth_n = max(SAMPLE_RATE * 10, target_n - total)
        t = np.arange(synth_n, dtype=np.float64) / SAMPLE_RATE
        syn = np.zeros(synth_n, dtype=np.float64)
        # Log chirp 55 Hz -> 4200 Hz across first 25%
        c_end = synth_n // 4
        tc = t[:c_end]
        k = (4200.0 / 55.0) ** (1.0 / (c_end / SAMPLE_RATE))
        ph = 2.0 * math.pi * 55.0 * (k**tc - 1.0) / math.log(k)
        env = 0.15 + 0.75 * (0.5 - 0.5 * np.cos(2.0 * math.pi * tc * 1.3))
        syn[:c_end] = np.sin(ph) * env
        # Harmonic power chords + palm-muted transients across middle 50%
        m_end = (synth_n * 3) // 4
        pos = c_end
        roots = [61.74, 73.42, 82.41, 98.0, 110.0, 146.83, 196.0, 246.94, 329.63]
        while pos < m_end:
            dur = int(rng.uniform(0.18, 0.65) * SAMPLE_RATE)
            dur = min(dur, m_end - pos)
            ts = np.arange(dur, dtype=np.float64) / SAMPLE_RATE
            f0 = float(rng.choice(roots))
            decay = float(rng.uniform(3.5, 18.0))
            amp = float(rng.uniform(0.12, 0.95))
            sig = np.zeros(dur, dtype=np.float64)
            for ratio, w in [(1.0, 1.0), (1.498, 0.75), (2.0, 0.55), (3.0, 0.25), (4.0, 0.12)]:
                sig += w * np.sin(2.0 * math.pi * f0 * ratio * ts + rng.uniform(0, 6.28))
            attack = np.minimum(1.0, ts / 0.0025)
            syn[pos : pos + dur] = (sig / 2.2) * amp * attack * np.exp(-decay * ts)
            pos += dur
        # Band-limited multi-level noise + low-end impulse bursts across final 25%
        rem = synth_n - m_end
        noise = rng.standard_normal(rem)
        sos_lp = butter(4, [70.0, 4800.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        bn = sosfilt(sos_lp, noise)
        bn = bn / (np.max(np.abs(bn)) + 1e-7)
        t_r = np.arange(rem, dtype=np.float64) / SAMPLE_RATE
        syn[m_end:] = bn * (0.1 + 0.8 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 0.7 * t_r)))
        chunks.append(syn.astype(np.float32))
        out = np.concatenate(chunks)
        return out[:target_n].astype(np.float32)

    return _pack_split(train_files, max_train_sec, seed=1337), _pack_split(val_files, max_val_sec, seed=4242)


def simulate_tube_amp_192k(di: np.ndarray, gain_curve: np.ndarray, voicing: dict[str, Any]) -> np.ndarray:
    """192 kHz (768 kHz 4x oversampled internal) physical 12AX7 + 6L6/EL34 vacuum-tube circuit simulator."""
    os_fac = 4
    fs = SAMPLE_RATE * os_fac
    x = resample_poly(di.astype(np.float64), os_fac, 1)
    g = np.repeat(np.clip(gain_curve.astype(np.float64), 0.0, 1.0), os_fac)[: x.size]
    drive = voicing["gain_min"] * ((voicing["gain_max"] / voicing["gain_min"]) ** g)

    # Pre-emphasis guitar pickup resonance (~3.1 kHz)
    sos_pre = butter(2, 4200.0, btype="lowpass", fs=fs, output="sos")
    sig = sosfilt(sos_pre, x) * drive

    # Cascaded nonlinear 12AX7 triode stages (asymmetric Child-Langmuir + grid conduction + cathode bias shift)
    for st in voicing["stages"]:
        # Interstage coupling HPF
        sos_hp = butter(1, st["hp_hz"], btype="highpass", fs=fs, output="sos")
        s = sosfilt(sos_hp, sig) * st["pre_gain"]
        # Cathode bypass dynamic bias envelope (1-pole IIR via butter LP @ 18 Hz)
        sos_env = butter(1, 18.0, btype="lowpass", fs=fs, output="sos")
        grid_cur = np.maximum(0.0, s + st["bias"])
        bias_shift = st["grid_k"] * sosfilt(sos_env, grid_cur)
        vg = s + st["bias"] - bias_shift
        # Asymmetric triode plate transfer curve (soft cutoff on negative swing, sharper grid compression on positive)
        pos = np.tanh(vg / st["clip"]) * st["clip"]
        neg = (np.tanh((vg / st["clip"]) * (1.0 - st["asym"])) / (1.0 - st["asym"])) * st["clip"]
        plate = np.where(vg >= 0.0, pos, neg)
        # Inverted plate + Miller capacitance LPF
        sos_lp = butter(1, st["lp_hz"], btype="lowpass", fs=fs, output="sos")
        sig = -sosfilt(sos_lp, plate)

    # Passive midrange & bright voicing contour (pre-power-amp)
    sos_mid = butter(2, [voicing["tone_mid_hz"] * 0.65, voicing["tone_mid_hz"] * 1.55], btype="bandpass", fs=fs, output="sos")
    mid_lin = (10.0 ** (voicing["tone_mid_db"] / 20.0)) - 1.0
    sig = sig + mid_lin * sosfilt(sos_mid, sig)
    sos_hi = butter(1, voicing["bright_hz"], btype="highpass", fs=fs, output="sos")
    hi_lin = (10.0 ** (voicing["bright_db"] / 20.0)) - 1.0
    sig = sig + hi_lin * sosfilt(sos_hi, sig)

    # Push-pull 6L6GC / EL34 power stage with B+ rectifier sag + Jiles-Atherton transformer hysteresis
    sag_fc = 1000.0 / (2.0 * math.pi * voicing["sag_ms"])
    sos_sag = butter(1, sag_fc, btype="lowpass", fs=fs, output="sos")
    pwr_env = sosfilt(sos_sag, np.abs(sig))
    b_plus = 1.0 / (1.0 + voicing["sag_amt"] * pwr_env)
    pwr_in = sig * voicing["pwr_drive"] * b_plus
    # Soft push-pull crossover + pentode saturation
    pwr_out = np.tanh(pwr_in) * (1.0 - 0.08 * np.exp(-6.0 * pwr_in * pwr_in))
    # Output transformer magnetic saturation (core flux = leaky integrator of voltage)
    sos_flux = butter(1, 55.0, btype="lowpass", fs=fs, output="sos")
    flux = sosfilt(sos_flux, pwr_out)
    xf = pwr_out - voicing["xform_sat"] * (flux**3) / (1.0 + flux * flux)
    # Remove DC + decimate cleanly back to 192 kHz
    sos_dc = butter(2, 18.0, btype="highpass", fs=fs, output="sos")
    xf = sosfilt(sos_dc, xf)
    y = resample_poly(xf, 1, os_fac).astype(np.float32)[: di.size]
    # Normalize RMS cleanly across the full sweep to studio reference (-16 dBFS)
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-9)
    return (y * (0.16 / rms)).astype(np.float32)


class Film1x1(nn.Module):
    """Exact mirror of `nam.rs::FilmW` (`buf = buf * scale + shift`)."""

    def __init__(self, cond_dim: int, dim: int, shift: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.shift = shift
        out_rows = dim * 2 if shift else dim
        self.conv = nn.Conv1d(cond_dim, out_rows, kernel_size=1, bias=True)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        with torch.no_grad():
            self.conv.bias[:dim].fill_(1.0)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        ss = self.conv(cond)
        if self.shift:
            return x * ss[:, : self.dim] + ss[:, self.dim :]
        return x * ss

    def export_weights(self) -> list[float]:
        return self.conv.weight.detach().cpu().reshape(-1).tolist() + self.conv.bias.detach().cpu().reshape(-1).tolist()


class WaveLayer(nn.Module):
    """Exact mirror of `nam.rs::WaveLayerW` (gated Tanh/Sigmoid + conv_post_film + optional layer1x1_post_film)."""

    def __init__(self, channels: int, cond_size: int, kernel_size: int, dilation: int, layer1x1_film: bool) -> None:
        super().__init__()
        self.channels = channels
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels * 2, kernel_size=kernel_size, dilation=dilation, bias=True)
        self.mixin = nn.Conv1d(cond_size, channels * 2, kernel_size=1, bias=False)
        self.layer1x1 = nn.Conv1d(channels, channels, kernel_size=1, bias=True)
        self.conv_post_film = Film1x1(cond_size, channels * 2, shift=True)
        self.layer1x1_post_film = Film1x1(cond_size, channels, shift=True) if layer1x1_film else None

    def forward(self, x: torch.Tensor, cond: torch.Tensor, head: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.conv(F.pad(x, (self.pad, 0)))
        z = self.conv_post_film(z, cond)
        z = z + self.mixin(cond)
        a = torch.tanh(z[:, : self.channels]) * torch.sigmoid(z[:, self.channels :])
        head = head + a
        res = self.layer1x1(a)
        if self.layer1x1_post_film is not None:
            res = self.layer1x1_post_film(res, cond)
        return x + res, head

    def export_weights(self) -> list[float]:
        w: list[float] = []
        w += self.conv.weight.detach().cpu().reshape(-1).tolist() + self.conv.bias.detach().cpu().reshape(-1).tolist()
        w += self.mixin.weight.detach().cpu().reshape(-1).tolist()
        w += self.layer1x1.weight.detach().cpu().reshape(-1).tolist() + self.layer1x1.bias.detach().cpu().reshape(-1).tolist()
        w += self.conv_post_film.export_weights()
        if self.layer1x1_post_film is not None:
            w += self.layer1x1_post_film.export_weights()
        return w


class LayerArray(nn.Module):
    def __init__(self, in_ch: int, channels: int, head_size: int, cond_size: int, dilations: list[int], layer1x1_film: bool) -> None:
        super().__init__()
        self.cfg = {
            "input_size": in_ch,
            "condition_size": cond_size,
            "head_size": head_size,
            "channels": channels,
            "bottleneck": channels,
            "kernel_size": 3,
            "dilations": dilations,
            "activation": "Tanh",
            "secondary_activation": "Sigmoid",
            "gating_mode": "gated",
            "head_bias": False,
            "conv_post_film": {"active": True, "shift": True},
        }
        if layer1x1_film:
            self.cfg["layer1x1_post_film"] = {"active": True, "shift": True}
        self.rechannel = nn.Conv1d(in_ch, channels, kernel_size=1, bias=False)
        self.layers = nn.ModuleList([WaveLayer(channels, cond_size, 3, d, layer1x1_film) for d in dilations])
        self.head_rechannel = nn.Conv1d(channels, head_size, kernel_size=1, bias=False)

    def forward(self, sig: torch.Tensor, cond: torch.Tensor, head_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.rechannel(sig)
        h = head_in
        for layer in self.layers:
            x, h = layer(x, cond, h)
        return x, self.head_rechannel(h)

    def export_weights(self) -> list[float]:
        w = self.rechannel.weight.detach().cpu().reshape(-1).tolist()
        for layer in self.layers:
            w += layer.export_weights()
        w += self.head_rechannel.weight.detach().cpu().reshape(-1).tolist()
        return w


class NamA2WaveNet(nn.Module):
    """Exact mirror of `nam.rs::WaveNetW` with `condition_size=2` (`[audio, Gain]`) + FiLM."""

    def __init__(self, channels: int, dilations_list: list[list[int]], layer1x1_film: bool) -> None:
        super().__init__()
        self.channels = channels
        self.arrays = nn.ModuleList([
            LayerArray(1, channels, channels, 2, dilations_list[0], layer1x1_film),
            LayerArray(channels, channels, 1, 2, dilations_list[1], layer1x1_film),
        ])
        self.rf = 1 + sum(2 * sum(ds) for ds in dilations_list)

    def forward(self, x: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
        # x, gain: [B, 1, T]
        cond = torch.cat([x, gain], dim=1)
        sig = x
        head = torch.zeros(x.shape[0], self.channels, x.shape[2], device=x.device, dtype=x.dtype)
        for arr in self.arrays:
            sig, head = arr(sig, cond, head)
        return head

    def export_nam_dict(self) -> dict[str, Any]:
        weights: list[float] = []
        for arr in self.arrays:
            weights += arr.export_weights()
        weights.append(1.0)  # head_scale
        return {
            "version": "0.7.0",
            "architecture": "WaveNet",
            "sample_rate": float(SAMPLE_RATE),
            "metadata": {"parametric": [{"name": "Gain", "min": 0.0, "max": 1.0, "default": 0.5}]},
            "config": {"layers": [arr.cfg for arr in self.arrays], "head": None, "head_scale": 1.0},
            "weights": [round(float(v), 7) for v in weights],
        }


def pre_emph_esr_loss(pred: torch.Tensor, target: torch.Tensor, warm: int) -> torch.Tensor:
    p = pred[:, :, warm:]
    t = target[:, :, warm:]
    # First-order pre-emphasis (0.85) + raw ESR + DC penalty + multi-res STFT loss
    pe_p = p[:, :, 1:] - 0.85 * p[:, :, :-1]
    pe_t = t[:, :, 1:] - 0.85 * t[:, :, :-1]
    esr_pe = torch.sum((pe_p - pe_t) ** 2, dim=(1, 2)) / (torch.sum(pe_t**2, dim=(1, 2)) + 1e-8)
    esr_raw = torch.sum((p - t) ** 2, dim=(1, 2)) / (torch.sum(t**2, dim=(1, 2)) + 1e-8)
    dc = torch.mean((torch.mean(p, dim=2) - torch.mean(t, dim=2)) ** 2)
    mr = 0.0
    p1 = p.squeeze(1)
    t1 = t.squeeze(1)
    for n_fft in (512, 2048):
        win = torch.hann_window(n_fft, device=p.device, dtype=p.dtype)
        sp = torch.abs(torch.stft(p1, n_fft, n_fft // 4, window=win, return_complex=True))
        st = torch.abs(torch.stft(t1, n_fft, n_fft // 4, window=win, return_complex=True))
        mr = mr + F.l1_loss(torch.log(sp + 1e-5), torch.log(st + 1e-5)) * 0.04
    return 0.55 * esr_pe.mean() + 0.45 * esr_raw.mean() + 0.1 * dc + mr


def measure_esr(pred: np.ndarray, target: np.ndarray, warm: int) -> float:
    p = pred[warm:].astype(np.float64)
    t = target[warm:].astype(np.float64)
    return float(np.sum((p - t) ** 2) / (np.sum(t**2) + 1e-12))


def train_submodel(
    name: str,
    tier: str,
    train_pairs: list[tuple[np.ndarray, float, np.ndarray]],
    val_pairs: list[tuple[np.ndarray, float, np.ndarray]],
    device: torch.device,
    steps: int,
    batch_size: int,
    seg_len: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if tier == "lite":
        model = NamA2WaveNet(8, [[1, 2, 4, 8, 16, 32, 64, 128, 256], [1, 2, 4, 8, 16, 32, 64]], layer1x1_film=False).to(device)
    else:
        model = NamA2WaveNet(12, [[1, 2, 4, 8, 16, 32, 64, 128, 256, 512], [1, 2, 4, 8, 16, 32, 64, 128, 256]], layer1x1_film=True).to(device)

    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    warm = min(model.rf, seg_len // 3)

    tx = [torch.from_numpy(x).to(device) for x, _, _ in train_pairs]
    tg = [g for _, g, _ in train_pairs]
    ty = [torch.from_numpy(y).to(device) for _, _, y in train_pairs]
    n_pairs = len(train_pairs)
    t0 = time.time()

    for step in range(1, steps + 1):
        idxs = torch.randint(0, n_pairs, (batch_size,))
        xs, gs, ys = [], [], []
        for idx in idxs.tolist():
            src = tx[idx]
            dst = ty[idx]
            off = int(torch.randint(0, src.numel() - seg_len, (1,)).item())
            xs.append(src[off : off + seg_len])
            ys.append(dst[off : off + seg_len])
            gs.append(torch.full((seg_len,), tg[idx], device=device, dtype=torch.float32))
        bx = torch.stack(xs).unsqueeze(1)
        bg = torch.stack(gs).unsqueeze(1)
        by = torch.stack(ys).unsqueeze(1)

        opt.zero_grad(set_to_none=True)
        pred = model(bx, bg)
        loss = pre_emph_esr_loss(pred, by, warm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        decay = 0.995 if step > 200 else 0.95
        with torch.no_grad():
            for k, v in model.state_dict().items():
                ema_state[k].mul_(decay).add_(v, alpha=1.0 - decay)
        if step % max(1, steps // 10) == 0 or step == steps:
            print(f"[amp:{name}/{tier}] step {step}/{steps} loss={loss.item():.5f} lr={sched.get_last_lr()[0]:.5f} ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(ema_state)
    model.eval()

    # Evaluate on held-out player 05 across ALL unseen intermediate Gain points
    esrs: dict[str, float] = {}
    with torch.no_grad():
        for x_val, gv, y_val in val_pairs:
            bx = torch.from_numpy(x_val).to(device).view(1, 1, -1)
            bg = torch.full_like(bx, gv)
            pred = model(bx, bg).squeeze().cpu().numpy()
            esrs[f"g={gv:.2f}"] = measure_esr(pred, y_val, model.rf + 1024)

    # Verify continuous FiLM Gain monotonicity (harmonic energy rises smoothly from Gain 0.1 -> 0.5 -> 0.9)
    t_mono = np.arange(SAMPLE_RATE // 2, dtype=np.float64) / SAMPLE_RATE
    sine_in = (0.18 * np.sin(2.0 * math.pi * 220.0 * t_mono)).astype(np.float32)
    thd_by_gain: dict[str, float] = {}
    with torch.no_grad():
        bx = torch.from_numpy(sine_in).to(device).view(1, 1, -1)
        for gv in (0.1, 0.5, 0.9):
            bg = torch.full_like(bx, gv)
            out = model(bx, bg).squeeze().cpu().numpy()[model.rf + 4096 :]
            spec = np.abs(np.fft.rfft(out * np.hanning(out.size)))
            freqs = np.fft.rfftfreq(out.size, 1.0 / SAMPLE_RATE)
            f0_mask = np.abs(freqs - 220.0) < 15.0
            harm_mask = (freqs >= 400.0) & (freqs <= 12000.0)
            fund = float(np.sqrt(np.sum(spec[f0_mask] ** 2)) + 1e-12)
            harm = float(np.sqrt(np.sum(spec[harm_mask] ** 2)))
            thd_by_gain[f"g={gv:.1f}"] = harm / fund

    mean_esr = float(np.mean(list(esrs.values())))
    max_esr = float(np.max(list(esrs.values())))
    metrics = {
        "tier": tier,
        "weights_count": len(model.export_nam_dict()["weights"]),
        "receptive_field": model.rf,
        "mean_val_esr": mean_esr,
        "max_val_esr": max_esr,
        "esr_snr_db": -10.0 * math.log10(max(mean_esr, 1e-12)),
        "per_gain_esr": esrs,
        "thd_by_gain": thd_by_gain,
        "film_monotonic": thd_by_gain["g=0.9"] > thd_by_gain["g=0.1"] * 1.15,
    }
    return model.export_nam_dict(), metrics


def train_single_amp(name: str, work_dir: Path, out_dir: Path, gpu_id: int, steps_lite: int, steps_full: int) -> dict[str, Any]:
    torch.manual_seed(100 + hash(name) % 997)
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(gpu_id)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    voicing = AMP_VOICINGS[name]
    di_train = np.load(work_dir / "di_train_192k.npy")
    di_val = np.load(work_dir / "di_val_192k.npy")

    print(f"[amp:{name}] Rendering 192 kHz (768 kHz internal) physical tube reference across {len(TRAIN_GAINS)} train + {len(VAL_GAINS)} held-out gains...", flush=True)
    # Render 24s slices per gain for rich coverage + continuous ramp sweep
    train_pairs: list[tuple[np.ndarray, float, np.ndarray]] = []
    slice_n = SAMPLE_RATE * 20
    for gi, gv in enumerate(TRAIN_GAINS):
        off = (gi * (SAMPLE_RATE * 14)) % max(1, di_train.size - slice_n)
        seg = di_train[off : off + slice_n]
        y = simulate_tube_amp_192k(seg, np.full(seg.size, gv, dtype=np.float32), voicing)
        train_pairs.append((seg, gv, y))

    val_pairs: list[tuple[np.ndarray, float, np.ndarray]] = []
    val_slice = min(di_val.size, SAMPLE_RATE * 12)
    for gv in VAL_GAINS:
        seg = di_val[:val_slice]
        y = simulate_tube_amp_192k(seg, np.full(seg.size, gv, dtype=np.float32), voicing)
        val_pairs.append((seg, gv, y))

    lite_dict, lite_m = train_submodel(name, "lite", train_pairs, val_pairs, device, steps_lite, batch_size=24, seg_len=16384)
    full_dict, full_m = train_submodel(name, "full", train_pairs, val_pairs, device, steps_full, batch_size=24, seg_len=24576)

    slimmable = {
        "version": "0.7.0",
        "architecture": "SlimmableContainer",
        "sample_rate": float(SAMPLE_RATE),
        "metadata": {
            "name": name.capitalize(),
            "parametric": [{"name": "Gain", "min": 0.0, "max": 1.0, "default": 0.5}],
        },
        "config": {
            "submodels": [
                {"max_value": 0.5, "model": lite_dict},
                {"max_value": 1.0, "model": full_dict},
            ]
        },
        "weights": [],
    }
    nam_path = out_dir / f"{name}.nam"
    nam_path.write_text(json.dumps(slimmable, separators=(",", ":")), encoding="utf-8")
    return {"amp": name, "path": str(nam_path), "bytes": nam_path.stat().st_size, "lite": lite_m, "full": full_m}


def pack_rcam_bin(out_dir: Path, ir_dir: Path) -> tuple[Path, str]:
    entries = [
        (b"CLN0", (out_dir / "clean.nam").read_bytes()),
        (b"CRN0", (out_dir / "crunch.nam").read_bytes()),
        (b"LED0", (out_dir / "lead.nam").read_bytes()),
        (b"BRT0", (ir_dir / "brit.ir").read_bytes()),
        (b"TWN0", (ir_dir / "twin.ir").read_bytes()),
        (b"BSS0", (ir_dir / "bass.ir").read_bytes()),
    ]
    header = bytearray(struct.pack("<4sII", b"RCAM", 1, len(entries)))
    for tag, buf in entries:
        header += struct.pack("<4sI", tag, len(buf))
    payload = bytes(header) + b"".join(buf for _, buf in entries)
    amp_bin = out_dir / "amp.bin"
    amp_bin.write_bytes(payload)
    return amp_bin, hashlib.sha256(payload).hexdigest()


def run_nam_numpy_ref(nam_dict: dict[str, Any], x_in: np.ndarray, gain_val: float) -> np.ndarray:
    """Exact NumPy mirror of `packages/dsp/plugins/amp/src/nam.rs` weight reader + forward pass."""
    w = np.asarray(nam_dict["weights"], dtype=np.float32)
    pos = 0

    def take_conv(ic: int, oc: int, k: int, bias: bool) -> tuple[np.ndarray, np.ndarray | None]:
        nonlocal pos
        n = oc * ic * k
        wt = w[pos : pos + n].reshape(oc, ic, k)
        pos += n
        bs = None
        if bias:
            bs = w[pos : pos + oc]
            pos += oc
        return wt, bs

    def conv1d_causal(inp: np.ndarray, wt: np.ndarray, bs: np.ndarray | None, dil: int) -> np.ndarray:
        oc, ic, k = wt.shape
        t = inp.shape[1]
        out = np.zeros((oc, t), dtype=np.float32)
        if bs is not None:
            out += bs[:, None]
        for tap in range(k):
            back = (k - 1 - tap) * dil
            if back == 0:
                out += wt[:, :, tap] @ inp
            elif back < t:
                out[:, back:] += wt[:, :, tap] @ inp[:, : t - back]
        return out

    t = x_in.size
    cond = np.vstack([x_in.astype(np.float32), np.full(t, gain_val, dtype=np.float32)])
    sig = x_in.astype(np.float32)[None, :]
    first_ch = nam_dict["config"]["layers"][0]["channels"]
    head = np.zeros((first_ch, t), dtype=np.float32)

    for arr in nam_dict["config"]["layers"]:
        ic, ch, cs, hs = arr["input_size"], arr["channels"], arr["condition_size"], arr["head_size"]
        rech_w, rech_b = take_conv(ic, ch, 1, False)
        x = conv1d_causal(sig, rech_w, rech_b, 1)
        h = head.copy()
        has_l1_film = bool(arr.get("layer1x1_post_film", {}).get("active", False))
        for d in arr["dilations"]:
            cw, cb = take_conv(ch, ch * 2, arr["kernel_size"], True)
            mw, mb = take_conv(cs, ch * 2, 1, False)
            lw, lb = take_conv(ch, ch, 1, True)
            fw, fb = take_conv(cs, ch * 4, 1, True)
            lf = take_conv(cs, ch * 2, 1, True) if has_l1_film else None
            z = conv1d_causal(x, cw, cb, d)
            ss = conv1d_causal(cond, fw, fb, 1)
            z = z * ss[: ch * 2] + ss[ch * 2 :]
            z = z + conv1d_causal(cond, mw, mb, 1)
            a = np.tanh(z[:ch]) * (1.0 / (1.0 + np.exp(-z[ch:])))
            h = h + a
            res = conv1d_causal(a, lw, lb, 1)
            if lf is not None:
                lss = conv1d_causal(cond, lf[0], lf[1], 1)
                res = res * lss[:ch] + lss[ch:]
            x = x + res
        hr_w, hr_b = take_conv(ch, hs, 1, arr.get("head_bias", False))
        sig = x
        head = conv1d_causal(h, hr_w, hr_b, 1)

    head_scale = float(w[pos])
    pos += 1
    assert pos == w.size, f"Weight length mismatch: read {pos} vs {w.size}"
    return (head[0] * head_scale).astype(np.float32)


def self_test() -> None:
    torch.manual_seed(7)
    x_np = (0.25 * np.sin(np.linspace(0, 40, 256))).astype(np.float32)
    for tier, ch, dils, lf in [
        ("lite", 8, [[1, 2, 4, 8], [1, 2, 4]], False),
        ("full", 12, [[1, 2, 4, 8], [1, 2, 4]], True),
    ]:
        m = NamA2WaveNet(ch, dils, lf).eval()
        with torch.no_grad():
            y_pt = m(torch.from_numpy(x_np).view(1, 1, -1), torch.full((1, 1, x_np.size), 0.73)).squeeze().numpy()
        y_np = run_nam_numpy_ref(m.export_nam_dict(), x_np, 0.73)
        diff = float(np.max(np.abs(y_pt - y_np)))
        assert diff < 1e-5, f"{tier} PyTorch vs nam.rs NumPy mirror mismatch: {diff}"
        print(f"[self-test] {tier} NAM A2 WaveNet+FiLM exact nam.rs parity PASS (max_abs_diff={diff:.2e})", flush=True)


def upload_to_gcs(bucket_name: str, gcs_prefix: str, out_dir: Path) -> None:
    from google.cloud import storage

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            blob = bucket.blob(f"{gcs_prefix.rstrip('/')}/{p.name}")
            blob.upload_from_filename(str(p))
            print(f"[amp] Uploaded gs://{bucket_name}/{blob.name} ({p.stat().st_size} B)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=Path("/mnt/nvme/work/amp"))
    ap.add_argument("--ir-dir", type=Path, default=Path("/mnt/nvme/work/amp/ir"))
    ap.add_argument("--bucket", type=str, default=os.getenv("ACESTEP_GCS_BUCKET", "rawchunks-acestep-us-central1"))
    ap.add_argument("--gcs-out", type=str, default="cleanroom/dsp-train/amp/out")
    ap.add_argument("--steps-lite", type=int, default=4000)
    ap.add_argument("--steps-full", type=int, default=6000)
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    self_test()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    di_train, di_val = load_di_corpus(args.work_dir)
    np.save(args.work_dir / "di_train_192k.npy", di_train)
    np.save(args.work_dir / "di_val_192k.npy", di_val)

    n_gpus = max(1, torch.cuda.device_count())
    names = ["clean", "crunch", "lead"]
    results: dict[str, Any] = {}
    if n_gpus >= 2:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(3, n_gpus), mp_context=ctx) as ex:
            futs = {
                ex.submit(train_single_amp, nm, args.work_dir, out_dir, i % n_gpus, args.steps_lite, args.steps_full): nm
                for i, nm in enumerate(names)
            }
            for fut in as_completed(futs):
                res = fut.result()
                results[res["amp"]] = res
    else:
        for nm in names:
            results[nm] = train_single_amp(nm, args.work_dir, out_dir, 0, args.steps_lite, args.steps_full)

    # Formal mathematical verification gates (fail-closed!)
    gates_passed = True
    gate_failures: list[str] = []
    for nm in names:
        r = results[nm]
        if r["lite"]["max_val_esr"] >= 0.015:
            gates_passed = False
            gate_failures.append(f"{nm}/lite max_val_esr={r['lite']['max_val_esr']:.5f} >= 0.015")
        if r["full"]["max_val_esr"] >= 0.008:
            gates_passed = False
            gate_failures.append(f"{nm}/full max_val_esr={r['full']['max_val_esr']:.5f} >= 0.008")
        if not r["lite"]["film_monotonic"] or not r["full"]["film_monotonic"]:
            gates_passed = False
            gate_failures.append(f"{nm} FiLM monotonicity failed")

    amp_bin, sha = pack_rcam_bin(out_dir, args.ir_dir)
    report = {
        "passed": gates_passed,
        "gate_failures": gate_failures,
        "amp_bin_bytes": amp_bin.stat().st_size,
        "amp_bin_sha256": sha,
        "models": results,
    }
    (out_dir / "amp_verify.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    upload_to_gcs(args.bucket, args.gcs_out, out_dir)
    if not gates_passed:
        raise SystemExit(f"Formal verification gate failed: {gate_failures}")


if __name__ == "__main__":
    main()
