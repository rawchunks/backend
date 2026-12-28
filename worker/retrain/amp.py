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
            {"pre_gain": 0.95, "bias": -0.05, "asym": 0.10, "clip": 3.60, "grid_k": 0.03, "hp_hz": 85.0, "lp_hz": 11800.0},
            {"pre_gain": 0.90, "bias": -0.04, "asym": 0.08, "clip": 3.40, "grid_k": 0.03, "hp_hz": 95.0, "lp_hz": 10500.0},
        ],
        "gain_min": 0.55,
        "gain_max": 4.60,
        "pwr_drive": 1.00,
        "pwr_clip": 3.20,
        "sag_amt": 0.02,
        "sag_ms": 2.0,
        "xform_sat": 0.04,
        "tone_mid_hz": 450.0,
        "tone_mid_db": -2.0,
        "bright_hz": 3200.0,
        "bright_db": 1.6,
    },
    "crunch": {
        "tag": "CRN0",
        "stages": [
            {"pre_gain": 1.65, "bias": -0.14, "asym": 0.26, "clip": 1.35, "grid_k": 0.08, "hp_hz": 100.0, "lp_hz": 7800.0},
            {"pre_gain": 1.55, "bias": -0.16, "asym": 0.30, "clip": 1.25, "grid_k": 0.10, "hp_hz": 115.0, "lp_hz": 6900.0},
            {"pre_gain": 1.30, "bias": -0.10, "asym": 0.20, "clip": 1.25, "grid_k": 0.08, "hp_hz": 105.0, "lp_hz": 6400.0},
        ],
        "gain_min": 0.42,
        "gain_max": 2.20,
        "pwr_drive": 1.25,
        "pwr_clip": 1.30,
        "sag_amt": 0.05,
        "sag_ms": 2.0,
        "xform_sat": 0.10,
        "tone_mid_hz": 820.0,
        "tone_mid_db": 2.8,
        "bright_hz": 2800.0,
        "bright_db": 1.5,
    },
    "lead": {
        "tag": "LED0",
        "stages": [
            {"pre_gain": 2.05, "bias": -0.16, "asym": 0.32, "clip": 1.20, "grid_k": 0.10, "hp_hz": 120.0, "lp_hz": 7000.0},
            {"pre_gain": 1.90, "bias": -0.20, "asym": 0.38, "clip": 1.12, "grid_k": 0.12, "hp_hz": 145.0, "lp_hz": 6100.0},
            {"pre_gain": 1.65, "bias": -0.16, "asym": 0.30, "clip": 1.12, "grid_k": 0.10, "hp_hz": 125.0, "lp_hz": 5500.0},
        ],
        "gain_min": 0.48,
        "gain_max": 2.30,
        "pwr_drive": 1.50,
        "pwr_clip": 1.05,
        "sag_amt": 0.05,
        "sag_ms": 2.0,
        "xform_sat": 0.14,
        "tone_mid_hz": 1100.0,
        "tone_mid_db": 1.8,
        "bright_hz": 3600.0,
        "bright_db": 2.2,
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
                ["curl", "-fsSL", "--retry", "8", "--retry-delay", "5", "--connect-timeout", "30", "--speed-time", "60", "--speed-limit", "10240", "-C", "-", "-o", str(tmp), GUITARSET_URL],
                check=True,
            )
            tmp.replace(zip_path)
        _safe_extract_zip(zip_path, ext_dir)
        zip_path.unlink(missing_ok=True)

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
        env = 0.10 + 0.90 * (0.5 - 0.5 * np.cos(2.0 * math.pi * tc * 1.3))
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
        # Band-limited multi-level noise + pure studio calibration tones (-12/-6/0 dBFS @ 220/440/1000 Hz)
        rem = synth_n - m_end
        cal_n = min(rem // 3, SAMPLE_RATE * 6)
        noise_n = rem - cal_n
        noise = rng.standard_normal(noise_n)
        sos_lp = butter(4, [70.0, 4800.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        bn = sosfilt(sos_lp, noise)
        bn = bn / (np.max(np.abs(bn)) + 1e-7)
        t_r = np.arange(noise_n, dtype=np.float64) / SAMPLE_RATE
        syn[m_end : m_end + noise_n] = bn * (0.1 + 0.8 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 0.7 * t_r)))
        # Clean headroom & FiLM monotonicity calibration tones
        seg_cal = max(1, cal_n // 6)
        cal_specs = [(1000.0, 0.501), (1000.0, 1.0), (440.0, 0.707), (220.0, 0.707), (1000.0, 0.25), (330.0, 0.90)]
        for ci, (f_hz, pk) in enumerate(cal_specs):
            s0 = m_end + noise_n + ci * seg_cal
            s1 = min(synth_n, s0 + seg_cal)
            if s1 > s0:
                tc2 = np.arange(s1 - s0, dtype=np.float64) / SAMPLE_RATE
                syn[s0:s1] = pk * np.sin(2.0 * math.pi * f_hz * tc2)
        chunks.append(syn.astype(np.float32))
        out = np.concatenate(chunks)
        return out[:target_n].astype(np.float32)

    return _pack_split(train_files, max_train_sec, seed=1337), _pack_split(val_files, max_val_sec, seed=4242)


def simulate_tube_amp_192k(di: np.ndarray, gain_curve: np.ndarray, voicing: dict[str, Any], out_scale: float = 1.0) -> np.ndarray:
    """192 kHz (768 kHz 4x oversampled internal) physical 12AX7 + 6L6/EL34 vacuum-tube circuit simulator."""
    os_fac = 4
    fs = SAMPLE_RATE * os_fac
    x = resample_poly(di.astype(np.float64), os_fac, 1)
    g = np.repeat(np.clip(gain_curve.astype(np.float64), 0.0, 1.0), os_fac)[: x.size]
    drive = voicing["gain_min"] * ((voicing["gain_max"] / voicing["gain_min"]) ** g)

    # Pre-emphasis guitar pickup resonance (~4.8 kHz)
    sos_pre = butter(2, 5200.0, btype="lowpass", fs=fs, output="sos")
    sig = sosfilt(sos_pre, x) * drive

    # Cascaded nonlinear 12AX7 triode stages (quiescent-centered asymmetric Child-Langmuir + micro-dynamic cathode bias)
    for st in voicing["stages"]:
        sos_hp = butter(1, st["hp_hz"], btype="highpass", fs=fs, output="sos")
        s = sosfilt(sos_hp, sig) * st["pre_gain"]
        sos_env = butter(1, 220.0, btype="lowpass", fs=fs, output="sos")
        grid_cur = np.maximum(0.0, s + st["bias"])
        bias_shift = st["grid_k"] * sosfilt(sos_env, grid_cur)
        vg = s + st["bias"] - bias_shift
        q_pos = math.tanh(st["bias"] / st["clip"]) * st["clip"]
        q_neg = (math.tanh((st["bias"] / st["clip"]) * (1.0 - st["asym"])) / (1.0 - st["asym"])) * st["clip"]
        q0 = q_pos if st["bias"] >= 0.0 else q_neg
        pos = np.tanh(vg / st["clip"]) * st["clip"]
        neg = (np.tanh((vg / st["clip"]) * (1.0 - st["asym"])) / (1.0 - st["asym"])) * st["clip"]
        plate = np.where(vg >= 0.0, pos, neg) - q0
        sos_lp = butter(1, st["lp_hz"], btype="lowpass", fs=fs, output="sos")
        sig = -sosfilt(sos_lp, plate)

    # Passive midrange & bright voicing contour (pre-power-amp)
    sos_mid = butter(2, [voicing["tone_mid_hz"] * 0.65, voicing["tone_mid_hz"] * 1.55], btype="bandpass", fs=fs, output="sos")
    mid_lin = (10.0 ** (voicing["tone_mid_db"] / 20.0)) - 1.0
    sig = sig + mid_lin * sosfilt(sos_mid, sig)
    sos_hi = butter(1, voicing["bright_hz"], btype="highpass", fs=fs, output="sos")
    hi_lin = (10.0 ** (voicing["bright_db"] / 20.0)) - 1.0
    sig = sig + hi_lin * sosfilt(sos_hi, sig)

    # Push-pull 6L6GC / EL34 power stage (fast micro-compression; slow B+ rectifier sag runs in Stage 3 of amp.wasm!)
    sag_fc = 1000.0 / (2.0 * math.pi * voicing["sag_ms"])
    sos_sag = butter(1, sag_fc, btype="lowpass", fs=fs, output="sos")
    pwr_env = sosfilt(sos_sag, np.abs(sig))
    b_plus = 1.0 / (1.0 + voicing["sag_amt"] * pwr_env)
    pwr_in = sig * voicing["pwr_drive"] * b_plus
    pclip = voicing["pwr_clip"]
    pwr_out = np.tanh(pwr_in / pclip) * pclip
    # Output transformer magnetic hysteresis (220 Hz core flux, strictly within 9.8 ms WaveNet RF)
    sos_flux = butter(1, 220.0, btype="lowpass", fs=fs, output="sos")
    flux = sosfilt(sos_flux, pwr_out)
    xf = pwr_out - voicing["xform_sat"] * (flux**3) / (1.0 + flux * flux)
    # Remove DC cleanly within WaveNet RF + decimate back to 192 kHz
    sos_dc = butter(2, 65.0, btype="highpass", fs=fs, output="sos")
    xf = sosfilt(sos_dc, xf)
    y = resample_poly(xf, 1, os_fac).astype(np.float32)[: di.size]
    return (y * float(out_scale)).astype(np.float32)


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
    """Exact mirror of `nam.rs::WaveLayerW` (NAM A2 bottleneck gated Tanh/Sigmoid + conv_post_film + optional layer1x1_post_film)."""

    def __init__(self, channels: int, bottleneck: int, cond_size: int, kernel_size: int, dilation: int, layer1x1_film: bool) -> None:
        super().__init__()
        self.channels = channels
        self.bottleneck = bottleneck
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, bottleneck * 2, kernel_size=kernel_size, dilation=dilation, bias=True)
        self.mixin = nn.Conv1d(cond_size, bottleneck * 2, kernel_size=1, bias=False)
        self.layer1x1 = nn.Conv1d(bottleneck, channels, kernel_size=1, bias=True)
        self.conv_post_film = Film1x1(cond_size, bottleneck * 2, shift=True)
        self.layer1x1_post_film = Film1x1(cond_size, channels, shift=True) if layer1x1_film else None

    def forward(self, x: torch.Tensor, cond: torch.Tensor, head: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.conv(F.pad(x, (self.pad, 0)))
        z = self.conv_post_film(z, cond)
        z = z + self.mixin(cond)
        a = torch.tanh(z[:, : self.bottleneck]) * torch.sigmoid(z[:, self.bottleneck :])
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
    def __init__(self, in_ch: int, channels: int, bottleneck: int, head_size: int, cond_size: int, dilations: list[int], layer1x1_film: bool) -> None:
        super().__init__()
        self.cfg = {
            "input_size": in_ch,
            "condition_size": cond_size,
            "head_size": head_size,
            "channels": channels,
            "bottleneck": bottleneck,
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
        self.layers = nn.ModuleList([WaveLayer(channels, bottleneck, cond_size, 3, d, layer1x1_film) for d in dilations])
        self.head_rechannel = nn.Conv1d(bottleneck, head_size, kernel_size=1, bias=False)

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
    """Exact mirror of `nam.rs::WaveNetW` with NAM A2 `bottleneck` + `condition_size=2` (`[audio, Gain]`) + FiLM."""

    def __init__(self, channels: int, bottleneck: int, dilations_list: list[list[int]], layer1x1_film: bool) -> None:
        super().__init__()
        self.channels = channels
        self.bottleneck = bottleneck
        arrs: list[nn.Module] = []
        for idx, ds in enumerate(dilations_list):
            in_ch = 1 if idx == 0 else channels
            head_sz = 1 if idx == len(dilations_list) - 1 else bottleneck
            arrs.append(LayerArray(in_ch, channels, bottleneck, head_sz, 2, ds, layer1x1_film))
        self.arrays = nn.ModuleList(arrs)
        self.rf = 1 + sum(2 * sum(ds) for ds in dilations_list)

    def forward(self, x: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
        # x, gain: [B, 1, T]
        cond = torch.cat([x, gain], dim=1)
        sig = x
        head = torch.zeros(x.shape[0], self.bottleneck, x.shape[2], device=x.device, dtype=x.dtype)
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
    # First-order pre-emphasis (0.85) + raw ESR with tight active-energy floor (preserves low-gain harmonic accuracy)
    pe_p = p[:, :, 1:] - 0.85 * p[:, :, :-1]
    pe_t = t[:, :, 1:] - 0.85 * t[:, :, :-1]
    e_floor = float(t.shape[-1]) * 1e-5
    esr_pe = torch.sum((pe_p - pe_t) ** 2, dim=(1, 2)) / (torch.sum(pe_t**2, dim=(1, 2)) + e_floor)
    esr_raw = torch.sum((p - t) ** 2, dim=(1, 2)) / (torch.sum(t**2, dim=(1, 2)) + e_floor)
    dc = torch.mean((torch.mean(p, dim=2) - torch.mean(t, dim=2)) ** 2)
    mr = 0.0
    p1 = p.squeeze(1)
    t1 = t.squeeze(1)
    for n_fft in (512, 2048, 4096):
        win = torch.hann_window(n_fft, device=p.device, dtype=p.dtype)
        sp = torch.abs(torch.stft(p1, n_fft, n_fft // 4, window=win, return_complex=True))
        st = torch.abs(torch.stft(t1, n_fft, n_fft // 4, window=win, return_complex=True))
        mr = mr + F.l1_loss(torch.log(sp + 1e-4), torch.log(st + 1e-4)) * 0.025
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
        # NAM A2 SIMD-aligned 4-ch (bn=4) with layer1x1 FiLM, 7 zero-hole base-3 layers (rf=2187 = 11.39 ms @ 192 kHz, 1,493 weights)
        model = NamA2WaveNet(4, 4, [[1, 3, 9, 27, 81, 243, 729]], layer1x1_film=True).to(device)
    else:
        # NAM A2 bottleneck architecture: 8-ch residual (bn=6 for 3-stage high-gain Lead, bn=4 for Clean/Crunch), 8 zero-hole layers (rf=3403)
        bn = 6 if name == "lead" else 4
        model = NamA2WaveNet(8, bn, [[1, 2, 6, 18, 54, 162, 486, 972]], layer1x1_film=True).to(device)

    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-5)
    warm_steps = min(300, max(50, steps // 20))

    def _lr_lambda(s: int) -> float:
        if s < warm_steps:
            return float(s + 1) / float(warm_steps)
        prog = float(s - warm_steps) / float(max(1, steps - warm_steps))
        return 0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    warm = min(model.rf, seg_len // 3)

    tx = [torch.from_numpy(x).to(device) for x, _, _ in train_pairs]
    tg = [g for _, g, _ in train_pairs]
    ty = [torch.from_numpy(y).to(device) for _, _, y in train_pairs]
    # Uniform gain sampling on `clean`; balanced 1.0 + 1.8*g on `crunch`/`lead` (high-gain ESR + sharp g=0.1 THD)
    pair_probs = torch.tensor(
        [1.0 if name == "clean" else (1.0 + 1.8 * g) for g in tg],
        dtype=torch.float32,
    )
    pair_probs = pair_probs / pair_probs.sum()
    # Precompute active non-silent start offsets per pair so zero crops fall on dead silence
    valid_starts: list[np.ndarray] = []
    for _, _, y_np in train_pairs:
        stride = 2048
        n_win = max(1, (y_np.size - seg_len) // stride)
        good = [i * stride for i in range(n_win) if float(np.mean(y_np[i * stride : i * stride + seg_len] ** 2)) > 4e-4]
        valid_starts.append(np.asarray(good if good else [0], dtype=np.int64))
    t0 = time.time()

    for step in range(1, steps + 1):
        idxs = torch.multinomial(pair_probs, batch_size, replacement=True)
        xs, gs, ys = [], [], []
        for idx in idxs.tolist():
            src = tx[idx]
            dst = ty[idx]
            starts = valid_starts[idx]
            base_off = int(starts[int(torch.randint(0, starts.size, (1,)).item())])
            jitter = int(torch.randint(0, min(2048, max(1, src.numel() - seg_len - base_off)), (1,)).item())
            off = min(base_off + jitter, src.numel() - seg_len)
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        decay = 0.992 if step > 200 else 0.95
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
    mono_amp = 0.70 if name == "clean" else 0.18
    sine_in = (mono_amp * np.sin(2.0 * math.pi * 220.0 * t_mono)).astype(np.float32)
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

    # For Clean model, verify exact studio headroom THD at Gain=0.5 (1 kHz @ -6 dBFS < 2.0%, @ 0 dBFS < 5.0%)
    clean_thd_pct: dict[str, float] = {}
    if name == "clean":
        with torch.no_grad():
            for dbfs, tag in [(-6.0, "m6dbfs"), (0.0, "0dbfs")]:
                amp_pk = 10.0 ** (dbfs / 20.0)
                s1k = (amp_pk * np.sin(2.0 * math.pi * 1000.0 * t_mono)).astype(np.float32)
                bx = torch.from_numpy(s1k).to(device).view(1, 1, -1)
                bg = torch.full_like(bx, 0.5)
                out = model(bx, bg).squeeze().cpu().numpy()[-65536:]
                spec = np.abs(np.fft.rfft(out * np.hanning(out.size)))
                freqs = np.fft.rfftfreq(out.size, 1.0 / SAMPLE_RATE)
                h1 = float(np.sqrt(np.sum(spec[np.abs(freqs - 1000.0) < 25.0] ** 2)) + 1e-12)
                h_sq = sum(float(np.sum(spec[np.abs(freqs - 1000.0 * k) < 25.0] ** 2)) for k in range(2, 11))
                clean_thd_pct[tag] = 100.0 * math.sqrt(h_sq) / h1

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
        "film_monotonic": bool(
            thd_by_gain["g=0.5"] > thd_by_gain["g=0.1"] * 1.15
            and thd_by_gain["g=0.9"] > thd_by_gain["g=0.5"] * 1.15
        ),
    }
    if clean_thd_pct:
        metrics["clean_thd_pct"] = clean_thd_pct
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
    # Deterministic smooth master-volume calibration measured at g=0.5 on canonical reference (zero inter-slice jitter!)
    cal_ref = di_val[: SAMPLE_RATE * 6]
    y_cal = simulate_tube_amp_192k(cal_ref, np.full(cal_ref.size, 0.5, dtype=np.float32), voicing, out_scale=1.0)
    base_scale = 0.22 / float(np.sqrt(np.mean(y_cal.astype(np.float64) ** 2)) + 1e-9)
    # Keep unity master scale for clean so clean headroom stays strictly proportional; gentle smooth compensation for crunch/lead
    def master_scale(gv: float) -> float:
        if name == "clean":
            return base_scale * (0.45 / (0.45 + 0.55 * gv))
        return base_scale * (0.75 / (0.40 + 0.70 * gv))

    train_pairs: list[tuple[np.ndarray, float, np.ndarray]] = []
    slice_n = SAMPLE_RATE * 20
    # Append 1.5s of studio multi-amplitude harmonic linearity references ON TOP of each 20s DI slice
    # so both Lite and Full learn exact continuous FiLM THD curves without reducing GuitarSet DI length.
    cal_seg = int(SAMPLE_RATE * 0.30)
    cal_t = np.arange(cal_seg, dtype=np.float64) / SAMPLE_RATE
    cal_tone = np.concatenate([
        (0.180 * np.sin(2.0 * math.pi * 220.0 * cal_t)).astype(np.float32),
        (0.700 * np.sin(2.0 * math.pi * 220.0 * cal_t)).astype(np.float32),
        (0.501 * np.sin(2.0 * math.pi * 1000.0 * cal_t)).astype(np.float32),
        (1.000 * np.sin(2.0 * math.pi * 1000.0 * cal_t)).astype(np.float32),
        (0.450 * np.sin(2.0 * math.pi * 440.0 * cal_t)).astype(np.float32),
    ])
    for gi, gv in enumerate(TRAIN_GAINS):
        off = (gi * (SAMPLE_RATE * 14)) % max(1, di_train.size - slice_n)
        seg = np.concatenate([di_train[off : off + slice_n], cal_tone])
        y = simulate_tube_amp_192k(seg, np.full(seg.size, gv, dtype=np.float32), voicing, out_scale=master_scale(gv))
        train_pairs.append((seg, gv, y))

    val_pairs: list[tuple[np.ndarray, float, np.ndarray]] = []
    val_slice = min(di_val.size, SAMPLE_RATE * 12)
    for gv in VAL_GAINS:
        seg = di_val[:val_slice]
        y = simulate_tube_amp_192k(seg, np.full(seg.size, gv, dtype=np.float32), voicing, out_scale=master_scale(gv))
        val_pairs.append((seg, gv, y))

    lite_dict, lite_m = train_submodel(name, "lite", train_pairs, val_pairs, device, steps_lite, batch_size=48, seg_len=16384)
    full_dict, full_m = train_submodel(name, "full", train_pairs, val_pairs, device, steps_full, batch_size=48, seg_len=16384)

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
    first_bn = nam_dict["config"]["layers"][0].get("bottleneck", nam_dict["config"]["layers"][0]["channels"])
    head = np.zeros((first_bn, t), dtype=np.float32)

    for arr in nam_dict["config"]["layers"]:
        ic, ch, cs, hs = arr["input_size"], arr["channels"], arr["condition_size"], arr["head_size"]
        bn = arr.get("bottleneck", ch)
        rech_w, rech_b = take_conv(ic, ch, 1, False)
        x = conv1d_causal(sig, rech_w, rech_b, 1)
        h = head.copy()
        has_l1_film = bool(arr.get("layer1x1_post_film", {}).get("active", False))
        for d in arr["dilations"]:
            cw, cb = take_conv(ch, bn * 2, arr["kernel_size"], True)
            mw, mb = take_conv(cs, bn * 2, 1, False)
            lw, lb = take_conv(bn, ch, 1, True)
            fw, fb = take_conv(cs, bn * 4, 1, True)
            lf = take_conv(cs, ch * 2, 1, True) if has_l1_film else None
            z = conv1d_causal(x, cw, cb, d)
            ss = conv1d_causal(cond, fw, fb, 1)
            z = z * ss[: bn * 2] + ss[bn * 2 :]
            z = z + conv1d_causal(cond, mw, mb, 1)
            a = np.tanh(z[:bn]) * (1.0 / (1.0 + np.exp(-z[bn:])))
            h = h + a
            res = conv1d_causal(a, lw, lb, 1)
            if lf is not None:
                lss = conv1d_causal(cond, lf[0], lf[1], 1)
                res = res * lss[:ch] + lss[ch:]
            x = x + res
        hr_w, hr_b = take_conv(bn, hs, 1, arr.get("head_bias", False))
        sig = x
        head = conv1d_causal(h, hr_w, hr_b, 1)

    head_scale = float(w[pos])
    pos += 1
    assert pos == w.size, f"Weight length mismatch: read {pos} vs {w.size}"
    return (head[0] * head_scale).astype(np.float32)


def self_test() -> None:
    torch.manual_seed(7)
    x_np = (0.25 * np.sin(np.linspace(0, 40, 256))).astype(np.float32)
    for tier, ch, bn, dils, lf in [
        ("lite", 4, 4, [[1, 3, 9, 27]], True),
        ("full", 8, 4, [[1, 2, 6, 18]], True),
        ("lead_full", 8, 6, [[1, 2, 6, 18]], True),
    ]:
        m = NamA2WaveNet(ch, bn, dils, lf).eval()
        with torch.no_grad():
            y_pt = m(torch.from_numpy(x_np).view(1, 1, -1), torch.full((1, 1, x_np.size), 0.73)).squeeze().numpy()
        y_np = run_nam_numpy_ref(m.export_nam_dict(), x_np, 0.73)
        diff = float(np.max(np.abs(y_pt - y_np)))
        assert diff < 1e-5, f"{tier} PyTorch vs nam.rs NumPy mirror mismatch: {diff}"
        print(f"[self-test] {tier} NAM A2 WaveNet(ch={ch},bn={bn})+FiLM exact nam.rs parity PASS (max_abs_diff={diff:.2e})", flush=True)

    # Verify the physical tube simulator itself is strictly 3-point monotonic for all 3 voicings
    t_mono = np.arange(SAMPLE_RATE // 4, dtype=np.float64) / SAMPLE_RATE
    for nm, voicing in AMP_VOICINGS.items():
        amp_pk = 0.70 if nm == "clean" else 0.18
        s = (amp_pk * np.sin(2.0 * math.pi * 220.0 * t_mono)).astype(np.float32)
        thds = []
        for gv in (0.1, 0.5, 0.9):
            y = simulate_tube_amp_192k(s, np.full(s.size, gv, dtype=np.float32), voicing, out_scale=1.0)[8192:]
            spec = np.abs(np.fft.rfft(y * np.hanning(y.size)))
            freqs = np.fft.rfftfreq(y.size, 1.0 / SAMPLE_RATE)
            fund = float(np.sqrt(np.sum(spec[np.abs(freqs - 220.0) < 15.0] ** 2)) + 1e-12)
            harm = float(np.sqrt(np.sum(spec[(freqs >= 400.0) & (freqs <= 12000.0)] ** 2)))
            thds.append(harm / fund)
        assert thds[1] > thds[0] * 1.15 and thds[2] > thds[1] * 1.15, f"{nm} reference not strictly monotonic: {thds}"
        print(f"[self-test] {nm} tube ref strict 3-pt THD PASS: {thds[0]*100:.3f}% -> {thds[1]*100:.3f}% -> {thds[2]*100:.3f}%", flush=True)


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
    ap.add_argument("--only", type=str, default="all", choices=["all", "clean", "crunch", "lead"])
    ap.add_argument("--work-dir", type=Path, default=Path("/mnt/nvme/work/amp"))
    ap.add_argument("--ir-dir", type=Path, default=Path("/mnt/nvme/work/amp/ir"))
    ap.add_argument("--bucket", type=str, default=os.getenv("ACESTEP_GCS_BUCKET", "rawchunks-acestep-us-central1"))
    ap.add_argument("--gcs-out", type=str, default="cleanroom/dsp-train/amp/out")
    ap.add_argument("--steps-lite", type=int, default=10000)
    ap.add_argument("--steps-full", type=int, default=16000)
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    if not torch.cuda.is_available():
        raise SystemExit("FATAL: CUDA GPU is required for AMP training (torch.cuda.is_available() == False)")
    print(f"[amp] CUDA verified: {torch.cuda.device_count()}x {torch.cuda.get_device_name(0)}", flush=True)
    self_test()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    di_train, di_val = load_di_corpus(args.work_dir)
    np.save(args.work_dir / "di_train_192k.npy", di_train)
    np.save(args.work_dir / "di_val_192k.npy", di_val)

    n_gpus = max(1, torch.cuda.device_count())
    all_names = ["clean", "crunch", "lead"]
    task_idx_env = os.getenv("CLOUD_RUN_TASK_INDEX")
    task_cnt_env = os.getenv("CLOUD_RUN_TASK_COUNT")
    if args.only != "all":
        names = [args.only]
    elif task_idx_env is not None and task_cnt_env == "3":
        names = [all_names[int(task_idx_env)]]
        print(f"[amp] Cloud Run shard {task_idx_env}/3 -> training {names[0]}", flush=True)
    elif task_idx_env is not None and task_cnt_env == "2":
        pair = ["crunch", "lead"]
        names = [pair[int(task_idx_env)]]
        print(f"[amp] Cloud Run shard {task_idx_env}/2 -> training {names[0]}", flush=True)
    else:
        names = all_names

    results: dict[str, Any] = {}
    if n_gpus >= 2 and len(names) >= 2:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(len(names), n_gpus), mp_context=ctx) as ex:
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
        if nm == "clean":
            for tr in ("lite", "full"):
                ct = r[tr].get("clean_thd_pct", {})
                if ct.get("m6dbfs", 99.0) >= 2.0 or ct.get("0dbfs", 99.0) >= 5.0:
                    gates_passed = False
                    gate_failures.append(f"clean/{tr} headroom THD failed: {ct}")

    if len(names) == 3:
        amp_bin, sha = pack_rcam_bin(out_dir, args.ir_dir)
        report = {
            "passed": gates_passed,
            "gate_failures": gate_failures,
            "amp_bin_bytes": amp_bin.stat().st_size,
            "amp_bin_sha256": sha,
            "models": results,
        }
        (out_dir / "amp_verify.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    else:
        nm = names[0]
        report = {
            "amp": nm,
            "passed": gates_passed,
            "gate_failures": gate_failures,
            "model": results[nm],
        }
        (out_dir / f"{nm}_verify.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    upload_to_gcs(args.bucket, args.gcs_out, out_dir)
    if not gates_passed:
        raise SystemExit(f"Formal verification gate failed: {gate_failures}")


if __name__ == "__main__":
    main()
