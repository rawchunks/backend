"""Frontier 2-Phase HSVCReferenceEncoder (`ref_enc.pth`) trainer on commercial-clean HSVC-Base-48k.

Trains the ~2.4M-parameter dilated SE-ResNet1D + cross-attention timbre encoder against a frozen
commercial-clean `HSVCGenerator` over 30,000 steps with zero GCS FUSE startup stall:
  - Phase 1 (15,000 steps): Direct timbre distillation (`global_emb` SmoothL1 + cosine + `proto_values`
    SmoothL1) with random `±6 dB` gain & random crop augmentation on 4.0s reference audio.
  - Phase 2 (15,000 steps): Joint timbre distillation + cross-utterance `HSVCLoss` 48 kHz waveform
    reconstruction through the frozen `HSVCGenerator` (`ref_timbre=(pred_g, pred_p)`, sampling a
    distinct utterance from the SAME speaker) for perceptual timbre/formant/air perfection.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import random
import signal
import threading
import time
from typing import Any, Mapping, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from audio import read_audio, resample_audio

from hsvc.vc.model import HSVCConfig, HSVCGenerator
from hsvc.vc.prepare import feat_path_for
from hsvc.vc.pretrain import linear_upsample_content, load_content_50hz
from hsvc.vc.speaker_encoder import HSVCReferenceEncoder, HSVCReferenceEncoderConfig
from hsvc.vocoder.losses import HSVCLoss

_STOP_REQUESTED = threading.Event()

REFENC_QUALITY_GATES: dict[str, tuple[str, float]] = {
    "f0_corr": ("ge", 0.85),
    "speaker_sim": ("ge", 0.85),
    "mcd_db": ("le", 7.5),
}


def install_stop_signal_handlers() -> threading.Event:
    """Install SIGTERM/SIGINT handlers setting `_STOP_REQUESTED` for instant preemption flush."""
    _STOP_REQUESTED.clear()

    def _on_signal(signum: int, _frame: Any) -> None:
        print(f"[ref_enc] Received signal {signum}; flushing preemption checkpoint...", flush=True)
        _STOP_REQUESTED.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError) as exc:
            print(f"[ref_enc] Skipping signal handler for {sig}: {exc}", flush=True)
    return _STOP_REQUESTED


def _active_frame_mask(
    wav: np.ndarray,
    *,
    n_fft: int = 2048,
    hop: int = 480,
) -> np.ndarray:
    """Boolean mask selecting active (non-silent) analysis frames matching `_compute_mfcc_matrix` framing."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    peak_rms = float(np.max(rms)) if rms.size else 0.0
    mask = rms >= max(1e-4, 0.02 * peak_rms)
    if int(np.sum(mask)) < 2:
        return np.ones(rms.shape[0], dtype=bool)
    return mask


def _compute_mfcc_matrix(
    wav: np.ndarray,
    sr: int = 48000,
    *,
    n_fft: int = 2048,
    hop: int = 480,
    n_mels: int = 40,
    n_mfcc: int = 13,
) -> np.ndarray:
    """Compute SPTK-calibrated pure-NumPy 13-dim log-amplitude mel-cepstrum `[T, n_mfcc]`."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size), mode="constant")
    win = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * win
    mag = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    lo_mel = 2595.0 * np.log10(1.0 + 40.0 / 700.0)
    hi_mel = 2595.0 * np.log10(1.0 + min(float(sr) * 0.48, 16000.0) / 700.0)
    hz_pts = 700.0 * (10.0 ** (np.linspace(lo_mel, hi_mel, n_mels + 2) / 2595.0) - 1.0)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float64)
    for m in range(n_mels):
        lo, c, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        w = np.maximum(0.0, np.minimum((freqs - lo) / max(c - lo, 1e-6), (hi - freqs) / max(hi - c, 1e-6)))
        s = float(w.sum())
        if s <= 0.0:
            w[int(np.argmin(np.abs(freqs - c)))] = 1.0
            s = 1.0
        fb[m] = w / s
    log_mel = np.log(np.maximum(mag @ fb.T, 1e-7))
    n_idx = np.arange(n_mels, dtype=np.float64)[None, :]
    k_idx = np.arange(n_mfcc, dtype=np.float64)[:, None]
    dct_mat = (2.0 / float(n_mels)) * np.cos(np.pi * (n_idx + 0.5) * k_idx / float(n_mels))
    dct_mat[0] *= 0.5
    return (log_mel @ dct_mat.T).astype(np.float32)


def compute_mcd_db(ref_wav: np.ndarray, gen_wav: np.ndarray, sr: int = 48000) -> float:
    """Compute SPTK-calibrated active-frame Mel-Cepstral Distortion (dB) over `c1..c12`."""
    r = np.asarray(ref_wav, dtype=np.float32).reshape(-1)
    g = np.asarray(gen_wav, dtype=np.float32).reshape(-1)
    n = min(int(r.size), int(g.size))
    if n < 2048:
        return float("nan")
    c_ref = _compute_mfcc_matrix(r[:n], sr=sr)[:, 1:]
    c_gen = _compute_mfcc_matrix(g[:n], sr=sr)[:, 1:]
    mask = _active_frame_mask(r[:n])
    t_min = min(c_ref.shape[0], c_gen.shape[0], mask.shape[0])
    if t_min == 0:
        return float("nan")
    active = mask[:t_min]
    diff = c_ref[:t_min][active].astype(np.float64) - c_gen[:t_min][active].astype(np.float64)
    dist = np.sqrt(np.sum(diff * diff, axis=1))
    return float((10.0 / math.log(10.0)) * math.sqrt(2.0) * float(np.mean(dist)))


def compute_cepstral_speaker_sim(ref_wav: np.ndarray, gen_wav: np.ndarray, sr: int = 48000) -> float:
    """Compute cosine similarity between long-term active-frame mel-cepstral profiles (`c1..c12`)."""
    r = np.asarray(ref_wav, dtype=np.float32).reshape(-1)
    g = np.asarray(gen_wav, dtype=np.float32).reshape(-1)
    n = min(int(r.size), int(g.size))
    if n < 2048:
        return float("nan")
    c_ref = _compute_mfcc_matrix(r[:n], sr=sr)[:, 1:]
    c_gen = _compute_mfcc_matrix(g[:n], sr=sr)[:, 1:]
    mask = _active_frame_mask(r[:n])
    t_min = min(c_ref.shape[0], c_gen.shape[0], mask.shape[0])
    if t_min == 0:
        return float("nan")
    active = mask[:t_min]
    r_prof = np.mean(c_ref[:t_min][active].astype(np.float64), axis=0)
    g_prof = np.mean(c_gen[:t_min][active].astype(np.float64), axis=0)
    denom = float(np.linalg.norm(r_prof) * np.linalg.norm(g_prof))
    return float(np.clip(float(np.dot(r_prof, g_prof)) / denom, -1.0, 1.0)) if denom > 1e-9 else 0.0


def _estimate_f0_yin(
    wav: np.ndarray,
    sr: int = 48000,
    *,
    hop: int = 480,
    win_len: int = 2048,
    fmin: float = 55.0,
    fmax: float = 1100.0,
    threshold: float = 0.12,
) -> np.ndarray:
    """Estimate framewise F0 (Hz) via center-padded vectorized YIN CMNDF with parabolic interpolation."""
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if x.size < win_len:
        x = np.pad(x, (0, win_len - x.size), mode="constant")
    pad = (win_len - hop) // 2
    xp = np.pad(x, (pad, pad), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(xp, win_len)[::hop]
    min_lag = max(2, int(math.floor(float(sr) / float(fmax))))
    max_lag = min(win_len // 2 - 1, int(math.ceil(float(sr) / float(fmin))))
    if max_lag <= min_lag:
        return np.zeros(frames.shape[0], dtype=np.float32)
    integ_len = win_len - max_lag
    n_fft = 1 << (win_len + integ_len - 1).bit_length()
    x2 = frames * frames
    cs = np.concatenate([np.zeros((frames.shape[0], 1), dtype=np.float64), np.cumsum(x2, axis=1)], axis=1)
    e0 = cs[:, integ_len : integ_len + 1]
    taus = np.arange(0, max_lag + 1)
    e_tau = cs[:, taus + integ_len] - cs[:, taus]
    spec_a = np.fft.rfft(frames[:, :integ_len], n=n_fft, axis=1)
    spec_b = np.fft.rfft(frames, n=n_fft, axis=1)
    r_tau = np.fft.irfft(np.conj(spec_a) * spec_b, n=n_fft, axis=1)[:, : max_lag + 1]
    d = np.maximum(0.0, e0 + e_tau - 2.0 * r_tau)
    cmndf = np.ones_like(d)
    running = np.cumsum(d[:, 1:], axis=1)
    idx = np.arange(1, max_lag + 1, dtype=np.float64)[None, :]
    cmndf[:, 1:] = d[:, 1:] * idx / np.maximum(running, 1e-12)

    frame_rms = np.sqrt(e0[:, 0] / float(integ_len))
    rms_floor = max(1e-3, 0.03 * float(np.max(frame_rms))) if frame_rms.size else 1e-3
    f0_out = np.zeros(frames.shape[0], dtype=np.float32)
    for fi in range(frames.shape[0]):
        if frame_rms[fi] < rms_floor:
            continue
        seg = cmndf[fi, min_lag : max_lag + 1]
        below = np.flatnonzero(seg < threshold)
        if below.size == 0:
            continue
        k = int(below[0])
        while k + 1 < seg.size and seg[k + 1] < seg[k]:
            k += 1
        tau = min_lag + k
        if min_lag < tau < max_lag:
            s0, s1, s2 = cmndf[fi, tau - 1], cmndf[fi, tau], cmndf[fi, tau + 1]
            denom = 2.0 * (s0 - 2.0 * s1 + s2)
            delta = (s0 - s2) / denom if abs(denom) > 1e-12 else 0.0
            tau_f = float(tau) + float(np.clip(delta, -0.5, 0.5))
        else:
            tau_f = float(tau)
        f0_out[fi] = float(sr) / tau_f
    return f0_out


def compute_f0_corr(
    ref_wav: np.ndarray,
    gen_wav: np.ndarray,
    sr: int = 48000,
    *,
    ref_f0: Optional[np.ndarray] = None,
) -> float:
    """Compute log-F0 Pearson correlation between reference and synthesized audio on mutually voiced frames."""
    r = np.asarray(ref_wav, dtype=np.float32).reshape(-1)
    g = np.asarray(gen_wav, dtype=np.float32).reshape(-1)
    n = min(int(r.size), int(g.size))
    if n < 2048:
        return float("nan")
    f0_g = _estimate_f0_yin(g[:n], sr=sr)
    if ref_f0 is not None:
        f0_r = np.asarray(ref_f0, dtype=np.float32).reshape(-1)
    else:
        f0_r = _estimate_f0_yin(r[:n], sr=sr)
    t_min = min(f0_r.size, f0_g.size)
    if t_min < 2:
        return float("nan")
    r_v = f0_r[:t_min].astype(np.float64)
    g_v = f0_g[:t_min].astype(np.float64)
    voiced = (r_v >= 50.0) & (g_v >= 50.0)
    if int(np.sum(voiced)) < 2:
        return 0.0
    lr = np.log2(r_v[voiced])
    lg = np.log2(g_v[voiced])
    lr_c = lr - float(np.mean(lr))
    lg_c = lg - float(np.mean(lg))
    denom = float(np.linalg.norm(lr_c) * np.linalg.norm(lg_c))
    if denom < 1e-9:
        return 1.0 if float(np.max(np.abs(lr - lg))) < 0.1 else 0.0
    return float(np.clip(float(np.dot(lr_c, lg_c)) / denom, -1.0, 1.0))


def compute_acoustic_quality_metrics(
    ref_wav: np.ndarray,
    gen_wav: np.ndarray,
    sr: int = 48000,
    *,
    ref_f0: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Compute SPTK-calibrated MCD (dB), active-frame cepstral speaker similarity, and YIN log-F0 correlation."""
    mcd = compute_mcd_db(ref_wav, gen_wav, sr=sr)
    sim = compute_cepstral_speaker_sim(ref_wav, gen_wav, sr=sr)
    f0c = compute_f0_corr(ref_wav, gen_wav, sr=sr, ref_f0=ref_f0)
    return {
        "mcd_db": round(mcd, 4) if math.isfinite(mcd) else float("nan"),
        "speaker_sim": round(sim, 5) if math.isfinite(sim) else float("nan"),
        "f0_corr": round(f0c, 5) if math.isfinite(f0c) else float("nan"),
    }


def verify_refenc_quality_gates(
    metrics: Mapping[str, float],
    gates: Mapping[str, tuple[str, float]] = REFENC_QUALITY_GATES,
) -> dict[str, Any]:
    """Fail-closed quality gate verifier blocking `/latest/` promotion on sub-par RefEnc metrics."""
    failures: list[str] = []
    details: dict[str, dict[str, Any]] = {}
    for name, (op, thresh) in gates.items():
        raw = metrics.get(name)
        if raw is None or not math.isfinite(float(raw)):
            failures.append(f"{name}=MISSING/NaN (need {op} {thresh})")
            details[name] = {"value": None, "op": op, "threshold": float(thresh), "passed": False}
            continue
        val = float(raw)
        ok = (val >= float(thresh)) if op == "ge" else (val <= float(thresh))
        details[name] = {"value": round(val, 6), "op": op, "threshold": float(thresh), "passed": ok}
        if not ok:
            failures.append(f"{name}={val:.4f} failed {op} {float(thresh):.4f}")
    if failures:
        raise RuntimeError(
            "HSVC RefEnc quality promotion gate FAILED (refusing /latest/ publish): " + "; ".join(failures)
        )
    return {"passed": True, "gates": details}


def evaluate_reference_encoder(
    enc: HSVCReferenceEncoder,
    gen: HSVCGenerator,
    manifest_path: Path,
    feat_dir: Path,
    speaker_map: dict[str, int],
    *,
    device: str = "cpu",
    max_clips: int = 16,
    target_frames: int = 128,
) -> dict[str, float]:
    """Evaluate HSVCReferenceEncoder on held-out/manifest clips for speaker_sim, f0_corr, and mcd_db."""
    enc.eval()
    gen.eval()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    eval_pool = list(data.get("unseen_eval") or data.get("val") or data.get("train") or [])
    target_global_bank = gen.timbre_bank.global_emb.weight.detach().to(device)
    sr = int(gen.config.sample_rate)
    hop_in = int(gen.config.hop_in)
    ref_samples = int(round(4.0 * sr))

    spk_sims: list[float] = []
    f0_corrs: list[float] = []
    mcds: list[float] = []

    with torch.no_grad():
        for item in eval_pool:
            if len(mcds) >= max_clips:
                break
            if item.get("quarantine_reason"):
                continue
            spk = str(item.get("speaker") or "")
            sid = speaker_map.get(spk, item.get("sid"))
            wav_path = str(item.get("path") or item.get("audio_path") or "")
            fp = Path(feat_path_for(str(feat_dir), str(item.get("id") or "")))
            if sid is None or not wav_path or not Path(wav_path).is_file() or not fp.is_file():
                continue
            sid_i = int(sid)
            if not (0 <= sid_i < target_global_bank.shape[0]):
                continue
            ref_wav = _load_crop_mono_48k(wav_path, ref_samples, sr, gain_aug_db=0.0)
            content, f0, vuv, e_db, hf_db, tgt_wav = _load_target_crop_with_features(
                item, feat_dir, target_frames, sample_rate=sr, hop_in=hop_in
            )
            ref_t = torch.from_numpy(ref_wav).unsqueeze(0).to(device)
            pred_g, pred_p = enc(ref_t)
            tgt_g = target_global_bank[sid_i : sid_i + 1]
            cos = float(F.cosine_similarity(pred_g.float(), tgt_g.float(), dim=-1).item())
            if math.isfinite(cos):
                spk_sims.append(cos)
            y_hat = gen(
                torch.from_numpy(content).unsqueeze(0).to(device),
                torch.from_numpy(f0).unsqueeze(0).to(device),
                torch.from_numpy(vuv).unsqueeze(0).to(device),
                torch.from_numpy(e_db).unsqueeze(0).to(device),
                torch.from_numpy(hf_db).unsqueeze(0).to(device),
                torch.tensor([sid_i], device=device, dtype=torch.long),
                ref_timbre=(pred_g, pred_p),
            )
            y_np = y_hat.squeeze().float().cpu().numpy()
            fc = compute_f0_corr(tgt_wav, y_np, sr=sr, ref_f0=f0)
            if math.isfinite(fc):
                f0_corrs.append(fc)
            md = compute_mcd_db(tgt_wav, y_np, sr=sr)
            if math.isfinite(md):
                mcds.append(md)

    metrics: dict[str, float] = {}
    if spk_sims:
        metrics["speaker_sim"] = round(float(np.mean(spk_sims)), 5)
    if f0_corrs:
        metrics["f0_corr"] = round(float(np.mean(f0_corrs)), 5)
    if mcds:
        metrics["mcd_db"] = round(float(np.mean(mcds)), 4)
    return metrics


def load_hsvc_generator_safe(
    checkpoint_path: str | Path,
    *,
    device: str = "cpu",
) -> tuple[HSVCGenerator, dict[str, int]]:
    """Load an HSVCGenerator package strictly with weights_only=True (zero unsafe pickle)."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"HSVC checkpoint not found: {path}")

    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(path), device="cpu")
        cfg_path = path.with_suffix(".json")
        if not cfg_path.is_file():
            raise ValueError(f"SafeTensors HSVC checkpoint requires companion config JSON: {cfg_path}")
        meta = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("Invalid HSVC companion config JSON")
        pkg: dict[str, Any] = {
            "config": meta.get("config", meta),
            "model": state_dict,
            "speaker_map": meta.get("speaker_map") or meta.get("speakers") or {},
        }
    else:
        safe_globals_fn = getattr(torch.serialization, "safe_globals", None)
        safe_ctx = safe_globals_fn([HSVCConfig]) if callable(safe_globals_fn) else contextlib.nullcontext()
        with safe_ctx:
            pkg = torch.load(str(path), map_location="cpu", weights_only=True)

    if not isinstance(pkg, dict):
        raise ValueError(f"Invalid HSVC checkpoint package format in {path}")

    cfg_raw = pkg.get("config")
    if isinstance(cfg_raw, HSVCConfig):
        cfg = cfg_raw
    elif isinstance(cfg_raw, dict):
        cfg = HSVCConfig.from_dict(cfg_raw) if hasattr(HSVCConfig, "from_dict") else HSVCConfig(**cfg_raw)
    else:
        raise ValueError(f"HSVC checkpoint missing valid config dict or HSVCConfig: {path}")

    state_dict = (
        pkg.get("model")
        or pkg.get("weight")
        or pkg.get("state_dict")
        or pkg.get("generator")
    )
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(f"HSVC checkpoint missing model state_dict: {path}")
    for key, tensor in state_dict.items():
        if not isinstance(key, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Invalid state_dict entry in HSVC checkpoint: {key!r}")

    model = HSVCGenerator(cfg)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()

    raw_speakers = pkg.get("speaker_map") or pkg.get("speakers") or {}
    speaker_map: dict[str, int] = {}
    if isinstance(raw_speakers, dict):
        for k, v in raw_speakers.items():
            speaker_map[str(k)] = int(v)
    return model, speaker_map


def _load_crop_mono_48k(
    path: str,
    target_samples: int,
    sr_target: int = 48000,
    *,
    gain_aug_db: float = 6.0,
) -> np.ndarray:
    """Load mono 48 kHz random crop with optional random ±gain_aug_db level augmentation."""
    wav, sr = read_audio(path, always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != sr_target:
        wav = resample_audio(wav, sr, sr_target, axis=-1)
    if len(wav) > target_samples:
        start = random.randint(0, len(wav) - target_samples)
        wav = wav[start : start + target_samples]
    if len(wav) < target_samples:
        wav = np.pad(wav, (0, target_samples - len(wav)), mode="constant")
    wav = np.ascontiguousarray(wav[:target_samples], dtype=np.float32)
    if gain_aug_db > 0.0 and wav.size > 0:
        peak = float(np.max(np.abs(wav)))
        if peak > 1e-4:
            max_up_db = min(gain_aug_db, 20.0 * float(np.log10(0.96 / peak)))
            g_db = random.uniform(-gain_aug_db, max(-gain_aug_db, max_up_db))
            wav = np.clip(wav * float(10.0 ** (g_db / 20.0)), -0.99, 0.99).astype(np.float32)
    return wav


def _load_target_crop_with_features(
    item: dict[str, Any],
    feat_dir: Path,
    crop_frames: int,
    *,
    sample_rate: int = 48000,
    hop_in: int = 480,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a synchronized (content_100hz, f0, vuv, energy_db, hf_energy_db, target_wav) crop for frozen-gen HSVCLoss."""
    fp = feat_path_for(str(feat_dir), str(item["id"]))
    with np.load(fp) as d:
        f0_key = "f0_100hz" if "f0_100hz" in d.files else "f0"
        vuv_key = "vuv_conf" if "vuv_conf" in d.files else "vuv"
        hf_key = "hf_energy_db" if "hf_energy_db" in d.files else "hf_db"
        f0_all = d[f0_key].astype(np.float32)
        n_frames = int(d["n_frames"]) if "n_frames" in d.files else len(f0_all)
        c50 = load_content_50hz(d)
        c100 = linear_upsample_content(c50, n_frames)
        vuv_all = d[vuv_key].astype(np.float32)
        e_all = d["energy_db"].astype(np.float32)
        hf_all = d[hf_key].astype(np.float32)

    target_samples = crop_frames * hop_in
    path = str(item.get("path") or item.get("audio_path") or "")
    if n_frames >= crop_frames:
        start_f = random.randint(0, n_frames - crop_frames)
        end_f = start_f + crop_frames
        wav, sr = read_audio(path, always_2d=False, start=start_f * hop_in, frames=target_samples)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != sample_rate:
            wav = resample_audio(wav, sr, sample_rate, axis=-1)
        if len(wav) < target_samples:
            wav = np.pad(wav, (0, target_samples - len(wav)), mode="constant")
        return (
            np.ascontiguousarray(c100[start_f:end_f], dtype=np.float32),
            np.ascontiguousarray(f0_all[start_f:end_f], dtype=np.float32),
            np.ascontiguousarray(vuv_all[start_f:end_f], dtype=np.float32),
            np.ascontiguousarray(e_all[start_f:end_f], dtype=np.float32),
            np.ascontiguousarray(hf_all[start_f:end_f], dtype=np.float32),
            np.ascontiguousarray(wav[:target_samples], dtype=np.float32),
        )

    wav, sr = read_audio(path, always_2d=False, start=0, frames=n_frames * hop_in)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != sample_rate:
        wav = resample_audio(wav, sr, sample_rate, axis=-1)
    pad_f = crop_frames - n_frames
    content = np.pad(c100[:n_frames], ((0, pad_f), (0, 0)), mode="constant")
    f0 = np.pad(f0_all[:n_frames], (0, pad_f), mode="constant")
    vuv = np.pad(vuv_all[:n_frames], (0, pad_f), mode="constant")
    e_db = np.pad(e_all[:n_frames], (0, pad_f), mode="constant", constant_values=-100.0)
    hf_db = np.pad(hf_all[:n_frames], (0, pad_f), mode="constant", constant_values=-100.0)
    if len(wav) < target_samples:
        wav = np.pad(wav, (0, target_samples - len(wav)), mode="constant")
    return (
        np.ascontiguousarray(content, dtype=np.float32),
        np.ascontiguousarray(f0, dtype=np.float32),
        np.ascontiguousarray(vuv, dtype=np.float32),
        np.ascontiguousarray(e_db, dtype=np.float32),
        np.ascontiguousarray(hf_db, dtype=np.float32),
        np.ascontiguousarray(wav[:target_samples], dtype=np.float32),
    )


class _RefCrossUtteranceDataset(Dataset):
    """Manifest-backed dataset with zero startup stat() scan (GCS FUSE safe) and cross-utterance pairing."""

    def __init__(
        self,
        manifest_path: Path,
        feat_dir: Path,
        speaker_map: dict[str, int],
        *,
        sample_rate: int = 48000,
        hop_in: int = 480,
        ref_sec: float = 4.0,
        target_frames: int = 128,
        gain_aug_db: float = 6.0,
        with_target_pair: bool = False,
    ) -> None:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.feat_dir = feat_dir
        self.sample_rate = sample_rate
        self.hop_in = hop_in
        self.ref_samples = int(round(ref_sec * sample_rate))
        self.target_frames = target_frames
        self.gain_aug_db = gain_aug_db
        self.with_target_pair = with_target_pair

        self.items: list[tuple[int, dict[str, Any]]] = []
        self.by_sid: dict[int, list[dict[str, Any]]] = {}
        # Zero synchronous Path.is_file() loop over 500k+ entries (avoids GCS FUSE startup stall); validate lazily on load
        for item in data.get("train") or []:
            if item.get("quarantine_reason"):
                continue
            spk = str(item.get("speaker") or "")
            sid = speaker_map.get(spk, item.get("sid"))
            path = str(item.get("path") or item.get("audio_path") or "")
            if sid is not None and path:
                sid_i = int(sid)
                self.items.append((sid_i, item))
                self.by_sid.setdefault(sid_i, []).append(item)
        if not self.items:
            raise RuntimeError(f"No valid audio items in {manifest_path} for ref_enc training")

    def __len__(self) -> int:
        return len(self.items)

    def _pick_cross_utterance(self, sid: int, ref_item: dict[str, Any]) -> dict[str, Any]:
        pool = self.by_sid.get(sid) or [ref_item]
        if len(pool) <= 1:
            return ref_item
        ref_id = ref_item.get("id")
        for _ in range(6):
            cand = random.choice(pool)
            if cand.get("id") != ref_id:
                return cand
        return pool[0]

    def __getitem__(self, idx: int) -> Any:
        for attempt in range(6):
            sid, ref_item = self.items[idx]
            ref_path = str(ref_item.get("path") or ref_item.get("audio_path") or "")
            try:
                ref_wav = _load_crop_mono_48k(
                    ref_path,
                    self.ref_samples,
                    self.sample_rate,
                    gain_aug_db=self.gain_aug_db,
                )
                if not self.with_target_pair:
                    return torch.from_numpy(ref_wav), sid
                tgt_item = self._pick_cross_utterance(sid, ref_item)
                content, f0, vuv, e_db, hf_db, tgt_wav = _load_target_crop_with_features(
                    tgt_item,
                    self.feat_dir,
                    self.target_frames,
                    sample_rate=self.sample_rate,
                    hop_in=self.hop_in,
                )
                return (
                    torch.from_numpy(ref_wav),
                    sid,
                    torch.from_numpy(content),
                    torch.from_numpy(f0),
                    torch.from_numpy(vuv),
                    torch.from_numpy(e_db),
                    torch.from_numpy(hf_db),
                    torch.from_numpy(tgt_wav),
                )
            except Exception as exc:
                if attempt == 5:
                    raise
                print(f"[ref_enc] Retrying after dataset sample load error (attempt {attempt + 1}/6): {exc}", flush=True)
                idx = random.randint(0, len(self.items) - 1)


def _build_speaker_balanced_weights(
    items: list[tuple[int, dict[str, Any]]],
    *,
    singing_boost: float = 2.0,
) -> list[float]:
    """Compute inverse-sqrt per-speaker sampling weights with singing boost so every speaker trains evenly."""
    counts: dict[int, int] = {}
    for sid, _ in items:
        counts[sid] = counts.get(sid, 0) + 1
    weights: list[float] = []
    for sid, item in items:
        is_sing = str(item.get("domain", "")).startswith("singing")
        q = max(0.35, float(item.get("quality_score") if item.get("quality_score") is not None else 1.0))
        w = (1.0 / math.sqrt(float(max(1, counts[sid])))) * (singing_boost if is_sing else 1.0) * q
        weights.append(w)
    return weights


def train_reference_encoder(
    *,
    base_checkpoint: Path,
    manifest_path: Path,
    feat_dir: Path,
    out_dir: Path,
    steps: int = 40000,
    phase1_steps: int | None = None,
    batch_size: int = 32,
    phase2_batch_size: int = 16,
    lr: float = 3e-4,
    phase2_lr: float = 1e-4,
    wave_loss_weight: float = 0.25,
    num_workers: int = 8,
    target_frames: int = 128,
    device: str = "cuda",
    gcs_ckpt_blob: Any = None,
    run_start_mono: Optional[float] = None,
    max_wall_sec: int = 0,
    stop_event: Optional[threading.Event] = None,
    enforce_quality_gates: bool = False,
) -> Optional[Path]:
    """Run 2-phase frontier training (timbre distillation -> joint distillation + cross-utterance HSVCLoss)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gen, speaker_map = load_hsvc_generator_safe(base_checkpoint, device=device)
    gen.eval()
    for p in gen.parameters():
        p.requires_grad_(False)

    cfg = HSVCReferenceEncoderConfig(
        sample_rate=gen.config.sample_rate,
        hop_length=gen.config.hop_in,
        spk_dim=gen.config.spk_dim,
        num_protos=gen.config.num_protos,
    )
    enc = HSVCReferenceEncoder(cfg).to(device)
    p1_total = max(0, min(steps, (steps // 2) if phase1_steps is None else int(phase1_steps)))
    p2_total = max(0, steps - p1_total)

    target_global_bank = gen.timbre_bank.global_emb.weight.detach()
    target_proto_bank = gen.timbre_bank.proto_values.weight.detach().view(
        gen.config.num_speakers, gen.config.num_protos, gen.config.spk_dim
    )
    ckpt_path = out_dir / "ref_enc_ckpt.pt"
    if not ckpt_path.is_file() and gcs_ckpt_blob is not None and gcs_ckpt_blob.exists():
        print("[ref_enc] Downloading resume checkpoint from GCS...", flush=True)
        tmp_dl = ckpt_path.with_suffix(".pt.part")
        gcs_ckpt_blob.download_to_filename(str(tmp_dl))
        os.replace(tmp_dl, ckpt_path)
    step = 0
    resumed_ck: Optional[dict[str, Any]] = None
    if ckpt_path.is_file():
        resumed_ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        enc.load_state_dict(resumed_ck["enc"])
        step = int(resumed_ck.get("step", 0))
        print(f"[ref_enc] Resumed from {ckpt_path} at step {step}/{steps}", flush=True)

    def _save_resume(
        cur_step: int,
        *,
        phase: int,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Any = None,
        scaler: Any = None,
    ) -> None:
        tmp_ckpt = ckpt_path.with_suffix(".pt.part")
        payload: dict[str, Any] = {
            "step": int(cur_step),
            "phase": int(phase),
            "enc": enc.state_dict(),
        }
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if scheduler is not None:
            payload["scheduler"] = scheduler.state_dict()
        if scaler is not None:
            payload["scaler"] = scaler.state_dict()
        torch.save(payload, tmp_ckpt)
        os.replace(tmp_ckpt, ckpt_path)
        if gcs_ckpt_blob is not None:
            try:
                gcs_ckpt_blob.upload_from_filename(str(ckpt_path), timeout=300)
                print(f"[ref_enc] Synced resume ckpt step={cur_step} (phase={phase}) -> GCS", flush=True)
            except Exception as exc:
                print(f"[ref_enc] Warning syncing resume ckpt to GCS: {exc}", flush=True)

    def _wall_expired() -> bool:
        return bool(max_wall_sec > 0 and run_start_mono is not None and (time.monotonic() - run_start_mono) >= max_wall_sec)

    def _should_stop() -> bool:
        return bool(
            _STOP_REQUESTED.is_set()
            or (stop_event is not None and stop_event.is_set())
            or _wall_expired()
        )

    resumed_phase = int(resumed_ck.get("phase", 1 if step < p1_total else 2)) if resumed_ck is not None else 0
    t0 = time.monotonic()
    enc.train()

    # Phase 1: Speaker-balanced direct timbre distillation with ±6 dB gain + crop augmentation
    if step < p1_total:
        ds1 = _RefCrossUtteranceDataset(
            manifest_path,
            feat_dir,
            speaker_map,
            sample_rate=cfg.sample_rate,
            hop_in=cfg.hop_length,
            gain_aug_db=6.0,
            with_target_pair=False,
        )
        eff_bs1 = min(batch_size, len(ds1))
        rem1 = max(1, p1_total - step)
        w1 = _build_speaker_balanced_weights(ds1.items, singing_boost=2.0)
        sampler1 = WeightedRandomSampler(w1, num_samples=max(len(ds1), eff_bs1 * min(rem1, 2000)), replacement=True)
        loader1 = DataLoader(
            ds1,
            batch_size=eff_bs1,
            sampler=sampler1,
            num_workers=(num_workers if device == "cuda" else 0),
            pin_memory=(device == "cuda"),
            drop_last=(len(ds1) >= eff_bs1),
        )
        optim1 = torch.optim.AdamW(enc.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=1e-4)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(optim1, T_max=max(1, p1_total), eta_min=3e-5)
        scaler1 = torch.amp.GradScaler("cuda", enabled=False)
        if resumed_ck is not None and resumed_phase == 1:
            if isinstance(resumed_ck.get("optimizer"), dict):
                optim1.load_state_dict(resumed_ck["optimizer"])
            if isinstance(resumed_ck.get("scheduler"), dict):
                sched1.load_state_dict(resumed_ck["scheduler"])
            if isinstance(resumed_ck.get("scaler"), dict):
                scaler1.load_state_dict(resumed_ck["scaler"])
        print(
            f"[ref_enc] Phase 1 Speaker-Balanced Distillation: steps {step}->{p1_total} "
            f"(bs={eff_bs1}, lr={lr:.1e}, clips={len(ds1):,}, spks={len(ds1.by_sid):,})",
            flush=True,
        )

        while step < p1_total:
            if _should_stop():
                print(f"[ref_enc] Preemption/stop requested at Phase 1 step {step}/{steps}; handing off.", flush=True)
                _save_resume(step, phase=1, optimizer=optim1, scheduler=sched1, scaler=scaler1)
                return None
            for wav_b, sid_b in loader1:
                if step >= p1_total:
                    break
                if _should_stop():
                    print(f"[ref_enc] Preemption/stop requested at Phase 1 step {step}/{steps}; handing off.", flush=True)
                    _save_resume(step, phase=1, optimizer=optim1, scheduler=sched1, scaler=scaler1)
                    return None
                wav_b = wav_b.to(device, non_blocking=True)
                sid_b = sid_b.to(device, non_blocking=True)
                tgt_g = target_global_bank[sid_b]
                tgt_p = target_proto_bank[sid_b]

                optim1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    pred_g, pred_p = enc(wav_b)
                    loss_g_l1 = F.smooth_l1_loss(pred_g, tgt_g)
                    loss_g_cos = (1.0 - F.cosine_similarity(pred_g.float(), tgt_g.float(), dim=-1)).mean()
                    loss_p_l1 = F.smooth_l1_loss(pred_p, tgt_p)
                    loss = loss_g_l1 + 0.5 * loss_g_cos + loss_p_l1

                scaler1.scale(loss).backward()
                scaler1.unscale_(optim1)
                torch.nn.utils.clip_grad_norm_(enc.parameters(), 2.0)
                scaler1.step(optim1)
                scaler1.update()
                sched1.step()
                step += 1

                if step % 500 == 0 or step == p1_total:
                    print(
                        f"[ref_enc:P1] step={step}/{steps} loss={loss.item():.4f} "
                        f"g_l1={loss_g_l1.item():.4f} g_cos={loss_g_cos.item():.4f} p_l1={loss_p_l1.item():.4f} "
                        f"elapsed={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )
                if step % 5000 == 0 or step == p1_total:
                    _save_resume(step, phase=1, optimizer=optim1, scheduler=sched1, scaler=scaler1)
                if _should_stop() and step < steps:
                    print(f"[ref_enc] Preemption/wall budget reached at Phase 1 step {step}/{steps}; handing off.", flush=True)
                    _save_resume(step, phase=1, optimizer=optim1, scheduler=sched1, scaler=scaler1)
                    return None

    # Phase 2: Speaker-balanced joint distillation + cross-utterance FP32 HSVCLoss through frozen HSVCGenerator
    if step < steps and p2_total > 0:
        ds2 = _RefCrossUtteranceDataset(
            manifest_path,
            feat_dir,
            speaker_map,
            sample_rate=cfg.sample_rate,
            hop_in=cfg.hop_length,
            target_frames=target_frames,
            gain_aug_db=6.0,
            with_target_pair=True,
        )
        eff_bs2 = min(phase2_batch_size, len(ds2))
        rem2 = max(1, steps - step)
        w2 = _build_speaker_balanced_weights(ds2.items, singing_boost=2.0)
        sampler2 = WeightedRandomSampler(w2, num_samples=max(len(ds2), eff_bs2 * min(rem2, 2000)), replacement=True)
        loader2 = DataLoader(
            ds2,
            batch_size=eff_bs2,
            sampler=sampler2,
            num_workers=(num_workers if device == "cuda" else 0),
            pin_memory=(device == "cuda"),
            drop_last=(len(ds2) >= eff_bs2),
        )
        criterion = HSVCLoss(sr=cfg.sample_rate, hop_in=cfg.hop_length).to(device)
        optim2 = torch.optim.AdamW(enc.parameters(), lr=phase2_lr, betas=(0.9, 0.98), weight_decay=1e-4)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(optim2, T_max=max(1, p2_total), eta_min=5e-6)
        scaler2 = torch.amp.GradScaler("cuda", enabled=False)
        if resumed_ck is not None and resumed_phase == 2:
            if isinstance(resumed_ck.get("optimizer"), dict):
                optim2.load_state_dict(resumed_ck["optimizer"])
            if isinstance(resumed_ck.get("scheduler"), dict):
                sched2.load_state_dict(resumed_ck["scheduler"])
            if isinstance(resumed_ck.get("scaler"), dict):
                scaler2.load_state_dict(resumed_ck["scaler"])
        print(
            f"[ref_enc] Phase 2 Speaker-Balanced Joint Distillation + Cross-Utterance HSVCLoss: steps {step}->{steps} "
            f"(bs={eff_bs2}, lr={phase2_lr:.1e}, wave_w={wave_loss_weight})",
            flush=True,
        )

        while step < steps:
            if _should_stop():
                print(f"[ref_enc] Preemption/stop requested at Phase 2 step {step}/{steps}; handing off.", flush=True)
                _save_resume(step, phase=2, optimizer=optim2, scheduler=sched2, scaler=scaler2)
                return None
            for ref_wav, sid_b, content_t, f0_t, vuv_t, e_t, hf_t, tgt_wav in loader2:
                if step >= steps:
                    break
                if _should_stop():
                    print(f"[ref_enc] Preemption/stop requested at Phase 2 step {step}/{steps}; handing off.", flush=True)
                    _save_resume(step, phase=2, optimizer=optim2, scheduler=sched2, scaler=scaler2)
                    return None
                ref_wav = ref_wav.to(device, non_blocking=True)
                sid_b = sid_b.to(device, non_blocking=True)
                content_t = content_t.to(device, non_blocking=True)
                f0_t = f0_t.to(device, non_blocking=True)
                vuv_t = vuv_t.to(device, non_blocking=True)
                e_t = e_t.to(device, non_blocking=True)
                hf_t = hf_t.to(device, non_blocking=True)
                tgt_wav = tgt_wav.to(device, non_blocking=True)
                tgt_g = target_global_bank[sid_b]
                tgt_p = target_proto_bank[sid_b]

                optim2.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    pred_g, pred_p = enc(ref_wav)
                    y_hat = gen(
                        content_t,
                        f0_t,
                        vuv_t,
                        e_t,
                        hf_t,
                        sid_b,
                        ref_timbre=(pred_g, pred_p),
                    )
                pred_g_f = pred_g.float()
                pred_p_f = pred_p.float()
                tgt_g_f = tgt_g.float()
                tgt_p_f = tgt_p.float()
                loss_g_l1 = F.smooth_l1_loss(pred_g_f, tgt_g_f)
                loss_g_cos = (1.0 - F.cosine_similarity(pred_g_f, tgt_g_f, dim=-1)).mean()
                loss_p_l1 = F.smooth_l1_loss(pred_p_f, tgt_p_f)
                loss_distill = loss_g_l1 + 0.5 * loss_g_cos + loss_p_l1

                w_losses = criterion(tgt_wav.unsqueeze(1).float(), y_hat.float(), energy_db=e_t.float())
                loss_wave = (
                    w_losses["mel"]
                    + 0.5 * w_losses["stft_mag"]
                    + 0.25 * w_losses["stft_sc"]
                    + 0.25 * w_losses["delta"]
                    + 0.25 * w_losses["rms"]
                    + 0.10 * w_losses["silence"]
                )
                loss = loss_distill + wave_loss_weight * loss_wave

                scaler2.scale(loss).backward()
                scaler2.unscale_(optim2)
                torch.nn.utils.clip_grad_norm_(enc.parameters(), 2.0)
                scaler2.step(optim2)
                scaler2.update()
                sched2.step()
                step += 1

                if step % 500 == 0 or step == steps:
                    print(
                        f"[ref_enc:P2] step={step}/{steps} loss={loss.item():.4f} "
                        f"distill={loss_distill.item():.4f} wave={loss_wave.item():.4f} "
                        f"mel={w_losses['mel'].item():.3f} stft={w_losses['stft_mag'].item():.3f} "
                        f"elapsed={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )
                if step % 5000 == 0 or step == steps:
                    _save_resume(step, phase=2, optimizer=optim2, scheduler=sched2, scaler=scaler2)
                if _should_stop() and step < steps:
                    print(f"[ref_enc] Preemption/wall budget reached at Phase 2 step {step}/{steps}; handing off.", flush=True)
                    _save_resume(step, phase=2, optimizer=optim2, scheduler=sched2, scaler=scaler2)
                    return None

    eval_metrics = evaluate_reference_encoder(
        enc,
        gen,
        manifest_path,
        feat_dir,
        speaker_map,
        device=device,
        target_frames=target_frames,
    )
    if eval_metrics:
        eval_path = out_dir / "ref_enc_eval.json"
        eval_path.write_text(json.dumps({"step": step, **eval_metrics}, indent=2) + "\n", encoding="utf-8")
        print(f"[ref_enc] Held-out eval metrics: {eval_metrics}", flush=True)
    if enforce_quality_gates:
        verify_refenc_quality_gates(eval_metrics)

    out_path = out_dir / "ref_enc.pth"
    enc.eval().export_package(str(out_path), fp16=False)
    enc.eval().export_package(str(out_dir / "ref_enc_fp16.pth"), fp16=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 2-phase HSVCReferenceEncoder (ref_enc.pth) on clean HSVC-Base-48k.")
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feat-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--phase1-steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--phase2-batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    install_stop_signal_handlers()
    train_reference_encoder(
        base_checkpoint=args.base_checkpoint,
        manifest_path=args.manifest,
        feat_dir=args.feat_dir,
        out_dir=args.out_dir,
        steps=args.steps,
        phase1_steps=args.phase1_steps,
        batch_size=args.batch_size,
        phase2_batch_size=args.phase2_batch_size,
        device=args.device,
        stop_event=_STOP_REQUESTED,
        enforce_quality_gates=True,
    )


if __name__ == "__main__":
    main()
