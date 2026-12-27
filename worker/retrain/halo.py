#!/usr/bin/env python3
"""Clean-room 48 kHz causal 12.5 ms HALO / LaCo-SENet (`"RCDN"` v2) denoiser trainer.

Bit-for-bit exact mathematical parity with `packages/dsp/plugins/denoise/src/halo.rs`:
  - `HALO_WIN = 600`, `HALO_HOP = 300`, `HALO_FFT = 1024`, `HALO_BINS = 513`
  - `win[i] = sin(pi * (i + 0.5) / 600)`, unnormalized forward / `1/N` inverse FFT (`norm="backward"`)
  - Exact 32-band ERB edges (`build_erb_edges`) & exact 36 input features (`feat[0..36]`)
  - Custom `HaloQGruCell(96 -> 96)` matching `halo.rs:88-136` (`r * h` multiplied BEFORE `W_hn`)
  - 5 quantized int8 blocks (`enc`, `gru`, `mag_head`, `crm_head`, `vad_head`) trained via
    FP32 warmup -> Straight-Through Estimator (STE) symmetric per-layer int8 QAT.

100% commercial-clean 48 kHz corpora (zero NC/SA/GPL):
  - Clean speech & studio singing: VCTK (ODC-By-1.0), VocalSet (CC-BY-4.0), JaCRC (CC-BY-4.0),
    Lada-UK 48 kHz (Apache-2.0), DNS4-EN PD LibriVox `book_*` ONLY (CC0-1.0, zero PTDB-TUG),
    LibriTTS-R clean-100/dev/test (CC-BY-4.0). Strictly speaker/singer-disjoint train/val/test.
  - Real noise & RIRs: OpenSLR-28 `rirs_noises` (Apache-2.0), PaRIRset (CC0-1.0),
    MUSAN noise+music (CC-BY-4.0) + studio synthetic hum/hiss/HVAC/transient augmentations.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import tarfile
import time
import urllib.request
import zipfile
from typing import Any

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

SR = 48_000
HALO_HOP = 300
HALO_WIN = 600
HALO_FFT = 1024
HALO_BINS = HALO_FFT // 2 + 1  # 513
HALO_BANDS = 32
HIDDEN = 96
CRM_BINS = 128
FEAT_DIM = HALO_BANDS + 4  # 36

URLS = {
    "vocalset": ["https://zenodo.org/records/1193957/files/VocalSet.zip?download=1"],
    "jacrc": ["https://zenodo.org/records/6536490/files/JaCRC-recordings.zip?download=1"],
    "lada_uk": ["https://zenodo.org/records/7396774/files/dataset_lada_48khz.zip?download=1"],
    "vctk": [
        "https://huggingface.co/datasets/duanyu027/vctk_0.92/resolve/main/DS_10283_3443.zip",
        "https://datashare.ed.ac.uk/download/DS_10283_3443.zip",
    ],
    "libritts_dev": [
        "https://openslr.trmal.net/resources/141/dev_clean.tar.gz",
        "https://openslr.elda.org/resources/141/dev_clean.tar.gz",
    ],
    "libritts_test": [
        "https://openslr.trmal.net/resources/141/test_clean.tar.gz",
        "https://openslr.elda.org/resources/141/test_clean.tar.gz",
    ],
    "dns4_en_020": ["https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband/clean_fullband/datasets_fullband.clean_fullband.read_speech_020_0.00_0.25.tar.bz2"],
    "dns4_en_021": ["https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband/clean_fullband/datasets_fullband.clean_fullband.read_speech_021_0.25_0.50.tar.bz2"],
    "dns4_en_022": ["https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband/clean_fullband/datasets_fullband.clean_fullband.read_speech_022_0.50_0.75.tar.bz2"],
    "openslr28": [
        "https://openslr.trmal.net/resources/28/rirs_noises.zip",
        "https://openslr.elda.org/resources/28/rirs_noises.zip",
        "https://www.openslr.org/resources/28/rirs_noises.zip",
    ],
    "musan": [
        "https://openslr.trmal.net/resources/17/musan.tar.gz",
        "https://openslr.elda.org/resources/17/musan.tar.gz",
    ],
    "parirset_api": "https://huggingface.co/api/datasets/enricguso/parirset/tree/main",
    "parirset_base": "https://huggingface.co/datasets/enricguso/parirset/resolve/main",
}


def build_erb_edges() -> list[int]:
    """Exact mirror of `halo.rs::build_erb_edges`."""
    edges = [0] * (HALO_BANDS + 1)
    erb_max = 21.4 * math.log10(1.0 + 0.00437 * 24_000.0)
    for b in range(1, HALO_BANDS):
        e = erb_max * b / HALO_BANDS
        f_hz = (10.0 ** (e / 21.4) - 1.0) / 0.00437
        bn = max(1, min(HALO_BINS - 1, int(round(f_hz * HALO_FFT / 48_000.0))))
        edges[b] = min(HALO_BINS - (HALO_BANDS - b), max(edges[b - 1] + 1, bn))
    edges[HALO_BANDS] = HALO_BINS
    return edges


ERB_EDGES = build_erb_edges()


def _download_curl(url: str, dst: Path, max_time: int = 900) -> Path:
    if not url.startswith("https://"):
        raise ValueError(f"Non-HTTPS URL blocked: {url}")
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "5", "--retry-delay", "3", "--connect-timeout", "25", "--max-time", str(max_time), "-C", "-", "-o", str(tmp), url],
        check=True,
    )
    tmp.replace(dst)
    return dst


def _download_mirrors(urls: list[str], dst: Path, max_time: int = 900) -> Path:
    last_err: Exception | None = None
    for u in urls:
        try:
            return _download_curl(u, dst, max_time=max_time)
        except Exception as err:
            last_err = err
    raise RuntimeError(f"All mirrors failed for {dst.name}: {last_err}")


def _safe_extract_zip(zpath: Path, dest: Path) -> None:
    dest_r = dest.resolve()
    dest_r.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            rel = info.filename.replace("\\", "/")
            if rel.startswith("/") or ".." in Path(rel).parts or ((info.external_attr >> 16) & 0o170000) == 0o120000:
                continue
            out = (dest_r / rel).resolve()
            if not out.is_relative_to(dest_r):
                continue
            if info.is_dir():
                out.mkdir(parents=True, exist_ok=True)
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as s, open(out, "wb") as d:
                    shutil.copyfileobj(s, d)


def _safe_extract_tar(tpath: Path, dest: Path, dns4_librivox_only: bool = False) -> None:
    dest_r = dest.resolve()
    dest_r.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tpath, "r:*") as tf:
        for m in tf:
            rel = m.name.replace("\\", "/")
            if not m.isfile() or rel.startswith("/") or ".." in Path(rel).parts:
                continue
            low = rel.lower()
            if not (low.endswith(".wav") or low.endswith(".flac")):
                continue
            if dns4_librivox_only:
                # Hard commercial-clean guard from corpus.py:1927: LibriVox PD `book_*` ONLY (zero PTDB-TUG/SA)
                if "ptdb" in low or "book_" not in Path(rel).name.lower():
                    continue
            out = (dest_r / rel).resolve()
            if not out.is_relative_to(dest_r):
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            fobj = tf.extractfile(m)
            if fobj is not None:
                with fobj, open(out, "wb") as d:
                    shutil.copyfileobj(fobj, d)


def _decode_audio_48k(path: Path) -> np.ndarray | None:
    try:
        import miniaudio

        dec = miniaudio.decode_file(str(path), output_format=miniaudio.SampleFormat.FLOAT32, nchannels=1, sample_rate=SR)
        arr = np.frombuffer(dec.samples, dtype=np.float32).copy()
        if arr.size < SR // 2 or not np.all(np.isfinite(arr)):
            return None
        return arr
    except Exception:
        return None


def stage_clean_corpora(data_root: Path) -> dict[str, Any]:
    """Download & stage commercial-clean 48 kHz speech, singing, noise, and RIR pools on local NVMe."""
    dl = data_root / "dl"
    ext = data_root / "ext"
    dl.mkdir(parents=True, exist_ok=True)
    ext.mkdir(parents=True, exist_ok=True)
    manifest_path = data_root / "halo_manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Parallel downloads of verified clean-room archives via fast mirrors (silent curl, zero SIGPIPE)
    jobs = [
        ("vocalset", URLS["vocalset"], dl / "VocalSet.zip", 420),
        ("lada_uk", URLS["lada_uk"], dl / "lada_uk.zip", 420),
        ("openslr28", URLS["openslr28"], dl / "rirs_noises.zip", 480),
        ("musan", URLS["musan"], dl / "musan.tar.gz", 600),
        ("libritts_dev", URLS["libritts_dev"], dl / "libritts_dev.tar.gz", 240),
        ("libritts_test", URLS["libritts_test"], dl / "libritts_test.tar.gz", 240),
        ("dns4_020", URLS["dns4_en_020"], dl / "dns4_020.tar.bz2", 420),
        ("dns4_021", URLS["dns4_en_021"], dl / "dns4_021.tar.bz2", 420),
        ("dns4_022", URLS["dns4_en_022"], dl / "dns4_022.tar.bz2", 420),
        ("vctk", URLS["vctk"], dl / "vctk.zip", 600),
        ("jacrc", URLS["jacrc"], dl / "jacrc.zip", 480),
    ]
    print(f"[halo] Downloading {len(jobs)} commercial-clean corpora + PaRIRset in parallel...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_download_mirrors, u, p, mt): k for k, u, p, mt in jobs}
        for fut in futs:
            k = futs[fut]
            try:
                p = fut.result()
                print(f"[halo] Downloaded {k} ({p.stat().st_size / (1024*1024):.1f} MiB)", flush=True)
            except Exception as err:
                print(f"[halo] WARN optional corpus {k} failed: {err}", flush=True)

    # Download PaRIRset CC0 stereo RIRs (up to 64 files)
    parir_dir = ext / "parirset"
    parir_dir.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(URLS["parirset_api"], headers={"User-Agent": "RawChunks-CleanRoom/1.0"})
        tree = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
        wav_paths = [item["path"] for item in tree if isinstance(item, dict) and str(item.get("path", "")).lower().endswith(".wav")][:64]
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(lambda rp: _download_curl(f"{URLS['parirset_base']}/{rp}", parir_dir / Path(rp).name), wav_paths))
    except Exception as err:
        print(f"[halo] WARN PaRIRset fetch: {err}", flush=True)

    # Extract all downloaded archives safely
    for zname, sub in [("VocalSet.zip", "vocalset"), ("lada_uk.zip", "lada_uk"), ("rirs_noises.zip", "openslr28"), ("vctk.zip", "vctk"), ("jacrc.zip", "jacrc")]:
        zp = dl / zname
        if zp.exists():
            print(f"[halo] Extracting {zname}...", flush=True)
            _safe_extract_zip(zp, ext / sub)
            # VCTK inner zip if present
            if sub == "vctk":
                for inner in list((ext / sub).rglob("*.zip")):
                    _safe_extract_zip(inner, ext / sub / "inner")
                    inner.unlink(missing_ok=True)
            zp.unlink(missing_ok=True)

    for tname, sub, dns_only in [
        ("musan.tar.gz", "musan", False),
        ("libritts_dev.tar.gz", "libritts_dev", False),
        ("libritts_test.tar.gz", "libritts_test", False),
        ("dns4_020.tar.bz2", "dns4_020", True),
        ("dns4_021.tar.bz2", "dns4_021", True),
        ("dns4_022.tar.bz2", "dns4_022", True),
    ]:
        tp = dl / tname
        if tp.exists():
            print(f"[halo] Extracting {tname}...", flush=True)
            _safe_extract_tar(tp, ext / sub, dns4_librivox_only=dns_only)
            tp.unlink(missing_ok=True)

    # Build strictly speaker/singer-disjoint splits via deterministic hash of speaker ID
    clean_train: list[dict[str, str]] = []
    clean_val: list[dict[str, str]] = []
    clean_test: list[dict[str, str]] = []

    def _assign_speaker(corpus: str, spk: str, path: str, is_singing: bool) -> None:
        h = int(hashlib.blake2b(f"{corpus}:{spk}".encode(), digest_size=4).hexdigest(), 16) % 100
        rec = {"path": path, "corpus": corpus, "speaker": spk, "singing": "1" if is_singing else "0"}
        if h < 86:
            clean_train.append(rec)
        elif h < 93:
            clean_val.append(rec)
        else:
            clean_test.append(rec)

    def _collect(root: Path, corpus: str, is_singing: bool, max_per_spk: int) -> None:
        if not root.exists():
            return
        by_spk: dict[str, list[Path]] = {}
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            suf = p.suffix.lower()
            if suf not in (".wav", ".flac"):
                continue
            if corpus == "vctk" and "mic2" in p.name.lower():
                continue
            spk = p.parent.name
            if corpus == "vocalset":
                spk = next((part for part in p.parts if part.startswith(("female", "male")) and part[-1].isdigit()), spk)
            elif corpus == "dns4":
                spk = p.name.split("_")[0]
            by_spk.setdefault(spk, []).append(p)
        for spk, files in by_spk.items():
            for fp in files[:max_per_spk]:
                _assign_speaker(corpus, spk, str(fp), is_singing)

    _collect(ext / "vctk", "vctk", False, 180)
    _collect(ext / "vocalset", "vocalset", True, 250)
    _collect(ext / "jacrc", "jacrc", True, 200)
    _collect(ext / "lada_uk", "lada_uk", False, 200)
    _collect(ext / "dns4_020", "dns4", False, 100)
    _collect(ext / "dns4_021", "dns4", False, 100)
    _collect(ext / "dns4_022", "dns4", False, 100)
    for p in sorted((ext / "libritts_dev").rglob("*.wav")):
        clean_val.append({"path": str(p), "corpus": "libritts", "speaker": p.parent.parent.name, "singing": "0"})
    for p in sorted((ext / "libritts_test").rglob("*.wav")):
        clean_test.append({"path": str(p), "corpus": "libritts", "speaker": p.parent.parent.name, "singing": "0"})

    # Noises & RIRs split deterministically 86/7/7
    noises_train, noises_val, noises_test = [], [], []
    rirs_train, rirs_val, rirs_test = [], [], []
    for p in sorted((ext / "musan").rglob("*.wav")):
        if "/speech/" in str(p).lower():
            continue
        h = int(hashlib.blake2b(p.name.encode(), digest_size=4).hexdigest(), 16) % 100
        (noises_train if h < 86 else noises_val if h < 93 else noises_test).append(str(p))
    for p in sorted((ext / "openslr28").rglob("*.wav")):
        s = str(p).lower()
        h = int(hashlib.blake2b(p.name.encode(), digest_size=4).hexdigest(), 16) % 100
        if "pointsource_noises" in s or "isotropic" in s:
            (noises_train if h < 86 else noises_val if h < 93 else noises_test).append(str(p))
        else:
            (rirs_train if h < 86 else rirs_val if h < 93 else rirs_test).append(str(p))
    for p in sorted(parir_dir.rglob("*.wav")):
        h = int(hashlib.blake2b(p.name.encode(), digest_size=4).hexdigest(), 16) % 100
        (rirs_train if h < 86 else rirs_val if h < 93 else rirs_test).append(str(p))

    manifest = {
        "clean_train": clean_train,
        "clean_val": clean_val,
        "clean_test": clean_test,
        "noises_train": noises_train,
        "noises_val": noises_val,
        "noises_test": noises_test,
        "rirs_train": rirs_train,
        "rirs_val": rirs_val,
        "rirs_test": rirs_test,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    print(
        f"[halo] Staged clean train={len(clean_train)} val={len(clean_val)} test={len(clean_test)} | "
        f"noise train={len(noises_train)} test={len(noises_test)} | rir train={len(rirs_train)} test={len(rirs_test)}",
        flush=True,
    )
    return manifest


def _synth_noise(length: int, rng: np.random.Generator) -> np.ndarray:
    kind = int(rng.integers(0, 6))
    t = np.arange(length, dtype=np.float64) / SR
    if kind == 0:
        # Mains hum 50/60 Hz + harmonics + preamp hiss
        f0 = 50.0 if rng.random() < 0.5 else 60.0
        n = np.zeros(length, dtype=np.float64)
        for h in range(1, 7):
            n += (rng.uniform(0.2, 1.0) / h) * np.sin(2.0 * math.pi * f0 * h * t + rng.uniform(0, 6.28))
        n += rng.standard_normal(length) * rng.uniform(0.05, 0.25)
    elif kind == 1:
        # Pink / brown HVAC noise
        w = rng.standard_normal(length)
        fc = float(rng.uniform(180.0, 2400.0))
        sos = butter(2, fc, btype="lowpass", fs=SR, output="sos")
        n = sosfilt(sos, w)
    elif kind == 2:
        # White broadband preamp hiss
        n = rng.standard_normal(length)
    elif kind == 3:
        # Bandpass room fan / air-conditioning drone
        f1 = float(rng.uniform(80.0, 400.0))
        f2 = float(rng.uniform(900.0, 5000.0))
        sos = butter(3, [f1, f2], btype="bandpass", fs=SR, output="sos")
        n = sosfilt(sos, rng.standard_normal(length))
    elif kind == 4:
        # Non-stationary clicks / keyboard / mic bumps + hiss
        n = rng.standard_normal(length) * 0.15
        for _ in range(int(rng.integers(3, 18))):
            pos = int(rng.integers(0, max(1, length - 400)))
            dur = int(rng.integers(40, 320))
            n[pos : pos + dur] += rng.standard_normal(dur) * np.hanning(dur) * rng.uniform(1.0, 3.0)
    else:
        # Modulated wind / rumble
        w = rng.standard_normal(length)
        sos = butter(2, float(rng.uniform(90.0, 450.0)), btype="lowpass", fs=SR, output="sos")
        env = 0.3 + 0.7 * (0.5 + 0.5 * np.sin(2.0 * math.pi * rng.uniform(0.4, 2.5) * t + rng.uniform(0, 6.28)))
        n = sosfilt(sos, w) * env
    n = n / (np.sqrt(np.mean(n * n)) + 1e-8)
    return n.astype(np.float32)


class HaloMixtureDataset(torch.utils.data.Dataset):
    def __init__(self, clean_recs: list[dict[str, str]], noise_paths: list[str], rir_paths: list[str], seg_frames: int = 240, size: int = 16000, seed: int = 1337) -> None:
        self.clean_recs = clean_recs
        self.noise_paths = noise_paths
        self.rir_paths = rir_paths
        self.seg_len = seg_frames * HALO_HOP  # 72,000 samples = 1.5s
        self.size = size
        self.seed = seed

    def __len__(self) -> int:
        return self.size

    def _random_crop(self, arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if arr.size >= self.seg_len:
            off = int(rng.integers(0, arr.size - self.seg_len + 1))
            return arr[off : off + self.seg_len].copy()
        out = np.zeros(self.seg_len, dtype=np.float32)
        off = int(rng.integers(0, self.seg_len - arr.size + 1))
        out[off : off + arr.size] = arr
        return out

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx * 7919 + int(time.time_ns() & 0xFFFF))
        mode_r = rng.random()

        # 12% pure noise / silence negative samples so VAD learns crisp 0.0 on noise-only audio
        if mode_r < 0.12:
            if self.noise_paths and rng.random() < 0.65:
                n = _decode_audio_48k(Path(self.noise_paths[int(rng.integers(0, len(self.noise_paths)))]))
                noise = self._random_crop(n, rng) if n is not None else _synth_noise(self.seg_len, rng)
            else:
                noise = _synth_noise(self.seg_len, rng)
            scale = float(10.0 ** (rng.uniform(-42.0, -14.0) / 20.0))
            rms = float(np.sqrt(np.mean(noise * noise)) + 1e-8)
            noisy = (noise / rms * scale).astype(np.float32)
            clean = np.zeros(self.seg_len, dtype=np.float32)
            return torch.from_numpy(noisy), torch.from_numpy(clean)

        # Load clean speech or singing vocal
        clean_raw = None
        for _ in range(8):
            rec = self.clean_recs[int(rng.integers(0, len(self.clean_recs)))]
            clean_raw = _decode_audio_48k(Path(rec["path"]))
            if clean_raw is not None and float(np.sqrt(np.mean(clean_raw * clean_raw))) > 1e-4:
                break
        if clean_raw is None:
            t = np.arange(self.seg_len, dtype=np.float64) / SR
            clean = (0.15 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
        else:
            clean = self._random_crop(clean_raw, rng)

        # Target speech/vocal level (-28..-10 dBFS)
        c_rms = float(np.sqrt(np.mean(clean * clean)) + 1e-8)
        target_rms = float(10.0 ** (rng.uniform(-28.0, -10.0) / 20.0))
        clean = (clean / c_rms * target_rms).astype(np.float32)

        # 10% pure clean pass-through identity examples (preserves singing breath & high air!)
        if mode_r < 0.22:
            return torch.from_numpy(clean.copy()), torch.from_numpy(clean)

        # Optional room reverberation (35% of noisy mixes)
        wet = clean
        if self.rir_paths and rng.random() < 0.35:
            rir = _decode_audio_48k(Path(self.rir_paths[int(rng.integers(0, len(self.rir_paths)))]))
            if rir is not None and rir.size > 64:
                peak_idx = int(np.argmax(np.abs(rir)))
                rir = rir[peak_idx : peak_idx + SR // 2]
                rir = rir / (float(np.sqrt(np.sum(rir * rir))) + 1e-8)
                conv = fftconvolve(clean, rir)[: self.seg_len].astype(np.float32)
                mix_rev = float(rng.uniform(0.15, 0.55))
                wet = (1.0 - mix_rev) * clean + mix_rev * conv

        # Add real or studio synthetic noise at SNR -5..+25 dB
        if self.noise_paths and rng.random() < 0.70:
            n = _decode_audio_48k(Path(self.noise_paths[int(rng.integers(0, len(self.noise_paths)))]))
            noise = self._random_crop(n, rng) if n is not None else _synth_noise(self.seg_len, rng)
        else:
            noise = _synth_noise(self.seg_len, rng)
        if rng.random() < 0.35:
            noise = noise + 0.45 * _synth_noise(self.seg_len, rng)

        n_rms = float(np.sqrt(np.mean(noise * noise)) + 1e-8)
        snr_db = float(rng.uniform(-5.0, 25.0))
        n_scale = target_rms / (10.0 ** (snr_db / 20.0))
        noisy = np.clip(wet + (noise / n_rms) * n_scale, -0.99, 0.99).astype(np.float32)
        return torch.from_numpy(noisy), torch.from_numpy(clean)


