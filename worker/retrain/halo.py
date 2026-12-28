#!/usr/bin/env python3
"""Clean-room 48 kHz causal 12.5 ms HALO denoiser trainer.

Bit-exact mathematical parity with `packages/dsp/plugins/denoise/src/halo.rs`:
  - `HALO_WIN = 600`, `HALO_HOP = 300`, `HALO_FFT = 1024`, `HALO_BINS = 513`
  - `win[i] = sin(pi * (i + 0.5) / 600)`, unnormalized forward / `1/N` inverse FFT (`norm="backward"`)
  - Exact 32-band ERB edges (`build_erb_edges`), center-aligned ERB interpolation, and 201 strictly
    gain-invariant causal features (`feat[0..201]`):
      * `0..32`: Single scalar causal EMA (`tau = 0.30 s`, `alpha = 0.020618`, slew-clamped +-6 nats/frame)
        mean-normalized log-ERB power `clamp((log_ef[b] - log_ref_ema) * 0.25, -3.0, 3.0)`
      * `32..64`: Per-band excess over unbiased sliding Minimum Statistics (`U = 8 x V = 16 = 0.80 s`,
        `B_min = 1.66`), `clamp(ln(s_band / (1.66 * s_min)) * 0.25, -3.0, 3.0)`
      * `64..96`: Per-band fast temporal delta `clamp((log_ef[b] - prev_log_ef[b]) * 0.25, -3.0, 3.0)`
        (`0.0` only on `active_frames <= 1`, non-zero on frame 2 for sharp onset/plosive awareness)
      * `96..192`: Per-bin ERB-relative log power `clamp(ln(max(pwr[k], rel_floor) / ef[bin_to_erb[k]]) * 0.25, -3.0, 3.0)`
        across `k = 0..96` (0 extra state; also fed as direct skip into `refine_head`)
      * `192`: In-band spectral flatness
      * `193`: Vibrato-safe local-max vocal harmonic score (`0.60/0.40` fast EMA, 3x valleys, 3x avg)
      * `194`: True vocal-band energy ratio (`150..4800 Hz`, bins `3..103`)
      * `195`: Low-frequency hum energy ratio (`< 180 Hz`, bins `1..4`)
      * `196`: Scale-invariant 1-frame spectral magnitude flux
      * `197`: Signed frame log-energy delta (`0.0` only on `active_frames <= 1`)
      * `198`: Causal 4x-decimated 12 kHz normalized pitch autocorrelation (`62.5..500 Hz`, lags `24..192` step 2)
      * `199`: Normalized winning pitch lag (`best_lag / 192.0` if `pitch_coh > 0.20` else `0.0`)
      * `200`: Active-frame presence indicator (`0.0` on digital silence `mean_e <= 1e-16`, `1.0` active)
  - Digital silence (`mean_e <= 1e-16`): freeze causal trackers, reset `active_frames = 0`, decay
    `gru_state1/2 *= 0.90`. On `active_frames == 2` (STFT onset settle) or burst-cliff
    (`mean_e < smooth_mean_e * 0.01`), cleanly re-initialize EMA/MS trackers.
  - 2-layer stacked residual causal `QGru(128 -> 128)` (`h = 0.5 * (h1 + h2)`) with per-column `[3 * H]`
    `f32` scales; per-column `f32` scales on `enc(201->128)`, `mag_head(128->32)`,
    `refine_head(128+96->96)` with direct `bin_rel[96]` skip, and `vad_head(128->1)`.
  - Center-aligned 32-ERB mask multiplied by real 96-bin refinement (`2.0 * sigmoid(logit)`, `0..4.5 kHz`),
    clamped strictly to `[0.0, 1.0]` (`denoise.bin` = `253,205` bytes).

Commercial-clean 48 kHz corpora:
  - Clean speech & studio singing: VCTK (ODC-By-1.0), LibriTTS-R train/dev/test (CC-BY-4.0),
    VocalSet (CC-BY-4.0). Strictly speaker/singer-disjoint train/val/test.
  - Real noise & RIRs: OpenSLR-28 `rirs_noises` (Apache-2.0), PaRIRset (CC0-1.0), MUSAN (CC-BY-4.0)
    + heavy colored studio noise (1/f pink, 1/f^2 brown, 1-pole/2-pole LP HVAC, 50/60 Hz hum,
      stationary narrowband whines, wind, clicks).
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
import shutil
import struct
import subprocess
import tarfile
import time
import urllib.request
import zipfile
from typing import Any

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, sosfilt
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
HIDDEN = 128
GRU_LAYERS = 2
REFINE_BINS = 96  # Real per-bin refinement across 0..4.5 kHz
FEAT_EXTRA = 9
FEAT_DIM = HALO_BANDS * 3 + REFINE_BINS + FEAT_EXTRA  # 201

HALO_MS_U = 8
HALO_MS_V = 16
HALO_MS_B_MIN = 1.66
HALO_EMA_ALPHA = 0.020618  # 1 - exp(-(300/48000)/0.30)

HIST_12K_LEN = 480
HOP_12K = HALO_HOP // 4  # 75
PITCH_12K_W = 192

URLS = {
    "vocalset_parquets": [
        f"https://huggingface.co/datasets/Bill13579/vocalset-mirror/resolve/main/data/train-0000{i}-of-00006.parquet"
        for i in range(6)
    ],
    "vctk": [
        "https://huggingface.co/datasets/duanyu027/vctk_0.92/resolve/main/DS_10283_3443.zip",
        "https://datashare.ed.ac.uk/download/DS_10283_3443.zip",
    ],
    "libritts_train": [
        "https://openslr.trmal.net/resources/141/train_clean_100.tar.gz",
        "https://openslr.elda.org/resources/141/train_clean_100.tar.gz",
        "https://www.openslr.org/resources/141/train_clean_100.tar.gz",
    ],
    "libritts_dev": [
        "https://openslr.trmal.net/resources/141/dev_clean.tar.gz",
        "https://openslr.elda.org/resources/141/dev_clean.tar.gz",
    ],
    "libritts_test": [
        "https://openslr.trmal.net/resources/141/test_clean.tar.gz",
        "https://openslr.elda.org/resources/141/test_clean.tar.gz",
    ],
    "openslr28": [
        "https://openslr.trmal.net/resources/28/rirs_noises.zip",
        "https://openslr.elda.org/resources/28/rirs_noises.zip",
        "https://www.openslr.org/resources/28/rirs_noises.zip",
    ],
    "musan": [
        "https://huggingface.co/datasets/huseinzol05/musan-mirror/resolve/main/musan.tar.gz",
        "https://openslr.trmal.net/resources/17/musan.tar.gz",
        "https://openslr.elda.org/resources/17/musan.tar.gz",
    ],
    "parirset_api": "https://huggingface.co/api/datasets/enricguso/parirset/tree/main",
    "parirset_base": "https://huggingface.co/datasets/enricguso/parirset/resolve/main",
}


def build_erb_edges() -> list[int]:
    """Exact mirror of `halo.rs::build_erb_edges_for(1024, 513)`."""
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
ERB_CENTERS = [0.5 * (ERB_EDGES[b] + ERB_EDGES[b + 1] - 1) for b in range(HALO_BANDS)]


def build_bin_to_erb(n_bins: int = REFINE_BINS) -> list[int]:
    """Exact mirror of `halo.rs` per-bin ERB lookup (`ERB_EDGES[b] <= k < ERB_EDGES[b+1]`)."""
    out = [0] * n_bins
    for b in range(HALO_BANDS):
        lo, hi = ERB_EDGES[b], ERB_EDGES[b + 1]
        for k in range(lo, min(hi, n_bins)):
            out[k] = b
    return out


BIN_TO_ERB = build_bin_to_erb(REFINE_BINS)


def build_center_interp_matrix() -> np.ndarray:
    """Exact center-aligned ERB linear interpolation matrix `[HALO_BANDS, HALO_BINS]`."""
    interp = np.zeros((HALO_BANDS, HALO_BINS), dtype=np.float32)
    b_idx = 0
    for k in range(HALO_BINS):
        kf = float(k)
        while b_idx + 1 < HALO_BANDS and kf > ERB_CENTERS[b_idx + 1]:
            b_idx += 1
        if kf <= ERB_CENTERS[0]:
            interp[0, k] = 1.0
        elif b_idx + 1 >= HALO_BANDS:
            interp[HALO_BANDS - 1, k] = 1.0
        else:
            c0 = ERB_CENTERS[b_idx]
            c1 = ERB_CENTERS[b_idx + 1]
            t = (kf - c0) / max(c1 - c0, 1e-6)
            interp[b_idx, k] = 1.0 - t
            interp[b_idx + 1, k] = t
    return interp


INTERP_CTR_NP = build_center_interp_matrix()


def _download_curl(url: str, dst: Path, max_time: int = 1800) -> Path:
    if not url.startswith("https://"):
        raise ValueError(f"Non-HTTPS URL blocked: {url}")
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(6):
        try:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "25",
                    "--speed-limit",
                    "20000",
                    "--speed-time",
                    "30",
                    "--max-time",
                    str(max_time),
                    "-C",
                    "-",
                    "-o",
                    str(tmp),
                    url,
                ],
                check=True,
            )
            tmp.replace(dst)
            return dst
        except Exception as err:
            last_err = err
            if attempt < 5:
                time.sleep(3)
    raise RuntimeError(f"Download failed for {dst.name} ({url}): {last_err}")


def _download_mirrors(urls: list[str], dst: Path, max_time: int = 1200) -> Path:
    last_err: Exception | None = None
    for u in urls:
        try:
            return _download_curl(u, dst, max_time=max_time)
        except Exception as err:
            last_err = err
    raise RuntimeError(f"All mirrors failed for {dst.name}: {last_err}")


def _safe_extract_zip(zpath: Path, dest: Path, skip_mic2: bool = False) -> None:
    dest_r = dest.resolve()
    dest_r.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            rel = info.filename.replace("\\", "/")
            if rel.startswith("/") or ".." in Path(rel).parts or ((info.external_attr >> 16) & 0o170000) == 0o120000:
                continue
            low = rel.lower()
            if not info.is_dir():
                if not (low.endswith(".wav") or low.endswith(".flac") or low.endswith(".zip")):
                    continue
                if skip_mic2 and "mic2" in Path(rel).name.lower():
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


def _safe_extract_tar(tpath: Path, dest: Path, skip_speech_dir: bool = False) -> None:
    dest_r = dest.resolve()
    dest_r.mkdir(parents=True, exist_ok=True)
    music_kept = 0
    with tarfile.open(tpath, "r:*") as tf:
        for m in tf:
            rel = m.name.replace("\\", "/")
            if not m.isfile() or rel.startswith("/") or ".." in Path(rel).parts:
                continue
            low = rel.lower()
            if not (low.endswith(".wav") or low.endswith(".flac")):
                continue
            if skip_speech_dir:
                if "/speech/" in low:
                    continue
                if "/music/" in low:
                    if music_kept >= 80 or m.size > 20_000_000:
                        continue
                    music_kept += 1
            out = (dest_r / rel).resolve()
            if not out.is_relative_to(dest_r):
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            fobj = tf.extractfile(m)
            if fobj is not None:
                with fobj, open(out, "wb") as d:
                    shutil.copyfileobj(fobj, d)


_DECODE_CACHE: dict[str, np.ndarray] = {}


def _decode_audio_48k(path: Path) -> np.ndarray | None:
    key = str(path)
    cached = _DECODE_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        import miniaudio

        dec = miniaudio.decode_file(key, output_format=miniaudio.SampleFormat.FLOAT32, nchannels=1, sample_rate=SR)
        arr = np.frombuffer(dec.samples, dtype=np.float32).copy()
        if arr.size < SR // 2 or not np.all(np.isfinite(arr)):
            return None
        if arr.size <= SR * 20:
            if len(_DECODE_CACHE) >= 192:
                _DECODE_CACHE.pop(next(iter(_DECODE_CACHE)))
            _DECODE_CACHE[key] = arr
        return arr
    except Exception:
        return None


def _parse_vocalset_singer(raw_path: str) -> str | None:
    """Parse canonical singer ID (`f1`..`f9`, `m1`..`m11`) from VocalSet filename using plain string split."""
    fname = Path(raw_path.replace("\\", "/")).name
    prefix = fname.split("_", 1)[0].lower()
    if len(prefix) >= 2 and prefix[0] in ("f", "m") and prefix[1:].isdigit():
        return prefix
    if prefix.startswith("female") and prefix[6:].isdigit():
        return f"f{prefix[6:]}"
    if prefix.startswith("male") and prefix[4:].isdigit():
        return f"m{prefix[4:]}"
    return None


def _extract_vocalset_parquet(pq_path: Path, dest: Path, shard_idx: int) -> tuple[int, int]:
    """Stream native RIFF WAV / FLAC audio rows from a HuggingFace audio parquet (`audio: struct<bytes, path>`)."""
    import pyarrow.parquet as pq

    dest_r = dest.resolve()
    dest_r.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0
    row_idx = 0
    pf = pq.ParquetFile(pq_path)
    for batch in pf.iter_batches(batch_size=128, columns=["audio"]):
        col = batch.column(0)
        bytes_col = col.field("bytes")
        path_col = col.field("path")
        for i in range(len(batch)):
            row_idx += 1
            raw = bytes_col[i].as_py()
            pth = path_col[i].as_py()
            if not isinstance(raw, (bytes, bytearray)) or len(raw) < 44 or not pth:
                skipped += 1
                continue
            magic = bytes(raw[:4])
            if magic == b"RIFF":
                ext_sfx = ".wav"
            elif magic == b"fLaC":
                ext_sfx = ".flac"
            else:
                skipped += 1
                continue
            singer = _parse_vocalset_singer(str(pth))
            if singer is None:
                skipped += 1
                continue
            base_name = Path(str(pth).replace("\\", "/")).name
            stem = Path(base_name).stem or f"clip_{row_idx}"
            out_dir = (dest_r / singer).resolve()
            if not out_dir.is_relative_to(dest_r):
                skipped += 1
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = (out_dir / f"s{shard_idx}_{row_idx:04d}_{stem}{ext_sfx}").resolve()
            if not out_file.is_relative_to(out_dir):
                skipped += 1
                continue
            out_file.write_bytes(raw)
            written += 1
    return written, skipped


def stage_clean_corpora(data_root: Path) -> dict[str, Any]:
    """Download & stage commercial-clean 48 kHz speech, singing, noise, and RIR pools on local NVMe."""
    dl = data_root / "dl"
    ext = data_root / "ext"
    dl.mkdir(parents=True, exist_ok=True)
    ext.mkdir(parents=True, exist_ok=True)
    manifest_path = data_root / "halo_manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    archive_jobs = [
        ("vctk", URLS["vctk"], dl / "vctk.zip", "zip", True, 1800),
        ("libritts_train", URLS["libritts_train"], dl / "libritts_train.tar.gz", "tar", False, 3600),
        ("openslr28", URLS["openslr28"], dl / "rirs_noises.zip", "zip", False, 1800),
        ("libritts_dev", URLS["libritts_dev"], dl / "libritts_dev.tar.gz", "tar", False, 1800),
        ("libritts_test", URLS["libritts_test"], dl / "libritts_test.tar.gz", "tar", False, 1800),
        ("musan", URLS["musan"], dl / "musan.tar.gz", "tar", True, 3600),
    ]

    def _fetch_and_extract(spec: tuple[str, list[str], Path, str, bool, int]) -> str:
        k, urls, dst, kind, filt, mt = spec
        p = _download_mirrors(urls, dst, max_time=mt)
        mb = p.stat().st_size / (1024 * 1024)
        print(f"[halo] Downloaded {k} ({mb:.1f} MiB) -> extracting...", flush=True)
        if kind == "zip":
            _safe_extract_zip(p, ext / k, skip_mic2=filt)
            if k == "vctk":
                for inner in list((ext / k).rglob("*.zip")):
                    _safe_extract_zip(inner, ext / k / "inner", skip_mic2=True)
                    inner.unlink(missing_ok=True)
        else:
            _safe_extract_tar(p, ext / k, skip_speech_dir=filt)
        p.unlink(missing_ok=True)
        print(f"[halo] Staged & unlinked archive {k}", flush=True)
        return k

    def _fetch_vocalset() -> str:
        vs_dest = ext / "vocalset"
        total_written = 0
        total_skipped = 0
        for idx, url in enumerate(URLS["vocalset_parquets"]):
            pq_dst = dl / f"vocalset_{idx}.parquet"
            try:
                p = _download_curl(url, pq_dst, max_time=600)
                w, s = _extract_vocalset_parquet(p, vs_dest, idx)
                total_written += w
                total_skipped += s
            finally:
                pq_dst.unlink(missing_ok=True)
        print(
            f"[halo] Staged vocalset from {len(URLS['vocalset_parquets'])} HF parquets: "
            f"{total_written} WAVs (skipped {total_skipped})",
            flush=True,
        )
        return "vocalset"

    print(f"[halo] Streaming {len(archive_jobs) + 1} commercial-clean corpora + PaRIRset...", flush=True)
    with ThreadPoolExecutor(max_workers=7) as ex:
        futs = {ex.submit(_fetch_and_extract, sp): sp[0] for sp in archive_jobs}
        futs[ex.submit(_fetch_vocalset)] = "vocalset"
        for fut in futs:
            k = futs[fut]
            try:
                fut.result()
            except Exception as err:
                print(f"[halo] WARN optional corpus {k} failed: {err}", flush=True)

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
            if p.suffix.lower() not in (".wav", ".flac"):
                continue
            if corpus == "vctk" and "mic2" in p.name.lower():
                continue
            spk = p.parent.name
            if corpus == "vocalset":
                parsed_spk = _parse_vocalset_singer(p.parent.name) or _parse_vocalset_singer(p.name)
                if parsed_spk is None:
                    continue
                spk = parsed_spk
            by_spk.setdefault(spk, []).append(p)
        for spk, files in by_spk.items():
            for fp in files[:max_per_spk]:
                _assign_speaker(corpus, spk, str(fp), is_singing)

    _collect(ext / "vctk", "vctk", False, 180)
    _collect(ext / "vocalset", "vocalset", True, 250)
    for p in sorted((ext / "libritts_train").rglob("*.wav")):
        clean_train.append({"path": str(p), "corpus": "libritts", "speaker": p.parent.parent.name, "singing": "0"})
    for p in sorted((ext / "libritts_dev").rglob("*.wav")):
        clean_val.append({"path": str(p), "corpus": "libritts", "speaker": p.parent.parent.name, "singing": "0"})
    for p in sorted((ext / "libritts_test").rglob("*.wav")):
        clean_test.append({"path": str(p), "corpus": "libritts", "speaker": p.parent.parent.name, "singing": "0"})

    lib_train_spks = {r["speaker"] for r in clean_train if r["corpus"] == "libritts"}
    lib_eval_spks = {r["speaker"] for r in (clean_val + clean_test) if r["corpus"] == "libritts"}
    assert lib_train_spks, "libritts_train failed to stage any WAV files"
    assert not (lib_train_spks & lib_eval_spks), f"LibriTTS speaker leakage: {sorted(lib_train_spks & lib_eval_spks)[:10]}"

    train_spk_keys = {(r["corpus"], r["speaker"]) for r in clean_train}
    val_spk_keys = {(r["corpus"], r["speaker"]) for r in clean_val}
    test_spk_keys = {(r["corpus"], r["speaker"]) for r in clean_test}
    assert not (train_spk_keys & val_spk_keys), f"Speaker leakage train/val: {sorted(train_spk_keys & val_spk_keys)[:5]}"
    assert not (train_spk_keys & test_spk_keys), f"Speaker leakage train/test: {sorted(train_spk_keys & test_spk_keys)[:5]}"
    assert not (val_spk_keys & test_spk_keys), f"Speaker leakage val/test: {sorted(val_spk_keys & test_spk_keys)[:5]}"

    noises_train, noises_val, noises_test = [], [], []
    music_train: list[str] = []
    rirs_train, rirs_val, rirs_test = [], [], []
    for p in sorted((ext / "musan").rglob("*.wav")):
        low = str(p).lower()
        if "/speech/" in low:
            continue
        if "/music/" in low:
            music_train.append(str(p))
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
        "music_train": music_train,
        "rirs_train": rirs_train,
        "rirs_val": rirs_val,
        "rirs_test": rirs_test,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    train_counts: dict[str, int] = {}
    for r in clean_train:
        train_counts[r["corpus"]] = train_counts.get(r["corpus"], 0) + 1
    print(
        f"[halo] Staged clean train={len(clean_train)} {train_counts} val={len(clean_val)} test={len(clean_test)} | "
        f"libritts_spks(train={len(lib_train_spks)},eval={len(lib_eval_spks)}) | "
        f"noise train={len(noises_train)} test={len(noises_test)} music_bleed={len(music_train)} | "
        f"rir train={len(rirs_train)} test={len(rirs_test)}",
        flush=True,
    )
    return manifest


def _make_pink_kellet(length: int, rng: np.random.Generator) -> np.ndarray:
    """7-pole IIR 1/f pink noise."""
    w = rng.uniform(-1.0, 1.0, length).astype(np.float64)
    b0 = lfilter([0.0555179], [1.0, -0.99886], w)
    b1 = lfilter([0.0750759], [1.0, -0.99332], w)
    b2 = lfilter([0.1538520], [1.0, -0.96900], w)
    b3 = lfilter([0.3104856], [1.0, -0.86650], w)
    b4 = lfilter([0.5329522], [1.0, -0.55000], w)
    b5 = lfilter([-0.0168980], [1.0, 0.7616], w)
    b6 = np.concatenate([[0.0], w[:-1] * 0.115926])
    x = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362
    return (x / (np.sqrt(np.mean(x * x)) + 1e-9)).astype(np.float32)


def _make_1pole_lp_room(length: int, rng: np.random.Generator, alpha: float | None = None) -> np.ndarray:
    """1-pole LP HVAC / studio room rumble (`y[n] = a*y[n-1] + (1-a)*w[n]`)."""
    a = float(rng.uniform(0.85, 0.99)) if alpha is None else alpha
    w = rng.uniform(-1.0, 1.0, length).astype(np.float64)
    y = lfilter([1.0 - a], [1.0, -a], w)
    return (y / (np.sqrt(np.mean(y * y)) + 1e-9)).astype(np.float32)


def _make_hum(length: int, f0: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Stationary 50/60 Hz mains hum with harmonics 1..6."""
    t = np.arange(length, dtype=np.float64) / SR
    n = np.zeros(length, dtype=np.float64)
    for h in range(1, 7):
        amp = (1.0 / (h ** 0.65)) if rng is None else (float(rng.uniform(0.25, 1.0)) / (h ** 0.65))
        ph = (0.3 * h) if rng is None else float(rng.uniform(0.0, 2.0 * math.pi))
        n += amp * np.sin(2.0 * math.pi * f0 * h * t + ph)
    return (n / (np.sqrt(np.mean(n * n)) + 1e-9)).astype(np.float32)


def _make_sine_tone(length: int, freq_hz: float, phase: float = 0.0) -> np.ndarray:
    t = np.arange(length, dtype=np.float64) / SR
    x = np.sin(2.0 * math.pi * freq_hz * t + phase)
    return (x / (np.sqrt(np.mean(x * x)) + 1e-9)).astype(np.float32)


def _synth_noise(length: int, rng: np.random.Generator, forced_kind: int | None = None) -> np.ndarray:
    """Synthetic colored, narrowband, and non-stationary (clatter/wind/sweeping-siren) studio noise pool."""
    # 0=pink 1/f (18%), 1=1-pole LP room (15%), 2=2-pole brown/HVAC (8%), 3=50/60 Hz hum (13%),
    # 4=white hiss (9%), 5=bandpass fan (6%), 6=narrowband stationary whine (11%),
    # 7=impulsive clatter / wind / sweeping siren (20%).
    if forced_kind is not None:
        kind = forced_kind
    else:
        r = rng.random()
        if r < 0.18:
            kind = 0
        elif r < 0.33:
            kind = 1
        elif r < 0.41:
            kind = 2
        elif r < 0.54:
            kind = 3
        elif r < 0.63:
            kind = 4
        elif r < 0.69:
            kind = 5
        elif r < 0.80:
            kind = 6
        else:
            kind = 7

    t = np.arange(length, dtype=np.float64) / SR
    if kind == 0:
        n = _make_pink_kellet(length, rng).astype(np.float64)
        if rng.random() < 0.30:
            f0 = 50.0 if rng.random() < 0.5 else 60.0
            n += 0.25 * np.sin(2.0 * math.pi * f0 * t + rng.uniform(0, 6.28))
    elif kind == 1:
        n = _make_1pole_lp_room(length, rng).astype(np.float64)
    elif kind == 2:
        w = rng.standard_normal(length)
        fc = float(rng.uniform(120.0, 2600.0))
        sos = butter(2, fc, btype="lowpass", fs=SR, output="sos")
        n = sosfilt(sos, w)
    elif kind == 3:
        f0 = 50.0 if rng.random() < 0.5 else 60.0
        n = _make_hum(length, f0, rng).astype(np.float64)
        if rng.random() < 0.45:
            n += rng.standard_normal(length) * rng.uniform(0.01, 0.15)
    elif kind == 4:
        n = rng.standard_normal(length)
    elif kind == 5:
        f1 = float(rng.uniform(70.0, 450.0))
        f2 = float(rng.uniform(700.0, 5500.0))
        sos = butter(3, [f1, f2], btype="bandpass", fs=SR, output="sos")
        n = sosfilt(sos, rng.standard_normal(length))
    elif kind == 6:
        # Stationary narrowband whine / coil tone (explicitly covers 330 Hz, 1 kHz, and arbitrary tones)
        p = rng.random()
        if p < 0.20:
            f_tone = 330.0
        elif p < 0.40:
            f_tone = 1000.0
        else:
            f_tone = float(10.0 ** rng.uniform(math.log10(80.0), math.log10(6000.0)))
        n = np.sin(2.0 * math.pi * f_tone * t + rng.uniform(0.0, 6.28))
        if rng.random() < 0.30:
            f2 = float(10.0 ** rng.uniform(math.log10(120.0), math.log10(5000.0)))
            n += float(rng.uniform(0.25, 0.8)) * np.sin(2.0 * math.pi * f2 * t + rng.uniform(0.0, 6.28))
        if rng.random() < 0.20:
            n += rng.standard_normal(length) * rng.uniform(0.005, 0.05)
    else:
        sub = rng.random()
        if sub < 0.34:
            # Impulsive clatter / keyboard / desk taps
            n = rng.standard_normal(length) * 0.12
            for _ in range(int(rng.integers(4, 24))):
                pos = int(rng.integers(0, max(1, length - 600)))
                dur = int(rng.integers(32, 480))
                burst = rng.standard_normal(dur) * np.hanning(dur)
                if rng.random() < 0.5:
                    fc_lo = float(rng.uniform(200.0, 2000.0))
                    fc_hi = float(rng.uniform(fc_lo + 400.0, 9000.0))
                    sos = butter(2, [fc_lo, fc_hi], btype="bandpass", fs=SR, output="sos")
                    burst = sosfilt(sos, burst)
                n[pos : pos + dur] += burst * rng.uniform(1.5, 4.5)
        elif sub < 0.67:
            # Modulated wind rumble / gusts
            w = rng.standard_normal(length)
            sos = butter(2, float(rng.uniform(80.0, 600.0)), btype="lowpass", fs=SR, output="sos")
            env = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2.0 * math.pi * rng.uniform(0.3, 2.8) * t + rng.uniform(0, 6.28)))
            n = sosfilt(sos, w) * env
        else:
            # Sweeping siren / FM interference chirp
            f_lo = float(rng.uniform(280.0, 900.0))
            f_hi = float(rng.uniform(max(f_lo + 300.0, 1000.0), 3400.0))
            rate = float(rng.uniform(0.30, 1.80))
            f_inst = 0.5 * (f_lo + f_hi) + 0.5 * (f_hi - f_lo) * np.sin(2.0 * math.pi * rate * t + rng.uniform(0.0, 6.28))
            ph = np.cumsum(2.0 * math.pi * f_inst / SR)
            n = np.sin(ph) + float(rng.uniform(0.15, 0.45)) * np.sin(2.0 * ph)
            if rng.random() < 0.5:
                n += float(rng.uniform(0.05, 0.20)) * np.sin(3.0 * ph)
            if rng.random() < 0.4:
                n += rng.standard_normal(length) * rng.uniform(0.03, 0.15)
    n = n / (np.sqrt(np.mean(n * n)) + 1e-8)
    return n.astype(np.float32)


def _make_steady_vowel(
    length: int,
    f0_hz: float,
    formants: list[tuple[float, float, float]],
    target_dbfs: float = -18.0,
    vib_hz: float = 0.0,
    vib_dep: float = 0.0,
) -> np.ndarray:
    """Unmodulated (0% AM) steady sustained vowel synthesis (e.g. Tenor /i/, Bass /u/)."""
    t = np.arange(length, dtype=np.float64) / SR
    f0 = f0_hz + vib_dep * np.sin(2.0 * math.pi * vib_hz * t) if vib_dep > 0.0 else np.full(length, f0_hz, dtype=np.float64)
    ph = np.cumsum(2.0 * math.pi * f0 / SR)
    x = np.zeros(length, dtype=np.float64)
    for h in range(1, 25):
        fh = f0 * h
        g = np.zeros(length, dtype=np.float64)
        for fc, bw, a in formants:
            g += a * np.exp(-0.5 * ((fh - fc) / bw) ** 2)
        x += (g / math.sqrt(h)) * np.sin(h * ph)
    rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
    return (x * ((10.0 ** (target_dbfs / 20.0)) / rms)).astype(np.float32)


def _make_steady_tenor_i(length: int, target_dbfs: float = -18.0) -> np.ndarray:
    """Unmodulated 0% AM Tenor /i/ (165 Hz / F1=290 / F2=2250 / F3=2950 Hz)."""
    return _make_steady_vowel(
        length,
        165.0,
        [(290.0, 70.0, 1.0), (2250.0, 140.0, 0.45), (2950.0, 180.0, 0.25)],
        target_dbfs=target_dbfs,
    )


def _make_steady_bass_u(length: int, target_dbfs: float = -18.0) -> np.ndarray:
    """Unmodulated 0% AM Bass /u/ (110 Hz / F1=300 / F2=870 Hz)."""
    return _make_steady_vowel(
        length,
        110.0,
        [(300.0, 70.0, 1.0), (870.0, 140.0, 0.35)],
        target_dbfs=target_dbfs,
    )


def _make_plosive_after_silence(
    total_len: int,
    n_sil: int,
    target_dbfs: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int, int]:
    """Digital silence followed by a sharp 0 ms onset 15 ms broadband plosive burst + voiced vowel."""
    out = np.zeros(total_len, dtype=np.float32)
    b_len = min(int(0.015 * SR), max(1, total_len - n_sil))  # 720 samples = 15 ms
    t_b = np.arange(b_len, dtype=np.float64) / SR
    sos = butter(2, [300.0, 6000.0], btype="bandpass", fs=SR, output="sos")
    raw_b = sosfilt(sos, rng.standard_normal(b_len + 256))[256:]
    env_b = np.exp(-t_b / 0.006)
    burst = raw_b * env_b
    b_rms = float(np.sqrt(np.mean(burst * burst)) + 1e-12)
    amp = float(10.0 ** (target_dbfs / 20.0))
    out[n_sil : n_sil + b_len] = (burst * (amp / b_rms)).astype(np.float32)

    tail_start = n_sil + b_len
    tail_len = total_len - tail_start
    if tail_len > 0:
        f0 = float(rng.uniform(115.0, 260.0))
        vow = _make_steady_vowel(
            tail_len,
            f0,
            [(620.0, 120.0, 1.0), (1550.0, 180.0, 0.65), (2650.0, 220.0, 0.35)],
            target_dbfs=target_dbfs,
            vib_hz=float(rng.uniform(3.5, 5.5)),
            vib_dep=float(rng.uniform(4.0, 14.0)),
        )
        r_in = min(int(0.004 * SR), tail_len)
        if r_in > 0:
            vow[:r_in] *= (0.5 * (1.0 - np.cos(math.pi * np.arange(r_in) / r_in))).astype(np.float32)
        out[tail_start:] = vow
    return out, n_sil, n_sil + b_len


def _make_unvoiced_fricative_or_whisper(length: int, rng: np.random.Generator) -> np.ndarray:
    """Unvoiced /s/ fricative (standalone or embedded) or soft unvoiced whisper (-58..-42 dBFS)."""
    if rng.random() < 0.5:
        # Unvoiced /s/ fricative (3.8..10.5 kHz bandpass turbulent air)
        sos = butter(3, [float(rng.uniform(3500.0, 4800.0)), float(rng.uniform(8000.0, 11500.0))], btype="bandpass", fs=SR, output="sos")
        fric = sosfilt(sos, rng.standard_normal(length))
        t = np.arange(length, dtype=np.float64) / SR
        fric *= 0.45 + 0.55 * (0.5 + 0.5 * np.sin(2.0 * math.pi * rng.uniform(1.0, 4.0) * t + rng.uniform(0, 6.28)))
        rms = float(np.sqrt(np.mean(fric * fric)) + 1e-12)
        dbfs = float(rng.uniform(-34.0, -14.0))
        x = (fric * ((10.0 ** (dbfs / 20.0)) / rms)).astype(np.float32)
        if rng.random() < 0.5:
            # Embed /s/ between voiced syllables
            vow = _make_vibrato_speech(length, dbfs + 4.0)
            s0 = int(rng.uniform(0.25, 0.50) * length)
            s1 = min(length, s0 + int(rng.uniform(0.15, 0.35) * SR))
            vow[s0:s1] = x[s0:s1]
            return vow
        return x
    # Soft unvoiced breathy whisper (-58..-42 dBFS, speech-shaped 500..4500 Hz)
    sos = butter(2, [float(rng.uniform(450.0, 750.0)), float(rng.uniform(3400.0, 5200.0))], btype="bandpass", fs=SR, output="sos")
    wh = sosfilt(sos, rng.standard_normal(length))
    t = np.arange(length, dtype=np.float64) / SR
    wh *= 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2.0 * math.pi * rng.uniform(1.5, 4.5) * t + rng.uniform(0, 6.28)))
    rms = float(np.sqrt(np.mean(wh * wh)) + 1e-12)
    dbfs = float(rng.uniform(-58.0, -42.0))
    return (wh * ((10.0 ** (dbfs / 20.0)) / rms)).astype(np.float32)


def _apply_digital_silence(noisy: np.ndarray, clean: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Identical random leading / mid / trailing non-hop-aligned digital silence across ALL sample types."""
    if rng.random() >= 0.35:
        return noisy, clean
    n = noisy.size
    noisy = noisy.copy()
    clean = clean.copy()
    mode = rng.random()
    if mode < 0.55:
        # Leading digital silence (0.002..0.95 s, deliberately non-hop-aligned including 1..299 smp edges)
        if rng.random() < 0.20:
            # Explicit near-hop edge (e.g., 1..16 samples into an STFT hop boundary)
            hops = int(rng.integers(1, min(160, max(2, (n - SR // 2) // HALO_HOP))))
            sil_n = hops * HALO_HOP - int(rng.integers(1, 25))
        else:
            sil_n = int(rng.uniform(0.002, min(0.95, (n - SR // 2) / SR)) * SR)
        sil_n = max(1, min(sil_n, n - SR // 3))
        noisy[:sil_n] = 0.0
        clean[:sil_n] = 0.0
    elif mode < 0.80:
        # Mid-clip digital silence gap (0.02..0.45 s)
        dur = int(rng.uniform(0.02, 0.45) * SR)
        pos = int(rng.integers(SR // 6, max(SR // 6 + 1, n - dur - SR // 6)))
        noisy[pos : pos + dur] = 0.0
        clean[pos : pos + dur] = 0.0
    else:
        # Trailing digital silence (0.05..0.50 s), optionally paired with short leading silence
        tail = int(rng.uniform(0.05, 0.50) * SR)
        noisy[n - tail :] = 0.0
        clean[n - tail :] = 0.0
        if rng.random() < 0.5:
            lead = int(rng.uniform(0.01, 0.25) * SR)
            noisy[:lead] = 0.0
            clean[:lead] = 0.0
    return noisy, clean


def _apply_bandlimit_aug(clean: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """24 kHz mic band-limit (11.0..12.0 kHz) alongside general 4.0..16.0 kHz LP augmentation."""
    if rng.random() < 0.60:
        fc = float(rng.uniform(11000.0, 12000.0))
        sos = butter(6, fc, btype="lowpass", fs=SR, output="sos")
    else:
        fc = float(rng.uniform(4000.0, 16000.0))
        sos = butter(4, fc, btype="lowpass", fs=SR, output="sos")
    return sosfilt(sos, clean.astype(np.float64)).astype(np.float32)


class HaloMixtureDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        clean_recs: list[dict[str, str]],
        noise_paths: list[str],
        music_paths: list[str],
        rir_paths: list[str],
        seg_frames: int = 256,
        size: int = 16000,
        seed: int = 1337,
    ) -> None:
        self.clean_recs = clean_recs
        self.noise_paths = noise_paths
        self.music_paths = music_paths
        self.rir_paths = rir_paths
        self.seg_len = seg_frames * HALO_HOP  # 76,800 samples = 1.60 s
        self.size = size
        self.seed = seed

        # Balanced corpus sampling (~45% VCTK 48k, 38% LibriTTS-R 24k, 12% VocalSet singing, 5% optional Lada-UK;
        # gracefully renormalized over present corpora).
        self.clean_by_corpus: dict[str, list[dict[str, str]]] = {}
        for rec in clean_recs:
            cid = rec.get("corpus", "other")
            self.clean_by_corpus.setdefault(cid, []).append(rec)
        target_weights = {"vctk": 0.45, "libritts": 0.38, "vocalset": 0.12, "lada_uk": 0.05}
        self.corpus_names: list[str] = []
        raw_w: list[float] = []
        for cid, recs in self.clean_by_corpus.items():
            if recs:
                self.corpus_names.append(cid)
                raw_w.append(target_weights.get(cid, 0.05))
        w_sum = sum(raw_w)
        self.corpus_probs = np.array([w / w_sum for w in raw_w], dtype=np.float64) if w_sum > 0.0 else np.array([], dtype=np.float64)

    def __len__(self) -> int:
        return self.size

    def _pick_clean_audio(self, rng: np.random.Generator, corpus_override: str | None = None) -> tuple[np.ndarray | None, str]:
        if not self.corpus_names:
            return None, ""
        if corpus_override and corpus_override in self.clean_by_corpus:
            cid = corpus_override
        else:
            cid = self.corpus_names[int(rng.choice(len(self.corpus_names), p=self.corpus_probs))]
        pool = self.clean_by_corpus[cid]
        for _ in range(8):
            rec = pool[int(rng.integers(0, len(pool)))]
            arr = _decode_audio_48k(Path(rec["path"]))
            if arr is not None and float(np.sqrt(np.mean(arr * arr))) > 1e-4:
                return arr, cid
        for _ in range(4):
            rec = self.clean_recs[int(rng.integers(0, len(self.clean_recs)))]
            arr = _decode_audio_48k(Path(rec["path"]))
            if arr is not None and float(np.sqrt(np.mean(arr * arr))) > 1e-4:
                return arr, rec.get("corpus", "")
        return None, ""

    def _random_crop(self, arr: np.ndarray, rng: np.random.Generator, length: int) -> np.ndarray:
        if arr.size >= length:
            off = int(rng.integers(0, arr.size - length + 1))
            return arr[off : off + length].copy()
        out = np.zeros(length, dtype=np.float32)
        off = int(rng.integers(0, length - arr.size + 1))
        out[off : off + arr.size] = arr
        return out

    def _active_crop(self, arr: np.ndarray, rng: np.random.Generator, length: int, corpus_id: str = "") -> np.ndarray:
        """Crop directly onto an active speech onset/mid-sentence frame (0 s preamble, dense duty cycle)."""
        pk = float(np.max(np.abs(arr)))
        act_idx = np.flatnonzero(np.abs(arr) > (0.15 * pk + 1e-7))
        if act_idx.size == 0:
            return self._random_crop(arr, rng, length)
        if arr.size >= length:
            valid = act_idx[act_idx <= arr.size - length]
            if valid.size > 0:
                pos = int(valid[int(rng.integers(0, valid.size))])
                start = max(0, pos - int(rng.integers(0, HALO_HOP + 1)))
                return arr[start : start + length].copy()
        trimmed = arr[int(act_idx[0]) :]
        if trimmed.size >= length:
            return trimmed[:length].copy()
        out = np.zeros(length, dtype=np.float32)
        out[: trimmed.size] = trimmed
        if trimmed.size < int(0.80 * length) and self.corpus_names:
            gap = int(rng.uniform(0.03, 0.10) * SR)
            pos2 = trimmed.size + gap
            rem = length - pos2
            if rem >= SR // 4:
                arr2, _ = self._pick_clean_audio(rng, corpus_override=corpus_id or None)
                if arr2 is not None:
                    pk2 = float(np.max(np.abs(arr2)))
                    act2 = np.flatnonzero(np.abs(arr2) > (0.15 * pk2 + 1e-7))
                    tr2 = arr2[int(act2[0]) :] if act2.size > 0 else arr2
                    seg2 = tr2[:rem].copy()
                    r1 = float(np.sqrt(np.mean(trimmed * trimmed)) + 1e-8)
                    r2 = float(np.sqrt(np.mean(seg2 * seg2)) + 1e-8)
                    seg2 = (seg2 * (r1 / r2)).astype(np.float32)
                    fade = min(int(0.004 * SR), seg2.size // 4)
                    if fade > 0:
                        seg2[:fade] *= (0.5 * (1.0 - np.cos(math.pi * np.arange(fade) / fade))).astype(np.float32)
                    out[pos2 : pos2 + seg2.size] = seg2
        return out

    def _pick_babble(self, rng: np.random.Generator) -> np.ndarray | None:
        """Competing-speaker babble summed from 2..4 random clean_train clips."""
        if not self.clean_recs:
            return None
        n_spk = int(rng.integers(2, 5))
        acc = np.zeros(self.seg_len, dtype=np.float64)
        got = 0
        for _ in range(n_spk * 3):
            if got >= n_spk:
                break
            arr, _ = self._pick_clean_audio(rng)
            if arr is None:
                continue
            crop = self._random_crop(arr, rng, self.seg_len).astype(np.float64)
            r = float(np.sqrt(np.mean(crop * crop)))
            if r > 1e-4:
                acc += (crop / r) * float(rng.uniform(0.6, 1.4))
                got += 1
        if got < 2:
            return None
        acc /= float(np.sqrt(np.mean(acc * acc)) + 1e-8)
        return acc.astype(np.float32)

    def _pick_noise(self, rng: np.random.Generator) -> np.ndarray:
        # 74% real noise (58% MUSAN/OpenSLR28 + 8% music_paths bleed + 8% 2..4 speaker babble)
        # + 26% synth noise (impulsive/wind/siren + White/Pink/LP94/Hum/330Hz/1kHz/narrowband tones)
        r = rng.random()
        if r < 0.58:
            if self.noise_paths:
                for _ in range(4):
                    n = _decode_audio_48k(Path(self.noise_paths[int(rng.integers(0, len(self.noise_paths)))]))
                    if n is not None and float(np.sqrt(np.mean(n * n))) > 1e-5:
                        return self._random_crop(n, rng, self.seg_len)
        elif r < 0.66:
            if self.music_paths:
                for _ in range(4):
                    m = _decode_audio_48k(Path(self.music_paths[int(rng.integers(0, len(self.music_paths)))]))
                    if m is not None and float(np.sqrt(np.mean(m * m))) > 1e-5:
                        return self._random_crop(m, rng, self.seg_len)
        elif r < 0.74:
            bab = self._pick_babble(rng)
            if bab is not None:
                return bab
        return _synth_noise(self.seg_len, rng)

    def _apply_noise_step(self, noise: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Upward +6..+15 dB stationary noise floor step within clip (matches dynamic step gate)."""
        n = noise.copy()
        step_at = int(rng.uniform(0.20, 0.42) * n.size)
        step_gain = float(10.0 ** (rng.uniform(6.0, 15.0) / 20.0))
        n[step_at:] *= step_gain
        return n

    def _make_synth_vocal(self, rng: np.random.Generator, allow_unmodulated: bool = True) -> np.ndarray:
        """Synthetic speech/singing vocal: 50% unmodulated steady vowels (0% AM) and 50% vibrato/paused vocals."""
        if allow_unmodulated and rng.random() < 0.50:
            # Unmodulated 0% AM steady vowels (covers Tenor /i/, Bass /u/, and general steady notes)
            kind = rng.random()
            if kind < 0.35:
                return _make_steady_tenor_i(self.seg_len, target_dbfs=-18.0)
            if kind < 0.65:
                return _make_steady_bass_u(self.seg_len, target_dbfs=-18.0)
            f0_b = float(rng.uniform(95.0, 380.0))
            f1 = float(rng.uniform(260.0, 880.0))
            f2 = float(rng.uniform(850.0, 2400.0))
            f3 = float(rng.uniform(2450.0, 3500.0))
            vib_dep = 0.0 if rng.random() < 0.65 else float(rng.uniform(1.5, 10.0))
            vib_hz = float(rng.uniform(2.0, 5.5))
            return _make_steady_vowel(
                self.seg_len,
                f0_b,
                [(f1, 100.0, 1.0), (f2, 170.0, 0.55), (f3, 240.0, 0.30)],
                target_dbfs=-18.0,
                vib_hz=vib_hz,
                vib_dep=vib_dep,
            )
        f0_b = float(rng.uniform(95.0, 420.0))
        vib_hz = float(rng.uniform(1.5, 6.5))
        vib_dep = float(rng.uniform(0.0, 26.0))
        mod_hz = float(rng.uniform(0.8, 5.0))
        t = np.arange(self.seg_len, dtype=np.float64) / SR
        f0 = f0_b + vib_dep * np.sin(2.0 * math.pi * vib_hz * t + rng.uniform(0, 6.28))
        ph = np.cumsum(2.0 * math.pi * f0 / SR)
        f1, f2, f3 = rng.uniform(280, 900), rng.uniform(1100, 2300), rng.uniform(2400, 3500)
        x = np.zeros(self.seg_len, dtype=np.float64)
        for h in range(1, 25):
            fh = f0 * h
            g = (
                1.0 * np.exp(-0.5 * ((fh - f1) / 140.0) ** 2)
                + 0.65 * np.exp(-0.5 * ((fh - f2) / 200.0) ** 2)
                + 0.35 * np.exp(-0.5 * ((fh - f3) / 260.0) ** 2)
                + 0.15 * np.exp(-0.5 * ((fh - 3800.0) / 340.0) ** 2)
            )
            x += (g / math.sqrt(h)) * np.sin(h * ph)
        x *= 0.35 + 0.65 * (0.5 + 0.5 * np.sin(2.0 * math.pi * mod_hz * t + rng.uniform(0, 6.28)))
        if rng.random() < 0.40:
            on_n = int(rng.uniform(0.20, 0.45) * SR)
            off_n = int(rng.uniform(0.12, 0.35) * SR)
            ramp = int(rng.uniform(0.002, 0.012) * SR)
            env = np.zeros(self.seg_len, dtype=np.float64)
            pos = 0
            while pos < self.seg_len:
                end = min(pos + on_n, self.seg_len)
                seg = np.ones(end - pos, dtype=np.float64)
                r_in = min(ramp, seg.size // 2)
                if r_in > 0:
                    seg[:r_in] = 0.5 * (1.0 - np.cos(math.pi * np.arange(r_in) / r_in))
                    seg[-r_in:] = 0.5 * (1.0 + np.cos(math.pi * np.arange(r_in) / r_in))
                env[pos:end] = seg
                pos += on_n + off_n
            x *= env
        return x.astype(np.float32)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx * 7919 + int(time.time_ns() & 0xFFFF))
        mode_r = rng.random()

        # 10% pure noise / silence negative samples (35% digital silence, 25% +6..+15 dB noise steps)
        if mode_r < 0.10:
            if rng.random() < 0.08:
                z = np.zeros(self.seg_len, dtype=np.float32)
                return torch.from_numpy(z), torch.from_numpy(z.copy())
            noise = _synth_noise(self.seg_len, rng) if rng.random() < 0.65 else self._pick_noise(rng)
            if rng.random() < 0.25:
                noise = self._apply_noise_step(noise, rng)
            scale = float(10.0 ** (rng.uniform(-54.0, -8.0) / 20.0))
            rms = float(np.sqrt(np.mean(noise * noise)) + 1e-8)
            noisy = np.clip((noise / rms) * scale, -0.98, 0.98).astype(np.float32)
            clean = np.zeros(self.seg_len, dtype=np.float32)
            noisy, clean = _apply_digital_silence(noisy, clean, rng)
            return torch.from_numpy(noisy), torch.from_numpy(clean)

        # 10% clean pass-through identity (explicitly covers unmodulated steady vowels Tenor /i/ & Bass /u/,
        # sharp 0 ms plosives after digital silence, unvoiced /s/ fricatives & soft whispers, +-4.0 burst,
        # and balanced real speech with 35% digital silence!)
        if mode_r < 0.20:
            sub = rng.random()
            if sub < 0.22:
                # Unmodulated 0% AM steady vowels (Tenor /i/, Bass /u/, and general steady notes)
                c_raw = self._make_synth_vocal(rng, allow_unmodulated=True)
                target_rms = float(10.0 ** (rng.uniform(-48.0, -2.0) / 20.0))
                c_rms = float(np.sqrt(np.mean(c_raw * c_raw)) + 1e-8)
                clean = np.clip((c_raw / c_rms) * target_rms, -0.98, 0.98).astype(np.float32)
                noisy = clean.copy()
                noisy, clean = _apply_digital_silence(noisy, clean, rng)
                return torch.from_numpy(noisy), torch.from_numpy(clean)
            if sub < 0.40:
                # Sharp 0 ms plosive burst after digital silence (both hop-aligned and non-hop-aligned)
                n_sil = int(rng.uniform(0.05, 0.55) * SR)
                dbfs = float(rng.uniform(-38.0, -6.0))
                clean, _, _ = _make_plosive_after_silence(self.seg_len, n_sil, dbfs, rng)
                clean = np.clip(clean, -0.98, 0.98).astype(np.float32)
                return torch.from_numpy(clean.copy()), torch.from_numpy(clean)
            if sub < 0.55:
                # Unvoiced /s/ fricative or soft whisper
                clean = np.clip(_make_unvoiced_fricative_or_whisper(self.seg_len, rng), -0.98, 0.98).astype(np.float32)
                noisy = clean.copy()
                noisy, clean = _apply_digital_silence(noisy, clean, rng)
                return torch.from_numpy(noisy), torch.from_numpy(clean)

            clean_raw, clean_corpus = self._pick_clean_audio(rng)
            clean = self._random_crop(clean_raw, rng, self.seg_len) if clean_raw is not None else self._make_synth_vocal(rng)
            if clean_corpus != "libritts" and rng.random() < 0.25:
                clean = _apply_bandlimit_aug(clean, rng)
            active_mask = np.abs(clean) > (float(np.max(np.abs(clean))) * 0.05 + 1e-7)
            c_rms = float(np.sqrt(np.mean(clean[active_mask] ** 2)) + 1e-8) if active_mask.any() else float(np.sqrt(np.mean(clean * clean)) + 1e-8)
            target_rms = float(10.0 ** (rng.uniform(-48.0, -2.0) / 20.0))
            clean = (clean / c_rms) * target_rms
            pk = float(np.max(np.abs(clean)))
            if pk > 0.98:
                clean = clean * (0.98 / pk)
            clean = clean.astype(np.float32)
            noisy = clean.copy()
            if rng.random() < 0.04:
                b_len = 256
                burst = np.array([[4.0, -4.0, 0.0, 0.0][i % 4] for i in range(b_len)], dtype=np.float32)
                noisy[:b_len] = burst
                clean[:b_len] = 0.0
            else:
                noisy, clean = _apply_digital_silence(noisy, clean, rng)
            return torch.from_numpy(noisy), torch.from_numpy(clean)

        # 80% noisy speech
        clean_raw = None
        clean_corpus = "synth"
        if rng.random() < 0.10:
            clean_raw = self._make_synth_vocal(rng, allow_unmodulated=True)
        else:
            clean_raw, clean_corpus = self._pick_clean_audio(rng)

        # 40% continuous 0 s-preamble active-crop training (digital silence OFF, dense active duty cycle!)
        is_active_crop = rng.random() < 0.40
        if clean_raw is None:
            clean = self._make_synth_vocal(rng, allow_unmodulated=True)
            clean_corpus = "synth"
        elif is_active_crop:
            clean = self._active_crop(clean_raw, rng, self.seg_len, corpus_id=clean_corpus)
        else:
            clean = self._random_crop(clean_raw, rng, self.seg_len)

        # 25% band-limit augmentation on 48 kHz / full-band clips (weighted to 11..12 kHz 24 kHz mic roll-off)
        if clean_corpus != "libritts" and rng.random() < 0.25:
            clean = _apply_bandlimit_aug(clean, rng)

        # Full vocal dynamic range (-48..-2 dBFS)
        active_mask = np.abs(clean) > (float(np.max(np.abs(clean))) * 0.05 + 1e-7)
        c_rms = float(np.sqrt(np.mean(clean[active_mask] ** 2)) + 1e-8) if active_mask.any() else float(np.sqrt(np.mean(clean * clean)) + 1e-8)
        target_rms = float(10.0 ** (rng.uniform(-48.0, -2.0) / 20.0))
        clean = (clean / c_rms) * target_rms
        pk = float(np.max(np.abs(clean)))
        if pk > 0.98:
            clean = clean * (0.98 / pk)
        clean = clean.astype(np.float32)

        # Optional light early-reflection room coloring (10%) with RIR-consistent target (`clean = wet`)
        if self.rir_paths and rng.random() < 0.10:
            rir = _decode_audio_48k(Path(self.rir_paths[int(rng.integers(0, len(self.rir_paths)))]))
            if rir is not None and rir.size > 64:
                peak_idx = int(np.argmax(np.abs(rir)))
                rir = rir[peak_idx : peak_idx + SR // 8]
                rir = rir / (float(np.sqrt(np.sum(rir * rir))) + 1e-8)
                conv = fftconvolve(clean, rir)[: self.seg_len].astype(np.float32)
                mix_rev = float(rng.uniform(0.05, 0.18))
                wet = ((1.0 - mix_rev) * clean + mix_rev * conv).astype(np.float32)
                clean = wet

        # Dynamic trajectory augmentation: reduced 15% compound synth mix, 8% preamble zeroing (only on non-active-crop),
        # and 7% upward +6..+15 dB noise floor steps.
        noise = self._pick_noise(rng)
        if rng.random() < 0.15:
            noise = noise + 0.35 * _synth_noise(self.seg_len, rng)
        if (not is_active_crop) and rng.random() < (0.08 / 0.60):
            pre = int(rng.uniform(0.25, 0.55) * SR)
            tail = int(rng.uniform(0.0, 0.30) * SR)
            sp_len = max(SR // 3, self.seg_len - pre - tail)
            sp_env = np.zeros(self.seg_len, dtype=np.float32)
            ramp = int(rng.uniform(0.002, 0.015) * SR)
            seg = np.ones(sp_len, dtype=np.float32)
            r_in = min(ramp, sp_len // 4)
            if r_in > 0:
                seg[:r_in] = 0.5 * (1.0 - np.cos(math.pi * np.arange(r_in) / r_in))
                seg[-r_in:] = 0.5 * (1.0 + np.cos(math.pi * np.arange(r_in) / r_in))
            sp_env[pre : pre + sp_len] = seg
            clean = (clean * sp_env).astype(np.float32)
        elif rng.random() < 0.07:
            noise = self._apply_noise_step(noise, rng)

        n_rms = float(np.sqrt(np.mean(noise * noise)) + 1e-8)
        act = np.abs(clean) > (float(np.max(np.abs(clean))) * 0.05 + 1e-7)
        cur_c_rms = float(np.sqrt(np.mean(clean[act] ** 2)) + 1e-8) if act.any() else target_rms
        # 85% U[-5.0, +15.0] dB + 15% U[+12.0, +22.0] dB (mean +6.6..+6.8 dB)
        snr_db = float(rng.uniform(-5.0, 15.0)) if rng.random() < 0.85 else float(rng.uniform(12.0, 22.0))
        n_scale = cur_c_rms / (10.0 ** (snr_db / 20.0))
        noisy = np.clip(clean + (noise / n_rms) * n_scale, -0.99, 0.99).astype(np.float32)

        # Keep 35% digital silence on the 60% non-active-crop noisy speech clips; OFF on the 40% active-crop clips!
        if not is_active_crop:
            noisy, clean = _apply_digital_silence(noisy, clean, rng)
        return torch.from_numpy(noisy), torch.from_numpy(clean)


def ste_quant_i8(t: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    q = torch.clamp(torch.round(t / scale), -127.0, 127.0)
    return t + (q * scale - t).detach()


class QDenseSTE(nn.Module):
    """Exact mirror of `halo.rs::QDense` with per-output-column `f32` scales."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.w = nn.Parameter(torch.empty(in_dim, out_dim))
        self.b = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.w, gain=0.8)

    def _scales(self) -> torch.Tensor:
        mx = torch.maximum(self.w.detach().abs().amax(dim=0), self.b.detach().abs())
        return torch.clamp(mx / 127.0, min=1e-5, max=15.0)  # [out_dim]

    def forward(self, x: torch.Tensor, qat: bool) -> torch.Tensor:
        if qat:
            sc = self._scales()
            return x @ ste_quant_i8(self.w, sc.unsqueeze(0)) + ste_quant_i8(self.b, sc)
        return x @ self.w + self.b

    def export_bytes(self) -> bytes:
        sc = self._scales().cpu().numpy().astype(np.float32)
        wi = np.clip(np.round(self.w.detach().cpu().numpy() / sc[None, :]), -127, 127).astype(np.int8)
        bi = np.clip(np.round(self.b.detach().cpu().numpy() / sc), -127, 127).astype(np.int8)
        return sc.tobytes() + wi.tobytes() + bi.tobytes()


def _halo_gru_scan(
    xi_z: torch.Tensor,
    xi_r: torch.Tensor,
    xi_n: torch.Tensor,
    wr_zr: torch.Tensor,
    wr_n: torch.Tensor,
    is_sil: torch.Tensor,
) -> torch.Tensor:
    bsz, n_t, h = xi_z.shape
    state = torch.zeros((bsz, h), device=xi_z.device, dtype=xi_z.dtype)
    outs: list[torch.Tensor] = []
    for t in range(n_t):
        sil_t = is_sil[:, t].unsqueeze(-1)
        hzr = torch.matmul(state, wr_zr)
        hz, hr = hzr.chunk(2, dim=-1)
        z = torch.sigmoid(xi_z[:, t] + hz)
        r = torch.sigmoid(xi_r[:, t] + hr) * state
        cand = torch.tanh(xi_n[:, t] + torch.matmul(r, wr_n))
        next_state = z * state + (1.0 - z) * cand
        state = torch.where(sil_t, state * 0.90, next_state)
        outs.append(state)
    return torch.stack(outs, dim=1)


class HaloQGruCellSTE(nn.Module):
    """Exact mirror of `halo.rs::QGru::step` with per-column `[3 * H]` `f32` scales."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.wi = nn.Parameter(torch.empty(dim, 3 * dim))
        self.wr = nn.Parameter(torch.empty(dim, 3 * dim))
        self.b = nn.Parameter(torch.zeros(3 * dim))
        nn.init.xavier_uniform_(self.wi, gain=0.7)
        nn.init.orthogonal_(self.wr[:, :dim])
        nn.init.orthogonal_(self.wr[:, dim : 2 * dim])
        nn.init.orthogonal_(self.wr[:, 2 * dim :])

    def _col_scales(self) -> torch.Tensor:
        mx = torch.maximum(
            torch.maximum(self.wi.detach().abs().amax(dim=0), self.wr.detach().abs().amax(dim=0)),
            self.b.detach().abs(),
        )
        return torch.clamp(mx / 127.0, min=1e-5, max=15.0)  # [3 * H]

    def forward(self, x_seq: torch.Tensor, is_sil: torch.Tensor, qat: bool) -> torch.Tensor:
        h = self.dim
        if qat:
            sc_vec = self._col_scales()
            wi = ste_quant_i8(self.wi, sc_vec.unsqueeze(0))
            wr = ste_quant_i8(self.wr, sc_vec.unsqueeze(0))
            b = ste_quant_i8(self.b, sc_vec)
        else:
            wi, wr, b = self.wi, self.wr, self.b

        xi = x_seq @ wi + b
        xi_z, xi_r, xi_n = xi.chunk(3, dim=-1)
        return _halo_gru_scan(xi_z, xi_r, xi_n, wr[:, : 2 * h], wr[:, 2 * h :], is_sil)

    def export_bytes(self) -> bytes:
        sc_vec = self._col_scales().cpu().numpy().astype(np.float32)  # [3 * H]
        wi = np.clip(np.round(self.wi.detach().cpu().numpy() / sc_vec[None, :]), -127, 127).astype(np.int8)
        wr = np.clip(np.round(self.wr.detach().cpu().numpy() / sc_vec[None, :]), -127, 127).astype(np.int8)
        bi = np.clip(np.round(self.b.detach().cpu().numpy() / sc_vec), -127, 127).astype(np.int8)
        return sc_vec.tobytes() + wi.tobytes() + wr.tobytes() + bi.tobytes()


class HaloNet(nn.Module):
    """Exact differentiable PyTorch mirror of `halo.rs` STFT -> 201-dim Features -> 2-GRU -> bin_rel-skip Refine -> COLA iSTFT."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = QDenseSTE(FEAT_DIM, HIDDEN)
        self.gru1 = HaloQGruCellSTE(HIDDEN)
        self.gru2 = HaloQGruCellSTE(HIDDEN)
        self.mag_head = QDenseSTE(HIDDEN, HALO_BANDS)
        self.refine_head = QDenseSTE(HIDDEN + REFINE_BINS, REFINE_BINS)
        self.vad_head = QDenseSTE(HIDDEN, 1)

        win = torch.tensor([math.sin(math.pi * (i + 0.5) / HALO_WIN) for i in range(HALO_WIN)], dtype=torch.float32)
        self.register_buffer("win", win)

        band_mean = torch.zeros(HALO_BINS, HALO_BANDS, dtype=torch.float32)
        for b in range(HALO_BANDS):
            lo, hi = ERB_EDGES[b], ERB_EDGES[b + 1]
            span = max(1, hi - lo)
            band_mean[lo:hi, b] = 1.0 / span
        self.register_buffer("band_mean", band_mean)
        self.register_buffer("interp_ctr", torch.from_numpy(INTERP_CTR_NP.copy()))
        self.register_buffer("bin_to_erb_idx", torch.tensor(BIN_TO_ERB, dtype=torch.long))

    def _compute_pitch_coh_12k(self, wav: torch.Tensor, n_t: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact mirror of `halo.rs::PitchRing12k::halo_pitch_coh` (lags `24..=192` step 2, `W = 192`, strict `>` tie-break)."""
        bsz = wav.shape[0]
        use_len = n_t * HALO_HOP
        dec = wav[:, :use_len].reshape(bsz, n_t * HOP_12K, 4).mean(dim=-1)  # [B, n_t * 75]
        dec_pad = F.pad(dec, (HIST_12K_LEN, 0))  # [B, 480 + n_t * 75]
        base_off = HIST_12K_LEN - PITCH_12K_W  # 288
        ring_win = dec_pad[:, HOP_12K:].unfold(dimension=1, size=HIST_12K_LEN, step=HOP_12K)  # [B, n_t, 480]
        cur = ring_win[:, :, base_off : base_off + PITCH_12K_W]
        cur_c = cur - cur.mean(dim=-1, keepdim=True)
        e0 = (cur_c * cur_c).sum(dim=-1)  # [B, n_t]
        valid0 = e0 > 1e-24
        sqrt_e0 = torch.sqrt(e0.clamp_min(1e-30))
        best_r = torch.zeros((bsz, n_t), device=wav.device, dtype=torch.float32)
        best_lag = torch.zeros((bsz, n_t), device=wav.device, dtype=torch.float32)
        for lag in range(24, 193, 2):
            sb = base_off - lag
            seg = ring_win[:, :, sb : sb + PITCH_12K_W]
            seg_c = seg - seg.mean(dim=-1, keepdim=True)
            e1 = (seg_c * seg_c).sum(dim=-1)
            dot = (cur_c * seg_c).sum(dim=-1)
            r = torch.where(valid0 & (e1 > 1e-24), dot / (sqrt_e0 * torch.sqrt(e1.clamp_min(1e-30))), torch.zeros_like(dot))
            better = r > best_r
            best_r = torch.where(better, r, best_r)
            best_lag = torch.where(better, torch.full_like(best_lag, float(lag)), best_lag)
        coh = torch.clamp(best_r, 0.0, 1.0)
        lag_norm = torch.where(coh > 0.20, best_lag / 192.0, torch.zeros_like(best_lag))
        return coh, lag_norm

    def analyze_frames(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal 600-smp zero-padded 1024-pt STFT + bit-exact `halo.rs` 201-dim causal features."""
        padded = F.pad(wav, (HALO_HOP, 0))
        frames = padded.unfold(dimension=1, size=HALO_WIN, step=HALO_HOP)  # [B, T, 600]
        win_frames = frames * self.win
        spec = torch.fft.rfft(win_frames, n=HALO_FFT, dim=-1, norm="backward")  # [B, T, 513]

        with torch.no_grad():
            re = spec.real
            im = spec.imag
            pwr = re * re + im * im  # [B, T, 513]
            mag = torch.sqrt(pwr)
            bsz, n_t, _ = pwr.shape
            dev = wav.device

            band_e = pwr @ self.band_mean  # [B, T, 32]
            total_e = pwr.sum(dim=-1)  # [B, T]
            mean_e = band_e.mean(dim=-1)  # [B, T]
            is_sil = mean_e <= 1e-16  # [B, T]

            rel_floor = torch.clamp(mean_e * 1e-5, min=1e-30).unsqueeze(-1)
            ef = torch.maximum(band_e, rel_floor)  # [B, T, 32]
            log_ef = torch.log(ef)
            log_m = log_ef.mean(dim=-1)  # [B, T]

            # Per-bin ERB-relative log power across k = 0..96 (0 extra state)
            ef_for_bins = ef.index_select(2, self.bin_to_erb_idx)  # [B, T, 96]
            pwr_lo = torch.maximum(pwr[:, :, :REFINE_BINS], rel_floor)  # [B, T, 96]
            f_bin_rel = torch.clamp(torch.log(pwr_lo / ef_for_bins) * 0.25, -3.0, 3.0)

            # Spectral flatness
            geo_mean = torch.exp(log_m)
            arith_mean = ef.mean(dim=-1).clamp_min(1e-30)
            flatness = torch.clamp(geo_mean / arith_mean, 0.0, 1.0)

            # Vocal ratio (150..4800 Hz -> bins 3..103) & low-hum ratio (< 180 Hz -> bins 1..4)
            vocal_e = pwr[:, :, 3:103].sum(dim=-1)
            low_hum_e = pwr[:, :, 1:4].sum(dim=-1)
            vocal_ratio = torch.clamp(vocal_e / (total_e + 1e-30), 0.0, 1.0)
            low_hum_ratio = torch.clamp(low_hum_e / (total_e + 1e-30), 0.0, 1.0)

            # Scale-invariant 1-frame spectral flux (zero prev_mag after digital silence frames)
            mag_clean = torch.where(is_sil.unsqueeze(-1), torch.zeros_like(mag), mag)
            prev_mag = F.pad(mag_clean[:, :-1], (0, 0, 1, 0))
            mag_eps = mag.mean(dim=-1, keepdim=True) * 1e-4 + 1e-20
            rel_flux = (mag - prev_mag).abs() / (mag + prev_mag + mag_eps)
            mean_flux = torch.clamp(rel_flux.mean(dim=-1), 0.0, 1.0)

            # Causal 12 kHz pitch coherence & normalized lag (62.5..500 Hz, lags 24..=192 step 2)
            pitch_coh, pitch_lag_norm = self._compute_pitch_coh_12k(wav, n_t)

            # Exact branchless per-batch causal time-step loop (scalar EMA, U=8xV=16 MS, f_delta, fast_p, energy_delta)
            f_erb = torch.zeros((bsz, n_t, HALO_BANDS), device=dev, dtype=torch.float32)
            f_ms = torch.zeros((bsz, n_t, HALO_BANDS), device=dev, dtype=torch.float32)
            f_delta = torch.zeros((bsz, n_t, HALO_BANDS), device=dev, dtype=torch.float32)
            energy_delta = torch.zeros((bsz, n_t), device=dev, dtype=torch.float32)
            fast_p_all = torch.zeros_like(pwr)

            active_frames = torch.zeros(bsz, dtype=torch.long, device=dev)
            log_ref_ema = torch.zeros(bsz, dtype=torch.float32, device=dev)
            prev_log_m = torch.zeros(bsz, dtype=torch.float32, device=dev)
            prev_log_ef = torch.zeros((bsz, HALO_BANDS), dtype=torch.float32, device=dev)
            smooth_mean_e = torch.zeros(bsz, dtype=torch.float32, device=dev)
            s_band = torch.zeros((bsz, HALO_BANDS), dtype=torch.float32, device=dev)
            cur_min = torch.zeros((bsz, HALO_BANDS), dtype=torch.float32, device=dev)
            sub_min = torch.zeros((bsz, HALO_MS_U, HALO_BANDS), dtype=torch.float32, device=dev)
            sub_idx = torch.zeros(bsz, dtype=torch.long, device=dev)
            sub_cnt = torch.zeros(bsz, dtype=torch.long, device=dev)
            fast_p_cur = torch.zeros((bsz, HALO_BINS), dtype=torch.float32, device=dev)
            u_ar = torch.arange(HALO_MS_U, device=dev).view(1, HALO_MS_U)
            zeros_l = torch.zeros_like(active_frames)
            ones_l = torch.ones_like(active_frames)

            for t in range(n_t):
                act_t = ~is_sil[:, t]
                active_frames = torch.where(act_t, active_frames + 1, zeros_l)

                cur_p = pwr[:, t]
                fast_p_cur = torch.where(
                    (active_frames == 1).unsqueeze(-1),
                    cur_p,
                    torch.where(act_t.unsqueeze(-1), 0.60 * fast_p_cur + 0.40 * cur_p, fast_p_cur),
                )
                fast_p_all[:, t] = fast_p_cur

                cur_me = mean_e[:, t]
                cur_ef = ef[:, t]
                cur_log_ef = log_ef[:, t]
                cur_log_m = log_m[:, t]

                burst_cliff = act_t & (active_frames > 2) & (cur_me < smooth_mean_e * 0.01)
                reinit = act_t & ((active_frames == 1) | (active_frames == 2) | burst_cliff)
                step_norm = act_t & (~reinit)

                next_log_ref = log_ref_ema + HALO_EMA_ALPHA * torch.clamp(cur_log_m - log_ref_ema, -6.0, 6.0)
                log_ref_ema = torch.where(reinit, cur_log_m, torch.where(step_norm, next_log_ref, log_ref_ema))

                next_sme = 0.90 * smooth_mean_e + 0.10 * cur_me
                smooth_mean_e = torch.where(reinit, cur_me, torch.where(step_norm, next_sme, smooth_mean_e))

                reinit_32 = reinit.unsqueeze(-1)
                step_32 = step_norm.unsqueeze(-1)
                next_sb = 0.80 * s_band + 0.20 * cur_ef
                s_band = torch.where(reinit_32, cur_ef, torch.where(step_32, next_sb, s_band))
                next_cm = torch.minimum(cur_min, s_band)
                cur_min = torch.where(reinit_32, cur_ef, torch.where(step_32, next_cm, cur_min))
                sub_min = torch.where(reinit.view(bsz, 1, 1), cur_ef.unsqueeze(1).expand(bsz, HALO_MS_U, HALO_BANDS), sub_min)
                sub_cnt = torch.where(reinit, ones_l, torch.where(step_norm, sub_cnt + 1, sub_cnt))
                sub_idx = torch.where(reinit, zeros_l, sub_idx)

                roll = step_norm & (sub_cnt >= HALO_MS_V)
                roll_slot = (roll.unsqueeze(1) & (u_ar == sub_idx.unsqueeze(1))).unsqueeze(-1)
                sub_min = torch.where(roll_slot, cur_min.unsqueeze(1), sub_min)
                cur_min = torch.where(roll.unsqueeze(-1), s_band, cur_min)
                sub_idx = torch.where(roll, (sub_idx + 1) % HALO_MS_U, sub_idx)
                sub_cnt = torch.where(roll, zeros_l, sub_cnt)

                s_min = torch.minimum(cur_min, sub_min.amin(dim=1))
                f_erb[:, t] = torch.clamp((cur_log_ef - log_ref_ema.unsqueeze(-1)) * 0.25, -3.0, 3.0)
                excess = torch.log(s_band.clamp_min(1e-30) / (HALO_MS_B_MIN * s_min).clamp_min(1e-30))
                f_ms[:, t] = torch.clamp(excess * 0.25, -3.0, 3.0)

                fd_t = torch.where(
                    (active_frames <= 1).unsqueeze(-1),
                    torch.zeros_like(cur_log_ef),
                    torch.clamp((cur_log_ef - prev_log_ef) * 0.25, -3.0, 3.0),
                )
                f_delta[:, t] = fd_t
                prev_log_ef = torch.where(act_t.unsqueeze(-1), cur_log_ef, prev_log_ef)

                ed_t = torch.where(
                    active_frames <= 1,
                    torch.zeros_like(cur_log_m),
                    torch.clamp((cur_log_m - prev_log_m) * 0.5, -2.0, 2.0),
                )
                energy_delta[:, t] = ed_t
                prev_log_m = torch.where(act_t, cur_log_m, prev_log_m)

            # Vibrato-safe local-max vocal harmonic score (0.60/0.40 fast EMA, 3x valleys, 3x avg)
            avg_bin_p = (total_e / HALO_BINS).clamp_min(1e-30).unsqueeze(-1)
            p_c = fast_p_all[:, :, 4:96]
            p_l1 = fast_p_all[:, :, 3:95]
            p_r1 = fast_p_all[:, :, 5:97]
            v_l = torch.minimum(p_l1, fast_p_all[:, :, 2:94])
            v_r = torch.minimum(p_r1, fast_p_all[:, :, 6:98])
            peaks = (
                (p_c >= p_l1) & (p_c >= p_r1) & (p_c > v_l * 3.0) & (p_c > v_r * 3.0) & (p_c > avg_bin_p * 3.0)
            ).float().sum(dim=-1)
            harm_score = torch.clamp(peaks / 4.0, 0.0, 1.0)

            sig_on = (~is_sil).float()
            feats = torch.cat(
                [
                    f_erb,
                    f_ms,
                    f_delta,
                    f_bin_rel,
                    flatness.unsqueeze(-1),
                    harm_score.unsqueeze(-1),
                    vocal_ratio.unsqueeze(-1),
                    low_hum_ratio.unsqueeze(-1),
                    mean_flux.unsqueeze(-1),
                    energy_delta.unsqueeze(-1),
                    pitch_coh.unsqueeze(-1),
                    pitch_lag_norm.unsqueeze(-1),
                    sig_on.unsqueeze(-1),
                ],
                dim=-1,
            )
            feats = torch.where(is_sil.unsqueeze(-1), torch.zeros_like(feats), feats)
        return spec, feats, is_sil

    def forward(self, noisy: torch.Tensor, qat: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        spec, feats, is_sil = self.analyze_frames(noisy)
        enc = torch.tanh(self.enc(feats, qat))
        h1 = self.gru1(enc, is_sil, qat)
        h2 = self.gru2(h1, is_sil, qat)
        h = 0.5 * (h1 + h2)

        band_g = torch.sigmoid(self.mag_head(h, qat))  # [B, T, 32]
        bin_rel = feats[:, :, HALO_BANDS * 3 : HALO_BANDS * 3 + REFINE_BINS]  # [B, T, 96]
        refine_in = torch.cat([h, bin_rel], dim=-1)  # [B, T, 224]
        refine_g = torch.clamp(2.0 * torch.sigmoid(self.refine_head(refine_in, qat)), 0.0, 2.0)  # [B, T, 96]
        vad_logits = self.vad_head(h, qat).squeeze(-1)  # [B, T]

        sil_exp = is_sil.unsqueeze(-1)
        band_g = torch.where(sil_exp, torch.ones_like(band_g), band_g)
        refine_g = torch.where(sil_exp, torch.ones_like(refine_g), refine_g)

        # Center-aligned ERB interpolation + real 96-bin refinement (zero phase distortion)
        g_bins = band_g @ self.interp_ctr  # [B, T, 513]
        g_lo = torch.clamp(g_bins[:, :, :REFINE_BINS] * refine_g, 0.0, 1.0)
        g_hi = torch.clamp(g_bins[:, :, REFINE_BINS:], 0.0, 1.0)
        g_full = torch.cat([g_lo, g_hi], dim=-1)

        out_spec = torch.complex(spec.real * g_full, spec.imag * g_full)
        td = torch.fft.irfft(out_spec, n=HALO_FFT, dim=-1, norm="backward")[:, :, :HALO_WIN] * self.win
        y0 = td[:, :, :HALO_HOP]
        y1 = td[:, :, HALO_HOP:]
        prev_tail = F.pad(y1[:, :-1], (0, 0, 1, 0))
        out_wav = (y0 + prev_tail).reshape(noisy.shape[0], -1)
        return out_wav, vad_logits, band_g, refine_g, is_sil

    def export_rcdn(self) -> bytes:
        body = bytearray(struct.pack("<BBBB", HALO_BANDS, HIDDEN, REFINE_BINS, GRU_LAYERS))
        body += self.enc.export_bytes()
        body += self.gru1.export_bytes()
        body += self.gru2.export_bytes()
        body += self.mag_head.export_bytes()
        body += self.refine_head.export_bytes()
        body += self.vad_head.export_bytes()
        header = struct.pack("<4sII", b"RCDN", 2, len(body))
        return header + bytes(body)


def halo_loss(
    est: torch.Tensor,
    clean: torch.Tensor,
    noisy: torch.Tensor,
    vad_logits: torch.Tensor,
    band_g: torch.Tensor,
    refine_g: torch.Tensor,
    is_sil: torch.Tensor,
) -> torch.Tensor:
    n = min(est.shape[-1], clean.shape[-1])
    est_a = est[:, HALO_HOP:n]
    cln_a = clean[:, : n - HALO_HOP]
    nsy_a = noisy[:, : n - HALO_HOP]

    c_pow = (cln_a * cln_a).mean(dim=-1)
    is_speech = c_pow > 1e-10

    # 1. Speech-only multi-resolution STFT loss (RMS-normalized so -48..-2 dBFS receive equal gradients)
    stft_loss = torch.tensor(0.0, device=est.device)
    if is_speech.any():
        e_sp = est_a[is_speech]
        c_sp = cln_a[is_speech]
        norm_scale = (0.15 / c_pow[is_speech].clamp_min(1e-10).sqrt()).unsqueeze(-1)
        e_norm = e_sp * norm_scale
        c_norm = c_sp * norm_scale
        for n_fft in (512, 1024, 2048):
            win = torch.hann_window(n_fft, device=est.device)
            se = torch.stft(e_norm, n_fft, n_fft // 4, window=win, return_complex=True)
            sc = torch.stft(c_norm, n_fft, n_fft // 4, window=win, return_complex=True)
            me = torch.abs(se).clamp_min(1e-7) ** 0.3
            mc = torch.abs(sc).clamp_min(1e-7) ** 0.3
            ce = se / (torch.abs(se).clamp_min(1e-7) ** 0.7)
            cc = sc / (torch.abs(sc).clamp_min(1e-7) ** 0.7)
            stft_loss = stft_loss + F.l1_loss(me, mc) + 0.35 * F.l1_loss(torch.view_as_real(ce), torch.view_as_real(cc))

    # 2. Scale-Dependent SDR (SD-SDR) + SI-SDR + unity-RMS log-gain anchor (zero alpha scale nullspace!)
    sdr_loss = torch.tensor(0.0, device=est.device)
    rms_loss = torch.tensor(0.0, device=est.device)
    if is_speech.any():
        e_s = est_a[is_speech]
        c_s = cln_a[is_speech]
        e_s = e_s - e_s.mean(dim=-1, keepdim=True)
        c_s = c_s - c_s.mean(dim=-1, keepdim=True)
        sig_pow = torch.sum(c_s * c_s, dim=-1) + 1e-10
        err_pow = torch.sum((e_s - c_s) ** 2, dim=-1) + 1e-10
        sd_sdr = 10.0 * torch.log10(sig_pow / err_pow)
        proj = (torch.sum(e_s * c_s, dim=-1, keepdim=True) / sig_pow.unsqueeze(-1)) * c_s
        noise = e_s - proj
        si_sdr = 10.0 * torch.log10((torch.sum(proj * proj, dim=-1) + 1e-10) / (torch.sum(noise * noise, dim=-1) + 1e-10))
        # 0.45 * SD-SDR + 0.15 * SI-SDR (identical Wiener optimum on noisy speech, zero alpha scale nullspace!)
        sdr_loss = -sd_sdr.clamp(-20.0, 40.0).mean() * 0.45 - si_sdr.clamp(-20.0, 35.0).mean() * 0.15

        e_rms = (est_a[is_speech] * est_a[is_speech]).mean(dim=-1).clamp_min(1e-12).sqrt()
        c_rms = c_pow[is_speech].clamp_min(1e-12).sqrt()
        rms_loss = (e_rms / c_rms).clamp_min(1e-4).log().abs().mean() * 0.80

    # 2b. Clean pass-through unity-RMS + bilinear gauge anchor (masks out is_sil frames cleanly!)
    clean_loss = torch.tensor(0.0, device=est.device)
    is_clean = is_speech & (((nsy_a - cln_a) ** 2).mean(dim=-1) < 1e-10)
    if is_clean.any():
        e_cln_rms = (est_a[is_clean] * est_a[is_clean]).mean(dim=-1).clamp_min(1e-12).sqrt()
        c_cln_rms = c_pow[is_clean].clamp_min(1e-12).sqrt()
        cln_rms_anchor = (e_cln_rms / c_cln_rms).clamp_min(1e-4).log().abs().mean() * 2.0

        cln_act = (~is_sil[is_clean]).float().unsqueeze(-1)  # [B_cln, T, 1]
        act_denom = cln_act.sum().clamp_min(1.0)
        bg_pen = (F.relu(0.90 - band_g[is_clean]) * cln_act).sum() / (act_denom * HALO_BANDS)
        rg_pen = ((refine_g[is_clean] - 1.0).abs() * cln_act).sum() / (act_denom * REFINE_BINS)
        clean_loss = cln_rms_anchor + 0.10 * bg_pen + 0.05 * rg_pen

    # 3. Pure-noise RMS + STFT hinge at -42 dB (`clamp_min(1e-4)` prevents logit saturation & speech over-suppression)
    noise_loss = torch.tensor(0.0, device=est.device)
    n_pow = (nsy_a * nsy_a).mean(dim=-1)
    is_pure_noise = (~is_speech) & (n_pow > 1e-10)
    if is_pure_noise.any():
        target_ratio = 10.0 ** (-42.0 / 20.0)
        log_target = math.log(target_ratio)
        in_rms = n_pow[is_pure_noise].clamp_min(1e-10).sqrt()
        e_pn = est_a[is_pure_noise] / in_rms.unsqueeze(-1)
        n_pn = nsy_a[is_pure_noise] / in_rms.unsqueeze(-1)
        ratio = (e_pn * e_pn).mean(dim=-1).clamp_min(1e-8).sqrt()
        rms_hinge = F.relu(ratio - target_ratio).mean() * 2.5 + F.relu(torch.log(ratio.clamp_min(1e-4)) - log_target).mean() * 0.30

        win1024 = torch.hann_window(1024, device=est.device)
        se_pn = torch.abs(torch.stft(e_pn, 1024, 256, window=win1024, return_complex=True)).clamp_min(1e-4)
        sn_pn = torch.abs(torch.stft(n_pn, 1024, 256, window=win1024, return_complex=True)).clamp_min(1e-4)
        stft_hinge = F.relu((se_pn ** 0.3) - ((sn_pn * target_ratio).clamp_min(1e-4) ** 0.3)).mean() * 1.0
        noise_loss = rms_hinge + stft_hinge

    # 4. Active-frame level-relative VAD BCE loss (masked off exact digital silence)
    cln_frames = clean[:, : (vad_logits.shape[1] * HALO_HOP)].reshape(clean.shape[0], vad_logits.shape[1], HALO_HOP)
    fr_rms = cln_frames.pow(2).mean(dim=-1).sqrt()
    clip_peak_rms = fr_rms.amax(dim=-1, keepdim=True)
    thresh = torch.maximum(clip_peak_rms * 0.08, torch.full_like(clip_peak_rms, 1e-4))
    vad_target = ((fr_rms > thresh) & is_speech.unsqueeze(-1)).float()
    act_mask = (~is_sil).float()
    vad_bce = F.binary_cross_entropy_with_logits(vad_logits, vad_target, reduction="none")
    vad_loss = ((vad_bce * act_mask).sum() / act_mask.sum().clamp_min(1.0)) * 0.20

    return stft_loss + sdr_loss + rms_loss + clean_loss + noise_loss + vad_loss


def load_rcdn_into_numpy_ref(blob: bytes) -> dict[str, Any]:
    """Exact NumPy parser mirroring `halo.rs::HaloModel::from_bytes`."""
    magic, ver, plen = struct.unpack_from("<4sII", blob, 0)
    assert magic == b"RCDN" and ver == 2 and plen == len(blob) - 12
    raw = blob[12:]
    bands, hidden, refine_bins, layers = struct.unpack_from("<BBBB", raw, 0)
    assert layers == GRU_LAYERS
    pos = 4

    def read_dense(ind: int, outd: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal pos
        sc = np.frombuffer(raw, dtype="<f4", count=outd, offset=pos).copy()
        pos += 4 * outd
        assert np.all(np.isfinite(sc)) and np.all((sc > 0.0) & (sc < 16.0))
        w = np.frombuffer(raw, dtype=np.int8, count=ind * outd, offset=pos).astype(np.float32).reshape(ind, outd)
        pos += ind * outd
        b = np.frombuffer(raw, dtype=np.int8, count=outd, offset=pos).astype(np.float32)
        pos += outd
        return sc, w, b

    def read_gru(ind: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nonlocal pos
        s3 = 3 * h
        sc = np.frombuffer(raw, dtype="<f4", count=s3, offset=pos).copy()
        pos += 4 * s3
        assert np.all(np.isfinite(sc)) and np.all((sc > 0.0) & (sc < 16.0))
        wi = np.frombuffer(raw, dtype=np.int8, count=ind * s3, offset=pos).astype(np.float32).reshape(ind, s3)
        pos += ind * s3
        wr = np.frombuffer(raw, dtype=np.int8, count=h * s3, offset=pos).astype(np.float32).reshape(h, s3)
        pos += h * s3
        b = np.frombuffer(raw, dtype=np.int8, count=s3, offset=pos).astype(np.float32)
        pos += s3
        return sc, wi, wr, b

    enc = read_dense(bands * 3 + refine_bins + FEAT_EXTRA, hidden)
    gru1 = read_gru(hidden, hidden)
    gru2 = read_gru(hidden, hidden)
    mag = read_dense(hidden, bands)
    refine = read_dense(hidden + refine_bins, refine_bins) if refine_bins > 0 else (np.zeros(0, dtype=np.float32), np.zeros((hidden, 0), dtype=np.float32), np.zeros(0, dtype=np.float32))
    vad = read_dense(hidden, 1)
    assert pos == len(raw), f"Unconsumed bytes: {pos} != {len(raw)}"
    return {
        "bands": bands,
        "hidden": hidden,
        "refine_bins": refine_bins,
        "layers": layers,
        "enc": enc,
        "gru1": gru1,
        "gru2": gru2,
        "mag": mag,
        "refine": refine,
        "vad": vad,
    }


def _run_numpy_halo_step(
    parsed: dict[str, Any],
    feats: np.ndarray,
    is_sil: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sc_e, we, be = parsed["enc"]
    sc1, wi1, wr1, bg1 = parsed["gru1"]
    sc2, wi2, wr2, bg2 = parsed["gru2"]
    sc_m, wm, bm = parsed["mag"]
    sc_r, wr_h, br_h = parsed["refine"]
    sc_v, wv, bv = parsed["vad"]
    h = parsed["hidden"]
    s1 = np.zeros(h, dtype=np.float32)
    s2 = np.zeros(h, dtype=np.float32)
    mags, refs, vads = [], [], []
    sz1, sr1, sn1 = sc1[:h], sc1[h : 2 * h], sc1[2 * h :]
    sz2, sr2, sn2 = sc2[:h], sc2[h : 2 * h], sc2[2 * h :]

    for f, sil in zip(feats, is_sil):
        if sil:
            s1 = s1 * np.float32(0.90)
            s2 = s2 * np.float32(0.90)
            mags.append(np.ones(parsed["bands"], dtype=np.float32))
            refs.append(np.ones(parsed["refine_bins"], dtype=np.float32))
            vads.append(np.float32(0.0))
            continue
        e = np.tanh((f @ we + be) * sc_e)
        z1 = 1.0 / (1.0 + np.exp(-((e @ wi1[:, :h] + s1 @ wr1[:, :h] + bg1[:h]) * sz1)))
        r1 = (1.0 / (1.0 + np.exp(-((e @ wi1[:, h : 2 * h] + s1 @ wr1[:, h : 2 * h] + bg1[h : 2 * h]) * sr1)))) * s1
        n1 = np.tanh((e @ wi1[:, 2 * h :] + r1 @ wr1[:, 2 * h :] + bg1[2 * h :]) * sn1)
        s1 = z1 * s1 + (1.0 - z1) * n1

        z2 = 1.0 / (1.0 + np.exp(-((s1 @ wi2[:, :h] + s2 @ wr2[:, :h] + bg2[:h]) * sz2)))
        r2 = (1.0 / (1.0 + np.exp(-((s1 @ wi2[:, h : 2 * h] + s2 @ wr2[:, h : 2 * h] + bg2[h : 2 * h]) * sr2)))) * s2
        n2 = np.tanh((s1 @ wi2[:, 2 * h :] + r2 @ wr2[:, 2 * h :] + bg2[2 * h :]) * sn2)
        s2 = z2 * s2 + (1.0 - z2) * n2

        hv = 0.5 * (s1 + s2)
        mags.append((1.0 / (1.0 + np.exp(-((hv @ wm + bm) * sc_m)))).astype(np.float32))
        nb = parsed["bands"]
        nr = parsed["refine_bins"]
        bin_rel = f[nb * 3 : nb * 3 + nr]
        refine_in = np.concatenate([hv, bin_rel])
        refs.append(np.clip(2.0 / (1.0 + np.exp(-((refine_in @ wr_h + br_h) * sc_r))), 0.0, 2.0).astype(np.float32))
        vads.append(np.float32((1.0 / (1.0 + np.exp(-((hv @ wv + bv) * sc_v))))[0]))
    return np.asarray(mags), np.asarray(refs), np.asarray(vads).reshape(-1)


def _synth_numpy_cola(wav: np.ndarray, mag_np: np.ndarray, refine_np: np.ndarray) -> np.ndarray:
    """Exact COLA synthesis matching `halo.rs::HaloState::process_frame` at `focus=0, studio=False`."""
    win = np.array([math.sin(math.pi * (i + 0.5) / HALO_WIN) for i in range(HALO_WIN)], dtype=np.float32)
    n_t = wav.size // HALO_HOP
    prev_in = np.zeros(HALO_HOP, dtype=np.float32)
    synth_tail = np.zeros(HALO_HOP, dtype=np.float32)
    out = np.zeros(n_t * HALO_HOP, dtype=np.float32)
    for t in range(n_t):
        inp = wav[t * HALO_HOP : (t + 1) * HALO_HOP]
        buf = np.zeros(HALO_FFT, dtype=np.float64)
        buf[:HALO_HOP] = (prev_in * win[:HALO_HOP]).astype(np.float64)
        buf[HALO_HOP:HALO_WIN] = (inp * win[HALO_HOP:]).astype(np.float64)
        prev_in = inp
        spec = np.fft.rfft(buf, n=HALO_FFT, norm="backward")
        g_bins = mag_np[t] @ INTERP_CTR_NP
        g_bins[:REFINE_BINS] = np.clip(g_bins[:REFINE_BINS] * refine_np[t], 0.0, 1.0)
        g_bins[REFINE_BINS:] = np.clip(g_bins[REFINE_BINS:], 0.0, 1.0)
        td = np.fft.irfft(spec * g_bins.astype(np.float64), n=HALO_FFT, norm="backward")[:HALO_WIN].astype(np.float32) * win
        out[t * HALO_HOP : (t + 1) * HALO_HOP] = td[:HALO_HOP] + synth_tail
        synth_tail = td[HALO_HOP:]
    return out


def _make_vibrato_speech(n: int, target_dbfs: float) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / SR
    f0 = 165.0 + 22.0 * np.sin(2.0 * math.pi * 2.3 * t)
    ph = np.cumsum(2.0 * math.pi * f0 / SR)
    formants = [(650.0, 120.0, 1.0), (1600.0, 180.0, 0.65), (2700.0, 220.0, 0.35), (3700.0, 300.0, 0.18)]
    x = np.zeros(n, dtype=np.float64)
    for h in range(1, 25):
        fh = f0 * h
        g = np.zeros(n, dtype=np.float64)
        for fc, bw, a in formants:
            g += a * np.exp(-0.5 * ((fh - fc) / bw) ** 2)
        x += (g / math.sqrt(h)) * np.sin(h * ph)
    x *= 0.4 + 0.6 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 3.2 * t))
    rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
    return (x * ((10.0 ** (target_dbfs / 20.0)) / rms)).astype(np.float32)


def _make_paused_vibrato(n: int, target_dbfs: float, on_s: float = 0.30, off_s: float = 0.30, ramp_ms: float = 4.0) -> np.ndarray:
    base = _make_vibrato_speech(n, 0.0).astype(np.float64)
    env = np.zeros(n, dtype=np.float64)
    on_n, off_n = int(on_s * SR), int(off_s * SR)
    ramp = int(ramp_ms * SR / 1000.0)
    pos = 0
    while pos < n:
        end = min(pos + on_n, n)
        seg = np.ones(end - pos, dtype=np.float64)
        r_in = min(ramp, seg.size // 2)
        if r_in > 0:
            seg[:r_in] = 0.5 * (1.0 - np.cos(math.pi * np.arange(r_in) / r_in))
            seg[-r_in:] = 0.5 * (1.0 + np.cos(math.pi * np.arange(r_in) / r_in))
        env[pos:end] = seg
        pos += on_n + off_n
    x = base * env
    rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
    return (x * ((10.0 ** (target_dbfs / 20.0)) / rms)).astype(np.float32)


def self_test() -> None:
    torch.manual_seed(11)
    net = HaloNet().eval()
    wav = torch.randn(1, HALO_HOP * 16) * 0.1
    wav[:, : HALO_HOP * 2] = 0.0  # Leading digital silence
    wav[:, HALO_HOP * 6 : HALO_HOP * 9] = 0.0  # Mid-clip digital silence (tests non-zero gru_state *= 0.90 parity!)
    with torch.no_grad():
        _, feats, is_sil = net.analyze_frames(wav)
        out_pt, vad_logits, band_g, refine_g, is_sil_f = net(wav, qat=True)
        vad_pt = torch.where(is_sil_f, torch.zeros_like(vad_logits), torch.sigmoid(vad_logits)).squeeze(0).numpy()
        mag_pt = band_g.squeeze(0).numpy()
        ref_pt = refine_g.squeeze(0).numpy()
        wav_pt = out_pt.squeeze(0).numpy()
    blob = net.export_rcdn()
    assert len(blob) == 253_205, f"Expected exact 253,205 B denoise.bin, got {len(blob)} B"
    parsed = load_rcdn_into_numpy_ref(blob)
    mag_np, ref_np, vad_np = _run_numpy_halo_step(parsed, feats.squeeze(0).numpy(), is_sil.squeeze(0).numpy())
    wav_np = _synth_numpy_cola(wav.squeeze(0).numpy(), mag_np, ref_np)
    d_mag = float(np.max(np.abs(mag_pt - mag_np)))
    d_ref = float(np.max(np.abs(ref_pt - ref_np)))
    d_vad = float(np.max(np.abs(vad_pt - vad_np)))
    d_wav = float(np.max(np.abs(wav_pt - wav_np)))
    assert d_mag < 1e-4 and d_ref < 1e-4 and d_vad < 1e-4 and d_wav < 1e-4, (
        f"QAT vs RCDN mismatch: mag={d_mag}, ref={d_ref}, vad={d_vad}, wav={d_wav}"
    )

    # Autograd + halo_loss backward verification for BOTH qat=False and qat=True
    # (covers SD-SDR, unity-RMS anchor, clean pass-through bilinear gauge anchor on is_clean, and bin_rel skip refine_head!)
    net_train = HaloNet().train()
    n_sm = HALO_HOP * 16
    rng_st = np.random.default_rng(19)
    sp_st = _make_vibrato_speech(n_sm, -18.0)
    nz_st = (_make_pink_kellet(n_sm, rng_st) * float(10.0 ** (-26.0 / 20.0))).astype(np.float32)
    b_clean_mid = sp_st.copy()
    b_clean_mid[HALO_HOP * 6 : HALO_HOP * 9] = 0.0
    b_noise_lead = nz_st.copy()
    b_noise_lead[: HALO_HOP * 3] = 0.0
    b_noisy = torch.stack([
        torch.from_numpy((sp_st + nz_st).astype(np.float32)),
        torch.from_numpy(b_clean_mid),
        torch.from_numpy(b_noise_lead),
        torch.zeros(n_sm, dtype=torch.float32),
    ])
    b_clean = torch.stack([
        torch.from_numpy(sp_st),
        torch.from_numpy(b_clean_mid.copy()),
        torch.zeros(n_sm, dtype=torch.float32),
        torch.zeros(n_sm, dtype=torch.float32),
    ])
    c_pow_chk = (b_clean[:, : n_sm - HALO_HOP] ** 2).mean(dim=-1)
    is_clean_chk = (c_pow_chk > 1e-10) & (((b_noisy[:, : n_sm - HALO_HOP] - b_clean[:, : n_sm - HALO_HOP]) ** 2).mean(dim=-1) < 1e-10)
    assert is_clean_chk.tolist() == [False, True, False, False], f"Unexpected is_clean mask: {is_clean_chk.tolist()}"
    for qat_flag in (False, True):
        net_train.zero_grad(set_to_none=True)
        est_t, vad_t, bg_t, rg_t, sil_t = net_train(b_noisy, qat=qat_flag)
        loss_t = halo_loss(est_t, b_clean, b_noisy, vad_t, bg_t, rg_t, sil_t)
        assert torch.isfinite(loss_t), f"Non-finite halo_loss at qat={qat_flag}: {loss_t}"
        loss_t.backward()
        for pname, p in net_train.named_parameters():
            assert p.grad is not None and torch.all(torch.isfinite(p.grad)), f"Bad grad on {pname} at qat={qat_flag}"
        assert net_train.refine_head.w.shape == (HIDDEN + REFINE_BINS, REFINE_BINS)

    # Verify VocalSet singer parser, 24 kHz LP aug, and 0 s-preamble active crop
    assert _parse_vocalset_singer("f1_row_vibrato.wav") == "f1"
    assert _parse_vocalset_singer("m11_scales_c_fast_forte_e.wav") == "m11"
    assert _parse_vocalset_singer("female4_arpeggios.wav") == "f4"
    assert _parse_vocalset_singer("scales_vocal_fry.wav") is None
    lp_chk = _apply_bandlimit_aug(sp_st, rng_st)
    assert lp_chk.shape == sp_st.shape and np.all(np.isfinite(lp_chk))
    ds_chk = HaloMixtureDataset([], [], [], [], seg_frames=16, size=4, seed=7)
    sil_sp = np.concatenate([np.zeros(SR // 2, dtype=np.float32), _make_vibrato_speech(SR, -18.0)])
    ac_chk = ds_chk._active_crop(sil_sp, rng_st, HALO_HOP * 16)
    assert ac_chk.shape == (HALO_HOP * 16,) and float(np.max(np.abs(ac_chk[: HALO_HOP * 2]))) > 1e-3

    # Verify EMA state_dict update + load_state_dict handles non-float buffers (e.g. int64 bin_to_erb_idx) cleanly
    ema_test = {k: v.detach().clone() for k, v in net_train.state_dict().items()}
    with torch.no_grad():
        for k, v in net_train.state_dict().items():
            if v.is_floating_point():
                ema_test[k].mul_(0.96).add_(v, alpha=0.04)
            else:
                ema_test[k].copy_(v)
    net_train.load_state_dict(ema_test)

    # Exact level invariance of ALL 201 features across -90, -45, -18, -3, +12 dBFS
    f_ref_lvl = None
    max_lvl_diff = 0.0
    for dbfs in (-90.0, -45.0, -18.0, -3.0, 12.0):
        sp = torch.from_numpy(_make_vibrato_speech(HALO_HOP * 80, dbfs)).unsqueeze(0)
        with torch.no_grad():
            _, f_cur, _ = net.analyze_frames(sp)
        if f_ref_lvl is None:
            f_ref_lvl = f_cur
        else:
            max_lvl_diff = max(max_lvl_diff, float((f_cur - f_ref_lvl).abs().max().item()))
    assert max_lvl_diff < 1e-3, f"201-dim gain invariance violated: {max_lvl_diff}"

    # Exact silence invariance: sil=0.0 s vs sil=1.0 s (hop-aligned) produces 0.0 diff; f_delta/energy_delta non-zero on frame 2!
    sp18 = _make_vibrato_speech(SR, -18.0)
    with torch.no_grad():
        _, f0, _ = net.analyze_frames(torch.from_numpy(sp18).unsqueeze(0))
        inp1s = np.concatenate([np.zeros(SR, dtype=np.float32), sp18])
        _, f1s, _ = net.analyze_frames(torch.from_numpy(inp1s).unsqueeze(0))
    sil_diff = float((f1s[:, 160:, :] - f0).abs().max().item())
    assert sil_diff < 1e-6, f"sil=0s vs sil=1s invariance violated: {sil_diff}"

    # Verify f_delta[64..96] & energy_delta[197] are 0.0 on frame 1 (active_frames==1) and non-zero on frame 2 (active_frames==2)!
    assert float(f0[0, 0, 64:96].abs().max().item()) == 0.0, "f_delta must be 0 on frame 1"
    assert float(f0[0, 0, 197].abs().item()) == 0.0, "energy_delta must be 0 on frame 1"
    fd_frame2 = float(f0[0, 1, 64:96].abs().max().item())
    ed_frame2 = float(f0[0, 1, 197].abs().item())
    assert fd_frame2 > 1e-3 and ed_frame2 > 1e-3, f"f_delta/energy_delta must be non-zero on frame 2: fd={fd_frame2}, ed={ed_frame2}"
    bin_rel_max = float(f0[0, 20:, 96:192].abs().max().item())
    assert 0.1 < bin_rel_max <= 3.0, f"bin_rel out of expected active range: {bin_rel_max}"

    rng = np.random.default_rng(7)
    pk = _make_pink_kellet(SR, rng) * (10.0 ** (-26.0 / 20.0))
    inp_edge = np.concatenate([np.zeros(2998, dtype=np.float32), pk])[: ((2998 + SR) // HALO_HOP) * HALO_HOP]
    with torch.no_grad():
        _, f_edge, _ = net.analyze_frames(torch.from_numpy(inp_edge).unsqueeze(0))
    edge_ms_ex = float(f_edge[0, 30, 32:64].mean().item())
    assert edge_ms_ex < 0.35, f"2-smp edge onset settle failed: MS_excess={edge_ms_ex:.3f}"

    # Burst-cliff recovery: +-4.0 burst -> -45 dBFS speech
    sp45 = _make_vibrato_speech(SR, -45.0)
    burst = np.array([[4.0, -4.0, 0.0, 0.0][i % 4] for i in range(256)], dtype=np.float32)
    inp_b = np.concatenate([burst, sp45])[: ((256 + SR) // HALO_HOP) * HALO_HOP]
    with torch.no_grad():
        _, f_ref45, _ = net.analyze_frames(torch.from_numpy(sp45).unsqueeze(0))
        _, f_b4, _ = net.analyze_frames(torch.from_numpy(inp_b).unsqueeze(0))
    burst_bias = abs(float(f_b4[0, 40, 0:32].mean().item() - f_ref45[0, 40, 0:32].mean().item()))
    assert burst_bias < 0.15, f"Burst-cliff recovery bias too large: {burst_bias:.3f}"

    # Pitch coherence (feat[198]) & normalized pitch lag (feat[199]): vibrato speech (~165 Hz -> lag~72/192=0.375) vs pink noise
    with torch.no_grad():
        _, f_pk, _ = net.analyze_frames(torch.from_numpy(pk).unsqueeze(0))
    pk_pitch = float(f_pk[0, 20:, 198].mean().item())
    sp_pitch = float(f0[0, 20:, 198].mean().item())
    sp_lag = float(f0[0, 20:, 199].mean().item())
    assert pk_pitch < 0.40 and sp_pitch > 0.75 and (sp_pitch - pk_pitch) > 0.45, (
        f"pitch_coh separation weak: pink={pk_pitch:.3f}, speech={sp_pitch:.3f}"
    )
    assert 0.25 < sp_lag < 0.55, f"pitch_lag_norm unexpected for 165 Hz speech: {sp_lag:.3f}"
    print(
        f"[self-test] HALO RCDN ({len(blob)} B) PASS | QAT parity=({d_mag:.2e},{d_ref:.2e},{d_vad:.2e},{d_wav:.2e}) | "
        f"102dB gain-inv={max_lvl_diff:.2e} | sil0vs1={sil_diff:.2e} | 2smp_ex={edge_ms_ex:+.3f} | "
        f"burst_bias={burst_bias:.3f} | pitch(pk={pk_pitch:.3f},sp={sp_pitch:.3f},lag={sp_lag:.3f}) | f_delta_f2={fd_frame2:.3f}",
        flush=True,
    )


def _si_sdr_np(est: np.ndarray, ref: np.ndarray) -> float:
    e = est.astype(np.float64) - np.mean(est)
    r = ref.astype(np.float64) - np.mean(ref)
    proj = (np.dot(e, r) / (np.dot(r, r) + 1e-12)) * r
    err = e - proj
    return float(10.0 * math.log10((np.dot(proj, proj) + 1e-12) / (np.dot(err, err) + 1e-12)))


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true > 0.5]
    neg = y_score[y_true <= 0.5]
    if pos.size == 0 or neg.size == 0:
        return 0.0
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, all_s.size + 1, dtype=np.float64)
    sum_pos = float(np.sum(ranks[: pos.size]))
    return (sum_pos - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size)


def evaluate_formal_gates(model: HaloNet, manifest: dict[str, Any], device: torch.device, blob: bytes) -> dict[str, Any]:
    model.eval()
    rng = np.random.default_rng(20261228)
    test_clean = manifest["clean_test"]
    test_noise = manifest["noises_test"]
    seg_len = 256 * HALO_HOP

    sisdr_imps: list[float] = []
    vad_trues: list[np.ndarray] = []
    vad_scores: list[np.ndarray] = []
    clean_sisdrs: list[float] = []
    vocal_drifts_db: list[float] = []

    def _run_model(sig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_use = (sig.size // HALO_HOP) * HALO_HOP
        t_in = torch.from_numpy(sig[:n_use].astype(np.float32)).unsqueeze(0).to(device)
        est, vad_l, _, _, is_sil = model(t_in, qat=True)
        vad_p = torch.where(is_sil, torch.zeros_like(vad_l), torch.sigmoid(vad_l))
        return est.squeeze(0).cpu().numpy(), vad_p.squeeze(0).cpu().numpy()

    with torch.no_grad():
        # 1. Held-out speaker-disjoint noisy test set (-5, 0, +5, +10, +15 dB SNR)
        for i in range(150):
            rec = test_clean[i % len(test_clean)]
            c = _decode_audio_48k(Path(rec["path"]))
            if c is None or c.size < HALO_HOP * 40:
                continue
            if c.size >= seg_len:
                c = c[:seg_len]
            else:
                buf = np.zeros(seg_len, dtype=np.float32)
                buf[: c.size] = c
                c = buf
            c_rms = float(np.sqrt(np.mean(c * c)) + 1e-8)
            c = (c / c_rms * 0.12).astype(np.float32)

            if i < 40:
                ec, _ = _run_model(c)
                clean_sisdrs.append(_si_sdr_np(ec[HALO_HOP:seg_len], c[: seg_len - HALO_HOP]))
                e_rms = float(np.sqrt(np.mean(ec[HALO_HOP:seg_len] ** 2)) + 1e-12)
                c_r = float(np.sqrt(np.mean(c[: seg_len - HALO_HOP] ** 2)) + 1e-12)
                vocal_drifts_db.append(abs(20.0 * math.log10(e_rms / c_r)))

            snr_db = [-5.0, 0.0, 5.0, 10.0, 15.0][i % 5]
            if i % 2 == 0 and test_noise:
                n = _decode_audio_48k(Path(test_noise[i % len(test_noise)]))
                noise = _synth_noise(seg_len, rng) if (n is None or n.size < seg_len) else n[:seg_len]
            else:
                noise = _synth_noise(seg_len, rng)
            n_rms = float(np.sqrt(np.mean(noise * noise)) + 1e-8)
            noisy = np.clip(c + (noise / n_rms) * (0.12 / (10.0 ** (snr_db / 20.0))), -0.99, 0.99).astype(np.float32)
            en, vp = _run_model(noisy)
            ref = c[: seg_len - HALO_HOP]
            inp = noisy[: seg_len - HALO_HOP]
            sisdr_imps.append(_si_sdr_np(en[HALO_HOP:seg_len], ref) - _si_sdr_np(inp, ref))

            cf = c[: 256 * HALO_HOP].reshape(256, HALO_HOP)
            fr_rms = np.sqrt(np.mean(cf * cf, axis=-1))
            thr = max(float(np.max(fr_rms)) * 0.08, 1e-4)
            vad_trues.append((fr_rms > thr).astype(np.float32))
            vad_scores.append(vp)

        # 1b. Stratified multi-speaker / multi-corpus 150-clip held-out test set
        # Deterministically shuffled across ALL held-out speakers & ALL test_noise files with random crop offsets!
        rng_strat = np.random.default_rng(20261229)
        by_spk: dict[tuple[str, str], list[dict[str, str]]] = {}
        for rec in test_clean:
            by_spk.setdefault((rec.get("corpus", ""), rec.get("speaker", "")), []).append(rec)
        spk_keys = sorted(by_spk.keys())
        rng_strat.shuffle(spk_keys)
        for sk in spk_keys:
            rng_strat.shuffle(by_spk[sk])
        strat_clean_order: list[dict[str, str]] = []
        round_idx = 0
        while len(strat_clean_order) < 200 and spk_keys:
            added = False
            for sk in spk_keys:
                lst = by_spk[sk]
                if round_idx < len(lst):
                    strat_clean_order.append(lst[round_idx])
                    added = True
                    if len(strat_clean_order) >= 200:
                        break
            if not added:
                break
            round_idx += 1
        strat_noise_order = list(test_noise)
        rng_strat.shuffle(strat_noise_order)

        stratified_imps: list[float] = []
        for idx_s, rec in enumerate(strat_clean_order):
            if len(stratified_imps) >= 150:
                break
            c = _decode_audio_48k(Path(rec["path"]))
            if c is None or c.size < HALO_HOP * 40:
                continue
            if c.size >= seg_len:
                off_c = int(rng_strat.integers(0, c.size - seg_len + 1))
                c = c[off_c : off_c + seg_len]
            else:
                buf = np.zeros(seg_len, dtype=np.float32)
                buf[: c.size] = c
                c = buf
            c_rms = float(np.sqrt(np.mean(c * c)) + 1e-8)
            c = (c / c_rms * 0.12).astype(np.float32)

            snr_db = [-5.0, 0.0, 5.0, 10.0, 15.0][len(stratified_imps) % 5]
            if len(stratified_imps) % 2 == 0 and strat_noise_order:
                n = _decode_audio_48k(Path(strat_noise_order[idx_s % len(strat_noise_order)]))
                if n is None or n.size < seg_len:
                    noise = _synth_noise(seg_len, rng_strat)
                else:
                    off_n = int(rng_strat.integers(0, n.size - seg_len + 1))
                    noise = n[off_n : off_n + seg_len]
            else:
                noise = _synth_noise(seg_len, rng_strat)
            n_rms = float(np.sqrt(np.mean(noise * noise)) + 1e-8)
            noisy = np.clip(c + (noise / n_rms) * (0.12 / (10.0 ** (snr_db / 20.0))), -0.99, 0.99).astype(np.float32)
            en, _ = _run_model(noisy)
            ref = c[: seg_len - HALO_HOP]
            inp = noisy[: seg_len - HALO_HOP]
            stratified_imps.append(_si_sdr_np(en[HALO_HOP:seg_len], ref) - _si_sdr_np(inp, ref))

        # 2. High-SNR +15 / +20 dB noisy speech gate (White, Pink, Hum60 with 1.0 s preamble & pauses)
        high_snr_imps: dict[str, float] = {}
        n_pre, n_sp = SR, 2 * SR
        sp_p = _make_paused_vibrato(n_sp, -18.0)
        cln_hi = np.concatenate([np.zeros(n_pre, dtype=np.float32), sp_p])
        sp_full_rms = float(np.sqrt(np.mean(sp_p * sp_p)) + 1e-12)
        hi_noises = {
            "White": _synth_noise(n_pre + n_sp, rng, forced_kind=4),
            "Pink": _make_pink_kellet(n_pre + n_sp, rng),
            "Hum60": _make_hum(n_pre + n_sp, 60.0),
        }
        s0_h, s1_h = n_pre, n_pre + n_sp - HALO_WIN - 600
        for nname, nb in hi_noises.items():
            for snr_db in (15, 20):
                nsy = (cln_hi + nb * (sp_full_rms / (10.0 ** (snr_db / 20.0)))).astype(np.float32)
                eh, _ = _run_model(nsy)
                imp = _si_sdr_np(eh[s0_h + HALO_HOP : s1_h + HALO_HOP], cln_hi[s0_h:s1_h]) - _si_sdr_np(nsy[s0_h:s1_h], cln_hi[s0_h:s1_h])
                high_snr_imps[f"{nname}_+{snr_db}dB"] = imp

        # 3. Clean vibrato speech preservation across sil = 0.000, 0.062, 0.06246 (2-smp edge), 1.000 s & -45/-18/-3 dBFS
        clean_sil_losses: dict[str, float] = {}
        for sil_label, n_sil in [("0.000s", 0), ("0.062s", 2976), ("0.06246s", 2998), ("1.000s", SR)]:
            tot = ((n_sil + SR) // HALO_HOP) * HALO_HOP
            for dbfs in (-45.0, -18.0, -3.0):
                sp = _make_vibrato_speech(tot - n_sil, dbfs)
                inp = np.concatenate([np.zeros(n_sil, dtype=np.float32), sp])
                es, _ = _run_model(inp)
                s0 = n_sil + 12_000
                s1 = tot - HALO_HOP - 1000
                in_r = float(np.sqrt(np.mean(inp[s0:s1] ** 2)) + 1e-12)
                out_r = float(np.sqrt(np.mean(es[s0 + HALO_HOP : s1 + HALO_HOP] ** 2)) + 1e-12)
                clean_sil_losses[f"sil{sil_label}_{int(dbfs)}dBFS"] = 20.0 * math.log10(in_r / out_r)

        # 4. Pure stationary noise suppression >= 30 dB at BOTH sil = 0.0 s AND sil = 1.0 s (all 6 types!)
        pure_noise_drops: dict[str, float] = {}
        amp26 = float(10.0 ** (-26.0 / 20.0))
        n_nz = 2 * SR
        nz_gens = {
            "White": lambda: _synth_noise(n_nz, rng, forced_kind=4) * amp26,
            "Pink": lambda: _make_pink_kellet(n_nz, rng) * amp26,
            "LP94": lambda: _make_1pole_lp_room(n_nz, rng, alpha=0.94) * amp26,
            "Hum60": lambda: _make_hum(n_nz, 60.0) * amp26,
            "330Hz": lambda: _make_sine_tone(n_nz, 330.0) * amp26,
            "1kHz": lambda: _make_sine_tone(n_nz, 1000.0) * amp26,
        }
        for nname, gen in nz_gens.items():
            for sil_s in (0.0, 1.0):
                n_sil = int(round(sil_s * SR))
                drops = []
                for _ in range(3):
                    nz = gen().astype(np.float32)
                    sig = np.concatenate([np.zeros(n_sil, dtype=np.float32), nz])
                    ez, vz = _run_model(sig)
                    s0 = n_sil + SR // 2
                    s1 = sig.size - HALO_HOP
                    in_r = float(np.sqrt(np.mean(sig[s0:s1] ** 2)) + 1e-12)
                    out_r = float(np.sqrt(np.mean(ez[s0 + HALO_HOP : s1 + HALO_HOP] ** 2)) + 1e-12)
                    drops.append(20.0 * math.log10(in_r / out_r))
                    if sil_s == 0.0:
                        vad_trues.append(np.zeros_like(vz))
                        vad_scores.append(vz)
                pure_noise_drops[f"{nname}_sil{sil_s:.1f}s"] = float(np.mean(drops))

        # 5. Dynamic +12 dB Pink step recovery >= 15.0 dB
        pk_step = np.concatenate([
            _make_pink_kellet(SR, rng) * float(10.0 ** (-38.0 / 20.0)),
            _make_pink_kellet(2 * SR, rng) * float(10.0 ** (-26.0 / 20.0)),
        ]).astype(np.float32)
        e_st, _ = _run_model(pk_step)
        s0_st, s1_st = 2 * SR, 3 * SR - HALO_HOP - 600
        pink_step_drop = 20.0 * math.log10(
            float(np.sqrt(np.mean(pk_step[s0_st:s1_st] ** 2)) + 1e-12)
            / float(np.sqrt(np.mean(e_st[s0_st + HALO_HOP : s1_st + HALO_HOP] ** 2)) + 1e-12)
        )

        # 6. +-4.0 burst -> 0.5 s clean -18 dBFS speech tail loss <= 0.5 dB
        burst = np.array([[4.0, -4.0, 0.0, 0.0][i % 4] for i in range(256)], dtype=np.float32)
        n_tail = ((256 + SR // 2) // HALO_HOP) * HALO_HOP - 256
        sp_tail = _make_vibrato_speech(n_tail, -18.0)
        inp_b4 = np.concatenate([burst, sp_tail])
        e_b4, _ = _run_model(inp_b4)
        b_s0 = 256 + int(0.15 * SR)
        b_s1 = inp_b4.size - HALO_HOP - 300
        burst_tail_loss = 20.0 * math.log10(
            float(np.sqrt(np.mean(inp_b4[b_s0:b_s1] ** 2)) + 1e-12)
            / float(np.sqrt(np.mean(e_b4[b_s0 + HALO_HOP : b_s1 + HALO_HOP] ** 2)) + 1e-12)
        )

        # 7. Quiet speech (-45 dBFS + -55 dBFS white) SI-SDR improvement
        n96 = 2 * SR
        sp_q = _make_vibrato_speech(n96, -45.0)
        nw_q = (_synth_noise(n96, rng, forced_kind=4) * float(10.0 ** (-55.0 / 20.0))).astype(np.float32)
        mix_q = (sp_q + nw_q).astype(np.float32)
        eq, _ = _run_model(mix_q)
        s0_q, s1_q = SR, n96 - HALO_HOP - 1000
        quiet_sisdr_imp = _si_sdr_np(eq[s0_q + HALO_HOP : s1_q + HALO_HOP], sp_q[s0_q:s1_q]) - _si_sdr_np(mix_q[s0_q:s1_q], sp_q[s0_q:s1_q])

        # 8. Steady unmodulated Tenor /i/ (165/290/2250/2950 Hz, 0% AM) loss <= 0.5 dB
        tenor_i = _make_steady_tenor_i(2 * SR, target_dbfs=-18.0)
        e_ti, _ = _run_model(tenor_i)
        ti_s0, ti_s1 = SR // 2, 2 * SR - HALO_HOP - 600
        steady_tenor_i_loss = 20.0 * math.log10(
            float(np.sqrt(np.mean(tenor_i[ti_s0:ti_s1] ** 2)) + 1e-12)
            / float(np.sqrt(np.mean(e_ti[ti_s0 + HALO_HOP : ti_s1 + HALO_HOP] ** 2)) + 1e-12)
        )

        # 9. Sharp 0 ms plosive burst after 0.3 s digital silence loss <= 3.0 dB
        rng_pl = np.random.default_rng(20261230)
        n_pl_sil = int(0.30 * SR)
        pl_tot = ((n_pl_sil + SR) // HALO_HOP) * HALO_HOP
        pl_sig, pl_b0, pl_b1 = _make_plosive_after_silence(pl_tot, n_pl_sil, -18.0, rng_pl)
        e_pl, _ = _run_model(pl_sig)
        plosive_burst_loss = 20.0 * math.log10(
            float(np.sqrt(np.mean(pl_sig[pl_b0:pl_b1] ** 2)) + 1e-12)
            / float(np.sqrt(np.mean(e_pl[pl_b0 + HALO_HOP : pl_b1 + HALO_HOP] ** 2)) + 1e-12)
        )

    parsed = load_rcdn_into_numpy_ref(blob)
    _, mag_w, _ = parsed["mag"]
    min_nz_band = int(min(np.count_nonzero(mag_w[:, b]) for b in range(HALO_BANDS)))
    dead_mag_bands = int(sum(1 for b in range(HALO_BANDS) if np.count_nonzero(mag_w[:, b]) < 16))

    mean_imp = float(np.mean(sisdr_imps))
    stratified_imp = float(np.mean(stratified_imps)) if stratified_imps else 0.0
    max_sil_loss = float(max(abs(v) for v in clean_sil_losses.values()))
    min_noise_drop = float(min(pure_noise_drops.values()))
    mean_clean = float(np.mean(clean_sisdrs))
    mean_drift = float(np.mean(vocal_drifts_db))
    vad_auc = float(_roc_auc(np.concatenate(vad_trues), np.concatenate(vad_scores)))

    failures: list[str] = []
    if mean_imp < 10.0:
        failures.append(f"mean_sisdr_imp={mean_imp:.2f} dB < 10.0 dB")
    if stratified_imp < 10.0:
        failures.append(f"stratified_sisdr_imp={stratified_imp:.2f} dB < 10.0 dB")
    for k, v in high_snr_imps.items():
        min_req = 2.0 if k.startswith("Hum60") else 5.0
        if v < min_req:
            failures.append(f"high_snr_{k}={v:+.2f} dB < +{min_req:.1f} dB")
    if max_sil_loss > 0.5:
        failures.append(f"max_clean_sil_loss={max_sil_loss:.2f} dB > 0.5 dB ({clean_sil_losses})")
    for k, v in pure_noise_drops.items():
        if v < 30.0:
            failures.append(f"pure_noise_{k}={v:.2f} dB < 30.0 dB")
    if pink_step_drop < 15.0:
        failures.append(f"pink_step_drop={pink_step_drop:.2f} dB < 15.0 dB")
    if abs(burst_tail_loss) > 0.5:
        failures.append(f"burst_tail_loss={burst_tail_loss:+.2f} dB (> 0.5 dB)")
    if quiet_sisdr_imp < 3.0:
        failures.append(f"quiet_speech_sisdr_imp={quiet_sisdr_imp:.2f} dB < 3.0 dB")
    if abs(steady_tenor_i_loss) > 0.5:
        failures.append(f"steady_tenor_i_loss={steady_tenor_i_loss:+.2f} dB (> 0.5 dB)")
    if plosive_burst_loss > 3.0:
        failures.append(f"plosive_burst_loss={plosive_burst_loss:+.2f} dB (> 3.0 dB)")
    if mean_drift >= 0.35:
        failures.append(f"clean_vocal_drift={mean_drift:.2f} dB >= 0.35 dB")
    if mean_clean < 30.0:
        failures.append(f"clean_pass_sisdr={mean_clean:.2f} dB < 30.0 dB")
    if vad_auc < 0.96:
        failures.append(f"vad_roc_auc={vad_auc:.4f} < 0.96")
    if dead_mag_bands > 0:
        failures.append(f"dead_mag_bands={dead_mag_bands} (min_nz={min_nz_band}/{HIDDEN})")

    return {
        "passed": len(failures) == 0,
        "gate_failures": failures,
        "mean_sisdr_imp_db": mean_imp,
        "stratified_sisdr_imp_db": stratified_imp,
        "high_snr_sisdr_imp_db": high_snr_imps,
        "max_clean_sil_loss_db": max_sil_loss,
        "clean_sil_losses_db": clean_sil_losses,
        "min_pure_noise_drop_db": min_noise_drop,
        "pure_noise_drops_db": pure_noise_drops,
        "pink_step_12db_drop_db": pink_step_drop,
        "burst_4_tail_loss_db": burst_tail_loss,
        "quiet_speech_sisdr_imp_db": quiet_sisdr_imp,
        "steady_tenor_i_loss_db": steady_tenor_i_loss,
        "plosive_burst_loss_db": plosive_burst_loss,
        "clean_pass_sisdr_db": mean_clean,
        "clean_vocal_drift_db": mean_drift,
        "vad_roc_auc": vad_auc,
        "dead_mag_bands": dead_mag_bands,
        "min_mag_band_nz": min_nz_band,
    }


def export_golden_parity(model: HaloNet, blob: bytes, device: torch.device) -> dict[str, Any]:
    """Deterministic 12-frame golden test vector proving bit-exact parity between halo.py and halo.rs."""
    n = HALO_HOP * 12
    t = np.arange(n, dtype=np.float64) / SR
    wav = (
        0.25 * np.sin(2.0 * math.pi * 220.0 * t)
        + 0.12 * np.sin(2.0 * math.pi * 660.0 * t)
        + 0.05 * np.sin(2.0 * math.pi * 1760.0 * t)
    ).astype(np.float32)
    with torch.no_grad():
        _, feats, is_sil = model.analyze_frames(torch.from_numpy(wav).unsqueeze(0).to(device))
    feats_np = feats.squeeze(0).cpu().numpy()
    is_sil_np = is_sil.squeeze(0).cpu().numpy()
    parsed = load_rcdn_into_numpy_ref(blob)
    mag_np, ref_np, vad_np = _run_numpy_halo_step(parsed, feats_np, is_sil_np)
    out_wav = _synth_numpy_cola(wav, mag_np, ref_np)
    return {
        "frames": 12,
        "hop": HALO_HOP,
        "input_wav": [round(float(x), 7) for x in wav],
        "output_wav": [round(float(x), 7) for x in out_wav],
        "last_frame_feats": [round(float(x), 6) for x in feats_np[-1]],
        "last_frame_mag": [round(float(x), 6) for x in mag_np[-1]],
        "last_frame_refine": [round(float(x), 6) for x in ref_np[-1]],
        "last_frame_vad": round(float(vad_np[-1]), 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/halo/work"))
    ap.add_argument("--data-dir", type=Path, default=Path("/tmp/halo/data"))
    ap.add_argument("--bucket", type=str, default=os.getenv("ACESTEP_GCS_BUCKET", "rawchunks-acestep-us-central1"))
    ap.add_argument("--gcs-out", type=str, default="cleanroom/dsp-train/halo/out")
    ap.add_argument("--steps", type=int, default=36000)
    ap.add_argument("--batch-size", type=int, default=96)
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    if args.stage_only:
        self_test()
        args.work_dir.mkdir(parents=True, exist_ok=True)
        stage_clean_corpora(args.data_dir)
        return

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=45))
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if local_rank == 0:
        if not torch.cuda.is_available():
            raise SystemExit("FATAL: CUDA GPU is required for HALO training (torch.cuda.is_available() == False)")
        print(f"[halo] CUDA verified: {torch.cuda.device_count()}x {torch.cuda.get_device_name(0)}", flush=True)
        self_test()
        args.work_dir.mkdir(parents=True, exist_ok=True)
        stage_clean_corpora(args.data_dir)
    if world_size > 1:
        dist.barrier()

    manifest = json.loads((args.data_dir / "halo_manifest.json").read_text(encoding="utf-8"))
    ds = HaloMixtureDataset(
        manifest["clean_train"],
        manifest["noises_train"],
        manifest.get("music_train", []),
        manifest["rirs_train"],
        size=args.steps * args.batch_size * world_size,
        seed=20261228 + local_rank * 997,
    )
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=6,
        prefetch_factor=2,
        pin_memory=False,
        drop_last=True,
        persistent_workers=True,
    )

    raw_model = HaloNet().to(device)
    model: nn.Module = nn.parallel.DistributedDataParallel(raw_model, device_ids=[local_rank]) if world_size > 1 else raw_model
    ema_state = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=6e-5)

    qat_start = int(args.steps * 0.70)
    step = 0
    t0 = time.time()
    for noisy, clean in loader:
        step += 1
        if step > args.steps:
            break
        qat = step >= qat_start
        noisy = noisy.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        est, vad_l, band_g, refine_g, is_sil = model(noisy, qat=qat)
        loss = halo_loss(est, clean, noisy, vad_l, band_g, refine_g, is_sil)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        decay = 0.996 if step > 500 else 0.96
        with torch.no_grad():
            for k, v in raw_model.state_dict().items():
                if v.is_floating_point():
                    ema_state[k].mul_(decay).add_(v, alpha=1.0 - decay)
                else:
                    ema_state[k].copy_(v)

        if local_rank == 0 and (step % 500 == 0 or step == qat_start or step == args.steps):
            print(f"[halo] step {step}/{args.steps} qat={qat} loss={loss.item():.4f} lr={sched.get_last_lr()[0]:.5f} ({time.time()-t0:.1f}s)", flush=True)

    if local_rank == 0:
        raw_model.load_state_dict(ema_state)
        blob = raw_model.export_rcdn()
        load_rcdn_into_numpy_ref(blob)
        metrics = evaluate_formal_gates(raw_model, manifest, device, blob)
        golden = export_golden_parity(raw_model, blob, device)
        out_dir = args.work_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        bin_path = out_dir / "denoise.bin"
        bin_path.write_bytes(blob)
        metrics["denoise_bin_bytes"] = len(blob)
        metrics["denoise_bin_sha256"] = hashlib.sha256(blob).hexdigest()
        (out_dir / "halo_verify.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (out_dir / "halo_golden.json").write_text(json.dumps(golden, indent=2), encoding="utf-8")
        print(json.dumps(metrics, indent=2), flush=True)

        from google.cloud import storage

        client = storage.Client()
        bkt = client.bucket(args.bucket)
        for p in sorted(out_dir.iterdir()):
            if p.is_file():
                bl = bkt.blob(f"{args.gcs_out.rstrip('/')}/{p.name}")
                bl.upload_from_filename(str(p))
                print(f"[halo] Uploaded gs://{args.bucket}/{bl.name} ({p.stat().st_size} B)", flush=True)
        if not metrics["passed"]:
            raise SystemExit(f"HALO formal verification failed: {metrics['gate_failures']}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
