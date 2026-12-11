"""100% Native >=44.1/48 kHz Lossless Commercial-Clean HSVC-Base-48k Corpus Assembler & Feature Extractor.

Strictly enforces:
  1. Lossless audio ONLY (`.wav` / `.flac` — ZERO lossy MP3/AAC/OGG/Opus/WebM).
  2. Native sample rate `>= 44100 Hz`.
  3. Dual-band true full-bandwidth spectral HF gate:
     - Core gate: `p90(E[12.5-19.0 kHz] / E[4.0-10.0 kHz]) >= -50.0 dB` over active frames.
     - Strict 18 kHz gate (for DNS4 & mixed-mic sources): `p95_active_db(16.0-19.0 kHz) - p95_active_db(1.0-4.0 kHz) >= -60.0 dB`.
  4. 100% commercial-clean licenses (`CC-BY-4.0` / `CC-BY-3.0` / `ODC-By-1.0` / `CC0-1.0` / `PD` / `MIT` / `Apache-2.0` / `BSD-3`) — ZERO NC/ND/SA and ZERO uncleared separators.
  5. Zero LGPL/GPL dependencies: uses MIT `dsp` + MIT `miniaudio` + PSF `wave`/`struct` + BSD-3 `scipy` via `audio.py`.

Approved Tier-1A + Tier-1B Commercial-Clean Corpus (~600h balanced, 1,000+ speakers/singers, 11 languages):
  - Tier-1A Singing: VocalSet (8.25h, EN), Lem Singing (10h, EN+JA), JaCRC non-SVAD (11.2h, ZH), ccMixter FLAC (7-12h, EN/multi)
  - Tier-1A Speech: VCTK (35.92h, EN, ODC-By-1.0), HiFi-TTS (100h @ 10h/spk, EN), HUI-German (150h, DE), AISHELL-3 (85h, ZH),
                    MC Speech (22h, PL), Lada (10.6h, UK), SIWIS (10.5h, FR), TTS-Portuguese (10.5h, PT)
  - Tier-1B Clean DNS4 (strict >=18 kHz gate): russian_speech (~47h, RU), read_speech 020..024 (~50-60h, EN PD only)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
from typing import Any, Callable, Optional
import urllib.parse
import zipfile

import numpy as np

from audio import read_audio, read_audio_info, resample_audio, write_flac

MIN_NATIVE_SAMPLE_RATE = 44100
MIN_HF_RATIO_DB = -50.0
MIN_STRICT_18K_DB = -60.0
LOSSLESS_EXTS = frozenset({".wav", ".flac"})

ALLOWED_CORPUS_LICENSES = frozenset(
    {
        "cc0",
        "cc0-1.0",
        "public-domain",
        "public domain",
        "publicdomain",
        "cc-by",
        "cc-by-3.0",
        "cc-by-4.0",
        "cc-by/cc0",
        "odc-by",
        "odc-by-1.0",
        "mit",
        "apache-2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "bsd-3-clause/pd",
        "rawchunks-consented",
        "rawchunks-cleanroom-commercial",
    }
)

BLOCKED_SEPARATORS = frozenset(
    {
        "duality-kara2",
        "duality_kara2",
        "duality",
        "bs-roformer-ep317",
        "bs_roformer",
        "htdemucs",
        "demucs",
    }
)

BLOCKED_CORPUS_TOKENS = (
    "duality-kara2",
    "duality_kara2",
    "duality",
    "acestep_synth",
    "acestep-synth",
    "htdemucs",
    "bs-roformer-ep317",
    "musdb",
    "voxceleb",
    "voxblink",
    "cn-celeb",
    "moisesdb",
    "medleydb",
    "maestro",
    "slakh2100",
    "ikala",
    "dns4_it",
    "cc-by-nc",
    "-nc-",
    "noncommercial",
    "non-commercial",
    "cc-by-sa",
    "cc-by-nd",
    "gpl",
    "lgpl",
    "agpl",
)


def _load_non_clean_manifest_models(manifest_path: Optional[Path] = None) -> set[str]:
    """Return model_ids marked non-commercial-clean in weights.json."""
    candidates: list[Path] = []
    if manifest_path is not None:
        candidates.append(Path(manifest_path))
    else:
        here = Path(__file__).resolve()
        candidates.extend([
            here.parents[1] / "weights.json",
            Path("/app/weights.json"),
            Path("/app/ACE-Step-1.5/weights.json"),
        ])
    resolved = next((p for p in candidates if p.is_file()), None)
    if resolved is None:
        return set()
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        models = raw.get("models") if isinstance(raw, dict) else []
    except Exception:
        return set()
    blocked: set[str] = set()
    for entry in models:
        if not isinstance(entry, dict) or not entry.get("model_id"):
            continue
        if entry.get("commercial_clean") is not True or entry.get("clean_room_retrain_required") is True:
            mid = str(entry["model_id"]).strip().lower()
            blocked.add(mid)
            blocked.add(mid.replace("-", "_"))
    return blocked


def validate_clean_room_source(
    stats: dict[str, Any],
    *,
    manifest_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Fail closed if a corpus source uses a non-clean separator, blocked corpus, or unapproved license."""
    if not isinstance(stats, dict):
        raise ValueError(f"Clean-room corpus audit failed: invalid stats entry {stats!r}")
    source_name = str(stats.get("source") or stats.get("name") or "").strip()
    lic = str(stats.get("license") or "").strip()
    separator = str(stats.get("separator") or stats.get("separator_model") or "").strip().lower()
    if not source_name:
        raise ValueError("Clean-room corpus audit failed: source name is required")

    non_clean_models = _load_non_clean_manifest_models(manifest_path)
    blocked_seps = BLOCKED_SEPARATORS | non_clean_models
    if separator and separator != "none":
        norm_sep = separator.replace("-", "_")
        if separator in blocked_seps or norm_sep in blocked_seps or any(b in separator for b in blocked_seps):
            raise ValueError(
                f"Clean-room corpus violation: source '{source_name}' uses non-clean separator '{separator}'"
            )

    combined = " ".join(
        str(stats.get(k) or "")
        for k in ("source", "name", "license", "separator", "separator_model", "notes", "url", "origin")
    ).lower()
    for token in BLOCKED_CORPUS_TOKENS:
        if token in combined:
            raise ValueError(
                f"Clean-room corpus violation: blocked token '{token}' in source '{source_name}' ({lic})"
            )
    for model_tok in non_clean_models:
        if model_tok in combined:
            raise ValueError(
                f"Clean-room corpus violation: non-clean model '{model_tok}' referenced by source '{source_name}'"
            )

    if lic.lower() not in ALLOWED_CORPUS_LICENSES:
        raise ValueError(
            f"Clean-room corpus violation: unapproved license '{lic}' on source '{source_name}'; "
            f"allowed: {sorted(ALLOWED_CORPUS_LICENSES)}"
        )
    return stats

DNS4_BASE = "https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband/clean_fullband"
HUI_BASE = "https://opendata.iisys.de/opendata/Datasets/HUI-Audio-Corpus-German/dataset_clean"

CORPUS_SOURCES: dict[str, dict[str, Any]] = {
    "vocalset": {
        "license": "CC-BY-4.0",
        "domain": "singing_en",
        "lang": "en",
        "prefix": "vocalset_",
        "native_sr_min": 44100,
        "url": "https://zenodo.org/records/1193957/files/VocalSet.zip?download=1",
    },
    "vctk": {
        "license": "ODC-By-1.0",
        "domain": "speech_en",
        "lang": "en",
        "prefix": "vctk_",
        "native_sr_min": 48000,
        "urls": [
            "https://huggingface.co/datasets/duanyu027/vctk_0.92/resolve/main/DS_10283_3443.zip",
            "https://datashare.ed.ac.uk/download/DS_10283_3443.zip",
        ],
    },
    "hifi_tts": {
        "license": "CC-BY-4.0",
        "domain": "speech_en",
        "lang": "en",
        "prefix": "hifitts_",
        "native_sr_min": 44100,
        "hf_tree_url": "https://huggingface.co/api/datasets/MikhailT/hifi-tts/tree/main/data",
        "hf_resolve_base": "https://huggingface.co/datasets/MikhailT/hifi-tts/resolve/main",
    },
    "hui_german": {
        "license": "CC0-1.0",
        "domain": "speech_de",
        "lang": "de",
        "prefix": "hui_",
        "native_sr_min": 44100,
        "zips": [
            ("others", f"{HUI_BASE}/others_Clean.zip", 0.0),
            ("bernd_ungerer", f"{HUI_BASE}/Bernd_Ungerer_Clean.zip", 25.0),
            ("karlsson", f"{HUI_BASE}/Karlsson_Clean.zip", 0.0),
            ("hokuspokus", f"{HUI_BASE}/Hokuspokus_Clean.zip", 0.0),
            ("eva_k", f"{HUI_BASE}/Eva_K_Clean.zip", 0.0),
            ("friedrich", f"{HUI_BASE}/Friedrich_Clean.zip", 0.0),
        ],
    },
    "aishell3": {
        "license": "Apache-2.0",
        "domain": "speech_zh",
        "lang": "zh",
        "prefix": "aishell3_",
        "native_sr_min": 44100,
        "urls": [
            "https://openslr.trmal.net/resources/93/data_aishell3.tgz",
            "https://openslr.elda.org/resources/93/data_aishell3.tgz",
        ],
    },
    "mcspeech": {
        "license": "CC0-1.0",
        "domain": "speech_pl",
        "lang": "pl",
        "prefix": "mcspeech_",
        "native_sr_min": 44100,
        "urls": [
            "https://openslr.trmal.net/resources/142/mcspeech.tar.gz",
            "https://openslr.elda.org/resources/142/mcspeech.tar.gz",
        ],
    },
    "lada_uk": {
        "license": "Apache-2.0",
        "domain": "speech_uk",
        "lang": "uk",
        "prefix": "lada_",
        "native_sr_min": 48000,
        "url": "https://zenodo.org/records/7396774/files/dataset_lada_48khz.zip?download=1",
    },
    "siwis_fr": {
        "license": "CC-BY-4.0",
        "domain": "speech_fr",
        "lang": "fr",
        "prefix": "siwis_",
        "native_sr_min": 44100,
        "url": "https://datashare.ed.ac.uk/download/DS_10283_2353.zip",
    },
    "tts_pt": {
        "license": "CC-BY-4.0",
        "domain": "speech_pt",
        "lang": "pt",
        "prefix": "ttspt_",
        "native_sr_min": 48000,
        "url": "https://www.dropbox.com/s/ohpc7epowv9ct7o/TTS-Portuguese-Corpus.zip?dl=1",
    },
    "lem_singing": {
        "license": "CC-BY-4.0",
        "domain": "singing_en",
        "lang": "en",
        "prefix": "lem_",
        "native_sr_min": 44100,
        "urls": [
            "https://huggingface.co/datasets/wik-wav/lem-singing-corpus/resolve/main/utau/train-00000-of-00001.parquet",
            "https://huggingface.co/datasets/wik-wav/lem-singing-corpus/resolve/main/utau/validation-00000-of-00001.parquet",
        ],
    },
    "jacrc": {
        "license": "CC-BY-4.0",
        "domain": "singing_zh",
        "lang": "zh",
        "prefix": "jacrc_",
        "native_sr_min": 44100,
        "zip_url": "https://zenodo.org/records/6536490/files/JaCRC-recordings.zip?download=1",
        "csv_url": "https://zenodo.org/records/6536490/files/JaCRC-recordings-info.csv?download=1",
    },
    "ccmixter": {
        "license": "CC-BY/CC0",
        "domain": "singing_en",
        "lang": "en",
        "prefix": "ccm_",
        "native_sr_min": 44100,
        "api_base": "https://ccmixter.org/api/query",
    },
    "dns4_ru": {
        "license": "BSD-3-Clause/PD",
        "domain": "speech_ru",
        "lang": "ru",
        "prefix": "dns4ru_",
        "native_sr_min": 48000,
        "shards": [
            ("ru_000", f"{DNS4_BASE}/datasets_fullband.clean_fullband.russian_speech_000_0.00_4.31.tar.bz2"),
            ("ru_001", f"{DNS4_BASE}/datasets_fullband.clean_fullband.russian_speech_001_4.31_NA.tar.bz2"),
        ],
    },
    "dns4_en": {
        "license": "Public-Domain",
        "domain": "speech_en",
        "lang": "en",
        "prefix": "dns4en_",
        "native_sr_min": 48000,
        "shards": [
            ("en_024", f"{DNS4_BASE}/datasets_fullband.clean_fullband.read_speech_024_4.67_NA.tar.bz2"),
            ("en_023", f"{DNS4_BASE}/datasets_fullband.clean_fullband.read_speech_023_4.57_4.67.tar.bz2"),
            ("en_022", f"{DNS4_BASE}/datasets_fullband.clean_fullband.read_speech_022_4.52_4.57.tar.bz2"),
            ("en_021", f"{DNS4_BASE}/datasets_fullband.clean_fullband.read_speech_021_4.48_4.52.tar.bz2"),
            ("en_020", f"{DNS4_BASE}/datasets_fullband.clean_fullband.read_speech_020_4.45_4.48.tar.bz2"),
        ],
    },
}

ALLOWED_CCMIXTER_LICENSES = frozenset(
    {
        "by",
        "cc-by",
        "attribution",
        "zero",
        "cc0",
        "publicdomain",
        "http://creativecommons.org/licenses/by/2.0/",
        "https://creativecommons.org/licenses/by/2.0/",
        "http://creativecommons.org/licenses/by/2.5/",
        "https://creativecommons.org/licenses/by/2.5/",
        "http://creativecommons.org/licenses/by/3.0/",
        "https://creativecommons.org/licenses/by/3.0/",
        "http://creativecommons.org/licenses/by/4.0/",
        "https://creativecommons.org/licenses/by/4.0/",
        "http://creativecommons.org/publicdomain/zero/1.0/",
        "https://creativecommons.org/publicdomain/zero/1.0/",
    }
)

_CCMIXTER_BAD_NICNAME_WORDS = (
    "wet",
    "drum",
    "beat",
    "scratch",
    "fx",
    "echo",
    "reverb",
    "mix",
    "synth",
    "bass",
    "guitar",
    "loop",
    "instru",
)

def _extract_book_speaker_token(filename: str) -> Optional[str]:
    """Extract 'book_<digits>' token from DNS4 LibriVox filenames without regex."""
    low = str(filename or "").lower()
    start = 0
    while True:
        idx = low.find("book_", start)
        if idx < 0:
            return None
        j = idx + 5
        k = j
        while k < len(low) and low[k].isdigit():
            k += 1
        if k > j:
            return low[idx:k]
        start = j


def _validate_https_url(url: str) -> str:
    """Enforce strict `https://` scheme on all corpus download URLs."""
    cleaned = str(url or "").strip()
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() != "https" or not (parsed.hostname or "").strip():
        raise ValueError(f"Corpus download URL must use https:// scheme (got {url!r})")
    return cleaned


def _assert_safe_archive_member(raw_name: str, dest_root: Path, archive_label: str) -> Path:
    norm = raw_name.replace("\\", "/")
    if not norm or norm.startswith("/"):
        raise RuntimeError(f"Unsafe archive member path '{raw_name}' in {archive_label}")
    parts = Path(norm).parts
    if ".." in parts or (parts and ":" in parts[0]):
        raise RuntimeError(f"Unsafe archive path traversal '{raw_name}' in {archive_label}")
    target_path = (dest_root / norm).resolve()
    if target_path != dest_root and not target_path.is_relative_to(dest_root):
        raise RuntimeError(f"Archive member escapes destination '{raw_name}' in {archive_label}")
    return target_path


def _safe_extract_zip(
    archive_path: Path,
    dest_dir: Path,
    *,
    suffix_filter: Optional[tuple[str, ...]] = None,
    member_names: Optional[set[str]] = None,
) -> list[Path]:
    """Extract zip entries safely with strict Zip-Slip and symlink containment checks."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    suffixes_lower = tuple(s.lower() for s in suffix_filter) if suffix_filter else None
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            target_path = _assert_safe_archive_member(info.filename, dest_root, archive_path.name)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise RuntimeError(f"Unsafe zip symlink member '{info.filename}' in {archive_path.name}")
            if info.is_dir():
                if suffixes_lower is None and member_names is None:
                    target_path.mkdir(parents=True, exist_ok=True)
                continue
            if member_names is not None and info.filename not in member_names:
                continue
            if suffixes_lower is not None and not info.filename.lower().endswith(suffixes_lower):
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted.append(target_path)
    return extracted


def _safe_extract_tar(archive_path: Path, dest_dir: Path, *, mode: str = "r:*") -> int:
    """Extract tar archive safely with strict Tar-Slip and symlink/hardlink containment checks."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extract_kw: dict[str, Any] = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    extracted = 0
    with tarfile.open(str(archive_path), mode) as tf:
        for member in tf:
            target_path = _assert_safe_archive_member(member.name, dest_root, archive_path.name)
            if member.issym() or member.islnk():
                link_base = target_path.parent if member.issym() else dest_root
                link_target = (link_base / member.linkname).resolve()
                if not link_target.is_relative_to(dest_root):
                    raise RuntimeError(f"Unsafe tar link '{member.name}' -> '{member.linkname}' in {archive_path.name}")
            elif not (member.isfile() or member.isdir()):
                continue
            tf.extract(member, path=str(dest_root), **extract_kw)
            extracted += 1
    return extracted


def _safe_extract_tar_stream(fileobj: Any, dest_dir: Path, *, label: str = "stream.tar") -> int:
    """Stream-extract tar bytes with strict Tar-Slip containment checks."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extract_kw: dict[str, Any] = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    extracted = 0
    with tarfile.open(fileobj=fileobj, mode="r|*", bufsize=2 * 1024 * 1024) as tf:
        for member in tf:
            target_path = _assert_safe_archive_member(member.name, dest_root, label)
            if member.issym() or member.islnk():
                link_base = target_path.parent if member.issym() else dest_root
                link_target = (link_base / member.linkname).resolve()
                if not link_target.is_relative_to(dest_root):
                    raise RuntimeError(f"Unsafe tar link '{member.name}' -> '{member.linkname}' in {label}")
            elif not (member.isfile() or member.isdir()):
                continue
            tf.extract(member, path=str(dest_root), **extract_kw)
            extracted += 1
    return extracted


def _slug(text: str, fallback: str = "spk0", max_len: int = 28) -> str:
    cleaned = "".join(ch for ch in str(text).lower() if ch.isalnum() or ch == "_")
    cleaned = cleaned.strip("_")[:max_len]
    return cleaned or fallback


def _download_with_curl(
    url: str,
    dest: Path,
    *,
    user_agent: str = "rawchunks-corpus/1.0",
    referer: Optional[str] = None,
    resume_attempts: int = 4,
) -> Path:
    safe_url = _validate_https_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1024:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    last_err: Optional[Exception] = None
    for attempt in range(max(1, resume_attempts)):
        cmd = [
            "curl",
            "-fsSL",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-A",
            user_agent,
            "--retry",
            "5",
            "--retry-delay",
            "3",
        ]
        if part.is_file() and part.stat().st_size > 0:
            cmd.extend(["-C", "-"])
        if referer:
            cmd.extend(["-H", f"Referer: {referer}"])
        cmd.extend(["-o", str(part), safe_url])
        try:
            subprocess.run(cmd, check=True)
            os.replace(part, dest)
            return dest
        except Exception as exc:
            last_err = exc
            # If server rejected range resume (curl 33), clear partial file and retry from 0
            if isinstance(exc, subprocess.CalledProcessError) and exc.returncode == 33:
                part.unlink(missing_ok=True)
            if attempt + 1 < resume_attempts:
                time.sleep(3.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _download_first_working(
    urls: list[str],
    dest: Path,
    *,
    user_agent: str = "rawchunks-corpus/1.0",
    min_bytes: int = 1024,
) -> Path:
    last_err: Optional[Exception] = None
    part = dest.with_suffix(dest.suffix + ".part")
    for url in urls:
        try:
            _download_with_curl(url, dest, user_agent=user_agent)
            if dest.is_file() and dest.stat().st_size >= min_bytes:
                return dest
            dest.unlink(missing_ok=True)
            part.unlink(missing_ok=True)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            part.unlink(missing_ok=True)
            last_err = exc
    raise RuntimeError(f"All mirrors failed for {dest.name} ({urls}): {last_err}")


def _has_true_fullband_hf(
    wav_48k: np.ndarray,
    sr: int = 48000,
    *,
    min_ratio_db: float = MIN_HF_RATIO_DB,
    strict_18k: bool = False,
    min_18k_db: float = MIN_STRICT_18K_DB,
) -> tuple[bool, float]:
    """Reject 16/24 kHz brick-wall upsamples via active-frame HF ratio (and optional strict >=18 kHz gate)."""
    n_fft = 2048
    hop = 512
    if sr < MIN_NATIVE_SAMPLE_RATE or wav_48k.size < n_fft:
        return False, -120.0
    wav = np.asarray(wav_48k, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    win = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(wav, n_fft)[::hop] * win
    if frames.shape[0] == 0:
        return False, -120.0
    mag2 = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    lo = mag2[:, (freqs >= 300.0) & (freqs < 4000.0)].mean(axis=1)
    if float(lo.max()) < 1e-10:
        return False, -120.0
    active = lo >= np.percentile(lo, 60)
    mid = mag2[active][:, (freqs >= 4000.0) & (freqs < 10000.0)].mean(axis=1)
    hi = mag2[active][:, (freqs >= 12500.0) & (freqs < 19000.0)].mean(axis=1)
    if float(mid.max()) < 1e-12:
        return False, -120.0
    ratio_db = 10.0 * np.log10((hi + 1e-18) / (mid + 1e-18))
    p90_db = float(np.percentile(ratio_db, 90))
    if p90_db < min_ratio_db:
        return False, p90_db
    if strict_18k:
        rms2 = (frames * frames).mean(axis=1)
        top50 = rms2 >= np.percentile(rms2, 50)
        ref_1_4 = mag2[top50][:, (freqs >= 1000.0) & (freqs < 4000.0)].mean(axis=1)
        hi_16_19 = mag2[top50][:, (freqs >= 16000.0) & (freqs < 19000.0)].mean(axis=1)
        p95_ref = float(np.percentile(10.0 * np.log10(ref_1_4 + 1e-18), 95))
        p95_hi = float(np.percentile(10.0 * np.log10(hi_16_19 + 1e-18), 95))
        delta_18k = p95_hi - p95_ref
        if delta_18k < min_18k_db:
            return False, delta_18k
    return True, p90_db


def _write_48k_mono_flac_from_bytes(
    raw: bytes,
    dst: Path,
    *,
    min_sec: float = 1.0,
    max_sec: float = 25.0,
    min_orig_sr: int = MIN_NATIVE_SAMPLE_RATE,
    check_hf: bool = True,
    strict_18k: bool = False,
) -> float:
    """Lossless WAV/FLAC bytes -> 48 kHz mono PCM_16 FLAC enforcing native sr >= 44.1 kHz & true HF bandwidth."""
    info = read_audio_info(raw)
    if str(info.format or "").upper() not in ("WAV", "FLAC"):
        return 0.0
    if info.samplerate < min_orig_sr:
        return 0.0
    wav, sr = read_audio(raw, always_2d=False)
    if sr < min_orig_sr:
        return 0.0
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    dur = len(wav) / float(sr)
    if not (min_sec <= dur <= max_sec):
        return 0.0
    if sr != 48000:
        wav = resample_audio(wav, sr, 48000, axis=-1)
    if check_hf:
        ok_hf, _ = _has_true_fullband_hf(wav, 48000, strict_18k=strict_18k)
        if not ok_hf:
            return 0.0
    write_flac(dst, np.clip(wav, -1.0, 1.0), 48000, bit_depth=16)
    return len(wav) / 48000.0


def _convert_to_48k_flac(
    src: Path,
    dst: Path,
    *,
    min_sec: float = 1.0,
    max_sec: float = 30.0,
    min_orig_sr: int = MIN_NATIVE_SAMPLE_RATE,
    check_hf: bool = True,
    strict_18k: bool = False,
) -> float:
    """Convert LOSSLESS audio (WAV/FLAC only) to 48 kHz mono PCM_16 FLAC with true HF bandwidth gate."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        info = read_audio_info(dst)
        return info.frames / float(info.samplerate)
    ext = src.suffix.lower()
    if ext not in LOSSLESS_EXTS:
        return 0.0
    try:
        info = read_audio_info(src)
        if str(info.format or "").upper() not in ("WAV", "FLAC"):
            return 0.0
        if info.samplerate < min_orig_sr:
            return 0.0
        dur = info.frames / float(info.samplerate)
        if not (min_sec <= dur <= max_sec):
            return 0.0
        wav, sr = read_audio(src, always_2d=False)
        if sr < min_orig_sr:
            return 0.0
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 48000:
            wav = resample_audio(wav, sr, 48000, axis=-1)
        if check_hf:
            ok_hf, _ = _has_true_fullband_hf(wav, 48000, strict_18k=strict_18k)
            if not ok_hf:
                return 0.0
        if ext == ".flac" and info.samplerate == 48000 and info.channels == 1:
            shutil.copy2(src, dst)
            return dur
        write_flac(dst, np.clip(wav, -1.0, 1.0), 48000, bit_depth=16)
        return len(wav) / 48000.0
    except Exception:
        dst.unlink(missing_ok=True)
        return 0.0


def _spaced_order(items: list[str]) -> list[str]:
    """Order shard indices by BFS midpoint spacing so speaker-sorted splits hit every speaker immediately."""
    n = len(items)
    if n <= 2:
        return list(items)
    order: list[int] = [0]
    seen: set[int] = {0}
    queue: list[tuple[int, int]] = [(0, n - 1)]
    if n - 1 not in seen:
        order.append(n - 1)
        seen.add(n - 1)
    while queue:
        lo, hi = queue.pop(0)
        mid = (lo + hi) // 2
        if mid not in seen:
            order.append(mid)
            seen.add(mid)
        if mid - lo > 1:
            queue.append((lo, mid))
        if hi - mid > 1:
            queue.append((mid, hi))
    for i in range(n):
        if i not in seen:
            order.append(i)
    return [items[i] for i in order]


def _parse_gcs(gcs_uri: str) -> Optional[tuple[str, str]]:
    if not gcs_uri or not gcs_uri.startswith("gs://"):
        return None
    bucket_name, _, prefix = gcs_uri.strip()[5:].partition("/")
    return bucket_name, prefix.strip("/")


def _parallel_upload_files(
    bucket: Any,
    pairs: list[tuple[Path, str]],
    *,
    workers: int = 48,
) -> int:
    """Upload a batch of (local_path, gcs_blob_name) files concurrently using shared GCS client pool."""
    if not pairs:
        return 0

    def _upload_one(local_path: Path, blob_name: str) -> int:
        bucket.blob(blob_name).upload_from_filename(str(local_path), timeout=180)
        return 1

    uploaded = 0
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(pairs)))) as pool:
        futs = [pool.submit(_upload_one, lp, bn) for lp, bn in pairs]
        for fut in as_completed(futs):
            uploaded += fut.result()
    return uploaded


def _prepare_raw_dir_to_store(
    *,
    source_name: str,
    domain: str,
    lang: str,
    raw_dir: Path,
    local_prep_dir: Path,
    voice_cache_dir: Path,
    device: str,
    gcs_bucket: Any = None,
    gcs_prepared_prefix: str = "",
    runtime_prepared_root: Optional[Path] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run SwiftF0+ContentVec preparation on `raw_dir`, sync slices/features to store, and purge local temp files."""
    if not raw_dir.is_dir() or not any(raw_dir.rglob("*.flac")):
        shutil.rmtree(raw_dir, ignore_errors=True)
        return [], []

    swift_onnx = voice_cache_dir / "predictors" / "swift.onnx"
    contentvec_dir = voice_cache_dir / "embedders" / "contentvec"

    from hsvc.vc.prepare import prepare_dataset_hsvc

    t0 = time.monotonic()
    shutil.rmtree(local_prep_dir, ignore_errors=True)
    local_prep_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[corpus] Extracting SwiftF0 + ContentVec features for {source_name} (domain={domain}, lang={lang})...",
        flush=True,
    )
    res = prepare_dataset_hsvc(
        dataset_dir=str(raw_dir),
        output_dir=str(local_prep_dir),
        sample_rate=48000,
        cut_mode="Automatic",
        normalization_mode="active_rms",
        highpass=True,
        embedder=str(contentvec_dir),
        f0_method="swiftf0",
        swift_path=str(swift_onnx),
        device=device,
        batch_size=32,
        workers=8,
    )
    shutil.rmtree(raw_dir, ignore_errors=True)

    dom_manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
    dom_audio_dir = Path(res["audio_dir"])
    dom_feat_dir = Path(res["feat_dir"])

    if gcs_bucket is not None and gcs_prepared_prefix:
        upload_pairs: list[tuple[Path, str]] = []
        for flac in dom_audio_dir.glob("*.flac"):
            upload_pairs.append((flac, f"{gcs_prepared_prefix}/audio/{source_name}/{flac.name}"))
        for npz in dom_feat_dir.rglob("*.npz"):
            rel = npz.relative_to(dom_feat_dir).as_posix()
            upload_pairs.append((npz, f"{gcs_prepared_prefix}/features/{rel}"))
        t_up = time.monotonic()
        n_up = _parallel_upload_files(gcs_bucket, upload_pairs, workers=48)
        print(
            f"[corpus] Uploaded {n_up:,} prepared files for {source_name} -> "
            f"gs://{gcs_bucket.name}/{gcs_prepared_prefix}/ in {time.monotonic()-t_up:.1f}s "
            f"(prep+sync total={time.monotonic()-t0:.1f}s)",
            flush=True,
        )
        shutil.rmtree(local_prep_dir, ignore_errors=True)
        audio_base = (runtime_prepared_root or Path("/mnt/gcs/prepared")) / "audio" / source_name
    else:
        assert runtime_prepared_root is not None
        audio_base = runtime_prepared_root / "audio" / source_name
        audio_base.mkdir(parents=True, exist_ok=True)
        feat_base = runtime_prepared_root / "features"
        feat_base.mkdir(parents=True, exist_ok=True)
        for flac in dom_audio_dir.glob("*.flac"):
            shutil.move(str(flac), str(audio_base / flac.name))
        for npz in dom_feat_dir.rglob("*.npz"):
            rel = npz.relative_to(dom_feat_dir)
            dst = feat_base / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(npz), str(dst))
        shutil.rmtree(local_prep_dir, ignore_errors=True)

    train_items: list[dict[str, Any]] = []
    eval_items: list[dict[str, Any]] = []
    for bucket_name, target in (("train", train_items), ("unseen_eval", eval_items)):
        for item in dom_manifest.get(bucket_name) or []:
            fname = Path(str(item["path"])).name
            item["path"] = str(audio_base / fname)
            item["speaker"] = f"{domain}_{item.get('speaker', 'spk0')}"
            item["domain"] = domain
            item["lang"] = lang
            item["source"] = source_name
            target.append(item)
    return train_items, eval_items


def _convert_task_batch(
    tasks: list[tuple[Path, Path]],
    *,
    min_sec: float = 1.0,
    max_sec: float = 25.0,
    strict_18k: bool = False,
    max_hours: float = 0.0,
) -> tuple[int, float]:
    """Convert a list of (src_lossless, dst_48k_flac) in parallel with optional total-hours cap."""
    max_sec_cap = max_hours * 3600.0 if max_hours > 0.0 else float("inf")
    total_files = 0
    total_sec = 0.0
    if max_hours > 0.0:
        # Process in batches of 256 so we stop cleanly near max_hours
        for start in range(0, len(tasks), 256):
            if total_sec >= max_sec_cap:
                break
            batch = tasks[start : start + 256]
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = [
                    pool.submit(_convert_to_48k_flac, s, d, min_sec=min_sec, max_sec=max_sec, strict_18k=strict_18k)
                    for s, d in batch
                ]
                for fut in as_completed(futs):
                    try:
                        dur = fut.result()
                        if dur > 0.0:
                            total_sec += dur
                            total_files += 1
                    except Exception:
                        continue
        return total_files, total_sec

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [
            pool.submit(_convert_to_48k_flac, s, d, min_sec=min_sec, max_sec=max_sec, strict_18k=strict_18k)
            for s, d in tasks
        ]
        for fut in as_completed(futs):
            try:
                dur = fut.result()
                if dur > 0.0:
                    total_sec += dur
                    total_files += 1
            except Exception:
                continue
    return total_files, total_sec


# ---------------------------------------------------------------------------
# Tier-1A Standard Sources
# ---------------------------------------------------------------------------

def _ingest_vocalset(dl_dir: Path, corpus_dir: Path, max_files_per_spk: int = 500) -> dict[str, Any]:
    archive = _download_with_curl(CORPUS_SOURCES["vocalset"]["url"], dl_dir / "VocalSet.zip")
    ext_dir = dl_dir / "vocalset_raw"
    if not ext_dir.is_dir():
        _safe_extract_zip(archive, ext_dir)
    by_spk: dict[str, list[Path]] = {}
    for wav in sorted(ext_dir.rglob("*.wav")):
        if "__MACOSX" in wav.parts:
            continue
        singer = next((p for p in wav.parts if p.startswith(("female", "male")) and p[-1].isdigit()), "vocalset_unk")
        by_spk.setdefault(singer, []).append(wav)
    tasks = [
        (src, corpus_dir / "singing_en" / f"vocalset_{spk}" / f"vs_{idx:05d}.flac")
        for spk, files in sorted(by_spk.items())
        for idx, src in enumerate(files[:max_files_per_spk])
    ]
    total_files, total_sec = _convert_task_batch(tasks, min_sec=1.0, max_sec=30.0)
    shutil.rmtree(ext_dir, ignore_errors=True)
    archive.unlink(missing_ok=True)
    return {
        "source": "vocalset",
        "license": "CC-BY-4.0",
        "domain": "singing_en",
        "lang": "en",
        "native_sr_min": 44100,
        "lossless": True,
        "speakers": len(by_spk),
        "files": total_files,
        "hours": round(total_sec / 3600.0, 3),
    }


def _ingest_vctk(dl_dir: Path, corpus_dir: Path, max_files_per_spk: int = 450) -> dict[str, Any]:
    """Ingest VCTK-Corpus-0.92 (ODC-By-1.0, 48 kHz studio condenser) via native unzip."""
    archive = _download_first_working(
        CORPUS_SOURCES["vctk"]["urls"],
        dl_dir / "VCTK-Corpus-0.92.zip",
        user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        min_bytes=100_000_000,
    )
    ext_dir = dl_dir / "vctk_raw"
    ext_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as zf:
        inner_zips = [e for e in zf.namelist() if e.lower().endswith(".zip")]
    if inner_zips:
        extracted_inner = _safe_extract_zip(archive, dl_dir, member_names={inner_zips[0]})
        archive.unlink(missing_ok=True)
        inner_zip = extracted_inner[0]
        _safe_extract_zip(inner_zip, ext_dir, suffix_filter=("_mic1.flac",))
        inner_zip.unlink(missing_ok=True)
    else:
        _safe_extract_zip(archive, ext_dir, suffix_filter=("_mic1.flac",))
        archive.unlink(missing_ok=True)

    by_spk: dict[str, list[Path]] = {}
    for flac in sorted(ext_dir.rglob("*_mic1.flac")):
        by_spk.setdefault(flac.parent.name, []).append(flac)
    tasks = [
        (src, corpus_dir / "speech_en" / f"vctk_{spk}" / f"vctk_{idx:05d}.flac")
        for spk, files in sorted(by_spk.items())
        for idx, src in enumerate(files[:max_files_per_spk])
    ]
    total_files, total_sec = _convert_task_batch(tasks, min_sec=1.0, max_sec=20.0)
    shutil.rmtree(ext_dir, ignore_errors=True)
    return {
        "source": "vctk",
        "license": "ODC-By-1.0",
        "domain": "speech_en",
        "lang": "en",
        "native_sr_min": 48000,
        "lossless": True,
        "speakers": len(by_spk),
        "files": total_files,
        "hours": round(total_sec / 3600.0, 3),
    }


def _ingest_mcspeech(dl_dir: Path, corpus_dir: Path) -> dict[str, Any]:
    """Ingest The MC Speech Dataset (OpenSLR 142, CC0 1.0, 44.1 kHz Polish studio WAV, 22h)."""
    archive = _download_first_working(CORPUS_SOURCES["mcspeech"]["urls"], dl_dir / "mcspeech.tar.gz", min_bytes=50_000_000)
    ext_dir = dl_dir / "mcspeech_raw"
    ext_dir.mkdir(parents=True, exist_ok=True)
    _safe_extract_tar(archive, ext_dir, mode="r:gz")
    archive.unlink(missing_ok=True)
    wavs = sorted(ext_dir.rglob("*.wav"))
    tasks = [(w, corpus_dir / "speech_pl" / "mcspeech_spk0" / f"mc_{i:05d}.flac") for i, w in enumerate(wavs)]
    total_files, total_sec = _convert_task_batch(tasks, min_sec=1.0, max_sec=25.0)
    shutil.rmtree(ext_dir, ignore_errors=True)
    return {
        "source": "mcspeech",
        "license": "CC0-1.0",
        "domain": "speech_pl",
        "lang": "pl",
        "native_sr_min": 44100,
        "lossless": True,
        "speakers": 1 if total_files > 0 else 0,
        "files": total_files,
        "hours": round(total_sec / 3600.0, 3),
    }


def _ingest_lada_uk(dl_dir: Path, corpus_dir: Path) -> dict[str, Any]:
    """Ingest Lada Ukrainian 48 kHz (Zenodo 7396774, Apache-2.0, 48 kHz studio WAV, 10.6h)."""
    archive = _download_with_curl(CORPUS_SOURCES["lada_uk"]["url"], dl_dir / "dataset_lada_48khz.zip")
    ext_dir = dl_dir / "lada_raw"
    ext_dir.mkdir(parents=True, exist_ok=True)
    _safe_extract_zip(archive, ext_dir)
    archive.unlink(missing_ok=True)
    wavs = [w for w in sorted(ext_dir.rglob("*.wav")) if "__MACOSX" not in w.parts]
    tasks = [(w, corpus_dir / "speech_uk" / "lada_spk0" / f"lada_{i:05d}.flac") for i, w in enumerate(wavs)]
    total_files, total_sec = _convert_task_batch(tasks, min_sec=1.0, max_sec=25.0)
    shutil.rmtree(ext_dir, ignore_errors=True)
    return {
        "source": "lada_uk",
        "license": "Apache-2.0",
        "domain": "speech_uk",
        "lang": "uk",
        "native_sr_min": 48000,
        "lossless": True,
        "speakers": 1 if total_files > 0 else 0,
        "files": total_files,
        "hours": round(total_sec / 3600.0, 3),
    }


def _ingest_siwis_fr(dl_dir: Path, corpus_dir: Path) -> dict[str, Any]:
    """Ingest SIWIS French (CC-BY-4.0, 44.1 kHz studio condenser, 10.5h, 2 speakers)."""
    archive = _download_with_curl(
        CORPUS_SOURCES["siwis_fr"]["url"],
        dl_dir / "DS_10283_2353.zip",
        user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    )
    ext_dir = dl_dir / "siwis_raw"
    ext_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as zf:
        inner_zips = [e for e in zf.namelist() if e.lower().endswith(".zip")]
    if inner_zips:
        extracted_inner = _safe_extract_zip(archive, dl_dir, member_names={inner_zips[0]})
        archive.unlink(missing_ok=True)
        inner_zip = extracted_inner[0]
        _safe_extract_zip(inner_zip, ext_dir, suffix_filter=(".wav",))
        inner_zip.unlink(missing_ok=True)
    else:
        _safe_extract_zip(archive, ext_dir, suffix_filter=(".wav",))
        archive.unlink(missing_ok=True)

    tasks: list[tuple[Path, Path]] = []
    speakers: set[str] = set()
    for i, w in enumerate(sorted(ext_dir.rglob("*.wav"))):
        if "__MACOSX" in w.parts:
            continue
        spk = "siwis_spk2" if any(p.lower() == "part5" for p in w.parts) else "siwis_spk1"
        speakers.add(spk)
        tasks.append((w, corpus_dir / "speech_fr" / spk / f"siwis_{i:05d}.flac"))
    total_files, total_sec = _convert_task_batch(tasks, min_sec=1.0, max_sec=25.0)
    shutil.rmtree(ext_dir, ignore_errors=True)
    return {
        "source": "siwis_fr",
        "license": "CC-BY-4.0",
        "domain": "speech_fr",
        "lang": "fr",
        "native_sr_min": 44100,
        "lossless": True,
        "speakers": len(speakers) if total_files > 0 else 0,
        "files": total_files,
        "hours": round(total_sec / 3600.0, 3),
    }


def _ingest_tts_pt(dl_dir: Path, corpus_dir: Path) -> dict[str, Any]:
    """Ingest TTS-Portuguese Corpus (CC-BY-4.0, 48 kHz PT-BR WAV, 10.47h)."""
    archive = _download_with_curl(CORPUS_SOURCES["tts_pt"]["url"], dl_dir / "TTS-Portuguese-Corpus.zip")
    ext_dir = dl_dir / "ttspt_raw"
    ext_dir.mkdir(parents=True, exist_ok=True)
    _safe_extract_zip(archive, ext_dir)
    archive.unlink(missing_ok=True)
    wavs = [w for w in sorted(ext_dir.rglob("*.wav")) if "__MACOSX" not in w.parts]
    tasks = [(w, corpus_dir / "speech_pt" / "ttspt_spk0" / f"pt_{i:05d}.flac") for i, w in enumerate(wavs)]
    total_files, total_sec = _convert_task_batch(tasks, min_sec=1.0, max_sec=25.0)
    shutil.rmtree(ext_dir, ignore_errors=True)
    return {
        "source": "tts_pt",
        "license": "CC-BY-4.0",
        "domain": "speech_pt",
        "lang": "pt",
        "native_sr_min": 48000,
        "lossless": True,
        "speakers": 1 if total_files > 0 else 0,
        "files": total_files,
        "hours": round(total_sec / 3600.0, 3),
    }


def _ingest_jacrc(dl_dir: Path, corpus_dir: Path) -> dict[str, Any]:
    """Ingest JaCRC Jingju dry solo singing (Zenodo 6536490, CC-BY-4.0, strictly excluding SVAD/commercial/accompaniment)."""
    csv_path = _download_with_curl(CORPUS_SOURCES["jacrc"]["csv_url"], dl_dir / "JaCRC-recordings-info.csv")
    allowed_main: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        for row in reader:
            src_val = str(row.get("source") or "").strip().lower()
            if src_val in ("svad", "commercial", ""):
                continue
            fname = str(row.get("file name") or "").strip()
            if not fname.lower().endswith(".wav"):
                continue
            artist = str(row.get("artist") or "unknown").strip()
            artist_id = hashlib.md5(artist.encode("utf-8")).hexdigest()[:8]
            allowed_main[fname] = f"jacrc_{artist_id}"
    csv_path.unlink(missing_ok=True)

    time.sleep(2.0)  # Zenodo rate-limit spacing
    archive = _download_with_curl(CORPUS_SOURCES["jacrc"]["zip_url"], dl_dir / "JaCRC-recordings.zip")
    ext_dir = dl_dir / "jacrc_raw"
    ext_dir.mkdir(parents=True, exist_ok=True)
    _safe_extract_zip(archive, ext_dir, suffix_filter=(".wav",))
    archive.unlink(missing_ok=True)

    tasks: list[tuple[Path, Path]] = []
    speakers: set[str] = set()
    for idx, wav in enumerate(sorted(ext_dir.rglob("*.wav"))):
        parts_lower = [p.lower() for p in wav.parts]
        if "__macosx" in parts_lower or any("accompaniment" in p for p in parts_lower):
            continue
        if wav.name.lower().endswith("-qm.wav"):
            continue
        if any("students" in p for p in parts_lower):
            spk = f"jacrc_stu_{_slug(wav.stem.split('-')[0], 's0', 12)}"
        elif wav.name in allowed_main:
            spk = allowed_main[wav.name]
        else:
            continue
        speakers.add(spk)
        tasks.append((wav, corpus_dir / "singing_zh" / spk / f"jc_{idx:05d}.flac"))

    total_files, total_sec = _convert_task_batch(tasks, min_sec=1.0, max_sec=600.0)
    shutil.rmtree(ext_dir, ignore_errors=True)
    return {
        "source": "jacrc",
        "license": "CC-BY-4.0",
        "domain": "singing_zh",
        "lang": "zh",
        "native_sr_min": 44100,
        "lossless": True,
        "speakers": len(speakers),
        "files": total_files,
        "hours": round(total_sec / 3600.0, 3),
    }


def _ingest_ccmixter(
    dl_dir: Path,
    corpus_dir: Path,
    max_tracks: int = 250,
    max_per_artist: int = 8,
) -> dict[str, Any]:
    """Ingest strictly CC-BY / CC0 >=44.1 kHz LOSSLESS (FLAC/WAV only) dry pellas from ccMixter with Referer header."""
    candidates: list[tuple[str, str]] = []
    seen_ids: set[Any] = set()
    per_artist_candidates: dict[str, int] = {}

    for tag_q in ("acappella", "vocals", "vocal"):
        for lic_q in ("by", "zero"):
            for offset in range(0, 2000, 5):
                if len(candidates) >= max_tracks * 2:
                    break
                url = _validate_https_url(
                    f"{CORPUS_SOURCES['ccmixter']['api_base']}?f=json&tags={tag_q}&lic={lic_q}&limit=5&offset={offset}"
                )
                try:
                    raw = subprocess.check_output(
                        ["curl", "--http1.1", "-fsSL", "--proto", "=https", "--proto-redir", "=https", "--max-time", "20", "-A", "Mozilla/5.0", url],
                        timeout=25,
                    ).decode("utf-8", "replace")
                    chunk = json.loads(raw)
                except Exception as exc:
                    print(f"[corpus] ccMixter page tag={tag_q} lic={lic_q} offset={offset} skipped: {exc}", flush=True)
                    continue
                if not isinstance(chunk, list) or not chunk:
                    break
                for rec in chunk:
                    uid = rec.get("upload_id")
                    if uid in seen_ids:
                        continue
                    seen_ids.add(uid)
                    lic = str(rec.get("license_url") or rec.get("upload_license") or "").strip().lower()
                    if lic not in ALLOWED_CCMIXTER_LICENSES or "nc" in lic or "nd" in lic or "sa" in lic:
                        continue
                    artist = _slug(str(rec.get("user_name") or "ccmixter"), "ccmixter", 24)
                    if per_artist_candidates.get(artist, 0) >= max_per_artist:
                        continue
                    chosen_url = None
                    for f in (rec.get("files") or []):
                        furl = str(f.get("download_url") or "")
                        if not furl.lower().endswith((".flac", ".wav")):
                            continue
                        extra = f.get("file_extra") or {}
                        nic = str(f.get("file_nicname") or "").lower()
                        fmt = f.get("file_format_info") or {}
                        sr_str = str(fmt.get("sr") or "").lower()
                        ftype = str(extra.get("type") or "").lower()
                        if ftype != "pella":
                            continue
                        if any(bad in nic for bad in _CCMIXTER_BAD_NICNAME_WORDS):
                            continue
                        if sr_str and sr_str not in ("44k", "48k", "96k", "44100", "48000", "96000"):
                            continue
                        chosen_url = furl
                        break
                    if chosen_url:
                        candidates.append((artist, chosen_url))
                        per_artist_candidates[artist] = per_artist_candidates.get(artist, 0) + 1

    speakers: set[str] = set()
    total_sec = 0.0
    total_files = 0
    for artist, audio_url in candidates:
        if total_files >= max_tracks:
            break
        ext = Path(urllib.parse.urlsplit(audio_url).path).suffix.lower()
        if ext not in LOSSLESS_EXTS:
            continue
        tmp_path = dl_dir / f"ccm_{total_files:04d}{ext}"
        out_path = corpus_dir / "singing_en" / f"ccm_{artist}" / f"ccm_{total_files:04d}.flac"
        try:
            # CRITICAL: ccMixter direct lossless audio downloads return HTTP 403 without Referer header
            _download_with_curl(audio_url, tmp_path, user_agent="Mozilla/5.0", referer="https://ccmixter.org/")
            dur = _convert_to_48k_flac(tmp_path, out_path, min_sec=4.0, max_sec=600.0, check_hf=True)
            if dur >= 4.0:
                speakers.add(artist)
                total_sec += dur
                total_files += 1
            else:
                out_path.unlink(missing_ok=True)
        except Exception:
            out_path.unlink(missing_ok=True)
        finally:
            tmp_path.unlink(missing_ok=True)
    return {
        "source": "ccmixter",
        "license": "CC-BY/CC0",
        "domain": "singing_en",
        "lang": "en",
        "native_sr_min": 44100,
        "lossless": True,
        "speakers": len(speakers),
        "files": total_files,
        "hours": round(total_sec / 3600.0, 3),
    }


# ---------------------------------------------------------------------------
# Multi-Language / Large Chunked Sources (Resumable Per-Chunk in GCS)
# ---------------------------------------------------------------------------

def _prepare_lem_singing(
    *,
    dl_dir: Path,
    work_dir: Path,
    voice_cache_dir: Path,
    device: str,
    gcs_bucket: Any,
    gcs_prepared_prefix: str,
    runtime_prepared_root: Path,
) -> dict[str, Any]:
    """Ingest & prepare Lem Singing Corpus (CC-BY-4.0, 44.1 kHz WAV in HF parquet, ~10h EN+JA real human singing)."""
    import pyarrow.parquet as pq

    t0 = time.monotonic()
    raw_root = work_dir / "raw_lem_singing"
    shutil.rmtree(raw_root, ignore_errors=True)
    raw_root.mkdir(parents=True, exist_ok=True)

    work: list[tuple[str, str, bytes, Path]] = []
    for u_idx, url in enumerate(CORPUS_SOURCES["lem_singing"]["urls"]):
        pq_path = dl_dir / f"lem_{u_idx}.parquet"
        try:
            _download_with_curl(url, pq_path)
            table = pq.read_table(str(pq_path), columns=["speaker", "language", "synthetic", "licence", "audio"])
            spks = table["speaker"].to_pylist()
            langs = table["language"].to_pylist()
            synths = table["synthetic"].to_pylist()
            lics = table["licence"].to_pylist()
            auds = table["audio"]
            for i in range(table.num_rows):
                if bool(synths[i]):
                    continue
                lic = str(lics[i] or "").lower()
                if "cc-by" not in lic or "nc" in lic or "sa" in lic or "nd" in lic:
                    continue
                lang = "ja" if str(langs[i] or "").lower().startswith("ja") else "en"
                dom = f"singing_{lang}"
                spk = f"lem_{_slug(str(spks[i] or 'civet'), 'civet', 20)}"
                aud = auds[i].as_py()
                raw_b = aud.get("bytes") if isinstance(aud, dict) else None
                if raw_b:
                    out_dst = raw_root / dom / spk / f"lem_{u_idx}_{i:05d}.flac"
                    work.append((dom, spk, raw_b, out_dst))
        finally:
            pq_path.unlink(missing_ok=True)

    speakers: set[str] = set()
    total_files = 0
    total_sec = 0.0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {
            pool.submit(_write_48k_mono_flac_from_bytes, rb, dst, min_sec=1.0, max_sec=30.0, check_hf=True): (spk, dst)
            for _dom, spk, rb, dst in work
        }
        for fut in as_completed(futs):
            spk, dst = futs[fut]
            try:
                dur = fut.result()
                if dur > 0.0:
                    speakers.add(spk)
                    total_files += 1
                    total_sec += dur
            except Exception:
                dst.unlink(missing_ok=True)

    all_train: list[dict[str, Any]] = []
    all_eval: list[dict[str, Any]] = []
    for lang in ("en", "ja"):
        dom = f"singing_{lang}"
        dom_dir = raw_root / dom
        if dom_dir.is_dir():
            tr, ev = _prepare_raw_dir_to_store(
                source_name=f"lem_singing_{lang}",
                domain=dom,
                lang=lang,
                raw_dir=dom_dir,
                local_prep_dir=work_dir / f"prep_lem_{lang}",
                voice_cache_dir=voice_cache_dir,
                device=device,
                gcs_bucket=gcs_bucket,
                gcs_prepared_prefix=gcs_prepared_prefix,
                runtime_prepared_root=runtime_prepared_root,
            )
            all_train.extend(tr)
            all_eval.extend(ev)
    shutil.rmtree(raw_root, ignore_errors=True)
    stats = {
        "source": "lem_singing",
        "license": "CC-BY-4.0",
        "domain": "singing_en",
        "lang": "en,ja",
        "native_sr_min": 44100,
        "lossless": True,
        "speakers": len(speakers),
        "files": total_files,
        "hours": round(total_sec / 3600.0, 3),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    return {"stats": stats, "train": all_train, "unseen_eval": all_eval}


def _ingest_hifi_tts_parquet_file(
    parquet_path: Path,
    corpus_dir: Path,
    spk_counts: dict[str, int],
    spk_sec: dict[str, float],
    *,
    shard_idx: int = 0,
    max_hours_per_spk: float = 10.0,
    max_files_per_spk: int = 0,
    min_orig_sr: int = MIN_NATIVE_SAMPLE_RATE,
    check_hf: bool = True,
) -> tuple[int, float, set[str]]:
    """Extract lossless 44.1 kHz studio utterances from one MikhailT/hifi-tts parquet shard into 48 kHz mono FLAC."""
    import pyarrow.parquet as pq

    max_sec_per_spk = max_hours_per_spk * 3600.0 if max_hours_per_spk > 0.0 else float("inf")
    max_files_lim = max_files_per_spk if max_files_per_spk > 0 else 10**9

    spk_col = pq.read_table(str(parquet_path), columns=["speaker"])["speaker"].to_pylist()
    shard_spks = {str(s) for s in set(spk_col)}
    needed_spks = {
        s
        for s in shard_spks
        if spk_sec.get(s, 0.0) < max_sec_per_spk and spk_counts.get(s, 0) < max_files_lim
    }
    if not needed_spks:
        return 0, 0.0, shard_spks

    table = pq.read_table(str(parquet_path), columns=["speaker", "duration", "audio"])
    speakers_list = table["speaker"].to_pylist()
    durations_list = table["duration"].to_pylist()
    audio_col = table["audio"]

    planned_sec = dict(spk_sec)
    planned_cnt = dict(spk_counts)
    work: list[tuple[str, bytes, Path]] = []
    for idx, spk_raw in enumerate(speakers_list):
        spk = str(spk_raw)
        if spk not in needed_spks:
            continue
        est_dur = float(durations_list[idx] or 0.0)
        if est_dur > 0.0 and not (1.0 <= est_dur <= 25.0):
            continue
        if planned_sec.get(spk, 0.0) >= max_sec_per_spk or planned_cnt.get(spk, 0) >= max_files_lim:
            continue
        aud = audio_col[idx].as_py()
        raw_bytes = aud.get("bytes") if isinstance(aud, dict) else None
        if not raw_bytes:
            continue
        out_dst = corpus_dir / "speech_en" / f"hifitts_{spk}" / f"hf_{shard_idx:03d}_{idx:05d}.flac"
        planned_cnt[spk] = planned_cnt.get(spk, 0) + 1
        planned_sec[spk] = planned_sec.get(spk, 0.0) + (est_dur if est_dur > 0.0 else 4.0)
        work.append((spk, raw_bytes, out_dst))

    if not work:
        return 0, 0.0, shard_spks

    added_files = 0
    added_sec = 0.0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {
            pool.submit(
                _write_48k_mono_flac_from_bytes,
                raw_bytes,
                out_dst,
                min_sec=1.0,
                max_sec=25.0,
                min_orig_sr=min_orig_sr,
                check_hf=check_hf,
            ): (spk, out_dst)
            for spk, raw_bytes, out_dst in work
        }
        for fut in as_completed(futs):
            spk, out_dst = futs[fut]
            try:
                dur = fut.result()
                if dur > 0.0:
                    spk_counts[spk] = spk_counts.get(spk, 0) + 1
                    spk_sec[spk] = spk_sec.get(spk, 0.0) + dur
                    added_files += 1
                    added_sec += dur
            except Exception:
                out_dst.unlink(missing_ok=True)
    return added_files, added_sec, shard_spks


def _prepare_hifi_tts_chunked(
    *,
    dl_dir: Path,
    work_dir: Path,
    voice_cache_dir: Path,
    device: str,
    gcs_bucket: Any,
    gcs_prepared_prefix: str,
    runtime_prepared_root: Path,
    shards_per_chunk: int = 10,
    max_hours_per_spk: float = 10.0,
    target_speakers: int = 10,
) -> dict[str, Any]:
    """Ingest & prepare balanced 100h HiFi-TTS (10h/spk across ALL 10 studio 44.1 kHz speakers) in resumable chunks."""
    meta = CORPUS_SOURCES["hifi_tts"]
    tree_raw = subprocess.check_output(
        ["curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https", "--retry", "5", "--retry-delay", "2", _validate_https_url(str(meta["hf_tree_url"]))],
        timeout=30,
    ).decode("utf-8", "replace")
    tree = json.loads(tree_raw)
    clean_shards = _spaced_order(
        sorted(x["path"] for x in tree if str(x.get("path", "")).startswith("data/train.clean-") and str(x["path"]).endswith(".parquet"))
    )
    other_shards = _spaced_order(
        sorted(x["path"] for x in tree if str(x.get("path", "")).startswith("data/train.other-") and str(x["path"]).endswith(".parquet"))
    )
    ordered_shards: list[str] = []
    for i in range(max(len(clean_shards), len(other_shards))):
        if i < len(other_shards):
            ordered_shards.append(other_shards[i])
        if i < len(clean_shards):
            ordered_shards.append(clean_shards[i])

    resolve_base = str(meta["hf_resolve_base"]).rstrip("/")
    chunks = [ordered_shards[i : i + shards_per_chunk] for i in range(0, len(ordered_shards), shards_per_chunk)]
    max_sec_per_spk = max_hours_per_spk * 3600.0 if max_hours_per_spk > 0.0 else float("inf")
    print(
        f"[corpus] Preparing balanced HiFi-TTS ({max_hours_per_spk:.0f}h/spk x {target_speakers} speakers = ~100h): "
        f"{len(ordered_shards)} HF shards in chunks of {shards_per_chunk}",
        flush=True,
    )

    all_train: list[dict[str, Any]] = []
    all_eval: list[dict[str, Any]] = []
    cum_spk_counts: dict[str, int] = {}
    cum_spk_sec: dict[str, float] = {}
    total_files = 0
    total_sec = 0.0
    t0 = time.monotonic()

    for c_idx, shard_batch in enumerate(chunks, 1):
        if len(cum_spk_sec) >= target_speakers and all(v >= max_sec_per_spk for v in cum_spk_sec.values()):
            print(f"[corpus] HiFi-TTS reached balanced target ({total_sec/3600.0:.2f}h across {len(cum_spk_sec)} speakers); stopping early.", flush=True)
            break

        chunk_blob = (
            gcs_bucket.blob(f"{gcs_prepared_prefix}/sources/hifi_tts_chunks/chunk_{c_idx:02d}.json")
            if gcs_bucket is not None
            else None
        )
        if chunk_blob is not None and chunk_blob.exists():
            cached = json.loads(chunk_blob.download_as_text(encoding="utf-8"))
            all_train.extend(cached.get("train") or [])
            all_eval.extend(cached.get("unseen_eval") or [])
            for spk, sc in (cached.get("spk_sec") or {}).items():
                cum_spk_sec[spk] = cum_spk_sec.get(spk, 0.0) + float(sc)
            for spk, cn in (cached.get("spk_counts") or {}).items():
                cum_spk_counts[spk] = cum_spk_counts.get(spk, 0) + int(cn)
            total_files += int(cached.get("files") or 0)
            total_sec += float(cached.get("seconds") or 0.0)
            print(
                f"[corpus] hifi_tts chunk {c_idx}/{len(chunks)} cached ({cached.get('files', 0)} files, "
                f"cum={total_sec/3600.0:.2f}h, spks={len(cum_spk_sec)})",
                flush=True,
            )
            continue

        chunk_raw_root = work_dir / f"raw_hifi_chunk_{c_idx:02d}"
        shutil.rmtree(chunk_raw_root, ignore_errors=True)
        chunk_raw_root.mkdir(parents=True, exist_ok=True)
        before_sec = dict(cum_spk_sec)
        before_cnt = dict(cum_spk_counts)
        chunk_files = 0
        chunk_sec = 0.0
        for s_off, rel_path in enumerate(shard_batch):
            if len(cum_spk_sec) >= target_speakers and all(v >= max_sec_per_spk for v in cum_spk_sec.values()):
                break
            global_shard_idx = (c_idx - 1) * shards_per_chunk + s_off + 1
            shard_file = dl_dir / f"hifi_shard_{global_shard_idx:03d}.parquet"
            try:
                _download_with_curl(f"{resolve_base}/{rel_path}", shard_file)
                n_add, s_add, _ = _ingest_hifi_tts_parquet_file(
                    shard_file,
                    chunk_raw_root,
                    cum_spk_counts,
                    cum_spk_sec,
                    shard_idx=global_shard_idx,
                    max_hours_per_spk=max_hours_per_spk,
                    max_files_per_spk=0,
                    check_hf=True,
                )
                chunk_files += n_add
                chunk_sec += s_add
            except Exception as exc:
                print(f"[corpus] hifi_tts shard {rel_path} warning: {exc}", flush=True)
            finally:
                shard_file.unlink(missing_ok=True)

        tr, ev = _prepare_raw_dir_to_store(
            source_name=f"hifi_tts_c{c_idx:02d}",
            domain="speech_en",
            lang="en",
            raw_dir=chunk_raw_root / "speech_en",
            local_prep_dir=work_dir / f"prep_hifi_chunk_{c_idx:02d}",
            voice_cache_dir=voice_cache_dir,
            device=device,
            gcs_bucket=gcs_bucket,
            gcs_prepared_prefix=gcs_prepared_prefix,
            runtime_prepared_root=runtime_prepared_root,
        )
        shutil.rmtree(chunk_raw_root, ignore_errors=True)
        delta_sec = {k: round(cum_spk_sec[k] - before_sec.get(k, 0.0), 2) for k in cum_spk_sec if cum_spk_sec[k] > before_sec.get(k, 0.0)}
        delta_cnt = {k: cum_spk_counts[k] - before_cnt.get(k, 0) for k in cum_spk_counts if cum_spk_counts[k] > before_cnt.get(k, 0)}
        chunk_payload = {
            "chunk": c_idx,
            "files": chunk_files,
            "seconds": round(chunk_sec, 2),
            "spk_sec": delta_sec,
            "spk_counts": delta_cnt,
            "train": tr,
            "unseen_eval": ev,
        }
        if chunk_blob is not None:
            chunk_blob.upload_from_string(json.dumps(chunk_payload), content_type="application/json")
        all_train.extend(tr)
        all_eval.extend(ev)
        total_files += chunk_files
        total_sec += chunk_sec
        print(
            f"[corpus] hifi_tts chunk {c_idx}/{len(chunks)} DONE: +{chunk_files} files ({chunk_sec/3600.0:.2f}h) | "
            f"cum={total_files:,} files, {total_sec/3600.0:.2f}h, speakers={len(cum_spk_sec)}, elapsed={time.monotonic()-t0:.0f}s",
            flush=True,
        )

    stats = {
        "source": "hifi_tts",
        "license": "CC-BY-4.0",
        "domain": "speech_en",
        "lang": "en",
        "native_sr_min": 44100,
        "lossless": True,
        "speakers": len(cum_spk_sec),
        "files": total_files,
        "hours": round(total_sec / 3600.0, 3),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    return {"stats": stats, "train": all_train, "unseen_eval": all_eval}


def _prepare_hui_german_chunked(
    *,
    dl_dir: Path,
    work_dir: Path,
    voice_cache_dir: Path,
    device: str,
    gcs_bucket: Any,
    gcs_prepared_prefix: str,
    runtime_prepared_root: Path,
) -> dict[str, Any]:
    """Ingest & prepare HUI-Audio-Corpus-German dataset_clean (CC0 1.0, 44.1 kHz, ~150h across 118 speakers, Bernd capped 25h)."""
    t0 = time.monotonic()
    all_train: list[dict[str, Any]] = []
    all_eval: list[dict[str, Any]] = []
    all_speakers: set[str] = set()
    total_files = 0
    total_sec = 0.0

    for slug, url, cap_hours in CORPUS_SOURCES["hui_german"]["zips"]:
        chunk_blob = (
            gcs_bucket.blob(f"{gcs_prepared_prefix}/sources/hui_german_chunks/{slug}.json")
            if gcs_bucket is not None
            else None
        )
        if chunk_blob is not None and chunk_blob.exists():
            cached = json.loads(chunk_blob.download_as_text(encoding="utf-8"))
            all_train.extend(cached.get("train") or [])
            all_eval.extend(cached.get("unseen_eval") or [])
            all_speakers.update(cached.get("speakers_list") or [])
            total_files += int(cached.get("files") or 0)
            total_sec += float(cached.get("seconds") or 0.0)
            print(f"[corpus] hui_german '{slug}' already cached ({cached.get('files', 0)} files, {float(cached.get('seconds', 0))/3600.0:.2f}h)", flush=True)
            continue

        zpath = dl_dir / f"hui_{slug}.zip"
        ext_dir = work_dir / f"hui_ext_{slug}"
        raw_root = work_dir / f"raw_hui_{slug}"
        shutil.rmtree(ext_dir, ignore_errors=True)
        shutil.rmtree(raw_root, ignore_errors=True)
        ext_dir.mkdir(parents=True, exist_ok=True)
        raw_root.mkdir(parents=True, exist_ok=True)
        try:
            print(f"[corpus] Downloading HUI-German '{slug}' (CC0, 44.1 kHz, cap={cap_hours or 'full'}h) from {url}...", flush=True)
            _download_with_curl(url, zpath)
            _safe_extract_zip(zpath, ext_dir, suffix_filter=(".wav",))
            zpath.unlink(missing_ok=True)

            by_spk: dict[str, list[Path]] = {}
            for wav in sorted(ext_dir.rglob("*.wav")):
                if "__MACOSX" in wav.parts:
                    continue
                # Structure inside zip: <Speaker>/<Book>/wavs/<clip>.wav
                rel_parts = wav.relative_to(ext_dir).parts
                spk_raw = rel_parts[0] if len(rel_parts) >= 2 else slug
                spk_name = f"hui_{_slug(spk_raw, slug, 24)}"
                by_spk.setdefault(spk_name, []).append(wav)

            tasks = [
                (src, raw_root / "speech_de" / spk / f"hui_{slug}_{idx:05d}.flac")
                for spk, files in sorted(by_spk.items())
                for idx, src in enumerate(files)
            ]
            c_files, c_sec = _convert_task_batch(tasks, min_sec=1.0, max_sec=25.0, max_hours=cap_hours)
            shutil.rmtree(ext_dir, ignore_errors=True)

            tr, ev = _prepare_raw_dir_to_store(
                source_name=f"hui_german_{slug}",
                domain="speech_de",
                lang="de",
                raw_dir=raw_root / "speech_de",
                local_prep_dir=work_dir / f"prep_hui_{slug}",
                voice_cache_dir=voice_cache_dir,
                device=device,
                gcs_bucket=gcs_bucket,
                gcs_prepared_prefix=gcs_prepared_prefix,
                runtime_prepared_root=runtime_prepared_root,
            )
            payload = {
                "slug": slug,
                "files": c_files,
                "seconds": round(c_sec, 2),
                "speakers_list": sorted(by_spk.keys()),
                "train": tr,
                "unseen_eval": ev,
            }
            if chunk_blob is not None:
                chunk_blob.upload_from_string(json.dumps(payload), content_type="application/json")
            all_train.extend(tr)
            all_eval.extend(ev)
            all_speakers.update(by_spk.keys())
            total_files += c_files
            total_sec += c_sec
            print(f"[corpus] hui_german '{slug}' DONE: {c_files:,} files ({c_sec/3600.0:.2f}h, {len(by_spk)} spks)", flush=True)
        finally:
            zpath.unlink(missing_ok=True)
            shutil.rmtree(ext_dir, ignore_errors=True)
            shutil.rmtree(raw_root, ignore_errors=True)

    stats = {
        "source": "hui_german",
        "license": "CC0-1.0",
        "domain": "speech_de",
        "lang": "de",
        "native_sr_min": 44100,
        "lossless": True,
        "speakers": len(all_speakers),
        "files": total_files,
        "hours": round(total_sec / 3600.0, 3),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    return {"stats": stats, "train": all_train, "unseen_eval": all_eval}


def _prepare_aishell3_chunked(
    *,
    dl_dir: Path,
    work_dir: Path,
    voice_cache_dir: Path,
    device: str,
    gcs_bucket: Any,
    gcs_prepared_prefix: str,
    runtime_prepared_root: Path,
    max_files_per_chunk: int = 18000,
) -> dict[str, Any]:
    """Stream-extract & prepare AISHELL-3 (Apache-2.0, 44.1 kHz studio Mandarin, 85h, 218 speakers) in <=18k-file chunks."""
    t0 = time.monotonic()
    all_train: list[dict[str, Any]] = []
    all_eval: list[dict[str, Any]] = []
    all_speakers: set[str] = set()
    total_files = 0
    total_sec = 0.0

    # Download data_aishell3.tgz locally to /data (resumable curl -C -, zero idle-TCP drop during GPU chunk flushes!)
    archive_path = dl_dir / "data_aishell3.tgz"
    print(f"[corpus] Downloading AISHELL-3 (Apache-2.0, 44.1 kHz, 218 speakers, ~85h) locally to {archive_path}...", flush=True)
    _download_first_working(
        CORPUS_SOURCES["aishell3"]["urls"],
        archive_path,
        min_bytes=5_000_000_000,
    )
    print(f"[corpus] Downloaded AISHELL-3 ({archive_path.stat().st_size / 1e9:.2f} GB); extracting in <={max_files_per_chunk:,}-clip chunks...", flush=True)
    gz_proc = subprocess.Popen(["gzip", "-dc", str(archive_path)], stdout=subprocess.PIPE, bufsize=2 * 1024 * 1024)
    assert gz_proc.stdout is not None

    chunk_idx = 0
    chunk_raw_root = work_dir / "raw_aishell3_cur"
    shutil.rmtree(chunk_raw_root, ignore_errors=True)
    chunk_raw_root.mkdir(parents=True, exist_ok=True)
    chunk_files = 0
    chunk_sec = 0.0
    chunk_spks: set[str] = set()

    def _next_chunk_is_cached() -> bool:
        if gcs_bucket is None:
            return False
        return gcs_bucket.blob(f"{gcs_prepared_prefix}/sources/aishell3_chunks/chunk_{chunk_idx + 1:02d}.json").exists()

    def _flush_aishell_chunk() -> None:
        nonlocal chunk_idx, chunk_files, chunk_sec, chunk_spks, total_files, total_sec
        if chunk_files == 0:
            return
        chunk_idx += 1
        chunk_blob = gcs_bucket.blob(f"{gcs_prepared_prefix}/sources/aishell3_chunks/chunk_{chunk_idx:02d}.json") if gcs_bucket is not None else None
        if chunk_blob is not None and chunk_blob.exists():
            cached = json.loads(chunk_blob.download_as_text(encoding="utf-8"))
            shutil.rmtree(chunk_raw_root, ignore_errors=True)
            chunk_raw_root.mkdir(parents=True, exist_ok=True)
            all_train.extend(cached.get("train") or [])
            all_eval.extend(cached.get("unseen_eval") or [])
            all_speakers.update(cached.get("speakers_list") or [])
            total_files += int(cached.get("files") or 0)
            total_sec += float(cached.get("seconds") or 0.0)
            print(f"[corpus] aishell3 chunk {chunk_idx} cached ({cached.get('files', 0):,} files, {float(cached.get('seconds', 0))/3600.0:.2f}h)", flush=True)
            chunk_files, chunk_sec, chunk_spks = 0, 0.0, set()
            return
        tr, ev = _prepare_raw_dir_to_store(
            source_name=f"aishell3_c{chunk_idx:02d}",
            domain="speech_zh",
            lang="zh",
            raw_dir=chunk_raw_root / "speech_zh",
            local_prep_dir=work_dir / f"prep_aishell3_c{chunk_idx:02d}",
            voice_cache_dir=voice_cache_dir,
            device=device,
            gcs_bucket=gcs_bucket,
            gcs_prepared_prefix=gcs_prepared_prefix,
            runtime_prepared_root=runtime_prepared_root,
        )
        payload = {"chunk": chunk_idx, "files": chunk_files, "seconds": round(chunk_sec, 2), "speakers_list": sorted(chunk_spks), "train": tr, "unseen_eval": ev}
        if chunk_blob is not None:
            chunk_blob.upload_from_string(json.dumps(payload), content_type="application/json")
        all_train.extend(tr)
        all_eval.extend(ev)
        all_speakers.update(chunk_spks)
        total_files += chunk_files
        total_sec += chunk_sec
        print(f"[corpus] aishell3 chunk {chunk_idx} DONE: +{chunk_files:,} files ({chunk_sec/3600.0:.2f}h) | cum={total_sec/3600.0:.2f}h, spks={len(all_speakers)}", flush=True)
        shutil.rmtree(chunk_raw_root, ignore_errors=True)
        chunk_raw_root.mkdir(parents=True, exist_ok=True)
        chunk_files, chunk_sec, chunk_spks = 0, 0.0, set()

    skip_current_chunk = _next_chunk_is_cached()
    try:
        with tarfile.open(fileobj=gz_proc.stdout, mode="r|", bufsize=2 * 1024 * 1024) as tf:
            for member in tf:
                _assert_safe_archive_member(member.name, chunk_raw_root.resolve(), archive_path.name)
                if not member.isfile() or not member.name.lower().endswith(".wav"):
                    continue
                if skip_current_chunk:
                    chunk_files += 1
                    if chunk_files >= max_files_per_chunk:
                        _flush_aishell_chunk()
                        skip_current_chunk = _next_chunk_is_cached()
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                parts = Path(member.name).parts
                spk_raw = parts[-2] if len(parts) >= 2 else "spk0"
                spk = f"aishell3_{_slug(spk_raw, 'spk0', 20)}"
                out_dst = chunk_raw_root / "speech_zh" / spk / f"as3_{total_files + chunk_files:06d}.flac"
                try:
                    dur = _write_48k_mono_flac_from_bytes(extracted.read(), out_dst, min_sec=1.0, max_sec=25.0, check_hf=True)
                    if dur > 0.0:
                        chunk_files += 1
                        chunk_sec += dur
                        chunk_spks.add(spk)
                except Exception:
                    out_dst.unlink(missing_ok=True)
                if chunk_files >= max_files_per_chunk:
                    _flush_aishell_chunk()
                    skip_current_chunk = _next_chunk_is_cached()
        _flush_aishell_chunk()
    finally:
        if gz_proc.poll() is None:
            gz_proc.terminate()
            try:
                gz_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                gz_proc.kill()
        shutil.rmtree(chunk_raw_root, ignore_errors=True)
        archive_path.unlink(missing_ok=True)

    stats = {
        "source": "aishell3",
        "license": "Apache-2.0",
        "domain": "speech_zh",
        "lang": "zh",
        "native_sr_min": 44100,
        "lossless": True,
        "speakers": len(all_speakers),
        "files": total_files,
        "hours": round(total_sec / 3600.0, 3),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    return {"stats": stats, "train": all_train, "unseen_eval": all_eval}


def _extract_mailabs_speaker(member_name: str, prefix: str) -> Optional[str]:
    """Extract true single-speaker ID from M-AILABS path (`.../(male|female)/<spk>/...`), strictly rejecting `mix/`."""
    parts = [p for p in Path(member_name).parts if p not in (".", "")]
    lower_parts = [p.lower() for p in parts]
    if "mix" in lower_parts:
        return None
    for idx, tok in enumerate(lower_parts[:-1]):
        if tok in ("male", "female") and idx + 1 < len(parts) - 1:
            spk_tok = parts[idx + 1]
            if spk_tok.lower() in ("wavs", "mix", "by_book", ""):
                return None
            return f"{prefix}{_slug(spk_tok, 'spk0', 22)}"
    return None


def _prepare_dns4_subset_chunked(
    *,
    source_name: str,
    dl_dir: Path,
    work_dir: Path,
    voice_cache_dir: Path,
    device: str,
    gcs_bucket: Any,
    gcs_prepared_prefix: str,
    runtime_prepared_root: Path,
) -> dict[str, Any]:
    """Prepare audited clean DNS4 subset (ru/en/it) 1 .tar.bz2 shard per chunk with mandatory >=18 kHz spectral gate."""
    meta = CORPUS_SOURCES[source_name]
    domain = str(meta["domain"])
    lang = str(meta["lang"])
    prefix = str(meta["prefix"])
    t0 = time.monotonic()
    all_train: list[dict[str, Any]] = []
    all_eval: list[dict[str, Any]] = []
    all_speakers: set[str] = set()
    total_files = 0
    total_sec = 0.0

    for slug, url in meta["shards"]:
        chunk_blob = (
            gcs_bucket.blob(f"{gcs_prepared_prefix}/sources/{source_name}_chunks/{slug}.json")
            if gcs_bucket is not None
            else None
        )
        if chunk_blob is not None and chunk_blob.exists():
            cached = json.loads(chunk_blob.download_as_text(encoding="utf-8"))
            all_train.extend(cached.get("train") or [])
            all_eval.extend(cached.get("unseen_eval") or [])
            all_speakers.update(cached.get("speakers_list") or [])
            total_files += int(cached.get("files") or 0)
            total_sec += float(cached.get("seconds") or 0.0)
            print(f"[corpus] {source_name} shard '{slug}' cached ({cached.get('files', 0)} files, {float(cached.get('seconds', 0))/3600.0:.2f}h)", flush=True)
            continue

        raw_root = work_dir / f"raw_{source_name}_{slug}"
        shutil.rmtree(raw_root, ignore_errors=True)
        raw_root.mkdir(parents=True, exist_ok=True)
        shard_path = dl_dir / f"{source_name}_{slug}.tar.bz2"
        print(f"[corpus] Downloading {source_name} shard '{slug}' (strict >=18 kHz gate, resumable) from {url}...", flush=True)
        _download_with_curl(url, shard_path)
        bz_proc = subprocess.Popen(["bzip2", "-dc", str(shard_path)], stdout=subprocess.PIPE, bufsize=2 * 1024 * 1024)
        assert bz_proc.stdout is not None

        c_files = 0
        c_sec = 0.0
        c_rejected_18k = 0
        c_spks: set[str] = set()
        try:
            with tarfile.open(fileobj=bz_proc.stdout, mode="r|", bufsize=2 * 1024 * 1024) as tf:
                for member in tf:
                    _assert_safe_archive_member(member.name, raw_root.resolve(), shard_path.name)
                    if not member.isfile() or not member.name.lower().endswith(".wav"):
                        continue
                    low_name = member.name.lower()
                    # Hard license guard: DNS4 read_speech MUST be exclusively LibriVox PD `book_*` (ZERO PTDB-TUG/SA)
                    if source_name == "dns4_en":
                        if "ptdb" in low_name or "book_" not in Path(member.name).name.lower():
                            continue
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    fname = Path(member.name).name
                    if source_name == "dns4_en":
                        bk_tok = _extract_book_speaker_token(fname)
                        spk = f"{prefix}{bk_tok}" if bk_tok else f"{prefix}{_slug(fname.split('_')[0], 'bk0', 18)}"
                    else:
                        spk = _extract_mailabs_speaker(member.name, prefix)
                        if spk is None:
                            continue
                    out_dst = raw_root / domain / spk / f"{slug}_{c_files:06d}.flac"
                    try:
                        dur = _write_48k_mono_flac_from_bytes(
                            extracted.read(),
                            out_dst,
                            min_sec=1.0,
                            max_sec=25.0,
                            check_hf=True,
                            strict_18k=True,
                        )
                        if dur > 0.0:
                            c_files += 1
                            c_sec += dur
                            c_spks.add(spk)
                        else:
                            c_rejected_18k += 1
                    except Exception:
                        out_dst.unlink(missing_ok=True)
        finally:
            if bz_proc.poll() is None:
                bz_proc.terminate()
                try:
                    bz_proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    bz_proc.kill()
            shard_path.unlink(missing_ok=True)

        tr, ev = _prepare_raw_dir_to_store(
            source_name=f"{source_name}_{slug}",
            domain=domain,
            lang=lang,
            raw_dir=raw_root / domain,
            local_prep_dir=work_dir / f"prep_{source_name}_{slug}",
            voice_cache_dir=voice_cache_dir,
            device=device,
            gcs_bucket=gcs_bucket,
            gcs_prepared_prefix=gcs_prepared_prefix,
            runtime_prepared_root=runtime_prepared_root,
        )
        shutil.rmtree(raw_root, ignore_errors=True)
        payload = {
            "slug": slug,
            "files": c_files,
            "rejected_gate": c_rejected_18k,
            "seconds": round(c_sec, 2),
            "speakers_list": sorted(c_spks),
            "train": tr,
            "unseen_eval": ev,
        }
        if chunk_blob is not None:
            chunk_blob.upload_from_string(json.dumps(payload), content_type="application/json")
        all_train.extend(tr)
        all_eval.extend(ev)
        all_speakers.update(c_spks)
        total_files += c_files
        total_sec += c_sec
        print(
            f"[corpus] {source_name} shard '{slug}' DONE: kept={c_files:,} ({c_sec/3600.0:.2f}h, {len(c_spks)} spks), "
            f"rejected_18k_gate={c_rejected_18k:,}",
            flush=True,
        )

    stats = {
        "source": source_name,
        "license": str(meta["license"]),
        "domain": domain,
        "lang": lang,
        "native_sr_min": 48000,
        "lossless": True,
        "strict_18k_gate": True,
        "speakers": len(all_speakers),
        "files": total_files,
        "hours": round(total_sec / 3600.0, 3),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    return {"stats": stats, "train": all_train, "unseen_eval": all_eval}


def _restore_raw_source_tar(
    name: str,
    fn: Callable[[Path, Path], dict[str, Any]],
    dl_dir: Path,
    raw_corpus_dir: Path,
    gcs_bucket: Any,
    bprefix: str,
) -> dict[str, Any]:
    """Restore raw source FLACs from `sources/<name>.tar` in GCS if cached; else ingest & cache tar to GCS."""
    meta = CORPUS_SOURCES[name]
    domain = str(meta["domain"])
    spk_prefix = str(meta["prefix"])
    tar_blob = None
    meta_blob = None

    if gcs_bucket is not None:
        src_root = f"{bprefix}/sources" if bprefix else "sources"
        tar_blob = gcs_bucket.blob(f"{src_root}/{name}.tar")
        meta_blob = gcs_bucket.blob(f"{src_root}/{name}.json")
        if tar_blob.exists() and meta_blob.exists():
            t0 = time.monotonic()
            try:
                print(f"[corpus] Restoring cached full-band source '{name}' from gs://{gcs_bucket.name}/{tar_blob.name}...", flush=True)
                with tar_blob.open("rb") as src_fp:
                    _safe_extract_tar_stream(src_fp, raw_corpus_dir, label=tar_blob.name)
                stats = json.loads(meta_blob.download_as_text(encoding="utf-8"))
                stats["restored_from_gcs"] = True
                stats["lossless"] = True
                stats["elapsed_sec"] = round(time.monotonic() - t0, 1)
                print(f"[corpus] Restored {name}: {stats}", flush=True)
                return stats
            except Exception as exc:
                print(f"[corpus] Warning restoring cached {name} (will re-ingest): {exc}", flush=True)

    t0 = time.monotonic()
    print(f"[corpus] Ingesting 100% lossless >=44.1 kHz commercial-clean source: {name}", flush=True)
    try:
        stats = fn(dl_dir, raw_corpus_dir)
    except Exception as exc:
        print(f"[corpus] Source '{name}' failed (non-fatal, continuing): {type(exc).__name__}: {exc}", flush=True)
        return {
            "source": name,
            "license": str(meta["license"]),
            "domain": domain,
            "lang": str(meta["lang"]),
            "native_sr_min": int(meta["native_sr_min"]),
            "lossless": True,
            "speakers": 0,
            "files": 0,
            "hours": 0.0,
            "error": str(exc),
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }

    stats["elapsed_sec"] = round(time.monotonic() - t0, 1)
    print(f"[corpus] Ingested {name}: {stats}", flush=True)

    if tar_blob is not None and meta_blob is not None and stats.get("files", 0) > 0:
        dom_dir = raw_corpus_dir / domain
        rel_dirs = (
            sorted(f"{domain}/{d.name}" for d in dom_dir.iterdir() if d.is_dir() and d.name.startswith(spk_prefix))
            if dom_dir.is_dir()
            else []
        )
        if rel_dirs:
            try:
                proc = subprocess.Popen(
                    ["tar", "-cf", "-", "-C", str(raw_corpus_dir), *rel_dirs],
                    stdout=subprocess.PIPE,
                    bufsize=4 * 1024 * 1024,
                )
                assert proc.stdout is not None
                with tar_blob.open("wb", chunk_size=16 * 1024 * 1024) as dst_fp:
                    shutil.copyfileobj(proc.stdout, dst_fp, length=4 * 1024 * 1024)
                proc.stdout.close()
                if proc.wait() != 0:
                    raise RuntimeError(f"tar archive failed with code {proc.returncode}")
                meta_blob.upload_from_string(json.dumps(stats, indent=2), content_type="application/json")
                print(f"[corpus] Cached raw source '{name}' -> gs://{gcs_bucket.name}/{tar_blob.name}", flush=True)
            except Exception as exc:
                print(f"[corpus] Warning caching raw source '{name}' to GCS: {exc}", flush=True)
    return stats


def _filter_quality_floor(
    items: list[dict[str, Any]],
    *,
    speech_min_q: float = 0.65,
    singing_min_q: float = 0.50,
    min_speech_hours: float = 300.0,
    min_singing_hours: float = 20.0,
    max_hours_per_speaker: float = 10.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop clipped/noisy slices (`q < 0.65` speech, `q < 0.50` singing) when post-filter totals clear hour floors."""
    speech_all: list[dict[str, Any]] = []
    speech_clean: list[dict[str, Any]] = []
    singing_all: list[dict[str, Any]] = []
    singing_clean: list[dict[str, Any]] = []

    for it in items:
        q = float(it.get("quality_score") if it.get("quality_score") is not None else 1.0)
        is_sing = str(it.get("domain", "")).startswith("singing")
        if is_sing:
            singing_all.append(it)
            if q >= singing_min_q:
                singing_clean.append(it)
        else:
            speech_all.append(it)
            if q >= speech_min_q:
                speech_clean.append(it)

    speech_clean_h = sum(float(x.get("duration") or 0.0) for x in speech_clean) / 3600.0
    singing_clean_h = sum(float(x.get("duration") or 0.0) for x in singing_clean) / 3600.0
    apply_speech = speech_clean_h >= min_speech_hours
    apply_singing = singing_clean_h >= min_singing_hours

    kept_speech = speech_clean if apply_speech else speech_all
    kept_singing = singing_clean if apply_singing else singing_all

    capped_slices = 0
    if max_hours_per_speaker > 0.0:
        cap_sec = max_hours_per_speaker * 3600.0

        def _cap_pool(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
            nonlocal capped_slices
            by_spk: dict[str, list[dict[str, Any]]] = {}
            for it in pool:
                by_spk.setdefault(str(it.get("speaker") or "spk0"), []).append(it)
            out: list[dict[str, Any]] = []
            for spk in sorted(by_spk.keys()):
                rows = by_spk[spk]
                rows.sort(
                    key=lambda x: (
                        -float(x.get("quality_score") if x.get("quality_score") is not None else 1.0),
                        -float(x.get("duration") or 0.0),
                        str(x.get("id") or ""),
                    )
                )
                acc = 0.0
                for idx, row in enumerate(rows):
                    dur = max(0.0, float(row.get("duration") or 0.0))
                    if idx > 0 and (acc + dur) > cap_sec:
                        capped_slices += 1
                        continue
                    out.append(row)
                    acc += dur
            return out

        kept_speech = _cap_pool(kept_speech)
        kept_singing = _cap_pool(kept_singing)

    filtered = kept_speech + kept_singing
    summary = {
        "speech_min_q": speech_min_q,
        "singing_min_q": singing_min_q,
        "max_hours_per_speaker": max_hours_per_speaker,
        "speech_filter_applied": apply_speech,
        "singing_filter_applied": apply_singing,
        "speech_before_slices": len(speech_all),
        "speech_after_slices": len(kept_speech),
        "speech_dropped_slices": len(speech_all) - len(kept_speech),
        "speech_after_hours": round(sum(float(x.get("duration") or 0.0) for x in kept_speech) / 3600.0, 2),
        "singing_before_slices": len(singing_all),
        "singing_after_slices": len(kept_singing),
        "singing_dropped_slices": len(singing_all) - len(kept_singing),
        "singing_after_hours": round(sum(float(x.get("duration") or 0.0) for x in kept_singing) / 3600.0, 2),
        "per_speaker_capped_slices": capped_slices,
    }
    print(f"[corpus] Manifest quality floor summary: {summary}", flush=True)
    return filtered, summary


def _ensure_heldout_eval(
    merged_train: list[dict[str, Any]],
    merged_eval: list[dict[str, Any]],
    *,
    per_mode_target: int = 12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Guarantee deterministic high-quality held-out unseen_eval slices for both singing and speech multi-band eval."""
    eval_ids = {str(x.get("id")) for x in merged_eval}
    singing_eval = [x for x in merged_eval if str(x.get("domain", "")).startswith("singing")]
    speech_eval = [x for x in merged_eval if not str(x.get("domain", "")).startswith("singing")]

    need_sing = max(0, per_mode_target - len(singing_eval))
    need_speech = max(0, per_mode_target - len(speech_eval))
    if need_sing == 0 and need_speech == 0:
        return merged_train, merged_eval

    kept_train: list[dict[str, Any]] = []
    picked_spks_sing: set[str] = {str(x.get("speaker")) for x in singing_eval}
    picked_spks_speech: set[str] = {str(x.get("speaker")) for x in speech_eval}
    extra_eval: list[dict[str, Any]] = []

    for item in merged_train:
        dur = float(item.get("duration") or 0.0)
        q = float(item.get("quality_score") if item.get("quality_score") is not None else 1.0)
        is_sing = str(item.get("domain", "")).startswith("singing")
        spk = str(item.get("speaker") or "")
        cid = str(item.get("id") or "")
        if 2.5 <= dur <= 7.0 and q >= 0.70 and cid not in eval_ids:
            if is_sing and need_sing > 0 and spk not in picked_spks_sing:
                extra_eval.append(item)
                picked_spks_sing.add(spk)
                eval_ids.add(cid)
                need_sing -= 1
                continue
            if (not is_sing) and need_speech > 0 and spk not in picked_spks_speech:
                extra_eval.append(item)
                picked_spks_speech.add(spk)
                eval_ids.add(cid)
                need_speech -= 1
                continue
        kept_train.append(item)

    return kept_train, merged_eval + extra_eval


def build_and_prepare_clean_corpus(
    work_dir: Path,
    gcs_dest: str,
    *,
    voice_cache_dir: Path,
    device: str = "cuda",
    runtime_prepared_root: Optional[Path] = None,
    only_sources: Optional[set[str]] = None,
    min_hours: float = 25.0,
) -> dict[str, Any]:
    """Assemble 100% lossless >=44.1/48 kHz commercial-clean datasets, extract features, and persist to GCS."""
    if only_sources is not None:
        for req_src in sorted(only_sources):
            low = req_src.strip().lower()
            if any(tok in low for tok in BLOCKED_CORPUS_TOKENS):
                raise ValueError(f"Clean-room corpus violation: requested blocked source '{req_src}'")
    dl_dir = work_dir / "downloads"
    raw_corpus_dir = work_dir / "raw_corpus"
    for d in (dl_dir, raw_corpus_dir):
        d.mkdir(parents=True, exist_ok=True)

    parsed = _parse_gcs(gcs_dest)
    gcs_bucket = None
    bprefix = ""
    gcs_prepared_prefix = ""
    if parsed is not None:
        from google.cloud import storage

        bname, bprefix = parsed
        gcs_bucket = storage.Client().bucket(bname)
        gcs_prepared_prefix = f"{bprefix}/prepared" if bprefix else "prepared"

    if runtime_prepared_root is None:
        runtime_prepared_root = Path("/mnt/gcs/prepared") if Path("/mnt/gcs").is_dir() else (work_dir / "prepared")

    source_results: list[dict[str, Any]] = []

    def _run_standard_source(name: str, fn: Callable[[Path, Path], dict[str, Any]]) -> None:
        if only_sources is not None and name not in only_sources:
            return
        src_blob = gcs_bucket.blob(f"{gcs_prepared_prefix}/sources/{name}.json") if gcs_bucket is not None else None
        if src_blob is not None and src_blob.exists():
            cached = json.loads(src_blob.download_as_text(encoding="utf-8"))
            print(f"[corpus] Reusing GCS-prepared source '{name}': {cached['stats']}", flush=True)
            source_results.append(cached)
            return

        meta = CORPUS_SOURCES[name]
        domain = str(meta["domain"])
        lang = str(meta["lang"])
        raw_source_root = raw_corpus_dir / name
        shutil.rmtree(raw_source_root, ignore_errors=True)
        raw_source_root.mkdir(parents=True, exist_ok=True)
        try:
            stats = _restore_raw_source_tar(name, fn, dl_dir, raw_source_root, gcs_bucket, bprefix)
            tr: list[dict[str, Any]] = []
            ev: list[dict[str, Any]] = []
            if stats.get("files", 0) > 0:
                tr, ev = _prepare_raw_dir_to_store(
                    source_name=name,
                    domain=domain,
                    lang=lang,
                    raw_dir=raw_source_root / domain,
                    local_prep_dir=work_dir / f"prep_{name}",
                    voice_cache_dir=voice_cache_dir,
                    device=device,
                    gcs_bucket=gcs_bucket,
                    gcs_prepared_prefix=gcs_prepared_prefix,
                    runtime_prepared_root=runtime_prepared_root,
                )
        finally:
            shutil.rmtree(raw_source_root, ignore_errors=True)
        payload = {"stats": stats, "train": tr, "unseen_eval": ev}
        if src_blob is not None and tr:
            src_blob.upload_from_string(json.dumps(payload), content_type="application/json")
        source_results.append(payload)

    def _run_chunked_source(name: str, builder: Callable[[], dict[str, Any]]) -> None:
        if only_sources is not None and name not in only_sources:
            return
        src_blob = gcs_bucket.blob(f"{gcs_prepared_prefix}/sources/{name}.json") if gcs_bucket is not None else None
        if src_blob is not None and src_blob.exists():
            cached = json.loads(src_blob.download_as_text(encoding="utf-8"))
            print(f"[corpus] Reusing GCS-prepared source '{name}': {cached['stats']}", flush=True)
            source_results.append(cached)
            return
        try:
            res = builder()
        except Exception as exc:
            meta = CORPUS_SOURCES[name]
            print(f"[corpus] Chunked source '{name}' failed (non-fatal, continuing): {type(exc).__name__}: {exc}", flush=True)
            res = {
                "stats": {
                    "source": name,
                    "license": str(meta["license"]),
                    "domain": str(meta["domain"]),
                    "lang": str(meta["lang"]),
                    "native_sr_min": int(meta["native_sr_min"]),
                    "lossless": True,
                    "speakers": 0,
                    "files": 0,
                    "hours": 0.0,
                    "error": str(exc),
                },
                "train": [],
                "unseen_eval": [],
            }
        if src_blob is not None and res.get("train"):
            src_blob.upload_from_string(json.dumps(res), content_type="application/json")
        source_results.append(res)

    # Tier-1A Standard Sources
    for name, fn in (
        ("vocalset", _ingest_vocalset),
        ("vctk", _ingest_vctk),
        ("mcspeech", _ingest_mcspeech),
        ("lada_uk", _ingest_lada_uk),
        ("siwis_fr", _ingest_siwis_fr),
        ("tts_pt", _ingest_tts_pt),
        ("jacrc", _ingest_jacrc),
        ("ccmixter", _ingest_ccmixter),
    ):
        _run_standard_source(name, fn)

    # Tier-1A Multi-Lang / Large Chunked Sources
    _run_chunked_source(
        "lem_singing",
        lambda: _prepare_lem_singing(
            dl_dir=dl_dir,
            work_dir=work_dir,
            voice_cache_dir=voice_cache_dir,
            device=device,
            gcs_bucket=gcs_bucket,
            gcs_prepared_prefix=gcs_prepared_prefix,
            runtime_prepared_root=runtime_prepared_root,
        ),
    )
    _run_chunked_source(
        "hifi_tts",
        lambda: _prepare_hifi_tts_chunked(
            dl_dir=dl_dir,
            work_dir=work_dir,
            voice_cache_dir=voice_cache_dir,
            device=device,
            gcs_bucket=gcs_bucket,
            gcs_prepared_prefix=gcs_prepared_prefix,
            runtime_prepared_root=runtime_prepared_root,
            shards_per_chunk=10,
            max_hours_per_spk=10.0,
            target_speakers=10,
        ),
    )
    _run_chunked_source(
        "hui_german",
        lambda: _prepare_hui_german_chunked(
            dl_dir=dl_dir,
            work_dir=work_dir,
            voice_cache_dir=voice_cache_dir,
            device=device,
            gcs_bucket=gcs_bucket,
            gcs_prepared_prefix=gcs_prepared_prefix,
            runtime_prepared_root=runtime_prepared_root,
        ),
    )
    _run_chunked_source(
        "aishell3",
        lambda: _prepare_aishell3_chunked(
            dl_dir=dl_dir,
            work_dir=work_dir,
            voice_cache_dir=voice_cache_dir,
            device=device,
            gcs_bucket=gcs_bucket,
            gcs_prepared_prefix=gcs_prepared_prefix,
            runtime_prepared_root=runtime_prepared_root,
        ),
    )

    # Tier-1B Audited Clean DNS4 Subsets (strict >=18 kHz gate)
    for dns_name in ("dns4_ru", "dns4_en"):
        _run_chunked_source(
            dns_name,
            lambda dn=dns_name: _prepare_dns4_subset_chunked(
                source_name=dn,
                dl_dir=dl_dir,
                work_dir=work_dir,
                voice_cache_dir=voice_cache_dir,
                device=device,
                gcs_bucket=gcs_bucket,
                gcs_prepared_prefix=gcs_prepared_prefix,
                runtime_prepared_root=runtime_prepared_root,
            ),
        )

    # When running parallel subset preparation (`only_sources` set), commit ONLY per-source markers and return cleanly
    if only_sources is not None:
        for res in source_results:
            validate_clean_room_source(res["stats"])
        shutil.rmtree(raw_corpus_dir, ignore_errors=True)
        shutil.rmtree(dl_dir, ignore_errors=True)
        sub_slices = sum(len(r.get("train") or []) for r in source_results)
        sub_spks = len({str(it.get("speaker")) for r in source_results for it in (r.get("train") or [])})
        sub_hours = sum(float(r["stats"].get("hours") or 0.0) for r in source_results)
        print(
            f"[corpus] Parallel source subset {sorted(only_sources)} committed to GCS: "
            f"{sub_slices:,} slices, {sub_spks} speakers, {sub_hours:.2f}h",
            flush=True,
        )
        return {
            "manifest_path": str(runtime_prepared_root / "manifest.json"),
            "feat_dir": str(runtime_prepared_root / "features"),
            "provenance": [r["stats"] for r in source_results],
            "num_speakers": sub_spks,
            "num_train_slices": sub_slices,
            "num_eval_slices": sum(len(r.get("unseen_eval") or []) for r in source_results),
        }

    # Include any additional committed clean-room sources in GCS `prepared/sources/*.json` (strictly rejecting blocked/tainted sources)
    if gcs_bucket is not None:
        loaded_names = {str(r["stats"].get("source")) for r in source_results}
        src_dir_prefix = f"{gcs_prepared_prefix}/sources/"
        for blob in gcs_bucket.list_blobs(prefix=src_dir_prefix):
            rel = blob.name[len(src_dir_prefix) :]
            if "/" in rel or not rel.endswith(".json"):
                continue
            src_key = rel[:-5]
            if src_key in loaded_names:
                continue
            low_key = src_key.lower()
            if any(tok in low_key for tok in BLOCKED_CORPUS_TOKENS):
                print(f"[corpus] Blocking tainted GCS source '{src_key}' per clean-room provenance policy.", flush=True)
                continue
            extra = json.loads(blob.download_as_text(encoding="utf-8"))
            validate_clean_room_source(extra.get("stats") or {"source": src_key, "license": ""})
            print(f"[corpus] Including additional GCS-prepared source '{src_key}': {extra.get('stats')}", flush=True)
            source_results.append(extra)
            loaded_names.add(src_key)

    provenance: list[dict[str, Any]] = []
    raw_merged_train: list[dict[str, Any]] = []
    raw_merged_eval: list[dict[str, Any]] = []
    for res in source_results:
        validate_clean_room_source(res["stats"])
        provenance.append(res["stats"])
        for item in res.get("train") or []:
            raw_merged_train.append(dict(item))
        for item in res.get("unseen_eval") or []:
            raw_merged_eval.append(dict(item))

    filtered_train, quality_summary = _filter_quality_floor(
        raw_merged_train,
        speech_min_q=0.65,
        singing_min_q=0.50,
        min_speech_hours=300.0,
        min_singing_hours=20.0,
        max_hours_per_speaker=10.0,
    )

    merged_train: list[dict[str, Any]] = []
    merged_eval: list[dict[str, Any]] = []
    speaker_to_id: dict[str, int] = {}
    for item in filtered_train:
        spk_name = str(item.get("speaker") or "spk0")
        if spk_name not in speaker_to_id:
            speaker_to_id[spk_name] = len(speaker_to_id)
        item["sid"] = speaker_to_id[spk_name]
        merged_train.append(item)
    for item in raw_merged_eval:
        q = float(item.get("quality_score") if item.get("quality_score") is not None else 1.0)
        if q < 0.70:
            continue
        spk_name = str(item.get("speaker") or "spk0")
        item["sid"] = speaker_to_id.get(spk_name, 0)
        merged_eval.append(item)

    merged_train, merged_eval = _ensure_heldout_eval(merged_train, merged_eval, per_mode_target=16)

    total_hours = sum(float(item.get("duration") or 0.0) for item in merged_train) / 3600.0
    total_speakers = len(speaker_to_id)
    singing_hours = sum(
        float(item.get("duration") or 0.0) / 3600.0
        for item in merged_train
        if str(item.get("domain", "")).startswith("singing")
    )
    if total_hours < min_hours or total_speakers < 30 or singing_hours < 5.0:
        raise RuntimeError(
            f"Insufficient 100% lossless >=44.1 kHz corpus assembled: hours={total_hours:.2f}, "
            f"singing_hours={singing_hours:.2f}, speakers={total_speakers}, provenance={provenance}"
        )

    merged_manifest = {
        "hsvc_prepare_version": 3,
        "commercial_clean": True,
        "lossless_only": True,
        "full_bandwidth_min_sr": MIN_NATIVE_SAMPLE_RATE,
        "min_hf_ratio_db": MIN_HF_RATIO_DB,
        "min_strict_18k_db": MIN_STRICT_18K_DB,
        "quality_filter": quality_summary,
        "sample_rate": 48000,
        "embedder_model": "contentvec",
        "f0_method": "swiftf0",
        "num_speakers": len(speaker_to_id),
        "speaker_to_id": speaker_to_id,
        "provenance": provenance,
        "train": merged_train,
        "unseen_eval": merged_eval,
    }

    local_manifest = work_dir / "manifest.json"
    local_manifest.write_text(json.dumps(merged_manifest, indent=2), encoding="utf-8")
    local_prov = work_dir / "provenance.json"
    local_prov.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    shutil.rmtree(raw_corpus_dir, ignore_errors=True)
    shutil.rmtree(dl_dir, ignore_errors=True)

    print(
        f"[corpus] Unified 100% lossless >=44.1/48 kHz commercial-clean dataset ready: "
        f"{len(merged_train):,} train slices, {len(merged_eval):,} unseen_eval slices, "
        f"{len(speaker_to_id)} speakers, {total_hours:.2f}h ({singing_hours:.2f}h singing) "
        f"across {len(provenance)} commercial-clean sources.",
        flush=True,
    )

    if gcs_bucket is not None:
        gcs_bucket.blob(f"{gcs_prepared_prefix}/manifest.json").upload_from_filename(str(local_manifest), timeout=300)
        gcs_bucket.blob(f"{gcs_prepared_prefix}/provenance.json").upload_from_filename(str(local_prov), timeout=120)
        manifest_out = runtime_prepared_root / "manifest.json"
        if not manifest_out.is_file():
            runtime_prepared_root.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_manifest, manifest_out)
            shutil.copy2(local_prov, runtime_prepared_root / "provenance.json")
    else:
        runtime_prepared_root.mkdir(parents=True, exist_ok=True)
        manifest_out = runtime_prepared_root / "manifest.json"
        shutil.copy2(local_manifest, manifest_out)
        shutil.copy2(local_prov, runtime_prepared_root / "provenance.json")

    return {
        "manifest_path": str(manifest_out),
        "feat_dir": str(runtime_prepared_root / "features"),
        "provenance": provenance,
        "num_speakers": len(speaker_to_id),
        "num_train_slices": len(merged_train),
        "num_eval_slices": len(merged_eval),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 100% lossless >=44.1/48 kHz commercial-clean HSVC-Base-48k corpus.")
    parser.add_argument("--work-dir", type=Path, default=Path("/data/hsvc-clean"))
    parser.add_argument("--gcs-dest", type=str, default="gs://rawchunks-acestep-us-central1/hsvc-clean")
    parser.add_argument("--voice-cache-dir", type=Path, default=Path("/data/voice/hsvc-cache"))
    parser.add_argument("--runtime-prepared-root", type=Path, default=None)
    parser.add_argument("--sources", type=str, default="", help="Optional comma-separated subset of sources to prepare.")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    only = {s.strip() for s in args.sources.split(",") if s.strip()} if args.sources.strip() else None
    build_and_prepare_clean_corpus(
        args.work_dir,
        args.gcs_dest,
        voice_cache_dir=args.voice_cache_dir,
        device=args.device,
        runtime_prepared_root=args.runtime_prepared_root,
        only_sources=only,
    )


if __name__ == "__main__":
    main()
