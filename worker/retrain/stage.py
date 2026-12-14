"""Gate 4 Commercial-Clean Corpus Downloader, Quality Filter & Label Parser.

Stages 100% commercial-clean CC0/CC-BY/ODC-By/Apache-2.0 datasets onto Local NVMe RAID-0 and
`gs://rawchunks-acestep-us-central1/cleanroom/datasets/` with:
  - Resumable HTTPS-pinned `curl -C -` downloads + SHA-256 verification
  - Zero GPL/LGPL audio I/O (MIT `dsp`/`miniaudio` + PSF `wave`/`struct` + BSD-3 `scipy`)
  - Lossless + dual-band full-bandwidth spectral HF gate (rejects brick-walled upsamples while
    tagging SPDMX 16 kHz MIDI-DDSP strings/brass/winds with `hf_cutoff_hz=8000`)
  - Structured MIDI (`mido`, MIT) & GuitarSet JAMS parsers (ZERO regex, ZERO heuristics)
  - Read-only indexer reusing the 588.75h lossless commercial-clean speech + singing corpora
    already staged under `hsvc-clean/prepared/` (strictly excluding `dns4_it` & `acestep-synth`,
    normalizing VCTK to `ODC-By-1.0`)
  - Song-level / speaker-level / SoundFont-level deterministic disjoint train/val/test split builder
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
import functools
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
from typing import Any, Iterator, Mapping, Optional, Sequence, Union
import urllib.parse
import urllib.request
import zipfile

import numpy as np

from common import read_audio, resample_audio, resolve_gcs_bucket, sha256_file
from corpora import CLEAN_CORPORA, assert_not_blocked, build_clean_manifest, validate_manifest_for_target

MIN_MUSIC_SR = 44100
MIN_SPEECH_SR = 16000
MIN_HF_RATIO_DB = -50.0
MIN_STRICT_18K_DB = -60.0
LOSSLESS_EXTS = frozenset({".wav", ".flac"})

# General MIDI (GM) drum note -> 5-piece kit stem mapping (structured GM standard, zero heuristics)
GM_DRUM_TO_5PIECE: dict[int, str] = {
    35: "kick", 36: "kick",
    37: "snare", 38: "snare", 39: "snare", 40: "snare",
    41: "toms", 43: "toms", 45: "toms", 47: "toms", 48: "toms", 50: "toms",
    42: "hihat", 44: "hihat", 46: "hihat",
    49: "cymbals", 51: "cymbals", 52: "cymbals", 53: "cymbals", 55: "cymbals", 57: "cymbals", 59: "cymbals",
}

# GM melodic program (0..127) -> 6-stem family & multi-instrument AMT family
def gm_program_to_family(program: int, *, is_drum: bool = False) -> str:
    if is_drum:
        return "drums"
    p = int(program)
    if 0 <= p <= 7:
        return "piano"
    if 24 <= p <= 31:
        return "guitar"
    if 32 <= p <= 39:
        return "bass"
    if 40 <= p <= 51:
        return "strings"
    if 56 <= p <= 63:
        return "brass"
    if 64 <= p <= 79:
        return "winds"
    if 80 <= p <= 103:
        return "synth"
    return "other"


def gm_family_to_6stem(family: str) -> str:
    if family in ("vocals", "drums", "bass", "guitar", "piano"):
        return family
    return "other"


# SPDMX MIDI-DDSP stem categories rendered at 16 kHz -> require hf_cutoff_hz=8000 loss masking
SPDMX_DDSP_FAMILIES: frozenset[str] = frozenset({"strings", "brass", "winds"})
SPDMX_DDSP_CATEGORIES: frozenset[str] = frozenset({"strings", "brass", "wind", "winds"})
SPDMX_DDSP_BACKENDS: frozenset[str] = frozenset({"midi_ddsp", "midi-ddsp"})
SPDMX_CATEGORY_TO_FAMILY: dict[str, str] = {
    "piano": "piano",
    "drums": "drums",
    "guitar": "guitar",
    "bass": "bass",
    "strings": "strings",
    "brass": "brass",
    "wind": "winds",
    "winds": "winds",
    "voice": "other",
    "mallet": "other",
    "organ": "other",
    "polyphonic": "other",
}
MUSCRIPTOR_MELODIC_FAMILIES: frozenset[str] = frozenset(
    {"piano", "guitar", "bass", "strings", "brass", "winds", "synth", "vocals"}
)
NSYNTH_FAMILY_TO_INSTRUMENT: dict[str, str] = {
    "bass": "bass",
    "brass": "brass",
    "flute": "winds",
    "guitar": "guitar",
    "keyboard": "piano",
    "mallet": "mix",
    "organ": "piano",
    "reed": "winds",
    "string": "strings",
    "synth_lead": "synth",
    "vocal": "vocals",
}
NSYNTH_SPLIT_MAP: dict[str, str] = {
    "train": "train",
    "valid": "val",
    "val": "val",
    "test": "test",
}

# MIDI key_signature meta-event string -> 24-key index (0..11 major, 12..23 minor)
KEY_SIGNATURE_TO_INDEX: dict[str, int] = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
    "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11,
    "Cm": 12, "C#m": 13, "Dbm": 13, "Dm": 14, "D#m": 15, "Ebm": 15, "Em": 16, "Fm": 17,
    "F#m": 18, "Gbm": 18, "Gm": 19, "G#m": 20, "Abm": 20, "Am": 21, "A#m": 22, "Bbm": 22, "Bm": 23,
}

JAMS_TONIC_TO_PC: dict[str, int] = {
    "C": 0, "B#": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4,
    "F": 5, "E#": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11,
}

# Verified commercial-clean download URLs (all zero-NC, zero-GPL, zero-gray-area)
DATASET_URLS: dict[str, dict[str, Any]] = {
    "guitarset": {
        "audio": "https://zenodo.org/records/3371780/files/audio_mono-mic.zip?download=1",
        "annotation": "https://zenodo.org/records/3371780/files/annotation.zip?download=1",
    },
    "parirset": {
        "hf_tree_api": "https://huggingface.co/api/datasets/enricguso/parirset/tree/main",
        "hf_resolve_base": "https://huggingface.co/datasets/enricguso/parirset/resolve/main",
        "splits": ("train", "test"),
    },
    "openslr28": {
        "archive": "https://www.openslr.org/resources/28/rirs_noises.zip",
    },
    "spdmx": {
        "mdc_api_base": "https://mozilladatacollective.com/api",
        "parts": (
            {
                "id": "cmw25vhb8001r08mqv2rhzlvu",
                "filename": "spdmx-part-1-of-2-c4acfe71.tar.gz",
                "sha256": "eb5af4e9733b073e23d94a880f6abd96cc7038596ea9d23da5b2c5d6bae1a4d8",
            },
            {
                "id": "cmw25vlq9001c07nx0f2l090a",
                "filename": "spdmx-part-2-of-2-af6dfe60.tar.gz",
                "sha256": "511469401c448fa5033bc8949de564e8091c8fea2453dbbf50cc7f07970e40a6",
            },
        ),
    },
    "nsynth": {
        "train": "https://download.magenta.tensorflow.org/datasets/nsynth/nsynth-train.jsonwav.tar.gz",
        "valid": "https://download.magenta.tensorflow.org/datasets/nsynth/nsynth-valid.jsonwav.tar.gz",
        "test": "https://download.magenta.tensorflow.org/datasets/nsynth/nsynth-test.jsonwav.tar.gz",
    },
    "librispeech": {
        "train-clean-100": "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
        "train-clean-360": "https://www.openslr.org/resources/12/train-clean-360.tar.gz",
        "train-other-500": "https://www.openslr.org/resources/12/train-other-500.tar.gz",
        "dev-clean": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
        "dev-other": "https://www.openslr.org/resources/12/dev-other.tar.gz",
        "test-clean": "https://www.openslr.org/resources/12/test-clean.tar.gz",
        "test-other": "https://www.openslr.org/resources/12/test-other.tar.gz",
    },
    "libritts_r": {
        "train-clean-100": "https://www.openslr.org/resources/141/train_clean_100.tar.gz",
        "train-clean-360": "https://www.openslr.org/resources/141/train_clean_360.tar.gz",
        "train-other-500": "https://www.openslr.org/resources/141/train_other_500.tar.gz",
        "dev-clean": "https://www.openslr.org/resources/141/dev_clean.tar.gz",
        "dev-other": "https://www.openslr.org/resources/141/dev_other.tar.gz",
        "test-clean": "https://www.openslr.org/resources/141/test_clean.tar.gz",
        "test-other": "https://www.openslr.org/resources/141/test_other.tar.gz",
    },
    "mls": {
        "english": "https://dl.fbaipublicfiles.com/mls/mls_english.tar.gz",
        "german": "https://dl.fbaipublicfiles.com/mls/mls_german.tar.gz",
        "dutch": "https://dl.fbaipublicfiles.com/mls/mls_dutch.tar.gz",
        "french": "https://dl.fbaipublicfiles.com/mls/mls_french.tar.gz",
        "spanish": "https://dl.fbaipublicfiles.com/mls/mls_spanish.tar.gz",
        "italian": "https://dl.fbaipublicfiles.com/mls/mls_italian.tar.gz",
        "portuguese": "https://dl.fbaipublicfiles.com/mls/mls_portuguese.tar.gz",
        "polish": "https://dl.fbaipublicfiles.com/mls/mls_polish.tar.gz",
    },
}

LIBRISPEECH_DEFAULT_SPLITS: tuple[str, ...] = (
    "train-clean-100",
    "train-clean-360",
    "train-other-500",
    "dev-clean",
    "dev-other",
    "test-clean",
    "test-other",
)
LIBRITTS_R_DEFAULT_SPLITS: tuple[str, ...] = LIBRISPEECH_DEFAULT_SPLITS
MLS_LANG_CODES: dict[str, str] = {
    "english": "en",
    "german": "de",
    "dutch": "nl",
    "french": "fr",
    "spanish": "es",
    "italian": "it",
    "portuguese": "pt",
    "polish": "pl",
}
MLS_DEFAULT_LANGUAGES: tuple[str, ...] = ("english",)
SPEAKER_SINGING_CORPORA: frozenset[str] = frozenset({"vocalset", "lem_singing", "jacrc", "ccmixter_clean"})

# Allowed already-staged lossless corpora under gs://rawchunks-acestep-us-central1/hsvc-clean/prepared/
STAGED_HSVC_SOURCE_MAP: dict[str, dict[str, Any]] = {
    "vocalset": {"corpus_id": "vocalset", "license": "CC-BY-4.0", "role": "singing", "lang": "en"},
    "jacrc": {"corpus_id": "jacrc", "license": "CC-BY-4.0", "role": "singing", "lang": "zh"},
    "lem_singing": {"corpus_id": "lem_singing", "license": "CC-BY-4.0", "role": "singing", "lang": "en,ja"},
    "ccmixter": {"corpus_id": "ccmixter_clean", "license": "CC-BY-4.0", "role": "singing", "lang": "en"},
    "vctk": {"corpus_id": "vctk", "license": "ODC-By-1.0", "role": "speech", "lang": "en"},
    "hifi_tts": {"corpus_id": "hifitts", "license": "CC-BY-4.0", "role": "speech", "lang": "en"},
    "hui_german": {"corpus_id": "hui_german", "license": "CC0-1.0", "role": "speech", "lang": "de"},
    "aishell3": {"corpus_id": "aishell3", "license": "Apache-2.0", "role": "speech", "lang": "zh"},
    "dns4_en": {"corpus_id": "dns4_en", "license": "CC0-1.0", "role": "speech", "lang": "en"},
    "dns4_ru": {"corpus_id": "dns4_ru", "license": "BSD-3-Clause", "role": "speech", "lang": "ru"},
    "mcspeech": {"corpus_id": "mcspeech", "license": "CC0-1.0", "role": "speech", "lang": "pl"},
    "lada_uk": {"corpus_id": "lada_uk", "license": "Apache-2.0", "role": "speech", "lang": "uk"},
    "siwis_fr": {"corpus_id": "siwis_fr", "license": "CC-BY-4.0", "role": "speech", "lang": "fr"},
    "tts_pt": {"corpus_id": "tts_pt", "license": "CC-BY-4.0", "role": "speech", "lang": "pt"},
}


def has_true_fullband_hf(
    wav: np.ndarray,
    sr: int,
    *,
    min_ratio_db: float = MIN_HF_RATIO_DB,
    strict_18k: bool = False,
    min_18k_db: float = MIN_STRICT_18K_DB,
) -> tuple[bool, float]:
    """Verify true >=44.1/48 kHz spectral bandwidth; rejects 16/24 kHz brick-wall upsamples."""
    n_fft = 2048
    hop = 512
    if sr < MIN_MUSIC_SR or wav.size < n_fft:
        return False, -120.0
    mono = np.asarray(wav, dtype=np.float32)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    win = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(mono, n_fft)[::hop] * win
    if frames.shape[0] == 0:
        return False, -120.0
    mag2 = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    lo = mag2[:, (freqs >= 300.0) & (freqs < 4000.0)].mean(axis=1)
    if float(lo.max()) < 1e-10:
        return False, -120.0
    active = lo >= np.percentile(lo, 60)
    mid = mag2[active][:, (freqs >= 4000.0) & (freqs < 10000.0)].mean(axis=1)
    ref_base = np.maximum(mid, lo[active])
    hi = mag2[active][:, (freqs >= 12500.0) & (freqs < 19000.0)].mean(axis=1)
    if float(ref_base.max()) < 1e-12:
        return False, -120.0
    ratio_db = 10.0 * np.log10((hi + 1e-18) / (ref_base + 1e-18))
    p90_db = float(np.percentile(ratio_db, 90))
    if p90_db < min_ratio_db:
        return False, p90_db
    if strict_18k:
        rms2 = (frames * frames).mean(axis=1)
        top50 = rms2 >= np.percentile(rms2, 50)
        ref_0_4 = mag2[top50][:, (freqs >= 300.0) & (freqs < 4000.0)].mean(axis=1)
        hi_16_19 = mag2[top50][:, (freqs >= 16000.0) & (freqs < 19000.0)].mean(axis=1)
        delta_18k = float(np.percentile(10.0 * np.log10(hi_16_19 + 1e-18), 95)) - float(
            np.percentile(10.0 * np.log10(ref_0_4 + 1e-18), 95)
        )
        if delta_18k < min_18k_db:
            return False, delta_18k
    return True, p90_db


def validate_download_url(url: str, *, allow_loopback_http: bool = False) -> str:
    """Enforce strict `https://` scheme on all remote corpus download URLs (zero plaintext HTTP/file/ftp)."""
    cleaned = str(url or "").strip()
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError(f"Corpus download URL missing hostname: {url!r}")
    if scheme == "https":
        return cleaned
    if allow_loopback_http and scheme == "http" and host in ("127.0.0.1", "::1"):
        return cleaned
    raise ValueError(f"Corpus download URL must use https:// scheme (got {url!r})")


def download_resumable(
    url: str,
    dest: Path,
    *,
    expected_sha256: Optional[str] = None,
    attempts: int = 5,
    allow_loopback_http: bool = False,
) -> Path:
    """Resumable HTTPS-pinned downloader via `curl -C -` with optional SHA-256 verification."""
    assert_not_blocked(url, context="download_url")
    safe_url = validate_download_url(url, allow_loopback_http=allow_loopback_http)
    is_https = urllib.parse.urlsplit(safe_url).scheme.lower() == "https"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        if expected_sha256 is None or sha256_file(dest).lower() == expected_sha256.lower():
            return dest
        dest.unlink(missing_ok=True)

    part = dest.with_suffix(dest.suffix + ".part")
    last_err: Optional[Exception] = None
    for attempt in range(max(1, attempts)):
        cmd = ["curl", "-fsSL", "-A", "rawchunks-cleanroom-stager/1.0", "--retry", "5", "--retry-delay", "3"]
        if is_https:
            cmd.extend(["--proto", "=https", "--proto-redir", "=https"])
        if part.is_file() and part.stat().st_size > 0:
            cmd.extend(["-C", "-"])
        cmd.extend(["-o", str(part), safe_url])
        try:
            subprocess.run(cmd, check=True)
            if expected_sha256 is not None:
                actual = sha256_file(part).lower()
                if actual != expected_sha256.lower():
                    part.unlink(missing_ok=True)
                    raise RuntimeError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}")
            os.replace(part, dest)
            return dest
        except Exception as exc:
            last_err = exc
            if isinstance(exc, subprocess.CalledProcessError) and exc.returncode == 33:
                part.unlink(missing_ok=True)
            if attempt + 1 < attempts:
                time.sleep(3.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


# --- Structured MIDI & GuitarSet JAMS Label Parsers (ZERO regex / ZERO heuristics) ---

def _build_tempo_segments(mid: Any) -> list[tuple[int, float, int]]:
    """Build exact `(start_tick, start_sec, tempo_us_per_beat)` tempo timeline from MIDI tracks."""
    tpb = int(mid.ticks_per_beat)
    tempo_events: list[tuple[int, int]] = []
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += int(msg.time)
            if msg.is_meta and msg.type == "set_tempo":
                tempo_events.append((tick, int(msg.tempo)))
    tempo_events.sort(key=lambda x: x[0])
    segments: list[tuple[int, float, int]] = [(0, 0.0, 500000)]
    for ev_tick, ev_tempo in tempo_events:
        prev_tick, prev_sec, prev_tempo = segments[-1]
        if ev_tick == prev_tick:
            segments[-1] = (ev_tick, prev_sec, ev_tempo)
        else:
            dt = ((ev_tick - prev_tick) / float(tpb)) * (prev_tempo / 1_000_000.0)
            segments.append((ev_tick, prev_sec + dt, ev_tempo))
    return segments


def _tick_to_sec(tick: int, segments: list[tuple[int, float, int]], tpb: int) -> float:
    lo, hi = 0, len(segments) - 1
    while lo < hi:
        mid_i = (lo + hi + 1) // 2
        if segments[mid_i][0] <= tick:
            lo = mid_i
        else:
            hi = mid_i - 1
    s_tick, s_sec, tempo = segments[lo]
    return s_sec + ((tick - s_tick) / float(tpb)) * (tempo / 1_000_000.0)


def parse_midi_track_annotations(midi_source: Union[Path, bytes]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse structured MIDI into song-level annotations plus dense per-track notes & 5-piece drum events."""
    import mido

    if isinstance(midi_source, (bytes, bytearray)):
        mid = mido.MidiFile(file=io.BytesIO(bytes(midi_source)))
    else:
        mid = mido.MidiFile(str(midi_source))

    tpb = max(1, int(mid.ticks_per_beat))
    tempo_segs = _build_tempo_segments(mid)

    notes: list[dict[str, Any]] = []
    drum_onsets: list[dict[str, Any]] = []
    track_records: list[dict[str, Any]] = []
    time_sigs: list[tuple[int, int, int]] = []
    key_index: Optional[int] = None
    max_tick = 0
    dense_track_idx = 0

    for track in mid.tracks:
        tick = 0
        channel_programs: dict[int, int] = {}
        active: dict[tuple[int, int], tuple[int, int, int]] = {}
        track_notes: list[dict[str, Any]] = []
        track_drums: list[dict[str, Any]] = []
        track_drum_pieces: set[str] = set()
        track_channels: set[int] = set()
        has_note_on = False
        for msg in track:
            tick += int(msg.time)
            if tick > max_tick:
                max_tick = tick
            if msg.is_meta:
                if msg.type == "time_signature":
                    time_sigs.append((tick, int(msg.numerator), int(msg.denominator)))
                elif msg.type == "key_signature" and key_index is None:
                    key_index = KEY_SIGNATURE_TO_INDEX.get(str(msg.key).strip())
                continue
            if msg.type == "program_change":
                channel_programs[int(msg.channel)] = int(msg.program)
            elif msg.type == "note_on" and int(msg.velocity) > 0:
                has_note_on = True
                ch = int(msg.channel)
                track_channels.add(ch)
                pitch = int(msg.note)
                vel = int(msg.velocity)
                if ch == 9:
                    piece = GM_DRUM_TO_5PIECE.get(pitch)
                    if piece is not None:
                        ev = {
                            "piece": piece,
                            "midi_note": pitch,
                            "time_sec": round(_tick_to_sec(tick, tempo_segs, tpb), 5),
                            "velocity": vel,
                        }
                        drum_onsets.append(ev)
                        track_drums.append(ev)
                        track_drum_pieces.add(piece)
                else:
                    prog = channel_programs.get(ch, 0)
                    active[(ch, pitch)] = (tick, vel, prog)
            elif msg.type == "note_off" or (msg.type == "note_on" and int(msg.velocity) == 0):
                ch = int(msg.channel)
                pitch = int(msg.note)
                started = active.pop((ch, pitch), None)
                if started is not None:
                    s_tick, vel, prog = started
                    s_sec = _tick_to_sec(s_tick, tempo_segs, tpb)
                    e_sec = max(s_sec + 0.02, _tick_to_sec(tick, tempo_segs, tpb))
                    note_rec = {
                        "pitch": pitch,
                        "start_sec": round(s_sec, 5),
                        "end_sec": round(e_sec, 5),
                        "velocity": vel,
                        "program": prog,
                        "family": gm_program_to_family(prog, is_drum=False),
                        "track": dense_track_idx,
                    }
                    notes.append(note_rec)
                    track_notes.append(note_rec)

        if has_note_on:
            track_notes.sort(key=lambda n: (n["start_sec"], n["pitch"]))
            track_drums.sort(key=lambda d: (d["time_sec"], d["midi_note"]))
            track_records.append(
                {
                    "track": dense_track_idx,
                    "notes": track_notes,
                    "drum_onsets": track_drums,
                    "drum_pieces": sorted(track_drum_pieces),
                    "is_drum_channel": bool(track_channels) and track_channels == {9},
                }
            )
            dense_track_idx += 1

    # Exact beat & downbeat extraction from MIDI time_signature + tempo timeline
    time_sigs.sort(key=lambda x: x[0])
    by_tick_sigs: list[tuple[int, int, int]] = [(0, 4, 4)]
    for ev_tick, ev_num, ev_den in time_sigs:
        clean_num = max(1, int(ev_num))
        clean_den = max(1, int(ev_den))
        if ev_tick == by_tick_sigs[-1][0]:
            by_tick_sigs[-1] = (ev_tick, clean_num, clean_den)
        else:
            by_tick_sigs.append((ev_tick, clean_num, clean_den))
    dedup_sigs: list[tuple[int, int, int]] = []
    for ev_tick, ev_num, ev_den in by_tick_sigs:
        if dedup_sigs and dedup_sigs[-1][1] == ev_num and dedup_sigs[-1][2] == ev_den:
            continue
        dedup_sigs.append((ev_tick, ev_num, ev_den))

    beats: list[float] = []
    downbeats: list[float] = []
    last_seg_idx = len(dedup_sigs) - 1
    for idx, (seg_start, num, den) in enumerate(dedup_sigs):
        is_last = idx == last_seg_idx
        seg_end = max_tick if is_last else dedup_sigs[idx + 1][0]
        beat_ticks = max(1, int(round(tpb * (4.0 / float(den)))))
        beat_idx = 0
        cur_tick = seg_start
        while cur_tick < seg_end:
            t_sec = round(_tick_to_sec(cur_tick, tempo_segs, tpb), 5)
            if not beats or t_sec > beats[-1] + 1e-5:
                beats.append(t_sec)
                if beat_idx % num == 0:
                    downbeats.append(t_sec)
            cur_tick += beat_ticks
            beat_idx += 1

    notes.sort(key=lambda n: (n["start_sec"], n["pitch"]))
    drum_onsets.sort(key=lambda d: (d["time_sec"], d["midi_note"]))
    max_time_sig_num = max((int(num) for _t, num, _d in dedup_sigs), default=4)
    parsed = {
        "notes": notes,
        "drum_onsets": drum_onsets,
        "beats": beats,
        "downbeats": downbeats,
        "key_index": key_index,
        "duration_sec": round(_tick_to_sec(max_tick, tempo_segs, tpb), 4),
        "max_time_sig_num": max_time_sig_num,
    }
    return parsed, track_records


def parse_midi_annotations(midi_source: Union[Path, bytes]) -> dict[str, Any]:
    """Parse structured MIDI into exact notes, drum_onsets, beats, downbeats, and key_index via MIT `mido`."""
    parsed, _ = parse_midi_track_annotations(midi_source)
    return parsed


@functools.lru_cache(maxsize=256)
def _load_midi_track_annotations_cached(
    midi_path_str: str,
    mtime_ns: int,
    file_size: int,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    parsed, track_records = parse_midi_track_annotations(Path(midi_path_str))
    tracks_by_idx = {int(tr["track"]): tr for tr in track_records}
    return parsed, tracks_by_idx


def load_midi_annotations_cached(
    midi_path: Union[str, Path],
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Lazily parse `midi_path` via MIT `mido` with a bounded per-process LRU cache (`maxsize=256`)."""
    p = Path(midi_path)
    st = p.stat()
    return _load_midi_track_annotations_cached(str(p), int(st.st_mtime_ns), int(st.st_size))


def parse_guitarset_jams(jams_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Parse structured GuitarSet JAMS JSON into exact notes, beats, downbeats, and key_index."""
    notes: list[dict[str, Any]] = []
    beats: list[float] = []
    downbeats: list[float] = []
    key_index: Optional[int] = None

    for ann in jams_doc.get("annotations") or ():
        ns = str(ann.get("namespace") or "").strip().lower()
        data = ann.get("data") or ()
        if ns == "note_midi":
            for obs in data:
                t0 = float(obs["time"])
                dur = max(0.02, float(obs["duration"]))
                pitch = int(round(float(obs["value"])))
                if 21 <= pitch <= 108:
                    notes.append(
                        {
                            "pitch": pitch,
                            "start_sec": round(t0, 5),
                            "end_sec": round(t0 + dur, 5),
                            "velocity": 96,
                            "program": 24,
                            "family": "guitar",
                        }
                    )
        elif ns == "beat_position":
            for obs in data:
                t = round(float(obs["time"]), 5)
                val = obs.get("value") or {}
                pos = int(val.get("position", 0)) if isinstance(val, Mapping) else 0
                beats.append(t)
                if pos == 1:
                    downbeats.append(t)
        elif ns == "key_mode" and key_index is None and data:
            raw_key = str(data[0].get("value") or "").strip()
            if ":" in raw_key:
                tonic_s, _, mode_s = raw_key.partition(":")
                pc = JAMS_TONIC_TO_PC.get(tonic_s.strip())
                if pc is not None:
                    is_minor = "minor" in mode_s.strip().lower()
                    key_index = (12 if is_minor else 0) + pc

    notes.sort(key=lambda n: (n["start_sec"], n["pitch"]))
    beats = sorted(set(beats))
    downbeats = sorted(set(downbeats))
    return {"notes": notes, "beats": beats, "downbeats": downbeats, "key_index": key_index}


# --- Deterministic Song/Speaker-Level Disjoint Splitter ---

def assign_disjoint_split(
    group_id: str,
    *,
    val_frac: float = 0.05,
    test_frac: float = 0.05,
) -> str:
    """Deterministic SHA-256 bucket split by `song_id`/`speaker`/`soundfont` guaranteeing zero cross-split leakage."""
    h = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    if h < test_frac:
        return "test"
    if h < test_frac + val_frac:
        return "val"
    return "train"


def assign_speaker_4way_split(
    speaker_id: str,
    *,
    cal_frac: float = 0.08,
    val_frac: float = 0.05,
    test_frac: float = 0.05,
) -> str:
    """Deterministic 4-way SHA-256 speaker split (`train`, `calibration`, `val`, `test`) for out-of-sample NAP."""
    h = int(hashlib.sha256(f"spk:{speaker_id}".encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    if h < test_frac:
        return "test"
    if h < test_frac + val_frac:
        return "val"
    if h < test_frac + val_frac + cal_frac:
        return "calibration"
    return "train"


def canonicalize_speaker_id(raw_speaker: str, *, corpus_id: str) -> str:
    """Unify speaker IDs across shared upstream reader pools so ZERO speakers ever leak across splits.

    - LibriSpeech, LibriTTS-R, MLS, and HiFi-TTS all use global numeric LibriVox reader IDs -> `libri_<id>`.
    - Lem Singing encodes language into speaker names (`singing_en_lem_<name>`, `singing_ja_lem_<name>`) -> `lem_<name>`.
    - All other corpora retain their structured speaker identifier cleanly.
    """
    raw = str(raw_speaker or "").strip()
    cid = str(corpus_id or "").strip().lower()
    if not raw:
        raise ValueError(f"Empty speaker ID for corpus '{corpus_id}'")
    if cid in ("librispeech", "libritts_r", "mls"):
        token = raw.removeprefix("libri_").strip()
        if not token.isdigit():
            raise ValueError(f"Expected numeric LibriVox speaker ID for '{cid}', got {raw!r}")
        return f"libri_{int(token)}"
    if cid == "hifitts":
        if raw.startswith("libri_") and raw[6:].isdigit():
            return f"libri_{int(raw[6:])}"
        if raw.isdigit():
            return f"libri_{int(raw)}"
        _head, sep, tail = raw.rpartition("_")
        if sep and tail.isdigit():
            return f"libri_{int(tail)}"
        return raw
    if cid == "lem_singing":
        if raw.startswith("lem_"):
            return raw
        _prefix, sep, suffix = raw.partition("_lem_")
        if sep and suffix:
            return f"lem_{suffix}"
        return raw
    return raw


def _is_singing_item(rec: Mapping[str, Any]) -> bool:
    dom = str(rec.get("domain") or rec.get("role") or "").strip().lower()
    if "singing" in dom:
        return True
    cid = str(rec.get("corpus_id") or rec.get("source") or "").strip().lower()
    return cid in SPEAKER_SINGING_CORPORA


def partition_speaker_splits(
    items: Sequence[Mapping[str, Any]],
    *,
    min_val_speakers: int = 300,
    min_test_speakers: int = 200,
    val_frac: float = 0.08,
    test_frac: float = 0.05,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically partition speaker items into strictly disjoint `(train, val, test)` splits.

    Unifies LibriVox and bilingual singer IDs before grouping so the same physical voice NEVER
    appears in more than one split. Allocates `>= min_val_speakers` (`>= 300`, yielding `>= 900`
    NAP condition-mean diffs `>> min_nap_pairs=500`) to `val` and `>= min_test_speakers` (`>= 200`)
    to strictly held-out `test` while retaining `~85-87%` of speakers for `train`, stratified so
    singing speakers appear in all three splits.
    """
    by_spk: dict[str, list[dict[str, Any]]] = {}
    singing_spk_set: set[str] = set()
    for raw_rec in items:
        rec = dict(raw_rec)
        cid = str(rec.get("corpus_id") or rec.get("source") or "").strip().lower()
        canon_spk = canonicalize_speaker_id(str(rec.get("speaker") or ""), corpus_id=cid)
        is_sing = _is_singing_item(rec)
        dom = "singing" if is_sing else "speech"
        rec["speaker"] = canon_spk
        rec["domain"] = dom
        rec.setdefault("role", dom)
        if not rec.get("condition"):
            lang_s = str(rec.get("lang") or "en").strip().lower()
            rec["condition"] = f"{dom}_{lang_s}_{cid}" if cid else f"{dom}_{lang_s}"
        by_spk.setdefault(canon_spk, []).append(rec)
        if is_sing:
            singing_spk_set.add(canon_spk)

    total_spks = len(by_spk)
    if total_spks == 0:
        return [], [], []
    if total_spks < 3:
        all_out = [r for s in sorted(by_spk.keys()) for r in by_spk[s]]
        return all_out, [], []

    def _rank_spks(spks: Sequence[str]) -> list[str]:
        return sorted(
            spks,
            key=lambda s: (hashlib.sha256(f"spk_split:{s}".encode("utf-8")).hexdigest(), s),
        )

    n_val_total = max(1, min(max(1, int(0.20 * total_spks)), max(int(min_val_speakers), int(round(val_frac * total_spks)))))
    n_test_total = max(1, min(max(1, int(0.15 * total_spks)), max(int(min_test_speakers), int(round(test_frac * total_spks)))))
    if n_val_total + n_test_total >= total_spks:
        n_test_total = max(1, (total_spks - 1) // 2)
        n_val_total = max(1, total_spks - 1 - n_test_total)

    ranked_sing = _rank_spks(sorted(singing_spk_set))
    ranked_speech = _rank_spks(sorted(set(by_spk.keys()) - singing_spk_set))

    val_spks: set[str] = set()
    test_spks: set[str] = set()
    train_spks: set[str] = set()

    if len(ranked_sing) >= 3:
        n_sing_test = min(n_test_total, max(1, int(round(0.15 * len(ranked_sing)))))
        n_sing_val = min(n_val_total, max(1, int(round(0.15 * len(ranked_sing)))))
        if n_sing_test + n_sing_val >= len(ranked_sing):
            n_sing_test = max(1, (len(ranked_sing) - 1) // 2)
            n_sing_val = max(1, len(ranked_sing) - 1 - n_sing_test)
        test_spks.update(ranked_sing[:n_sing_test])
        val_spks.update(ranked_sing[n_sing_test : n_sing_test + n_sing_val])
        train_spks.update(ranked_sing[n_sing_test + n_sing_val :])
    else:
        train_spks.update(ranked_sing)

    rem_test = max(0, n_test_total - len(test_spks))
    rem_val = max(0, n_val_total - len(val_spks))
    if ranked_speech:
        max_holdout_speech = max(0, len(ranked_speech) - 1)
        if rem_test + rem_val > max_holdout_speech:
            rem_test = min(rem_test, max_holdout_speech // 2)
            rem_val = min(rem_val, max_holdout_speech - rem_test)
        test_spks.update(ranked_speech[:rem_test])
        val_spks.update(ranked_speech[rem_test : rem_test + rem_val])
        train_spks.update(ranked_speech[rem_test + rem_val :])

    if not (train_spks.isdisjoint(val_spks) and train_spks.isdisjoint(test_spks) and val_spks.isdisjoint(test_spks)):
        raise RuntimeError("Speaker split partitioning invariant violated: non-disjoint speaker sets")

    train_out: list[dict[str, Any]] = []
    val_out: list[dict[str, Any]] = []
    test_out: list[dict[str, Any]] = []
    for spk in sorted(by_spk.keys()):
        if spk in test_spks:
            test_out.extend(by_spk[spk])
        elif spk in val_spks:
            val_out.extend(by_spk[spk])
        else:
            train_out.extend(by_spk[spk])
    return train_out, val_out, test_out


def _split_aux_pool_disjoint(
    paths: Sequence[str],
    *,
    val_frac: float = 0.1,
    salt: str = "",
    group_by_parent: bool = False,
) -> tuple[list[str], list[str]]:
    """Split RIR/noise/vocal auxiliary paths into strictly disjoint `(train_paths, val_paths)`."""
    unique_all = list(dict.fromkeys(str(p) for p in paths if p))
    if len(unique_all) < 2:
        return unique_all, []
    groups: dict[str, list[str]] = {}
    for p in unique_all:
        key = Path(p).parent.name if group_by_parent and Path(p).parent.name else p
        groups.setdefault(key, []).append(p)
    if len(groups) < 2:
        groups = {p: [p] for p in unique_all}

    def _score(gkey: str) -> float:
        return int(hashlib.sha256(f"{salt}:{gkey}".encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)

    ranked = sorted(groups.keys(), key=lambda g: (_score(g), g))
    val_keys = {g for g in ranked if _score(g) < val_frac}
    if not val_keys:
        val_keys = {ranked[0]}
    elif len(val_keys) == len(ranked):
        val_keys.remove(ranked[-1])

    train_out: list[str] = []
    val_out: list[str] = []
    for g in ranked:
        if g in val_keys:
            val_out.extend(groups[g])
        else:
            train_out.extend(groups[g])
    return train_out, val_out


def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> int:
    """Extract a `.zip` archive with strict Zip-Slip and symlink containment checks."""
    if not archive_path.is_file() or archive_path.stat().st_size <= 0:
        raise FileNotFoundError(f"Zip archive missing or empty: {archive_path}")
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            raw_name = info.filename.replace("\\", "/")
            if not raw_name or raw_name.startswith("/"):
                raise RuntimeError(f"Unsafe zip member path '{info.filename}' in {archive_path.name}")
            parts = Path(raw_name).parts
            if ".." in parts or (parts and ":" in parts[0]):
                raise RuntimeError(f"Unsafe zip member traversal '{info.filename}' in {archive_path.name}")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise RuntimeError(f"Unsafe zip symlink member '{info.filename}' in {archive_path.name}")
            target_path = (dest_root / raw_name).resolve()
            if target_path != dest_root and not target_path.is_relative_to(dest_root):
                raise RuntimeError(f"Zip member escapes destination '{info.filename}' in {archive_path.name}")
            if info.is_dir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted += 1
    return extracted


# --- Read-Only Indexer for Already-Staged GCS hsvc-clean/prepared/ Corpora ---

def _resolve_hsvc_source(src: str, allowed_sources: Mapping[str, dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Resolve live HSVC subfolder source names (e.g. `hui_german_others`, `aishell3_c01`) to allowed corpus meta."""
    if src in allowed_sources:
        return allowed_sources[src]
    for prefix, meta in allowed_sources.items():
        if src.startswith(f"{prefix}_"):
            return meta
    return None


def index_staged_hsvc_prepared(
    prepared_root: Path,
    *,
    role_filter: Optional[str] = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Index commercial-clean lossless audio already staged in `hsvc-clean/prepared/` (strictly read-only).

    Reads strictly from `provenance.json` + `manifest.json` (never globs `audio/` raw so blocked
    leftovers like `dns4_it` or `acestep-synth` can never enter). Normalizes VCTK to `ODC-By-1.0`.
    """
    prov_path = prepared_root / "provenance.json"
    man_path = prepared_root / "manifest.json"
    if not prov_path.is_file() or not man_path.is_file():
        raise FileNotFoundError(f"Expected staged HSVC provenance/manifest under {prepared_root}")

    prov_rows = json.loads(prov_path.read_text(encoding="utf-8"))
    allowed_sources: dict[str, dict[str, Any]] = {}
    corpus_ids: list[str] = []
    for row in prov_rows:
        src = str(row.get("source") or "").strip().lower()
        assert_not_blocked(src, context="staged_hsvc_provenance")
        mapped = STAGED_HSVC_SOURCE_MAP.get(src)
        if mapped is None:
            continue
        if role_filter is not None and mapped["role"] != role_filter:
            continue
        allowed_sources[src] = mapped
        cid = mapped["corpus_id"]
        if cid not in corpus_ids:
            corpus_ids.append(cid)

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    for split_bucket in ("train", "unseen_eval"):
        for rec in manifest.get(split_bucket) or ():
            src = str(rec.get("source") or "").strip().lower()
            raw_path = str(rec.get("path") or "").strip()
            assert_not_blocked(src, context="hsvc_staged_source")
            assert_not_blocked(raw_path, context=f"hsvc_staged:{src}")
            meta = _resolve_hsvc_source(src, allowed_sources)
            if meta is None:
                continue
            # Remap `/mnt/gcs/prepared/...` to caller's `prepared_root`
            marker = "/prepared/"
            pos = raw_path.find(marker)
            resolved_path = str(prepared_root / raw_path[pos + len(marker) :]) if pos >= 0 else raw_path
            lang_val = str(rec.get("lang") or meta["lang"])
            canon_spk = canonicalize_speaker_id(str(rec.get("speaker") or "spk0"), corpus_id=meta["corpus_id"])
            items.append(
                {
                    "id": str(rec.get("id") or Path(resolved_path).stem),
                    "audio_path": resolved_path,
                    "speaker": canon_spk,
                    "lang": lang_val,
                    "role": meta["role"],
                    "domain": meta["role"],
                    "condition": f"{meta['role']}_{lang_val}_{meta['corpus_id']}",
                    "corpus_id": meta["corpus_id"],
                    "license": meta["license"],
                    "duration": float(rec.get("duration", 0.0)),
                }
            )
    return corpus_ids, items


def stage_guitarset(dl_dir: Path, out_dir: Path) -> list[dict[str, Any]]:
    """Download and parse GuitarSet (CC-BY-4.0, Zenodo 3371780) WAV + JAMS annotations."""
    audio_zip = download_resumable(DATASET_URLS["guitarset"]["audio"], dl_dir / "guitarset_audio.zip")
    ann_zip = download_resumable(DATASET_URLS["guitarset"]["annotation"], dl_dir / "guitarset_ann.zip")
    audio_dir = out_dir / "guitarset" / "audio"
    ann_dir = out_dir / "guitarset" / "annotation"
    audio_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    if not any(audio_dir.rglob("*.wav")):
        _safe_extract_zip(audio_zip, audio_dir)
    if not any(ann_dir.rglob("*.jams")):
        _safe_extract_zip(ann_zip, ann_dir)

    jams_by_stem = {p.stem: p for p in sorted(ann_dir.rglob("*.jams"))}
    items: list[dict[str, Any]] = []
    for wav in sorted(audio_dir.rglob("*.wav")):
        stem = wav.stem
        # GuitarSet audio filenames end with `_mic`; match corresponding JAMS stem cleanly without regex
        base = stem[:-4] if stem.endswith("_mic") else stem
        jams_p = jams_by_stem.get(base)
        if jams_p is None:
            continue
        parsed = parse_guitarset_jams(json.loads(jams_p.read_text(encoding="utf-8")))
        items.append(
            {
                "song_id": f"guitarset_{base}",
                "corpus_id": "guitarset",
                "audio_path": str(wav),
                "stems": {"guitar": str(wav)},
                "mono_stems": True,
                **parsed,
            }
        )
    return items


def _list_hf_dataset_tree(tree_url: str) -> list[dict[str, Any]]:
    """Paginate HuggingFace dataset tree API cleanly without external deps or regex."""
    entries: list[dict[str, Any]] = []
    next_url: Optional[str] = validate_download_url(tree_url)
    while next_url:
        req = urllib.request.Request(validate_download_url(next_url), headers={"User-Agent": "rawchunks-cleanroom-stager/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            page = json.loads(resp.read().decode("utf-8"))
            if isinstance(page, list):
                entries.extend(page)
            link_hdr = resp.headers.get("Link") or ""
        next_url = None
        for part in link_hdr.split(","):
            if 'rel="next"' in part and "<" in part and ">" in part:
                start = part.index("<") + 1
                end = part.index(">", start)
                next_url = part[start:end].strip()
                break
    return entries


def stage_parirset_and_openslr28(dl_dir: Path, out_dir: Path) -> dict[str, list[str]]:
    """Download CC0-1.0 PaRIRset stereo RIRs (HuggingFace enricguso/parirset) + Apache-2.0 OpenSLR-28 RIRs/noises."""
    parir_dir = out_dir / "parirset"
    parir_dir.mkdir(parents=True, exist_ok=True)
    if not any(parir_dir.rglob("*.wav")):
        cfg = DATASET_URLS["parirset"]
        base_api = str(cfg["hf_tree_api"]).rstrip("/")
        base_res = str(cfg["hf_resolve_base"]).rstrip("/")
        jobs: list[tuple[str, Path, Optional[str]]] = []
        for split in cfg["splits"]:
            for item in _list_hf_dataset_tree(f"{base_api}/{split}"):
                rel = str(item.get("path") or "").strip()
                if not rel.lower().endswith(".wav"):
                    continue
                lfs_oid = (item.get("lfs") or {}).get("oid") if isinstance(item.get("lfs"), dict) else None
                jobs.append((f"{base_res}/{rel}", parir_dir / rel, str(lfs_oid) if lfs_oid else None))
        if not jobs:
            raise RuntimeError(f"No WAV RIR files discovered at {base_api}")
        print(f"[stage] Downloading {len(jobs)} PaRIRset CC0 stereo RIRs from enricguso/parirset...", flush=True)
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = [pool.submit(download_resumable, url, dest, expected_sha256=sha) for url, dest, sha in jobs]
            for f in as_completed(futs):
                f.result()

    slr28_zip = download_resumable(DATASET_URLS["openslr28"]["archive"], dl_dir / "rirs_noises.zip")
    slr28_dir = out_dir / "openslr28"
    slr28_dir.mkdir(parents=True, exist_ok=True)
    if not any(slr28_dir.rglob("*.wav")):
        _safe_extract_zip(slr28_zip, slr28_dir)

    rirs: list[str] = [str(p) for p in sorted(parir_dir.rglob("*.wav"))]
    noises: list[str] = []
    for p in sorted(slr28_dir.rglob("*.wav")):
        low = p.as_posix().lower()
        if "pointsource_noises" in low or "isotropic_noises" in low or "/noises/" in low:
            noises.append(str(p))
        else:
            rirs.append(str(p))
    print(f"[stage] Staged {len(rirs)} clean RIRs and {len(noises)} OpenSLR-28 noises", flush=True)
    return {"rirs": rirs, "noises": noises}


def _parse_csv_bool(value: Any) -> bool:
    return str(value or "").strip().lower() in ("true", "1", "yes")


def _safe_rel_subpath(raw: str) -> Optional[Path]:
    cleaned = str(raw or "").strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    if not cleaned:
        return None
    rel = Path(cleaned)
    if ".." in rel.parts:
        return None
    return rel


def _is_lossless_audio_file(path: Path) -> bool:
    """Verify extension and container magic bytes for lossless WAV (RIFF/WAVE) or FLAC (fLaC)."""
    ext = path.suffix.lower()
    if ext not in LOSSLESS_EXTS or not path.is_file():
        return False
    with path.open("rb") as fh:
        head = fh.read(12)
    if ext == ".wav":
        return len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE"
    if ext == ".flac":
        return len(head) >= 4 and head[:4] == b"fLaC"
    return False


def _verify_and_extract_targz(
    archive_path: Path,
    dest_dir: Path,
    *,
    required_member_name: Optional[Union[str, Sequence[str]]] = None,
) -> int:
    """Verify `.tar.gz` archive integrity and path safety while extracting in a single streaming pass."""
    if not archive_path.is_file() or archive_path.stat().st_size <= 0:
        raise FileNotFoundError(f"Archive missing or empty: {archive_path}")
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extract_kw: dict[str, Any] = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    extracted = 0
    if required_member_name is None:
        required_names: frozenset[str] = frozenset()
    elif isinstance(required_member_name, str):
        required_names = frozenset({required_member_name})
    else:
        required_names = frozenset(str(x) for x in required_member_name if x)
    found_required = not required_names
    with tarfile.open(str(archive_path), "r:gz") as tf:
        for member in tf:
            raw_name = member.name.replace("\\", "/")
            if raw_name.startswith("/") or ".." in Path(raw_name).parts:
                raise RuntimeError(f"Unsafe archive member path '{member.name}' in {archive_path.name}")
            target_path = (dest_root / raw_name).resolve()
            if target_path != dest_root and not target_path.is_relative_to(dest_root):
                raise RuntimeError(f"Archive member escapes destination '{member.name}' in {archive_path.name}")
            if member.issym() or member.islnk():
                link_base = target_path.parent if member.issym() else dest_root
                link_target = (link_base / member.linkname).resolve()
                if not link_target.is_relative_to(dest_root):
                    raise RuntimeError(f"Unsafe archive link '{member.name}' -> '{member.linkname}'")
            elif not (member.isfile() or member.isdir()):
                continue
            if required_names and Path(raw_name).name in required_names:
                found_required = True
            tf.extract(member, path=str(dest_root), **extract_kw)
            extracted += 1
    if extracted == 0 or not found_required:
        raise RuntimeError(
            f"Archive integrity check failed for {archive_path.name}: "
            f"extracted={extracted}, required={required_member_name!r}, found={found_required}"
        )
    return extracted


def _locate_spdmx_table(spdmx_root: Path, filename: str) -> Optional[Path]:
    for cand in (
        spdmx_root / filename,
        spdmx_root / f"{filename}.gz",
        spdmx_root / "indexes" / filename,
        spdmx_root / "indexes" / f"{filename}.gz",
    ):
        if cand.is_file():
            return cand
    return None


def _iter_csv_dict_rows(path: Path) -> Iterator[dict[str, str]]:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                yield dict(row)
    else:
        with path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                yield dict(row)


def _resolve_spdmx_stem_path(
    spdmx_root: Path,
    row: Mapping[str, str],
    *,
    song_id: str,
    track: int,
) -> Optional[Path]:
    """Resolve official SPDMX track FLAC/WAV path strictly from structured CSV columns (`path`/`chunk`)."""
    candidate_dirs: list[Path] = []
    rel_dir = _safe_rel_subpath(row.get("path", ""))
    if rel_dir is not None:
        candidate_dirs.append(spdmx_root / rel_dir)
    raw_chunk = str(row.get("chunk") or "").strip()
    if raw_chunk:
        rel_song = _safe_rel_subpath(song_id)
        if rel_song is not None:
            candidate_dirs.append(spdmx_root / f"chunk_{int(float(raw_chunk))}" / rel_song)
    rel_song = _safe_rel_subpath(song_id)
    if rel_song is not None:
        candidate_dirs.append(spdmx_root / "audio" / rel_song)

    for folder in candidate_dirs:
        for ext in (".flac", ".wav"):
            cand = folder / f"{track}{ext}"
            if _is_lossless_audio_file(cand):
                return cand
    return None


def _resolve_spdmx_midi_path(
    spdmx_root: Path,
    row: Mapping[str, str],
    *,
    song_id: str,
) -> Optional[Path]:
    """Resolve official SPDMX `mix.mid` strictly from structured CSV columns (`mid`/`path`/`chunk`)."""
    rel_mid = _safe_rel_subpath(row.get("mid", ""))
    if rel_mid is not None:
        cand = spdmx_root / rel_mid
        if cand.is_file():
            return cand
    rel_dir = _safe_rel_subpath(row.get("path", ""))
    if rel_dir is not None:
        cand = spdmx_root / rel_dir / "mix.mid"
        if cand.is_file():
            return cand
    raw_chunk = str(row.get("chunk") or "").strip()
    rel_song = _safe_rel_subpath(song_id)
    if raw_chunk and rel_song is not None:
        cand = spdmx_root / f"chunk_{int(float(raw_chunk))}" / rel_song / "mix.mid"
        if cand.is_file():
            return cand
    if rel_song is not None:
        cand = spdmx_root / "mid" / f"{song_id}.mid"
        if cand.is_file():
            return cand
    return None


def _resolve_spdmx_mix_path(
    spdmx_root: Path,
    row: Mapping[str, str],
    *,
    song_id: str,
    resolved_tracks: Sequence[tuple[int, Path]],
    is_multitrack: bool,
) -> Optional[Path]:
    """Resolve official SPDMX `mix.flac`, honoring the single-track `0.flac` omission spec."""
    rel_mix = _safe_rel_subpath(row.get("mix", ""))
    if rel_mix is not None:
        cand = spdmx_root / rel_mix
        if _is_lossless_audio_file(cand):
            return cand
    rel_dir = _safe_rel_subpath(row.get("path", ""))
    if rel_dir is not None:
        for ext in (".flac", ".wav"):
            cand = spdmx_root / rel_dir / f"mix{ext}"
            if _is_lossless_audio_file(cand):
                return cand
    raw_chunk = str(row.get("chunk") or "").strip()
    rel_song = _safe_rel_subpath(song_id)
    if raw_chunk and rel_song is not None:
        for ext in (".flac", ".wav"):
            cand = spdmx_root / f"chunk_{int(float(raw_chunk))}" / rel_song / f"mix{ext}"
            if _is_lossless_audio_file(cand):
                return cand
    if rel_song is not None:
        for ext in (".flac", ".wav"):
            cand = spdmx_root / "mix" / f"{song_id}{ext}"
            if _is_lossless_audio_file(cand):
                return cand
    # Official SPDMX spec: single-track songs omit `mix.flac` because it duplicates `0.flac`
    if not is_multitrack and len(resolved_tracks) == 1:
        return resolved_tracks[0][1]
    return None


def _classify_spdmx_track(
    program: int,
    is_drum: bool,
    *,
    category: str = "",
    backend: str = "",
) -> tuple[str, str, Optional[int]]:
    """Map structured SPDMX (`program`, `is_drum`, `category`, `backend`) -> `(family, stem_6, hf_cutoff_hz)`."""
    cat = str(category or "").strip().lower()
    bk = str(backend or "").strip().lower()
    family = gm_program_to_family(program, is_drum=is_drum)
    if is_drum or cat == "drums":
        family = "drums"
    elif cat == "voice":
        # SPDMX guardrail: synthesized choir/voice soundfonts NEVER map to `vocals`
        family = "other"
    elif family == "other" and cat in SPDMX_CATEGORY_TO_FAMILY:
        family = SPDMX_CATEGORY_TO_FAMILY[cat]
    stem_6 = gm_family_to_6stem(family)
    if stem_6 == "vocals":
        stem_6 = "other"
    hf_cutoff_hz: Optional[int] = (
        8000
        if (bk in SPDMX_DDSP_BACKENDS or cat in SPDMX_DDSP_CATEGORIES or family in SPDMX_DDSP_FAMILIES)
        else None
    )
    return family, stem_6, hf_cutoff_hz


def download_spdmx_from_mdc(
    dl_dir: Path,
    out_dir: Path,
    *,
    api_key: Optional[str] = None,
    parts: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Path:
    """Download & extract official CC-BY-4.0 multi-part SPDMX archives via Mozilla Data Collective API.

    Supports multi-part SPDMX archives where Part 2 is audio-data-only (verifies `stems.csv` OR
    `stems.csv.gz` after extracting ALL parts). Fails closed when `MDC_API_KEY` is missing for any
    part requiring network download.
    """
    token = (api_key if api_key is not None else os.environ.get("MDC_API_KEY", "")).strip()
    cfg = DATASET_URLS["spdmx"]
    api_base = str(cfg["mdc_api_base"]).rstrip("/")
    part_specs = list(parts if parts is not None else cfg["parts"])
    spdmx_dir = out_dir / "spdmx"
    spdmx_dir.mkdir(parents=True, exist_ok=True)

    for part in part_specs:
        dataset_id = str(part["id"]).strip()
        filename = str(part["filename"]).strip()
        expected_sha = str(part.get("sha256") or "").strip() or None
        marker = spdmx_dir / f".extracted_{dataset_id}"
        if marker.is_file():
            continue
        archive_path = dl_dir / filename
        if not (
            archive_path.is_file()
            and archive_path.stat().st_size > 0
            and (expected_sha is None or sha256_file(archive_path).lower() == expected_sha.lower())
        ):
            if not token:
                raise RuntimeError(
                    "MDC_API_KEY is required to download SPDMX archives from Mozilla Data Collective "
                    "(accept CC-BY-4.0 terms on mozilladatacollective.com and supply MDC_API_KEY at runtime)."
                )
            session_url = validate_download_url(f"{api_base}/datasets/{dataset_id}/download", allow_loopback_http=True)
            req = urllib.request.Request(
                session_url,
                data=b"",
                method="POST",
                headers={
                    "Authorization": f"Bearer {token}",
                    "User-Agent": "rawchunks-cleanroom-stager/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            download_url = str(payload.get("downloadUrl") or "").strip()
            if not download_url:
                raise RuntimeError(f"MDC download session for '{dataset_id}' returned no downloadUrl")
            resp_sha = str(payload.get("checksum") or "").strip() or None
            if expected_sha and resp_sha and expected_sha.lower() != resp_sha.lower():
                raise RuntimeError(
                    f"MDC checksum mismatch for '{dataset_id}': expected {expected_sha}, API returned {resp_sha}"
                )
            verify_sha = expected_sha or resp_sha
            download_resumable(download_url, archive_path, expected_sha256=verify_sha, allow_loopback_http=True)
        # Do NOT require stems.csv inside every individual part (Part 2 is audio-data-only).
        _verify_and_extract_targz(archive_path, spdmx_dir)
        marker.write_text(f"{filename}\n", encoding="utf-8")

    # Verify structured index table (`stems.csv` or `stems.csv.gz`) exists after extracting all parts.
    if _locate_spdmx_table(spdmx_dir, "stems.csv") is None:
        raise RuntimeError(
            f"SPDMX extraction integrity check failed under {spdmx_dir}: "
            "neither stems.csv nor stems.csv.gz (under root or indexes/) found after extracting all parts"
        )
    return spdmx_dir


def _index_single_spdmx_song(
    spdmx_root: Path,
    raw_song_id: str,
    raw_stem_rows: Sequence[Mapping[str, str]],
    song_meta: Mapping[str, str],
    song_soundfonts: Mapping[int, tuple[str, str, str]],
) -> Optional[dict[str, Any]]:
    """Index one SPDMX song into a compact metadata record referencing `midi_path` (zero inline MIDI arrays)."""
    stem_rows = sorted(raw_stem_rows, key=lambda r: int(float(r["track"])))
    ref_row = song_meta if song_meta else stem_rows[0]

    resolved_tracks: list[tuple[int, Path, Mapping[str, str]]] = []
    for srow in stem_rows:
        tr_idx = int(float(srow["track"]))
        stem_p = _resolve_spdmx_stem_path(spdmx_root, srow, song_id=raw_song_id, track=tr_idx)
        if stem_p is not None:
            resolved_tracks.append((tr_idx, stem_p, srow))
    if not resolved_tracks:
        return None

    if "subset:multitrack" in song_meta and str(song_meta.get("subset:multitrack") or "").strip() != "":
        is_multitrack = _parse_csv_bool(song_meta["subset:multitrack"])
    elif "n_tracks" in song_meta and str(song_meta.get("n_tracks") or "").strip() != "":
        is_multitrack = int(float(song_meta["n_tracks"])) >= 2
    else:
        is_multitrack = len(stem_rows) >= 2

    midi_path = _resolve_spdmx_midi_path(spdmx_root, ref_row, song_id=raw_song_id)
    if midi_path is None:
        midi_path = _resolve_spdmx_midi_path(spdmx_root, stem_rows[0], song_id=raw_song_id)
    mix_path = _resolve_spdmx_mix_path(
        spdmx_root,
        ref_row,
        song_id=raw_song_id,
        resolved_tracks=[(t, p) for t, p, _ in resolved_tracks],
        is_multitrack=is_multitrack,
    )
    if midi_path is None or mix_path is None:
        return None

    parsed, midi_tracks = parse_midi_track_annotations(midi_path)
    midi_tracks_by_idx = {int(mt["track"]): mt for mt in midi_tracks}

    stem6_paths: dict[str, list[str]] = {}
    stem6_cutoffs: dict[str, list[int]] = {}
    drum_piece_paths: dict[str, list[str]] = {}
    drum_piece_cutoffs: dict[str, list[int]] = {}
    stem_tracks: list[dict[str, Any]] = []
    melodic_families: set[str] = set()
    has_drums = False

    for tr_idx, stem_p, srow in resolved_tracks:
        mt = midi_tracks_by_idx.get(tr_idx)
        program = int(float(srow.get("program") or 0))
        is_drum = _parse_csv_bool(srow.get("is_drum")) or bool(mt is not None and mt.get("is_drum_channel"))
        sf_entry = song_soundfonts.get(tr_idx, ("", "", ""))
        sf_cat, sf_backend = sf_entry[0], sf_entry[1]
        sf_group = sf_entry[2] if len(sf_entry) >= 3 else ""
        row_cat = str(srow.get("category") or "").strip().lower() or sf_cat
        family, stem_6, hf_cutoff = _classify_spdmx_track(
            program,
            is_drum,
            category=row_cat,
            backend=sf_backend,
        )
        # Preserve EVERY multi-track stem within the same 6-stem class (summed cleanly by MultitrackStemDataset)
        stem6_paths.setdefault(stem_6, []).append(str(stem_p))
        if hf_cutoff is not None:
            stem6_cutoffs.setdefault(stem_6, []).append(int(hf_cutoff))

        track_entry: dict[str, Any] = {
            "track": tr_idx,
            "audio_path": str(stem_p),
            "program": program,
            "is_drum": is_drum,
            "family": family,
            "stem": stem_6,
            "category": row_cat,
            "backend": sf_backend,
        }
        if sf_group:
            track_entry["soundfont_group"] = sf_group
        if hf_cutoff is not None:
            track_entry["hf_cutoff_hz"] = int(hf_cutoff)

        if is_drum or family == "drums":
            has_drums = True
            drum_pieces = list(mt["drum_pieces"]) if mt is not None else []
            if not drum_pieces and mt is not None and mt.get("notes"):
                drum_pieces = sorted(
                    {
                        GM_DRUM_TO_5PIECE[int(n["pitch"])]
                        for n in mt["notes"]
                        if int(n["pitch"]) in GM_DRUM_TO_5PIECE
                    }
                )
            if drum_pieces:
                track_entry["drum_pieces"] = drum_pieces
                # Bind every isolated GM 5-piece kit stem track (supporting multiple tracks per piece,
                # e.g. crash + ride -> cymbals, rack tom + floor tom -> toms; never binding combined-kit tracks)
                if len(drum_pieces) == 1:
                    piece = drum_pieces[0]
                    drum_piece_paths.setdefault(piece, []).append(str(stem_p))
                    if hf_cutoff is not None:
                        drum_piece_cutoffs.setdefault(piece, []).append(int(hf_cutoff))
        else:
            if family in MUSCRIPTOR_MELODIC_FAMILIES:
                melodic_families.add(family)
            track_entry["has_notes"] = bool(mt is not None and mt["notes"])

        stem_tracks.append(track_entry)

    stems: dict[str, Union[str, list[str]]] = {}
    hf_cutoffs: dict[str, int] = {}
    for stem_6, paths in stem6_paths.items():
        stems[stem_6] = paths[0] if len(paths) == 1 else paths
        cuts = stem6_cutoffs.get(stem_6)
        if cuts:
            hf_cutoffs[stem_6] = int(min(cuts))

    for piece, paths in drum_piece_paths.items():
        stems[piece] = paths[0] if len(paths) == 1 else paths
        cuts = drum_piece_cutoffs.get(piece)
        if cuts:
            hf_cutoffs[piece] = int(min(cuts))

    if not stems:
        return None

    raw_len = str(song_meta.get("song_length") or stem_rows[0].get("song_length") or "").strip()
    duration_sec = float(raw_len) if raw_len and float(raw_len) > 0.0 else float(parsed["duration_sec"])
    if "subset:bdgp" in song_meta and str(song_meta.get("subset:bdgp") or "").strip() != "":
        is_bdgp = _parse_csv_bool(song_meta["subset:bdgp"])
    else:
        is_bdgp = {"bass", "drums", "guitar", "piano"}.issubset(stems.keys())

    instrument = (
        next(iter(melodic_families))
        if (len(melodic_families) == 1 and not has_drums and len(stem_tracks) == 1)
        else "mix"
    )
    safe_song_id = raw_song_id.replace("/", "_").replace("\\", "_")
    return {
        "song_id": f"spdmx_{safe_song_id}",
        "corpus_id": "spdmx",
        "audio_path": str(mix_path),
        "mix_path": str(mix_path),
        "midi_path": str(midi_path),
        "stems": stems,
        "stem_tracks": stem_tracks,
        "hf_cutoffs": hf_cutoffs,
        "instrument": instrument,
        "mono_stems": True,
        "subset_multitrack": is_multitrack,
        "subset_bdgp": is_bdgp,
        "duration": round(duration_sec, 4),
        "key_index": parsed["key_index"],
        "has_notes": bool(parsed["notes"]),
        "has_drum_onsets": bool(parsed["drum_onsets"]),
        "has_beats": bool(parsed["beats"]),
    }


def _index_spdmx_song_batch(
    args: tuple[
        str,
        list[tuple[str, list[dict[str, str]], dict[str, str], dict[int, tuple[str, str, str]]]],
    ],
) -> list[dict[str, Any]]:
    """Top-level picklable batch worker for parallel SPDMX indexing across `ProcessPoolExecutor`."""
    spdmx_root = Path(args[0])
    out: list[dict[str, Any]] = []
    for raw_song_id, stem_rows, song_meta, song_soundfonts in args[1]:
        rec = _index_single_spdmx_song(spdmx_root, raw_song_id, stem_rows, song_meta, song_soundfonts)
        if rec is not None:
            out.append(rec)
    return out


def index_spdmx_directory(
    spdmx_root: Path,
    *,
    max_songs: int = 0,
    workers: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Index extracted SPDMX (arXiv:2611.09140, CC-BY-4.0) strictly from structured CSV tables.

    Parses official `stems.csv` (required), `songs.csv` (optional), and `stem_soundfonts.csv`
    (optional) via `csv.DictReader` with ZERO filename heuristics, parallelized across
    `ProcessPoolExecutor` and deterministically sorted by `song_id`:
      - Resolves `chunk_N/<song_id>/{0.flac..K.flac, mix.flac, mix.mid}` from CSV columns
        (including single-track `0.flac` mix resolution per SPDMX spec).
      - Maps stems via exact `program`, `is_drum`, and `category` columns (`gm_program_to_family()`
        + `GM_DRUM_TO_5PIECE`).
      - Choir/voice soundfonts NEVER map to `vocals` (mapped strictly to `other`).
      - Strings/brass/winds rendered via 16 kHz MIDI-DDSP tagged with `hf_cutoffs[stem] = 8000`.
      - Emits compact metadata records referencing `midi_path` (with `key_index`, `has_notes`,
        `has_drum_onsets`, `has_beats`, and per-track `has_notes`/`drum_pieces`) without inlining
        per-song MIDI arrays, so 254k-song indexing fits in <1 GB RAM.
    """
    stems_csv = _locate_spdmx_table(spdmx_root, "stems.csv")
    if stems_csv is None:
        raise FileNotFoundError(
            f"SPDMX structured metadata table 'stems.csv' (or 'stems.csv.gz') not found under {spdmx_root}"
        )

    songs_by_id: dict[str, dict[str, str]] = {}
    songs_csv = _locate_spdmx_table(spdmx_root, "songs.csv")
    if songs_csv is not None:
        for row in _iter_csv_dict_rows(songs_csv):
            sid = str(row.get("song_id") or "").strip()
            if sid:
                songs_by_id[sid] = row

    soundfonts_by_song: dict[str, dict[int, tuple[str, str, str]]] = {}
    sf_csv = _locate_spdmx_table(spdmx_root, "stem_soundfonts.csv")
    if sf_csv is not None:
        for row in _iter_csv_dict_rows(sf_csv):
            sid = str(row.get("song_id") or "").strip()
            raw_tr = str(row.get("track") or "").strip()
            if not sid or not raw_tr:
                continue
            # Keep strictly `category`, `backend`, and an opaque SHA-256 digest of soundfont ID for split holdout
            # (never copy unlogged upstream pool labels into manifests).
            cat = str(row.get("category") or "").strip().lower()
            bk = str(row.get("backend") or "").strip().lower()
            sf_raw = str(row.get("soundfont_id") or row.get("soundfont_id_locked") or "").strip().lower()
            sf_group = hashlib.sha256(sf_raw.encode("utf-8")).hexdigest()[:16] if sf_raw else ""
            soundfonts_by_song.setdefault(sid, {})[int(float(raw_tr))] = (cat, bk, sf_group)

    stems_by_song: dict[str, list[dict[str, str]]] = {}
    for row in _iter_csv_dict_rows(stems_csv):
        sid = str(row.get("song_id") or "").strip()
        if sid:
            stems_by_song.setdefault(sid, []).append(row)

    raw_song_ids = sorted(
        stems_by_song.keys(),
        key=lambda sid: (f"spdmx_{sid.replace('/', '_').replace(chr(92), '_')}", sid),
    )
    if workers is not None:
        n_workers = max(1, int(workers))
    else:
        n_workers = min(os.cpu_count() or 1, 64) if len(raw_song_ids) >= 64 else 1

    records: list[dict[str, Any]] = []
    if n_workers <= 1 or len(raw_song_ids) <= 1:
        for raw_song_id in raw_song_ids:
            rec = _index_single_spdmx_song(
                spdmx_root,
                raw_song_id,
                stems_by_song[raw_song_id],
                songs_by_id.get(raw_song_id, {}),
                soundfonts_by_song.get(raw_song_id, {}),
            )
            if rec is not None:
                records.append(rec)
                if max_songs > 0 and len(records) >= max_songs:
                    break
    else:
        batch_size = max(1, min(256, math.ceil(len(raw_song_ids) / float(n_workers * 4))))
        root_str = str(spdmx_root)
        max_pending = max(2, n_workers * 2)
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            pending: deque[Any] = deque()
            stopped = False
            for start in range(0, len(raw_song_ids), batch_size):
                chunk_sids = raw_song_ids[start : start + batch_size]
                batch_payload = (
                    root_str,
                    [
                        (
                            sid,
                            stems_by_song[sid],
                            songs_by_id.get(sid, {}),
                            soundfonts_by_song.get(sid, {}),
                        )
                        for sid in chunk_sids
                    ],
                )
                pending.append(pool.submit(_index_spdmx_song_batch, batch_payload))
                if len(pending) >= max_pending:
                    for rec in pending.popleft().result():
                        records.append(rec)
                        if max_songs > 0 and len(records) >= max_songs:
                            stopped = True
                            break
                    if stopped:
                        break
            while pending and not stopped:
                for rec in pending.popleft().result():
                    records.append(rec)
                    if max_songs > 0 and len(records) >= max_songs:
                        stopped = True
                        break

    records.sort(key=lambda r: str(r["song_id"]))
    return records


def validate_nsynth_audio(wav: np.ndarray, sr: int) -> tuple[bool, Optional[int]]:
    """Verify NSynth single-note audio is lossless >=16 kHz, finite, non-silent, and spectrally active."""
    if int(sr) < MIN_SPEECH_SR or wav.size < 1024:
        return False, None
    mono = np.asarray(wav, dtype=np.float32)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    if not bool(np.all(np.isfinite(mono))):
        return False, None
    ac = mono - float(np.mean(mono))
    rms = float(np.sqrt(np.mean(ac * ac)))
    peak = float(np.max(np.abs(ac)))
    if rms < 1e-4 or peak <= 0.0:
        return False, None

    # Active musical-band spectral energy check (rejects DC-only / degenerate corrupt files)
    n_fft = min(16384, int(ac.size))
    seg = ac[:n_fft] * np.hanning(n_fft).astype(np.float32)
    mag2 = np.abs(np.fft.rfft(seg)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    band = (freqs >= 20.0) & (freqs <= min(float(sr) * 0.48, 7600.0))
    if not bool(band.any()) or float(mag2[band].mean()) < 1e-10:
        return False, None

    if int(sr) >= MIN_MUSIC_SR:
        ok_hf, _ = has_true_fullband_hf(mono, int(sr))
        return True, (None if ok_hf else 8000)
    return True, int(sr) // 2


def _locate_nsynth_split_dir(nsynth_root: Path, split: str) -> Optional[Path]:
    for cand in (nsynth_root / f"nsynth-{split}", nsynth_root / split):
        if (cand / "examples.json").is_file():
            return cand
    if (nsynth_root / "examples.json").is_file() and nsynth_root.name in (f"nsynth-{split}", split):
        return nsynth_root
    return None


def index_nsynth_directory(
    nsynth_root: Path,
    *,
    splits: Sequence[str] = ("train", "valid", "test"),
    max_items_per_split: int = 0,
) -> list[dict[str, Any]]:
    """Parse structured NSynth `examples.json` + lossless WAVs and apply spectral quality checks."""
    all_records: list[dict[str, Any]] = []
    for raw_split in splits:
        canonical_split = NSYNTH_SPLIT_MAP.get(str(raw_split).strip().lower())
        if canonical_split is None:
            raise ValueError(f"Unsupported NSynth split '{raw_split}'; expected one of {sorted(NSYNTH_SPLIT_MAP.keys())}")
        split_dir = _locate_nsynth_split_dir(nsynth_root, raw_split)
        if split_dir is None:
            continue
        examples_path = split_dir / "examples.json"
        examples_doc = json.loads(examples_path.read_text(encoding="utf-8"))
        if not isinstance(examples_doc, Mapping):
            raise ValueError(f"NSynth examples.json at {examples_path} must be a JSON object")

        split_records: list[dict[str, Any]] = []
        audio_dir = split_dir / "audio"
        for key in sorted(examples_doc.keys()):
            meta = examples_doc[key]
            if not isinstance(meta, Mapping):
                continue
            note_str = str(meta.get("note_str") or key).strip()
            if not note_str:
                continue
            wav_path = audio_dir / f"{note_str}.wav"
            if not _is_lossless_audio_file(wav_path):
                continue
            wav, sr = read_audio(wav_path, always_2d=False)
            valid_audio, hf_cutoff = validate_nsynth_audio(wav, sr)
            if not valid_audio:
                continue

            pitch = int(meta["pitch"])
            velocity = int(meta["velocity"])
            family_str = str(meta["instrument_family_str"]).strip().lower()
            source_str = str(meta["instrument_source_str"]).strip().lower()
            instrument_str = str(
                meta.get("instrument_str") or f"{family_str}_{source_str}_{meta.get('instrument', 0)}"
            ).strip()
            qualities_str = [str(q).strip().lower() for q in (meta.get("qualities_str") or ()) if str(q).strip()]
            instrument = NSYNTH_FAMILY_TO_INSTRUMENT.get(family_str, "mix")
            duration_sec = round(float(wav.shape[0]) / float(sr), 4)
            note_end_sec = 3.0 if duration_sec >= 3.5 else round(max(0.05, duration_sec * 0.75), 4)

            rec: dict[str, Any] = {
                "song_id": f"nsynth_{note_str}",
                "note_str": note_str,
                "corpus_id": "nsynth",
                "split": canonical_split,
                "audio_path": str(wav_path),
                "ref_audio_path": str(wav_path),
                "pitch": pitch,
                "velocity": velocity,
                "instrument": instrument,
                "instrument_str": instrument_str,
                "instrument_family_str": family_str,
                "instrument_source_str": source_str,
                "qualities_str": qualities_str,
                "sample_rate": int(sr),
                "duration": duration_sec,
                "mono_stems": True,
                "notes": [
                    {
                        "pitch": pitch,
                        "start_sec": 0.0,
                        "end_sec": note_end_sec,
                        "velocity": velocity,
                        "family": instrument,
                    }
                ],
            }
            if hf_cutoff is not None:
                rec["hf_cutoff_hz"] = int(hf_cutoff)
            split_records.append(rec)
            if max_items_per_split > 0 and len(split_records) >= max_items_per_split:
                break

        # Pair each note deterministically with a cross-pitch reference note of the SAME `instrument_str`
        # strictly within the same split (zero cross-split leakage, true zero-shot timbre cloning pairs)
        by_inst: dict[str, list[dict[str, Any]]] = {}
        for rec in split_records:
            by_inst.setdefault(str(rec["instrument_str"]), []).append(rec)
        for group in by_inst.values():
            group.sort(key=lambda r: (int(r["pitch"]), int(r["velocity"]), str(r["note_str"])))
            n = len(group)
            if n >= 2:
                half = n // 2
                for idx, rec in enumerate(group):
                    rec["ref_audio_path"] = str(group[(idx + half) % n]["audio_path"])

        all_records.extend(split_records)
    return all_records


def stage_nsynth(
    dl_dir: Path,
    out_dir: Path,
    *,
    splits: Sequence[str] = ("train", "valid", "test"),
    max_items_per_split: int = 0,
) -> list[dict[str, Any]]:
    """Download, verify, extract, filter, and index official CC-BY-4.0 NSynth splits."""
    nsynth_urls = DATASET_URLS["nsynth"]
    nsynth_dir = out_dir / "nsynth"
    nsynth_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        if split not in nsynth_urls:
            raise ValueError(f"Unknown NSynth split '{split}'; expected subset of {sorted(nsynth_urls.keys())}")
        split_dir = nsynth_dir / f"nsynth-{split}"
        if not (split_dir / "examples.json").is_file():
            archive_path = dl_dir / f"nsynth-{split}.jsonwav.tar.gz"
            download_resumable(str(nsynth_urls[split]), archive_path)
            _verify_and_extract_targz(archive_path, nsynth_dir, required_member_name="examples.json")
    return index_nsynth_directory(
        nsynth_dir,
        splits=splits,
        max_items_per_split=max_items_per_split,
    )


_DRUM_KIT_STEM_KEYS: frozenset[str] = frozenset({"kick", "snare", "toms", "hihat", "cymbals"})


def _stem_audio_has_energy(
    path_or_paths: Union[str, Sequence[str]],
    *,
    min_rms: float = 1e-4,
    min_peak: float = 1e-3,
) -> bool:
    """Verify at least one stem file exists and contains finite audio energy above 16-bit PCM dither floor."""
    if isinstance(path_or_paths, (list, tuple)):
        paths = [str(p) for p in path_or_paths if p]
    elif path_or_paths:
        paths = [str(path_or_paths)]
    else:
        paths = []
    for raw in paths:
        p = Path(raw)
        if not p.is_file() or p.stat().st_size <= 0:
            continue
        wav, _sr = read_audio(p, always_2d=False)
        if wav.size == 0:
            continue
        arr = np.asarray(wav, dtype=np.float32)
        if not bool(np.all(np.isfinite(arr))):
            continue
        ac = arr - float(np.mean(arr))
        rms = float(np.sqrt(np.mean(ac * ac)))
        peak = float(np.max(np.abs(ac)))
        if rms >= float(min_rms) and peak >= float(min_peak):
            return True
    return False


def _project_skey_record(rec: Mapping[str, Any], *, split: Optional[str] = None) -> dict[str, Any]:
    """Emit minimal key-detection record (zero inline notes/beats/drums)."""
    out: dict[str, Any] = {
        "song_id": str(rec["song_id"]),
        "corpus_id": str(rec["corpus_id"]),
        "audio_path": str(rec["audio_path"]),
        "key_index": int(rec["key_index"]),
    }
    eff_split = split if split is not None else rec.get("split")
    if eff_split is not None:
        out["split"] = str(eff_split)
    if rec.get("duration") is not None:
        out["duration"] = rec["duration"]
    return out


def _project_6stem_record(rec: Mapping[str, Any], *, split: Optional[str] = None) -> dict[str, Any]:
    """Emit minimal 6-stem separation record (zero inline notes/beats/drums)."""
    out: dict[str, Any] = {
        "song_id": str(rec["song_id"]),
        "corpus_id": str(rec["corpus_id"]),
        "audio_path": str(rec["audio_path"]),
        "mix_path": str(rec.get("mix_path") or rec["audio_path"]),
        "stems": dict(rec.get("stems") or {}),
        "hf_cutoffs": dict(rec.get("hf_cutoffs") or {}),
        "mono_stems": bool(rec.get("mono_stems", False)),
    }
    eff_split = split if split is not None else rec.get("split")
    if eff_split is not None:
        out["split"] = str(eff_split)
    if rec.get("duration") is not None:
        out["duration"] = rec["duration"]
    return out


def _project_drum_kit_record(
    rec: Mapping[str, Any],
    *,
    split: Optional[str] = None,
    active_pieces: Optional[frozenset[str]] = None,
) -> dict[str, Any]:
    """Emit minimal 5-piece drum-kit record containing ONLY separated 5-piece stems (never undifferentiated `drums`)."""
    allowed = _DRUM_KIT_STEM_KEYS if active_pieces is None else (_DRUM_KIT_STEM_KEYS & active_pieces)
    kept_stems = {k: v for k, v in (rec.get("stems") or {}).items() if k in allowed}
    kept_hf = {k: v for k, v in (rec.get("hf_cutoffs") or {}).items() if k in kept_stems}
    out: dict[str, Any] = {
        "song_id": str(rec["song_id"]),
        "corpus_id": str(rec["corpus_id"]),
        "audio_path": str(rec["audio_path"]),
        "mix_path": str(rec.get("mix_path") or rec["audio_path"]),
        "stems": kept_stems,
        "hf_cutoffs": kept_hf,
        "mono_stems": bool(rec.get("mono_stems", False)),
    }
    eff_split = split if split is not None else rec.get("split")
    if eff_split is not None:
        out["split"] = str(eff_split)
    if rec.get("midi_path"):
        out["midi_path"] = str(rec["midi_path"])
    elif rec.get("drum_onsets") is not None:
        out["drum_onsets"] = list(rec["drum_onsets"])
    if rec.get("duration") is not None:
        out["duration"] = rec["duration"]
    return out


def _project_beat_record(rec: Mapping[str, Any], *, split: Optional[str] = None) -> dict[str, Any]:
    """Emit minimal beat/downbeat record referencing `midi_path` for SPDMX (inline JAMS beats for GuitarSet)."""
    out: dict[str, Any] = {
        "song_id": str(rec["song_id"]),
        "corpus_id": str(rec["corpus_id"]),
        "audio_path": str(rec["audio_path"]),
    }
    eff_split = split if split is not None else rec.get("split")
    if eff_split is not None:
        out["split"] = str(eff_split)
    if rec.get("midi_path"):
        out["midi_path"] = str(rec["midi_path"])
    else:
        out["beats"] = list(rec.get("beats") or ())
        out["downbeats"] = list(rec.get("downbeats") or ())
    if rec.get("duration") is not None:
        out["duration"] = rec["duration"]
    return out


def _track_has_melodic_notes(
    st: Mapping[str, Any],
    rec: Mapping[str, Any],
    tracks_by_idx_cache: dict[str, dict[int, dict[str, Any]]],
) -> bool:
    if "has_notes" in st:
        return bool(st["has_notes"])
    tr_idx = int(st["track"])
    inline_notes = rec.get("notes")
    if isinstance(inline_notes, (list, tuple)) and inline_notes:
        return any(isinstance(n, Mapping) and int(n.get("track", -1)) == tr_idx for n in inline_notes)
    midi_p = rec.get("midi_path")
    if isinstance(midi_p, (str, Path)) and str(midi_p) and Path(midi_p).is_file():
        key = str(midi_p)
        if key not in tracks_by_idx_cache:
            _, tracks_by_idx_cache[key] = load_midi_annotations_cached(midi_p)
        mt = tracks_by_idx_cache[key].get(tr_idx)
        return bool(mt is not None and mt.get("notes"))
    return False


def _to_muscriptor_record(rec: Mapping[str, Any], *, split: Optional[str] = None) -> dict[str, Any]:
    """Project an AMT record: lazy `midi_path` + lightweight `stems:[{audio_path,instrument,track}]` for SPDMX; inline `notes` for GuitarSet/NSynth."""
    eff_split = split if split is not None else rec.get("split")
    midi_p = rec.get("midi_path")
    if midi_p:
        out: dict[str, Any] = {
            "song_id": str(rec["song_id"]),
            "corpus_id": str(rec["corpus_id"]),
            "audio_path": str(rec["audio_path"]),
            "midi_path": str(midi_p),
            "instrument": str(rec.get("instrument") or "mix"),
        }
        if eff_split is not None:
            out["split"] = str(eff_split)
        if rec.get("duration") is not None:
            out["duration"] = rec["duration"]
        stem_tracks = rec.get("stem_tracks")
        if isinstance(stem_tracks, list) and len(stem_tracks) >= 2:
            tracks_cache: dict[str, dict[int, dict[str, Any]]] = {}
            stem_entries: list[dict[str, Any]] = []
            for st in stem_tracks:
                if not isinstance(st, Mapping) or st.get("is_drum"):
                    continue
                if not _track_has_melodic_notes(st, rec, tracks_cache):
                    continue
                fam = str(st.get("family") or "mix").lower()
                stem_entries.append(
                    {
                        "audio_path": str(st["audio_path"]),
                        "instrument": fam if fam in MUSCRIPTOR_MELODIC_FAMILIES else "mix",
                        "track": int(st["track"]),
                    }
                )
            if len(stem_entries) >= 2:
                out["stems"] = stem_entries
        return out

    # Non-MIDI corpora (GuitarSet JAMS, NSynth single-note JSON) retain inline `notes`
    if str(rec.get("corpus_id") or "").lower() == "guitarset":
        out = {
            "song_id": str(rec["song_id"]),
            "corpus_id": str(rec["corpus_id"]),
            "audio_path": str(rec["audio_path"]),
            "instrument": str(rec.get("instrument") or "guitar"),
            "notes": list(rec.get("notes") or ()),
        }
        if eff_split is not None:
            out["split"] = str(eff_split)
        if rec.get("duration") is not None:
            out["duration"] = rec["duration"]
        return out

    out = dict(rec)
    if eff_split is not None:
        out["split"] = str(eff_split)
    return out


def _to_livesynth_records(
    rec: Mapping[str, Any],
    *,
    split: Optional[str] = None,
    soundfont_holdout: bool = False,
) -> list[dict[str, Any]]:
    """Project SPDMX into lightweight per-stem records with `midi_path` + `track`; preserve inline `notes` for NSynth."""
    eff_split = split if split is not None else rec.get("split")
    midi_p = rec.get("midi_path")
    if not midi_p:
        out = dict(rec)
        if eff_split is not None:
            out["split"] = str(eff_split)
        return [out]

    stem_tracks = rec.get("stem_tracks")
    records_out: list[dict[str, Any]] = []
    if isinstance(stem_tracks, list) and stem_tracks:
        tracks_cache: dict[str, dict[int, dict[str, Any]]] = {}
        any_sf = soundfont_holdout and any(
            isinstance(st, Mapping) and bool(st.get("soundfont_group")) for st in stem_tracks
        )
        for st in stem_tracks:
            if not isinstance(st, Mapping) or st.get("is_drum"):
                continue
            if not _track_has_melodic_notes(st, rec, tracks_cache):
                continue
            fam = str(st.get("family") or "mix").lower()
            inst_fam = fam if fam in MUSCRIPTOR_MELODIC_FAMILIES else "mix"
            group_fam = fam if fam in MUSCRIPTOR_MELODIC_FAMILIES else "other"
            midi_program = int(st.get("program", 0))
            corpus_key = str(rec["corpus_id"]).strip().lower()
            tr_idx = int(st["track"])
            sf_group = str(st.get("soundfont_group") or "").strip()
            rec_split = eff_split
            if any_sf:
                rec_split = assign_disjoint_split(
                    f"sf:{sf_group}" if sf_group else f"song:{rec['song_id']}"
                )
            entry: dict[str, Any] = {
                "song_id": f"{rec['song_id']}_t{tr_idx}" if any_sf else str(rec["song_id"]),
                "corpus_id": str(rec["corpus_id"]),
                "audio_path": str(st["audio_path"]),
                "midi_path": str(midi_p),
                "instrument": inst_fam,
                "instrument_str": f"{corpus_key}_{group_fam}_gm{midi_program:03d}",
                "midi_program": midi_program,
                "track": tr_idx,
            }
            if sf_group:
                entry["soundfont_group"] = sf_group
            if rec_split is not None:
                entry["split"] = str(rec_split)
            if rec.get("duration") is not None:
                entry["duration"] = rec["duration"]
            records_out.append(entry)
        return records_out

    if rec.get("has_notes") or rec.get("notes"):
        inst_fam = str(rec.get("instrument") or "mix").strip().lower()
        corpus_key = str(rec["corpus_id"]).strip().lower()
        entry = {
            "song_id": str(rec["song_id"]),
            "corpus_id": str(rec["corpus_id"]),
            "audio_path": str(rec["audio_path"]),
            "midi_path": str(midi_p),
            "instrument": inst_fam,
        }
        if inst_fam and inst_fam != "mix":
            entry["instrument_str"] = f"{corpus_key}_{inst_fam}"
        if eff_split is not None:
            entry["split"] = str(eff_split)
        if rec.get("duration") is not None:
            entry["duration"] = rec["duration"]
        records_out.append(entry)
    return records_out


def sync_directory_to_gcs(local_dir: Path, bucket: Any, gcs_prefix: str, *, workers: int = 32) -> int:
    """Upload staged shards & manifests concurrently to GCS (using https transport)."""
    pairs: list[tuple[Path, str]] = []
    prefix = gcs_prefix.strip("/")
    for p in sorted(local_dir.rglob("*")):
        if not p.is_file() or p.name.endswith(".part"):
            continue
        rel = p.relative_to(local_dir).as_posix()
        pairs.append((p, f"{prefix}/{rel}"))
    if not pairs or bucket is None:
        return 0

    def _up(lp: Path, bn: str) -> int:
        blob = bucket.blob(bn)
        if blob.exists() and blob.size == lp.stat().st_size:
            return 0
        blob.upload_from_filename(str(lp), timeout=600)
        return 1

    uploaded = 0
    with ThreadPoolExecutor(max_workers=min(workers, len(pairs))) as pool:
        futs = [pool.submit(_up, lp, bn) for lp, bn in pairs]
        for f in as_completed(futs):
            uploaded += f.result()
    return uploaded


def _has_lossless_audio(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    for ext in ("*.flac", "*.wav"):
        if next(directory.rglob(ext), None) is not None:
            return True
    return False


def _locate_libri_split_dir(root: Path, split: str, *, container_names: Sequence[str]) -> Optional[Path]:
    split_variants = (split, split.replace("-", "_"), split.replace("_", "-"))
    candidates: list[Path] = []
    for sv in dict.fromkeys(split_variants):
        candidates.append(root / sv)
        for cname in container_names:
            candidates.append(root / cname / sv)
    for cand in candidates:
        if cand.is_dir():
            return cand
    if root.is_dir() and root.name in split_variants:
        return root
    return None


def _index_libri_hierarchy(
    root: Path,
    *,
    corpus_id: str,
    container_names: Sequence[str],
    splits: Sequence[str],
    condition_tag: str,
    max_utts_per_speaker: int = 0,
) -> list[dict[str, Any]]:
    """Index structured `<root>/<split>/<speaker_id>/<chapter_id>/*.{flac,wav}` LibriVox hierarchies cleanly."""
    items: list[dict[str, Any]] = []
    spk_counts: dict[str, int] = {}
    cap = max(0, int(max_utts_per_speaker))
    for split in splits:
        split_dir = _locate_libri_split_dir(root, split, container_names=container_names)
        if split_dir is None:
            continue
        for spk_dir in sorted(split_dir.iterdir()):
            if not spk_dir.is_dir() or not spk_dir.name.isdigit():
                continue
            canon_spk = canonicalize_speaker_id(spk_dir.name, corpus_id=corpus_id)
            for chap_dir in sorted(spk_dir.iterdir()):
                if not chap_dir.is_dir():
                    continue
                for audio_p in sorted(chap_dir.iterdir()):
                    if not _is_lossless_audio_file(audio_p):
                        continue
                    if cap > 0 and spk_counts.get(canon_spk, 0) >= cap:
                        continue
                    spk_counts[canon_spk] = spk_counts.get(canon_spk, 0) + 1
                    items.append(
                        {
                            "id": f"{corpus_id}_{audio_p.stem}",
                            "audio_path": str(audio_p),
                            "speaker": canon_spk,
                            "lang": "en",
                            "role": "speech",
                            "domain": "speech",
                            "condition": condition_tag,
                            "corpus_id": corpus_id,
                            "license": "CC-BY-4.0",
                        }
                    )
    return items


def index_librispeech_directory(
    librispeech_root: Path,
    *,
    splits: Sequence[str] = LIBRISPEECH_DEFAULT_SPLITS,
    max_utts_per_speaker: int = 0,
) -> list[dict[str, Any]]:
    """Index commercial-clean CC-BY-4.0 LibriSpeech (OpenSLR-12) with unified `libri_<id>` speaker IDs."""
    return _index_libri_hierarchy(
        librispeech_root,
        corpus_id="librispeech",
        container_names=("LibriSpeech",),
        splits=splits,
        condition_tag="speech_en_librispeech",
        max_utts_per_speaker=max_utts_per_speaker,
    )


def stage_librispeech(
    dl_dir: Path,
    out_dir: Path,
    *,
    splits: Sequence[str] = LIBRISPEECH_DEFAULT_SPLITS,
    max_utts_per_speaker: int = 0,
    allow_loopback_http: bool = False,
) -> list[dict[str, Any]]:
    """Download, verify, safely extract, and index commercial-clean CC-BY-4.0 LibriSpeech (OpenSLR-12)."""
    urls = DATASET_URLS["librispeech"]
    ls_dir = out_dir / "librispeech"
    ls_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        if split not in urls:
            raise ValueError(f"Unknown LibriSpeech split '{split}'; expected subset of {sorted(urls.keys())}")
        split_dir = _locate_libri_split_dir(ls_dir, split, container_names=("LibriSpeech",))
        if split_dir is None or not _has_lossless_audio(split_dir):
            archive_path = dl_dir / f"librispeech-{split}.tar.gz"
            download_resumable(str(urls[split]), archive_path, allow_loopback_http=allow_loopback_http)
            _verify_and_extract_targz(archive_path, ls_dir)
    return index_librispeech_directory(ls_dir, splits=splits, max_utts_per_speaker=max_utts_per_speaker)


def index_libritts_r_directory(
    libritts_r_root: Path,
    *,
    splits: Sequence[str] = LIBRITTS_R_DEFAULT_SPLITS,
    max_utts_per_speaker: int = 0,
) -> list[dict[str, Any]]:
    """Index commercial-clean CC-BY-4.0 LibriTTS-R (OpenSLR-141, 24 kHz restored) with unified `libri_<id>` speaker IDs."""
    return _index_libri_hierarchy(
        libritts_r_root,
        corpus_id="libritts_r",
        container_names=("LibriTTS_R", "LibriTTS-R"),
        splits=splits,
        condition_tag="speech_en_libritts_r",
        max_utts_per_speaker=max_utts_per_speaker,
    )


def stage_libritts_r(
    dl_dir: Path,
    out_dir: Path,
    *,
    splits: Sequence[str] = LIBRITTS_R_DEFAULT_SPLITS,
    max_utts_per_speaker: int = 0,
    allow_loopback_http: bool = False,
) -> list[dict[str, Any]]:
    """Download, verify, safely extract, and index commercial-clean CC-BY-4.0 LibriTTS-R (OpenSLR-141)."""
    urls = DATASET_URLS["libritts_r"]
    lr_dir = out_dir / "libritts_r"
    lr_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        if split not in urls:
            raise ValueError(f"Unknown LibriTTS-R split '{split}'; expected subset of {sorted(urls.keys())}")
        split_dir = _locate_libri_split_dir(lr_dir, split, container_names=("LibriTTS_R", "LibriTTS-R"))
        if split_dir is None or not _has_lossless_audio(split_dir):
            archive_path = dl_dir / f"libritts_r-{split}.tar.gz"
            download_resumable(str(urls[split]), archive_path, allow_loopback_http=allow_loopback_http)
            _verify_and_extract_targz(archive_path, lr_dir)
    return index_libritts_r_directory(lr_dir, splits=splits, max_utts_per_speaker=max_utts_per_speaker)


def _safe_tar_member_target(raw_name: str, dest_root: Path, archive_label: str) -> Path:
    cleaned = raw_name.replace("\\", "/")
    parts = Path(cleaned).parts
    if not cleaned or cleaned.startswith("/") or ".." in parts or (parts and ":" in parts[0]):
        raise RuntimeError(f"Unsafe archive member path '{raw_name}' in {archive_label}")
    target_path = (dest_root / cleaned).resolve()
    if target_path != dest_root and not target_path.is_relative_to(dest_root):
        raise RuntimeError(f"Archive member escapes destination '{raw_name}' in {archive_label}")
    return target_path


def _extract_mls_tar_stream(
    tf: tarfile.TarFile,
    dest_dir: Path,
    *,
    archive_label: str,
    max_utts_per_speaker: int = 60,
) -> int:
    """Safely extract MLS `.tar.gz` stream with strict Tar-Slip containment and per-speaker utterance cap."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    cap = max(0, int(max_utts_per_speaker))
    spk_counts: dict[str, int] = {}
    extracted = 0
    for member in tf:
        raw_name = member.name.replace("\\", "/")
        target_path = _safe_tar_member_target(raw_name, dest_root, archive_label)
        if member.issym() or member.islnk():
            raise RuntimeError(f"Unsafe archive symlink/hardlink '{member.name}' in {archive_label}")
        if member.isdir():
            continue
        if not member.isfile():
            continue
        parts = Path(raw_name).parts
        fname = parts[-1] if parts else ""
        low_ext = Path(fname).suffix.lower()
        is_meta = fname in ("metainfo.txt", "LICENSE", "README")
        is_audio = low_ext in LOSSLESS_EXTS and "audio" in parts
        if not (is_meta or is_audio):
            continue
        if is_audio and cap > 0:
            audio_idx = parts.index("audio")
            if audio_idx + 1 >= len(parts) or not parts[audio_idx + 1].isdigit():
                continue
            spk_key = canonicalize_speaker_id(parts[audio_idx + 1], corpus_id="mls")
            if spk_counts.get(spk_key, 0) >= cap:
                continue
            spk_counts[spk_key] = spk_counts.get(spk_key, 0) + 1
        target_path.parent.mkdir(parents=True, exist_ok=True)
        src = tf.extractfile(member)
        if src is None:
            continue
        with src, target_path.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        extracted += 1
    if extracted == 0:
        raise RuntimeError(f"MLS archive integrity check failed for {archive_label}: extracted 0 files")
    return extracted


def _extract_mls_from_local_archive(archive_path: Path, dest_dir: Path, *, max_utts_per_speaker: int = 60) -> int:
    if not archive_path.is_file() or archive_path.stat().st_size <= 0:
        raise FileNotFoundError(f"MLS archive missing or empty: {archive_path}")
    with tarfile.open(str(archive_path), "r:gz") as tf:
        return _extract_mls_tar_stream(
            tf,
            dest_dir,
            archive_label=archive_path.name,
            max_utts_per_speaker=max_utts_per_speaker,
        )


def _stream_extract_mls_https(
    url: str,
    dest_dir: Path,
    *,
    max_utts_per_speaker: int = 60,
    allow_loopback_http: bool = False,
) -> int:
    """Stream-extract capped per-speaker FLACs from MLS HTTPS tarball without exhausting 2.6 TB local disk."""
    assert_not_blocked(url, context="download_url")
    safe_url = validate_download_url(url, allow_loopback_http=allow_loopback_http)
    is_https = urllib.parse.urlsplit(safe_url).scheme.lower() == "https"
    cmd = ["curl", "-fsSL", "-A", "rawchunks-cleanroom-stager/1.0", "--retry", "5", "--retry-delay", "3"]
    if is_https:
        cmd.extend(["--proto", "=https", "--proto-redir", "=https"])
    cmd.append(safe_url)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|gz") as tf:
            extracted = _extract_mls_tar_stream(
                tf,
                dest_dir,
                archive_label=safe_url,
                max_utts_per_speaker=max_utts_per_speaker,
            )
    except Exception:
        proc.kill()
        proc.wait()
        raise
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"HTTPS stream download failed (exit {rc}) for {safe_url}")
    return extracted


def _locate_mls_language_dir(mls_root: Path, language: str) -> Optional[Path]:
    for cand in (mls_root / f"mls_{language}", mls_root / language):
        if cand.is_dir():
            return cand
    if mls_root.is_dir() and mls_root.name in (f"mls_{language}", language):
        return mls_root
    return None


def index_mls_directory(
    mls_root: Path,
    *,
    languages: Sequence[str] = MLS_DEFAULT_LANGUAGES,
    partitions: Sequence[str] = ("train", "dev", "test"),
    max_utts_per_speaker: int = 60,
) -> list[dict[str, Any]]:
    """Index commercial-clean CC-BY-4.0 MLS (`mls_<lang>/<part>/audio/<spk>/<book>/*.flac`) with unified `libri_<id>` IDs."""
    items: list[dict[str, Any]] = []
    cap = max(0, int(max_utts_per_speaker))
    for raw_lang in languages:
        lang_name = str(raw_lang).strip().lower()
        lang_code = MLS_LANG_CODES.get(lang_name)
        if lang_code is None:
            raise ValueError(f"Unsupported MLS language '{raw_lang}'; expected subset of {sorted(MLS_LANG_CODES.keys())}")
        lang_dir = _locate_mls_language_dir(mls_root, lang_name)
        if lang_dir is None:
            continue
        spk_counts: dict[str, int] = {}
        for part in partitions:
            audio_root = lang_dir / part / "audio"
            if not audio_root.is_dir():
                continue
            for spk_dir in sorted(audio_root.iterdir()):
                if not spk_dir.is_dir() or not spk_dir.name.isdigit():
                    continue
                canon_spk = canonicalize_speaker_id(spk_dir.name, corpus_id="mls")
                for book_dir in sorted(spk_dir.iterdir()):
                    if not book_dir.is_dir():
                        continue
                    for audio_p in sorted(book_dir.iterdir()):
                        if not _is_lossless_audio_file(audio_p):
                            continue
                        if cap > 0 and spk_counts.get(canon_spk, 0) >= cap:
                            continue
                        spk_counts[canon_spk] = spk_counts.get(canon_spk, 0) + 1
                        items.append(
                            {
                                "id": f"mls_{lang_code}_{audio_p.stem}",
                                "audio_path": str(audio_p),
                                "speaker": canon_spk,
                                "lang": lang_code,
                                "role": "speech",
                                "domain": "speech",
                                "condition": f"speech_{lang_code}_mls",
                                "corpus_id": "mls",
                                "license": "CC-BY-4.0",
                            }
                        )
    return items


def stage_mls(
    dl_dir: Path,
    out_dir: Path,
    *,
    languages: Sequence[str] = MLS_DEFAULT_LANGUAGES,
    max_utts_per_speaker: int = 60,
    allow_loopback_http: bool = False,
) -> list[dict[str, Any]]:
    """Download/stream-extract and index commercial-clean CC-BY-4.0 MLS languages with Tar-Slip & HTTPS pinning."""
    urls = DATASET_URLS["mls"]
    mls_dir = out_dir / "mls"
    mls_dir.mkdir(parents=True, exist_ok=True)
    for raw_lang in languages:
        lang_name = str(raw_lang).strip().lower()
        if lang_name not in urls:
            raise ValueError(f"Unknown MLS language '{raw_lang}'; expected subset of {sorted(urls.keys())}")
        lang_dir = _locate_mls_language_dir(mls_dir, lang_name)
        if lang_dir is None or not _has_lossless_audio(lang_dir):
            local_arch = dl_dir / f"mls_{lang_name}.tar.gz"
            if local_arch.is_file() and local_arch.stat().st_size > 0:
                _extract_mls_from_local_archive(local_arch, mls_dir, max_utts_per_speaker=max_utts_per_speaker)
            elif int(max_utts_per_speaker) > 0:
                _stream_extract_mls_https(
                    str(urls[lang_name]),
                    mls_dir,
                    max_utts_per_speaker=max_utts_per_speaker,
                    allow_loopback_http=allow_loopback_http,
                )
            else:
                download_resumable(str(urls[lang_name]), local_arch, allow_loopback_http=allow_loopback_http)
                _verify_and_extract_targz(local_arch, mls_dir)
    return index_mls_directory(mls_dir, languages=languages, max_utts_per_speaker=max_utts_per_speaker)


def build_target_manifests(
    *,
    stage_root: Path,
    hsvc_prepared_root: Optional[Path] = None,
    spdmx_root: Optional[Path] = None,
    nsynth_root: Optional[Path] = None,
    librispeech_root: Optional[Path] = None,
    libritts_r_root: Optional[Path] = None,
    mls_root: Optional[Path] = None,
    mls_languages: Sequence[str] = MLS_DEFAULT_LANGUAGES,
    mls_max_utts_per_speaker: int = 60,
    download_speaker_corpora: bool = True,
    targets: Sequence[str] = ("speaker", "skey", "beat", "6stem", "drum_kit", "dereverb", "debleed", "muscriptor", "livesynth"),
    require_spdmx: bool = True,
) -> dict[str, Path]:
    """Assemble, validate, and write Gate 4 commercial-clean manifests for requested targets."""
    dl_dir = stage_root / "downloads"
    raw_dir = stage_root / "extracted"
    out_manifests: dict[str, Path] = {}

    needs_rirs = any(t in targets for t in ("speaker", "skey", "beat", "6stem", "dereverb", "debleed", "muscriptor"))
    rir_assets = stage_parirset_and_openslr28(dl_dir, raw_dir) if needs_rirs else {"rirs": [], "noises": []}
    train_rirs, val_rirs = _split_aux_pool_disjoint(rir_assets["rirs"], val_frac=0.1, salt="stage:rirs")
    train_noises, val_noises = _split_aux_pool_disjoint(rir_assets["noises"], val_frac=0.1, salt="stage:noises")
    guitar_items = stage_guitarset(dl_dir, raw_dir) if any(t in targets for t in ("6stem", "beat", "skey", "muscriptor")) else []

    needs_spdmx = any(t in targets for t in ("6stem", "drum_kit", "beat", "skey", "muscriptor", "livesynth"))
    if spdmx_root is not None and spdmx_root.is_dir():
        spdmx_items = index_spdmx_directory(spdmx_root)
    elif needs_spdmx:
        extracted_spdmx = raw_dir / "spdmx"
        if _locate_spdmx_table(extracted_spdmx, "stems.csv") is not None:
            spdmx_items = index_spdmx_directory(extracted_spdmx)
        elif require_spdmx:
            # Fail closed when SPDMX download is required and MDC_API_KEY is absent (NEVER silently drop SPDMX!)
            fetched_spdmx = download_spdmx_from_mdc(dl_dir, raw_dir)
            spdmx_items = index_spdmx_directory(fetched_spdmx)
        else:
            spdmx_items = []
    else:
        spdmx_items = []

    needs_nsynth = any(t in targets for t in ("muscriptor", "livesynth"))
    if needs_nsynth:
        if nsynth_root is not None and nsynth_root.is_dir():
            nsynth_items = index_nsynth_directory(nsynth_root)
        else:
            nsynth_items = stage_nsynth(dl_dir, raw_dir)
    else:
        nsynth_items = []

    hsvc_singing_cids: list[str] = []
    hsvc_singing: list[dict[str, Any]] = []
    hsvc_speech_cids: list[str] = []
    hsvc_speech: list[dict[str, Any]] = []
    if hsvc_prepared_root is not None and hsvc_prepared_root.is_dir():
        hsvc_singing_cids, hsvc_singing = index_staged_hsvc_prepared(hsvc_prepared_root, role_filter="singing")
        hsvc_speech_cids, hsvc_speech = index_staged_hsvc_prepared(hsvc_prepared_root, role_filter="speech")

    librispeech_items: list[dict[str, Any]] = []
    libritts_r_items: list[dict[str, Any]] = []
    mls_items: list[dict[str, Any]] = []
    if "speaker" in targets:
        if librispeech_root is not None and librispeech_root.is_dir():
            librispeech_items = index_librispeech_directory(librispeech_root)
        elif _has_lossless_audio(raw_dir / "librispeech"):
            librispeech_items = index_librispeech_directory(raw_dir / "librispeech")
        elif download_speaker_corpora:
            librispeech_items = stage_librispeech(dl_dir, raw_dir)

        if libritts_r_root is not None and libritts_r_root.is_dir():
            libritts_r_items = index_libritts_r_directory(libritts_r_root)
        elif _has_lossless_audio(raw_dir / "libritts_r"):
            libritts_r_items = index_libritts_r_directory(raw_dir / "libritts_r")
        elif download_speaker_corpora:
            libritts_r_items = stage_libritts_r(dl_dir, raw_dir)

        if mls_root is not None and mls_root.is_dir():
            mls_items = index_mls_directory(
                mls_root,
                languages=mls_languages,
                max_utts_per_speaker=mls_max_utts_per_speaker,
            )
        elif _has_lossless_audio(raw_dir / "mls"):
            mls_items = index_mls_directory(
                raw_dir / "mls",
                languages=mls_languages,
                max_utts_per_speaker=mls_max_utts_per_speaker,
            )
        elif download_speaker_corpora:
            mls_items = stage_mls(
                dl_dir,
                raw_dir,
                languages=mls_languages,
                max_utts_per_speaker=mls_max_utts_per_speaker,
            )

    for target in targets:
        target_dir = stage_root / "manifests" / target
        target_dir.mkdir(parents=True, exist_ok=True)
        train_list: list[dict[str, Any]] = []
        cal_list: list[dict[str, Any]] = []
        val_list: list[dict[str, Any]] = []
        test_list: list[dict[str, Any]] = []
        cids: list[str] = []
        extra_fields: dict[str, Any] = {}

        if target == "speaker":
            speaker_singing = [
                it for it in hsvc_singing if str(it.get("corpus_id") or "").lower() in SPEAKER_SINGING_CORPORA
            ]
            speaker_pool = [
                *hsvc_speech,
                *speaker_singing,
                *librispeech_items,
                *libritts_r_items,
                *mls_items,
            ]
            train_list, val_list, test_list = partition_speaker_splits(speaker_pool)
            present_cids = list(
                dict.fromkeys(
                    str(it["corpus_id"])
                    for it in (*train_list, *val_list, *test_list)
                    if it.get("corpus_id")
                )
            )
            cids = list(dict.fromkeys([*present_cids, "parirset", "openslr28"]))
            extra_fields = {
                "rirs": train_rirs,
                "val_rirs": val_rirs,
                "noises": train_noises,
                "val_noises": val_noises,
            }
        elif target in ("skey", "beat"):
            pool = [*spdmx_items, *guitar_items]
            extra_fields = {"rirs": train_rirs, "val_rirs": val_rirs}
            for it in pool:
                if target == "skey":
                    if it.get("key_index") is None:
                        continue
                    b = assign_disjoint_split(it["song_id"])
                    rec = _project_skey_record(it, split=b)
                else:
                    if not (it.get("has_beats") or it.get("beats")):
                        continue
                    b = assign_disjoint_split(it["song_id"])
                    rec = _project_beat_record(it, split=b)
                (train_list if b == "train" else val_list if b == "val" else test_list).append(rec)
            cids = list(
                dict.fromkeys(
                    [it["corpus_id"] for it in (*train_list, *val_list, *test_list)]
                    + (["parirset"] if rir_assets["rirs"] else [])
                )
            )
        elif target == "muscriptor":
            extra_fields = {"rirs": train_rirs, "val_rirs": val_rirs}
            for it in (*spdmx_items, *guitar_items):
                if not (it.get("has_notes") or it.get("notes")):
                    continue
                b = assign_disjoint_split(it["song_id"])
                rec = _to_muscriptor_record(it, split=b)
                (train_list if b == "train" else val_list if b == "val" else test_list).append(rec)
            for it in nsynth_items:
                pitch = int(it.get("pitch", -1))
                if not (21 <= pitch <= 108):
                    continue
                b = NSYNTH_SPLIT_MAP.get(str(it.get("split") or "").lower()) or assign_disjoint_split(
                    f"nsynth:{it.get('instrument_str', it['song_id'])}"
                )
                (train_list if b == "train" else val_list if b == "val" else test_list).append({**it, "split": b})
            cids = list(
                dict.fromkeys(
                    [it["corpus_id"] for it in (*train_list, *val_list, *test_list)]
                    + (["parirset"] if rir_assets["rirs"] else [])
                )
            )
        elif target == "6stem":
            pool = [*spdmx_items, *guitar_items]
            # Speaker-disjoint vocal pool split between train & val (zero singer leakage!)
            train_vocals: list[str] = []
            val_vocals: list[str] = []
            for v in hsvc_singing:
                vb = assign_disjoint_split(f"spk:{v.get('speaker') or v['id']}", val_frac=0.1, test_frac=0.0)
                (val_vocals if vb == "val" else train_vocals).append(str(v["audio_path"]))
            if not train_vocals and val_vocals:
                train_vocals = val_vocals
                val_vocals = []
            extra_fields = {
                "vocal_pool": train_vocals,
                "val_vocal_pool": val_vocals,
                "rirs": train_rirs,
                "val_rirs": val_rirs,
            }
            for it in pool:
                b = assign_disjoint_split(it["song_id"])
                (train_list if b == "train" else val_list if b == "val" else test_list).append(
                    _project_6stem_record(it, split=b)
                )
            cids = list(
                dict.fromkeys(
                    [it["corpus_id"] for it in (*train_list, *val_list, *test_list)]
                    + hsvc_singing_cids
                    + (["parirset"] if rir_assets["rirs"] else [])
                )
            )
        elif target == "drum_kit":
            for it in spdmx_items:
                stems_map = it.get("stems") or {}
                active_pieces = frozenset(
                    k for k in _DRUM_KIT_STEM_KEYS if k in stems_map and _stem_audio_has_energy(stems_map[k])
                )
                if len(active_pieces) < 2:
                    continue
                b = assign_disjoint_split(it["song_id"])
                (train_list if b == "train" else val_list if b == "val" else test_list).append(
                    _project_drum_kit_record(it, split=b, active_pieces=active_pieces)
                )
            cids = list(dict.fromkeys(it["corpus_id"] for it in (*train_list, *val_list, *test_list)))
            if not train_list:
                print(
                    "[stage] Skipping 'drum_kit' manifest: 0 songs provide >=2 non-silent separated 5-piece drum stems "
                    "(combined 'drums' tracks are excluded).",
                    flush=True,
                )
        elif target in ("dereverb", "debleed"):
            dry_pool = [*hsvc_singing, *hsvc_speech]
            cids = list(dict.fromkeys([*hsvc_singing_cids, *hsvc_speech_cids, "parirset", "openslr28"]))
            extra_fields = {
                "rirs": train_rirs,
                "val_rirs": val_rirs,
                "noises": train_noises,
                "val_noises": val_noises,
            }
            for it in dry_pool:
                # Strict speaker/song-level holdout (never utterance-level split!)
                group_key = str(it.get("speaker") or it.get("song_id") or it["id"]).strip()
                b = assign_disjoint_split(f"spk:{group_key}", val_frac=0.05, test_frac=0.05)
                (train_list if b == "train" else val_list if b == "val" else test_list).append(it)
        elif target == "livesynth":
            for it in spdmx_items:
                if not (it.get("has_notes") or it.get("notes")):
                    continue
                b = assign_disjoint_split(it["song_id"])
                proj_recs = _to_livesynth_records(it, split=b, soundfont_holdout=True)
                for pr in proj_recs:
                    pb = str(pr.get("split") or b)
                    (train_list if pb == "train" else val_list if pb == "val" else test_list).append(pr)
            for it in nsynth_items:
                b = NSYNTH_SPLIT_MAP.get(str(it.get("split") or "").lower()) or assign_disjoint_split(
                    f"nsynth:{it.get('instrument_str', it['song_id'])}"
                )
                (train_list if b == "train" else val_list if b == "val" else test_list).append({**it, "split": b})
            cids = list(dict.fromkeys(it["corpus_id"] for it in (*train_list, *val_list, *test_list)))

        if not cids or not train_list:
            continue
        out_path = target_dir / "manifest.json"
        build_clean_manifest(
            target=target,
            corpus_ids=cids,
            train_items=train_list,
            val_items=val_list,
            test_items=test_list,
            calibration_items=cal_list,
            extra_fields=extra_fields,
            out_path=out_path,
        )
        print(
            f"[stage] Target '{target}': train={len(train_list)} cal={len(cal_list)} val={len(val_list)} test={len(test_list)} corpora={cids}",
            flush=True,
        )
        out_manifests[target] = out_path
    return out_manifests


TARGET_PREPARED_GCS_PREFIX: dict[str, str] = {
    "speaker": "cleanroom/speaker/prepared",
    "beat": "cleanroom/beat-this-live/prepared",
    "skey": "cleanroom/skey/prepared",
    "6stem": "cleanroom/msst/6stem/prepared",
    "drum_kit": "cleanroom/msst/drum_kit/prepared",
    "dereverb": "cleanroom/msst/dereverb/prepared",
    "debleed": "cleanroom/msst/debleed/prepared",
    "muscriptor": "cleanroom/muscriptor/prepared",
    "livesynth": "cleanroom/livesynth/prepared",
}


SPDMX_ARCHIVE_NAMES: tuple[str, ...] = tuple(str(p["filename"]) for p in DATASET_URLS["spdmx"]["parts"])
NSYNTH_ARCHIVE_NAMES: tuple[str, ...] = (
    "nsynth-train.jsonwav.tar.gz",
    "nsynth-valid.jsonwav.tar.gz",
    "nsynth-test.jsonwav.tar.gz",
)
LIBRISPEECH_ARCHIVE_NAMES: tuple[str, ...] = tuple(f"librispeech-{s}.tar.gz" for s in LIBRISPEECH_DEFAULT_SPLITS)
LIBRITTS_R_ARCHIVE_NAMES: tuple[str, ...] = tuple(f"libritts_r-{s}.tar.gz" for s in LIBRITTS_R_DEFAULT_SPLITS)


def _upload_large_blob_if_needed(bucket: Any, blob_name: str, local_path: Path, *, timeout: int = 3600) -> int:
    blob = bucket.blob(blob_name)
    if blob.exists() and blob.size == local_path.stat().st_size:
        return 0
    if hasattr(blob, "chunk_size"):
        blob.chunk_size = 16 * 1024 * 1024
    blob.upload_from_filename(str(local_path), timeout=timeout)
    return 1


def upload_staged_artifacts_to_gcs(
    *,
    stage_root: Path,
    bucket: Any,
    gcs_prefix: str,
    manifests: Mapping[str, Path],
    spdmx_root: Optional[Path] = None,
) -> int:
    """Upload manifests, extracted RIRs/GuitarSet/MLS, and NSynth/SPDMX/Libri archives to GCS with zero silent skips."""
    prefix = gcs_prefix.strip("/")
    n_up = sync_directory_to_gcs(stage_root / "manifests", bucket, f"{prefix}/manifests")
    for sub in ("parirset", "guitarset", "mls"):
        sub_dir = stage_root / "extracted" / sub
        if sub_dir.is_dir():
            n_up += sync_directory_to_gcs(sub_dir, bucket, f"{prefix}/extracted/{sub}")

    dl_dir = stage_root / "downloads"
    for archive_name in (
        "rirs_noises.zip",
        *NSYNTH_ARCHIVE_NAMES,
        *SPDMX_ARCHIVE_NAMES,
        *LIBRISPEECH_ARCHIVE_NAMES,
        *LIBRITTS_R_ARCHIVE_NAMES,
    ):
        arch = dl_dir / archive_name
        if arch.is_file():
            n_up += _upload_large_blob_if_needed(bucket, f"{prefix}/downloads/{archive_name}", arch, timeout=3600)

    # Guarantee SPDMX audio is never silently omitted from GCS when manifests reference SPDMX
    manifests_use_spdmx = False
    for mpath in manifests.values():
        if mpath.is_file():
            doc = json.loads(mpath.read_text(encoding="utf-8"))
            if any(str(p.get("corpus_id") or "").lower() == "spdmx" for p in (doc.get("provenance") or ())):
                manifests_use_spdmx = True
                break
    if manifests_use_spdmx:
        all_spdmx_archives_in_gcs = all(
            bucket.blob(f"{prefix}/downloads/{name}").exists() for name in SPDMX_ARCHIVE_NAMES
        )
        if not all_spdmx_archives_in_gcs:
            eff_spdmx = spdmx_root if (spdmx_root is not None and spdmx_root.is_dir()) else (stage_root / "extracted" / "spdmx")
            if eff_spdmx.is_dir():
                n_up += sync_directory_to_gcs(eff_spdmx, bucket, f"{prefix}/extracted/spdmx")
            else:
                raise RuntimeError(
                    "Built SPDMX target manifests but neither SPDMX archives nor extracted SPDMX files exist for GCS upload."
                )

    for target, mpath in manifests.items():
        prep_prefix = TARGET_PREPARED_GCS_PREFIX.get(target)
        if not prep_prefix:
            raise RuntimeError(f"Unknown target '{target}' has no configured prepared GCS prefix")
        if not mpath.is_file():
            raise FileNotFoundError(f"Built manifest missing before upload: {mpath}")
        bucket.blob(f"{prep_prefix}/manifest.json").upload_from_filename(str(mpath), timeout=300)
        n_up += 1
    return n_up


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 4 Clean-Room Corpus Stager & Manifest Builder.")
    parser.add_argument("--stage-root", type=Path, default=Path(os.environ.get("NVME_SCRATCH_DIR", "/mnt/nvme")) / "cleanroom")
    parser.add_argument("--hsvc-prepared", type=Path, default=Path("/mnt/gcs/hsvc-clean/prepared"))
    parser.add_argument("--spdmx-root", type=Path, default=None)
    parser.add_argument("--nsynth-root", type=Path, default=None)
    parser.add_argument("--librispeech-root", type=Path, default=None)
    parser.add_argument("--libritts-r-root", type=Path, default=None)
    parser.add_argument("--mls-root", type=Path, default=None)
    parser.add_argument("--mls-languages", type=str, default="english")
    parser.add_argument("--mls-max-utts-per-speaker", type=int, default=60)
    parser.add_argument("--no-download-speaker-corpora", action="store_true")
    parser.add_argument("--bucket", type=str, default=resolve_gcs_bucket())
    parser.add_argument("--gcs-prefix", type=str, default="cleanroom/datasets")
    parser.add_argument("--targets", type=str, default="speaker,skey,beat,6stem,drum_kit,dereverb,debleed,muscriptor,livesynth")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    mls_langs = tuple(x.strip() for x in args.mls_languages.split(",") if x.strip()) or MLS_DEFAULT_LANGUAGES
    manifests = build_target_manifests(
        stage_root=args.stage_root,
        hsvc_prepared_root=args.hsvc_prepared if args.hsvc_prepared.is_dir() else None,
        spdmx_root=args.spdmx_root,
        nsynth_root=args.nsynth_root,
        librispeech_root=args.librispeech_root,
        libritts_r_root=args.libritts_r_root,
        mls_root=args.mls_root,
        mls_languages=mls_langs,
        mls_max_utts_per_speaker=args.mls_max_utts_per_speaker,
        download_speaker_corpora=not args.no_download_speaker_corpora,
        targets=targets,
    )
    print(f"[stage] Built {len(manifests)} verified Gate 4 manifests: {sorted(manifests.keys())}", flush=True)
    if args.upload and args.bucket:
        from google.cloud import storage

        bucket = storage.Client().bucket(args.bucket)
        n_up = upload_staged_artifacts_to_gcs(
            stage_root=args.stage_root,
            bucket=bucket,
            gcs_prefix=args.gcs_prefix,
            manifests=manifests,
            spdmx_root=args.spdmx_root,
        )
        print(f"[stage] Synced {n_up} manifest/dataset artifacts -> gs://{args.bucket}/{args.gcs_prefix}", flush=True)


if __name__ == "__main__":
    main()
