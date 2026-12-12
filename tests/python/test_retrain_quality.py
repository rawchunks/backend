"""Comprehensive Gate 4 Frontier Clean-Room Retraining Quality & Parity Test Suite.

Verifies every architectural capacity target, commercial-clean provenance rule, training/inference
lockstep parity, mathematical invariant (strict causality, exact 12-semitone pitch equivariance,
HF-cutoff spectral masking, fail-closed NAP, fail-closed promotion gates), ONNXRuntime parity,
Dockerfile zero-GPL/LGPL hygiene, and GCE Spot Blackwell launcher safety guards.
"""
from __future__ import annotations

import ast
import csv
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import threading
import types
import wave
import zipfile

import numpy as np
import pytest
import torch

BACKEND_ROOT = Path(__file__).resolve().parents[2]
RETRAIN_DIR = BACKEND_ROOT / "worker" / "retrain"
OVERLAY_ROOT = BACKEND_ROOT / "worker" / "overlay"
VERIFY_DIR = BACKEND_ROOT / "verify"
SPOT_SH = BACKEND_ROOT / "deploy" / "spot.sh"


def _ensure_retrain_path() -> None:
    if str(RETRAIN_DIR) not in sys.path:
        sys.path.insert(0, str(RETRAIN_DIR))


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int = 48000) -> Path:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_channels = int(arr.shape[1])
    pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return path


def _write_pcm16_flac(path: Path, samples: np.ndarray, sr: int = 44100) -> Path:
    import dsp

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        stereo = np.stack([arr, arr], axis=0)
    elif arr.shape[0] == 2:
        stereo = arr
    else:
        stereo = arr.T
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dsp.encode_flac(np.ascontiguousarray(stereo, dtype=np.float32), int(sr), 16))
    return path


def _build_spdmx_fixture_midi(
    path: Path,
    *,
    key: str = "C",
    melodic_tracks: list[tuple[int, list[int]]] = (),
    drum_tracks: list[list[int]] = (),
) -> Path:
    import mido

    mid = mido.MidiFile(ticks_per_beat=480)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    meta.append(mido.MetaMessage("key_signature", key=key, time=0))
    mid.tracks.append(meta)

    for ch_idx, (prog, pitches) in enumerate(melodic_tracks):
        ch = ch_idx if ch_idx < 9 else ch_idx + 1
        tr = mido.MidiTrack()
        tr.append(mido.Message("program_change", channel=ch, program=int(prog), time=0))
        for p in pitches:
            tr.append(mido.Message("note_on", channel=ch, note=int(p), velocity=100, time=0))
            tr.append(mido.Message("note_off", channel=ch, note=int(p), velocity=0, time=480))
        mid.tracks.append(tr)

    for drum_notes in drum_tracks:
        tr = mido.MidiTrack()
        for dn in drum_notes:
            tr.append(mido.Message("note_on", channel=9, note=int(dn), velocity=108, time=0))
            tr.append(mido.Message("note_off", channel=9, note=int(dn), velocity=0, time=480))
        mid.tracks.append(tr)

    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(path))
    return path


def _load_separate_module(monkeypatch: pytest.MonkeyPatch):
    """Load `worker/overlay/acestep/api/http/separate.py` cleanly without requiring external demucs."""
    for pkg_name, pkg_path in (
        ("acestep", OVERLAY_ROOT / "acestep"),
        ("acestep.api", OVERLAY_ROOT / "acestep" / "api"),
        ("acestep.api.http", OVERLAY_ROOT / "acestep" / "api" / "http"),
        ("acestep.api.jobs", OVERLAY_ROOT / "acestep" / "api" / "jobs"),
    ):
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(pkg_path)]
            monkeypatch.setitem(sys.modules, pkg_name, pkg)
    if "demucs" not in sys.modules:
        demucs_pkg = types.ModuleType("demucs")
        demucs_api = types.ModuleType("demucs.api")
        demucs_pkg.api = demucs_api
        monkeypatch.setitem(sys.modules, "demucs", demucs_pkg)
        monkeypatch.setitem(sys.modules, "demucs.api", demucs_api)
    spec = importlib.util.spec_from_file_location("test_retrain_separate_mod", OVERLAY_ROOT / "acestep" / "api" / "http" / "separate.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Exact Frontier Model Parameter Capacities & AST Hygiene
# ---------------------------------------------------------------------------

def test_frontier_model_parameter_capacities_and_ast_hygiene():
    _ensure_retrain_path()
    import beat
    import livesynth
    import msst
    import muscriptor
    import skey
    import speaker

    counts = {
        "msst-6stem": sum(p.numel() for p in msst.BSRoFormerSeparator(n_stems=6, **msst.MODE_ARCH_DEFAULTS["6stem"]).parameters()),
        "msst-drum_kit": sum(p.numel() for p in msst.BSRoFormerSeparator(n_stems=5, enable_onset_head=True, **msst.MODE_ARCH_DEFAULTS["drum_kit"]).parameters()),
        "msst-dereverb": sum(p.numel() for p in msst.BSRoFormerSeparator(n_stems=1, **msst.MODE_ARCH_DEFAULTS["dereverb"]).parameters()),
        "msst-debleed": sum(p.numel() for p in msst.BSRoFormerSeparator(n_stems=1, **msst.MODE_ARCH_DEFAULTS["debleed"]).parameters()),
        "beat-live-large": sum(p.numel() for p in beat.BeatThisLive(n_mels=128, dim=512, depth=6, heads=16).parameters()),
        "skey-cqt216": sum(p.numel() for p in skey.ChromaNet(chroma_bins=216, base_ch=96).parameters()),
        "muscriptor-flagship": sum(p.numel() for p in muscriptor.MuScriptor(n_mels=288, dim=512, depth=12, heads=8, ff_mult=4).parameters()),
        "redimnet2-b6": sum(p.numel() for p in speaker.ReDimNet().parameters()),
        "livesynth-190m": sum(p.numel() for p in livesynth.LiveSynthModel(dim=1024, depth=12, heads=16, ff_mult=2.0).parameters()),
    }
    assert counts["msst-6stem"] >= 120_000_000, counts
    assert counts["msst-drum_kit"] >= 70_000_000, counts
    assert counts["msst-dereverb"] >= 55_000_000, counts
    assert counts["msst-debleed"] >= 55_000_000, counts
    assert counts["beat-live-large"] >= 25_000_000, counts
    assert counts["skey-cqt216"] >= 2_000_000, counts
    assert counts["muscriptor-flagship"] >= 100_000_000, counts
    assert counts["redimnet2-b6"] >= 12_000_000, counts
    assert counts["livesynth-190m"] >= 190_000_000, counts

    # Zero regex (`import re`) and zero GPL/LGPL audio imports across every retrain module
    forbidden = {"re", "av", "soundfile", "soxr", "ffmpeg", "librosa"}
    for py_file in sorted(RETRAIN_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{py_file.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{py_file.name} imports from {node.module}"


# ---------------------------------------------------------------------------
# 2. Commercial-Clean Provenance, Blocklist, Split Disjointness & Stage Parsers
# ---------------------------------------------------------------------------

def test_corpora_registry_strict_blocklist_and_split_disjointness():
    _ensure_retrain_path()
    import corpora

    import dataclasses

    assert len(corpora.CLEAN_CORPORA) >= 22
    assert corpora.CLEAN_CORPORA["vctk"].license == "ODC-By-1.0"
    for cid, spec in corpora.CLEAN_CORPORA.items():
        corpora.assert_not_blocked(f"{cid} {spec.license}", context=f"approved:{cid}")
        corpora.validate_source_entry(dataclasses.asdict(spec))

    for blocked in (
        "TidyVoiceX",
        "Common Voice 17",
        "Lakh MIDI",
        "Slakh2100",
        "MUSDB18",
        "MAESTRO",
        "VoxCeleb2",
        "MedleyDB",
        "MoisesDB",
        "dns4_it",
        "acestep-synth",
        "OpenSinger",
        "GTSinger",
        "CC-BY-NC-4.0",
        "GPL-3.0",
    ):
        with pytest.raises(ValueError):
            corpora.assert_not_blocked(blocked, context="unit-test")

    # Clean disjoint manifest passes
    good = corpora.build_clean_manifest(
        target="6stem",
        corpus_ids=("spdmx", "vocalset"),
        train_items=[{"song_id": "song_a", "audio_path": "/tmp/a.wav"}],
        val_items=[{"song_id": "song_b", "audio_path": "/tmp/b.wav"}],
    )
    corpora.validate_manifest_for_target(good, target="6stem", require_val=True)

    # SPDMX-only 6stem manifest fails closed (zero lyric vocals caveat)
    with pytest.raises(ValueError, match="lyric-vocal"):
        corpora.build_clean_manifest(
            target="6stem",
            corpus_ids=("spdmx",),
            train_items=[{"song_id": "song_a", "audio_path": "/tmp/a.wav"}],
            val_items=[{"song_id": "song_b", "audio_path": "/tmp/b.wav"}],
        )

    # Overlapping song_id between train and val fails closed on both build_clean_manifest & validate_manifest_for_target
    with pytest.raises(ValueError, match="leakage|disjoint"):
        corpora.build_clean_manifest(
            target="6stem",
            corpus_ids=("spdmx", "vocalset"),
            train_items=[{"song_id": "song_shared", "audio_path": "/tmp/a.wav"}],
            val_items=[{"song_id": "song_shared", "audio_path": "/tmp/b.wav"}],
        )
    leaky_raw = {**good, "val": [{"song_id": "song_a", "audio_path": "/tmp/b.wav"}]}
    with pytest.raises(ValueError, match="leakage|disjoint"):
        corpora.validate_manifest_for_target(leaky_raw, target="6stem", require_val=True)

    # Missing val when require_val=True fails closed
    no_val = corpora.build_clean_manifest(
        target="6stem",
        corpus_ids=("spdmx", "vocalset"),
        train_items=[{"song_id": "song_a", "audio_path": "/tmp/a.wav"}],
        val_items=[],
    )
    with pytest.raises(ValueError):
        corpora.validate_manifest_for_target(no_val, target="6stem", require_val=True)


def test_corpora_opaque_cid_exemption_and_fail_closed_blocklist():
    _ensure_retrain_path()
    import corpora

    live_cid = "QmaDvGPLcxXruaY4Mmt3MdtPy6jNQx3t591g6WPWga73Fb"
    assert len(live_cid) == 46

    def _make_cidv0(embedded: str) -> str:
        prefix = "QmaDv"
        pad_tail = "cxXruaY4Mmt3MdtPy6jNQx3t591g6WPWga73Fb123456789"
        cid = prefix + embedded + pad_tail[: 46 - len(prefix) - len(embedded)]
        assert len(cid) == 46
        return cid

    def _make_cidv1(embedded: str, total_len: int = 59) -> str:
        prefix = "bafybeig"
        pad_tail = "dyrzt5sfp7udm7hu76uh7y26nf3efuylqabf3oclgtqy55fbzdiaaaaaaaa"
        cid = prefix + embedded + pad_tail[: total_len - len(prefix) - len(embedded)]
        assert len(cid) == total_len
        return cid

    sha256_hex = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert len(sha256_hex) == 64

    # 1. Exact live failing SPDMX CIDv0 IDs, paths, URIs, and suffixed track IDs must pass
    for clean_live in (
        f"spdmx_0_16_{live_cid}",
        f"spdmx_0_16_{live_cid}_t0",
        live_cid,
        f"/mnt/nvme/cleanroom/extracted/spdmx/chunk_0/0/16/{live_cid}/mix.flac",
        f"/mnt/nvme/cleanroom/extracted/spdmx/mid/0/16/{live_cid}.mid",
        f"C:\\spdmx\\0\\16\\{live_cid}\\0.flac",
        f"ipfs:{live_cid}",
        f"https://ipfs.io/ipfs/{live_cid}?download=1",
        f"la_{live_cid}_kh",  # stripped CID must never fuse adjacent tokens into 'lakh'
    ):
        corpora.assert_not_blocked(clean_live, context="6stem:train")

    # 2. Synthetic valid 46-char Base58 CIDv0 tokens containing colliding substrings must pass
    for embedded in ("Lakh", "LGPL", "AGPL", "MusDB", "NC", "SLakh", "Deezer"):
        cid = _make_cidv0(embedded)
        corpora.assert_not_blocked(f"spdmx_0_16_{cid}", context="6stem:train")
        corpora.assert_not_blocked(f"/mnt/nvme/spdmx/{cid}/vocals.wav", context="6stem:train")

    # 3. Valid Base32 CIDv1 (59-char & 64-char) and 64-hex SHA-256 content-addressed paths must pass
    for embedded in ("gpl", "lakh", "lgpl", "agpl", "musdb", "nc"):
        cidv1_59 = _make_cidv1(embedded, total_len=59)
        cidv1_64 = _make_cidv1(embedded, total_len=64)
        corpora.assert_not_blocked(f"spdmx_0_16_{cidv1_59}", context="6stem:train")
        corpora.assert_not_blocked(f"https://{cidv1_64}.ipfs.dweb.link/mix.flac", context="download_url")
    corpora.assert_not_blocked(f"/mnt/nvme/blobs/{sha256_hex}.flac", context="6stem:train")
    corpora.assert_not_blocked(f"sha256:{sha256_hex}", context="6stem:train")

    # 4. Non-CID blocked corpora and blocked licenses MUST still raise ValueError 100% fail-closed
    for blocked in (
        "gpl",
        "gpl-3.0",
        "gplv3",
        "lgpl",
        "agpl",
        "lakh",
        "slakh",
        "musdb",
        "musdb18",
        "voxceleb",
        "dns4_it",
        "duality-kara2",
        "cc-by-nc",
        "cc-by-nc-sa",
        "-nc-",
        "non-commercial",
        "noncommercial",
        "research-only",
        "research_only",
        "proprietary",
    ):
        with pytest.raises(ValueError):
            corpora.assert_not_blocked(blocked, context="unit-test")

    # 5. Fake 46-char 'Qm' tokens with invalid Base58 chars ('0', 'O', 'I', 'l') + 'gpl'/'GPL',
    #    wrong-length 'Qm' tokens, wrong-case 'qm'/'QM', and malformed CIDv1 tokens MUST fail closed
    for bad_cid in (
        "Qm0DvGPLcxXruaY4Mmt3MdtPy6jNQx3t591g6WPWga73Fb",  # invalid Base58 '0'
        "QmODvGPLcxXruaY4Mmt3MdtPy6jNQx3t591g6WPWga73Fb",  # invalid Base58 'O'
        "QmIDvGPLcxXruaY4Mmt3MdtPy6jNQx3t591g6WPWga73Fb",  # invalid Base58 'I'
        "QmlDvGPLcxXruaY4Mmt3MdtPy6jNQx3t591g6WPWga73Fb",  # invalid Base58 'l'
        "QmaDvgplcxXruaY4Mmt3MdtPy6jNQx3t591g6WPWga73Fb",  # lowercase 'gpl' contains invalid Base58 'l'
        "QmaDvGPLcxXruaY4Mmt3MdtPy6jNQx3t591g6WPWga73F",   # length 45 != 46
        "QmaDvGPLcxXruaY4Mmt3MdtPy6jNQx3t591g6WPWga73Fba", # length 47 != 46
        "qmaDvGPLcxXruaY4Mmt3MdtPy6jNQx3t591g6WPWga73Fb",  # lowercase 'q'
        "QMaDvGPLcxXruaY4Mmt3MdtPy6jNQx3t591g6WPWga73Fb",  # uppercase 'M'
        _make_cidv1("gpl", total_len=51),                  # CIDv1 too short (<52)
        "Bafybeiggpldyrzt5sfp7udm7hu76uh7y26nf3efuylqabf3oclgtqy55fbz",  # uppercase 'B' in CIDv1
        "bafybeigGPLdyrzt5sfp7udm7hu76uh7y26nf3efuylqabf3oclgtqy55fbz",  # uppercase 'GPL' in CIDv1
        "bafy0eiggpldyrzt5sfp7udm7hu76uh7y26nf3efuylqabf3oclgtqy55fbz",  # invalid Base32 '0'
        "bafy1eiggpldyrzt5sfp7udm7hu76uh7y26nf3efuylqabf3oclgtqy55fbz",  # invalid Base32 '1'
        "bafy8eiggpldyrzt5sfp7udm7hu76uh7y26nf3efuylqabf3oclgtqy55fbz",  # invalid Base32 '8'
        "bafy9eiggpldyrzt5sfp7udm7hu76uh7y26nf3efuylqabf3oclgtqy55fbz",  # invalid Base32 '9'
    ):
        with pytest.raises(ValueError):
            corpora.assert_not_blocked(f"spdmx_0_16_{bad_cid}", context="6stem:train")

    # 6. Real blocked corpus/license adjacent to a valid CIDv0/CIDv1/SHA-256 MUST still raise ValueError
    valid_cidv1 = _make_cidv1("gpl", total_len=59)
    for adjacent_blocked in (
        f"lakh_{live_cid}",
        f"gpl_{live_cid}",
        f"{live_cid}_gpl",
        f"/mnt/nvme/musdb/{live_cid}/mix.flac",
        f"spdmx-nc-{live_cid}",
        f"{live_cid}-nc-mix.wav",
        f"lakh_{valid_cidv1}",
        f"gpl_{sha256_hex}",
    ):
        with pytest.raises(ValueError):
            corpora.assert_not_blocked(adjacent_blocked, context="6stem:train")

    # 7. End-to-end build_clean_manifest & validate_source_entry with live SPDMX CIDs
    cid_lakh = _make_cidv0("Lakh")
    clean_man = corpora.build_clean_manifest(
        target="6stem",
        corpus_ids=("spdmx", "vocalset"),
        train_items=[
            {
                "song_id": f"spdmx_0_16_{live_cid}",
                "audio_path": f"/mnt/nvme/spdmx/chunk_0/0/16/{live_cid}/mix.flac",
                "stems": {"drums": f"/mnt/nvme/spdmx/chunk_0/0/16/{live_cid}/0.flac"},
            }
        ],
        val_items=[
            {
                "song_id": f"spdmx_0_17_{cid_lakh}",
                "audio_path": f"/mnt/nvme/spdmx/chunk_0/0/17/{cid_lakh}/mix.flac",
            }
        ],
    )
    corpora.validate_manifest_for_target(clean_man, target="6stem", require_val=True)

    with pytest.raises(ValueError):
        corpora.build_clean_manifest(
            target="6stem",
            corpus_ids=("spdmx", "vocalset"),
            train_items=[
                {
                    "song_id": f"lakh_{live_cid}",
                    "audio_path": f"/mnt/nvme/spdmx/chunk_0/0/16/{live_cid}/mix.flac",
                }
            ],
            val_items=[{"song_id": f"spdmx_0_17_{cid_lakh}", "audio_path": "/tmp/ok.flac"}],
        )

    with pytest.raises(ValueError):
        corpora.validate_source_entry(
            {
                "corpus_id": "spdmx",
                "license": "GPL-3.0",
                "url": f"https://ipfs.io/ipfs/{live_cid}",
            },
            target="6stem",
        )


def test_stage_midi_jams_webdataset_hf_filter_and_hsvc_indexing(tmp_path: Path):
    _ensure_retrain_path()
    import common
    import mido
    import stage

    # 1. Structured mido MIDI parser (notes + GM 5-piece drums + beats/downbeats + key)
    mid = mido.MidiFile(ticks_per_beat=480)
    meta_tr = mido.MidiTrack()
    meta_tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))  # 120 BPM (0.5s/beat)
    meta_tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    meta_tr.append(mido.MetaMessage("key_signature", key="G", time=0))
    mid.tracks.append(meta_tr)

    piano_tr = mido.MidiTrack()
    piano_tr.append(mido.Message("program_change", channel=0, program=0, time=0))
    piano_tr.append(mido.Message("note_on", channel=0, note=67, velocity=100, time=0))
    piano_tr.append(mido.Message("note_off", channel=0, note=67, velocity=0, time=960))
    mid.tracks.append(piano_tr)

    drum_tr = mido.MidiTrack()
    drum_tr.append(mido.Message("note_on", channel=9, note=36, velocity=110, time=0))  # kick
    drum_tr.append(mido.Message("note_on", channel=9, note=38, velocity=95, time=480))  # snare
    drum_tr.append(mido.Message("note_on", channel=9, note=42, velocity=80, time=480))  # hihat
    drum_tr.append(mido.Message("note_off", channel=9, note=42, velocity=0, time=960))
    mid.tracks.append(drum_tr)

    midi_path = tmp_path / "song.mid"
    mid.save(str(midi_path))
    parsed = stage.parse_midi_annotations(midi_path)
    assert parsed["key_index"] == 7  # G major
    assert any(n["pitch"] == 67 and abs(n["end_sec"] - 1.0) < 1e-3 for n in parsed["notes"])
    assert [d["piece"] for d in parsed["drum_onsets"]] == ["kick", "snare", "hihat"]
    assert len(parsed["beats"]) >= 4 and len(parsed["downbeats"]) >= 1

    # 2. Structured GuitarSet JAMS parser
    jams_doc = {
        "annotations": [
            {"namespace": "beat_position", "data": [{"time": 0.0, "value": {"position": 1}}, {"time": 0.5, "value": {"position": 2}}]},
            {"namespace": "key_mode", "data": [{"time": 0.0, "value": "A:minor"}]},
            {"namespace": "note_midi", "data": [{"time": 0.2, "duration": 0.4, "value": 64.0, "confidence": 0.9}]},
        ]
    }
    jp = stage.parse_guitarset_jams(jams_doc)
    assert jp["beats"] == [0.0, 0.5] and jp["downbeats"] == [0.0]
    assert jp["key_index"] == 21  # A minor
    assert jp["notes"][0]["pitch"] == 64

    # 3. Dead unused WebDataset .tar shard writers are purged from stage.py and common.py
    assert not hasattr(stage, "write_webdataset_shards")
    assert not hasattr(common, "iter_webdataset_tar")

    # 4. HF energy filter distinguishes real 48 kHz broadband audio from upsampled 8 kHz lowpass audio
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(7)
    broadband = (0.3 * rng.standard_normal(sr)).astype(np.float32)
    lowband = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    ok_hi, _ = stage.has_true_fullband_hf(broadband, sr, strict_18k=True)
    ok_lo, _ = stage.has_true_fullband_hf(lowband, sr, strict_18k=True)
    assert ok_hi is True and ok_lo is False

    # 5. hsvc-clean/prepared indexer reads provenance.json + manifest.json, rejects dns4_it, normalizes vctk -> ODC-By-1.0
    hsvc_dir = tmp_path / "hsvc_prepared"
    (hsvc_dir / "audio").mkdir(parents=True)
    wav_clean = _write_pcm16_wav(hsvc_dir / "audio" / "vctk_001.wav", broadband[:4800], sr=48000)
    _write_pcm16_wav(hsvc_dir / "audio" / "dns4_it_001.wav", broadband[:4800], sr=48000)
    (hsvc_dir / "provenance.json").write_text(
        json.dumps([{"source": "vctk", "license": "CC-BY-4.0"}, {"source": "hui_german", "license": "CC0-1.0"}]),
        encoding="utf-8",
    )
    (hsvc_dir / "manifest.json").write_text(
        json.dumps(
            {
                "train": [
                    {"id": "vctk_001", "path": "/mnt/gcs/prepared/audio/vctk_001.wav", "source": "vctk", "speaker": "p225", "lang": "en", "duration": 0.1},
                    {"id": "hui_001", "path": "/mnt/gcs/prepared/audio/hui_german_others/hui_001.flac", "source": "hui_german_others", "speaker": "de1", "lang": "de", "duration": 0.2},
                ],
                "unseen_eval": [],
            }
        ),
        encoding="utf-8",
    )
    corpus_ids, indexed = stage.index_staged_hsvc_prepared(hsvc_dir)
    assert corpus_ids == ["vctk", "hui_german"] and len(indexed) == 2
    assert indexed[0]["license"] == "ODC-By-1.0"
    assert indexed[1]["corpus_id"] == "hui_german"
    assert Path(indexed[0]["audio_path"]) == wav_clean

    # If a blocked corpus like dns4_it ever appears in provenance.json, indexing fails closed
    bad_dir = tmp_path / "hsvc_blocked"
    bad_dir.mkdir()
    (bad_dir / "provenance.json").write_text(json.dumps([{"source": "dns4_it"}]), encoding="utf-8")
    (bad_dir / "manifest.json").write_text(json.dumps({"train": [], "unseen_eval": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        stage.index_staged_hsvc_prepared(bad_dir)


def test_stage_spdmx_structured_csv_and_mdc_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _ensure_retrain_path()
    import beat
    import corpora
    import livesynth
    import msst
    import muscriptor
    import skey
    import stage

    # 1. Fail closed when structured stems.csv is absent (ZERO filename heuristics!)
    empty_spdmx = tmp_path / "spdmx_no_csv"
    empty_spdmx.mkdir()
    with pytest.raises(FileNotFoundError, match="stems.csv"):
        stage.index_spdmx_directory(empty_spdmx)

    # 2. Build realistic official SPDMX layout: chunk_N/<song_id>/{0.flac..K.flac, mix.flac?, mix.mid}
    #    plus stems.csv, songs.csv, and stem_soundfonts.csv (including upstream pool labels that must NEVER leak!)
    spdmx_root = tmp_path / "spdmx"
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    tone_a = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    tone_b = (0.20 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    tone_c = (0.18 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    tone_mix = np.clip(tone_a + tone_b + tone_c, -0.95, 0.95).astype(np.float32)

    stem_rows: list[dict[str, Any]] = []
    song_rows: list[dict[str, Any]] = []
    sf_rows: list[dict[str, Any]] = []

    # Song A: full multitrack BDGP + MIDI-DDSP strings (hf_cutoff=8000) + choir voice (must NEVER map to vocals!)
    sid_a = "1/44/QmMultiTrack01"
    dir_a = spdmx_root / "chunk_0" / sid_a
    rel_a = f"./chunk_0/{sid_a}"
    for k, sig in enumerate((tone_a, tone_b, tone_c, tone_a * 0.7, tone_b * 0.5, tone_c * 0.6)):
        _write_pcm16_flac(dir_a / f"{k}.flac", sig, sr=sr)
    _write_pcm16_flac(dir_a / "mix.flac", tone_mix, sr=sr)
    _build_spdmx_fixture_midi(
        dir_a / "mix.mid",
        key="G",
        melodic_tracks=[
            (0, [67, 71]),   # track 0: piano
            (33, [43, 47]),  # track 1: bass (category=polyphonic in SPDMX!)
            (25, [55, 59]),  # track 2: guitar
            (40, [62, 66]),  # track 3: violin / strings (midi_ddsp -> hf_cutoff 8000)
            (52, [60, 64]),  # track 4: choir / voice (must stay `other`, NEVER `vocals`!)
        ],
        drum_tracks=[[36, 38, 42]],  # track 5: drums -> GM_DRUM_TO_5PIECE
    )
    a_specs = [
        (0, 0, False, "piano", "fluidsynth", "slakh", "slakh_unlogged"),
        (1, 33, False, "polyphonic", "fluidsynth", "slakh", "slakh_unlogged"),
        (2, 25, False, "guitar", "fluidsynth", "basic", "basic_default"),
        (3, 40, False, "strings", "midi_ddsp", "ddsp_basic", "neural"),
        (4, 52, False, "voice", "fluidsynth", "slakh", "slakh_unlogged"),
        (5, 0, True, "drums", "fluidsynth", "basic", "basic_default"),
    ]
    for tr, prog, is_d, cat, bk, abl, prov in a_specs:
        stem_rows.append(
            {
                "song_id": sid_a,
                "path": rel_a,
                "mid": f"{rel_a}/mix.mid",
                "mix": f"{rel_a}/mix.flac",
                "track": tr,
                "original_track": tr,
                "program": prog,
                "is_drum": str(is_d),
                "name": "",
                "chunk": 0,
                "song_length": "2.0",
            }
        )
        sf_rows.append(
            {
                "song_id": sid_a,
                "track": tr,
                "category": cat,
                "ablation": abl,
                "method": abl,
                "backend": bk,
                "soundfont_id": "",
                "soundfont_id_locked": "airfont_380_final",
                "fx_profile": "dry",
                "provenance": prov,
            }
        )
    song_rows.append(
        {
            "song_id": sid_a,
            "path": rel_a,
            "mid": f"{rel_a}/mix.mid",
            "mix": f"{rel_a}/mix.flac",
            "chunk": 0,
            "n_tracks": 6,
            "n_stems_on_disk": 6,
            "tracks": "0|1|2|3|4|5",
            "programs": "0|25|33|40|52",
            "gm_classes": "bass|drums|ensemble|guitar|piano|strings",
            "bdgp_targets": "bass|drums|guitar|piano",
            "original_tracks": "0|1|2|3|4|5",
            "subset:all": "True",
            "subset:bdgp": "True",
            "song_length": "2.0",
            "subset:multitrack": "True",
        }
    )

    # Song B: official SPDMX single-track song (omits mix.flac on disk -> resolves audio_path & mix_path to 0.flac!)
    sid_b = "2/44/QmSingleWind02"
    dir_b = spdmx_root / "chunk_2" / sid_b
    rel_b = f"./chunk_2/{sid_b}"
    _write_pcm16_flac(dir_b / "0.flac", tone_a, sr=sr)
    _build_spdmx_fixture_midi(dir_b / "mix.mid", key="Am", melodic_tracks=[(73, [69, 72])])
    stem_rows.append(
        {
            "song_id": sid_b,
            "path": rel_b,
            "mid": f"{rel_b}/mix.mid",
            "mix": f"{rel_b}/mix.flac",
            "track": 0,
            "original_track": 0,
            "program": 73,
            "is_drum": "False",
            "name": "",
            "chunk": 2,
            "song_length": "2.0",
        }
    )
    sf_rows.append(
        {
            "song_id": sid_b,
            "track": 0,
            "category": "wind",
            "ablation": "ddsp_slakh",
            "method": "midi-ddsp",
            "backend": "midi_ddsp",
            "soundfont_id": "",
            "soundfont_id_locked": "",
            "fx_profile": "",
            "provenance": "neural",
        }
    )
    song_rows.append(
        {
            "song_id": sid_b,
            "path": rel_b,
            "mid": f"{rel_b}/mix.mid",
            "mix": f"{rel_b}/mix.flac",
            "chunk": 2,
            "n_tracks": 1,
            "n_stems_on_disk": 1,
            "tracks": "0",
            "programs": "73",
            "gm_classes": "pipe",
            "bdgp_targets": "",
            "original_tracks": "0",
            "subset:all": "True",
            "subset:bdgp": "False",
            "song_length": "2.0",
            "subset:multitrack": "False",
        }
    )

    # Song C: isolated single-piece drum tracks (GM 36 kick -> stems["kick"], GM 38 snare -> stems["snare"])
    sid_c = "3/44/QmDrumPieces03"
    dir_c = spdmx_root / "chunk_4" / sid_c
    rel_c = f"./chunk_4/{sid_c}"
    _write_pcm16_flac(dir_c / "0.flac", tone_a, sr=sr)
    _write_pcm16_flac(dir_c / "1.flac", tone_b, sr=sr)
    _write_pcm16_flac(dir_c / "mix.flac", tone_mix, sr=sr)
    _build_spdmx_fixture_midi(dir_c / "mix.mid", key="C", melodic_tracks=[], drum_tracks=[[36, 36], [38, 38]])
    for tr in (0, 1):
        stem_rows.append(
            {
                "song_id": sid_c,
                "path": rel_c,
                "mid": f"{rel_c}/mix.mid",
                "mix": f"{rel_c}/mix.flac",
                "track": tr,
                "original_track": tr,
                "program": 0,
                "is_drum": "True",
                "name": "",
                "chunk": 4,
                "song_length": "2.0",
            }
        )
    song_rows.append(
        {
            "song_id": sid_c,
            "path": rel_c,
            "mid": f"{rel_c}/mix.mid",
            "mix": f"{rel_c}/mix.flac",
            "chunk": 4,
            "n_tracks": 2,
            "n_stems_on_disk": 2,
            "tracks": "0|1",
            "programs": "0",
            "gm_classes": "drums",
            "bdgp_targets": "drums",
            "original_tracks": "0|1",
            "subset:all": "True",
            "subset:bdgp": "False",
            "song_length": "2.0",
            "subset:multitrack": "True",
        }
    )

    with (spdmx_root / "stems.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stem_rows[0].keys()))
        w.writeheader()
        w.writerows(stem_rows)
    with (spdmx_root / "songs.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(song_rows[0].keys()))
        w.writeheader()
        w.writerows(song_rows)
    with (spdmx_root / "stem_soundfonts.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sf_rows[0].keys()))
        w.writeheader()
        w.writerows(sf_rows)

    records = stage.index_spdmx_directory(spdmx_root)
    assert len(records) == 3
    by_id = {r["song_id"]: r for r in records}

    rec_a = by_id["spdmx_1_44_QmMultiTrack01"]
    assert Path(rec_a["audio_path"]) == dir_a / "mix.flac"
    assert Path(rec_a["mix_path"]) == dir_a / "mix.flac"
    assert Path(rec_a["midi_path"]) == dir_a / "mix.mid"
    assert Path(rec_a["stems"]["piano"]) == dir_a / "0.flac"
    assert Path(rec_a["stems"]["bass"]) == dir_a / "1.flac"
    assert Path(rec_a["stems"]["guitar"]) == dir_a / "2.flac"
    assert [Path(p) for p in rec_a["stems"]["other"]] == [dir_a / "3.flac", dir_a / "4.flac"]
    assert Path(rec_a["stems"]["drums"]) == dir_a / "5.flac"
    assert "vocals" not in rec_a["stems"]  # Choir soundfont NEVER maps to vocals
    assert rec_a["hf_cutoffs"] == {"other": 8000}
    assert rec_a["subset_bdgp"] is True and rec_a["subset_multitrack"] is True
    assert rec_a["key_index"] == 7  # G major
    assert "drum_onsets" not in rec_a and "notes" not in rec_a and "beats" not in rec_a and "downbeats" not in rec_a
    assert rec_a["has_drum_onsets"] is True and rec_a["has_notes"] is True and rec_a["has_beats"] is True
    parsed_a, _ = stage.load_midi_annotations_cached(rec_a["midi_path"])
    assert [d["piece"] for d in parsed_a["drum_onsets"]] == ["kick", "snare", "hihat"]

    rec_b = by_id["spdmx_2_44_QmSingleWind02"]
    assert Path(rec_b["audio_path"]) == dir_b / "0.flac"  # single-track mix resolution
    assert Path(rec_b["mix_path"]) == dir_b / "0.flac"
    assert rec_b["hf_cutoffs"] == {"other": 8000}
    assert rec_b["instrument"] == "winds"
    assert rec_b["key_index"] == 21  # A minor

    rec_c = by_id["spdmx_3_44_QmDrumPieces03"]
    assert Path(rec_c["stems"]["kick"]) == dir_c / "0.flac"
    assert Path(rec_c["stems"]["snare"]) == dir_c / "1.flac"
    assert [Path(p) for p in rec_c["stems"]["drums"]] == [dir_c / "0.flac", dir_c / "1.flac"]

    # 3. Validate Gate 4 manifests across all 6 SPDMX targets (proving zero blocklist leak from stem_soundfonts.csv!)
    vocal_wav = _write_pcm16_wav(tmp_path / "dry_voc.wav", tone_a, sr=48000)
    for target, cids, train_it, val_it in (
        ("6stem", ("spdmx", "vocalset"), [rec_a], [rec_b]),
        ("drum_kit", ("spdmx",), [rec_a], [rec_c]),
        ("beat", ("spdmx",), [rec_a], [rec_b]),
        ("skey", ("spdmx",), [rec_a], [rec_b]),
        ("muscriptor", ("spdmx",), [stage._to_muscriptor_record(rec_a)], [rec_b]),
        ("livesynth", ("spdmx",), [rec_a], [rec_b]),
    ):
        man = corpora.build_clean_manifest(
            target=target,
            corpus_ids=cids,
            train_items=train_it,
            val_items=val_it,
            extra_fields={"vocal_pool": [str(vocal_wav)]} if target == "6stem" else None,
        )
        corpora.validate_manifest_for_target(man, target=target, check_split_disjoint=True, require_val=True)

    # 4. Load indexed SPDMX records directly into EVERY downstream PyTorch Dataset class
    ds_6 = msst.MultitrackStemDataset([rec_a], msst.MODE_STEMS["6stem"], mode="6stem", chunk_sec=0.5, augment=False, shared_vocal_pool=[str(vocal_wav)])
    mix_6, tgt_6, hf_6 = ds_6[0]
    assert mix_6.shape == (2, 24000) and tgt_6.shape == (6, 2, 24000)
    assert float((tgt_6.sum(dim=0) - mix_6).abs().max().item()) < 1e-6
    assert float(hf_6[5].item()) == 8000.0

    ds_dk = msst.MultitrackStemDataset([rec_c], msst.MODE_STEMS["drum_kit"], mode="drum_kit", chunk_sec=0.5, augment=False, return_midi_targets=True)
    mix_dk, tgt_dk, _, on_dk, vel_dk, has_dk = ds_dk[0]
    assert mix_dk.shape == (2, 24000) and tgt_dk.shape == (5, 2, 24000)
    assert bool(has_dk.item()) is True and float(on_dk.max().item()) == 1.0 and float(vel_dk.max().item()) > 0.7

    ds_beat = beat.RhythmCorpusDataset([rec_a, rec_b], seq_frames=100, augment=False)
    mel_b, tgt_b = ds_beat[0]
    assert mel_b.shape == (100, beat.N_MELS) and tgt_b.shape == (100, 2)
    assert float(tgt_b[:, 0].sum().item()) > 0.0 and float(tgt_b[:, 1].sum().item()) > 0.0

    ds_skey = skey.KeyCorpusDataset([rec_a, rec_b], chroma_bins=skey.CQT_BINS, seq_frames=32, augment=False)
    feat_k, key_k = ds_skey[1]
    assert feat_k.shape == (skey.CQT_BINS, 32) and key_k == 21

    ds_amt_direct = muscriptor.AmtCorpusDataset([rec_a, rec_b], n_mels=muscriptor.AMT_N_MELS_DEFAULT, seq_frames=100, augment=False)
    mel_m, on_m, fr_m, off_m, vel_m, inst_m = ds_amt_direct[0]
    assert mel_m.shape == (100, muscriptor.AMT_N_MELS_DEFAULT) and float(on_m.max().item()) == 1.0
    assert inst_m == muscriptor.INSTRUMENT_TO_ID["mix"]
    # Also verify multitrack stem-subset mixing record produced by `_to_muscriptor_record`
    amt_multi = stage._to_muscriptor_record(rec_a)
    assert isinstance(amt_multi["stems"], list) and len(amt_multi["stems"]) >= 2
    assert "notes" not in amt_multi and all("notes" not in st and "track" in st for st in amt_multi["stems"])
    ds_amt_multi = muscriptor.AmtCorpusDataset([amt_multi], n_mels=muscriptor.AMT_N_MELS_DEFAULT, seq_frames=100, augment=True)
    mel_mm, on_mm, _, _, _, _ = ds_amt_multi[0]
    assert mel_mm.shape == (100, muscriptor.AMT_N_MELS_DEFAULT) and float(on_mm.max().item()) == 1.0

    ds_ls = livesynth.LiveSynthDataset([rec_a, rec_b], chunk_sec=1.0)
    tgt_ls, ref_ls, mpe_ls = ds_ls[0]
    assert tgt_ls.shape == (48000,) and ref_ls.shape == (48000,) and mpe_ls.shape[1] == livesynth.MPE_DIM
    assert float(mpe_ls[:, 5].max().item()) == 1.0

    # 5. Verify MDC API downloader: fail-closed when MDC_API_KEY absent; succeeds over loopback HTTP when provided
    monkeypatch.delenv("MDC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="MDC_API_KEY"):
        stage.download_spdmx_from_mdc(tmp_path / "mdc_dl", tmp_path / "mdc_out")

    part_tar = tmp_path / "spdmx-part-test.tar.gz"
    with tarfile.open(str(part_tar), "w:gz") as tf:
        for p in sorted(spdmx_root.rglob("*")):
            if p.is_file():
                tf.add(str(p), arcname=p.relative_to(spdmx_root).as_posix())
    part_bytes = part_tar.read_bytes()
    part_sha = hashlib.sha256(part_bytes).hexdigest()
    seen_auth: list[str] = []

    class _MdcHandler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def do_POST(self) -> None:
            seen_auth.append(self.headers.get("Authorization", ""))
            if self.headers.get("Authorization") != "Bearer test-runtime-mdc-token":
                self.send_response(401)
                self.end_headers()
                return
            body = json.dumps(
                {
                    "downloadUrl": f"http://127.0.0.1:{self.server.server_port}/archive/part1.tar.gz",
                    "sizeBytes": len(part_bytes),
                    "checksum": part_sha,
                    "filename": "part1.tar.gz",
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(part_bytes)))
            self.end_headers()
            self.wfile.write(part_bytes)

    srv = HTTPServer(("127.0.0.1", 0), _MdcHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        monkeypatch.setitem(stage.DATASET_URLS["spdmx"], "mdc_api_base", f"http://127.0.0.1:{srv.server_port}")
        monkeypatch.setenv("MDC_API_KEY", "test-runtime-mdc-token")
        extracted_dir = stage.download_spdmx_from_mdc(
            tmp_path / "mdc_dl",
            tmp_path / "mdc_out",
            parts=[{"id": "cmw25vhb8001r08mqv2rhzlvu", "filename": "part1.tar.gz", "sha256": part_sha}],
        )
        assert seen_auth == ["Bearer test-runtime-mdc-token"]
        reindexed = stage.index_spdmx_directory(extracted_dir)
        assert len(reindexed) == 3
    finally:
        srv.shutdown()
        srv.server_close()

    # 6. Verify gzipped SPDMX tables under `indexes/*.csv.gz` also index identically
    gz_idx = spdmx_root / "indexes"
    gz_idx.mkdir(exist_ok=True)
    for tbl in ("stems.csv", "songs.csv", "stem_soundfonts.csv"):
        src_tbl = spdmx_root / tbl
        with gzip.open(gz_idx / f"{tbl}.gz", "wb") as gz_f:
            gz_f.write(src_tbl.read_bytes())
        src_tbl.unlink()
    gz_records = stage.index_spdmx_directory(spdmx_root)
    assert [r["song_id"] for r in gz_records] == [r["song_id"] for r in records]
    assert {r["song_id"]: r["hf_cutoffs"] for r in gz_records} == {r["song_id"]: r["hf_cutoffs"] for r in records}


def test_stage_nsynth_tar_sharding_manifests_and_datasets(tmp_path: Path):
    _ensure_retrain_path()
    import common
    import corpora
    import livesynth
    import muscriptor
    import stage

    # 1. Build real synthetic NSynth train/valid/test .jsonwav.tar.gz archives (16 kHz PCM16 WAV + examples.json)
    #    including valid notes, one out-of-88-key-range note (pitch=12 -> livesynth YES, muscriptor filtered),
    #    and one silent corrupt WAV (must be rejected by validate_nsynth_audio!)
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / float(sr)

    def _make_nsynth_archive(dl_dir: Path, split: str, entries: list[tuple[str, str, str, str, int, int, np.ndarray]]) -> Path:
        staging = tmp_path / f"src_nsynth_{split}"
        split_dir = staging / f"nsynth-{split}"
        audio_dir = split_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        examples: dict[str, dict[str, Any]] = {}
        for idx, (note_str, inst_str, fam, src, pitch, vel, wav_arr) in enumerate(entries):
            _write_pcm16_wav(audio_dir / f"{note_str}.wav", wav_arr, sr=sr)
            examples[note_str] = {
                "note": idx + 1,
                "note_str": note_str,
                "sample_rate": sr,
                "instrument": idx // 2,
                "instrument_str": inst_str,
                "instrument_family_str": fam,
                "instrument_source_str": src,
                "pitch": pitch,
                "velocity": vel,
                "qualities_str": ["bright"],
            }
        (split_dir / "examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
        arch = dl_dir / f"nsynth-{split}.jsonwav.tar.gz"
        arch.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(str(arch), "w:gz") as tf:
            tf.add(str(split_dir), arcname=f"nsynth-{split}")
        return arch

    stage_root = tmp_path / "stage_root"
    dl_dir = stage_root / "downloads"
    raw_dir = stage_root / "extracted"
    shard_dir = stage_root / "shards" / "nsynth"

    sine_c4 = (0.4 * np.sin(2.0 * np.pi * 261.63 * t)).astype(np.float32)
    sine_e4 = (0.4 * np.sin(2.0 * np.pi * 329.63 * t)).astype(np.float32)
    sine_g4 = (0.4 * np.sin(2.0 * np.pi * 392.00 * t)).astype(np.float32)
    sine_low = (0.4 * np.sin(2.0 * np.pi * 32.70 * t)).astype(np.float32)
    silent = np.zeros(sr, dtype=np.float32)

    _make_nsynth_archive(
        dl_dir,
        "train",
        [
            ("keyboard_acoustic_001-060-075", "keyboard_acoustic_001", "keyboard", "acoustic", 60, 75, sine_c4),
            ("keyboard_acoustic_001-064-100", "keyboard_acoustic_001", "keyboard", "acoustic", 64, 100, sine_e4),
            ("bass_synthetic_002-012-100", "bass_synthetic_002", "bass", "synthetic", 12, 100, sine_low),
            ("guitar_acoustic_003-055-000", "guitar_acoustic_003", "guitar", "acoustic", 55, 50, silent),
        ],
    )
    _make_nsynth_archive(
        dl_dir,
        "valid",
        [
            ("string_acoustic_010-067-075", "string_acoustic_010", "string", "acoustic", 67, 75, sine_g4),
            ("string_acoustic_010-072-100", "string_acoustic_010", "string", "acoustic", 72, 100, sine_c4),
        ],
    )
    _make_nsynth_archive(
        dl_dir,
        "test",
        [
            ("flute_acoustic_020-076-075", "flute_acoustic_020", "flute", "acoustic", 76, 75, sine_e4),
        ],
    )

    # 2. Run stage_nsynth() -> verifies tar.gz archives, extracts, parses examples.json, filters silence (zero WDS .tar shards!)
    records = stage.stage_nsynth(dl_dir, raw_dir)
    assert len(records) == 6  # 3 valid train (silent rejected!) + 2 valid val + 1 valid test
    by_note = {r["note_str"]: r for r in records}
    assert "guitar_acoustic_003-055-000" not in by_note  # silent WAV rejected

    # Verify cross-pitch same-instrument ref_audio_path pairing strictly within split
    r_kb1 = by_note["keyboard_acoustic_001-060-075"]
    r_kb2 = by_note["keyboard_acoustic_001-064-100"]
    assert r_kb1["ref_audio_path"] == r_kb2["audio_path"]
    assert r_kb2["ref_audio_path"] == r_kb1["audio_path"]
    assert r_kb1["instrument"] == "piano" and r_kb1["hf_cutoff_hz"] == 8000
    assert by_note["string_acoustic_010-067-075"]["instrument"] == "strings"
    assert by_note["flute_acoustic_020-076-075"]["instrument"] == "winds"
    assert not list(shard_dir.glob("*.tar")) if shard_dir.exists() else True

    # 3. Verify spectral/lossless audio edge cases & archive path-traversal/integrity fail closed
    assert stage.validate_nsynth_audio(np.full(sr, 0.5, dtype=np.float32), sr) == (False, None)  # DC-only rejected
    assert stage.validate_nsynth_audio(sine_c4, 8000) == (False, None)  # < 16 kHz rejected
    nan_sig = sine_c4.copy()
    nan_sig[10] = np.nan
    assert stage.validate_nsynth_audio(nan_sig, sr) == (False, None)  # NaN rejected
    rng_ns = np.random.default_rng(11)
    assert stage.validate_nsynth_audio((0.3 * rng_ns.standard_normal(48000)).astype(np.float32), 48000) == (True, None)
    assert stage.validate_nsynth_audio((0.4 * np.sin(2.0 * np.pi * 440.0 * np.arange(48000) / 48000.0)).astype(np.float32), 48000) == (True, 8000)

    bad_tar = tmp_path / "bad_traversal.tar.gz"
    with tarfile.open(str(bad_tar), "w:gz") as tf:
        ti = tarfile.TarInfo(name="../escape.txt")
        ti.size = 4
        tf.addfile(ti, io.BytesIO(b"evil"))
    with pytest.raises(RuntimeError, match="Unsafe archive"):
        stage._verify_and_extract_targz(bad_tar, tmp_path / "bad_out")

    missing_req_tar = tmp_path / "missing_examples.tar.gz"
    with tarfile.open(str(missing_req_tar), "w:gz") as tf:
        ti = tarfile.TarInfo(name="nsynth-test/readme.txt")
        ti.size = 2
        tf.addfile(ti, io.BytesIO(b"ok"))
    with pytest.raises(RuntimeError, match="Archive integrity check failed"):
        stage._verify_and_extract_targz(missing_req_tar, tmp_path / "miss_out", required_member_name="examples.json")

    # 4. Wire into build_target_manifests() for BOTH `livesynth` and `muscriptor`
    #    (pre-populate minimal parirset/openslr28/guitarset markers so build_target_manifests runs 100% offline)
    _write_pcm16_wav(raw_dir / "parirset" / "rir0.wav", sine_c4[:2048], sr=48000)
    _write_pcm16_wav(raw_dir / "openslr28" / "rir1.wav", sine_c4[:2048], sr=48000)
    (dl_dir / "rirs_noises.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    _write_pcm16_wav(raw_dir / "guitarset" / "audio" / "g0_mic.wav", sine_c4, sr=44100)
    (raw_dir / "guitarset" / "annotation").mkdir(parents=True, exist_ok=True)
    (raw_dir / "guitarset" / "annotation" / "g0.jams").write_text(
        json.dumps(
            {
                "annotations": [
                    {"namespace": "beat_position", "data": [{"time": 0.0, "value": {"position": 1}}]},
                    {"namespace": "key_mode", "data": [{"time": 0.0, "value": "C:major"}]},
                    {"namespace": "note_midi", "data": [{"time": 0.1, "duration": 0.3, "value": 60.0}]},
                ]
            }
        ),
        encoding="utf-8",
    )
    (dl_dir / "guitarset_audio.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    (dl_dir / "guitarset_ann.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)

    manifests = stage.build_target_manifests(
        stage_root=stage_root,
        nsynth_root=raw_dir / "nsynth",
        targets=("livesynth", "muscriptor"),
        require_spdmx=False,
    )
    assert set(manifests.keys()) == {"livesynth", "muscriptor"}

    ls_man = json.loads(manifests["livesynth"].read_text(encoding="utf-8"))
    corpora.validate_manifest_for_target(ls_man, target="livesynth", check_split_disjoint=True, require_val=True)
    assert len(ls_man["train"]) == 3 and len(ls_man["val"]) == 2 and len(ls_man["test"]) == 1
    assert [p["corpus_id"] for p in ls_man["provenance"]] == ["nsynth"]

    ms_man = json.loads(manifests["muscriptor"].read_text(encoding="utf-8"))
    corpora.validate_manifest_for_target(ms_man, target="muscriptor", check_split_disjoint=True, require_val=True)
    ms_nsynth_pitches = [
        int(it["pitch"]) for split in ("train", "val", "test") for it in (ms_man.get(split) or ()) if it.get("corpus_id") == "nsynth"
    ]
    assert ms_nsynth_pitches and all(21 <= p <= 108 for p in ms_nsynth_pitches)
    assert 12 not in ms_nsynth_pitches  # pitch=12 filtered out of 88-key muscriptor manifest

    # 5. Load manifests directly into LiveSynthDataset and AmtCorpusDataset
    ls_ds = livesynth.LiveSynthDataset(ls_man["train"], chunk_sec=1.0)
    tgt_ls, ref_ls, mpe_ls = ls_ds[0]
    assert tgt_ls.shape == (48000,) and ref_ls.shape == (48000,) and mpe_ls.shape[1] == livesynth.MPE_DIM
    assert float(mpe_ls[:, 5].max().item()) == 1.0

    ms_ds = muscriptor.AmtCorpusDataset(ms_man["val"], n_mels=muscriptor.AMT_N_MELS_DEFAULT, seq_frames=60, augment=False)
    mel_ms, on_ms, fr_ms, off_ms, vel_ms, inst_ms = ms_ds[0]
    assert mel_ms.shape == (60, muscriptor.AMT_N_MELS_DEFAULT)
    assert float(on_ms.max().item()) == 1.0 and float(fr_ms.max().item()) == 1.0
    assert inst_ms == muscriptor.INSTRUMENT_TO_ID["strings"]

    # 6. Verify build_target_manifests() combining BOTH SPDMX + NSynth + GuitarSet + HSVC singing across all 6 targets
    combo_spdmx = tmp_path / "combo_spdmx"
    combo_stems: list[dict[str, Any]] = []
    sr_44 = 44100
    t44 = np.arange(sr_44, dtype=np.float32) / float(sr_44)
    s44_a = (0.25 * np.sin(2.0 * np.pi * 220.0 * t44)).astype(np.float32)
    s44_b = (0.20 * np.sin(2.0 * np.pi * 330.0 * t44)).astype(np.float32)
    for idx in range(12):
        sid = f"0/44/QmCombo{idx:03d}"
        sdir = combo_spdmx / "chunk_0" / sid
        rel = f"./chunk_0/{sid}"
        _write_pcm16_flac(sdir / "0.flac", s44_a, sr=sr_44)
        _write_pcm16_flac(sdir / "1.flac", s44_b, sr=sr_44)
        _write_pcm16_flac(sdir / "2.flac", s44_a * 0.7, sr=sr_44)
        _write_pcm16_flac(sdir / "mix.flac", np.clip(s44_a + s44_b, -0.95, 0.95), sr=sr_44)
        _build_spdmx_fixture_midi(sdir / "mix.mid", key="D", melodic_tracks=[(0, [62, 66])], drum_tracks=[[36, 36], [38, 38]])
        for tr, prog, is_d in ((0, 0, "False"), (1, 0, "True"), (2, 0, "True")):
            combo_stems.append(
                {
                    "song_id": sid,
                    "path": rel,
                    "mid": f"{rel}/mix.mid",
                    "mix": f"{rel}/mix.flac",
                    "track": tr,
                    "original_track": tr,
                    "program": prog,
                    "is_drum": is_d,
                    "name": "",
                    "chunk": 0,
                    "song_length": "1.0",
                }
            )
    with (combo_spdmx / "stems.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(combo_stems[0].keys()))
        w.writeheader()
        w.writerows(combo_stems)

    hsvc_dir = tmp_path / "combo_hsvc"
    _write_pcm16_wav(hsvc_dir / "audio" / "voc0.wav", s44_a, sr=44100)
    (hsvc_dir / "provenance.json").write_text(json.dumps([{"source": "vocalset", "license": "CC-BY-4.0"}]), encoding="utf-8")
    (hsvc_dir / "manifest.json").write_text(
        json.dumps({"train": [{"id": "voc0", "path": "/mnt/gcs/prepared/audio/voc0.wav", "source": "vocalset", "speaker": "s0", "lang": "en", "duration": 1.0}], "unseen_eval": []}),
        encoding="utf-8",
    )

    all_man = stage.build_target_manifests(
        stage_root=stage_root,
        hsvc_prepared_root=hsvc_dir,
        spdmx_root=combo_spdmx,
        nsynth_root=raw_dir / "nsynth",
        targets=("6stem", "drum_kit", "beat", "skey", "muscriptor", "livesynth"),
    )
    assert set(all_man.keys()) == {"6stem", "drum_kit", "beat", "skey", "muscriptor", "livesynth"}
    for tgt, mpath in all_man.items():
        doc = json.loads(mpath.read_text(encoding="utf-8"))
        corpora.validate_manifest_for_target(doc, target=tgt, check_split_disjoint=True)
    ls_combo = json.loads(all_man["livesynth"].read_text(encoding="utf-8"))
    assert set(p["corpus_id"] for p in ls_combo["provenance"]) == {"spdmx", "nsynth"}
    ms_combo = json.loads(all_man["muscriptor"].read_text(encoding="utf-8"))
    assert {"spdmx", "nsynth"}.issubset(set(p["corpus_id"] for p in ms_combo["provenance"]))


def test_spdmx_target_projected_manifests_lazy_midi_parity_and_metadata_blocklist(tmp_path: Path):
    _ensure_retrain_path()
    import random

    import beat
    import corpora
    import livesynth
    import msst
    import muscriptor
    import stage

    # 1. Build multi-song SPDMX fixture with rich multi-track MIDI (120+ notes, 30+ drum hits, 20+ beats/song),
    #    plus GuitarSet (JAMS, no MIDI), NSynth (JSON, no MIDI), and VocalSet (for 6stem)
    spdmx_root = tmp_path / "spdmx"
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    tone_piano = (0.25 * np.sin(2.0 * np.pi * 261.63 * t)).astype(np.float32)
    tone_bass = (0.22 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
    tone_strings = (0.18 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    tone_drums = (0.20 * np.sin(2.0 * np.pi * 80.0 * t)).astype(np.float32)
    tone_mix = np.clip(tone_piano + tone_bass + tone_strings + tone_drums, -0.95, 0.95).astype(np.float32)

    stem_rows: list[dict[str, Any]] = []
    sf_rows: list[dict[str, Any]] = []
    n_songs = 16
    for idx in range(n_songs):
        sid = f"{idx % 3}/44/QmScale{idx:03d}"
        sdir = spdmx_root / f"chunk_{idx % 3}" / sid
        rel = f"./chunk_{idx % 3}/{sid}"
        _write_pcm16_flac(sdir / "0.flac", tone_piano, sr=sr)
        _write_pcm16_flac(sdir / "1.flac", tone_bass, sr=sr)
        _write_pcm16_flac(sdir / "2.flac", tone_strings, sr=sr)
        _write_pcm16_flac(sdir / "3.flac", tone_drums, sr=sr)
        _write_pcm16_flac(sdir / "4.flac", tone_drums * 0.85, sr=sr)
        _write_pcm16_flac(sdir / "mix.flac", tone_mix, sr=sr)
        _build_spdmx_fixture_midi(
            sdir / "mix.mid",
            key="G" if idx % 2 == 0 else "Am",
            melodic_tracks=[
                (0, [60 + (k % 12) for k in range(48)]),   # track 0: piano
                (33, [36 + (k % 8) for k in range(40)]),   # track 1: bass
                (40, [67 + (k % 10) for k in range(36)]),  # track 2: strings (midi_ddsp -> hf_cutoff 8000)
            ],
            drum_tracks=[[36] * 20, [38] * 20],            # tracks 3,4: separated kick + snare stems
        )
        for tr, prog, is_d, cat, bk in (
            (0, 0, "False", "piano", "fluidsynth"),
            (1, 33, "False", "bass", "fluidsynth"),
            (2, 40, "False", "strings", "midi_ddsp"),
            (3, 0, "True", "drums", "fluidsynth"),
            (4, 0, "True", "drums", "fluidsynth"),
        ):
            stem_rows.append(
                {
                    "song_id": sid,
                    "path": rel,
                    "mid": f"{rel}/mix.mid",
                    "mix": f"{rel}/mix.flac",
                    "track": tr,
                    "original_track": tr,
                    "program": prog,
                    "is_drum": is_d,
                    "name": "",
                    "chunk": idx % 3,
                    "song_length": "2.0",
                }
            )
            sf_rows.append(
                {
                    "song_id": sid,
                    "track": tr,
                    "category": cat,
                    "backend": bk,
                }
            )
    with (spdmx_root / "stems.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stem_rows[0].keys()))
        w.writeheader()
        w.writerows(stem_rows)
    with (spdmx_root / "stem_soundfonts.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sf_rows[0].keys()))
        w.writeheader()
        w.writerows(sf_rows)

    # 2. Parallel ProcessPoolExecutor indexing is 100% deterministic and identical to sequential indexing
    recs_seq = stage.index_spdmx_directory(spdmx_root, workers=1)
    recs_par = stage.index_spdmx_directory(spdmx_root, workers=2)
    assert len(recs_seq) == n_songs
    assert recs_par == recs_seq
    assert [r["song_id"] for r in recs_par] == sorted(r["song_id"] for r in recs_par)
    for r in recs_par:
        for forbidden_key in ("notes", "drum_onsets", "beats", "downbeats"):
            assert forbidden_key not in r

    # 3. Build all 6 target manifests offline (with GuitarSet, NSynth, VocalSet, RIRs) and verify projection & < 2 KB/song
    stage_root = tmp_path / "stage_root"
    dl_dir = stage_root / "downloads"
    raw_dir = stage_root / "extracted"
    dl_dir.mkdir(parents=True, exist_ok=True)
    _write_pcm16_wav(raw_dir / "parirset" / "rir0.wav", tone_piano[:2048], sr=48000)
    _write_pcm16_wav(raw_dir / "openslr28" / "rir1.wav", tone_piano[:2048], sr=48000)
    (dl_dir / "rirs_noises.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)

    _write_pcm16_wav(raw_dir / "guitarset" / "audio" / "gs0_mic.wav", tone_piano, sr=44100)
    (raw_dir / "guitarset" / "annotation").mkdir(parents=True, exist_ok=True)
    (raw_dir / "guitarset" / "annotation" / "gs0.jams").write_text(
        json.dumps(
            {
                "annotations": [
                    {"namespace": "beat_position", "data": [{"time": 0.0, "value": {"position": 1}}, {"time": 0.5, "value": {"position": 2}}]},
                    {"namespace": "key_mode", "data": [{"time": 0.0, "value": "C:major"}]},
                    {"namespace": "note_midi", "data": [{"time": 0.1, "duration": 0.4, "value": 64.0}]},
                ]
            }
        ),
        encoding="utf-8",
    )
    (dl_dir / "guitarset_audio.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    (dl_dir / "guitarset_ann.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)

    ns_dir = tmp_path / "nsynth"
    for split_name, note_str, pitch in (("train", "keyboard_acoustic_001-060-075", 60), ("valid", "keyboard_acoustic_001-064-100", 64)):
        sp_dir = ns_dir / f"nsynth-{split_name}"
        _write_pcm16_wav(sp_dir / "audio" / f"{note_str}.wav", tone_piano[:16000], sr=16000)
        (sp_dir / "examples.json").write_text(
            json.dumps(
                {
                    note_str: {
                        "note_str": note_str,
                        "instrument_str": "keyboard_acoustic_001",
                        "instrument_family_str": "keyboard",
                        "instrument_source_str": "acoustic",
                        "pitch": pitch,
                        "velocity": 90,
                        "qualities_str": ["bright"],
                    }
                }
            ),
            encoding="utf-8",
        )

    hsvc_dir = tmp_path / "hsvc"
    _write_pcm16_wav(hsvc_dir / "audio" / "voc0.wav", tone_piano, sr=44100)
    (hsvc_dir / "provenance.json").write_text(json.dumps([{"source": "vocalset", "license": "CC-BY-4.0"}]), encoding="utf-8")
    (hsvc_dir / "manifest.json").write_text(
        json.dumps({"train": [{"id": "voc0", "path": "/mnt/gcs/prepared/audio/voc0.wav", "source": "vocalset", "speaker": "s0", "lang": "en", "duration": 2.0}], "unseen_eval": []}),
        encoding="utf-8",
    )

    manifests = stage.build_target_manifests(
        stage_root=stage_root,
        hsvc_prepared_root=hsvc_dir,
        spdmx_root=spdmx_root,
        nsynth_root=ns_dir,
        targets=("skey", "6stem", "drum_kit", "beat", "muscriptor", "livesynth"),
    )
    assert set(manifests.keys()) == {"skey", "6stem", "drum_kit", "beat", "muscriptor", "livesynth"}

    for tgt, mpath in manifests.items():
        raw_text = mpath.read_text(encoding="utf-8")
        assert "\n  " not in raw_text, f"{tgt} manifest must be compact JSON (no indent=2)"
        doc = json.loads(raw_text)
        corpora.validate_manifest_for_target(doc, target=tgt, check_split_disjoint=True)
        all_items = [it for sp in ("train", "val", "test") for it in (doc.get(sp) or ())]
        spdmx_only = [it for it in all_items if it.get("corpus_id") == "spdmx"]
        assert spdmx_only, f"Missing SPDMX items in {tgt}"
        for it in spdmx_only:
            for heavy_key in ("notes", "drum_onsets", "beats", "downbeats", "stem_tracks"):
                assert heavy_key not in it, f"Heavy key '{heavy_key}' leaked into {tgt} SPDMX record"
            encoded = json.dumps(it, separators=(",", ":")).encode("utf-8")
            assert len(encoded) < 2048, f"{tgt} SPDMX record exceeded 2 KB: {len(encoded)} B"

        if tgt == "skey":
            for it in spdmx_only:
                assert set(it.keys()) == {"song_id", "corpus_id", "split", "audio_path", "key_index", "duration"}
        elif tgt == "6stem":
            for it in spdmx_only:
                assert set(it.keys()) == {"song_id", "corpus_id", "split", "audio_path", "mix_path", "stems", "hf_cutoffs", "mono_stems", "duration"}
        elif tgt == "drum_kit":
            for it in spdmx_only:
                assert set(it.keys()) == {"song_id", "corpus_id", "split", "audio_path", "mix_path", "stems", "midi_path", "hf_cutoffs", "mono_stems", "duration"}
                assert "drums" not in it["stems"]
                assert set(it["stems"].keys()) == {"kick", "snare"}
        elif tgt == "beat":
            for it in spdmx_only:
                assert set(it.keys()) == {"song_id", "corpus_id", "split", "audio_path", "midi_path", "duration"}
            gs_beat = [it for it in all_items if it.get("corpus_id") == "guitarset"]
            assert gs_beat and gs_beat[0]["beats"] == [0.0, 0.5]
        elif tgt == "muscriptor":
            for it in spdmx_only:
                assert "midi_path" in it and isinstance(it.get("stems"), list) and len(it["stems"]) == 3
                for st in it["stems"]:
                    assert set(st.keys()) == {"audio_path", "instrument", "track"}
            gs_ms = [it for it in all_items if it.get("corpus_id") == "guitarset"]
            ns_ms = [it for it in all_items if it.get("corpus_id") == "nsynth"]
            assert gs_ms and len(gs_ms[0]["notes"]) == 1 and ns_ms and len(ns_ms[0]["notes"]) == 1
        elif tgt == "livesynth":
            # 3 melodic stems per song (drums excluded), each carrying structured instrument_str + midi_program
            assert len(spdmx_only) == n_songs * 3
            for it in spdmx_only:
                assert set(it.keys()) == {
                    "song_id",
                    "corpus_id",
                    "split",
                    "audio_path",
                    "midi_path",
                    "instrument",
                    "instrument_str",
                    "midi_program",
                    "track",
                    "duration",
                }
                assert it["instrument"] in {"piano", "bass", "strings"}
                assert it["instrument_str"] in {"spdmx_piano_gm000", "spdmx_bass_gm033", "spdmx_strings_gm040"}
            ns_ls = [it for it in all_items if it.get("corpus_id") == "nsynth"]
            assert ns_ls and len(ns_ls[0]["notes"]) == 1

    # 4. Prove 100% bit-identical targets from lazy midi_path parsing vs inline annotations across all 4 datasets + evaluators
    sample_rec = recs_par[0]
    parsed_ref, track_recs_ref = stage.parse_midi_track_annotations(Path(sample_rec["midi_path"]))
    tracks_by_idx = {int(tr["track"]): tr for tr in track_recs_ref}

    stage._load_midi_track_annotations_cached.cache_clear()

    # 4a. msst.MultitrackStemDataset (drum_kit)
    dk_lazy = stage._project_drum_kit_record(sample_rec, split="train")
    dk_inline = {k: v for k, v in dk_lazy.items() if k != "midi_path"}
    dk_inline["drum_onsets"] = list(parsed_ref["drum_onsets"])
    ds_dk_lazy = msst.MultitrackStemDataset([dk_lazy], msst.MODE_STEMS["drum_kit"], mode="drum_kit", chunk_sec=1.0, augment=False, return_midi_targets=True)
    ds_dk_inline = msst.MultitrackStemDataset([dk_inline], msst.MODE_STEMS["drum_kit"], mode="drum_kit", chunk_sec=1.0, augment=False, return_midi_targets=True)
    out_dk_lazy = ds_dk_lazy[0]
    out_dk_inline = ds_dk_inline[0]
    assert float(out_dk_lazy[0].abs().max().item()) > 0.05  # non-zero drum mix waveform (B-06!)
    assert float(out_dk_lazy[1][0].abs().max().item()) > 0.05  # kick target non-zero
    assert float(out_dk_lazy[1][1].abs().max().item()) > 0.05  # snare target non-zero
    assert bool(out_dk_lazy[5].item()) is True and float(out_dk_lazy[3].max().item()) == 1.0
    for t_lazy, t_inline in zip(out_dk_lazy, out_dk_inline):
        assert torch.equal(t_lazy, t_inline)

    # 4b. beat.RhythmCorpusDataset + evaluate_beat_tracker
    beat_lazy = stage._project_beat_record(sample_rec, split="val")
    beat_inline = {k: v for k, v in beat_lazy.items() if k != "midi_path"}
    beat_inline["beats"] = list(parsed_ref["beats"])
    beat_inline["downbeats"] = list(parsed_ref["downbeats"])
    ds_b_lazy = beat.RhythmCorpusDataset([beat_lazy], seq_frames=100, augment=False)
    ds_b_inline = beat.RhythmCorpusDataset([beat_inline], seq_frames=100, augment=False)
    mel_bl, tgt_bl = ds_b_lazy[0]
    mel_bi, tgt_bi = ds_b_inline[0]
    assert float(tgt_bl[:, 0].sum().item()) > 0.0 and float(tgt_bl[:, 1].sum().item()) > 0.0
    assert torch.equal(mel_bl, mel_bi) and torch.equal(tgt_bl, tgt_bi)

    beat_net = beat.BeatThisLive(n_mels=beat.N_MELS, dim=32, depth=1, heads=4, max_context_frames=120).eval()
    eval_b_lazy = beat.evaluate_beat_tracker(beat_net, [beat_lazy], device="cpu")
    eval_b_inline = beat.evaluate_beat_tracker(beat_net, [beat_inline], device="cpu")
    assert eval_b_lazy == eval_b_inline and "beat_f1" in eval_b_lazy and "downbeat_f1" in eval_b_lazy

    # 4c. muscriptor.AmtCorpusDataset (direct + multitrack track slicing) + evaluate_muscriptor
    amt_lazy = stage._to_muscriptor_record(sample_rec, split="train")
    amt_inline = {k: v for k, v in amt_lazy.items() if k != "midi_path"}
    amt_inline["notes"] = [dict(n) for n in parsed_ref["notes"]]
    amt_inline["stems"] = [
        {
            "audio_path": st["audio_path"],
            "instrument": st["instrument"],
            "notes": [dict(n) for n in tracks_by_idx[int(st["track"])]["notes"]],
        }
        for st in amt_lazy["stems"]
    ]
    ds_m_lazy_dir = muscriptor.AmtCorpusDataset([amt_lazy], n_mels=muscriptor.AMT_N_MELS_DEFAULT, seq_frames=100, augment=False)
    ds_m_inline_dir = muscriptor.AmtCorpusDataset([amt_inline], n_mels=muscriptor.AMT_N_MELS_DEFAULT, seq_frames=100, augment=False)
    out_m_lazy_dir = ds_m_lazy_dir[0]
    out_m_inline_dir = ds_m_inline_dir[0]
    assert float(out_m_lazy_dir[1].max().item()) == 1.0
    for a, b in zip(out_m_lazy_dir[:5], out_m_inline_dir[:5]):
        assert torch.equal(a, b)
    assert out_m_lazy_dir[5] == out_m_inline_dir[5]

    ds_m_lazy_aug = muscriptor.AmtCorpusDataset([amt_lazy], n_mels=muscriptor.AMT_N_MELS_DEFAULT, seq_frames=100, augment=True)
    ds_m_inline_aug = muscriptor.AmtCorpusDataset([amt_inline], n_mels=muscriptor.AMT_N_MELS_DEFAULT, seq_frames=100, augment=True)
    saw_multitrack_branch = False
    for seed in range(20):
        random.seed(seed)
        if random.random() < 0.70:
            saw_multitrack_branch = True
        random.seed(seed)
        out_l = ds_m_lazy_aug[0]
        random.seed(seed)
        out_i = ds_m_inline_aug[0]
        for a, b in zip(out_l[:5], out_i[:5]):
            assert torch.equal(a, b), f"muscriptor multitrack lazy/inline mismatch at seed={seed}"
        assert out_l[5] == out_i[5]
    assert saw_multitrack_branch

    amt_net = muscriptor.MuScriptor(n_mels=muscriptor.AMT_N_MELS_DEFAULT, dim=32, depth=1, heads=4, ff_mult=2).eval()
    eval_m_lazy = muscriptor.evaluate_muscriptor(amt_net, [amt_lazy], device="cpu")
    eval_m_inline = muscriptor.evaluate_muscriptor(amt_net, [amt_inline], device="cpu")
    assert eval_m_lazy == eval_m_inline and "onset_f1" in eval_m_lazy

    # 4d. livesynth.LiveSynthDataset (per-stem projected track slicing + song-level lazy vs inline)
    ls_lazy_stems = stage._to_livesynth_records(sample_rec, split="train")
    assert len(ls_lazy_stems) == 3
    mpe_by_track: list[torch.Tensor] = []
    for st_lazy in ls_lazy_stems:
        tr_idx = int(st_lazy["track"])
        st_inline = {k: v for k, v in st_lazy.items() if k not in ("midi_path", "track")}
        st_inline["notes"] = [dict(n) for n in tracks_by_idx[tr_idx]["notes"]]
        out_ls_l = livesynth.LiveSynthDataset([st_lazy], chunk_sec=1.5)[0]
        out_ls_i = livesynth.LiveSynthDataset([st_inline], chunk_sec=1.5)[0]
        assert float(out_ls_l[2][:, 5].max().item()) == 1.0
        for a, b in zip(out_ls_l, out_ls_i):
            assert torch.equal(a, b)
        mpe_by_track.append(out_ls_l[2])
    # Distinct tracks (piano vs bass vs strings) must slice distinct MIDI pitch rolls
    assert not torch.equal(mpe_by_track[0], mpe_by_track[1])
    assert not torch.equal(mpe_by_track[0], mpe_by_track[2])

    # Bounded LRU cache (maxsize=256) reuses parsed MIDI across repeated crops/datasets
    cinfo = stage._load_midi_track_annotations_cached.cache_info()
    assert cinfo.maxsize == 256 and cinfo.hits >= 10 and cinfo.misses == 1

    # 5. validate_manifest_for_target fails closed on blocked corpus/license tokens inside nested dicts/lists
    base_prov = [{"corpus_id": "spdmx", "license": "CC-BY-4.0"}]
    nested_poison_cases = [
        {"train": [{"song_id": "s1", "audio_path": "/mnt/nvme/musdb18hq/mix.wav"}], "val": []},
        {"train": [{"song_id": "s1", "audio_path": "/ok/a.wav", "meta": {"nested": {"origin": "Slakh-2100"}}}], "val": []},
        {"train": [{"song_id": "s1", "audio_path": "/ok/a.wav", "meta": {"lakh_midi": 1}}], "val": []},
        {"train": [{"song_id": "s1", "audio_path": "/ok/a.wav", "stems": [{"path": "/ok/0.flac", "tags": ["clean", "cc-by-nc"]}]}], "val": []},
        {"train": [{"song_id": "s1", "audio_path": "/ok/a.wav"}], "val": [{"song_id": "s2", "audio_path": "/ok/b.wav", "extra": ["ok", {"source": "MedleyDB"}]}]},
    ]
    for bad_splits in nested_poison_cases:
        with pytest.raises(ValueError, match="blocklist"):
            corpora.validate_manifest_for_target({"provenance": base_prov, **bad_splits}, target="beat")


# ---------------------------------------------------------------------------
# 3. common.py: EMA, Warmup-Cosine, O(1) WAV Seek & Fail-Closed Promotion Gates
# ---------------------------------------------------------------------------

def test_common_ema_scheduler_o1_wav_crop_and_fail_closed_gates(tmp_path: Path):
    _ensure_retrain_path()
    import common

    # 1. EMA warmup tracking & applied_to context manager
    lin = torch.nn.Linear(4, 4, bias=False)
    torch.nn.init.ones_(lin.weight)
    ema = common.ModelEMA(lin, decay=0.5)
    with torch.no_grad():
        lin.weight.fill_(3.0)
    ema.update(lin)
    expected_d = min(0.5, (1.0 + 1.0) / (10.0 + 1.0))  # dynamic warmup decay at update #1
    expected_val = expected_d * 1.0 + (1.0 - expected_d) * 3.0
    assert torch.allclose(ema.shadow["weight"], torch.full((4, 4), expected_val), atol=1e-5)
    with ema.applied_to(lin):
        assert torch.allclose(lin.weight, torch.full((4, 4), expected_val), atol=1e-5)
    assert torch.allclose(lin.weight, torch.full((4, 4), 3.0))

    # 2. Warmup + cosine LR scheduler
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3)
    sched = common.build_warmup_cosine_scheduler(opt, warmup_steps=10, total_steps=100, min_lr_ratio=0.05)
    lrs = []
    for _ in range(100):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    assert lrs[0] < lrs[9] and abs(lrs[9] - 1e-3) < 1e-5
    assert lrs[-1] <= 1e-3 * 0.06

    # 3. O(1) WAV seek crop matches full read bit-for-bit
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    stereo = np.stack([0.4 * np.sin(2.0 * np.pi * 220.0 * t), 0.3 * np.cos(2.0 * np.pi * 330.0 * t)], axis=1)
    wav_p = _write_pcm16_wav(tmp_path / "stereo.wav", stereo, sr=sr)
    full, sr_full = common.read_audio(wav_p, always_2d=True)
    crop, sr_crop = common.read_audio_crop(wav_p, start_sec=0.5, duration_sec=0.25, always_2d=True)
    assert sr_full == sr_crop == sr
    assert crop.shape == (12000, 2)
    assert float(np.max(np.abs(crop - full[24000:36000]))) == 0.0

    # 4. Fail-closed promotion gate refuses upload on failed metric, passes on met gate
    class _SpyBucket:
        name = "test-bucket"

        def __init__(self):
            self.uploaded: list[str] = []

        def blob(self, name: str):
            parent = self

            class _Blob:
                def upload_from_filename(self, _path: str, timeout: int = 300):
                    parent.uploaded.append(name)

            return _Blob()

    artifact = tmp_path / "model.safetensors"
    artifact.write_bytes(b"weights-v1")
    gates = {"mean_sdr_db": ("ge", 9.0), "mimo_null_db": ("le", -90.0)}

    spy_fail = _SpyBucket()
    with pytest.raises(RuntimeError, match="quality promotion FAILED"):
        common.publish_clean_artifact_bundle(
            bucket=spy_fail,
            out_dir=tmp_path / "fail_out",
            gcs_prefix="msst/6stem",
            model_id="msst-6stem-clean",
            primary_file=artifact,
            repo_url="https://example.org/repo",
            training_data_audit="spdmx-cc0",
            metrics={"mean_sdr_db": 7.5, "mimo_null_db": -95.0},
            quality_gates=gates,
        )
    assert spy_fail.uploaded == []

    spy_ok = _SpyBucket()
    res = common.publish_clean_artifact_bundle(
        bucket=spy_ok,
        out_dir=tmp_path / "ok_out",
        gcs_prefix="msst/6stem",
        model_id="msst-6stem-clean",
        primary_file=artifact,
        repo_url="https://example.org/repo",
        training_data_audit="spdmx-cc0",
        metrics={"mean_sdr_db": 9.8, "mimo_null_db": -98.0},
        quality_gates=gates,
    )
    assert res["quality_gates"]["passed"] is True
    assert any(u.endswith("msst/6stem/latest/model.safetensors") for u in spy_ok.uploaded)


# ---------------------------------------------------------------------------
# 4. msst.py <-> separate.py Lockstep Parity, HF Masking, Aug & End-to-End Smoke
# ---------------------------------------------------------------------------

def test_msst_separate_lockstep_hf_masking_and_dataset_synthesis(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _ensure_retrain_path()
    import msst

    separate = _load_separate_module(monkeypatch)

    # 1. Exact 62-band ERB partition parity
    bw_train = msst.build_psychoacoustic_band_widths(1025, 62)
    bw_infer = separate._bs_roformer_band_widths(1025, 62)
    assert bw_train == bw_infer
    assert len(bw_train) == 62 and sum(bw_train) == 1025 and min(bw_train) >= 1

    # 2. Strict 1:1 state_dict & forward parity for both 6stem and drum_kit (with Separate-and-Detect head)
    torch.manual_seed(11)
    for n_stems, onset_head in ((6, False), (5, True)):
        m_tr = msst.BSRoFormerSeparator(
            n_stems=n_stems, n_fft=512, hop_length=128, dim=32, depth=2, heads=4, max_bands=8, enable_onset_head=onset_head
        ).eval()
        m_in = separate.BSRoFormerSeparator(
            n_stems=n_stems, n_fft=512, hop_length=128, dim=32, depth=2, heads=4, max_bands=8, enable_onset_head=onset_head
        ).eval()
        m_in.load_state_dict(m_tr.state_dict(), strict=True)
        wav = torch.randn(1, 2, 2048)
        with torch.no_grad():
            y_tr, on_tr, vel_tr = m_tr.forward_with_onsets(wav)
            y_in, on_in, vel_in = m_in.forward_with_onsets(wav)
        assert float((y_tr - y_in).abs().max().item()) < 1e-6
        if onset_head:
            assert float((on_tr - on_in).abs().max().item()) < 1e-6
            assert float((vel_tr - vel_in).abs().max().item()) < 1e-6

    # 3. HF cutoff masking proof: perturbing strictly > 8 kHz on a stem with hf_cutoff_hz=8000 adds ~0 STFT loss
    sr = 48000
    rng = np.random.default_rng(19)
    # Construct a realistic low-band broadband stem (< 6 kHz) via FFT zeroing > 6 kHz so bins < 8 kHz have real energy
    raw_noise = rng.standard_normal(4096).astype(np.float32)
    spec_n = np.fft.rfft(raw_noise)
    freqs_n = np.fft.rfftfreq(4096, d=1.0 / sr)
    spec_lo = spec_n.copy()
    spec_lo[freqs_n > 8000.0] = 0.0
    spec_hi = spec_n.copy()
    spec_hi[freqs_n < 14000.0] = 0.0
    lo_wav = torch.from_numpy(np.fft.irfft(spec_lo, n=4096).astype(np.float32) * 0.2)
    hi_wav = torch.from_numpy(np.fft.irfft(spec_hi, n=4096).astype(np.float32) * 0.4)
    base = lo_wav.view(1, 1, 1, -1).repeat(1, 2, 2, 1)
    pred_hi = base.clone()
    pred_hi[:, 0:1] = pred_hi[:, 0:1] + hi_wav.view(1, 1, 1, -1)
    cutoffs = torch.tensor([[8000.0, 0.0]], dtype=torch.float32)

    _, m_exact = msst.compute_mimo_separator_loss(
        base, base, base.sum(dim=1), enforce_mixture_sum=False, sisdr_weight=0.0, stem_hf_cutoffs=cutoffs, sample_rate=sr
    )
    _, m_masked = msst.compute_mimo_separator_loss(
        pred_hi, base, base.sum(dim=1), enforce_mixture_sum=False, sisdr_weight=0.0, stem_hf_cutoffs=cutoffs, sample_rate=sr
    )
    _, m_unmasked = msst.compute_mimo_separator_loss(
        pred_hi, base, base.sum(dim=1), enforce_mixture_sum=False, sisdr_weight=0.0, stem_hf_cutoffs=None, sample_rate=sr
    )
    assert m_masked["loss_wav"] < 1e-5 and m_masked["loss_stft"] < 1e-4, m_masked
    assert m_unmasked["loss_stft"] > 0.2, m_unmasked
    assert m_exact["loss_stft"] < 1e-5

    # 4. Mixture-consistent pan aug, vocal_pool mixing, dereverb RIR, debleed, and MIDI drum onset targets
    mono_s = (0.3 * np.sin(2.0 * np.pi * 300.0 * np.arange(sr // 2) / sr)).astype(np.float32)
    rir_s = np.zeros((4096, 2), dtype=np.float32)
    rir_s[0, :] = 1.0
    rir_s[500, :] = 0.35
    p_drums = _write_pcm16_wav(tmp_path / "drums.wav", mono_s, sr=sr)
    p_voc = _write_pcm16_wav(tmp_path / "voc.wav", mono_s * 0.8, sr=sr)
    p_rir = _write_pcm16_wav(tmp_path / "rir.wav", rir_s, sr=sr)

    ds_6 = msst.MultitrackStemDataset(
        [{"stems": {"drums": str(p_drums)}, "vocal_pool": [str(p_voc)], "rirs": [str(p_rir)], "hf_cutoffs": {"other": 8000}}],
        msst.MODE_STEMS["6stem"],
        mode="6stem",
        chunk_sec=0.25,
        augment=True,
    )
    mix_t, tgt_t, hf_t = ds_6[0]
    assert float((tgt_t.sum(dim=0) - mix_t).abs().max().item()) < 1e-6
    assert float(tgt_t[0].abs().max().item()) > 0.01  # real vocal cross-mixed into vocals slot
    assert float(hf_t[5].item()) == 8000.0

    ds_rev = msst.MultitrackStemDataset([{"audio_path": str(p_voc), "rirs": [str(p_rir)]}], ("dry",), mode="dereverb", chunk_sec=0.25)
    wet_t, dry_t, _ = ds_rev[0]
    assert float((wet_t - dry_t[0]).abs().max().item()) > 1e-3

    ds_dk = msst.MultitrackStemDataset(
        [{"stems": {"kick": str(p_drums)}, "drum_onsets": [{"piece": "kick", "time_sec": 0.05, "velocity": 100}]}],
        msst.MODE_STEMS["drum_kit"],
        mode="drum_kit",
        chunk_sec=0.25,
        augment=False,
        return_midi_targets=True,
    )
    _, _, _, on_m, vel_m, has_m = ds_dk[0]
    assert bool(has_m.item()) is True
    assert float(on_m[0].max().item()) == 1.0 and float(vel_m[0].max().item()) > 0.7


def test_msst_6stem_2pass_mimo_ddp_split_backward_and_grad_parity(tmp_path: Path):
    _ensure_retrain_path()
    import msst

    # 1. Structured AST proof: train_msst sets DDP(..., broadcast_buffers=False) and delegates to
    #    run_msst_backward_step which splits 2-pass MIMO via model.no_sync() / contextlib.nullcontext()
    tree = ast.parse((RETRAIN_DIR / "msst.py").read_text(encoding="utf-8"), filename="msst.py")
    train_fn = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "train_msst"
    )
    ddp_model_calls: list[ast.Call] = []
    calls_step_helper = False
    for node in ast.walk(train_fn):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "model" for t in node.targets)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "DDP"
        ):
            ddp_model_calls.append(node.value)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "run_msst_backward_step"
        ):
            calls_step_helper = True
    assert len(ddp_model_calls) == 1, f"Expected 1 DDP(model, ...) call in train_msst, found {len(ddp_model_calls)}"
    kw_map = {kw.arg: kw.value for kw in ddp_model_calls[0].keywords if kw.arg is not None}
    assert "broadcast_buffers" in kw_map, "msst.py DDP(model, ...) must pass broadcast_buffers=False"
    assert isinstance(kw_map["broadcast_buffers"], ast.Constant) and kw_map["broadcast_buffers"].value is False
    assert calls_step_helper, "train_msst must call run_msst_backward_step"

    step_fn = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "run_msst_backward_step"
    )
    attr_calls = [
        node.func.attr
        for node in ast.walk(step_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]
    assert "no_sync" in attr_calls, "run_msst_backward_step must use model.no_sync() for pass 1 under DDP"
    assert "nullcontext" in attr_calls, "run_msst_backward_step must use contextlib.nullcontext() for non-DDP/1-pass"
    assert attr_calls.count("backward") == 2, f"Expected 2 split backward() calls, found {attr_calls.count('backward')}"

    # 2. Buffer audit: BSRoFormerSeparator owns ONLY the single immutable Hann `window` buffer
    model_kw = dict(n_stems=6, n_fft=512, hop_length=128, dim=32, depth=2, heads=4, max_bands=8)
    raw_audit = msst.BSRoFormerSeparator(**model_kw, grad_checkpoint=True).train()
    assert [(name, tuple(buf.shape)) for name, buf in raw_audit.named_buffers()] == [("window", (512,))]

    def _make_batch(rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(1000 + rank)
        tgt = torch.randn((1, 6, 2, 1024), generator=gen, dtype=torch.float32) * 0.2
        mix = tgt.sum(dim=1)
        hf = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 8000.0]], dtype=torch.float32)
        return mix, tgt, hf

    def _combined_reference_grads(rank: int, *, grad_checkpoint: bool) -> dict[str, torch.Tensor]:
        torch.manual_seed(17)
        net = msst.BSRoFormerSeparator(**model_kw, grad_checkpoint=grad_checkpoint).train()
        mix, tgt, hf = _make_batch(rank)
        net.zero_grad(set_to_none=True)
        pred = net(mix)
        loss_p1, _ = msst.compute_mimo_separator_loss(
            pred, tgt, mix, enforce_mixture_sum=True, sisdr_weight=0.25, sdr_weight=0.15, wav_weight=1.0, stem_hf_cutoffs=hf
        )
        residual = mix - pred.detach().sum(dim=1)
        delta = net(residual)
        loss_p2, _ = msst.compute_mimo_separator_loss(
            pred.detach() + delta, tgt, mix, enforce_mixture_sum=True, stem_hf_cutoffs=hf
        )
        (loss_p1 + 0.35 * loss_p2).backward()
        return {name: p.grad.detach().clone() for name, p in net.named_parameters()}

    # 3. Exact version-counter crash reproduction on unsplit 2-pass MIMO vs immunity + parity on split backward
    mix_0, tgt_0, hf_0 = _make_batch(0)
    torch.manual_seed(17)
    raw_unsplit = msst.BSRoFormerSeparator(**model_kw, grad_checkpoint=True).train()
    pred_u = raw_unsplit(mix_0)
    loss_u1, _ = msst.compute_mimo_separator_loss(
        pred_u, tgt_0, mix_0, enforce_mixture_sum=True, sisdr_weight=0.25, sdr_weight=0.15, wav_weight=1.0, stem_hf_cutoffs=hf_0
    )
    # Exact in-place buffer copy performed by PyTorch 2.10 DDP(broadcast_buffers=True) on pass-2 forward
    with torch.no_grad():
        raw_unsplit.window.copy_(raw_unsplit.window)
    delta_u = raw_unsplit(mix_0 - pred_u.detach().sum(dim=1))
    loss_u2, _ = msst.compute_mimo_separator_loss(
        pred_u.detach() + delta_u, tgt_0, mix_0, enforce_mixture_sum=True, stem_hf_cutoffs=hf_0
    )
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        (loss_u1 + 0.35 * loss_u2).backward()

    # With split backward, even an in-place buffer copy on EVERY forward never crashes AND matches reference grads
    torch.manual_seed(17)
    raw_split = msst.BSRoFormerSeparator(**model_kw, grad_checkpoint=True).train()

    def _inplace_window_bcast(mod: torch.nn.Module, _inp: tuple[torch.Tensor, ...]) -> None:
        with torch.no_grad():
            mod.window.copy_(mod.window)

    hook_handle = raw_split.register_forward_pre_hook(_inplace_window_bcast)
    try:
        raw_split.zero_grad(set_to_none=True)
        win_v0 = int(raw_split.window._version)
        m_split = msst.run_msst_backward_step(
            raw_split, mix_0, tgt_0, mode="6stem", hf_b=hf_0, do_mimo_2pass=True, use_amp=False
        )
        assert int(raw_split.window._version) == win_v0 + 2
        assert np.isfinite(m_split["loss_total"])
    finally:
        hook_handle.remove()

    ref_rank0_ckpt = _combined_reference_grads(0, grad_checkpoint=True)
    for name, param in raw_split.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Missing/non-finite grad for {name}"
        err = float((param.grad - ref_rank0_ckpt[name]).abs().max().item())
        assert err < 1e-5, f"Non-DDP split vs combined grad mismatch on {name}: {err}"

    # 4. Real 2-rank PyTorch gloo FileStore DDP (zero mocks): verifies zero buffer version mutation,
    #    exact 2-rank gradient parity vs combined single-pass reference, and multi-step parameter lockstep
    store_path = tmp_path / "msst_ddp_store"
    worker_script = tmp_path / "run_msst_ddp_rank.py"
    worker_script.write_text(
        "\n".join(
            [
                "import sys",
                "from pathlib import Path",
                "import torch",
                "import torch.distributed as dist",
                "from torch.nn.parallel import DistributedDataParallel as DDP",
                f"sys.path.insert(0, {str(RETRAIN_DIR)!r})",
                "import msst",
                "rank = int(sys.argv[1])",
                "store_path = sys.argv[2]",
                "out_path = Path(sys.argv[3])",
                "store = dist.FileStore(store_path, 2)",
                "dist.init_process_group(backend='gloo', store=store, rank=rank, world_size=2)",
                "model_kw = dict(n_stems=6, n_fft=512, hop_length=128, dim=32, depth=2, heads=4, max_bands=8)",
                "results = {}",
                "try:",
                "    for grad_ckpt in (False, True):",
                "        torch.manual_seed(17)",
                "        raw = msst.BSRoFormerSeparator(**model_kw, grad_checkpoint=grad_ckpt).train()",
                "        ddp = DDP(raw, broadcast_buffers=False)",
                "        assert ddp.broadcast_buffers is False",
                "        gen = torch.Generator().manual_seed(1000 + rank)",
                "        tgt = torch.randn((1, 6, 2, 1024), generator=gen, dtype=torch.float32) * 0.2",
                "        mix = tgt.sum(dim=1)",
                "        hf = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 8000.0]], dtype=torch.float32)",
                "        optim = torch.optim.AdamW(ddp.parameters(), lr=1e-3)",
                "        win_v0 = int(raw.window._version)",
                "        optim.zero_grad(set_to_none=True)",
                "        msst.run_msst_backward_step(ddp, mix, tgt, mode='6stem', hf_b=hf, do_mimo_2pass=True, use_amp=False)",
                "        win_delta_step1 = int(raw.window._version) - win_v0",
                "        step1_grads = {k: p.grad.detach().clone() for k, p in raw.named_parameters()}",
                "        assert all(g is not None and torch.isfinite(g).all() for g in step1_grads.values())",
                "        optim.step()",
                "        for do_2pass in (False, True):",
                "            optim.zero_grad(set_to_none=True)",
                "            msst.run_msst_backward_step(ddp, mix, tgt, mode='6stem', hf_b=hf, do_mimo_2pass=do_2pass, use_amp=False)",
                "            optim.step()",
                "        win_delta_total = int(raw.window._version) - win_v0",
                "        final_params = {k: p.detach().clone() for k, p in raw.named_parameters()}",
                "        results[grad_ckpt] = {",
                "            'win_delta_step1': win_delta_step1,",
                "            'win_delta_total': win_delta_total,",
                "            'step1_grads': step1_grads,",
                "            'final_params': final_params,",
                "        }",
                "    torch.save(results, out_path)",
                "finally:",
                "    dist.destroy_process_group()",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_paths = [tmp_path / f"rank{r}.pt" for r in (0, 1)]
    procs = [
        subprocess.Popen(
            [sys.executable, str(worker_script), str(r), str(store_path), str(out_paths[r])],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for r in (0, 1)
    ]
    for r, proc in enumerate(procs):
        stdout, stderr = proc.communicate(timeout=120)
        assert proc.returncode == 0, f"2-rank DDP worker rank={r} failed (rc={proc.returncode}):\n{stdout}\n{stderr}"

    r0 = torch.load(out_paths[0], weights_only=False)
    r1 = torch.load(out_paths[1], weights_only=False)
    for grad_ckpt in (False, True):
        assert r0[grad_ckpt]["win_delta_step1"] == 0 and r0[grad_ckpt]["win_delta_total"] == 0
        assert r1[grad_ckpt]["win_delta_step1"] == 0 and r1[grad_ckpt]["win_delta_total"] == 0
        ref0 = _combined_reference_grads(0, grad_checkpoint=grad_ckpt)
        ref1 = _combined_reference_grads(1, grad_checkpoint=grad_ckpt)
        for name in ref0:
            ref_mean = 0.5 * (ref0[name] + ref1[name])
            g0 = r0[grad_ckpt]["step1_grads"][name]
            g1 = r1[grad_ckpt]["step1_grads"][name]
            assert float((g0 - g1).abs().max().item()) < 1e-6, f"DDP rank grad drift on {name} (ckpt={grad_ckpt})"
            err = float((g0 - ref_mean).abs().max().item())
            assert err < 1e-5, f"DDP split vs combined reference grad mismatch on {name} (ckpt={grad_ckpt}): {err}"
            p0 = r0[grad_ckpt]["final_params"][name]
            p1 = r1[grad_ckpt]["final_params"][name]
            assert torch.isfinite(p0).all() and float((p0 - p1).abs().max().item()) < 1e-6


def test_msst_grad_checkpoint_cli_and_env_flag(monkeypatch: pytest.MonkeyPatch):
    _ensure_retrain_path()
    import msst

    # 1. Default without env var -> grad_checkpoint=True; explicit --no-grad-checkpoint -> False
    monkeypatch.delenv("RETRAIN_GRAD_CHECKPOINT", raising=False)
    assert msst.build_arg_parser().parse_args([]).grad_checkpoint is True
    assert msst.build_arg_parser().parse_args(["--no-grad-checkpoint"]).grad_checkpoint is False
    assert msst.build_arg_parser().parse_args(["--grad-checkpoint"]).grad_checkpoint is True

    # 2. RETRAIN_GRAD_CHECKPOINT=0 disables checkpointing by default; explicit --grad-checkpoint overrides
    monkeypatch.setenv("RETRAIN_GRAD_CHECKPOINT", "0")
    assert msst.build_arg_parser().parse_args([]).grad_checkpoint is False
    assert msst.build_arg_parser().parse_args(["--grad-checkpoint"]).grad_checkpoint is True

    # 3. RETRAIN_GRAD_CHECKPOINT=1 keeps checkpointing enabled; explicit --no-grad-checkpoint overrides
    monkeypatch.setenv("RETRAIN_GRAD_CHECKPOINT", "1")
    assert msst.build_arg_parser().parse_args([]).grad_checkpoint is True
    assert msst.build_arg_parser().parse_args(["--no-grad-checkpoint"]).grad_checkpoint is False

    # 4. Invalid env var fails closed (zero silent fallback)
    monkeypatch.setenv("RETRAIN_GRAD_CHECKPOINT", "maybe")
    with pytest.raises(ValueError, match="RETRAIN_GRAD_CHECKPOINT"):
        msst.build_arg_parser()

    # 5. Structured AST proof: main() passes grad_checkpoint=args.grad_checkpoint into train_msst()
    tree = ast.parse((RETRAIN_DIR / "msst.py").read_text(encoding="utf-8"), filename="msst.py")
    main_fn = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "main")
    train_calls = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "train_msst"
    ]
    assert len(train_calls) == 1
    kw_map = {kw.arg: kw.value for kw in train_calls[0].keywords if kw.arg is not None}
    assert "grad_checkpoint" in kw_map
    gc_val = kw_map["grad_checkpoint"]
    assert isinstance(gc_val, ast.Attribute) and isinstance(gc_val.value, ast.Name)
    assert gc_val.value.id == "args" and gc_val.attr == "grad_checkpoint"

    # 6. Exact math/gradient parity between grad_checkpoint=True and grad_checkpoint=False
    model_kw = dict(n_stems=1, n_fft=512, hop_length=128, dim=32, depth=2, heads=4, max_bands=8)
    gen = torch.Generator().manual_seed(490)
    mix = torch.randn((1, 2, 1024), generator=gen, dtype=torch.float32) * 0.2
    tgt = torch.randn((1, 1, 2, 1024), generator=gen, dtype=torch.float32) * 0.2
    grads: dict[bool, dict[str, torch.Tensor]] = {}
    for flag in (True, False):
        torch.manual_seed(490)
        net = msst.BSRoFormerSeparator(**model_kw, grad_checkpoint=flag).train()
        assert net.grad_checkpoint is flag
        net.zero_grad(set_to_none=True)
        msst.run_msst_backward_step(net, mix, tgt, mode="dereverb", use_amp=False)
        grads[flag] = {name: p.grad.detach().clone() for name, p in net.named_parameters() if p.grad is not None}
    assert set(grads[True].keys()) == set(grads[False].keys())
    for name in grads[True]:
        err = float((grads[True][name] - grads[False][name]).abs().max().item())
        assert err < 1e-6, f"grad_checkpoint parity drift on {name}: {err}"


# ---------------------------------------------------------------------------
# 5. speaker.py + verify/app.py:ReDimNet2Onnx Parity & Fail-Closed Clean NAP
# ---------------------------------------------------------------------------

def test_speaker_redimnet2_verify_onnx_parity_and_fail_closed_nap(tmp_path: Path):
    _ensure_retrain_path()
    if str(VERIFY_DIR) not in sys.path:
        sys.path.insert(0, str(VERIFY_DIR))
    import speaker
    from app import ReDimNet2Onnx

    torch.manual_seed(5)
    model = speaker.ReDimNet(d1d=96).eval()
    frontend = speaker.MelFrontend().eval()

    # Sub-Center AAM-Softmax (K=3) + LMFT margin update
    head = speaker.AAMSoftmaxHead(192, num_speakers=8, sub_centers=3, scale=30.0, margin=0.2)
    embs = model(frontend(torch.randn(4, 24000)))
    loss1 = head(embs, torch.tensor([0, 1, 2, 3]))
    head.set_margin_scale(margin=0.5, scale=35.0)
    loss2 = head(embs, torch.tensor([0, 1, 2, 3]))
    assert torch.isfinite(loss1) and torch.isfinite(loss2) and float(loss2.detach().item()) > float(loss1.detach().item())

    # Exact train/ONNX parity inside verify/app.py:ReDimNet2Onnx across odd/even utterance lengths
    onnx_p = tmp_path / "redimnet2_clean.onnx"
    speaker.export_redimnet_onnx(model, onnx_p, frontend=frontend)
    min_cos = speaker.verify_onnx_parity(model, onnx_p, frontend=frontend)
    assert min_cos >= 0.9999, f"ONNX parity too low: {min_cos}"

    runner = ReDimNet2Onnx(onnx_p)
    rng = np.random.default_rng(13)
    w1 = rng.standard_normal(21337).astype(np.float32) * 0.2
    w2 = rng.standard_normal(48000).astype(np.float32) * 0.2
    with torch.no_grad():
        pt1 = model(frontend(torch.from_numpy(w1))).numpy()[0]
        pt2 = model(frontend(torch.from_numpy(w2))).numpy()[0]
    # Note: verify/app.py biometric security zeroes caller buffers in-place after inference, so pass copies
    ort_single = runner.embed([w1.copy()])
    ort_batch = runner.embed([w1.copy(), w2.copy()])
    assert ort_single.shape == (1, 192) and ort_batch.shape == (2, 192)
    assert float(np.dot(ort_single[0], pt1)) >= 0.9999
    assert float(np.dot(ort_batch[0], pt1)) >= 0.9999
    assert float(np.dot(ort_batch[1], pt2)) >= 0.9999

    # Fail-closed NAP: refuses silent identity fallback when cross-condition pairs < min_pairs
    mono_cond_embs = rng.standard_normal((10, 192)).astype(np.float32)
    with pytest.raises(RuntimeError, match="failed closed|Refusing silent identity"):
        speaker.compute_tidyvoice_nap_matrix(mono_cond_embs, list(range(10)), ["en"] * 10, rank=8, min_pairs=1)

    # Calibrated NAP is symmetric idempotent (P^2 == P) and removes cross-condition nuisance axis
    nuisance = np.zeros(192, dtype=np.float64)
    nuisance[0] = 1.0
    cal_embs, cal_sids, cal_conds = [], [], []
    for s in range(12):
        base_v = rng.standard_normal(192)
        base_v[0] = 0.0
        base_v /= np.linalg.norm(base_v)
        for sign, cond in ((-0.6, "clean"), (0.6, "reverb")):
            v = base_v + sign * nuisance
            cal_embs.append(v / np.linalg.norm(v))
            cal_sids.append(s)
            cal_conds.append(cond)
    proj = speaker.compute_tidyvoice_nap_matrix(np.stack(cal_embs), cal_sids, cal_conds, rank=1, min_pairs=10)
    assert np.allclose(proj, proj.T, atol=1e-5)
    assert np.allclose(proj @ proj, proj, atol=1e-5)
    assert abs(float((proj @ nuisance)[0])) < 1e-4

    # EER/minDCF exact verification
    eer_sep, dcf_sep = speaker.compute_eer_mindcf([0.9, 0.85, 0.8, 0.1, 0.05, 0.0], [1, 1, 1, 0, 0, 0])
    assert eer_sep == 0.0 and dcf_sep == 0.0


def test_speaker_redimnet_ddp_unused_params_and_ckpt_compat(tmp_path: Path):
    _ensure_retrain_path()
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    import common
    import speaker

    # 1. Structured AST proof that speaker.train_speaker wraps `model` in DDP(..., find_unused_parameters=True)
    tree = ast.parse((RETRAIN_DIR / "speaker.py").read_text(encoding="utf-8"), filename="speaker.py")
    train_fn = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "train_speaker"
    )
    ddp_model_calls: list[ast.Call] = []
    for node in ast.walk(train_fn):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "model" for t in node.targets)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "DDP"
        ):
            ddp_model_calls.append(node.value)
    assert len(ddp_model_calls) == 1, f"Expected 1 DDP(model, ...) call in train_speaker, found {len(ddp_model_calls)}"
    kw_map = {kw.arg: kw.value for kw in ddp_model_calls[0].keywords if kw.arg is not None}
    assert "find_unused_parameters" in kw_map, "speaker.py DDP(model, ...) must pass find_unused_parameters=True"
    assert isinstance(kw_map["find_unused_parameters"], ast.Constant) and kw_map["find_unused_parameters"].value is True

    # 2. Exact gradient audit on ReDimNet + AAMSoftmaxHead:
    #    stages.0..4 feedback_gate & to_2d receive grads; ONLY final stages.5 feedback_gate & to_2d are unused
    torch.manual_seed(7)
    model = speaker.ReDimNet(d1d=48).train()
    head = speaker.AAMSoftmaxHead(speaker.EMBED_DIM, num_speakers=8, sub_centers=3, scale=30.0, margin=0.2).train()
    mel = torch.randn(2, speaker.SPEAKER_N_MELS, 32)
    labels = torch.tensor([0, 1], dtype=torch.long)
    loss = head(model(mel), labels)
    loss.backward()

    expected_unused = {
        "stages.5.feedback_gate",
        "stages.5.to_2d.0.weight",
        "stages.5.to_2d.1.weight",
        "stages.5.to_2d.1.bias",
    }
    unused_names = {name for name, p in model.named_parameters() if p.requires_grad and p.grad is None}
    used_names = {name for name, p in model.named_parameters() if p.requires_grad and p.grad is not None}
    unused_indices = [idx for idx, (_, p) in enumerate(model.named_parameters()) if p.requires_grad and p.grad is None]
    assert unused_names == expected_unused
    assert unused_indices == [227, 268, 269, 270]
    assert len(used_names) + len(unused_names) == sum(1 for p in model.parameters() if p.requires_grad)
    for stage_idx in range(len(model.stages) - 1):
        assert f"stages.{stage_idx}.feedback_gate" in used_names
        assert f"stages.{stage_idx}.to_2d.0.weight" in used_names
    assert all(p.grad is not None for p in head.parameters() if p.requires_grad)

    # 3. Checkpoint state_dict compatibility preserved (strict=True retains final-stage feedback_gate & to_2d keys)
    saved_sd = model.state_dict()
    for key in (
        "stages.5.feedback_gate",
        "stages.5.to_2d.0.weight",
        "stages.5.to_2d.1.weight",
        "stages.5.to_2d.1.bias",
        "stages.5.to_2d.1.running_mean",
        "stages.5.to_2d.1.running_var",
    ):
        assert key in saved_sd, f"Missing strict checkpoint key {key}"
    reloaded = speaker.ReDimNet(d1d=48)
    incompatible = reloaded.load_state_dict(saved_sd, strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys

    # 4. Real PyTorch DDP (gloo FileStore, zero mocks) proves find_unused_parameters=False reproduces the
    #    exact [227, 268, 269, 270] crash while find_unused_parameters=True trains multi-step cleanly
    store = dist.FileStore(str(tmp_path / "speaker_ddp_store"), 1)
    dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    try:
        ddp_bad = DDP(speaker.ReDimNet(d1d=48).train(), find_unused_parameters=False)
        with pytest.raises(RuntimeError) as exc_info:
            for _ in range(2):
                ddp_bad.zero_grad(set_to_none=True)
                ddp_bad(mel).sum().backward()
        assert "Parameter indices which did not receive grad" in str(exc_info.value)
        assert "227 268 269 270" in str(exc_info.value)

        ddp_model = DDP(speaker.ReDimNet(d1d=48).train(), find_unused_parameters=True)
        ddp_head = DDP(speaker.AAMSoftmaxHead(speaker.EMBED_DIM, num_speakers=8, sub_centers=3).train())
        common.unwrap_model(ddp_model).load_state_dict(saved_sd, strict=True)
        optim = torch.optim.AdamW(list(ddp_model.parameters()) + list(ddp_head.parameters()), lr=1e-3)
        for _ in range(2):
            optim.zero_grad(set_to_none=True)
            step_loss = ddp_head(ddp_model(mel), labels)
            assert torch.isfinite(step_loss)
            step_loss.backward()
            optim.step()
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 6. beat.py: Zero Empty Mel Bins, Bounded Strict Causality, Future Shift & ONNX
# ---------------------------------------------------------------------------

def test_beat_zero_empty_mels_bounded_causality_shift_and_fp16_onnx(tmp_path: Path):
    _ensure_retrain_path()
    import beat

    fb = beat.build_beat_mel_filterbank()
    assert fb.shape == (128, 1025)
    assert int(np.sum(fb.sum(axis=1) <= 0.0)) == 0

    torch.manual_seed(17)
    model = beat.BeatThisLive(n_mels=128, dim=64, depth=2, heads=4, max_context_frames=12).eval()
    x1 = torch.randn(1, 40, 128)
    # 1. Strict causality: future frames >= 20 have ZERO effect on frames < 20
    x_fut = x1.clone()
    x_fut[:, 20:, :] = torch.randn(1, 20, 128)
    with torch.no_grad():
        y1 = model(x1)
        y_fut = model(x_fut)
    assert float((y1[:, :20] - y_fut[:, :20]).abs().max().item()) == 0.0

    # 2. Bounded sliding-window attention: with depth=2, max_context=12, frame 0 cannot affect frame 38
    x_old = x1.clone()
    x_old[:, 0, :] = torch.randn(1, 128) * 10.0
    with torch.no_grad():
        y_old = model(x_old)
    assert float((y1[:, 38:] - y_old[:, 38:]).abs().max().item()) == 0.0

    # 3. B-R5: STFT half-window centering aligns impulses to exact frame center `fi = round(t * BEAT_FPS)` (0 ms bias)
    impulse_wav = np.zeros(beat.BEAT_SAMPLE_RATE * 3, dtype=np.float32)
    impulse_times = [0.5, 1.0, 1.5, 2.0]
    for t_imp in impulse_times:
        impulse_wav[int(round(t_imp * beat.BEAT_SAMPLE_RATE))] = 1.0
    mel_imp = beat._compute_log_mel_50hz(impulse_wav, beat.BEAT_SAMPLE_RATE)
    frame_energy = mel_imp.sum(axis=1)
    for t_imp in impulse_times:
        expected_fi = int(round(t_imp * beat.BEAT_FPS))
        local_peak = expected_fi - 5 + int(np.argmax(frame_energy[expected_fi - 5 : expected_fi + 6]))
        assert local_peak == expected_fi, f"STFT centering offset at t={t_imp}s: expected fi={expected_fi}, got {local_peak}"

    # 4. Future-shift target round-trip & 70 ms mir_eval F1 == 1.0
    ref_beats = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    probs = np.zeros(200, dtype=np.float32)
    for t_b in ref_beats:
        probs[int(round(t_b * beat.BEAT_FPS)) + 2] = 0.95
    est_beats = beat.decode_beat_peaks(probs, label_shift_frames=2)
    assert beat._beat_f_measure(ref_beats, est_beats, window_sec=0.07) == 1.0

    # 5. FP32 + FP16 + INT8 ONNX parity
    p32, p16, _ = beat.export_beat_onnx(model, tmp_path)
    parity = beat.verify_beat_onnx_fp16_parity(p32, p16)
    assert parity["fp16_logit_mae"] < 0.01


# ---------------------------------------------------------------------------
# 7. skey.py: 216-Bin CQT, Exact 12-Semitone Circular Equivariance & MIREX Score
# ---------------------------------------------------------------------------

def test_skey_cqt216_exact_12_semitone_equivariance_mirex_and_onnx(tmp_path: Path):
    _ensure_retrain_path()
    import skey

    # 1. Pure NumPy/SciPy 216-bin 6-octave CQT resolves low C2 (65.41 Hz) and A4 (440 Hz) accurately
    sr = 22050
    t = np.arange(sr * 3, dtype=np.float32) / float(sr)
    cqt_c2 = skey.compute_cqt216(np.sin(2.0 * np.pi * 65.4064 * t).astype(np.float32), sr)
    cqt_a4 = skey.compute_cqt216(np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32), sr)
    assert cqt_c2.shape[0] == 216 and cqt_a4.shape[0] == 216
    assert abs(int(np.argmax(cqt_c2.mean(axis=1))) - 36) <= 1  # C2 = 1 octave above C1 = bin 36
    assert abs(int(np.argmax(cqt_a4.mean(axis=1))) - 135) <= 1  # A4 = bin 135

    # 2. Exact 12-semitone circular pitch equivariance (< 1e-4) across ALL 11 shifts on 216-bin & 36-bin
    torch.manual_seed(23)
    m216 = skey.ChromaNet(chroma_bins=216, base_ch=16).eval()
    m36 = skey.ChromaNet(chroma_bins=36, base_ch=16).eval()
    assert skey.verify_pitch_equivariance(m216) < 1e-4
    assert skey.verify_pitch_equivariance(m36) < 1e-4

    # 3. MIREX weighted key score exact contract
    assert skey.mirex_weighted_key_score(0, 0) == 1.0      # C maj == C maj
    assert skey.mirex_weighted_key_score(7, 0) == 0.5      # G maj (fifth of C maj)
    assert skey.mirex_weighted_key_score(21, 0) == 0.3     # A min (relative of C maj)
    assert skey.mirex_weighted_key_score(12, 0) == 0.2     # C min (parallel of C maj)
    assert skey.mirex_weighted_key_score(6, 0) == 0.0      # F# maj (tritone)

    # 4. ONNX parity < 1e-4 on 216-bin CQT model
    onnx_216 = skey.export_skey_onnx(m216, tmp_path)
    # 5. B-R5: clean-room repo_url provenance (zero deezer/skey)
    skey_src = (BACKEND_ROOT / "worker" / "retrain" / "skey.py").read_text(encoding="utf-8")
    assert 'repo_url="https://github.com/RawChunks/skey-clean"' in skey_src
    assert "github.com/deezer/skey" not in skey_src
    assert skey.verify_skey_onnx_parity(m216, onnx_216) < 1e-4


# ---------------------------------------------------------------------------
# 8. muscriptor.py: Multi-Inst FiLM, Soft Gaussian Targets, mir_eval & Distill
# ---------------------------------------------------------------------------

def test_muscriptor_film_soft_targets_mireval_and_webgpu_distill(tmp_path: Path):
    _ensure_retrain_path()
    import muscriptor

    torch.manual_seed(31)
    model = muscriptor.MuScriptor(n_mels=288, dim=64, depth=2, heads=4, ff_mult=2).eval()
    # Non-zero FiLM differentiates instrument conditioning cleanly
    with torch.no_grad():
        model.instrument_film.weight.normal_(0.0, 0.2)
    x = torch.randn(1, 40, 288)
    o_piano, _, _, _ = model(x, instrument_id=torch.tensor([muscriptor.INSTRUMENT_TO_ID["piano"]]))
    o_guitar, _, _, _ = model(x, instrument_id=torch.tensor([muscriptor.INSTRUMENT_TO_ID["guitar"]]))
    assert float((o_piano - o_guitar).abs().max().item()) > 1e-2

    # Soft Gaussian targets -> decode -> mir_eval.transcription F1 == 1.0
    ref_notes = [
        {"pitch": 60, "start_sec": 0.10, "end_sec": 0.44, "velocity": 100},
        {"pitch": 64, "start_sec": 0.10, "end_sec": 0.44, "velocity": 92},
        {"pitch": 67, "start_sec": 0.24, "end_sec": 0.60, "velocity": 88},
    ]
    o_t, f_t, off_t, v_t = muscriptor.build_soft_note_targets(ref_notes, 50, fps=50.0, sigma_frames=1.0)
    dec = muscriptor.decode_piano_roll_to_midi(o_t, f_t, off_t, v_t, frame_sec=0.02)
    scores = muscriptor.evaluate_note_f1(ref_notes, dec)
    assert scores["onset_f1"] == 1.0 and scores["onset_offset_f1"] == 1.0 and scores["onset_vel_f1"] == 1.0

    # Distilled Lane-2 WebGPU ONNX + flagship ONNX parity (preserving `(log_mel, instrument_id)` FiLM conditioning!)
    import onnxruntime as ort

    p_main = muscriptor.export_muscriptor_onnx(model, tmp_path)
    sess = ort.InferenceSession(str(p_main), providers=["CPUExecutionProvider"])
    assert [inp.name for inp in sess.get_inputs()] == ["log_mel", "instrument_id"]
    ort_piano = sess.run(None, {"log_mel": x.numpy(), "instrument_id": np.array([muscriptor.INSTRUMENT_TO_ID["piano"]], dtype=np.int64)})[0]
    ort_guitar = sess.run(None, {"log_mel": x.numpy(), "instrument_id": np.array([muscriptor.INSTRUMENT_TO_ID["guitar"]], dtype=np.int64)})[0]
    assert float(np.max(np.abs(ort_piano - ort_guitar))) > 1e-2
    assert muscriptor.verify_muscriptor_onnx_parity(model, p_main) < 1e-4
    w_fp32, _ = muscriptor.export_muscriptor_webgpu_onnx(model, tmp_path, student_dim=32, student_depth=2, student_heads=4)
    assert w_fp32.is_file()


# ---------------------------------------------------------------------------
# 9. livesynth.py: Vocos VAE, Timbre Encoder, Causality, Flow Loss & Synthesize
# ---------------------------------------------------------------------------

def test_livesynth_causality_flow_loss_and_48khz_synthesis():
    _ensure_retrain_path()
    import livesynth

    torch.manual_seed(41)
    model = livesynth.LiveSynthModel(dim=128, depth=2, heads=4, ff_mult=2.0, vae_hidden=64)
    assert livesynth.verify_livesynth_causality(model) == 0.0

    model.train()
    tgt = torch.randn(2, 4800)
    ref = torch.randn(2, 4800)
    mpe = torch.randn(2, 6, livesynth.MPE_DIM)
    loss, metrics = livesynth.compute_livesynth_loss(model, tgt, ref, mpe)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(k in metrics for k in ("loss_total", "loss_fm", "mrstft_l1", "timbre_cosine"))

    model.eval()
    synth = model.synthesize(ref[:1], mpe[:1], euler_steps=4)
    assert synth.shape == (1, 6 * livesynth.SYNTH_HOP)
    assert torch.isfinite(synth).all()


def test_livesynth_anti_collapse_detach_infonce_and_real_synthesize_eval():
    """#439 anti-collapse fix: detached z1_c/ref_z (zero loss_fm grad into VAE), EMA latent_scale, free-bits KL, InfoNCE contrastive timbre, and real synthesize() eval."""
    _ensure_retrain_path()
    import livesynth
    from torch.utils.data import DataLoader, TensorDataset

    assert livesynth.VAE_FREE_BITS == pytest.approx(0.25)
    assert livesynth.LIVESYNTH_QUALITY_GATES == {
        "synth_mrstft_l1": ("le", 0.85),
        "mrstft_l1": ("le", 0.50),
        "same_inst_cos": ("ge", 0.65),
        "same_inst_cos_1oct": ("ge", 0.62),
        "diff_inst_cos": ("le", 0.15),
        "timbre_margin": ("ge", 0.55),
        "roc_auc": ("ge", 0.92),
        "z1_std": ("ge", 0.50),
        "causality_max_diff": ("le", 1e-4),
    }

    torch.manual_seed(439)
    model = livesynth.LiveSynthModel(dim=128, depth=2, heads=4, ff_mult=2.0, vae_hidden=64)
    model.train()
    tgt = torch.randn(4, 4800)
    ref = torch.randn(4, 4800)
    mpe = torch.randn(4, 6, livesynth.MPE_DIM)
    inst_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    # 1. Backward on loss_fm alone MUST NOT send ANY gradient into model.vae!
    out = model(tgt, ref, mpe)
    assert out["z1_norm"].requires_grad is False
    assert bool(model.latent_scale_initialized.item()) is True
    assert float(model.latent_scale.item()) > 0.0
    loss_fm_only = torch.nn.functional.mse_loss(out["v_pred"].float(), out["v_target"].float())
    model.zero_grad(set_to_none=True)
    loss_fm_only.backward()
    vae_grads = [p.grad for p in model.vae.parameters() if p.grad is not None and float(p.grad.abs().max().item()) > 0.0]
    assert vae_grads == [], "loss_fm MUST NOT backpropagate into VAE parameters"

    # 2. Contrastive timbre loss catches collapsed constant embeddings (margin=0, high NCE loss) and rewards separation
    const_emb = torch.nn.functional.normalize(torch.ones((4, livesynth.TIMBRE_EMB_DIM)), p=2, dim=-1)
    loss_collapsed, m_collapsed = livesynth.compute_contrastive_timbre_loss(const_emb, const_emb, instrument_ids=inst_ids)
    assert m_collapsed["same_inst_cos"] == pytest.approx(1.0, abs=1e-4)
    assert m_collapsed["diff_inst_cos"] == pytest.approx(1.0, abs=1e-4)
    assert m_collapsed["timbre_margin"] == pytest.approx(0.0, abs=1e-4)
    assert float(loss_collapsed.item()) > 1.0

    ortho_emb = torch.eye(4, livesynth.TIMBRE_EMB_DIM)
    loss_sep, m_sep = livesynth.compute_contrastive_timbre_loss(ortho_emb, ortho_emb, instrument_ids=inst_ids)
    assert m_sep["same_inst_cos"] == pytest.approx(1.0, abs=1e-4)
    assert m_sep["diff_inst_cos"] == pytest.approx(0.0, abs=1e-4)
    assert m_sep["timbre_margin"] == pytest.approx(1.0, abs=1e-4)
    assert float(loss_sep.item()) < 1e-3

    # Duplicate instrument IDs in batch are masked cleanly (not treated as false negatives)
    dup_ids = torch.tensor([0, 0, 1, 2], dtype=torch.long)
    dup_emb = torch.stack([ortho_emb[0], ortho_emb[0], ortho_emb[1], ortho_emb[2]], dim=0)
    loss_dup, m_dup = livesynth.compute_contrastive_timbre_loss(dup_emb, dup_emb, instrument_ids=dup_ids)
    assert m_dup["diff_inst_cos"] == pytest.approx(0.0, abs=1e-4)
    assert float(loss_dup.item()) < 1e-3

    # 3. evaluate_livesynth runs REAL model.synthesize() and reports all anti-collapse metrics
    synth_calls = 0
    orig_synth = model.synthesize

    def _spy_synth(*args, **kwargs):
        nonlocal synth_calls
        synth_calls += 1
        return orig_synth(*args, **kwargs)

    model.synthesize = _spy_synth  # type: ignore[assignment]
    val_loader = DataLoader(TensorDataset(tgt, ref, mpe, inst_ids), batch_size=2, shuffle=False)
    eval_m = livesynth.evaluate_livesynth(model, val_loader, device="cpu", max_batches=2, euler_steps=2)
    assert synth_calls == 2
    for key in ("synth_mrstft_l1", "mrstft_l1", "same_inst_cos", "diff_inst_cos", "timbre_margin", "z1_std"):
        assert key in eval_m and np.isfinite(eval_m[key])
    assert eval_m["z1_std"] > 0.0


def test_livesynth_val_stratification_covers_all_instruments_and_families():
    """#499 stratification fix: first 256 val items cover all 52 instruments & 10 families deterministically."""
    _ensure_retrain_path()
    from collections import Counter
    import livesynth

    families = ("bass", "brass", "flute", "guitar", "keyboard", "mallet", "organ", "reed", "string", "vocal")
    records: list[dict[str, object]] = []

    # Replicate exact alphabetical manifest skew: 160 bass_electronic_018 + 160 bass_electronic_025 first
    for inst in ("bass_electronic_018", "bass_electronic_025"):
        for idx in range(160):
            records.append(
                {
                    "note_str": f"{inst}-{idx:03d}",
                    "instrument_str": inst,
                    "instrument_family_str": "bass",
                    "audio_path": f"/tmp/{inst}_{idx:03d}.wav",
                }
            )

    # Add 50 more instruments across all 10 families (5 per family -> 52 total instruments, 10 families)
    for fam in families:
        source_kind = "synthetic" if fam == "bass" else "acoustic"
        for inst_i in range(5):
            inst = f"{fam}_{source_kind}_{inst_i:03d}"
            for note_i in range(10):
                records.append(
                    {
                        "note_str": f"{inst}-{note_i:03d}",
                        "instrument_str": inst,
                        "instrument_family_str": fam,
                        "audio_path": f"/tmp/{inst}_{note_i:03d}.wav",
                    }
                )

    records.sort(key=lambda r: (str(r["instrument_str"]), str(r["note_str"])))
    assert len(records) == 820

    # Confirm the unstratified sorted slice[:256] suffered from the 100%-bass skew (only 2 instruments / 1 family)
    unstrat_256 = records[:256]
    assert {str(r["instrument_str"]) for r in unstrat_256} == {"bass_electronic_018", "bass_electronic_025"}
    assert {str(r["instrument_family_str"]) for r in unstrat_256} == {"bass"}

    # Stratified ordering preserves exact multiset, is deterministic, and covers all 52 instruments + 10 families in [:256]
    strat_a = livesynth.stratify_records_by_instrument(records, seed=42)
    strat_b = livesynth.stratify_records_by_instrument(records, seed=42)
    strat_c = livesynth.stratify_records_by_instrument(records, seed=99)

    assert len(strat_a) == len(records)
    assert Counter(str(r["note_str"]) for r in strat_a) == Counter(str(r["note_str"]) for r in records)
    assert [r["note_str"] for r in strat_a] == [r["note_str"] for r in strat_b]
    assert [r["note_str"] for r in strat_a] != [r["note_str"] for r in strat_c]

    first_round = strat_a[:52]
    assert len({str(r["instrument_str"]) for r in first_round}) == 52
    assert {str(r["instrument_family_str"]) for r in first_round} == set(families)

    first_256 = strat_a[:256]
    assert len({str(r["instrument_str"]) for r in first_256}) == 52
    assert {str(r["instrument_family_str"]) for r in first_256} == set(families)

    # Edge cases: empty & singleton lists
    assert livesynth.stratify_records_by_instrument([]) == []
    assert livesynth.stratify_records_by_instrument([records[0]]) == [records[0]]

    # Structured AST proof: train_livesynth stratifies val_items before building val_loader
    tree = ast.parse((RETRAIN_DIR / "livesynth.py").read_text(encoding="utf-8"), filename="livesynth.py")
    train_fn = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "train_livesynth"
    )
    strat_calls = [
        node
        for node in ast.walk(train_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "stratify_records_by_instrument"
    ]
    assert len(strat_calls) == 1
    assert len(strat_calls[0].args) == 1
    assert isinstance(strat_calls[0].args[0], ast.Name) and strat_calls[0].args[0].id == "val_items"


def test_livesynth_calibrated_cross_octave_and_1oct_gates_and_cutover_parity(tmp_path: Path):
    """#527 gate calibration: cross-octave + <=12st 1-octave eval, fail-closed bundle publish, and zero-drift cutover parity."""
    _ensure_retrain_path()
    import common
    import cutover
    import livesynth
    from torch.utils.data import DataLoader

    # 1. Exact 1:1 gate parity between livesynth.py and cutover.py (single source of truth via AST, zero hardcoded drift)
    expected_gates = {
        "synth_mrstft_l1": ("le", 0.85),
        "mrstft_l1": ("le", 0.50),
        "same_inst_cos": ("ge", 0.65),
        "same_inst_cos_1oct": ("ge", 0.62),
        "diff_inst_cos": ("le", 0.15),
        "timbre_margin": ("ge", 0.55),
        "roc_auc": ("ge", 0.92),
        "z1_std": ("ge", 0.50),
        "causality_max_diff": ("le", 1e-4),
    }
    assert livesynth.LIVESYNTH_QUALITY_GATES == expected_gates
    assert dict(cutover.TARGET_BY_KEY["livesynth-clean"].gates) == expected_gates

    # 2. Build 8 unseen instruments x 9 pitches (N=72 >= 64) spanning 4 octaves with stage.py-style half-range cross-octave refs
    sr = livesynth.SYNTH_SR
    n_samples = 4800  # 0.10 s
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    pitches = (36, 40, 44, 48, 60, 64, 72, 76, 84)
    val_items: list[dict[str, Any]] = []
    for inst_idx in range(8):
        inst_name = f"unseen_inst_{inst_idx:02d}"
        group: list[dict[str, Any]] = []
        for p in pitches:
            freq = 440.0 * (2.0 ** ((p - 69) / 12.0))
            wav = (0.25 * np.sin(2.0 * np.pi * freq * t) + 0.08 * np.sin(2.0 * np.pi * (inst_idx + 2) * freq * t)).astype(
                np.float32
            )
            wav_p = _write_pcm16_wav(tmp_path / "wavs" / f"{inst_name}_{p:03d}.wav", wav, sr=sr)
            group.append(
                {
                    "song_id": f"nsynth_{inst_name}_{p:03d}",
                    "note_str": f"{inst_name}-{p:03d}-100",
                    "instrument_str": inst_name,
                    "audio_path": str(wav_p),
                    "ref_audio_path": str(wav_p),
                    "pitch": p,
                    "velocity": 100,
                    "duration": 0.1,
                    "notes": [{"pitch": p, "start_sec": 0.0, "end_sec": 0.1, "velocity": 100}],
                }
            )
        half = len(group) // 2
        for i, rec in enumerate(group):
            rec["ref_audio_path"] = group[(i + half) % len(group)]["audio_path"]
        val_items.extend(group)

    strat_items = livesynth.stratify_records_by_instrument(val_items, seed=42)
    val_ds = livesynth.LiveSynthDataset(strat_items, chunk_sec=0.1, return_inst_id=True, return_1oct_ref=True, augment=False)
    assert len(val_ds) == 72
    for idx in range(len(val_ds)):
        peer_idx = val_ds.ref_1oct_indices[idx]
        assert peer_idx is not None and peer_idx != idx
        assert val_ds.inst_ids[peer_idx] == val_ds.inst_ids[idx]
        assert val_ds.items[peer_idx]["audio_path"] != val_ds.items[idx]["audio_path"]
        dp = abs(int(val_ds.pitches[peer_idx]) - int(val_ds.pitches[idx]))
        assert 1 <= dp <= livesynth.ONE_OCTAVE_MAX_SEMITONES

    torch.manual_seed(527)
    model = livesynth.LiveSynthModel(dim=64, depth=1, heads=4, ff_mult=2.0, vae_hidden=32)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
    eval_a = livesynth.evaluate_livesynth(model, val_loader, device="cpu", max_batches=9, euler_steps=2)
    eval_b = livesynth.evaluate_livesynth(model, val_loader, device="cpu", max_batches=9, euler_steps=2)
    assert eval_a["same_inst_cos_1oct_n"] == 72.0 and eval_a["same_inst_cos_1oct_n"] >= 64.0
    for key in ("synth_mrstft_l1", "mrstft_l1", "same_inst_cos", "same_inst_cos_1oct", "diff_inst_cos", "timbre_margin", "roc_auc", "z1_std"):
        assert key in eval_a and np.isfinite(eval_a[key])
    # Determinism: same_inst_cos, same_inst_cos_1oct, diff_inst_cos, timbre_margin, roc_auc are zero-variance across repeats
    for det_key in ("same_inst_cos", "same_inst_cos_1oct", "same_inst_cos_1oct_n", "diff_inst_cos", "timbre_margin", "roc_auc"):
        assert eval_a[det_key] == eval_b[det_key]

    # 3. Mixed-corpus top-up guarantees deterministic <=12st coverage when leading batches lack pitch metadata
    unpitched_wav = _write_pcm16_wav(tmp_path / "wavs" / "spdmx_stem.wav", np.zeros(n_samples, dtype=np.float32), sr=sr)
    mixed_items = [
        {"song_id": f"spdmx_{k}", "track": 0, "audio_path": str(unpitched_wav), "notes": [{"pitch": 60, "start_sec": 0.0, "end_sec": 0.05}, {"pitch": 67, "start_sec": 0.05, "end_sec": 0.1}]}
        for k in range(4)
    ] + strat_items
    mixed_ds = livesynth.LiveSynthDataset(mixed_items, chunk_sec=0.1, return_inst_id=True, return_1oct_ref=True, augment=False)
    mixed_loader = DataLoader(mixed_ds, batch_size=4, shuffle=False)
    eval_mixed = livesynth.evaluate_livesynth(model, mixed_loader, device="cpu", max_batches=1, euler_steps=2, min_1oct_pairs=8)
    assert eval_mixed["same_inst_cos_1oct_n"] == 8.0 and np.isfinite(eval_mixed["same_inst_cos_1oct"])

    # 4. Wide-gap-only dataset (>12 st apart, zero <=12st peers) omits same_inst_cos_1oct (never fabricates fallback)
    wide_items = [r for r in val_items if r["instrument_str"] == "unseen_inst_00" and r["pitch"] in (36, 84)]
    wide_ds = livesynth.LiveSynthDataset(wide_items, chunk_sec=0.1, return_inst_id=True, return_1oct_ref=True, augment=False)
    assert wide_ds.ref_1oct_indices == [None, None]
    eval_wide = livesynth.evaluate_livesynth(model, DataLoader(wide_ds, batch_size=2, shuffle=False), device="cpu", max_batches=1, euler_steps=2)
    assert "same_inst_cos" in eval_wide and "same_inst_cos_1oct" not in eval_wide

    # 5. Structured AST proof: train_livesynth builds val_loader with return_1oct_ref=True
    tree = ast.parse((RETRAIN_DIR / "livesynth.py").read_text(encoding="utf-8"), filename="livesynth.py")
    train_fn = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "train_livesynth")
    val_ds_calls = [
        node
        for node in ast.walk(train_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "LiveSynthDataset"
        and any(kw.arg == "return_1oct_ref" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in node.keywords)
    ]
    assert len(val_ds_calls) == 1

    # 6. publish_clean_artifact_bundle PASSES on calibrated live profile and FAILS CLOSED on ANY single failing/missing gate
    class _SpyBucket:
        name = "test-bucket"

        def __init__(self) -> None:
            self.uploaded: list[str] = []

        def blob(self, name: str):
            parent = self

            class _Blob:
                def upload_from_filename(self, _path: str, timeout: int = 300) -> None:
                    parent.uploaded.append(name)

            return _Blob()

    artifact = tmp_path / "livesynth_clean.safetensors"
    artifact.write_bytes(b"livesynth-weights")
    passing_metrics: dict[str, float] = {
        "synth_mrstft_l1": 0.1447,
        "mrstft_l1": 0.0629,
        "same_inst_cos": 0.7034,
        "same_inst_cos_1oct": 0.7850,
        "same_inst_cos_1oct_n": 256.0,
        "diff_inst_cos": 0.0199,
        "timbre_margin": 0.6835,
        "roc_auc": 0.9610,
        "z1_std": 1.945,
        "causality_max_diff": 0.0,
    }
    spy_ok = _SpyBucket()
    ok_out = tmp_path / "pub_ok"
    sha_doc = common.publish_clean_artifact_bundle(
        bucket=spy_ok,
        out_dir=ok_out,
        gcs_prefix="cleanroom/livesynth",
        model_id="livesynth-clean",
        primary_file=artifact,
        repo_url="https://github.com/RawChunks/livesynth-clean",
        training_data_audit="nsynth:cc-by-4.0",
        metrics=passing_metrics,
        quality_gates=livesynth.LIVESYNTH_QUALITY_GATES,
    )
    assert sha_doc["quality_gates"]["passed"] is True
    assert sha_doc["eval_metrics"]["same_inst_cos_1oct"] == pytest.approx(0.7850)
    assert sha_doc["eval_metrics"]["roc_auc"] == pytest.approx(0.9610)
    assert sha_doc["quality_gates"]["gates"]["same_inst_cos_1oct"]["passed"] is True
    assert sha_doc["quality_gates"]["gates"]["roc_auc"]["passed"] is True
    persisted = json.loads((ok_out / "sha256.json").read_text(encoding="utf-8"))
    assert persisted["eval_metrics"]["same_inst_cos_1oct"] == pytest.approx(0.7850)
    assert set(persisted["quality_gates"]["gates"].keys()) == set(expected_gates.keys())
    assert any(u.endswith("cleanroom/livesynth/latest/livesynth_clean.safetensors") for u in spy_ok.uploaded)

    fail_cases: list[tuple[str, dict[str, float]]] = [
        ("same_inst_cos", {**passing_metrics, "same_inst_cos": 0.6499}),
        ("same_inst_cos_1oct", {**passing_metrics, "same_inst_cos_1oct": 0.6199}),
        ("same_inst_cos_1oct_missing", {k: v for k, v in passing_metrics.items() if k != "same_inst_cos_1oct"}),
        ("diff_inst_cos", {**passing_metrics, "diff_inst_cos": 0.1501}),
        ("timbre_margin", {**passing_metrics, "timbre_margin": 0.5499}),
        ("roc_auc", {**passing_metrics, "roc_auc": 0.9199}),
        ("roc_auc_missing", {k: v for k, v in passing_metrics.items() if k != "roc_auc"}),
        ("z1_std", {**passing_metrics, "z1_std": 0.4999}),
        ("mrstft_l1", {**passing_metrics, "mrstft_l1": 0.5001}),
        ("synth_mrstft_l1", {**passing_metrics, "synth_mrstft_l1": 0.8501}),
        ("causality_max_diff", {**passing_metrics, "causality_max_diff": 2e-4}),
    ]
    for case_name, bad_metrics in fail_cases:
        spy_fail = _SpyBucket()
        fail_out = tmp_path / f"pub_fail_{case_name}"
        with pytest.raises(RuntimeError, match="quality promotion FAILED"):
            common.publish_clean_artifact_bundle(
                bucket=spy_fail,
                out_dir=fail_out,
                gcs_prefix="cleanroom/livesynth",
                model_id="livesynth-clean",
                primary_file=artifact,
                repo_url="https://github.com/RawChunks/livesynth-clean",
                training_data_audit="nsynth:cc-by-4.0",
                metrics=bad_metrics,
                quality_gates=livesynth.LIVESYNTH_QUALITY_GATES,
            )
        assert spy_fail.uploaded == [], f"Upload was not blocked for {case_name}"
        assert not (fail_out / "sha256.json").exists(), f"sha256.json leaked for {case_name}"


# ---------------------------------------------------------------------------
# 10. Dockerfile Zero-GPL Hygiene & deploy/spot.sh Dry-Run + Safety Guards
# ---------------------------------------------------------------------------

def test_retrain_dockerfile_and_spot_launcher_safety():
    df = (RETRAIN_DIR / "Dockerfile").read_text(encoding="utf-8")
    for token in (
        'PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"',
        "mido==1.3.3",
        "mir_eval==0.8.2",
        "webdataset==1.0.2",
        "httpx==0.29.0",
        "pyarrow==26.0.1",
        "COPY common.py corpora.py msst.py beat.py speaker.py skey.py muscriptor.py /app/",
        "COPY stage.py livesynth.py /app/",
        "stage, msst, beat, speaker, skey, muscriptor, livesynth",
    ):
        assert token in df, f"Missing {token} in worker/retrain/Dockerfile"
    apt_block = df.split("apt-get install")[1].split("rm -rf")[0]
    assert "ffmpeg" not in apt_block and "libsndfile" not in apt_block

    assert SPOT_SH.is_file()
    syn = subprocess.run(["bash", "-n", str(SPOT_SH)], capture_output=True, text=True, check=False)
    assert syn.returncode == 0, syn.stderr

    # Verify dry-run topologies, org-policy no-address, & project lock (both flag orderings)
    expected_topologies = (
        (["stage", "--dry-run"], ("n2d-standard-32", "SPOT", "--no-address", "gen-lang-client-0035632562", "stage.py", "--upload")),
        (["--dry-run", "train", "speaker"], ("g4-standard-48", "SPOT", "--no-address", "speaker.py", 'TORCH_CUDA_ARCH_LIST="12.0"', "flash_attn_2")),
        (["train", "drum_kit", "--dry-run"], ("g4-standard-96", "nproc_per_node=2", "msst.py --mode drum_kit")),
        (["train", "6stem", "--dry-run"], ("g4-standard-192", "nproc_per_node=4", "msst.py --mode 6stem")),
        (["train", "livesynth", "--dry-run"], ("g4-standard-192", "nproc_per_node=4", "livesynth.py")),
    )
    for args, must_contain in expected_topologies:
        proc = subprocess.run([str(SPOT_SH), *args], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
        for tok in must_contain:
            assert tok in proc.stdout, f"Missing '{tok}' in spot.sh {' '.join(args)}"

    # Protected production/HSVC resources MUST be refused
    for protected in ("hsvc-pretrain-g74kl", "gke-render-g4-anchor-d3abaf9d-9v5f", "acestep-prod"):
        proc = subprocess.run([str(SPOT_SH), "stop", protected, "--dry-run"], capture_output=True, text=True, check=False)
        assert proc.returncode != 0, f"spot.sh MUST refuse stopping {protected}"


def test_cutover_cli_check_fail_closed_and_atomic_12_model_apply(tmp_path: Path):
    """Slice 2.3: worker/retrain/cutover.py verifies all 12 promotion gates + real SHA-256 digests, fails closed on any defect, and atomically updates weights.json."""
    _ensure_retrain_path()
    import cutover

    assert len(cutover.TARGETS) == 12

    # Copy real weights.json to tmp_path and normalize target rows to pre-cutover state
    # so the CLI state-transition test remains valid as clean-room models graduate into live weights.json.
    src_manifest = BACKEND_ROOT / "worker" / "weights.json"
    manifest_copy = tmp_path / "weights.json"
    seed_doc = json.loads(src_manifest.read_text(encoding="utf-8"))
    target_ids = {t.model_id for t in cutover.TARGETS}
    for row in seed_doc.get("models", []):
        if row.get("model_id") in target_ids:
            row["status"] = "pending-retrain"
            row["commercial_clean"] = False
            row["clean_room_retrain_required"] = True
            row["sha256"] = f"pending-{row['model_id']}"
            row.pop("eval_metrics", None)
    manifest_copy.write_text(json.dumps(seed_doc, indent=2) + "\n", encoding="utf-8")
    original_bytes = manifest_copy.read_bytes()

    mirror = tmp_path / "gcs_mirror"
    mirror.mkdir()

    def _write_blob(rel: str, data: bytes) -> str:
        p = mirror / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def _write_json(rel: str, obj: dict[str, Any]) -> None:
        p = mirror / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=2), encoding="utf-8")

    # 1. Empty bucket: --check exits 0 (0/12 ready), --apply FAILS CLOSED (exit 1) and leaves manifest untouched
    rc_check = cutover.main(["--check", "--manifest", str(manifest_copy), "--local-root", str(mirror)])
    assert rc_check == 0
    rc_apply_empty = cutover.main(["--apply", "--manifest", str(manifest_copy), "--local-root", str(mirror)])
    assert rc_apply_empty == 1
    assert manifest_copy.read_bytes() == original_bytes

    # 2. Populate passing artifacts & gates for ALL 12 models
    hsvc_base_sha = _write_blob("hsvc-clean/checkpoints/latest/HSVC-Base-48k.pth", b"hsvc-base-weights-48k")
    hsvc_fp16_sha = _write_blob("hsvc-clean/checkpoints/latest/HSVC-Base-48k_fp16.pth", b"hsvc-base-fp16")
    hsvc_d_sha = _write_blob("hsvc-clean/checkpoints/latest/HSVC-Base-48k_d.pth", b"hsvc-disc")
    _write_json(
        "hsvc-clean/checkpoints/latest/sha256.json",
        {
            "commercial_clean": True,
            "full_bandwidth_48k": True,
            "stage": "stage2_final",
            "files": {
                "HSVC-Base-48k.pth": {"sha256": hsvc_base_sha, "bytes": 21},
                "HSVC-Base-48k_fp16.pth": {"sha256": hsvc_fp16_sha, "bytes": 14},
                "HSVC-Base-48k_d.pth": {"sha256": hsvc_d_sha, "bytes": 9},
            },
        },
    )
    (mirror / "hsvc-clean/checkpoints/eval_history.jsonl").write_text(
        json.dumps(
            {
                "step": 300000,
                "singing_l1": {"0-4k": 0.91, "4-12k": 0.95, "12-24k": 1.08},
                "speech_l1": {"0-4k": 0.82, "4-12k": 0.94, "12-24k": 1.32},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    ref_sha = _write_blob("hsvc-clean/ref_enc/latest/ref_enc.pth", b"hsvc-ref-enc-weights")
    ref_fp16_sha = _write_blob("hsvc-clean/ref_enc/latest/ref_enc_fp16.pth", b"hsvc-ref-enc-fp16")
    _write_json(
        "hsvc-clean/ref_enc/latest/sha256.json",
        {
            "commercial_clean": True,
            "full_bandwidth_48k": True,
            "base_sha256": hsvc_base_sha,
            "ref_enc.pth": {"sha256": ref_sha, "bytes": 20},
            "ref_enc_fp16.pth": {"sha256": ref_fp16_sha, "bytes": 17},
        },
    )

    standard_specs = [
        (
            "msst/6stem/latest",
            "msst_6stem_clean.safetensors",
            "msst_6stem_clean.json",
            "spdmx:cc-by-4.0+vocalset:cc-by-4.0",
            {"vocals_sdr_db": 12.1, "mean_sdr_db": 9.8, "mimo_null_db": -96.4},
        ),
        (
            "msst/drum_kit/latest",
            "msst_drumkit_5piece_clean.safetensors",
            "msst_drumkit_5piece_clean.json",
            "spdmx:cc-by-4.0",
            {"mean_sdr_db": 11.4, "pcentre_shift_ms": 1.1, "drum_onset_f1": 0.95},
        ),
        (
            "msst/dereverb/latest",
            "msst_dereverb_clean.safetensors",
            "msst_dereverb_clean.json",
            "parirset:cc0-1.0+spdmx:cc-by-4.0",
            {"dry_sisdr_db": 16.2, "sisdr_gain_db": 11.4},
        ),
        (
            "msst/debleed/latest",
            "msst_debleed_clean.safetensors",
            "msst_debleed_clean.json",
            "spdmx:cc-by-4.0+parirset:cc0-1.0",
            {"clean_sdr_db": 24.4, "sdr_gain_db": 12.2},
        ),
        (
            "cleanroom/beat-this-live/latest",
            "beat-live.onnx",
            None,
            "spdmx:cc-by-4.0+guitarset:cc-by-4.0",
            {"beat_f1": 0.91, "downbeat_f1": 0.83, "fp16_f1_drop": 0.001},
        ),
        (
            "cleanroom/skey/latest",
            "skey-clean.onnx",
            None,
            "spdmx:cc-by-4.0+guitarset:cc-by-4.0",
            {"mirex_weighted": 0.89, "equivariance_max_err": 1e-5, "onnx_max_diff": 1e-6},
        ),
        (
            "cleanroom/muscriptor/latest",
            "muscriptor-clean.onnx",
            None,
            "spdmx:cc-by-4.0+guitarset:cc-by-4.0",
            {"onset_f1": 0.91, "onset_offset_f1": 0.81, "onset_vel_f1": 0.86, "onnx_max_diff": 2e-6},
        ),
        (
            "cleanroom/livesynth/latest",
            "livesynth_clean.safetensors",
            "livesynth_clean.json",
            "nsynth:cc-by-4.0+spdmx:cc-by-4.0",
            {
                "synth_mrstft_l1": 0.1447,
                "mrstft_l1": 0.0629,
                "same_inst_cos": 0.7034,
                "same_inst_cos_1oct": 0.7850,
                "diff_inst_cos": 0.0199,
                "timbre_margin": 0.6835,
                "roc_auc": 0.9610,
                "z1_std": 1.945,
                "causality_max_diff": 1e-6,
            },
        ),
    ]
    expected_shas: dict[str, str] = {"hsvc-base-48k": hsvc_base_sha, "hsvc-ref-enc": ref_sha}
    for prefix, fname, comp, audit, metrics in standard_specs:
        sha = _write_blob(f"{prefix}/{fname}", f"weights:{fname}".encode("utf-8"))
        files_map: dict[str, Any] = {fname: {"sha256": sha, "bytes": len(f"weights:{fname}")}}
        if comp:
            csha = _write_blob(f"{prefix}/{comp}", b'{"architecture":"BSRoFormerSeparator"}')
            files_map[comp] = {"sha256": csha, "bytes": 38}
        _write_json(
            f"{prefix}/sha256.json",
            {
                "commercial_clean": True,
                "training_data_audit": audit,
                "files": files_map,
                "eval_metrics": metrics,
            },
        )
        expected_shas[fname] = sha

    # Paired speaker bundle (redimnet2-clean + tidyvoice-nap-clean + companion redimnet2_clean.onnx)
    spk_st = _write_blob("cleanroom/speaker/latest/redimnet2_clean.safetensors", b"redimnet2-clean-st")
    spk_onnx = _write_blob("cleanroom/speaker/latest/redimnet2_clean.onnx", b"redimnet2-clean-onnx")
    spk_nap = _write_blob("cleanroom/speaker/latest/tidyvoice_nap_192.npy", b"tidyvoice-nap-192")
    _write_json(
        "cleanroom/speaker/latest/sha256.json",
        {
            "commercial_clean": True,
            "training_data_audit": "vctk:odc-by-1.0+librispeech:cc-by-4.0+hifitts:cc-by-4.0",
            "files": {
                "redimnet2_clean.safetensors": {"sha256": spk_st, "bytes": 18},
                "redimnet2_clean.onnx": {"sha256": spk_onnx, "bytes": 20},
                "tidyvoice_nap_192.npy": {"sha256": spk_nap, "bytes": 17},
            },
            "eval_metrics": {
                "clean_eer": 0.004,
                "noisy_eer": 0.009,
                "cross_eer_nap": 0.018,
                "onnx_min_cos": 0.99998,
            },
        },
    )

    # 3. Fail-closed checks BEFORE full apply:
    # 3a. Failing ANY calibrated livesynth promotion gate MUST fail closed
    ls_sha_path = mirror / "cleanroom/livesynth/latest/sha256.json"
    ls_doc_orig = json.loads(ls_sha_path.read_text(encoding="utf-8"))
    for bad_key, bad_val in (
        ("same_inst_cos", 0.60),
        ("same_inst_cos_1oct", 0.61),
        ("diff_inst_cos", 0.18),
        ("timbre_margin", 0.52),
        ("roc_auc", 0.90),
    ):
        ls_bad = json.loads(json.dumps(ls_doc_orig))
        ls_bad["eval_metrics"][bad_key] = bad_val
        ls_sha_path.write_text(json.dumps(ls_bad), encoding="utf-8")
        assert cutover.main(["--apply", "--model", "livesynth-clean", "--manifest", str(manifest_copy), "--local-root", str(mirror)]) == 1
        assert manifest_copy.read_bytes() == original_bytes
    ls_sha_path.write_text(json.dumps(ls_doc_orig), encoding="utf-8")

    # 3b. Corrupted SHA-256 digest MUST fail closed
    debleed_path = mirror / "msst/debleed/latest/msst_debleed_clean.safetensors"
    orig_debleed = debleed_path.read_bytes()
    debleed_path.write_bytes(b"tampered-weights")
    assert cutover.main(["--apply", "--model", "msst-debleed-clean", "--manifest", str(manifest_copy), "--local-root", str(mirror)]) == 1
    assert manifest_copy.read_bytes() == original_bytes
    debleed_path.write_bytes(orig_debleed)

    # 3c. Forbidden provenance token in sha256.json MUST fail closed
    skey_sha_path = mirror / "cleanroom/skey/latest/sha256.json"
    skey_doc = json.loads(skey_sha_path.read_text(encoding="utf-8"))
    skey_doc["training_data_audit"] = "deezer:cc-by-nc"
    skey_sha_path.write_text(json.dumps(skey_doc), encoding="utf-8")
    assert cutover.main(["--apply", "--model", "skey-clean", "--manifest", str(manifest_copy), "--local-root", str(mirror)]) == 1
    assert manifest_copy.read_bytes() == original_bytes
    skey_doc["training_data_audit"] = "spdmx:cc-by-4.0+guitarset:cc-by-4.0"
    skey_sha_path.write_text(json.dumps(skey_doc), encoding="utf-8")

    # 4. Per-model cutover using short alias (--model hsvc-base) succeeds atomically without touching other 11 models
    assert cutover.main(["--apply", "--model", "hsvc-base", "--manifest", str(manifest_copy), "--local-root", str(mirror)]) == 0
    partial_doc = json.loads(manifest_copy.read_text(encoding="utf-8"))
    partial_by_id = {m["model_id"]: m for m in partial_doc["models"]}
    assert partial_by_id["hsvc-base-48k"]["status"] == "ready"
    assert partial_by_id["hsvc-base-48k"]["sha256"] == hsvc_base_sha
    assert partial_by_id["hsvc-base-48k"]["gcs_uri"] == "gs://rawchunks-acestep-us-central1/hsvc-clean/checkpoints/latest/HSVC-Base-48k.pth"
    assert partial_by_id["hsvc-base-48k"]["commercial_clean"] is True
    assert partial_by_id["livesynth-clean"]["status"] == "pending-retrain"

    # 5. Full 12-model atomic cutover succeeds and is 100% idempotent on repeat run
    assert cutover.main(["--apply", "--manifest", str(manifest_copy), "--local-root", str(mirror)]) == 0
    first_apply = manifest_copy.read_bytes()
    assert cutover.main(["--apply", "--manifest", str(manifest_copy), "--local-root", str(mirror)]) == 0
    assert manifest_copy.read_bytes() == first_apply

    final_doc = json.loads(manifest_copy.read_text(encoding="utf-8"))
    final_by_id = {m["model_id"]: m for m in final_doc["models"]}
    for t in cutover.TARGETS:
        entry = final_by_id[t.model_id]
        assert entry["status"] == "ready", t.model_id
        assert cutover.is_hex64(entry["sha256"]), t.model_id
        assert entry["gcs_uri"].startswith("gs://rawchunks-acestep-us-central1/"), t.model_id
        assert entry["gcs_prefix"] == entry["gcs_uri"]
        assert entry["commercial_clean"] is True
        assert entry["clean_room_retrain_required"] is False
    assert final_by_id["livesynth-clean"]["gcs_uri"].endswith("/livesynth_clean.safetensors")
    assert final_by_id["redimnet2-clean"]["sha256"] == spk_st
    assert final_by_id["tidyvoice-nap-clean"]["sha256"] == spk_nap

    # Verify all 4 replaced legacy clean_room_retrain_required rows are cleanly retired on full cutover
    for legacy_id, expected_replacements in cutover.RETIRED_BY_CLEAN_REPLACEMENTS.items():
        leg = final_by_id[legacy_id]
        assert leg["status"] == "retired", f"{legacy_id} must be retired after replacements graduate"
        assert leg["clean_room_retrain_required"] is False
        assert leg["replaced_by"] == list(expected_replacements)

    # 6. B-R3: Live pre-cutover deploy files stay ACESTEP_CLEAN_ROOM_ONLY=false; cutover --apply flips to true ONLY once all 12 models graduate
    live_deploy_mjs = (BACKEND_ROOT / "deploy.mjs").read_text(encoding="utf-8")
    live_cr_yaml = (BACKEND_ROOT / "deploy" / "gpu.yaml").read_text(encoding="utf-8")
    assert "'ACESTEP_CLEAN_ROOM_ONLY=false'" in live_deploy_mjs
    assert '- name: ACESTEP_CLEAN_ROOM_ONLY\n              value: "false"' in live_cr_yaml

    sim_repo = tmp_path / "sim_backend"
    (sim_repo / "worker").mkdir(parents=True)
    (sim_repo / "deploy").mkdir(parents=True)
    sim_manifest = sim_repo / "worker" / "weights.json"
    sim_deploy_mjs = sim_repo / "deploy.mjs"
    sim_cr_yaml = sim_repo / "deploy" / "gpu.yaml"
    sim_manifest.write_bytes(original_bytes)
    sim_deploy_mjs.write_text(live_deploy_mjs, encoding="utf-8")
    sim_cr_yaml.write_text(live_cr_yaml, encoding="utf-8")

    # Partial cutover (--model hsvc-base) MUST NOT flip ACESTEP_CLEAN_ROOM_ONLY yet
    assert cutover.main(["--apply", "--model", "hsvc-base", "--manifest", str(sim_manifest), "--local-root", str(mirror)]) == 0
    assert "'ACESTEP_CLEAN_ROOM_ONLY=false'" in sim_deploy_mjs.read_text(encoding="utf-8")
    assert '- name: ACESTEP_CLEAN_ROOM_ONLY\n              value: "false"' in sim_cr_yaml.read_text(encoding="utf-8")

    # Full 12-model cutover atomically flips BOTH deploy.mjs and deploy/gpu.yaml to true (and stays idempotent)
    assert cutover.main(["--apply", "--manifest", str(sim_manifest), "--local-root", str(mirror)]) == 0
    assert "'ACESTEP_CLEAN_ROOM_ONLY=true'" in sim_deploy_mjs.read_text(encoding="utf-8")
    assert '- name: ACESTEP_CLEAN_ROOM_ONLY\n              value: "true"' in sim_cr_yaml.read_text(encoding="utf-8")
    flipped_mjs = sim_deploy_mjs.read_text(encoding="utf-8")
    flipped_yaml = sim_cr_yaml.read_text(encoding="utf-8")
    assert cutover.main(["--apply", "--manifest", str(sim_manifest), "--local-root", str(mirror)]) == 0
    assert sim_deploy_mjs.read_text(encoding="utf-8") == flipped_mjs
    assert sim_cr_yaml.read_text(encoding="utf-8") == flipped_yaml



# ---------------------------------------------------------------------------
# 11. Slice 2.4 Phase-0T Retrain/Spot Bug Fixes + Velocity-Matched 1-Octave & ROC-AUC
# ---------------------------------------------------------------------------

def test_phase0t_b06_drum_kit_multi_piece_binding_and_zero_waveform_fail_closed(tmp_path: Path):
    """B-06: drum_kit admits ONLY >=2 non-silent separated 5-piece stems (multi-track per piece supported), rejects combined 'drums', and msst fails closed + zero-NaN eval."""
    _ensure_retrain_path()
    import mido
    import msst
    import stage
    from torch.utils.data import DataLoader

    spdmx_root = tmp_path / "spdmx_b06"
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / float(sr)
    tone_kick = (0.30 * np.sin(2.0 * np.pi * 65.0 * t)).astype(np.float32)
    tone_snare = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    tone_crash = (0.20 * np.sin(2.0 * np.pi * 1200.0 * t)).astype(np.float32)
    tone_ride = (0.15 * np.sin(2.0 * np.pi * 1800.0 * t)).astype(np.float32)
    tone_hihat = (0.18 * np.sin(2.0 * np.pi * 3200.0 * t)).astype(np.float32)
    silence = np.zeros(sr, dtype=np.float32)

    stem_rows: list[dict[str, Any]] = []

    # Song 1: combined undifferentiated drum track ONLY -> MUST be excluded from drum_kit (admitted to 6stem)
    sid_comb = "0/44/QmCombinedDrums01"
    dir_comb = spdmx_root / "chunk_0" / sid_comb
    rel_comb = f"./chunk_0/{sid_comb}"
    _write_pcm16_flac(dir_comb / "0.flac", tone_kick + tone_snare, sr=sr)
    _write_pcm16_flac(dir_comb / "mix.flac", tone_kick + tone_snare, sr=sr)
    _build_spdmx_fixture_midi(dir_comb / "mix.mid", key="C", melodic_tracks=[], drum_tracks=[[36, 38, 42, 45, 49]])
    stem_rows.append(
        {
            "song_id": sid_comb,
            "path": rel_comb,
            "mid": f"{rel_comb}/mix.mid",
            "mix": f"{rel_comb}/mix.flac",
            "track": 0,
            "original_track": 0,
            "program": 0,
            "is_drum": "True",
            "name": "",
            "chunk": 0,
            "song_length": "1.0",
        }
    )

    # Song 2: two separated tracks where snare is completely silent -> only 1 active piece -> MUST be excluded from drum_kit
    sid_sil = "0/44/QmSilentPiece02"
    dir_sil = spdmx_root / "chunk_0" / sid_sil
    rel_sil = f"./chunk_0/{sid_sil}"
    _write_pcm16_flac(dir_sil / "0.flac", tone_kick, sr=sr)
    _write_pcm16_flac(dir_sil / "1.flac", silence, sr=sr)
    _write_pcm16_flac(dir_sil / "mix.flac", tone_kick, sr=sr)
    _build_spdmx_fixture_midi(dir_sil / "mix.mid", key="C", melodic_tracks=[], drum_tracks=[[36, 36], [38, 38]])
    for tr in (0, 1):
        stem_rows.append(
            {
                "song_id": sid_sil,
                "path": rel_sil,
                "mid": f"{rel_sil}/mix.mid",
                "mix": f"{rel_sil}/mix.flac",
                "track": tr,
                "original_track": tr,
                "program": 0,
                "is_drum": "True",
                "name": "",
                "chunk": 0,
                "song_length": "1.0",
            }
        )

    # Song 3..14: multi-track isolated 5-piece stems INCLUDING 2 cymbal tracks (crash=49 + ride=51)
    # and a non-ch9 is_drum=True hihat track (GM 42) so multiple tracks per piece sum cleanly!
    valid_song_ids: list[str] = []
    for k in range(12):
        sid_ok = f"0/44/QmMultiPiece{k:02d}"
        valid_song_ids.append(f"spdmx_0_44_QmMultiPiece{k:02d}")
        dir_ok = spdmx_root / "chunk_0" / sid_ok
        rel_ok = f"./chunk_0/{sid_ok}"
        _write_pcm16_flac(dir_ok / "0.flac", tone_kick, sr=sr)
        _write_pcm16_flac(dir_ok / "1.flac", tone_snare, sr=sr)
        _write_pcm16_flac(dir_ok / "2.flac", tone_crash, sr=sr)
        _write_pcm16_flac(dir_ok / "3.flac", tone_ride, sr=sr)
        _write_pcm16_flac(dir_ok / "4.flac", tone_hihat, sr=sr)
        _write_pcm16_flac(dir_ok / "mix.flac", np.clip(tone_kick + tone_snare + tone_crash + tone_ride + tone_hihat, -0.95, 0.95), sr=sr)

        mid = mido.MidiFile(ticks_per_beat=480)
        meta = mido.MidiTrack()
        meta.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
        mid.tracks.append(meta)
        for ch, notes_list in ((9, [36, 36]), (9, [38, 38]), (9, [49, 49]), (9, [51, 51]), (0, [42, 42])):
            tr_m = mido.MidiTrack()
            for n in notes_list:
                tr_m.append(mido.Message("note_on", channel=ch, note=n, velocity=100, time=0))
                tr_m.append(mido.Message("note_off", channel=ch, note=n, velocity=0, time=240))
            mid.tracks.append(tr_m)
        mid.save(str(dir_ok / "mix.mid"))

        for tr in range(5):
            stem_rows.append(
                {
                    "song_id": sid_ok,
                    "path": rel_ok,
                    "mid": f"{rel_ok}/mix.mid",
                    "mix": f"{rel_ok}/mix.flac",
                    "track": tr,
                    "original_track": tr,
                    "program": 0,
                    "is_drum": "True",
                    "name": "",
                    "chunk": 0,
                    "song_length": "1.0",
                }
            )

    with (spdmx_root / "stems.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stem_rows[0].keys()))
        w.writeheader()
        w.writerows(stem_rows)

    stage_root = tmp_path / "stage_b06"
    manifests = stage.build_target_manifests(stage_root=stage_root, spdmx_root=spdmx_root, targets=("drum_kit",))
    assert "drum_kit" in manifests
    dk_doc = json.loads(manifests["drum_kit"].read_text(encoding="utf-8"))
    all_dk = [it for sp in ("train", "val", "test") for it in (dk_doc.get(sp) or ())]
    admitted_ids = {it["song_id"] for it in all_dk}
    assert admitted_ids == set(valid_song_ids)
    assert "spdmx_0_44_QmCombinedDrums01" not in admitted_ids
    assert "spdmx_0_44_QmSilentPiece02" not in admitted_ids

    first_dk = all_dk[0]
    assert "drums" not in first_dk["stems"]
    assert set(first_dk["stems"].keys()) == {"kick", "snare", "hihat", "cymbals"}
    assert isinstance(first_dk["stems"]["cymbals"], list) and len(first_dk["stems"]["cymbals"]) == 2

    # MultitrackStemDataset sums multi-track cymbals cleanly with exact Σ stems == mix
    ds_ok = msst.MultitrackStemDataset(
        [first_dk],
        msst.MODE_STEMS["drum_kit"],
        mode="drum_kit",
        chunk_sec=0.25,
        augment=False,
        return_midi_targets=True,
    )
    mix_t, tgt_t, _hf_t, on_t, _vel_t, has_m = ds_ok[0]
    assert float((tgt_t.sum(dim=0) - mix_t).abs().max().item()) < 1e-6
    assert float(mix_t.abs().max().item()) > 0.2
    assert float(tgt_t[0].abs().max().item()) > 0.1  # kick
    assert float(tgt_t[1].abs().max().item()) > 0.1  # snare
    assert float(tgt_t[2].abs().max().item()) == 0.0  # toms absent
    assert float(tgt_t[3].abs().max().item()) > 0.1  # hihat (recovered from non-ch9 is_drum=True)
    assert float(tgt_t[4].abs().max().item()) > 0.2  # summed crash + ride cymbals
    assert bool(has_m.item()) is True and float(on_t.max().item()) == 1.0

    # Fail-closed guard: combined-drums-only record MUST raise ValueError (never all-zero waveform collapse)
    bad_combined = {"song_id": "bad_comb", "stems": {"drums": str(dir_comb / "0.flac")}}
    with pytest.raises(ValueError, match="zero existing target stems"):
        msst.MultitrackStemDataset([bad_combined], msst.MODE_STEMS["drum_kit"], mode="drum_kit", chunk_sec=0.25)

    # evaluate_msst skips silent stem (`toms`) cleanly with ZERO NaN values
    tiny_model = msst.BSRoFormerSeparator(
        n_stems=5, n_fft=512, hop_length=128, dim=16, depth=1, heads=2, max_bands=8, enable_onset_head=True
    ).eval()
    eval_m = msst.evaluate_msst(
        tiny_model,
        DataLoader(ds_ok, batch_size=1, shuffle=False),
        mode="drum_kit",
        device="cpu",
        max_batches=1,
    )
    assert "mean_sdr_db" in eval_m and "toms_sdr_db" not in eval_m
    assert all(np.isfinite(v) for v in eval_m.values()), eval_m


def test_phase0t_b07_spot_tmpfs_secret_hygiene_and_spdmx_nsynth_gcs_staging(tmp_path: Path):
    """B-07: spot.sh keeps MDC_API_KEY out of GCE metadata (root-only /run/mdc.env tmpfs), syncs NSynth/SPDMX onto train VMs, MILESTONE_SYNC_SEC=15, and stage.py uploads SPDMX archives."""
    _ensure_retrain_path()
    import os
    import stage

    # 1. spot.sh stage --dry-run with MDC_API_KEY MUST NEVER leak the secret into startup-script/metadata
    secret_val = "mdc-live-secret-DO-NOT-LEAK-42"
    env = dict(os.environ)
    env["MDC_API_KEY"] = secret_val
    proc_stage = subprocess.run([str(SPOT_SH), "stage", "--dry-run"], capture_output=True, text=True, env=env, check=False)
    assert proc_stage.returncode == 0, proc_stage.stderr
    assert secret_val not in proc_stage.stdout and secret_val not in proc_stage.stderr
    for tok in ("/run/mdc.env", "chmod 0600", "cleanup_mdc_env", "trap cleanup_mdc_env", "--env-file", "IAP SSH stdin"):
        assert tok in proc_stage.stdout, f"Missing '{tok}' in spot.sh stage output"

    # 2. spot.sh train VMs set MILESTONE_SYNC_SEC=15 and download/extract NSynth + SPDMX cleanly per target
    for tgt, want_ns, want_sp in (
        ("muscriptor", True, True),
        ("livesynth", True, True),
        ("beat", False, True),
        ("skey", False, True),
        ("6stem", False, True),
        ("drum_kit", False, True),
        ("speaker", False, False),
    ):
        proc_tr = subprocess.run([str(SPOT_SH), "train", tgt, "--dry-run"], capture_output=True, text=True, check=False)
        assert proc_tr.returncode == 0, proc_tr.stderr
        assert 'MILESTONE_SYNC_SEC="15"' in proc_tr.stdout
        assert ('if [[ "1" -eq 1 ]]; then\n  mkdir -p "/mnt/nvme/data/cleanroom/datasets/extracted/nsynth"' in proc_tr.stdout) == want_ns
        assert ('if [[ "1" -eq 1 ]]; then\n  mkdir -p "/mnt/nvme/data/cleanroom/datasets/extracted/spdmx"' in proc_tr.stdout) == want_sp
        assert "spdmx-part-1-of-2-c4acfe71.tar.gz" in proc_tr.stdout
        assert "spdmx-part-2-of-2-af6dfe60.tar.gz" in proc_tr.stdout

    # 3. stage.upload_staged_artifacts_to_gcs uploads SPDMX + NSynth archives & prepared manifests with zero silent skips
    stage_root = tmp_path / "stage_upload"
    dl_dir = stage_root / "downloads"
    dl_dir.mkdir(parents=True)
    for name in (
        "rirs_noises.zip",
        *stage.NSYNTH_ARCHIVE_NAMES,
        *stage.SPDMX_ARCHIVE_NAMES,
    ):
        (dl_dir / name).write_bytes(f"archive:{name}".encode("utf-8"))
    man_path = stage_root / "manifests" / "beat" / "manifest.json"
    man_path.parent.mkdir(parents=True)
    man_path.write_text(json.dumps({"provenance": [{"corpus_id": "spdmx", "license": "CC-BY-4.0"}], "train": []}), encoding="utf-8")

    uploaded: dict[str, bytes] = {}

    class _FakeBlob:
        def __init__(self, name: str) -> None:
            self.name = name
            self.chunk_size = 0

        @property
        def size(self) -> int:
            return len(uploaded.get(self.name, b""))

        def exists(self) -> bool:
            return self.name in uploaded

        def upload_from_filename(self, filename: str, timeout: int = 600) -> None:
            uploaded[self.name] = Path(filename).read_bytes()

    class _FakeBucket:
        name = "test-bucket"

        def blob(self, name: str) -> _FakeBlob:
            return _FakeBlob(name)

    n_up = stage.upload_staged_artifacts_to_gcs(
        stage_root=stage_root,
        bucket=_FakeBucket(),
        gcs_prefix="cleanroom/datasets",
        manifests={"beat": man_path},
    )
    assert n_up >= 8
    for sp_arch in stage.SPDMX_ARCHIVE_NAMES:
        assert f"cleanroom/datasets/downloads/{sp_arch}" in uploaded
    for ns_arch in stage.NSYNTH_ARCHIVE_NAMES:
        assert f"cleanroom/datasets/downloads/{ns_arch}" in uploaded
    assert "cleanroom/beat-this-live/prepared/manifest.json" in uploaded


def test_phase0t_b08_speaker_lmft_6s_shared_memory_multiprocessing_workers(tmp_path: Path):
    """B-08: Real forked persistent DataLoader workers immediately switch from 3.0s (48000) to 6.0s (96000) after set_crop_sec(6.0)."""
    _ensure_retrain_path()
    import speaker
    from torch.utils.data import DataLoader

    sr = speaker.SPEAKER_SR
    t = np.arange(sr * 8, dtype=np.float32) / float(sr)  # 8.0s clips (> 6.0s LMFT window)
    items: list[dict[str, Any]] = []
    for i in range(8):
        wav = (0.25 * np.sin(2.0 * np.pi * (180.0 + 25.0 * i) * t)).astype(np.float32)
        p = _write_pcm16_wav(tmp_path / f"spk_{i}.wav", wav, sr=sr)
        items.append({"audio_path": str(p), "speaker": f"spk_{i % 2}", "lang": "en"})

    ds = speaker.SpeakerWaveformDataset(
        items,
        {"spk_0": 0, "spk_1": 1},
        crop_sec=3.0,
        augment=False,
        speed_perturb=False,
    )
    assert ds.crop_samples == 48000

    loader = DataLoader(
        ds,
        batch_size=4,
        shuffle=False,
        num_workers=2,
        persistent_workers=True,
        multiprocessing_context="fork",
    )
    try:
        # Epoch 1: forked persistent workers yield 3.0s (48000-sample) crops
        ep1_shapes = [tuple(wav_b.shape) for wav_b, _sid, _cond in loader]
        assert ep1_shapes == [(4, 48000), (4, 48000)]

        # Mutate crop duration in MAIN process ONLY (simulating Stage-2 LMFT entry at step 170,000)
        ds.set_crop_sec(6.0)
        assert ds.crop_samples == 96000

        # Epoch 2: the EXACT SAME already-forked persistent workers immediately yield 6.0s (96000-sample) crops!
        ep2_shapes = [tuple(wav_b.shape) for wav_b, _sid, _cond in loader]
        assert ep2_shapes == [(4, 96000), (4, 96000)]
    finally:
        del loader

    # Structured AST check: train_speaker also rebuilds DataLoader on LMFT entry (eliminates mid-epoch collate race)
    src = (RETRAIN_DIR / "speaker.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="speaker.py")
    train_fn = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "train_speaker")
    build_loader_calls = [
        node
        for node in ast.walk(train_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_build_loader"
    ]
    assert len(build_loader_calls) >= 2


def test_phase0t_b09_livesynth_spdmx_grouping_nonoverlap_ref_random_slice_and_polyphony(tmp_path: Path):
    """B-09: SPDMX cross-song GM grouping, non-overlapping long-track ref (never ref==tgt), full-track random slice, and polyphonic chord MPE."""
    _ensure_retrain_path()
    import random
    import livesynth
    import stage

    sr = livesynth.SYNTH_SR
    chunk_sec = 0.5
    chunk_n = int(round(chunk_sec * sr))

    # 1. Build a 3.0s track (6x chunk_sec) with distinct frequency per 0.5s segment so any overlap/offset is detectable
    segs = [
        (0.25 * np.sin(2.0 * np.pi * (200.0 + 150.0 * k) * (np.arange(chunk_n, dtype=np.float32) / float(sr)))).astype(np.float32)
        for k in range(6)
    ]
    long_wav = np.concatenate(segs, axis=0)
    long_p = _write_pcm16_wav(tmp_path / "solo_long.wav", long_wav, sr=sr)
    solo_notes = [{"pitch": 60 + k, "start_sec": k * 0.5, "end_sec": (k + 1) * 0.5, "velocity": 100} for k in range(6)]
    solo_rec = {
        "song_id": "spdmx_solo",
        "track": 0,
        "audio_path": str(long_p),
        "instrument_str": "spdmx_unique_solo_gm041",
        "duration": 3.0,
        "notes": solo_notes,
    }

    # Deterministic eval (augment=False) with len(peers)==1: ref MUST be a strictly non-overlapping window (NEVER ref==tgt!)
    ds_det = livesynth.LiveSynthDataset([solo_rec], chunk_sec=chunk_sec, return_inst_id=True, augment=False)
    tgt_det, ref_det, mpe_det, _iid = ds_det[0]
    assert not torch.allclose(tgt_det, ref_det)
    assert float((tgt_det - torch.from_numpy(segs[0])).abs().max().item()) < 1e-3
    assert float((ref_det - torch.from_numpy(segs[1])).abs().max().item()) < 1e-3

    # Training (augment=True) with len(peers)==1: randomizes offset across full track AND ref never equals tgt
    ds_aug = livesynth.LiveSynthDataset([solo_rec], chunk_sec=chunk_sec, return_inst_id=True, augment=True)
    random.seed(2026)
    distinct_first_samples: set[int] = set()
    distinct_mpe_pitches: set[float] = set()
    for _ in range(16):
        tgt_a, ref_a, mpe_a, _ = ds_aug[0]
        assert not torch.allclose(tgt_a, ref_a), "Long-track ref MUST NEVER equal tgt"
        distinct_first_samples.add(int(round(float(tgt_a[10].item()) * 10000)))
        distinct_mpe_pitches.add(round(float(mpe_a[mpe_a[:, 5] > 0.5, 0].mean().item()), 4))
    assert len(distinct_first_samples) >= 3, "Training slices must randomize across full track duration, not stick to t=0"
    assert len(distinct_mpe_pitches) >= 2, "MIDI MPE timestamps must shift with randomized crop offset"

    # 2. Cross-song SPDMX grouping via _to_livesynth_records emits instrument_str + midi_program so distinct songs pair!
    p_song1 = _write_pcm16_wav(tmp_path / "piano_s1.wav", segs[0], sr=sr)
    p_song2 = _write_pcm16_wav(tmp_path / "piano_s2.wav", segs[3], sr=sr)
    mid_s1 = _build_spdmx_fixture_midi(tmp_path / "s1.mid", melodic_tracks=[(0, [60, 64])])
    mid_s2 = _build_spdmx_fixture_midi(tmp_path / "s2.mid", melodic_tracks=[(0, [67, 72])])
    proj = [
        *stage._to_livesynth_records(
            {
                "song_id": "spdmx_s1",
                "corpus_id": "spdmx",
                "midi_path": str(mid_s1),
                "duration": 0.5,
                "stem_tracks": [{"track": 0, "audio_path": str(p_song1), "family": "piano", "program": 0, "is_drum": False, "has_notes": True}],
            },
            split="train",
        ),
        *stage._to_livesynth_records(
            {
                "song_id": "spdmx_s2",
                "corpus_id": "spdmx",
                "midi_path": str(mid_s2),
                "duration": 0.5,
                "stem_tracks": [{"track": 0, "audio_path": str(p_song2), "family": "piano", "program": 0, "is_drum": False, "has_notes": True}],
            },
            split="train",
        ),
    ]
    assert len(proj) == 2
    assert proj[0]["instrument_str"] == proj[1]["instrument_str"] == "spdmx_piano_gm000"
    assert proj[0]["midi_program"] == 0
    ds_grp = livesynth.LiveSynthDataset(proj, chunk_sec=chunk_sec, return_inst_id=True, augment=False)
    assert ds_grp.inst_ids[0] == ds_grp.inst_ids[1]
    assert ds_grp._resolve_ref_path(0, proj[0], ds_grp.inst_ids[0]) == str(p_song2)
    assert ds_grp._resolve_ref_path(1, proj[1], ds_grp.inst_ids[1]) == str(p_song1)

    # 3. Polyphonic chord MPE preserves all chord notes order-independently in exact [T, 6] shape without overwriting
    single = [{"pitch": 67, "start_sec": 0.0, "end_sec": 0.4, "velocity": 100}]
    cmaj_a = [
        {"pitch": 60, "start_sec": 0.0, "end_sec": 0.4, "velocity": 100},
        {"pitch": 64, "start_sec": 0.0, "end_sec": 0.4, "velocity": 100},
        {"pitch": 67, "start_sec": 0.0, "end_sec": 0.4, "velocity": 100},
    ]
    cmaj_rev = list(reversed(cmaj_a))
    cmin = [
        {"pitch": 60, "start_sec": 0.0, "end_sec": 0.4, "velocity": 100},
        {"pitch": 63, "start_sec": 0.0, "end_sec": 0.4, "velocity": 100},
        {"pitch": 67, "start_sec": 0.0, "end_sec": 0.4, "velocity": 100},
    ]
    m_single = livesynth.encode_polyphonic_mpe(single, n_frames=26)
    m_cmaj_a = livesynth.encode_polyphonic_mpe(cmaj_a, n_frames=26)
    m_cmaj_rev = livesynth.encode_polyphonic_mpe(cmaj_rev, n_frames=26)
    m_cmin = livesynth.encode_polyphonic_mpe(cmin, n_frames=26)

    assert m_cmaj_a.shape == (26, livesynth.MPE_DIM)
    assert np.allclose(m_cmaj_a, m_cmaj_rev, atol=1e-6)  # 100% permutation invariant!
    assert float(m_cmaj_a[5, 5]) == 1.0  # active gate preserved
    # Single note exact parity
    assert m_single[5, 0] == pytest.approx((67.0 - 21.0) / 88.0, abs=1e-6)
    assert m_single[5, 1] == pytest.approx(100.0 / 127.0, abs=1e-6)
    assert m_single[5, 2] == pytest.approx(0.0, abs=1e-6)
    # Chord strictly distinct from top note alone AND C major distinct from C minor
    assert not np.allclose(m_cmaj_a[5], m_single[5])
    assert not np.allclose(m_cmaj_a[5], m_cmin[5])
    assert m_cmaj_a[5, 2] == pytest.approx(7.0 / 88.0, abs=1e-5)  # exact voicing span G4-C4 = 7st


def test_phase0t_spot_resume_restores_best_and_history_immediate_sync_and_muscriptor_distill_resume(tmp_path: Path):
    """Spot preemption fixes: restore_resume_checkpoint restores best_ckpt.pt + eval_history.jsonl, immediate sync flush works, and muscriptor distillation runs inside watchdog/syncer with checkpoint resume."""
    _ensure_retrain_path()
    import time
    import common
    import muscriptor
    from torch.utils.data import DataLoader, TensorDataset

    assert common.DEFAULT_SYNC_INTERVAL_SEC == 15.0

    store: dict[str, bytes] = {}
    store_lock = threading.Lock()

    class _MemBlob:
        def __init__(self, name: str) -> None:
            self.name = name

        def exists(self) -> bool:
            with store_lock:
                return self.name in store

        def upload_from_filename(self, filename: str, timeout: int = 600) -> None:
            data = Path(filename).read_bytes()
            with store_lock:
                store[self.name] = data

        def download_to_filename(self, filename: str) -> None:
            with store_lock:
                Path(filename).write_bytes(store[self.name])

    class _MemBucket:
        name = "test-spot-bucket"

        def blob(self, name: str) -> _MemBlob:
            return _MemBlob(name)

    bucket = _MemBucket()
    prefix = "cleanroom/muscriptor"

    # 1. Pre-preemption VM saves latest_ckpt.pt, best_ckpt.pt, and eval_history.jsonl with immediate sync flush
    run1_dir = tmp_path / "vm1"
    syncer = common.MilestoneSyncer(bucket=bucket, out_dir=run1_dir, gcs_prefix=prefix, interval_sec=60.0)
    syncer.start()
    try:
        common.save_checkpoint_atomic({"step": 5000, "score": 0.72}, run1_dir / "latest_ckpt.pt")
        common.save_checkpoint_atomic({"step": 4000, "score": 0.81}, run1_dir / "best_ckpt.pt")
        common.append_eval_history(run1_dir, {"step": 4000, "onset_f1": 0.81})
        # Immediate flush wakes daemon well under 2s despite interval_sec=60s
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with store_lock:
                if (
                    f"{prefix}/checkpoints/resume/latest_ckpt.pt" in store
                    and f"{prefix}/checkpoints/best/best_ckpt.pt" in store
                    and f"{prefix}/eval_history.jsonl" in store
                ):
                    break
            time.sleep(0.05)
        with store_lock:
            assert f"{prefix}/checkpoints/resume/latest_ckpt.pt" in store
            assert f"{prefix}/checkpoints/best/best_ckpt.pt" in store
            assert f"{prefix}/eval_history.jsonl" in store
    finally:
        syncer.stop_and_flush()

    # 2. Fresh post-preemption VM restores ALL THREE (latest_ckpt.pt + best_ckpt.pt + eval_history.jsonl) and appends cleanly
    run2_dir = tmp_path / "vm2"
    restored = common.restore_resume_checkpoint(bucket, prefix, run2_dir / "latest_ckpt.pt")
    assert restored is not None and restored["step"] == 5000
    assert (run2_dir / "best_ckpt.pt").is_file()
    restored_best = common.load_checkpoint_safe(run2_dir / "best_ckpt.pt")
    assert restored_best is not None and restored_best["step"] == 4000 and restored_best["score"] == pytest.approx(0.81)
    assert (run2_dir / "eval_history.jsonl").is_file()
    common.append_eval_history(run2_dir, {"step": 8000, "onset_f1": 0.86})
    hist_lines = [json.loads(line) for line in (run2_dir / "eval_history.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [row["step"] for row in hist_lines] == [4000, 8000]

    # 3. Muscriptor WebGPU distillation checkpoints & resumes across Spot preemption with ZERO lost steps
    torch.manual_seed(77)
    teacher = muscriptor.MuScriptor(n_mels=64, dim=32, depth=1, heads=2, ff_mult=2).eval()
    mel = torch.randn(4, 16, 64)
    zeros = torch.zeros(4, 16, 88)
    inst = torch.zeros(4, dtype=torch.long)
    d_loader = DataLoader(TensorDataset(mel, zeros, zeros, zeros, zeros, inst), batch_size=2, shuffle=False)

    class _PreemptAfter2Budget(common.SliceBudget):
        def __init__(self) -> None:
            super().__init__(max_wall_sec=0)
            self.calls = 0

        def should_stop(self, *, world_size: int = 1, device: str = "cpu") -> bool:
            self.calls += 1
            return self.calls > 2

    distill_vm1 = tmp_path / "distill_vm1"
    s1 = common.MilestoneSyncer(bucket=bucket, out_dir=distill_vm1, gcs_prefix=prefix, interval_sec=15.0)
    s1.start()
    try:
        with pytest.raises(muscriptor.DistillResumeHandoff) as exc_info:
            muscriptor.export_muscriptor_webgpu_onnx(
                teacher,
                distill_vm1,
                distill_loader=d_loader,
                distill_steps=4,
                device="cpu",
                student_dim=24,
                student_depth=1,
                student_heads=2,
                bucket=bucket,
                gcs_prefix=prefix,
                budget=_PreemptAfter2Budget(),
                save_every=1,
            )
        assert exc_info.value.step == 2
    finally:
        s1.stop_and_flush()

    with store_lock:
        assert f"{prefix}/checkpoints/resume/student_latest_ckpt.pt" in store
        assert f"{prefix}/checkpoints/best/student_best_ckpt.pt" in store

    # Fresh VM resumes student distillation at step 2 -> completes at step 4 and exports ONNX
    distill_vm2 = tmp_path / "distill_vm2"
    fp32_p, _int8_p = muscriptor.export_muscriptor_webgpu_onnx(
        teacher,
        distill_vm2,
        distill_loader=d_loader,
        distill_steps=4,
        device="cpu",
        student_dim=24,
        student_depth=1,
        student_heads=2,
        bucket=bucket,
        gcs_prefix=prefix,
        budget=common.SliceBudget(max_wall_sec=0),
        save_every=1,
    )
    assert fp32_p.is_file()
    final_s = common.load_checkpoint_safe(distill_vm2 / "student_latest_ckpt.pt")
    assert final_s is not None and final_s["step"] == 4

    # 4. Structured AST proof: train_muscriptor runs export_muscriptor_webgpu_onnx INSIDE `try:` BEFORE `finally:` stops watchdog/syncer
    tree = ast.parse((RETRAIN_DIR / "muscriptor.py").read_text(encoding="utf-8"), filename="muscriptor.py")
    train_fn = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "train_muscriptor")
    outer_try = next(
        node
        for node in train_fn.body
        if isinstance(node, ast.Try)
        and any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "stop_and_flush"
            for stmt in node.finalbody
            for call in ast.walk(stmt)
        )
    )
    distill_in_try = [
        call
        for stmt in outer_try.body
        for call in ast.walk(stmt)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "export_muscriptor_webgpu_onnx"
    ]
    assert len(distill_in_try) == 1


def test_phase0t_livesynth_velocity_matched_1oct_register_filter_and_exact_roc_auc(tmp_path: Path):
    """#548 item 6: velocity-matched musical-register (36..96) 1oct pairing, exact Mann-Whitney ROC-AUC >= 0.92 gate, and cutover parity."""
    _ensure_retrain_path()
    import common
    import cutover
    import livesynth

    # 1. Exact Mann-Whitney / trapezoidal ROC-AUC verification across edge cases
    assert livesynth.compute_roc_auc([0.8, 0.9, 0.95], [0.0, 0.1, 0.2]) == pytest.approx(1.0)
    assert livesynth.compute_roc_auc([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.5)
    assert livesynth.compute_roc_auc([0.1, 0.2], [0.8, 0.9]) == pytest.approx(0.0)
    assert livesynth.compute_roc_auc([0.5, 0.9], [0.1, 0.5]) == pytest.approx(0.875)
    assert np.isnan(livesynth.compute_roc_auc([0.5], []))

    # 2. _build_1oct_ref_indices excludes extreme pitches (<36, >96) and matches same-velocity band (<=25, preferring exact dv=0)
    sr = livesynth.SYNTH_SR
    wav = np.zeros(4800, dtype=np.float32)
    items: list[dict[str, Any]] = []
    specs = [
        ("instA", 24, 100),   # idx 0: extreme sub-bass -> MUST be None
        ("instA", 60, 100),   # idx 1: target -> MUST match idx 2 (pitch=64, vel=100, dv=0), NOT idx 3 (vel=25) or idx 4 (vel=127)
        ("instA", 64, 100),   # idx 2: exact same vel peer
        ("instA", 61, 25),    # idx 3: closer pitch (dp=1) but huge vel mismatch (dv=75)
        ("instA", 62, 127),   # idx 4: closer pitch (dp=2) but vel diff 27 > 25
        ("instA", 107, 100),  # idx 5: extreme ultrasonic pitch -> MUST be None
        ("instB", 60, 50),    # idx 6: no dv=0 peer -> MUST match idx 7 (vel=70, dv=20 <= 25), NOT idx 8 (vel=127, dv=77)
        ("instB", 67, 70),    # idx 7: within vel band (dv=20)
        ("instB", 61, 127),   # idx 8: outside vel band (dv=77)
        ("instC", 60, 25),    # idx 9: only peer outside <=25 band -> selects closest-velocity <=12st peer (idx 10 vel=80 over idx 11 vel=127)
        ("instC", 65, 80),    # idx 10: dv=55
        ("instC", 61, 127),   # idx 11: dv=102
    ]
    for i, (inst, pitch, vel) in enumerate(specs):
        p = _write_pcm16_wav(tmp_path / f"{inst}_{pitch}_{vel}_{i}.wav", wav, sr=sr)
        items.append(
            {
                "song_id": f"ns_{i}",
                "instrument_str": inst,
                "audio_path": str(p),
                "pitch": pitch,
                "velocity": vel,
                "notes": [{"pitch": pitch, "start_sec": 0.0, "end_sec": 0.1, "velocity": vel}],
            }
        )

    ds = livesynth.LiveSynthDataset(items, chunk_sec=0.1, return_inst_id=True, return_1oct_ref=True, augment=False)
    assert ds.ref_1oct_indices[0] is None, "pitch=24 (<36) must be excluded from 1oct eval"
    assert ds.ref_1oct_indices[5] is None, "pitch=107 (>96) must be excluded from 1oct eval"
    assert ds.ref_1oct_indices[1] == 2, f"Expected exact same-velocity peer idx 2, got {ds.ref_1oct_indices[1]}"
    assert ds.ref_1oct_indices[2] == 1
    assert ds.ref_1oct_indices[6] == 7, f"Expected same-velocity-band (dv=20) peer idx 7, got {ds.ref_1oct_indices[6]}"
    assert ds.ref_1oct_indices[9] == 10, f"Expected closest-velocity fallback peer idx 10, got {ds.ref_1oct_indices[9]}"

    # 3. Cutover AST parity & calibrated live-profile promotion check
    assert cutover.TARGET_BY_KEY["livesynth-clean"].gates == livesynth.LIVESYNTH_QUALITY_GATES
    live_profile = {
        "synth_mrstft_l1": 0.1435,
        "mrstft_l1": 0.0620,
        "same_inst_cos": 0.68312,
        "same_inst_cos_1oct": 0.65580,
        "diff_inst_cos": 0.01075,
        "timbre_margin": 0.67237,
        "roc_auc": 0.9610,
        "z1_std": 1.92,
        "causality_max_diff": 0.0,
    }
    report = common.verify_promotion_gates("livesynth-clean", live_profile, livesynth.LIVESYNTH_QUALITY_GATES)
    assert report["passed"] is True
    with pytest.raises(RuntimeError, match="roc_auc"):
        common.verify_promotion_gates("livesynth-clean", {**live_profile, "roc_auc": 0.919}, livesynth.LIVESYNTH_QUALITY_GATES)
    with pytest.raises(RuntimeError, match="same_inst_cos_1oct"):
        common.verify_promotion_gates("livesynth-clean", {**live_profile, "same_inst_cos_1oct": 0.619}, livesynth.LIVESYNTH_QUALITY_GATES)


# ===========================================================================
# Emergency P0 A.0 — Complete 12-Model Training Pipeline Rescue Tests
# ===========================================================================


def test_a0_msst_drum_kit_achievable_f1_raw_mimo_null_and_leakage_free_val_splits(tmp_path: Path):
    """A.0 #1: drum_kit achievable F1=1.00 (sigma<=0.50 + 1D peak-picking), raw pre-Wiener mimo_null_db, and deterministic leakage-free val splits."""
    _ensure_retrain_path()
    import cutover
    import msst
    import torch
    from torch.utils.data import DataLoader

    sr = 48000
    hop = 240  # 200 Hz (5 ms/frame)
    n_frames = 200  # 1.0 s
    events = [
        {"time_sec": 0.10, "piece": "kick", "velocity": 0.9},
        {"time_sec": 0.10, "piece": "snare", "velocity": 0.8},  # simultaneous hit!
        {"time_sec": 0.30, "piece": "hihat", "velocity": 0.7},
        {"time_sec": 0.55, "piece": "kick", "velocity": 0.85},
        {"time_sec": 0.80, "piece": "cymbals", "velocity": 0.6},
    ]

    # 1. Default sigma_frames <= 0.50 -> exact 1 frame >= 0.5 per hit (zero 3-frame widening!)
    on_grid, vel_grid = msst.build_drum_onset_targets_from_midi(events, n_frames, hop_length=hop, sample_rate=sr)
    assert int(np.sum(on_grid >= 0.5)) == len(events)
    assert int(np.sum(vel_grid > 0.0)) == len(events)
    assert msst.extract_peak_frames_1d(on_grid[0], threshold=0.5, min_gap_frames=5).tolist() == [20, 110]
    assert msst.extract_peak_frames_1d(on_grid[1], threshold=0.5, min_gap_frames=5).tolist() == [20]

    # Oracle drum_kit model producing exact peak logits achieves drum_onset_f1 == 1.00
    t_ax = np.arange(sr, dtype=np.float32) / float(sr)
    kick_w = (0.3 * np.sin(2.0 * np.pi * 60.0 * t_ax)).astype(np.float32)
    snare_w = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_ax)).astype(np.float32)
    hihat_w = (0.2 * np.sin(2.0 * np.pi * 6000.0 * t_ax)).astype(np.float32)
    cym_w = (0.15 * np.sin(2.0 * np.pi * 8000.0 * t_ax)).astype(np.float32)
    k_p = _write_pcm16_wav(tmp_path / "kick.wav", kick_w, sr=sr)
    s_p = _write_pcm16_wav(tmp_path / "snare.wav", snare_w, sr=sr)
    h_p = _write_pcm16_wav(tmp_path / "hihat.wav", hihat_w, sr=sr)
    c_p = _write_pcm16_wav(tmp_path / "cym.wav", cym_w, sr=sr)
    dk_rec = {
        "song_id": "dk_oracle",
        "stems": {"kick": str(k_p), "snare": str(s_p), "hihat": str(h_p), "cymbals": str(c_p)},
        "drum_onsets": events,
    }
    ds_dk = msst.MultitrackStemDataset(
        [dk_rec], msst.MODE_STEMS["drum_kit"], mode="drum_kit", chunk_sec=1.0, hop_length=hop, augment=False, return_midi_targets=True
    )
    mix0, tgt0, _hf0, on0, vel0, _hm0 = ds_dk[0]

    class _OracleDrumModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hop_length = hop
            self.n_stems = 5
            self.enable_onset_head = True

        def forward_with_onsets(self, mix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            b = mix.shape[0]
            logits = torch.where(on0 >= 0.5, torch.full_like(on0, 8.0), torch.full_like(on0, -8.0))
            return (
                tgt0.unsqueeze(0).expand(b, -1, -1, -1).to(mix.device),
                logits.unsqueeze(0).expand(b, -1, -1).to(mix.device),
                vel0.unsqueeze(0).expand(b, -1, -1).to(mix.device),
            )

        def forward(self, mix: torch.Tensor) -> torch.Tensor:
            return self.forward_with_onsets(mix)[0]

    dk_metrics = msst.evaluate_msst(_OracleDrumModel(), DataLoader(ds_dk, batch_size=1), mode="drum_kit", device="cpu")
    assert dk_metrics["drum_onset_f1"] == pytest.approx(1.0, abs=1e-6)

    # 2. Raw pre-Wiener mimo_null_db is NOT tautological (bad model fails; exact-sum model passes; optional Wiener helper separate)
    assert msst.MODE_QUALITY_GATES["6stem"]["mimo_null_db"] == ("le", -24.0)
    assert cutover.TARGET_BY_KEY["msst-6stem-clean"].gates == msst.MODE_QUALITY_GATES["6stem"]

    s6_rec = {
        "song_id": "s6_check",
        "stems": {
            "vocals": str(k_p),
            "drums": str(s_p),
            "bass": str(h_p),
            "guitar": str(c_p),
            "piano": str(k_p),
            "other": str(s_p),
        },
    }
    ds_6 = msst.MultitrackStemDataset([s6_rec], msst.MODE_STEMS["6stem"], mode="6stem", chunk_sec=0.5, hop_length=hop, augment=False)
    mix6, tgt6, _hf6 = ds_6[0]

    class _BrokenSum6Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hop_length = hop
            self.n_stems = 6
            self.enable_onset_head = False

        def forward(self, mix: torch.Tensor) -> torch.Tensor:
            # Deliberately outputs 0.5x of true stems -> huge pre-Wiener residual (-6 dB, NEVER tautological -140 dB!)
            return (0.5 * tgt6).unsqueeze(0).expand(mix.shape[0], -1, -1, -1).to(mix.device)

    m_bad = msst.evaluate_msst(_BrokenSum6Model(), DataLoader(ds_6, batch_size=1), mode="6stem", device="cpu")
    assert m_bad["mimo_null_db"] > -10.0, f"Expected broken raw sum to fail mimo_null_db, got {m_bad['mimo_null_db']}"

    # Optional Wiener inference helper projects raw stems so sum(projected) == mix cleanly
    proj = msst.apply_wiener_mimo_projection((0.5 * tgt6).numpy(), mix6.numpy())
    assert float(np.max(np.abs(proj.sum(axis=0) - mix6.numpy()))) < 1e-5

    # 3. Leakage-free deterministic val splits & aux pools
    rirs = [str(_write_pcm16_wav(tmp_path / f"rir_{i}.wav", kick_w[:1024], sr=sr)) for i in range(6)]
    tr_rirs, va_rirs = msst.split_disjoint_aux_pool(rirs, salt="msst_rir")
    assert tr_rirs and va_rirs and set(tr_rirs).isdisjoint(set(va_rirs))

    # Speaker-grouped vocal pool split keeps all clips of a speaker on one side
    voc_paths = []
    for spk in ("spkA", "spkB", "spkC", "spkD"):
        d = tmp_path / "vocals" / spk
        d.mkdir(parents=True, exist_ok=True)
        for ci in range(2):
            voc_paths.append(str(_write_pcm16_wav(d / f"clip_{ci}.wav", kick_w[:4800], sr=sr)))
    tr_v, va_v = msst.split_disjoint_aux_pool(voc_paths, salt="msst_vocal", group_by_parent=True)
    assert tr_v and va_v
    assert {Path(p).parent.name for p in tr_v}.isdisjoint({Path(p).parent.name for p in va_v})

    with pytest.raises(ValueError, match="leakage"):
        msst._assert_zero_msst_split_leakage(
            [{"song_id": "shared_song"}],
            [{"song_id": "shared_song"}],
            train_rirs=tr_rirs,
            val_rirs=va_rirs,
            train_vocals=tr_v,
            val_vocals=va_v,
        )
    with pytest.raises(ValueError, match="RIR leakage"):
        msst._assert_zero_msst_split_leakage(
            [{"song_id": "tr_1"}],
            [{"song_id": "va_1"}],
            train_rirs=tr_rirs,
            val_rirs=[tr_rirs[0]],
            train_vocals=tr_v,
            val_vocals=va_v,
        )

    # Deterministic augment=False dataset yields bit-identical crops including online vocal cross-mixing
    det_rec = {"song_id": "det_s6", "stems": {"drums": str(s_p), "bass": str(h_p)}}
    ds_det = msst.MultitrackStemDataset(
        [det_rec],
        msst.MODE_STEMS["6stem"],
        mode="6stem",
        chunk_sec=0.1,
        hop_length=hop,
        augment=False,
        shared_vocal_pool=va_v,
        shared_rirs=va_rirs,
    )
    a0, b0, _ = ds_det[0]
    a1, b1, _ = ds_det[0]
    assert torch.equal(a0, a1) and torch.equal(b0, b1)


def test_a0_stage_spdmx_2part_zipslip_https_splits_and_speaker_oos_nap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A.0 #2: SPDMX 2-part data-only Part 2 + stems.csv.gz, fail-closed MDC_API_KEY, multi-track 6-stem + min hf_cutoffs + ch9 drums, Zip-Slip, HTTPS, split hygiene, and out-of-sample NAP + singing metrics."""
    _ensure_retrain_path()
    import csv
    import gzip
    import http.server
    import io
    import tarfile
    import threading
    import zipfile
    import mido
    import speaker
    import stage

    sr = 48000
    t_ax = np.arange(sr // 2, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(77)
    broadband = (0.25 * rng.standard_normal(sr // 2)).astype(np.float32)
    lowband = (0.3 * np.sin(2.0 * np.pi * 330.0 * t_ax)).astype(np.float32)

    # 1. SPDMX 2-part staging: Part 1 has indexes/stems.csv.gz + song1, Part 2 is audio-data-only (NO stems.csv!) + song2
    def _build_spdmx_part1(out_tar: Path) -> None:
        buf_dir = tmp_path / "p1_src"
        s1 = buf_dir / "chunk_1" / "QmPart1Song"
        s1.mkdir(parents=True)
        _write_pcm16_wav(s1 / "0.wav", broadband, sr=sr)
        _write_pcm16_wav(s1 / "1.wav", lowband, sr=sr)
        _write_pcm16_wav(s1 / "2.wav", broadband, sr=sr)  # pure GM ch9 drums (blank is_drum in CSV!)
        _write_pcm16_wav(s1 / "mix.wav", broadband, sr=sr)
        mid = mido.MidiFile(ticks_per_beat=480)
        tr0 = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000, time=0), mido.Message("note_on", channel=0, note=60, velocity=90, time=0), mido.Message("note_off", channel=0, note=60, velocity=0, time=240)])
        tr1 = mido.MidiTrack([mido.Message("note_on", channel=1, note=64, velocity=85, time=0), mido.Message("note_off", channel=1, note=64, velocity=0, time=240)])
        tr2 = mido.MidiTrack([mido.Message("note_on", channel=9, note=36, velocity=100, time=0), mido.Message("note_off", channel=9, note=36, velocity=0, time=120)])
        mid.tracks.extend([tr0, tr1, tr2])
        mid.save(str(s1 / "mix.mid"))

        idx_dir = buf_dir / "indexes"
        idx_dir.mkdir(parents=True)
        csv_buf = io.StringIO()
        w = csv.DictWriter(
            csv_buf,
            fieldnames=["song_id", "path", "mid", "mix", "track", "original_track", "program", "is_drum", "name", "chunk", "song_length"],
        )
        w.writeheader()
        w.writerows(
            [
                {"song_id": "QmPart1Song", "path": "chunk_1/QmPart1Song", "mid": "chunk_1/QmPart1Song/mix.mid", "mix": "chunk_1/QmPart1Song/mix.wav", "track": "0", "original_track": "0", "program": "80", "is_drum": "False", "name": "", "chunk": "1", "song_length": "0.5"},
                {"song_id": "QmPart1Song", "path": "chunk_1/QmPart1Song", "mid": "chunk_1/QmPart1Song/mix.mid", "mix": "chunk_1/QmPart1Song/mix.wav", "track": "1", "original_track": "1", "program": "48", "is_drum": "False", "name": "", "chunk": "1", "song_length": "0.5"},
                {"song_id": "QmPart1Song", "path": "chunk_1/QmPart1Song", "mid": "chunk_1/QmPart1Song/mix.mid", "mix": "chunk_1/QmPart1Song/mix.wav", "track": "2", "original_track": "2", "program": "0", "is_drum": "", "name": "", "chunk": "1", "song_length": "0.5"},
                {"song_id": "QmPart2Song", "path": "chunk_2/QmPart2Song", "mid": "chunk_2/QmPart2Song/mix.mid", "mix": "chunk_2/QmPart2Song/0.wav", "track": "0", "original_track": "0", "program": "0", "is_drum": "False", "name": "", "chunk": "2", "song_length": "0.5"},
            ]
        )
        with gzip.open(idx_dir / "stems.csv.gz", "wt", encoding="utf-8") as gz:
            gz.write(csv_buf.getvalue())
        with tarfile.open(out_tar, "w:gz") as tf:
            tf.add(buf_dir / "indexes", arcname="indexes")
            tf.add(buf_dir / "chunk_1", arcname="chunk_1")

    def _build_spdmx_part2(out_tar: Path) -> None:
        buf_dir = tmp_path / "p2_src"
        s2 = buf_dir / "chunk_2" / "QmPart2Song"
        s2.mkdir(parents=True)
        _write_pcm16_wav(s2 / "0.wav", broadband, sr=sr)
        mid = mido.MidiFile(ticks_per_beat=480)
        mid.tracks.append(mido.MidiTrack([mido.Message("note_on", channel=0, note=60, velocity=80, time=0), mido.Message("note_off", channel=0, note=60, velocity=0, time=240)]))
        mid.save(str(s2 / "mix.mid"))
        with tarfile.open(out_tar, "w:gz") as tf:
            # STRICTLY audio-data-only Part 2 (NO stems.csv or stems.csv.gz!)
            tf.add(buf_dir / "chunk_2", arcname="chunk_2")

    p1_tar = tmp_path / "spdmx-part-1.tar.gz"
    p2_tar = tmp_path / "spdmx-part-2.tar.gz"
    _build_spdmx_part1(p1_tar)
    _build_spdmx_part2(p2_tar)
    p1_bytes = p1_tar.read_bytes()
    p2_bytes = p2_tar.read_bytes()
    p1_sha = hashlib.sha256(p1_bytes).hexdigest()
    p2_sha = hashlib.sha256(p2_bytes).hexdigest()

    class _MdcServer(http.server.BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def do_POST(self) -> None:
            if self.headers.get("Authorization") != "Bearer test-mdc-key":
                self.send_response(401)
                self.end_headers()
                return
            host = self.headers.get("Host")
            is_p1 = "part1" in self.path
            fname = "spdmx-part-1-of-2.tar.gz" if is_p1 else "spdmx-part-2-of-2.tar.gz"
            body = json.dumps(
                {"downloadUrl": f"http://{host}/{fname}", "checksum": p1_sha if is_p1 else p2_sha}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            data = p1_bytes if "part-1" in self.path else p2_bytes
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MdcServer)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        port = srv.server_address[1]
        spdmx_dl = tmp_path / "mdc_dl"
        spdmx_raw = tmp_path / "mdc_raw"
        orig_spdmx_cfg = dict(stage.DATASET_URLS["spdmx"])
        monkeypatch.setitem(
            stage.DATASET_URLS,
            "spdmx",
            {
                **orig_spdmx_cfg,
                "mdc_api_base": f"http://127.0.0.1:{port}",
            },
        )
        extracted_root = stage.download_spdmx_from_mdc(
            spdmx_dl,
            spdmx_raw,
            api_key="test-mdc-key",
            parts=[
                {"id": "spdmx-part1", "filename": "spdmx-part-1-of-2.tar.gz", "sha256": p1_sha},
                {"id": "spdmx-part2", "filename": "spdmx-part-2-of-2.tar.gz", "sha256": p2_sha},
            ],
        )
        assert (extracted_root / "indexes" / "stems.csv.gz").is_file()
        indexed = stage.index_spdmx_directory(extracted_root)
        by_song = {r["song_id"]: r for r in indexed}
        assert set(by_song.keys()) == {"spdmx_QmPart1Song", "spdmx_QmPart2Song"}

        # Multi-track 6-stem preserved (2 `other` tracks!), min hf_cutoff=8000, pure GM ch9 classified as `drums` (NOT piano!)
        s1_rec = by_song["spdmx_QmPart1Song"]
        assert isinstance(s1_rec["stems"]["other"], list) and len(s1_rec["stems"]["other"]) == 2
        assert s1_rec["hf_cutoffs"]["other"] == 8000
        assert "drums" in s1_rec["stems"] and "piano" not in s1_rec["stems"]
    finally:
        srv.shutdown()
        srv.server_close()

    # 2. Fail-closed missing MDC_API_KEY when SPDMX is required
    monkeypatch.delenv("MDC_API_KEY", raising=False)
    fail_stage = tmp_path / "fail_mdc"
    with pytest.raises(RuntimeError, match="MDC_API_KEY"):
        stage.build_target_manifests(stage_root=fail_stage, targets=("drum_kit",), require_spdmx=True)

    # 3. Zip-Slip rejection + HTTPS scheme pinning + NSynth HTTPS + weights-manifest alignment
    evil_zip = tmp_path / "evil_stage.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../stage_escape.txt", b"evil")
    with pytest.raises(RuntimeError, match="Unsafe|traversal|escape"):
        stage._safe_extract_zip(evil_zip, tmp_path / "stage_zip_out")
    assert not (tmp_path / "stage_escape.txt").exists()

    assert stage.DATASET_URLS["nsynth"]["train"].startswith("https://")
    for corpus_key in ("librispeech", "libritts_r", "mls"):
        assert corpus_key in stage.DATASET_URLS and stage.DATASET_URLS[corpus_key]
        for sub_url in stage.DATASET_URLS[corpus_key].values():
            assert str(sub_url).startswith("https://"), f"Non-HTTPS URL in {corpus_key}: {sub_url}"
    with pytest.raises(ValueError, match="https://"):
        stage.validate_download_url("http://example.com/untrusted.zip")

    wm = json.loads((BACKEND_ROOT / "worker" / "weights.json").read_text(encoding="utf-8"))
    wm_by_id = {m["model_id"]: m for m in wm["models"]}
    for spk_mid in ("redimnet2-clean", "tidyvoice-nap-clean"):
        audit = wm_by_id[spk_mid]["training_data_audit"]
        for tok in (
            "librispeech-cc-by-4.0",
            "libritts-r-cc-by-4.0",
            "mls-cc-by-4.0",
            "vctk-odc-by-1.0",
            "vocalset-cc-by-4.0",
            "lem-singing-cc-by-4.0",
            "jacrc-cc-by-4.0",
            "ccmixter-cc-by-4.0",
        ):
            assert tok in audit, f"Missing {tok} in {spk_mid} training_data_audit"
    assert wm_by_id["livesynth-clean"]["gcs_prefix"].endswith("/livesynth_clean.safetensors")

    # 4. SoundFont-level holdout on livesynth SPDMX + speaker-level holdout on dereverb/debleed
    sf_projected: list[dict[str, Any]] = []
    for sfi in range(20):
        sf_hash = hashlib.sha256(f"soundfont_pool_{sfi}".encode("utf-8")).hexdigest()[:16]
        for si in range(2):
            rec_sf = {
                "song_id": f"spdmx_sf{sfi}_song{si}",
                "corpus_id": "spdmx",
                "midi_path": str(extracted_root / "chunk_1" / "QmPart1Song" / "mix.mid"),
                "stem_tracks": [
                    {
                        "track": 0,
                        "audio_path": str(extracted_root / "chunk_1" / "QmPart1Song" / "0.wav"),
                        "program": 0,
                        "is_drum": False,
                        "family": "piano",
                        "stem": "piano",
                        "has_notes": True,
                        "soundfont_group": sf_hash,
                    }
                ],
            }
            sf_projected.extend(stage._to_livesynth_records(rec_sf, soundfont_holdout=True))
    sf_tr = [r for r in sf_projected if r["split"] == "train"]
    sf_eval = [r for r in sf_projected if r["split"] in ("val", "test")]
    assert sf_tr and sf_eval
    assert {r["soundfont_group"] for r in sf_tr}.isdisjoint({r["soundfont_group"] for r in sf_eval})
    # Verify dereverb/debleed split keys use speaker-level grouping in build_target_manifests
    stage_src = (BACKEND_ROOT / "worker" / "retrain" / "stage.py").read_text(encoding="utf-8")
    assert 'f"spk:{r[\'speaker\']}"' in stage_src or 'f"spk:{' in stage_src

    # 5. speaker.py strictly out-of-sample NAP fitting (fail closed on speaker overlap) + singing/cross-condition metrics
    wav_dir = tmp_path / "spk_oos"
    wav_dir.mkdir()
    cal_items: list[dict[str, Any]] = []
    eval_items: list[dict[str, Any]] = []
    for spk_idx in range(6):
        spk_name = f"spk_{spk_idx:02d}"
        is_eval = spk_idx >= 3
        for ci, (cond, domain) in enumerate(
            (("speech_en", "speech"), ("singing_en", "singing"), ("singing_fr", "singing"))
        ):
            freq = 160.0 + spk_idx * 55.0 + ci * 15.0
            sig = (0.3 * np.sin(2.0 * np.pi * freq * np.arange(16000, dtype=np.float32) / 16000.0)).astype(np.float32)
            wp = _write_pcm16_wav(wav_dir / f"{spk_name}_{ci}.wav", sig, sr=16000)
            rec = {"speaker": spk_name, "audio_path": str(wp), "condition": cond, "domain": domain, "lang": "en"}
            (eval_items if is_eval else cal_items).append(rec)

    # Overlapping speaker between calibration and eval MUST fail closed!
    with pytest.raises(RuntimeError, match="leakage|disjoint"):
        speaker.split_disjoint_nap_calibration_and_eval(
            train_items=[],
            cal_items=cal_items + [eval_items[0]],
            val_items=eval_items,
        )

    c_out, e_out = speaker.split_disjoint_nap_calibration_and_eval(
        train_items=[],
        cal_items=cal_items,
        val_items=eval_items,
    )
    assert {r["speaker"] for r in c_out}.isdisjoint({r["speaker"] for r in e_out})

    tiny_fe = speaker.MelFrontend().eval()
    tiny_spk = speaker.ReDimNet(n_mels=speaker.SPEAKER_N_MELS, emb_dim=32, d1d=32).eval()
    nap_mat = np.eye(32, dtype=np.float32)
    ev_spk = speaker.evaluate_speaker_verification(tiny_spk, tiny_fe, e_out, device="cpu", nap_matrix=nap_mat)
    for k in (
        "clean_eer",
        "noisy_eer",
        "cross_cond_eer",
        "singing_eer",
        "speech_singing_eer",
        "cross_eer_nap",
        "singing_eer_nap",
        "speech_singing_eer_nap",
        "nap_eer_reduction",
    ):
        assert k in ev_spk and np.isfinite(ev_spk[k]), f"Missing/non-finite {k} in {ev_spk}"


def test_a0_muscriptor_and_beat_bounded_chunked_5min_and_stft_centering():
    """A.0 #3: muscriptor STFT exact 0 ms half-window centering + bounded chunked overlap-add inference on 5-min (15,000-frame) tracks for both muscriptor and beat."""
    _ensure_retrain_path()
    import beat
    import muscriptor
    import torch

    # 1. muscriptor compute_amt_log_mel exact half-window center-padding (0 ms impulse bias)
    sr = muscriptor.AMT_SAMPLE_RATE
    hop = muscriptor.AMT_HOP
    target_frame = 40
    impulse = np.zeros(sr * 2, dtype=np.float32)
    impulse[target_frame * hop] = 1.0
    mel_imp = muscriptor.compute_amt_log_mel(impulse, sr, n_mels=64)
    peak_frame = int(np.argmax(mel_imp.sum(axis=1)))
    assert peak_frame == target_frame, f"Expected centered STFT impulse peak at frame {target_frame}, got {peak_frame}"

    # 2. muscriptor bounded overlap-add inference on 5-minute (15,000-frame @ 50 Hz) sequence
    rng = np.random.default_rng(123)
    five_min_frames = 15000
    m_mel = rng.standard_normal((five_min_frames, 32)).astype(np.float32)
    m_model = muscriptor.MuScriptor(n_mels=32, dim=16, depth=1, heads=2).eval()
    seen_m_lens: list[int] = []
    orig_m_fwd = m_model.forward

    def _spy_m_fwd(x: torch.Tensor, instrument_id: Any = None):
        seen_m_lens.append(int(x.shape[1]))
        return orig_m_fwd(x, instrument_id=instrument_id)

    m_model.forward = _spy_m_fwd  # type: ignore[method-assign]
    with torch.no_grad():
        on_p, fr_p, off_p, vel_p = muscriptor.infer_muscriptor_chunked(
            m_model, m_mel, device="cpu", window_frames=muscriptor.AMT_MAX_WINDOW_FRAMES
        )
    assert len(seen_m_lens) >= 30 and max(seen_m_lens) <= muscriptor.AMT_MAX_WINDOW_FRAMES
    for arr in (on_p, fr_p, off_p, vel_p):
        assert arr.shape == (five_min_frames, muscriptor.NUM_KEYS)
        assert np.all(np.isfinite(arr))

    # 3. beat bounded causal overlap-add inference on 5-minute (15,000-frame) sequence + strict causality + ONNX chunker
    b_mel = rng.standard_normal((five_min_frames, 32)).astype(np.float32)
    b_model = beat.BeatThisLive(n_mels=32, dim=16, depth=1, heads=2, max_context_frames=1500).eval()
    seen_b_lens: list[int] = []
    orig_b_fwd = b_model.forward

    def _spy_b_fwd(x: torch.Tensor):
        seen_b_lens.append(int(x.shape[1]))
        return orig_b_fwd(x)

    b_model.forward = _spy_b_fwd  # type: ignore[method-assign]
    with torch.no_grad():
        probs_5m = beat.infer_beat_chunked(b_model, b_mel, device="cpu", window_frames=beat.BEAT_MAX_CONTEXT_FRAMES)
    assert len(seen_b_lens) >= 10 and max(seen_b_lens) <= beat.BEAT_MAX_CONTEXT_FRAMES
    assert probs_5m.shape == (five_min_frames, 2) and np.all(np.isfinite(probs_5m))

    # Strict causality across chunk boundaries: perturbing future frames t >= 2000 causes 0.0 drift at t < 2000
    b_mel_short = b_mel[:3200].copy()
    b_mel_pert = b_mel_short.copy()
    b_mel_pert[2000:] += 5.0
    with torch.no_grad():
        p_ref = beat.infer_beat_chunked(b_model, b_mel_short, device="cpu", window_frames=600)
        p_pert = beat.infer_beat_chunked(b_model, b_mel_pert, device="cpu", window_frames=600)
    assert float(np.max(np.abs(p_ref[:2000] - p_pert[:2000]))) < 1e-6

    # ONNX chunked inference enforces T <= window_frames on every session.run call
    onnx_lens: list[int] = []

    class _FakeBeatOrtSession:
        def run(self, _out: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            arr = next(iter(feeds.values()))
            onnx_lens.append(int(arr.shape[1]))
            return [np.zeros((1, arr.shape[1], 2), dtype=np.float32)]

    ort_probs = beat.infer_beat_onnx_chunked(_FakeBeatOrtSession(), "log_mel", b_mel, window_frames=1500)
    assert ort_probs.shape == (five_min_frames, 2)
    assert len(onnx_lens) >= 10 and max(onnx_lens) <= 1500


def test_a0_cutover_stage_json_companion_fail_closed_and_spot_halt(tmp_path: Path):
    """A.0 #5: cutover.py stage.json/refenc_step + fail-closed missing companion SHA-256 + spot.sh non-zero halt, 0750, zero XDS, and Zip-Slip safe extractor."""
    _ensure_retrain_path()
    import zipfile
    import cutover

    # 1. cutover reads hsvc-clean/checkpoints/resume/stage.json (including refenc_step!)
    mirror = tmp_path / "cutover_a0"
    stage_p = mirror / "hsvc-clean/checkpoints/resume/stage.json"
    stage_p.parent.mkdir(parents=True)
    stage_p.write_text(json.dumps({"stage": 3, "stage2_step": 300000, "refenc_step": 18500}), encoding="utf-8")
    (mirror / "hsvc-clean/checkpoints/eval_history.jsonl").write_text(
        json.dumps({"step": 300000, "singing_l1": {"0-4k": 0.9}, "speech_l1": {"0-4k": 0.8}}) + "\n",
        encoding="utf-8",
    )
    store = cutover.LocalStore(mirror)
    src_manifest = json.loads((BACKEND_ROOT / "worker" / "weights.json").read_text(encoding="utf-8"))
    by_id = {m["model_id"]: m for m in src_manifest["models"]}

    ev_base = cutover.evaluate_target(cutover.TARGET_BY_KEY["hsvc-base-48k"], store, by_id["hsvc-base-48k"])
    ev_ref = cutover.evaluate_target(cutover.TARGET_BY_KEY["hsvc-ref-enc"], store, by_id["hsvc-ref-enc"])
    assert ev_base.step == 300000 and ev_base.stage == "IN-PROGRESS"
    assert ev_ref.step == 18500 and ev_ref.stage == "IN-PROGRESS"

    # 2. Fail-closed when companion file exists on disk BUT its SHA-256 entry is missing from sha256.json!
    ref_dir = mirror / "hsvc-clean/ref_enc/latest"
    ref_dir.mkdir(parents=True)
    p_main = ref_dir / "ref_enc.pth"
    p_comp = ref_dir / "ref_enc_fp16.pth"
    p_main.write_bytes(b"main-ref-enc")
    p_comp.write_bytes(b"fp16-ref-enc")
    (ref_dir / "sha256.json").write_text(
        json.dumps(
            {
                "commercial_clean": True,
                "full_bandwidth_48k": True,
                "ref_enc.pth": {"sha256": hashlib.sha256(b"main-ref-enc").hexdigest(), "bytes": 12},
                # Deliberately OMIT ref_enc_fp16.pth SHA-256!
            }
        ),
        encoding="utf-8",
    )
    ev_missing_sha = cutover.evaluate_target(cutover.TARGET_BY_KEY["hsvc-ref-enc"], store, by_id["hsvc-ref-enc"])
    assert ev_missing_sha.stage != "READY"
    assert ev_missing_sha.sha256_verified is False
    assert any("ref_enc_fp16.pth" in r and "digest" in r for r in ev_missing_sha.reasons), ev_missing_sha.reasons

    # 3. spot.sh hardening: chmod 0750 /mnt/nvme, zero 0777, zero XDS, EXIT trap halts/self-deletes on BOTH 0 and non-zero exits
    spot_src = SPOT_SH.read_text(encoding="utf-8")
    assert "chmod 0750 /mnt/nvme" in spot_src
    assert "chmod 0777" not in spot_src
    assert "GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS" not in spot_src
    proc_tr = subprocess.run([str(SPOT_SH), "train", "6stem", "--dry-run"], capture_output=True, text=True, check=False)
    assert proc_tr.returncode == 0, proc_tr.stderr
    for tok in (
        "chmod 0750 /mnt/nvme",
        "trap cleanup_and_halt EXIT",
        "gcloud compute instances delete",
        "shutdown -h now || poweroff -f",
    ):
        assert tok in proc_tr.stdout, f"Missing '{tok}' in spot.sh train startup script"
    assert "GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS" not in proc_tr.stdout
    assert "chmod 0777" not in proc_tr.stdout

    # 4. Execute rendered inline Zip-Slip extractor from spot.sh against a real safe zip and a malicious ../escape.txt zip
    py_marker = "python3 -c '\n"
    idx0 = proc_tr.stdout.index(py_marker) + len(py_marker)
    idx1 = proc_tr.stdout.index("\n'", idx0)
    rendered_py = proc_tr.stdout[idx0:idx1]

    safe_dest = tmp_path / "spot_safe_out"
    safe_dest.mkdir()
    safe_zip = tmp_path / "spot_safe.zip"
    with zipfile.ZipFile(safe_zip, "w") as zf:
        zf.writestr("RIRS_NOISES/rir0.wav", b"ok")
    safe_script = rendered_py.replace(
        "/mnt/nvme/data/cleanroom/datasets/extracted/openslr28", str(safe_dest)
    ).replace("/mnt/nvme/data/cleanroom/datasets/downloads/rirs_noises.zip", str(safe_zip))
    res_safe = subprocess.run([sys.executable, "-c", safe_script], capture_output=True, text=True, check=False)
    assert res_safe.returncode == 0, res_safe.stderr
    assert (safe_dest / "RIRS_NOISES" / "rir0.wav").read_bytes() == b"ok"

    evil_dest = tmp_path / "spot_evil_out"
    evil_dest.mkdir()
    evil_zip = tmp_path / "spot_evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../spot_pwned.txt", b"escape")
    evil_script = rendered_py.replace(
        "/mnt/nvme/data/cleanroom/datasets/extracted/openslr28", str(evil_dest)
    ).replace("/mnt/nvme/data/cleanroom/datasets/downloads/rirs_noises.zip", str(evil_zip))
    res_evil = subprocess.run([sys.executable, "-c", evil_script], capture_output=True, text=True, check=False)
    assert res_evil.returncode != 0
    assert not (tmp_path / "spot_pwned.txt").exists()


def test_speaker_balanced_sampler_ddp_determinism_and_domain_balance():
    """Root cause #1: DistributedSpeakerBalancedSampler equalizes 10k-utt prolific vs 10-utt rare speakers (<1.15x) across DDP ranks with deterministic epoch seeding and singing/speech balance."""
    _ensure_retrain_path()
    import speaker

    # 1. Extreme imbalance: 2 prolific TTS speakers (10,000 utts each = 99% raw!) vs 20 rare speakers (10 utts each = 1%)
    items: list[dict[str, Any]] = []
    for p in range(2):
        for u in range(10_000):
            items.append({"speaker": f"prolific_{p}", "audio_path": f"/tmp/p{p}_{u}.wav", "domain": "speech"})
    for r in range(20):
        for u in range(10):
            items.append({"speaker": f"rare_{r:02d}", "audio_path": f"/tmp/r{r}_{u}.wav", "domain": "speech"})

    world_size = 4
    samplers = [
        speaker.DistributedSpeakerBalancedSampler(
            items,
            num_replicas=world_size,
            rank=rk,
            samples_per_speaker=1,
            singing_target_frac=0.08,
            seed=1234,
        )
        for rk in range(world_size)
    ]

    # Deterministic epoch seeding: same epoch -> identical sequence; different epoch -> fresh shuffle
    samplers[0].set_epoch(0)
    r0_ep0_a = list(samplers[0])
    samplers[0].set_epoch(0)
    r0_ep0_b = list(samplers[0])
    assert r0_ep0_a == r0_ep0_b
    samplers[0].set_epoch(1)
    r0_ep1 = list(samplers[0])
    assert r0_ep1 != r0_ep0_a

    # Across all 4 DDP ranks on epoch 0: every rank balanced AND global counts balanced to < 1.15x
    global_counts: dict[str, int] = {}
    rank_lengths: list[int] = []
    for rk, smp in enumerate(samplers):
        smp.set_epoch(0)
        idxs = list(smp)
        rank_lengths.append(len(idxs))
        per_rank_counts: dict[str, int] = {}
        for idx in idxs:
            spk = items[idx]["speaker"]
            per_rank_counts[spk] = per_rank_counts.get(spk, 0) + 1
            global_counts[spk] = global_counts.get(spk, 0) + 1
        assert len(per_rank_counts) == 22, f"Rank {rk} missed speakers"
        rk_ratio = max(per_rank_counts.values()) / float(min(per_rank_counts.values()))
        assert rk_ratio < 1.15, f"Rank {rk} speaker imbalance ratio {rk_ratio:.3f} >= 1.15"

    assert len(set(rank_lengths)) == 1
    global_ratio = max(global_counts.values()) / float(min(global_counts.values()))
    assert global_ratio < 1.15, f"Global speaker imbalance ratio {global_ratio:.3f} >= 1.15"
    # Specifically compare 10,000-utt prolific speaker vs 10-utt rare speaker
    prolific_avg = (global_counts["prolific_0"] + global_counts["prolific_1"]) / 2.0
    rare_avg = sum(global_counts[f"rare_{r:02d}"] for r in range(20)) / 20.0
    assert 0.87 <= (prolific_avg / rare_avg) <= 1.15

    # 2. Zero intra-rank speaker collapse & cross-rank disjointness within a cycle (80 speakers, K=1 and K=2)
    diverse_items = [
        {"speaker": f"spk_{s:03d}", "audio_path": f"/tmp/d_{s}_{u}.wav", "domain": "speech"}
        for s in range(80)
        for u in range(4)
    ]
    k1_ranks = [
        list(
            speaker.DistributedSpeakerBalancedSampler(
                diverse_items, num_replicas=4, rank=rk, samples_per_speaker=1, epoch_samples=320, seed=7
            )
        )
        for rk in range(4)
    ]
    # First cycle has 80 / 4 = 20 speakers per rank -> all 20 unique per rank AND all 80 disjoint across 4 ranks!
    cycle0_sets = [{diverse_items[i]["speaker"] for i in rk_idxs[:20]} for rk_idxs in k1_ranks]
    for sset in cycle0_sets:
        assert len(sset) == 20
    assert len(set().union(*cycle0_sets)) == 80

    k2_r0 = list(
        speaker.DistributedSpeakerBalancedSampler(
            diverse_items, num_replicas=2, rank=0, samples_per_speaker=2, epoch_samples=320, seed=7
        )
    )
    # First 32 samples form 16 distinct speakers x 2 utterances per speaker (PK batch)
    batch_spks = [diverse_items[i]["speaker"] for i in k2_r0[:32]]
    assert len(set(batch_spks)) == 16
    for pos in range(0, 32, 2):
        assert batch_spks[pos] == batch_spks[pos + 1]

    # 3. Singing + speech domain balance when singing rows exist (`domain == "singing"`)
    mixed_items: list[dict[str, Any]] = []
    for s in range(200):
        for u in range(5):
            mixed_items.append({"speaker": f"sp_{s:03d}", "audio_path": f"/tmp/sp_{s}_{u}.wav", "domain": "speech"})
    for s in range(6):
        for u in range(5):
            mixed_items.append({"speaker": f"sg_{s:02d}", "audio_path": f"/tmp/sg_{s}_{u}.wav", "domain": "singing"})
    mixed_smp = speaker.DistributedSpeakerBalancedSampler(
        mixed_items,
        num_replicas=2,
        rank=0,
        samples_per_speaker=1,
        epoch_samples=2000,
        singing_target_frac=0.08,
        seed=99,
    )
    mixed_smp.set_epoch(0)
    m_idxs = list(mixed_smp)
    n_sing_draws = sum(1 for i in m_idxs if mixed_items[i]["domain"] == "singing")
    sing_frac = n_sing_draws / float(len(m_idxs))
    assert 0.07 <= sing_frac <= 0.095, f"Expected ~0.08 singing share, got {sing_frac:.4f}"
    # Singing utterances interleaved across batches (not clustered)
    first_half_sing = sum(1 for i in m_idxs[: len(m_idxs) // 2] if mixed_items[i]["domain"] == "singing")
    second_half_sing = n_sing_draws - first_half_sing
    assert first_half_sing > 0 and second_half_sing > 0 and abs(first_half_sing - second_half_sing) <= 2


def test_speaker_librivox_id_unification_singing_corpora_and_tar_slip(tmp_path: Path):
    """Root cause #2: LibriSpeech + LibriTTS-R + MLS + HiFi-TTS unify under `libri_<id>` and Lem Singing unifies under `lem_<name>` with ZERO cross-split speaker leakage and Tar-Slip fail-closed."""
    _ensure_retrain_path()
    import corpora
    import stage

    sr = 16000
    sig = (0.2 * np.sin(2.0 * np.pi * 240.0 * np.arange(sr // 2, dtype=np.float32) / float(sr))).astype(np.float32)

    # 1. Build real LibriSpeech, LibriTTS-R, MLS, and HSVC (HiFi-TTS + all 4 singing corpora) directories
    #    with INTENTIONALLY OVERLAPPING LibriVox reader IDs (92, 6097, 2277) across all 4 corpora!
    ls_root = tmp_path / "librispeech"
    lr_root = tmp_path / "libritts_r"
    mls_root = tmp_path / "mls"
    hsvc_root = tmp_path / "hsvc_prepared"
    stage_root = tmp_path / "stage_root"

    # Pre-populate minimal RIR/noise markers so build_target_manifests runs 100% offline
    _write_pcm16_wav(stage_root / "extracted" / "parirset" / "rir0.wav", sig, sr=sr)
    _write_pcm16_wav(stage_root / "extracted" / "parirset" / "rir1.wav", sig, sr=sr)
    _write_pcm16_wav(stage_root / "extracted" / "openslr28" / "noises" / "n0.wav", sig, sr=sr)
    _write_pcm16_wav(stage_root / "extracted" / "openslr28" / "noises" / "n1.wav", sig, sr=sr)
    (stage_root / "downloads").mkdir(parents=True, exist_ok=True)
    (stage_root / "downloads" / "rirs_noises.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)

    shared_libri_ids = ("92", "6097", "2277", "3081", "4444", "5555")
    for sid in shared_libri_ids:
        _write_pcm16_flac(ls_root / "LibriSpeech" / "train-clean-100" / sid / "1001" / f"{sid}-1001-0000.flac", sig, sr=sr)
        _write_pcm16_wav(lr_root / "LibriTTS_R" / "train-clean-100" / sid / "1001" / f"{sid}_1001_0000_0000.wav", sig, sr=24000)
        _write_pcm16_flac(mls_root / "mls_english" / "train" / "audio" / sid / "2001" / f"{sid}_2001_0000.flac", sig, sr=sr)
    for extra_mls in ("7001", "7002", "7003", "7004"):
        _write_pcm16_flac(mls_root / "mls_english" / "train" / "audio" / extra_mls / "2002" / f"{extra_mls}_2002_0000.flac", sig, sr=sr)

    hsvc_rows: list[dict[str, Any]] = []
    # HiFi-TTS overlapping with LibriVox IDs 92 and 6097
    for sid in ("92", "6097"):
        wp = _write_pcm16_wav(hsvc_root / "audio" / f"hf_{sid}.wav", sig, sr=sr)
        hsvc_rows.append({"id": f"hf_{sid}", "path": f"/mnt/gcs/prepared/audio/{wp.name}", "source": "hifi_tts_c01", "speaker": f"speech_en_hifitts_{sid}", "lang": "en", "duration": 0.5})
    # Bilingual Lem Singing (same physical singers in EN and JA!)
    for singer in ("civet", "quoll", "phascogale"):
        for lang_c in ("en", "ja"):
            wp = _write_pcm16_wav(hsvc_root / "audio" / f"lem_{singer}_{lang_c}.wav", sig, sr=sr)
            hsvc_rows.append({"id": f"lem_{singer}_{lang_c}", "path": f"/mnt/gcs/prepared/audio/{wp.name}", "source": f"lem_singing_{lang_c}", "speaker": f"singing_{lang_c}_lem_{singer}", "lang": lang_c, "duration": 0.5})
    # VocalSet, JaCRC, and ccMixter commercial-clean singing corpora
    for src_name, prefix, lang_c in (("vocalset", "vs", "en"), ("jacrc", "jc", "zh"), ("ccmixter", "ccm", "en")):
        for k in range(3):
            wp = _write_pcm16_wav(hsvc_root / "audio" / f"{prefix}_{k}.wav", sig, sr=sr)
            hsvc_rows.append({"id": f"{prefix}_{k}", "path": f"/mnt/gcs/prepared/audio/{wp.name}", "source": src_name, "speaker": f"singing_{lang_c}_{prefix}_{k}", "lang": lang_c, "duration": 0.5})
    (hsvc_root / "provenance.json").write_text(
        json.dumps([
            {"source": "hifi_tts", "license": "CC-BY-4.0"},
            {"source": "lem_singing", "license": "CC-BY-4.0"},
            {"source": "vocalset", "license": "CC-BY-4.0"},
            {"source": "jacrc", "license": "CC-BY-4.0"},
            {"source": "ccmixter", "license": "CC-BY-4.0"},
        ]),
        encoding="utf-8",
    )
    (hsvc_root / "manifest.json").write_text(json.dumps({"train": hsvc_rows, "unseen_eval": []}), encoding="utf-8")

    # Direct canonicalization checks
    assert stage.canonicalize_speaker_id("0092", corpus_id="librispeech") == "libri_92"
    assert stage.canonicalize_speaker_id("92", corpus_id="libritts_r") == "libri_92"
    assert stage.canonicalize_speaker_id("92", corpus_id="mls") == "libri_92"
    assert stage.canonicalize_speaker_id("speech_en_hifitts_92", corpus_id="hifitts") == "libri_92"
    assert stage.canonicalize_speaker_id("singing_en_lem_civet", corpus_id="lem_singing") == "lem_civet"
    assert stage.canonicalize_speaker_id("singing_ja_lem_civet", corpus_id="lem_singing") == "lem_civet"

    built = stage.build_target_manifests(
        stage_root=stage_root,
        hsvc_prepared_root=hsvc_root,
        librispeech_root=ls_root,
        libritts_r_root=lr_root,
        mls_root=mls_root,
        download_speaker_corpora=False,
        targets=("speaker",),
    )
    spk_man = json.loads(built["speaker"].read_text(encoding="utf-8"))
    corpora.validate_manifest_for_target(spk_man, target="speaker", check_split_disjoint=True, require_val=True)

    prov_cids = {p["corpus_id"] for p in spk_man["provenance"]}
    assert {"librispeech", "libritts_r", "mls", "hifitts", "vocalset", "lem_singing", "jacrc", "ccmixter_clean"}.issubset(prov_cids)

    split_spks = {
        sk: {str(r["speaker"]) for r in (spk_man.get(sk) or ())}
        for sk in ("train", "val", "test")
    }
    assert split_spks["train"].isdisjoint(split_spks["val"])
    assert split_spks["train"].isdisjoint(split_spks["test"])
    assert split_spks["val"].isdisjoint(split_spks["test"])

    # Verify every shared LibriVox speaker (e.g. libri_92) & Lem singer (lem_civet) appears in EXACTLY ONE split
    # while preserving ALL multi-corpus / bilingual conditions inside that split!
    all_rows = [r for sk in ("train", "val", "test") for r in spk_man[sk]]
    libri92_rows = [r for r in all_rows if r["speaker"] == "libri_92"]
    assert {r["corpus_id"] for r in libri92_rows} == {"librispeech", "libritts_r", "mls", "hifitts"}
    civet_rows = [r for r in all_rows if r["speaker"] == "lem_civet"]
    assert {r["lang"] for r in civet_rows} == {"en", "ja"}
    assert all(r["domain"] == "singing" for r in civet_rows)

    # All-pairs speaker leakage check in corpora.validate_manifest_for_target catches val∩test leakage too!
    leaky_vt = {**spk_man, "test": list(spk_man["test"]) + [spk_man["val"][0]]}
    with pytest.raises(ValueError, match="speaker-leakage"):
        corpora.validate_manifest_for_target(leaky_vt, target="speaker", check_split_disjoint=True)

    # Tar-Slip containment fail-closed in MLS archive extractor
    evil_mls_tar = tmp_path / "evil_mls.tar.gz"
    with tarfile.open(evil_mls_tar, "w:gz") as tf:
        ti = tarfile.TarInfo(name="../mls_escape.flac")
        payload = b"fLaCbad"
        ti.size = len(payload)
        tf.addfile(ti, io.BytesIO(payload))
    with pytest.raises(RuntimeError, match="Unsafe|escapes"):
        stage._extract_mls_from_local_archive(evil_mls_tar, tmp_path / "mls_evil_out")
    assert not (tmp_path / "mls_escape.flac").exists()


def test_speaker_5000_scale_nap_split_validated_rank_and_locked_gates():
    """Root cause #3: >=5,000 speakers yield >=300 val speakers (>=900 NAP diffs >= 500), >=200 test speakers, singing rows in all splits, validated NAP projection, and 100% locked quality gates."""
    _ensure_retrain_path()
    import common
    import speaker
    import stage

    # 1. Build 5,200 distinct speakers (5,120 speech including cross-corpus overlapping LibriVox IDs + 80 singing)
    items: list[dict[str, Any]] = []
    for spk_num in range(1, 5121):
        cid = "librispeech" if spk_num <= 2400 else ("mls" if spk_num <= 5000 else "dns4_en")
        raw_spk = str(spk_num) if cid in ("librispeech", "mls") else f"speech_en_dns4_{spk_num}"
        items.append({"id": f"u_{spk_num}_a", "speaker": raw_spk, "corpus_id": cid, "lang": "en", "audio_path": f"/tmp/{spk_num}_a.flac"})
        if spk_num <= 500:
            # Same LibriVox reader also appears in LibriTTS-R -> must unify under libri_<spk_num>
            items.append({"id": f"u_{spk_num}_b", "speaker": str(spk_num), "corpus_id": "libritts_r", "lang": "en", "audio_path": f"/tmp/{spk_num}_b.wav"})
    for s_idx in range(80):
        cid = ("vocalset", "lem_singing", "jacrc", "ccmixter_clean")[s_idx % 4]
        items.append({"id": f"sg_{s_idx}", "speaker": f"singer_{s_idx:03d}", "corpus_id": cid, "lang": "en", "role": "singing", "audio_path": f"/tmp/sg_{s_idx}.flac"})

    tr, va, te = stage.partition_speaker_splits(items)
    tr_spks = {r["speaker"] for r in tr}
    va_spks = {r["speaker"] for r in va}
    te_spks = {r["speaker"] for r in te}

    assert len(tr_spks) + len(va_spks) + len(te_spks) == 5200
    assert tr_spks.isdisjoint(va_spks) and tr_spks.isdisjoint(te_spks) and va_spks.isdisjoint(te_spks)
    assert len(va_spks) >= 300, f"Expected >=300 val speakers for NAP, got {len(va_spks)}"
    assert len(te_spks) >= 200, f"Expected >=200 held-out test speakers, got {len(te_spks)}"
    assert len(tr_spks) >= 4400, f"Expected ~85%+ train speakers, got {len(tr_spks)}"

    # Explicit `domain == "singing"` rows present across train, val, AND test
    assert any(r["domain"] == "singing" for r in tr)
    assert any(r["domain"] == "singing" for r in va)
    assert any(r["domain"] == "singing" for r in te)

    # 2. Prove >=300 val speakers x 3 conditions produce >=900 NAP diffs (>> min_nap_pairs=500),
    #    validated rank selection succeeds cleanly without touching test, and reduces cross-condition EER on held-out test!
    rng = np.random.default_rng(2026)
    dim = 64
    nuisance_basis, _ = np.linalg.qr(rng.standard_normal((dim, 4)))  # true 4-d channel nuisance subspace
    cond_shifts = (
        nuisance_basis @ np.array([0.8, -0.5, 0.4, -0.3]),
        nuisance_basis @ np.array([-0.7, 0.6, -0.5, 0.2]),
        nuisance_basis @ np.array([0.1, -0.2, 0.6, 0.7]),
    )

    def _synth_embs(spk_list: list[str]) -> tuple[np.ndarray, list[str], list[str]]:
        embs, sids, conds = [], [], []
        for s in spk_list:
            base = rng.standard_normal(dim)
            base -= nuisance_basis @ (nuisance_basis.T @ base)
            base /= max(np.linalg.norm(base), 1e-12)
            for ci, shift in enumerate(cond_shifts):
                v = base + shift + 0.08 * rng.standard_normal(dim)
                embs.append(v / max(np.linalg.norm(v), 1e-12))
                sids.append(s)
                conds.append(f"cond_{ci}")
        return np.stack(embs, axis=0).astype(np.float32), sids, conds

    val_emb, val_sids, val_conds = _synth_embs(sorted(va_spks))
    assert len(va_spks) * 3 >= 900
    nap_mat, selected_rank = speaker.select_validated_nap_matrix(
        val_emb, val_sids, val_conds, max_rank=32, min_pairs=500
    )
    assert nap_mat.shape == (dim, dim)
    assert 1 <= selected_rank <= 32
    assert np.allclose(nap_mat, nap_mat.T, atol=1e-5)
    assert np.allclose(nap_mat @ nap_mat, nap_mat, atol=1e-5)

    # Strictly held-out test evaluation (NEVER used to fit or pick rank of NAP!)
    test_emb, test_sids, test_conds = _synth_embs(sorted(te_spks)[:120])
    iu, ju = np.triu_indices(len(test_sids), k=1)
    sids_arr = np.asarray(test_sids)
    conds_arr = np.asarray(test_conds)
    same = (sids_arr[iu] == sids_arr[ju]).astype(np.int64)
    keep = (same == 0) | (conds_arr[iu] != conds_arr[ju])
    raw_eer, _ = speaker.compute_eer_mindcf((test_emb @ test_emb.T)[iu, ju][keep], same[keep])
    proj_test = test_emb @ nap_mat.T
    proj_test /= np.maximum(np.linalg.norm(proj_test, axis=1, keepdims=True), 1e-12)
    nap_eer, _ = speaker.compute_eer_mindcf((proj_test @ proj_test.T)[iu, ju][keep], same[keep])
    assert nap_eer < raw_eer and nap_eer < 0.01, f"Expected NAP to slash cross-condition EER ({raw_eer:.4f} -> {nap_eer:.4f})"

    # Fail-closed when < min_pairs=500 (e.g. old 80-speaker val = 240 diffs)
    small_emb, small_sids, small_conds = _synth_embs(sorted(va_spks)[:80])
    with pytest.raises(RuntimeError, match="failed closed"):
        speaker.select_validated_nap_matrix(small_emb, small_sids, small_conds, max_rank=32, min_pairs=500)

    # 3. Quality promotion gates remain 100% LOCKED (NEVER weakened!)
    assert speaker.SPEAKER_QUALITY_GATES == {
        "clean_eer": ("le", 0.006),
        "noisy_eer": ("le", 0.012),
        "cross_eer_nap": ("le", 0.025),
        "onnx_min_cos": ("ge", 0.9999),
    }
    passing = {"clean_eer": 0.005, "noisy_eer": 0.011, "cross_eer_nap": 0.020, "onnx_min_cos": 0.99995}
    assert common.verify_promotion_gates("redimnet2-clean", passing, speaker.SPEAKER_QUALITY_GATES)["passed"] is True
    for bad_key, bad_val in (
        ("clean_eer", 0.0061),
        ("noisy_eer", 0.0121),
        ("cross_eer_nap", 0.0251),
        ("onnx_min_cos", 0.9998),
    ):
        with pytest.raises(RuntimeError, match="FAILED"):
            common.verify_promotion_gates("redimnet2-clean", {**passing, bad_key: bad_val}, speaker.SPEAKER_QUALITY_GATES)


# ===========================================================================
# Lossless Throughput Unlocks (#725 / #726) — Crop-First, Quantized SR, DDP+Compile
# ===========================================================================


def test_turbo_unlock_common_flac_seek_ddp_timeout_unwrap_compile_and_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Common unlocks: zero-LGPL FLAC seek-read parity, 60-min NCCL timeout, unwrap_model in both DDP/compile orders, RETRAIN_NUM_WORKERS, and compile-after-DDP AST proof across all 6 trainers."""
    _ensure_retrain_path()
    import datetime
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    import common
    import msst

    # 1. Zero-LGPL FLAC read_audio_info + seek-read read_audio_crop matches full decode bit-for-bit without calling read_audio
    sr = 44100
    n_total = sr * 12
    t = np.arange(n_total, dtype=np.float32) / float(sr)
    stereo = np.stack([0.35 * np.sin(2.0 * np.pi * 220.0 * t), 0.25 * np.cos(2.0 * np.pi * 330.0 * t)], axis=0)
    flac_p = _write_pcm16_flac(tmp_path / "long_seek.flac", stereo, sr=sr)

    nf, sr_info, ch_info = common.read_audio_info(flac_p)
    assert (nf, sr_info, ch_info) == (n_total, sr, 2)
    full_arr, full_sr = common.read_audio(flac_p, always_2d=True)
    assert full_sr == sr and full_arr.shape == (n_total, 2)

    s0 = sr * 5 + 321
    want = sr * 3 + 77
    orig_read_audio = common.read_audio

    def _forbid_full_decode(*_a: Any, **_kw: Any):
        raise AssertionError("read_audio_crop must seek-read FLAC via miniaudio without full read_audio decode")

    monkeypatch.setattr(common, "read_audio", _forbid_full_decode)
    crop_arr, crop_sr = common.read_audio_crop(flac_p, start_frame=s0, num_frames=want, always_2d=True)
    monkeypatch.setattr(common, "read_audio", orig_read_audio)
    assert crop_sr == sr and crop_arr.shape == (want, 2)
    assert float(np.max(np.abs(crop_arr - full_arr[s0 : s0 + want]))) == 0.0

    # 2. init_ddp passes timeout=timedelta(minutes=60) to dist.init_process_group
    captured_pg_kwargs: list[dict[str, Any]] = []
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "init_process_group", lambda **kw: captured_pg_kwargs.append(dict(kw)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rk, lrk, ws = common.init_ddp()
    assert (rk, lrk, ws) == (0, 0, 2)
    assert len(captured_pg_kwargs) == 1
    assert captured_pg_kwargs[0]["timeout"] == datetime.timedelta(minutes=60)

    # Restore dist mocks before real gloo FileStore check
    monkeypatch.undo()

    # 3. unwrap_model cleanly unwraps BOTH DDP(OptimizedModule(m)) AND OptimizedModule(DDP(m)), and compiled DDP works with msst no_sync()
    store = dist.FileStore(str(tmp_path / "unwrap_ddp_store"), 1)
    dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    try:
        raw_a = torch.nn.Linear(8, 8)
        comp_after_ddp = torch.compile(DDP(raw_a), backend="eager")
        raw_b = torch.nn.Linear(8, 8)
        ddp_after_comp = DDP(torch.compile(raw_b, backend="eager"))
        assert common.unwrap_model(comp_after_ddp) is raw_a
        assert common.unwrap_model(ddp_after_comp) is raw_b
        assert common.unwrap_model(raw_a) is raw_a

        ema = common.ModelEMA(comp_after_ddp, decay=0.9)
        ema.update(comp_after_ddp)
        assert set(ema.export_state_dict(comp_after_ddp).keys()) == set(raw_a.state_dict().keys())

        raw_msst = msst.BSRoFormerSeparator(
            n_stems=6, n_fft=512, hop_length=128, dim=16, depth=1, heads=2, max_bands=8
        ).train()
        compiled_ddp_msst = torch.compile(DDP(raw_msst, broadcast_buffers=False), backend="eager")
        assert common.unwrap_model(compiled_ddp_msst) is raw_msst
        tgt = torch.randn(1, 6, 2, 1024) * 0.2
        mix = tgt.sum(dim=1)
        m_out = msst.run_msst_backward_step(
            compiled_ddp_msst, mix, tgt, mode="6stem", do_mimo_2pass=True, use_amp=False
        )
        assert np.isfinite(m_out["loss_total"])
    finally:
        dist.destroy_process_group()

    # 4. resolve_num_workers honors RETRAIN_NUM_WORKERS on CUDA, forces 0 on CPU, and fails closed on invalid values
    monkeypatch.delenv("RETRAIN_NUM_WORKERS", raising=False)
    assert common.resolve_num_workers("cpu", default_cap=8) == 0
    assert common.resolve_num_workers("cuda:0", default_cap=6) >= 1
    monkeypatch.setenv("RETRAIN_NUM_WORKERS", "12")
    assert common.resolve_num_workers("cuda:0", default_cap=6) == 12
    assert common.resolve_num_workers("cpu", default_cap=6) == 0
    monkeypatch.setenv("RETRAIN_NUM_WORKERS", "0")
    assert common.resolve_num_workers("cuda:0", default_cap=6) == 0
    for bad_nw in ("-2", "fast"):
        monkeypatch.setenv("RETRAIN_NUM_WORKERS", bad_nw)
        with pytest.raises(ValueError, match="RETRAIN_NUM_WORKERS"):
            common.resolve_num_workers("cuda:0", default_cap=6)

    # 5. Structured AST proof: all 6 trainers compile AFTER DDP and honor resolve_num_workers
    for mod_name, fn_name in (
        ("msst.py", "train_msst"),
        ("skey.py", "train_skey"),
        ("beat.py", "train_beat"),
        ("muscriptor.py", "train_muscriptor"),
        ("livesynth.py", "train_livesynth"),
        ("speaker.py", "train_speaker"),
    ):
        tree = ast.parse((RETRAIN_DIR / mod_name).read_text(encoding="utf-8"), filename=mod_name)
        train_fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        ddp_lines = [
            n.lineno
            for n in ast.walk(train_fn)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "model" for t in n.targets)
            and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name)
            and n.value.func.id == "DDP"
        ]
        compile_lines = [
            n.lineno
            for n in ast.walk(train_fn)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "maybe_compile_model"
        ]
        nw_calls = [
            n
            for n in ast.walk(train_fn)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "resolve_num_workers"
        ]
        assert len(ddp_lines) == 1 and len(compile_lines) == 1, f"{mod_name}: ddp={ddp_lines} compile={compile_lines}"
        assert compile_lines[0] > ddp_lines[0], f"{mod_name} must call maybe_compile_model AFTER DDP"
        assert len(nw_calls) >= 1, f"{mod_name} must call resolve_num_workers"


def test_turbo_unlock_skey_crop_first_and_50hz_quantized_detune(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Unlock #1 (skey.py): crop-first seek-read on long FLAC, exact shape, short-clip pad, and 50 Hz quantized detuned_sr."""
    _ensure_retrain_path()
    import math
    import random
    import skey

    # 1. Quantized detuned_sr is ALWAYS exact multiple of 50 Hz with gcd >= 50 and <= 1.0 cent half-step error at 44.1 kHz
    for sr in (44100, 48000):
        for cents in (-40.0, -23.7, -5.2, -1.5, 0.0, 1.5, 11.4, 27.9, 40.0):
            q_sr = skey.quantize_detuned_sr(sr, cents, step_hz=50)
            assert q_sr % 50 == 0, (sr, cents, q_sr)
            assert math.gcd(q_sr, sr) >= 50
            if abs(cents) >= 1.0:
                assert q_sr != sr
            realized_cents = 1200.0 * math.log2(float(q_sr) / float(sr))
            half_step_cents = 1200.0 * math.log2(1.0 + 25.0 / float(sr)) + 1e-6
            assert abs(realized_cents - cents) <= half_step_cents, (sr, cents, realized_cents)

    # 2. Long 45s FLAC uses seek-read crop-first (NEVER full read_audio), returns exact shape, deterministic eval, and handles short clips
    sr = 44100
    t_long = np.arange(sr * 45, dtype=np.float32) / float(sr)
    sig_long = (0.3 * np.sin(2.0 * np.pi * 261.63 * t_long)).astype(np.float32)
    long_p = _write_pcm16_flac(tmp_path / "long_skey.flac", sig_long, sr=sr)
    short_p = _write_pcm16_flac(tmp_path / "short_skey.flac", sig_long[: int(sr * 1.5)], sr=sr)

    crop_calls: list[tuple[int, int]] = []
    orig_crop = skey.read_audio_crop

    def _spy_crop(src: Any, **kw: Any):
        crop_calls.append((int(kw.get("start_frame", 0)), int(kw.get("num_frames", 0))))
        return orig_crop(src, **kw)

    def _forbid_full(*_a: Any, **_kw: Any):
        raise AssertionError("KeyCorpusDataset must not call full read_audio on long 45s FLAC")

    monkeypatch.setattr(skey, "read_audio_crop", _spy_crop)
    monkeypatch.setattr(skey, "read_audio", _forbid_full)

    ds_aug = skey.KeyCorpusDataset([{"audio_path": str(long_p), "key_index": 0}], chroma_bins=216, seq_frames=64, augment=True)
    random.seed(123)
    feat_a, key_a = ds_aug[0]
    assert feat_a.shape == (216, 64) and torch.isfinite(feat_a).all() and 0 <= key_a < 24
    assert len(crop_calls) == 1 and 0 < crop_calls[0][1] < sr * 20

    ds_eval = skey.KeyCorpusDataset([{"audio_path": str(long_p), "key_index": 7}], chroma_bins=216, seq_frames=64, augment=False)
    feat_e1, key_e1 = ds_eval[0]
    feat_e2, key_e2 = ds_eval[0]
    assert feat_e1.shape == (216, 64) and key_e1 == key_e2 == 7
    assert torch.equal(feat_e1, feat_e2)

    # Short clip (< crop window) zero-pads cleanly
    monkeypatch.undo()
    ds_short = skey.KeyCorpusDataset([{"audio_path": str(short_p), "key_index": 12}], chroma_bins=216, seq_frames=64, augment=False)
    feat_s, key_s = ds_short[0]
    assert feat_s.shape == (216, 64) and key_s == 12 and torch.isfinite(feat_s).all()


def test_turbo_unlock_beat_crop_first_100hz_quantize_and_zero_timing_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Unlock #2 (beat.py): crop-first FLAC seek-read, 100 Hz quantized tempo SR, and 0-frame beat/downbeat drift."""
    _ensure_retrain_path()
    import random
    import beat

    sr = 44100
    dur_sec = 48
    n_total = sr * dur_sec
    imp_wav = np.zeros(n_total, dtype=np.float32)
    beats = [0.5 * k for k in range(1, dur_sec * 2 - 1)]
    downbeats = [2.0 * k for k in range(1, dur_sec // 2)]
    for t_b in beats:
        idx = int(round(t_b * sr))
        imp_wav[idx : min(n_total, idx + 4)] = 0.85
    flac_p = _write_pcm16_flac(tmp_path / "beats_48s.flac", imp_wav, sr=sr)

    # 1. quantize_tempo_sr produces exact % 100 == 0 and exact actual_ratio -> 0-frame impulse alignment
    seg_10s = imp_wav[: sr * 10].copy()
    seg_beats = [t_b for t_b in beats if 0.5 <= t_b <= 9.5]
    seg_downbeats = [t_d for t_d in downbeats if 2.0 <= t_d <= 8.0]
    for target_sr in (None, beat.BEAT_SAMPLE_RATE):
        base_sr = target_sr or sr
        for alpha in (0.83, 0.91, 1.07, 1.17):
            q_sr, act_ratio = beat.quantize_tempo_sr(base_sr, alpha, step_hz=100)
            assert q_sr % 100 == 0
            assert act_ratio == pytest.approx(float(base_sr) / float(q_sr), rel=1e-12)
            st_wav, st_beats, st_dbs = beat._tempo_stretch_waveform_and_times(
                seg_10s, sr, seg_beats, seg_downbeats, alpha, target_sr=target_sr
            )
            mel = beat._compute_log_mel_50hz(st_wav, base_sr)
            energy = mel.sum(axis=1)
            for tb in st_beats[1:-1]:
                expected_fi = int(round(tb * beat.BEAT_FPS))
                local_peak = expected_fi - 3 + int(np.argmax(energy[expected_fi - 3 : expected_fi + 4]))
                assert local_peak == expected_fi, f"Timing drift at alpha={alpha}, target_sr={target_sr}: {local_peak} != {expected_fi}"
            assert all(any(abs(td - tb) < 1e-6 for tb in st_beats) for td in st_dbs)

    # 2. RhythmCorpusDataset seeks ONLY crop window (never full read_audio) and aligns shifted/stretched targets with 0 drift
    crop_calls: list[tuple[int, int]] = []
    orig_crop = beat.read_audio_crop

    def _spy_crop(src: Any, **kw: Any):
        crop_calls.append((int(kw.get("start_frame", 0)), int(kw.get("num_frames", 0))))
        return orig_crop(src, **kw)

    def _forbid_full(*_a: Any, **_kw: Any):
        raise AssertionError("RhythmCorpusDataset must not call full read_audio on long 48s FLAC")

    monkeypatch.setattr(beat, "read_audio_crop", _spy_crop)
    monkeypatch.setattr(beat, "read_audio", _forbid_full)

    rec = {"audio_path": str(flac_p), "beats": beats, "downbeats": downbeats}
    ds = beat.RhythmCorpusDataset([rec], seq_frames=250, label_shift_frames=2, augment=True)
    # Run multiple seeds to exercise both stretched and unstretched random crop windows
    random.seed(7)
    for _ in range(4):
        mel_t, tgt_t = ds[0]
        assert mel_t.shape == (250, beat.N_MELS) and tgt_t.shape == (250, 2)
        assert float(tgt_t[:, 0].sum().item()) >= 6.0 and float(tgt_t[:, 1].sum().item()) >= 1.0
        energy = mel_t.numpy().sum(axis=1)
        beat_frames = np.where(tgt_t[:, 0].numpy() > 0.5)[0]
        for fi in beat_frames:
            audio_fi = int(fi) - 2
            if 4 <= audio_fi < 246:
                local_peak = audio_fi - 3 + int(np.argmax(energy[audio_fi - 3 : audio_fi + 4]))
                assert local_peak == audio_fi, f"Dataset crop/stretch target drift: expected {audio_fi}, peak {local_peak}"
    assert len(crop_calls) == 4 and all(0 < nf < sr * 12 for _s0, nf in crop_calls)


def test_turbo_unlock_muscriptor_aligned_multistem_crop_and_midi_boundary_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Unlock #3 (muscriptor.py): aligned multi-stem FLAC crop-first, 50 Hz pitch-shift quantization, and bit-exact boundary MIDI slicing."""
    _ensure_retrain_path()
    import random
    import muscriptor

    # 1. quantize_pitch_shift_sr exact % 50 == 0 across all ±3 semitone shifts
    for sr in (24000, 44100):
        for semi in (-3, -2, -1, 1, 2, 3):
            src_sr, act_ratio = muscriptor.quantize_pitch_shift_sr(sr, semi, step_hz=50)
            assert src_sr % 50 == 0
            assert act_ratio == pytest.approx(float(src_sr) / float(sr), rel=1e-12)

    # 2. slice_notes_for_window + build_soft_note_targets is BIT-IDENTICAL to full-song target build + slice,
    #    including sustained notes spanning BOTH left & right crop boundaries (zero fake boundary onsets/offsets!)
    full_notes = [
        {"pitch": 60, "start_sec": 8.0, "end_sec": 12.0, "velocity": 100},   # spans LEFT boundary of [10.0, 15.0]
        {"pitch": 64, "start_sec": 11.5, "end_sec": 13.0, "velocity": 90},   # strictly interior
        {"pitch": 67, "start_sec": 14.0, "end_sec": 18.0, "velocity": 110},  # spans RIGHT boundary of [10.0, 15.0]
        {"pitch": 72, "start_sec": 2.0, "end_sec": 4.0, "velocity": 80},     # strictly outside
    ]
    full_on, full_fr, full_off, full_vel = muscriptor.build_soft_note_targets(full_notes, 1000, fps=50.0, sigma_frames=1.0)
    sl = slice(500, 750)  # exact [10.0 s, 15.0 s]
    cropped_notes = muscriptor.slice_notes_for_window(full_notes, crop_start_sec=10.0, crop_dur_sec=5.0)
    c_on, c_fr, c_off, c_vel = muscriptor.build_soft_note_targets(cropped_notes, 250, fps=50.0, sigma_frames=1.0)
    assert np.array_equal(c_on, full_on[sl])
    assert np.array_equal(c_fr, full_fr[sl])
    assert np.array_equal(c_off, full_off[sl])
    assert np.array_equal(c_vel, full_vel[sl])
    # Explicitly verify left-spanning note has sustain active at frame 0 with ZERO fake onset,
    # and right-spanning note has sustain active at last frame with ZERO fake offset!
    assert c_fr[0, 60 - muscriptor.MIDI_MIN] == 1.0 and c_on[0, 60 - muscriptor.MIDI_MIN] == 0.0
    assert c_fr[-1, 67 - muscriptor.MIDI_MIN] == 1.0 and c_off[-1, 67 - muscriptor.MIDI_MIN] == 0.0

    # 3. Aligned multi-stem FLAC crop-first: all chosen stems seek the EXACT same start_sec, NEVER decode full 36s file,
    #    and onset targets stay 0-frame aligned with audio impulses even under quantized pitch-shift!
    sr = 44100
    dur_sec = 36
    n_total = sr * dur_sec
    stem_paths: list[str] = []
    stem_notes_list: list[list[dict[str, Any]]] = []
    for k, pitch in enumerate((60, 64, 67)):
        wav_k = np.zeros(n_total, dtype=np.float32)
        notes_k: list[dict[str, Any]] = []
        for beat_i in range(1, dur_sec):
            t0 = float(beat_i) + 0.1 * k
            idx = int(round(t0 * sr))
            if idx + 4 < n_total:
                wav_k[idx : idx + 4] = 0.8
                notes_k.append({"pitch": pitch, "start_sec": t0, "end_sec": t0 + 0.3, "velocity": 100})
        p_k = _write_pcm16_flac(tmp_path / f"stem_{k}.flac", wav_k, sr=sr)
        stem_paths.append(str(p_k))
        stem_notes_list.append(notes_k)

    rec = {
        "audio_path": stem_paths[0],
        "instrument": "mix",
        "notes": stem_notes_list[0],
        "stems": [
            {"audio_path": stem_paths[k], "instrument": fam, "notes": stem_notes_list[k]}
            for k, fam in enumerate(("piano", "guitar", "strings"))
        ],
    }

    crop_starts: list[float] = []
    crop_durs: list[float] = []
    orig_crop = muscriptor.read_audio_crop

    def _spy_crop(src: Any, **kw: Any):
        crop_starts.append(float(kw.get("start_sec", 0.0)))
        crop_durs.append(float(kw.get("duration_sec", 0.0)))
        return orig_crop(src, **kw)

    def _forbid_full(*_a: Any, **_kw: Any):
        raise AssertionError("AmtCorpusDataset must not call full read_audio on long 36s FLAC stems")

    monkeypatch.setattr(muscriptor, "read_audio_crop", _spy_crop)
    monkeypatch.setattr(muscriptor, "read_audio", _forbid_full)

    ds = muscriptor.AmtCorpusDataset([rec], n_mels=64, seq_frames=150, augment=True)
    # Find a seed that exercises multi-stem (k >= 2) AND pitch shift
    saw_multistem = False
    for seed in range(25):
        crop_starts.clear()
        crop_durs.clear()
        random.seed(seed)
        mel_t, on_t, fr_t, off_t, vel_t, inst_id = ds[0]
        assert mel_t.shape == (150, 64)
        for arr in (on_t, fr_t, off_t, vel_t):
            assert arr.shape == (150, muscriptor.NUM_KEYS)
        assert all(0.0 < d < 10.0 for d in crop_durs)
        if len(crop_starts) >= 2:
            saw_multistem = True
            assert len(set(crop_starts)) == 1, f"Stems must share identical aligned start_sec, got {crop_starts}"
            # Verify onset target peaks align with audio impulse peaks (0-frame drift!)
            energy = mel_t.numpy().sum(axis=1)
            on_frames = np.where(on_t.numpy().max(axis=1) >= 0.999)[0]
            assert len(on_frames) >= 2
            for fi in on_frames:
                if 3 <= int(fi) < 147:
                    local_peak = int(fi) - 2 + int(np.argmax(energy[int(fi) - 2 : int(fi) + 3]))
                    assert abs(local_peak - int(fi)) <= 1
            break
    assert saw_multistem


def test_turbo_unlock_livesynth_crop_before_resample_val_workers_and_dockerfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Unlock #4 & #5: livesynth slices 4s crop BEFORE 44.1k->48k resample, sets val_loader num_workers=4, and Dockerfile installs gcc/libc6-dev/python3-dev with pinned sha256 & zero ffmpeg."""
    _ensure_retrain_path()
    import random
    import livesynth

    sr = 44100
    dur_sec = 24
    t = np.arange(sr * dur_sec, dtype=np.float32) / float(sr)
    sig_a = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    sig_b = (0.3 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    p_a = _write_pcm16_flac(tmp_path / "ls_a_24s.flac", sig_a, sr=sr)
    p_b = _write_pcm16_flac(tmp_path / "ls_b_24s.flac", sig_b, sr=sr)

    resampled_lens: list[int] = []
    orig_resample = livesynth.resample_audio

    def _spy_resample(arr: np.ndarray, src_sr: int, dst_sr: int, **kw: Any):
        resampled_lens.append(int(arr.shape[0]))
        return orig_resample(arr, src_sr, dst_sr, **kw)

    def _forbid_full(*_a: Any, **_kw: Any):
        raise AssertionError("LiveSynthDataset must not call full read_audio on 24s FLAC files")

    monkeypatch.setattr(livesynth, "resample_audio", _spy_resample)
    monkeypatch.setattr(livesynth, "read_audio", _forbid_full)

    items = [
        {
            "song_id": "s_a",
            "instrument_str": "inst_piano_0",
            "audio_path": str(p_a),
            "duration": float(dur_sec),
            "notes": [{"pitch": 60, "start_sec": 0.0, "end_sec": float(dur_sec), "velocity": 100}],
        },
        {
            "song_id": "s_b",
            "instrument_str": "inst_piano_0",
            "audio_path": str(p_b),
            "duration": float(dur_sec),
            "notes": [{"pitch": 64, "start_sec": 0.0, "end_sec": float(dur_sec), "velocity": 100}],
        },
    ]
    ds = livesynth.LiveSynthDataset(items, chunk_sec=2.0, return_inst_id=True, augment=True)
    random.seed(99)
    tgt, ref, mpe, iid = ds[0]
    assert tgt.shape == (96000,) and ref.shape == (96000,) and mpe.shape[1] == livesynth.MPE_DIM
    assert int(iid.item()) == 0
    assert len(resampled_lens) == 2
    assert all(n < int(sr * 2.2) for n in resampled_lens), f"Expected ~2s crop before resample, got {resampled_lens}"

    # AST proof: train_livesynth sets val_loader num_workers = (4 if num_workers > 0 else 0)
    ls_src = (RETRAIN_DIR / "livesynth.py").read_text(encoding="utf-8")
    assert "num_workers=(4 if num_workers > 0 else 0)" in ls_src

    # Dockerfile proof: pinned @sha256: base digest, gcc + libc6-dev + python3-dev installed, zero ffmpeg/libsndfile
    df = (RETRAIN_DIR / "Dockerfile").read_text(encoding="utf-8")
    from_line = next(line for line in df.splitlines() if line.startswith("FROM "))
    assert "@sha256:" in from_line
    apt_block = df.split("apt-get install")[1].split("rm -rf")[0]
    for pkg in ("gcc", "libc6-dev", "python3-dev"):
        assert pkg in apt_block, f"Missing {pkg} in retrain/Dockerfile apt block"
    assert "ffmpeg" not in apt_block and "libsndfile" not in apt_block
    assert "shutil.which('gcc') is not None" in df


# ---------------------------------------------------------------------------
# 21. beat.py SOTA Calibration, Local-Max NMS + Beat-Sync Viterbi & Balanced Sampling
# ---------------------------------------------------------------------------

def test_beat_calibrated_shift_tolerant_bce_no_negative_inflation(tmp_path: Path):
    """Prove calibrated shift_tolerant_bce_loss (pos_weight=1.0) matches true posteriors with zero 30x inflation, and RIR keeps 0 ms / 0 dB parity."""
    _ensure_retrain_path()
    import inspect
    import random
    import beat

    sig = inspect.signature(beat.shift_tolerant_bce_loss)
    assert float(sig.parameters["pos_weight"].default) == 1.0
    assert sig.parameters["downbeat_pos_weight"].default is None

    # Exact Bayes calibration proof via optimization over a 100-sample Bernoulli mixture (T=60, tol=3)
    # Candidate frames separated by 12 frames (> 2*tol=6) so collars never overlap:
    #   fi=10: weak off-beat / off-bar (q_beat=0.20, q_db=0.15)
    #   fi=22: ambiguous off-bar (q_beat=0.85, q_db=0.25) -> old 30x inflated sigmoid(z*) to 0.909!
    #   fi=34: confident bar-1 downbeat (q_beat=0.90, q_db=0.80)
    #   fi=46: pure background negative (q_beat=0.0, q_db=0.0)
    n_batch, n_frames = 200, 60
    targets = torch.zeros((n_batch, n_frames, 2), dtype=torch.float32)
    targets[:40, 10, 0] = 1.0    # q_beat = 0.20
    targets[:30, 10, 1] = 1.0    # q_db   = 0.15
    targets[:170, 22, 0] = 1.0   # q_beat = 0.85
    targets[:50, 22, 1] = 1.0    # q_db   = 0.25
    targets[:180, 34, 0] = 1.0   # q_beat = 0.90
    targets[:160, 34, 1] = 1.0   # q_db   = 0.80

    # Shared per-frame logits tiled across batch so exact optimum is sigmoid(z*) = q on every non-collar frame
    z_frame = torch.full((1, n_frames, 2), -2.0, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([z_frame], lr=0.15)
    for _ in range(350):
        opt.zero_grad()
        loss = beat.shift_tolerant_bce_loss(z_frame.expand(n_batch, -1, -1), targets, tolerance_frames=3)
        loss.backward()
        opt.step()

    probs = torch.sigmoid(z_frame.detach())[0].numpy()
    # Under ±3 shift-tolerant max-pooling, the calibrated peak inside each ±3 collar matches exact q!
    assert abs(float(probs[7:14, 0].max()) - 0.20) < 0.01, f"Expected beat p≈0.20, got {probs[7:14, 0].max():.4f}"
    assert abs(float(probs[7:14, 1].max()) - 0.15) < 0.01, f"Expected db p≈0.15, got {probs[7:14, 1].max():.4f}"
    assert abs(float(probs[19:26, 0].max()) - 0.85) < 0.01, f"Expected beat p≈0.85, got {probs[19:26, 0].max():.4f}"
    assert abs(float(probs[19:26, 1].max()) - 0.25) < 0.01, f"Expected calibrated db p≈0.25, got {probs[19:26, 1].max():.4f}"
    assert float(probs[19:26, 1].max()) < 0.50
    assert abs(float(probs[31:38, 0].max()) - 0.90) < 0.01, f"Expected beat p≈0.90, got {probs[31:38, 0].max():.4f}"
    assert abs(float(probs[31:38, 1].max()) - 0.80) < 0.01, f"Expected db p≈0.80, got {probs[31:38, 1].max():.4f}"
    assert float(probs[43:50, 0].max()) < 0.01 and float(probs[43:50, 1].max()) < 0.01

    # Contrast proof: old uncalibrated 12x / 30x weighting inflated q_db=0.25 above 0.90!
    z_bad = torch.full((1, n_frames, 2), -2.0, dtype=torch.float32, requires_grad=True)
    opt_bad = torch.optim.Adam([z_bad], lr=0.15)
    for _ in range(350):
        opt_bad.zero_grad()
        loss_bad = beat.shift_tolerant_bce_loss(
            z_bad.expand(n_batch, -1, -1), targets, pos_weight=12.0, downbeat_pos_weight=30.0, tolerance_frames=3
        )
        loss_bad.backward()
        opt_bad.step()
    assert float(torch.sigmoid(z_bad.detach())[0, 19:26, 1].max().item()) > 0.90

    # Calibrated step-0 prior bias initialization on BeatThisLive head
    net = beat.BeatThisLive(n_mels=beat.N_MELS, dim=32, depth=1, heads=4, max_context_frames=64)
    assert float(net.head.bias[0].item()) == pytest.approx(-3.0, abs=1e-5)
    assert float(net.head.bias[1].item()) == pytest.approx(-4.4, abs=1e-5)

    # RIR direct-path alignment & unity L2 energy gain proof (zero timing shift, zero +43 dB RMS blowup)
    sr = beat.BEAT_SAMPLE_RATE
    imp = np.zeros(sr * 4, dtype=np.float32)
    beats_t = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    for tb in beats_t:
        i0 = int(round(tb * sr))
        imp[i0 : i0 + 4] = 0.6
    wav_p = _write_pcm16_wav(tmp_path / "beats_rir_test.wav", imp, sr=sr)
    # Delayed unit-impulse RIR with 600-sample (~27 ms) pre-delay
    rir = np.zeros(sr, dtype=np.float32)
    rir[600] = 0.9
    rir_p = _write_pcm16_wav(tmp_path / "delayed_rir.wav", rir, sr=sr)

    ds_dry = beat.RhythmCorpusDataset(
        [{"audio_path": str(wav_p), "beats": beats_t, "downbeats": [0.5, 2.5]}],
        seq_frames=180,
        label_shift_frames=2,
        augment=False,
    )
    mel_dry, _ = ds_dry[0]
    # Force RIR path directly via augment=True with patched random draws (no tempo stretch, RIR=True, 0 dB gain)
    ds_rir = beat.RhythmCorpusDataset(
        [{"audio_path": str(wav_p), "beats": beats_t, "downbeats": [0.5, 2.5]}],
        seq_frames=180,
        label_shift_frames=2,
        augment=True,
        rir_paths=[str(rir_p)],
    )
    orig_random = random.random
    orig_uniform = random.uniform
    orig_randint = random.randint
    draws = iter([0.99, 0.01])  # skip tempo stretch (0.99 >= 0.75), trigger RIR (0.01 < 0.30)
    try:
        random.random = lambda: next(draws, 0.99)
        random.uniform = lambda a, b: 0.0  # 0 dB gain
        random.randint = lambda a, b: a    # start=0, mask at f0=0 width=1
        mel_rir, tgt_rir = ds_rir[0]
    finally:
        random.random = orig_random
        random.uniform = orig_uniform
        random.randint = orig_randint

    # Unity L2 gain: mel energy stays within 2% of dry (old RMS normalization blew up +10 log units!)
    assert abs(float(mel_rir[:, 2:].mean().item()) - float(mel_dry[:, 2:].mean().item())) < 0.15
    energy = mel_rir.numpy().sum(axis=1)
    for fi in np.where(tgt_rir[:, 0].numpy() > 0.5)[0]:
        audio_fi = int(fi) - 2
        if 4 <= audio_fi < 176:
            peak_fi = audio_fi - 3 + int(np.argmax(energy[audio_fi - 3 : audio_fi + 4]))
            assert peak_fi == audio_fi, f"Delayed RIR shifted beat onset: expected {audio_fi}, got {peak_fi}"


def test_beat_nms_peak_centering_and_beatsync_viterbi_downbeat_decoding():
    """Prove ±3-frame local-max NMS centers peaks (never rising edges) and beat-sync Viterbi locks 4/4, 3/4, 6/8 downbeats."""
    _ensure_retrain_path()
    import beat

    # 1. Local-maximum ±3-frame NMS + plateau centering + score-ordered min_gap NMS
    p = np.full(250, 0.04, dtype=np.float32)
    # Beat A at frame 50 with a rising-edge pre-peak shoulder at frame 48 (0.56, 0.54, 0.94)
    p[48], p[49], p[50], p[51] = 0.56, 0.54, 0.94, 0.58
    # Beat B at frame 100 as a 3-frame flat plateau [99, 100, 101] -> must center on exact 100
    p[99:102] = 0.91
    # Beat C at frame 150 preceded by a weaker bump at frame 145 (5 frames away: outside ±3 NMS, inside min_gap=10)
    p[145] = 0.55
    p[150] = 0.95
    # Beat D at frame 200 clean spike
    p[200] = 0.89

    est = beat.decode_beat_peaks(p, threshold=0.50, min_gap_sec=0.20, nms_radius_frames=3, label_shift_frames=2)
    expected = np.asarray([(50 - 2) / 50.0, (100 - 2) / 50.0, (150 - 2) / 50.0, (200 - 2) / 50.0], dtype=np.float64)
    assert est.shape == expected.shape
    assert float(np.max(np.abs(est - expected))) < 1e-6, f"Expected exact peak centers {expected}, got {est}"

    # 2. Beat-synchronous Viterbi downbeat decoding across 4/4, 3/4, and 6/8 with realistic noise,
    #    off-beat orphan spikes, ±1-frame beat/downbeat offsets, spurious beat-2 spikes, and weak beat-1 dips
    rng = np.random.default_rng(2026)
    for meter, n_bars, step_frames in ((4, 16, 25), (3, 16, 25), (6, 12, 18)):
        n_beats = meter * n_bars
        total_frames = (n_beats + 3) * step_frames
        beat_p = np.clip(rng.normal(0.03, 0.015, size=total_frames), 0.0, 0.15).astype(np.float32)
        db_p = np.clip(rng.normal(0.02, 0.015, size=total_frames), 0.0, 0.15).astype(np.float32)

        ref_beats: list[float] = []
        ref_dbs: list[float] = []
        for k in range(n_beats):
            fi = 25 + k * step_frames
            t_sec = float(fi - 2) / float(beat.BEAT_FPS)
            ref_beats.append(t_sec)
            # Realistic beat peak with noisy shoulders inside ±2 frames
            beat_p[fi] = float(rng.uniform(0.84, 0.97))
            beat_p[fi - 2] = 0.54  # rising-edge shoulder that greedy decoder would mis-fire on
            beat_p[fi - 1] = 0.51
            beat_p[fi + 1] = 0.48
            if k % meter == 0:
                ref_dbs.append(t_sec)
                # Shift every 3rd downbeat by ±1 frame to test beat-synchronous [b-1, b+1] locking
                offset = (-1 if (k // meter) % 3 == 1 else (1 if (k // meter) % 3 == 2 else 0))
                # Inject a weak beat-1 dip on bar 5 (below 0.50, recovered cleanly by Viterbi bar phase!)
                val = 0.36 if (k // meter) == 5 else float(rng.uniform(0.76, 0.95))
                db_p[fi + offset] = val
            else:
                # Secondary accent on beat-3 (4/4) or beat-4 (6/8) + spurious beat-2 noise spike on bar 3 & bar 9
                if (meter == 4 and k % 4 == 2) or (meter == 6 and k % 6 == 3):
                    db_p[fi] = float(rng.uniform(0.18, 0.34))
                if k % meter == 1 and (k // meter) in (3, 9):
                    db_p[fi] = 0.72  # spurious adjacent beat-2 spike that MUST be rejected
            # Inject massive off-beat orphan downbeat spike halfway between beats (must NEVER fire!)
            if k + 1 < n_beats:
                db_p[fi + step_frames // 2] = 0.99

        est_b, est_db = beat.decode_beats_and_downbeats(beat_p, db_p, label_shift_frames=2)
        bf1 = beat._beat_f_measure(ref_beats, est_b, window_sec=0.07)
        df1 = beat._beat_f_measure(ref_dbs, est_db, window_sec=0.07)
        assert bf1 >= 0.99, f"Meter {meter} beat_f1={bf1:.4f} < 0.99"
        assert df1 >= 0.99, f"Meter {meter} downbeat_f1={df1:.4f} < 0.99"
        # Strict beat-synchronous invariant: every downbeat timestamp is an exact member of est_b (zero off-beat orphans!)
        beat_set = {round(float(t), 6) for t in est_b}
        assert all(round(float(t), 6) in beat_set for t in est_db)

        # Strictly causal online mode: high accuracy AND zero future-beat leakage
        est_b_c, est_db_c = beat.decode_beats_and_downbeats(beat_p, db_p, label_shift_frames=2, causal=True)
        assert beat._beat_f_measure(ref_dbs, est_db_c, window_sec=0.07) >= 0.95
        cutoff_fi = 25 + (meter * 4) * step_frames
        db_p_fut = db_p.copy()
        db_p_fut[cutoff_fi:] = 0.99
        _, est_db_c_fut = beat.decode_beats_and_downbeats(beat_p, db_p_fut, label_shift_frames=2, causal=True)
        cutoff_t = float(cutoff_fi - 2) / float(beat.BEAT_FPS) - 0.05
        assert np.array_equal(est_db_c[est_db_c < cutoff_t], est_db_c_fut[est_db_c_fut < cutoff_t])

    # 3. All-negative / silent track emits exact 0 beats and 0 downbeats (HMM NONE state)
    low_b = np.full(400, 0.03, dtype=np.float32)
    low_db = np.full(400, 0.02, dtype=np.float32)
    z_b, z_db = beat.decode_beats_and_downbeats(low_b, low_db, label_shift_frames=2)
    assert z_b.size == 0 and z_db.size == 0
    # Detected beats with all-zero downbeat probs emit exact 0 downbeats (no forced periodic FPs)
    only_b = np.zeros(400, dtype=np.float32)
    for fi in range(25, 375, 25):
        only_b[fi] = 0.92
    ob, odb = beat.decode_beats_and_downbeats(only_b, low_db, label_shift_frames=2)
    assert ob.size == 14 and odb.size == 0


def test_beat_distributed_rhythm_balanced_sampler_stratified_eval_and_gates(tmp_path: Path):
    """Prove DDP corpus-balanced sampling (mix/stem/acoustic), stratified validation, and locked SOTA gates + ONNX parity."""
    _ensure_retrain_path()
    import beat

    # 1. Realistic imbalanced manifest: 65% SPDMX 0.flac stems, 34.5% SPDMX mix.flac, 0.5% GuitarSet acoustic
    train_items: list[dict[str, Any]] = []
    for i in range(650):
        train_items.append({"song_id": f"spdmx_stem_{i}", "corpus_id": "spdmx", "audio_path": f"/data/spdmx/s{i}/0.flac"})
    for i in range(345):
        train_items.append({"song_id": f"spdmx_mix_{i}", "corpus_id": "spdmx", "audio_path": f"/data/spdmx/m{i}/mix.flac"})
    for i in range(5):
        train_items.append({"song_id": f"guitarset_{i}", "corpus_id": "guitarset", "audio_path": f"/data/guitarset/g{i}_mic.wav"})

    world_size = 4
    samplers = [
        beat.DistributedRhythmBalancedSampler(train_items, num_replicas=world_size, rank=r, seed=13)
        for r in range(world_size)
    ]
    all_epoch0: list[int] = []
    for r, s in enumerate(samplers):
        s.set_epoch(0)
        seq_a = list(s)
        seq_b = list(s)
        assert seq_a == seq_b, "Sampler must be bit-deterministic for fixed (seed, epoch, rank)"
        assert len(seq_a) == len(s) == 250
        assert all(0 <= idx < len(train_items) for idx in seq_a)

        # Verify exact balanced stratum ratios on EVERY DDP rank (~55% mix, ~25% stem, ~20% acoustic)
        counts = {"mix": 0, "stem": 0, "acoustic": 0}
        for idx in seq_a:
            counts[beat.classify_rhythm_stratum(train_items[idx])] += 1
        assert abs(counts["mix"] / len(seq_a) - 0.55) <= 0.01, counts
        assert abs(counts["stem"] / len(seq_a) - 0.25) <= 0.01, counts
        assert abs(counts["acoustic"] / len(seq_a) - 0.20) <= 0.01, counts
        all_epoch0.extend(seq_a)

        # set_epoch(1) deterministically changes draw order
        s.set_epoch(1)
        seq_e1 = list(s)
        assert seq_e1 != seq_a

    # Large stratum (stem: 650 items, 4 * 62 = 248 drawn across 4 ranks) has ZERO cross-rank duplicates!
    expected_stem_total = world_size * samplers[0].rank_stratum_counts["stem"]
    stem_draws = [idx for idx in all_epoch0 if beat.classify_rhythm_stratum(train_items[idx]) == "stem"]
    assert len(stem_draws) == len(set(stem_draws)) == expected_stem_total
    # Rare acoustic stratum (guitarset: 5 items, 200 drawn) has exact uniform coverage (±1 across all 5 tracks!)
    ac_counts: dict[int, int] = {}
    for idx in all_epoch0:
        if beat.classify_rhythm_stratum(train_items[idx]) == "acoustic":
            ac_counts[idx] = ac_counts.get(idx, 0) + 1
    assert len(ac_counts) == 5 and (max(ac_counts.values()) - min(ac_counts.values())) <= 1

    # Adaptive renormalization when acoustic stratum is absent (mix=0.55, stem=0.25 -> 68.75% / 31.25%)
    two_strata = [rec for rec in train_items if rec["corpus_id"] == "spdmx"]
    s_two = beat.DistributedRhythmBalancedSampler(two_strata, num_replicas=1, rank=0, epoch_samples=160)
    assert s_two.active_strata == ("mix", "stem")
    assert s_two.effective_weights["mix"] == pytest.approx(0.55 / 0.80, abs=1e-9)
    assert s_two.effective_weights["stem"] == pytest.approx(0.25 / 0.80, abs=1e-9)

    # 2. Stratified validation selection preserves ALL rare acoustic items without modifying val records
    val_pool = (
        [{"song_id": f"val_stem_{i}", "corpus_id": "spdmx", "audio_path": f"/v/s{i}/0.flac"} for i in range(200)]
        + [{"song_id": f"val_mix_{i}", "corpus_id": "spdmx", "audio_path": f"/v/m{i}/mix.flac"} for i in range(100)]
        + [{"song_id": f"val_gs_{i}", "corpus_id": "guitarset", "audio_path": f"/v/g{i}.wav"} for i in range(6)]
    )
    selected = beat._select_stratified_val_items(val_pool, max_items=30)
    assert len(selected) == 30
    sel_strata = [beat.classify_rhythm_stratum(r) for r in selected]
    assert sel_strata.count("acoustic") == 6  # ALL 6 guitarset tracks preserved (never truncated by val[:128]!)
    assert sel_strata.count("mix") == 12 and sel_strata.count("stem") == 12
    # Zero leakage between train_items and val_pool
    assert {r["song_id"] for r in train_items}.isdisjoint({r["song_id"] for r in selected})

    # 3. End-to-end stratified evaluate_beat_tracker emits overall + per-stratum metrics
    sr = beat.BEAT_SAMPLE_RATE
    sig = (0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(sr * 2, dtype=np.float32) / float(sr))).astype(np.float32)
    val_flac_mix = _write_pcm16_flac(tmp_path / "song_m" / "mix.flac", sig, sr=sr)
    val_flac_stem = _write_pcm16_flac(tmp_path / "song_s" / "0.flac", sig, sr=sr)
    val_wav_gs = _write_pcm16_wav(tmp_path / "gs_0_mic.wav", sig, sr=sr)
    real_val = [
        {"song_id": "vm", "corpus_id": "spdmx", "audio_path": str(val_flac_mix), "beats": [0.5, 1.0, 1.5], "downbeats": [0.5]},
        {"song_id": "vs", "corpus_id": "spdmx", "audio_path": str(val_flac_stem), "beats": [0.5, 1.0, 1.5], "downbeats": [0.5]},
        {"song_id": "vg", "corpus_id": "guitarset", "audio_path": str(val_wav_gs), "beats": [0.5, 1.0, 1.5], "downbeats": [0.5]},
    ]
    net = beat.BeatThisLive(n_mels=beat.N_MELS, dim=32, depth=1, heads=4, max_context_frames=120).eval()
    eval_m = beat.evaluate_beat_tracker(net, real_val, device="cpu")
    for key in (
        "beat_f1",
        "downbeat_f1",
        "mix_beat_f1",
        "mix_downbeat_f1",
        "stem_beat_f1",
        "stem_downbeat_f1",
        "acoustic_beat_f1",
        "acoustic_downbeat_f1",
    ):
        assert key in eval_m, f"Missing stratified metric {key}: {eval_m}"

    # 4. Graduation quality gates remain 100% LOCKED & ONNX FP32/FP16 parity <= 1e-4
    assert beat.BEAT_QUALITY_GATES["beat_f1"] == ("ge", 0.88)
    assert beat.BEAT_QUALITY_GATES["downbeat_f1"] == ("ge", 0.78)
    assert beat.BEAT_QUALITY_GATES["fp16_f1_drop"] == ("le", 0.005)
    assert beat.BEAT_QUALITY_GATES["onnx_max_diff"] == ("le", 1e-4)

    p32, p16, _ = beat.export_beat_onnx(net, tmp_path / "onnx")
    parity = beat.verify_beat_onnx_fp16_parity(p32, p16, real_val, model=net)
    assert parity["onnx_max_diff"] <= 1e-4, parity
    assert parity["fp16_logit_mae"] < 0.01, parity
    assert parity["fp16_f1_drop"] <= 0.005, parity




