"""Training audio decoding, loudnorm vocal chunk slicing, and workspace scratch hygiene."""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

DRY_VOCAL_CAPTION = "isolated solo vocals, a cappella, dry studio vocal"
TRAINING_ROOT_TTL_SECONDS = 86400


def decode_audio(source: Path, destination: Path) -> float:
    """Decode installed formats without clipping, gain normalization, or trim."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=channels,sample_rate,duration:format=duration",
            "-of",
            "json",
            str(source),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    if len(streams) != 1 or int(streams[0].get("channels", 0)) not in (1, 2):
        raise ValueError("A mono or stereo audio stream is required")
    duration = float(streams[0].get("duration") or data.get("format", {}).get("duration") or 0)
    if not math.isfinite(duration) or not 0 < duration <= 360:
        raise ValueError("Audio duration must be positive and at most 360 seconds")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-vn",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_f32le",
            str(destination),
        ],
        check=True,
        capture_output=True,
    )
    import soundfile as sf

    info = sf.info(str(destination))
    actual = info.frames / info.samplerate
    if not math.isfinite(actual) or actual <= 0 or abs(actual - duration) > max(0.25, duration * 0.01):
        raise ValueError("Decoded audio duration differs from the source")
    return actual


def _deterministic_trigger_tag(task_id: str, explicit_metadata: Optional[dict[str, Any]] = None) -> str:
    explicit = (explicit_metadata or {}).get("custom_tag")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    tag_slug = re.sub(r"[^a-z0-9]", "", task_id.lower())[-10:] or "voice"
    return f"vx_{tag_slug}"


def _sweep_stale_training_roots(
    artifact_root: Path,
    *,
    max_age_seconds: int = TRAINING_ROOT_TTL_SECONDS,
    keep_task_id: Optional[str] = None,
) -> None:
    """Remove completed training job directories older than ``max_age_seconds``."""
    if not artifact_root.is_dir():
        return
    cutoff = time.time() - max_age_seconds
    for child in artifact_root.iterdir():
        if not child.is_dir():
            continue
        if keep_task_id and child.name == keep_task_id:
            continue
        try:
            if child.stat().st_mtime < cutoff:
                shutil.rmtree(child, ignore_errors=True)
        except OSError:
            pass


def _purge_training_scratch(root: Path) -> None:
    """Delete large intermediate audio/chunk/tensor scratch files while keeping served ``artifact/``."""
    if not root.is_dir():
        return
    for name in ("source.audio", "source.wav", "mix.audio", "mix.wav", "dataset.json"):
        target = root / name
        if target.is_file():
            try:
                target.unlink()
            except OSError:
                pass
    for sample_wav in root.glob("sample-*.wav"):
        try:
            sample_wav.unlink()
        except OSError:
            pass
    for subdir in ("chunks", "mix-chunks", "tensors", "input-tensors"):
        folder = root / subdir
        if folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)


def _write_loudnorm_chunk(
    audio: Any,
    sr: int,
    start_sec: float,
    end_sec: float,
    raw_path: Path,
    norm_path: Path,
    *,
    caption: str,
    clean_base: dict[str, Any],
    trigger_tag: str,
    chunk_lyrics: str,
) -> dict[str, Any]:
    import soundfile as sf

    total_frames = audio.shape[0]
    s_i = max(0, min(total_frames - 1, int(round(start_sec * sr))))
    e_i = max(s_i + 1, min(total_frames, int(round(end_sec * sr))))
    sf.write(str(raw_path), audio[s_i:e_i], sr, subtype="FLOAT")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(raw_path),
            "-af",
            "loudnorm=I=-14:TP=-1.0:LRA=11",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_f32le",
            str(norm_path),
        ],
        check=True,
        capture_output=True,
    )
    raw_path.unlink(missing_ok=True)
    info = sf.info(str(norm_path))
    entry: dict[str, Any] = {
        **clean_base,
        "caption": caption,
        "audio_path": str(norm_path),
        "filename": norm_path.name,
        "duration": round(info.frames / float(info.samplerate), 3),
        "custom_tag": trigger_tag,
        "is_instrumental": False,
    }
    if chunk_lyrics:
        entry["lyrics"] = chunk_lyrics
        entry["raw_lyrics"] = chunk_lyrics
    return entry


def _slice_vocal_chunks(
    source_wav: Path,
    chunks_dir: Path,
    duration: float,
    explicit_metadata: dict[str, Any],
    task_id: str,
    mix_wav: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Slice isolated vocal audio (and optional matching full-mix segments) into clean -14 LUFS chunks."""
    import numpy as np
    import soundfile as sf

    chunks_dir.mkdir(parents=True, exist_ok=True)
    audio, sr = sf.read(str(source_wav), dtype="float32", always_2d=True)
    total_frames = audio.shape[0]
    total_dur = total_frames / float(sr)

    trigger_tag = _deterministic_trigger_tag(task_id, explicit_metadata)
    alignment = explicit_metadata.get("lyrics_alignment")
    base_lyrics = str(explicit_metadata.get("raw_lyrics") or explicit_metadata.get("lyrics") or "").strip()

    segments: list[tuple[float, float, str]] = []
    if isinstance(alignment, dict) and isinstance(alignment.get("lines"), list):
        sung_lines = [
            l
            for l in alignment["lines"]
            if isinstance(l, dict)
            and not l.get("isTag")
            and isinstance(l.get("start"), (int, float))
            and isinstance(l.get("end"), (int, float))
            and float(l["end"]) > float(l["start"])
            and str(l.get("text", "")).strip()
        ]
        if sung_lines:
            i = 0
            while i < len(sung_lines):
                seg_start = max(0.0, float(sung_lines[i]["start"]) - 0.35)
                seg_end = float(sung_lines[i]["end"])
                seg_texts = [str(sung_lines[i]["text"]).strip()]
                j = i + 1
                while j < len(sung_lines):
                    cand_end = float(sung_lines[j]["end"])
                    if (cand_end - seg_start) > 25.0 and (seg_end - seg_start) >= 12.0:
                        break
                    seg_end = cand_end
                    seg_texts.append(str(sung_lines[j]["text"]).strip())
                    j += 1
                seg_end = min(total_dur, seg_end + 0.35)
                if (seg_end - seg_start) >= 4.0:
                    segments.append((seg_start, seg_end, "\n".join(seg_texts)))
                i = j

    if len(segments) < 8 and total_dur >= 12.0:
        target_count = max(8, min(16, int(round(total_dur / 16.0)) or 8))
        win_len = min(22.0, max(12.0, total_dur * 0.55 if total_dur < 36.0 else 20.0))
        win_len = min(win_len, total_dur)
        hop = max(1.0, (total_dur - win_len) / max(1, target_count - 1)) if total_dur > win_len else 0.0
        fallback_segments: list[tuple[float, float, str]] = []
        for idx in range(target_count):
            s = min(max(0.0, idx * hop), max(0.0, total_dur - win_len))
            e = min(total_dur, s + win_len)
            chunk_lyrics = base_lyrics
            if isinstance(alignment, dict) and isinstance(alignment.get("lines"), list):
                matched = [
                    str(l.get("text", "")).strip()
                    for l in alignment["lines"]
                    if isinstance(l, dict)
                    and not l.get("isTag")
                    and isinstance(l.get("start"), (int, float))
                    and isinstance(l.get("end"), (int, float))
                    and float(l["end"]) >= s
                    and float(l["start"]) <= e
                    and str(l.get("text", "")).strip()
                ]
                if matched:
                    chunk_lyrics = "\n".join(matched)
            fallback_segments.append((s, e, chunk_lyrics))
        segments = fallback_segments if len(fallback_segments) > len(segments) else segments

    if not segments:
        segments = [(0.0, min(total_dur, 240.0), base_lyrics)]

    scored: list[tuple[float, float, float, str]] = []
    for s, e, txt in segments:
        s_i = max(0, min(total_frames - 1, int(round(s * sr))))
        e_i = max(s_i + 1, min(total_frames, int(round(e * sr))))
        rms = float(np.sqrt(np.mean(np.square(audio[s_i:e_i]))))
        if rms > 1e-4:
            scored.append((rms, s, e, txt))
    if not scored:
        scored = [(1.0, s, e, txt) for s, e, txt in segments]
    if len(scored) > 16:
        scored.sort(key=lambda item: item[0], reverse=True)
        scored = sorted(scored[:16], key=lambda item: item[1])

    out_samples: list[dict[str, Any]] = []
    clean_base = {
        k: v
        for k, v in explicit_metadata.items()
        if k not in ("lyrics_alignment", "audio_path", "filename", "duration")
    }
    has_mix = mix_wav is not None and mix_wav.is_file()
    mix_audio = None
    mix_sr = sr
    if has_mix:
        mix_audio, mix_sr = sf.read(str(mix_wav), dtype="float32", always_2d=True)
    full_mix_caption = str(clean_base.get("caption") or "").strip()
    dry_caption = (
        DRY_VOCAL_CAPTION
        if (has_mix or bool(explicit_metadata.get("isolated_vocals")))
        else (full_mix_caption or DRY_VOCAL_CAPTION)
    )
    mix_chunks_dir = chunks_dir.parent / "mix-chunks"
    if has_mix:
        mix_chunks_dir.mkdir(parents=True, exist_ok=True)

    for idx, (_rms, s, e, chunk_lyrics) in enumerate(scored):
        out_samples.append(
            _write_loudnorm_chunk(
                audio,
                sr,
                s,
                e,
                chunks_dir / f"raw-{idx:02d}.wav",
                chunks_dir / f"chunk-{idx:02d}.wav",
                caption=dry_caption,
                clean_base=clean_base,
                trigger_tag=trigger_tag,
                chunk_lyrics=chunk_lyrics,
            )
        )
        if has_mix and mix_audio is not None and full_mix_caption:
            out_samples.append(
                _write_loudnorm_chunk(
                    mix_audio,
                    mix_sr,
                    s,
                    e,
                    mix_chunks_dir / f"raw-mix-{idx:02d}.wav",
                    mix_chunks_dir / f"mix-{idx:02d}.wav",
                    caption=full_mix_caption,
                    clean_base=clean_base,
                    trigger_tag=trigger_tag,
                    chunk_lyrics=chunk_lyrics,
                )
            )
    return out_samples
