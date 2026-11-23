"""Persistent NDJSON stdio worker running Librosa 1.0.1 musical analysis."""
from __future__ import annotations

import json
import sys
import traceback
import numpy as np
import librosa


def round3(val: float) -> float:
    return round(float(val), 3)


def analyze_file(path: str, hint_bpm: float | None = None, meter: int = 4) -> dict:
    sr_target = 22050
    n_fft = 2048
    hop_length = 512

    y, sr = librosa.load(path, sr=sr_target, mono=True, dtype=np.float32)
    duration_sec = float(len(y) / sr) if len(y) > 0 else 0.0
    if duration_sec <= 0.0:
        raise ValueError("Empty audio buffer")

    meter = max(2, min(7, int(meter or 4)))

    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length)).astype(np.float32)
    S_pow = S ** 2
    M_db = librosa.power_to_db(librosa.feature.melspectrogram(S=S_pow, sr=sr), ref=np.max)
    n_frames = int(S.shape[1])

    onset_env = librosa.onset.onset_strength(S=M_db, sr=sr, hop_length=hop_length)
    p98_onset = float(np.percentile(onset_env, 98)) if len(onset_env) > 0 else 1.0
    if p98_onset <= 1e-6:
        p98_onset = 1.0
    onset_norm = np.clip(onset_env / p98_onset, 0.0, 1.0)

    start_bpm = float(hint_bpm) if (hint_bpm is not None and 45.0 <= float(hint_bpm) <= 240.0) else 120.0
    tempo_raw, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length,
        start_bpm=start_bpm,
        trim=False,
    )
    detected_bpm = float(np.atleast_1d(tempo_raw)[0]) if np.size(tempo_raw) > 0 else start_bpm
    if not np.isfinite(detected_bpm) or detected_bpm < 45.0 or detected_bpm > 240.0:
        detected_bpm = start_bpm

    bpm = round(float(hint_bpm), 2) if (hint_bpm is not None and 45.0 <= float(hint_bpm) <= 240.0) else round(detected_bpm, 2)
    pulse_bpm = round(bpm / 2.0, 1) if bpm >= 155.0 else bpm

    beat_frames = np.asarray(beat_frames, dtype=int)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length) if len(beat_frames) > 0 else np.array([], dtype=np.float32)

    beats = []
    for idx, (bf, bt) in enumerate(zip(beat_frames, beat_times)):
        f_idx = max(0, min(len(onset_norm) - 1, int(bf)))
        beats.append({
            "index": idx,
            "bar": idx // meter,
            "beatInBar": idx % meter,
            "t": round3(bt),
            "strength": round3(onset_norm[f_idx]),
        })

    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length,
        backtrack=True,
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_length) if len(onset_frames) > 0 else np.array([], dtype=np.float32)
    hits = []
    for of, ot in zip(onset_frames, onset_times):
        f_idx = max(0, min(len(onset_norm) - 1, int(of)))
        hits.append({
            "t": round3(ot),
            "strength": round3(onset_norm[f_idx]),
        })

    rms = librosa.feature.rms(S=S)[0]
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(S=S)[0]
    chroma = librosa.feature.chroma_stft(S=S_pow, sr=sr)

    # Build bar boundaries from Librosa beat frames grouped by meter
    bar_starts: list[float] = [0.0]
    for i in range(0, len(beat_times), meter):
        t = float(beat_times[i])
        if t - bar_starts[-1] >= 0.35 and duration_sec - t >= 0.2:
            bar_starts.append(t)
    if len(bar_starts) == 1:
        bar_period = (60.0 / bpm) * meter
        t = bar_period
        while t < duration_sec - 0.2:
            bar_starts.append(t)
            t += bar_period
    bar_edges = bar_starts + [duration_sec]

    raw_bars = []
    for idx in range(len(bar_edges) - 1):
        s_sec = bar_edges[idx]
        e_sec = bar_edges[idx + 1]
        f0 = max(0, min(n_frames - 1, int(librosa.time_to_frames(s_sec, sr=sr, hop_length=hop_length))))
        f1 = max(f0 + 1, min(n_frames, int(librosa.time_to_frames(e_sec, sr=sr, hop_length=hop_length))))
        c_vec = np.mean(chroma[:, f0:f1], axis=1)
        c_norm = float(np.linalg.norm(c_vec))
        if c_norm > 1e-6:
            c_vec = c_vec / c_norm
        raw_bars.append({
            "index": idx,
            "startSec": round3(s_sec),
            "endSec": round3(e_sec),
            "energy": float(np.mean(rms[f0:f1])),
            "centroidHz": round(float(np.mean(centroid[f0:f1])), 1),
            "bandwidthHz": round(float(np.mean(bandwidth[f0:f1])), 1),
            "flatness": round(float(np.mean(flatness[f0:f1])), 4),
            "chroma": [round3(v) for v in c_vec],
        })

    max_e = max((b["energy"] for b in raw_bars), default=1.0)
    if max_e <= 1e-6:
        max_e = 1.0
    for b in raw_bars:
        b["energy"] = round3(min(1.0, max(0.0, b["energy"] / max_e)))

    # Structural segmentation via Librosa agglomerative clustering on beat-synchronous MFCC + chroma
    segments: list[float] = [0.0]
    if len(beat_frames) >= 4:
        valid_beats = beat_frames[(beat_frames > 2) & (beat_frames < n_frames - 2)]
        if len(valid_beats) >= 3:
            fixed_beats = librosa.util.fix_frames(valid_beats, x_min=0, x_max=n_frames)
            mfcc = librosa.feature.mfcc(S=M_db, n_mfcc=13)
            feat = np.vstack([mfcc, chroma])
            mean = np.mean(feat, axis=1, keepdims=True)
            std = np.std(feat, axis=1, keepdims=True) + 1e-6
            feat_z = (feat - mean) / std
            synced = librosa.util.sync(feat_z, fixed_beats, aggregate=np.mean)
            k = max(2, min(10, int(round(duration_sec / 20.0))))
            k = min(k, int(synced.shape[1]))
            if k >= 2:
                bound_idx = librosa.segment.agglomerative(synced, k=k)
                bound_frames = np.clip(fixed_beats[bound_idx], 0, n_frames - 1)
                bound_times = librosa.frames_to_time(bound_frames, sr=sr, hop_length=hop_length)
                for bt in bound_times:
                    val = round3(bt)
                    if val > segments[-1] + 0.5 and duration_sec - val >= 1.0:
                        segments.append(val)

    return {
        "bpm": bpm,
        "pulseBpm": pulse_bpm,
        "meter": meter,
        "durationSec": round3(duration_sec),
        "beats": beats,
        "bars": raw_bars,
        "hits": hits,
        "segments": segments,
    }


def main() -> None:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        req_id = None
        try:
            payload = json.loads(raw)
            req_id = payload.get("id")
            result = analyze_file(
                path=str(payload["path"]),
                hint_bpm=payload.get("bpm"),
                meter=int(payload.get("meter") or 4),
            )
            sys.stdout.write(json.dumps({"id": req_id, "ok": True, "result": result}) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({
                "id": req_id,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc(limit=3),
            }) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
