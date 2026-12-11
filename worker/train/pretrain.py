"""Resumable Unlimited-Scale 3-Stage 48 kHz Commercial-Clean HSVC-Base-48k Pretrainer + Eval + RefEnc.

Reads persistent prepared lossless 48 kHz slices & int8 ContentVec/SwiftF0 features directly from
Cloud Run GCS FUSE (`/mnt/gcs/prepared/` -> `gs://rawchunks-acestep-us-central1/hsvc-clean/prepared/`),
supporting 500-600+ hours (~250+ GB) with 0.0s startup/resume time and zero 60 GiB RAM-disk wall.

3-Stage Frontier Recipe:
  - Stage 1 (300,000 steps): Broad ~488h multilingual speech + expressive singing
    (`bs=48`, `lr_g=2.5e-4`, `lr_d=1.5e-4`, `warmup=2000`, `adv_warmup=4000`, `swap_start=12000`, `singing_ratio=0.32`).
  - Stage 2 (40,000 steps, step 300k -> 340k): Studio mastering polish via native `--resume --reset-scheduler`
    (`lr_g=4.5e-5`, `lr_d=1.2e-5`, `swap_disc_weight=0.0`, `singing_ratio=0.75`, `stft_mag=9.0`, `stft_sc=4.5`,
    `mel=34.0`, `ema_decay=0.9995`, preserving EMA, D, & centroids).
  - Stage 3 (40,000 steps): Chained 2-phase zero-shot `HSVCReferenceEncoder` (`ref_enc.pth`: distillation + cross-utterance `HSVCLoss`).

Every 10,000 steps, automatically evaluates held-out 48 kHz singing & speech clips on CPU (zero VRAM impact)
logging multi-band log-STFT L1 (`0-4k / 4-12k / 12-24k`) to Cloud Logging and GCS `eval_history.jsonl`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Optional

import numpy as np
import torch

from audio import read_audio
from corpus import build_and_prepare_clean_corpus
from refenc import train_reference_encoder

DEFAULT_BUCKET = "rawchunks-acestep-us-central1"
DEFAULT_CLEAN_PREFIX = "hsvc-clean"
DEFAULT_VOICE_PREFIX = "voice"
EXIT_CODE_RESUME = 75
DEFAULT_MILESTONE_SYNC_SEC = 45.0
_STOP_REQUESTED = threading.Event()

PRETRAIN_QUALITY_GATES: dict[str, tuple[str, float]] = {
    "f0_corr": ("ge", 0.85),
    "speaker_sim": ("ge", 0.80),
    "mcd_db": ("le", 7.5),
    "singing_l1_0-4k": ("le", 2.0),
    "singing_l1_4-12k": ("le", 2.0),
    "singing_l1_12-24k": ("le", 2.0),
    "speech_l1_0-4k": ("le", 2.0),
    "speech_l1_4-12k": ("le", 2.0),
    "speech_l1_12-24k": ("le", 2.0),
}


def save_preemption_checkpoint(
    ckpt_path: Path,
    *,
    step: int,
    model: Any,
    optimizer: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically persist preemption checkpoint including model, optimizer, scheduler, and GradScaler state."""
    payload: dict[str, Any] = {
        "step": int(step),
        "model": model.state_dict() if hasattr(model, "state_dict") else model,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    if extra:
        payload.update(extra)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".pt.part")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)
    return ckpt_path


def load_preemption_checkpoint(
    ckpt_path: Path,
    *,
    model: Any,
    optimizer: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
) -> dict[str, Any]:
    """Restore model, optimizer, scheduler, and GradScaler state safely with weights_only=True."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or "model" not in ck:
        raise ValueError(f"Malformed preemption checkpoint at {ckpt_path}")
    model.load_state_dict(ck["model"])
    if optimizer is not None and isinstance(ck.get("optimizer"), dict):
        optimizer.load_state_dict(ck["optimizer"])
    if scheduler is not None and isinstance(ck.get("scheduler"), dict):
        scheduler.load_state_dict(ck["scheduler"])
    if scaler is not None and isinstance(ck.get("scaler"), dict):
        scaler.load_state_dict(ck["scaler"])
    return ck


def _compute_timbre_cepstral_metrics(
    ref_wav: np.ndarray,
    gen_wav: np.ndarray,
    sr: int = 48000,
    *,
    ref_f0: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Delegate to canonical SPTK-calibrated MCD, cepstral speaker similarity, and YIN F0 correlation in `refenc`."""
    from refenc import compute_acoustic_quality_metrics

    return compute_acoustic_quality_metrics(ref_wav, gen_wav, sr=sr, ref_f0=ref_f0)


def _flatten_pretrain_eval_metrics(eval_result: Optional[Mapping[str, Any]]) -> dict[str, float]:
    """Flatten nested singing_l1/speech_l1 + acoustic quality metrics for fail-closed gate verification."""
    if not isinstance(eval_result, Mapping):
        return {}
    flat: dict[str, float] = {}
    for k in ("f0_corr", "speaker_sim", "mcd_db"):
        v = eval_result.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            flat[k] = float(v)
    for dom in ("singing_l1", "speech_l1"):
        sub = eval_result.get(dom)
        if isinstance(sub, Mapping):
            for band in ("0-4k", "4-12k", "12-24k"):
                v = sub.get(band)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    flat[f"{dom}_{band}"] = float(v)
    return flat


def verify_pretrain_quality_gates(
    eval_result: Optional[Mapping[str, Any]],
    gates: Mapping[str, tuple[str, float]] = PRETRAIN_QUALITY_GATES,
) -> dict[str, Any]:
    """Fail-closed HSVC-Base-48k promotion verifier blocking `/latest/` upload if any threshold fails."""
    flat = _flatten_pretrain_eval_metrics(eval_result)
    failures: list[str] = []
    details: dict[str, dict[str, Any]] = {}
    for name, (op, thresh) in gates.items():
        val = flat.get(name)
        if val is None or not math.isfinite(val):
            failures.append(f"{name}=MISSING/NaN (need {op} {thresh})")
            details[name] = {"value": None, "op": op, "threshold": float(thresh), "passed": False}
            continue
        ok = (val >= float(thresh)) if op == "ge" else (val <= float(thresh))
        details[name] = {"value": round(val, 6), "op": op, "threshold": float(thresh), "passed": ok}
        if not ok:
            failures.append(f"{name}={val:.4f} failed {op} {float(thresh):.4f}")
    if failures:
        raise RuntimeError(
            "HSVC-Base-48k quality promotion gate FAILED (refusing /latest/ publish): " + "; ".join(failures)
        )
    return {"passed": True, "gates": details, "metrics": flat}


def _parse_milestone_step(filename: str) -> Optional[int]:
    """Parse numbered milestone checkpoint filenames like 'HSVC-Base-48k_25k.pth' -> 25000 (zero regex)."""
    if not filename.endswith("k.pth"):
        return None
    stem = filename[: -len("k.pth")]
    sep = stem.rfind("_")
    if sep < 0:
        return None
    digits = stem[sep + 1 :]
    if not digits or not digits.isdigit():
        return None
    return int(digits) * 1000


def _resolve_sync_interval_sec() -> float:
    raw = (os.environ.get("MILESTONE_SYNC_SEC") or "").strip()
    if raw:
        val = float(raw)
        if val <= 0.0:
            raise ValueError(f"MILESTONE_SYNC_SEC must be positive, got {raw!r}")
        return max(1.0, val)
    return DEFAULT_MILESTONE_SYNC_SEC


def _flush_checkpoint_for_resume(
    bucket: Any,
    clean_prefix: str,
    stage_state: dict[str, Any],
    out_dir: Path,
    local_ckpt: Path,
) -> None:
    """Atomically persist stage.json and latest_ckpt.pt to GCS before exiting with code 75."""
    _save_stage_state(bucket, clean_prefix, stage_state)
    if local_ckpt.is_file() and local_ckpt.stat().st_size > 0:
        # Stage an immutable local snapshot via .part -> os.replace before uploading so partial writes cannot leak.
        snap = out_dir / "latest_ckpt.flush.pt"
        tmp = snap.with_suffix(".pt.part")
        shutil.copy2(local_ckpt, tmp)
        os.replace(tmp, snap)
        try:
            bucket.blob(f"{clean_prefix}/checkpoints/resume/latest_ckpt.pt").upload_from_filename(
                str(snap), timeout=600
            )
        finally:
            snap.unlink(missing_ok=True)


def _install_signal_handlers() -> threading.Event:
    """Install SIGTERM/SIGINT handlers so Cloud Run preemption triggers clean child flush + exit 75."""
    _STOP_REQUESTED.clear()

    def _on_signal(signum: int, _frame: Any) -> None:
        print(
            f"[pretrain] Received signal {signum}; terminating child & flushing latest checkpoint for exit {EXIT_CODE_RESUME}...",
            flush=True,
        )
        _STOP_REQUESTED.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError) as exc:
            print(f"[pretrain] Skipping signal handler registration for {sig}: {exc}", flush=True)
    return _STOP_REQUESTED


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_prefix(bucket: Any, prefix: str, dest: Path) -> int:
    prefix_slash = f"{prefix.strip('/')}/"
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    for blob in bucket.list_blobs(prefix=prefix_slash):
        if blob.name.endswith("/"):
            continue
        rel = blob.name[len(prefix_slash) :]
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not (target.is_file() and target.stat().st_size == blob.size):
            tmp = target.with_suffix(target.suffix + ".part")
            blob.download_to_filename(str(tmp))
            os.replace(tmp, target)
        count += 1
    return count


def _multiband_stft_l1(ref_wav: np.ndarray, gen_wav: np.ndarray, sr: int = 48000) -> dict[str, float]:
    """Compute exact 0-4k / 4-12k / 12-24k log-STFT L1, upper-band dB deltas, and 12-24k spectral flatness ratio."""
    n = min(len(ref_wav), len(gen_wav))
    if n < 2048:
        return {
            "0-4k": float("nan"),
            "4-12k": float("nan"),
            "12-24k": float("nan"),
            "db_delta_4-12k": float("nan"),
            "db_delta_12-24k": float("nan"),
            "hf_flat_ratio": float("nan"),
        }
    r = np.asarray(ref_wav[:n], dtype=np.float32)
    g = np.asarray(gen_wav[:n], dtype=np.float32)
    win = np.hanning(2048).astype(np.float32)
    rf = np.lib.stride_tricks.sliding_window_view(r, 2048)[::512] * win
    gf = np.lib.stride_tricks.sliding_window_view(g, 2048)[::512] * win
    r_mag = np.abs(np.fft.rfft(rf, axis=1)).astype(np.float32)
    g_mag = np.abs(np.fft.rfft(gf, axis=1)).astype(np.float32)
    rm = np.log(r_mag + 1e-5)
    gm = np.log(g_mag + 1e-5)
    freqs = np.fft.rfftfreq(2048, d=1.0 / float(sr))
    diff = np.abs(rm - gm)

    mid_mask = (freqs >= 4000.0) & (freqs < 12000.0)
    hf_mask = freqs >= 12000.0
    r_mid_rms = float(np.sqrt(np.mean(r_mag[:, mid_mask] ** 2) + 1e-12))
    g_mid_rms = float(np.sqrt(np.mean(g_mag[:, mid_mask] ** 2) + 1e-12))
    r_hf_rms = float(np.sqrt(np.mean(r_mag[:, hf_mask] ** 2) + 1e-12))
    g_hf_rms = float(np.sqrt(np.mean(g_mag[:, hf_mask] ** 2) + 1e-12))

    frame_rms = np.sqrt(np.mean(r_mag ** 2, axis=1) + 1e-12)
    active = frame_rms >= np.percentile(frame_rms, 25)
    r_hf_pow = np.maximum(r_mag[active][:, hf_mask] ** 2, 1e-12)
    g_hf_pow = np.maximum(g_mag[active][:, hf_mask] ** 2, 1e-12)
    r_flat = float(np.median(np.exp(np.mean(np.log(r_hf_pow), axis=1)) / np.mean(r_hf_pow, axis=1)))
    g_flat = float(np.median(np.exp(np.mean(np.log(g_hf_pow), axis=1)) / np.mean(g_hf_pow, axis=1)))

    return {
        "0-4k": round(float(diff[:, freqs < 4000.0].mean()), 4),
        "4-12k": round(float(diff[:, mid_mask].mean()), 4),
        "12-24k": round(float(diff[:, hf_mask].mean()), 4),
        "db_delta_4-12k": round(float(20.0 * np.log10((g_mid_rms + 1e-9) / (r_mid_rms + 1e-9))), 3),
        "db_delta_12-24k": round(float(20.0 * np.log10((g_hf_rms + 1e-9) / (r_hf_rms + 1e-9))), 3),
        "hf_flat_ratio": round(g_flat / max(r_flat, 1e-9), 3),
    }


def _eval_milestone_multiband(
    ckpt_path: Path,
    manifest_path: Path,
    feat_dir: Path,
    *,
    step: int,
    max_per_mode: int = 8,
    max_frames: int = 400,
) -> Optional[dict[str, Any]]:
    """Run CPU multi-band (0-4k / 4-12k / 12-24k) eval on held-out 48 kHz singing & speech clips (0 VRAM impact)."""
    try:
        from hsvc.vc.prepare import feat_path_for
        from hsvc.vc.pretrain import linear_upsample_content, load_content_50hz
        from refenc import load_hsvc_generator_safe

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        pool = list(manifest.get("unseen_eval") or [])
        if not pool:
            return None
        singing_clips = [x for x in pool if str(x.get("domain", "")).startswith("singing")][:max_per_mode]
        speech_clips = [x for x in pool if not str(x.get("domain", "")).startswith("singing")][:max_per_mode]
        if not singing_clips and not speech_clips:
            return None

        model, _spk_map = load_hsvc_generator_safe(ckpt_path, device="cpu")
        model = model.float().eval()
        hop_in = int(getattr(model.config, "hop_in", 480))

        def _eval_group(clips: list[dict[str, Any]]) -> tuple[dict[str, float], list[dict[str, float]]]:
            rows: list[dict[str, float]] = []
            quality_rows: list[dict[str, float]] = []
            with torch.no_grad():
                for item in clips:
                    if _STOP_REQUESTED.is_set():
                        break
                    wav_p = Path(str(item["path"]))
                    fp = Path(feat_path_for(str(feat_dir), str(item["id"])))
                    if not (wav_p.is_file() and fp.is_file()):
                        continue
                    with np.load(str(fp)) as d:
                        f0_key = "f0_100hz" if "f0_100hz" in d.files else "f0"
                        vuv_key = "vuv_conf" if "vuv_conf" in d.files else "vuv"
                        hf_key = "hf_energy_db" if "hf_energy_db" in d.files else "hf_db"
                        f0_all = d[f0_key].astype(np.float32)
                        total_frames = int(d["n_frames"]) if "n_frames" in d.files else len(f0_all)
                        c50 = load_content_50hz(d)
                        c100 = linear_upsample_content(c50, total_frames)
                        n_f = min(total_frames, len(f0_all), max_frames)
                        content = c100[:n_f]
                        f0 = f0_all[:n_f]
                        vuv = d[vuv_key].astype(np.float32)[:n_f]
                        e_db = d["energy_db"].astype(np.float32)[:n_f]
                        hf_db = d[hf_key].astype(np.float32)[:n_f]
                    wav, sr = read_audio(wav_p, frames=n_f * hop_in)
                    if wav.ndim > 1:
                        wav = wav.mean(axis=1)
                    sid = torch.tensor([int(item.get("sid", 0))], dtype=torch.long)
                    y = model(
                        torch.from_numpy(content).unsqueeze(0),
                        torch.from_numpy(f0).unsqueeze(0),
                        torch.from_numpy(vuv).unsqueeze(0),
                        torch.from_numpy(e_db).unsqueeze(0),
                        torch.from_numpy(hf_db).unsqueeze(0),
                        sid,
                    )
                    y_np = y.squeeze().cpu().numpy().astype(np.float32)
                    rows.append(_multiband_stft_l1(wav, y_np, sr=sr))
                    quality_rows.append(_compute_timbre_cepstral_metrics(wav, y_np, sr=sr, ref_f0=f0))
            if not rows:
                return {}, quality_rows
            return (
                {
                    band: round(float(np.nanmean([r[band] for r in rows])), 4)
                    for band in ("0-4k", "4-12k", "12-24k", "db_delta_4-12k", "db_delta_12-24k", "hf_flat_ratio")
                },
                quality_rows,
            )

        sing_l1, sing_q = _eval_group(singing_clips)
        speech_l1, speech_q = _eval_group(speech_clips)
        all_q = [*sing_q, *speech_q]
        res: dict[str, Any] = {
            "step": step,
            "checkpoint": ckpt_path.name,
            "singing_l1": sing_l1,
            "speech_l1": speech_l1,
        }
        if all_q:
            for qk in ("f0_corr", "speaker_sim", "mcd_db"):
                vals = [q[qk] for q in all_q if math.isfinite(q.get(qk, float("nan")))]
                if vals:
                    res[qk] = round(float(np.mean(vals)), 5)
        print(
            f"[pretrain-eval] step={step} singing_l1={res['singing_l1']} speech_l1={res['speech_l1']} "
            f"f0_corr={res.get('f0_corr')} speaker_sim={res.get('speaker_sim')} mcd_db={res.get('mcd_db')}",
            flush=True,
        )
        return res
    except Exception as exc:
        print(f"[pretrain-eval] Warning evaluating {ckpt_path.name}: {exc}", flush=True)
        return None


def _is_checkpoint_settled(
    path: Path,
    prev_obs: Optional[tuple[int, float]],
    *,
    now: Optional[float] = None,
    min_age_sec: float = 5.0,
) -> tuple[bool, Optional[tuple[int, float]]]:
    """Return (settled, current_obs) verifying size > 0, age >= min_age_sec, and stable (size, mtime) across checks."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return False, None
    if st.st_size <= 0:
        return False, None
    obs = (int(st.st_size), float(st.st_mtime))
    cur_now = time.time() if now is None else float(now)
    settled = (prev_obs == obs) and ((cur_now - st.st_mtime) >= min_age_sec)
    return settled, obs


def _load_stage_state(
    bucket: Any,
    clean_prefix: str,
    stage1_steps: int,
    stage2_steps: int,
) -> dict[str, Any]:
    """Load explicit persistent 3-stage state from GCS (`checkpoints/resume/stage.json`)."""
    default_state: dict[str, Any] = {
        "stage": 1,
        "stage1_steps": int(stage1_steps),
        "stage2_steps": int(stage2_steps),
        "stage1_done": False,
        "stage2_entered": False,
        "stage2_done": False,
        "stage3_done": False,
        "last_step": 0,
    }
    blob = bucket.blob(f"{clean_prefix}/checkpoints/resume/stage.json")
    if blob.exists():
        loaded = json.loads(blob.download_as_text(encoding="utf-8"))
        default_state.update(loaded)
        default_state["stage1_steps"] = int(stage1_steps)
        default_state["stage2_steps"] = int(stage2_steps)
    return default_state


def _save_stage_state(bucket: Any, clean_prefix: str, state: dict[str, Any]) -> None:
    """Persist explicit 3-stage state to GCS (`checkpoints/resume/stage.json`)."""
    blob = bucket.blob(f"{clean_prefix}/checkpoints/resume/stage.json")
    blob.upload_from_string(json.dumps(state, indent=2), content_type="application/json")


def _sync_milestones_to_gcs(
    bucket: Any,
    out_dir: Path,
    clean_prefix: str,
    manifest_path: Path,
    feat_dir: Path,
    stop_event: threading.Event,
    *,
    eval_every: int = 10000,
    min_settle_sec: float = 5.0,
) -> None:
    """Background daemon syncing settled milestones + latest_ckpt.pt to GCS and running 10k CPU multi-band evals.

    Safety guarantees:
      - Never reads/uploads/unlinks an in-flight `torch.save` file: requires `st_size > 0`,
        `(time.time() - st_mtime) >= min_settle_sec`, and identical `(st_size, st_mtime)` across two checks.
      - Never unlinks `latest_ckpt.pt` or base `<prefix>{,_fp16,_d}.pth`; only unlinks numbered `*_Nk.pth`
        snapshots (confirmed unused by `hsvc.vc.pretrain --resume`, which reads only `latest_ckpt.pt`)
        strictly AFTER GCS upload + optional 10k eval complete.
    """
    uploaded_obs: dict[str, tuple[int, float]] = {}
    pending_obs: dict[str, tuple[int, float]] = {}
    evaluated_steps: set[int] = set()
    ckpt_prefix = f"{clean_prefix}/checkpoints"
    eval_log_path = out_dir / "eval_history.jsonl"

    # Preserve historical 10k eval rows across Cloud Run auto-resume container handoffs
    if not eval_log_path.is_file():
        try:
            eval_blob = bucket.blob(f"{ckpt_prefix}/eval_history.jsonl")
            if eval_blob.exists():
                tmp_eval = eval_log_path.with_suffix(".jsonl.part")
                eval_blob.download_to_filename(str(tmp_eval))
                os.replace(tmp_eval, eval_log_path)
        except Exception as exc:
            print(f"[pretrain] Warning restoring eval_history.jsonl from GCS: {exc}", flush=True)
    if eval_log_path.is_file():
        try:
            for line in eval_log_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if isinstance(rec, dict) and "step" in rec:
                    evaluated_steps.add(int(rec["step"]))
        except Exception as exc:
            print(f"[pretrain] Warning parsing restored eval_history.jsonl: {exc}", flush=True)

    def _sync_once(*, final_flush: bool = False) -> None:
        if not out_dir.is_dir():
            return
        now = time.time()
        for path in sorted(out_dir.glob("*.pt")) + sorted(out_dir.glob("*.pth")):
            if _STOP_REQUESTED.is_set() and not final_flush:
                return
            if path.name.endswith(".part"):
                continue
            prev = pending_obs.get(path.name)
            settled, cur_obs = _is_checkpoint_settled(
                path,
                prev,
                now=now,
                min_age_sec=(0.0 if final_flush else min_settle_sec),
            )
            if cur_obs is None:
                pending_obs.pop(path.name, None)
                continue
            pending_obs[path.name] = cur_obs
            if uploaded_obs.get(path.name) == cur_obs:
                continue
            if not final_flush and not settled:
                continue
            if path.name == "latest_ckpt.pt":
                blob_name = f"{ckpt_prefix}/resume/latest_ckpt.pt"
            else:
                blob_name = f"{ckpt_prefix}/milestones/{path.name}"
            try:
                bucket.blob(blob_name).upload_from_filename(str(path), timeout=600)
                uploaded_obs[path.name] = cur_obs
                print(f"[pretrain-sync] Synced {path.name} ({cur_obs[0]:,}B) -> gs://{bucket.name}/{blob_name}", flush=True)
            except Exception as exc:
                print(f"[pretrain-sync] Warning uploading {path.name}: {exc}", flush=True)
                continue

            # Run held-out multi-band eval every 10k steps on CPU, then prune ONLY numbered `*_Nk.pth` snapshots
            step_num = _parse_milestone_step(path.name)
            if step_num is not None:
                if eval_every > 0 and step_num > 0 and step_num % eval_every == 0 and step_num not in evaluated_steps:
                    ev = _eval_milestone_multiband(path, manifest_path, feat_dir, step=step_num)
                    evaluated_steps.add(step_num)
                    if ev is not None:
                        with eval_log_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(ev) + "\n")
                        try:
                            bucket.blob(f"{ckpt_prefix}/eval_history.jsonl").upload_from_filename(str(eval_log_path), timeout=120)
                        except Exception as upload_exc:
                            print(f"[pretrain] Warning uploading eval_history.jsonl: {upload_exc}", flush=True)
                # Re-verify file was not modified during upload/eval before pruning numbered snapshot
                try:
                    st_after = path.stat()
                    if (int(st_after.st_size), float(st_after.st_mtime)) == cur_obs:
                        path.unlink(missing_ok=True)
                except OSError as prune_exc:
                    print(f"[pretrain] Warning pruning milestone snapshot {path.name}: {prune_exc}", flush=True)

    sync_interval = _resolve_sync_interval_sec()
    while not stop_event.wait(sync_interval):
        if _STOP_REQUESTED.is_set():
            break
        _sync_once(final_flush=False)
    _sync_once(final_flush=True)


def _publish_checkpoint_bundle(
    bucket: Any,
    out_dir: Path,
    gcs_subdir: str,
    export_prefix: str,
    *,
    stage_label: str,
    eval_metrics: Optional[Mapping[str, Any]] = None,
    enforce_quality_gates: bool = False,
) -> Path:
    gate_report: Optional[dict[str, Any]] = None
    if enforce_quality_gates:
        gate_report = verify_pretrain_quality_gates(eval_metrics)
    files = [
        f"{export_prefix}.pth",
        f"{export_prefix}_fp16.pth",
        f"{export_prefix}_d.pth",
    ]
    hashes: dict[str, dict[str, object]] = {}
    for fname in files:
        fpath = out_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Expected exported file missing: {fpath}")
        digest = _sha256_file(fpath)
        bucket.blob(f"{gcs_subdir}/{fname}").upload_from_filename(str(fpath), timeout=600)
        hashes[fname] = {"sha256": digest, "bytes": fpath.stat().st_size}
        print(f"[pretrain] Published ({stage_label}) gs://{bucket.name}/{gcs_subdir}/{fname} sha256={digest}", flush=True)

    sha_doc: dict[str, Any] = {
        "commercial_clean": True,
        "full_bandwidth_48k": True,
        "stage": stage_label,
        "files": hashes,
    }
    if eval_metrics:
        sha_doc["eval_metrics"] = _flatten_pretrain_eval_metrics(eval_metrics)
    if gate_report is not None:
        sha_doc["quality_gates"] = gate_report
    sha_path = out_dir / f"sha256_{stage_label}.json"
    sha_path.write_text(json.dumps(sha_doc, indent=2), encoding="utf-8")
    bucket.blob(f"{gcs_subdir}/sha256.json").upload_from_filename(str(sha_path), timeout=120)
    return out_dir / f"{export_prefix}.pth"


def _read_ckpt_step(ckpt_path: Path) -> int:
    if not ckpt_path.is_file():
        return 0
    try:
        from hsvc.vc.model import HSVCConfig

        safe_types = [HSVCConfig]
    except Exception:
        safe_types = []
    safe_ctx = getattr(torch.serialization, "safe_globals", None)
    if callable(safe_ctx) and safe_types:
        with safe_ctx(safe_types):
            ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    else:
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    return int(ck.get("step", 0))


def _build_stage2_config(
    out_dir: Path,
    *,
    base_config: str = "48000_v4_spec",
    stft_mag_weight: float = 9.0,
    stft_sc_weight: float = 4.5,
    mel_weight: float = 34.0,
    ema_decay: float = 0.9995,
) -> Path:
    """Emit architecture-identical Stage-2 studio mastering config extending bundled 48000_v4_spec.json."""
    from hsvc.vc.pretrain import get_config_path

    cfg = json.loads(Path(get_config_path(base_config)).read_text(encoding="utf-8"))
    tcfg = cfg.setdefault("train", {})
    tcfg["stft_mag_weight"] = float(stft_mag_weight)
    tcfg["stft_sc_weight"] = float(stft_sc_weight)
    tcfg["mel_weight"] = float(mel_weight)
    tcfg["ema_decay"] = float(ema_decay)

    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "stage2_48000_v4_spec.json"
    tmp = dest.with_suffix(".json.part")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, dest)
    return dest


def _run_hsvc_stage(
    *,
    stage_name: str,
    manifest_path: Path,
    feat_dir: Path,
    out_dir: Path,
    export_prefix: str,
    target_steps: int,
    batch_size: int,
    num_workers: int,
    lr_g: float,
    lr_d: float,
    warmup_steps: int,
    adv_warmup: int,
    swap_start: int,
    singing_ratio: float,
    save_every: int,
    resume: bool,
    reset_scheduler: bool,
    run_start_mono: float,
    max_wall_sec: int,
    config_arg: str = "48000_v4_spec",
    swap_disc_weight: float = 0.30,
) -> bool:
    """Run one HSVC pretrain stage. Returns True if completed, False if cleanly handed off on slice budget."""
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "hsvc.vc.pretrain",
        "--manifest",
        str(manifest_path),
        "--feat-dir",
        str(feat_dir),
        "--out-dir",
        str(out_dir),
        "--export-prefix",
        export_prefix,
        "--config",
        str(config_arg),
        "--steps",
        str(target_steps),
        "--batch-size",
        str(batch_size),
        "--num-workers",
        str(num_workers),
        "--lr-g",
        f"{lr_g:.6g}",
        "--lr-d",
        f"{lr_d:.6g}",
        "--warmup-steps",
        str(warmup_steps),
        "--adv-warmup",
        str(adv_warmup),
        "--swap-start",
        str(swap_start),
        "--swap-every",
        "2",
        "--swap-disc-weight",
        f"{float(swap_disc_weight):.4g}",
        "--content-anchor-weight",
        "12.0",
        "--content-anchor-hinge",
        "0.88",
        "--highpass-hz",
        "45.0",
        "--sub-f0-weight",
        "1.5",
        "--sampling-alpha",
        "0.5",
        "--singing-ratio",
        f"{singing_ratio:.4g}",
        "--save-every",
        str(save_every),
        "--log-every",
        "100",
    ]
    if resume:
        cmd.append("--resume")
    if reset_scheduler:
        cmd.append("--reset-scheduler")

    print(f"[pretrain] Launching {stage_name}:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd)
    while proc.poll() is None:
        wall_hit = max_wall_sec > 0 and (time.monotonic() - run_start_mono) >= max_wall_sec
        if _STOP_REQUESTED.is_set() or wall_hit:
            reason = "SIGTERM/SIGINT preemption" if _STOP_REQUESTED.is_set() else f"{max_wall_sec}s graceful slice budget"
            print(
                f"[pretrain] Reached {reason} during {stage_name}; "
                "flushing latest checkpoint for Cloud Run auto-resume retry...",
                flush=True,
            )
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=30)
            return False
        _STOP_REQUESTED.wait(timeout=1.0)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-stage 500-600h 48 kHz commercial-clean HSVC-Base-48k pretrain.")
    parser.add_argument("--bucket", type=str, default=os.environ.get("ACESTEP_GCS_BUCKET", DEFAULT_BUCKET))
    parser.add_argument("--clean-prefix", type=str, default=os.environ.get("HSVC_CLEAN_PREFIX", DEFAULT_CLEAN_PREFIX))
    parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get("PRETRAIN_WORK_DIR", "/data/hsvc-clean")))
    parser.add_argument("--gcs-mount", type=Path, default=Path(os.environ.get("GCS_MOUNT_DIR", "/mnt/gcs")))
    parser.add_argument("--prepare-only", action="store_true", help="Assemble/prepare corpus into GCS and exit without training.")
    parser.add_argument("--sources", type=str, default="", help="Optional comma-separated source subset for --prepare-only.")
    parser.add_argument("--steps", "--stage1-steps", dest="stage1_steps", type=int, default=int(os.environ.get("PRETRAIN_STEPS", "300000")))
    parser.add_argument("--stage2-steps", type=int, default=int(os.environ.get("PRETRAIN_STAGE2_STEPS", "40000")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("PRETRAIN_BATCH_SIZE", "48")))
    parser.add_argument("--num-workers", type=int, default=int(os.environ.get("PRETRAIN_NUM_WORKERS", "12")))
    parser.add_argument("--lr-g", type=float, default=float(os.environ.get("PRETRAIN_LR_G", "2.5e-4")))
    parser.add_argument("--lr-d", type=float, default=float(os.environ.get("PRETRAIN_LR_D", "1.5e-4")))
    parser.add_argument("--swap-disc-weight", type=float, default=float(os.environ.get("PRETRAIN_SWAP_DISC_WEIGHT", "0.30")))
    parser.add_argument("--stage2-lr-g", type=float, default=float(os.environ.get("PRETRAIN_STAGE2_LR_G", "4.5e-5")))
    parser.add_argument("--stage2-lr-d", type=float, default=float(os.environ.get("PRETRAIN_STAGE2_LR_D", "1.2e-5")))
    parser.add_argument("--stage2-swap-disc-weight", type=float, default=float(os.environ.get("PRETRAIN_STAGE2_SWAP_DISC_WEIGHT", "0.0")))
    parser.add_argument("--stage2-stft-mag-weight", type=float, default=float(os.environ.get("PRETRAIN_STAGE2_STFT_MAG_WEIGHT", "9.0")))
    parser.add_argument("--stage2-stft-sc-weight", type=float, default=float(os.environ.get("PRETRAIN_STAGE2_STFT_SC_WEIGHT", "4.5")))
    parser.add_argument("--stage2-mel-weight", type=float, default=float(os.environ.get("PRETRAIN_STAGE2_MEL_WEIGHT", "34.0")))
    parser.add_argument("--stage2-ema-decay", type=float, default=float(os.environ.get("PRETRAIN_STAGE2_EMA_DECAY", "0.9995")))
    parser.add_argument("--warmup-steps", type=int, default=int(os.environ.get("PRETRAIN_WARMUP_STEPS", "2000")))
    parser.add_argument("--adv-warmup", type=int, default=int(os.environ.get("PRETRAIN_ADV_WARMUP", "4000")))
    parser.add_argument("--swap-start", type=int, default=int(os.environ.get("PRETRAIN_SWAP_START", "12000")))
    parser.add_argument("--singing-ratio", type=float, default=float(os.environ.get("PRETRAIN_SINGING_RATIO", "0.32")))
    parser.add_argument("--stage2-singing-ratio", type=float, default=float(os.environ.get("PRETRAIN_STAGE2_SINGING_RATIO", "0.75")))
    parser.add_argument("--save-every", type=int, default=int(os.environ.get("PRETRAIN_SAVE_EVERY", "5000")))
    parser.add_argument("--eval-every", type=int, default=int(os.environ.get("PRETRAIN_EVAL_EVERY", "10000")))
    parser.add_argument("--refenc-steps", type=int, default=int(os.environ.get("REFENC_STEPS", "40000")))
    parser.add_argument("--max-wall-sec", type=int, default=int(os.environ.get("PRETRAIN_MAX_WALL_SEC", "41400")))
    parser.add_argument("--export-prefix", type=str, default="HSVC-Base-48k")
    args = parser.parse_args()
    _install_signal_handlers()
    run_start_mono = time.monotonic()

    from google.cloud import storage

    client = storage.Client()
    bucket = client.bucket(args.bucket)
    work_dir = args.work_dir
    voice_cache_dir = work_dir / "voice" / "hsvc-cache"
    out_dir = work_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[pretrain] Staging MIT SwiftF0 + ContentVec from gs://{args.bucket}/{DEFAULT_VOICE_PREFIX}/hsvc-cache/", flush=True)
    _download_prefix(bucket, f"{DEFAULT_VOICE_PREFIX}/hsvc-cache", voice_cache_dir)

    # Mirror ContentVec into HSVC_CACHE_DIR so hsvc.vc.pretrain never downloads from HuggingFace
    hsvc_cache_root = Path(os.environ.get("HSVC_CACHE_DIR", "/tmp/hsvc-cache"))
    cv_dst = hsvc_cache_root / "embedders" / "contentvec"
    cv_src = voice_cache_dir / "embedders" / "contentvec"
    if cv_src.is_dir() and not (cv_dst / "pytorch_model.bin").is_file():
        cv_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(cv_src, cv_dst, dirs_exist_ok=True)

    # Resolve persistent GCS FUSE prepared store (`/mnt/gcs/prepared`) vs local fallback
    if args.gcs_mount.is_dir():
        prepared_root = args.gcs_mount / "prepared"
        print(f"[pretrain] Using unlimited-scale GCS FUSE prepared store: {prepared_root}", flush=True)
    else:
        prepared_root = work_dir / "prepared"
        print(f"[pretrain] Warning: GCS mount {args.gcs_mount} not present; falling back to local {prepared_root}", flush=True)

    manifest_path = prepared_root / "manifest.json"
    feat_dir = prepared_root / "features"
    only_sources = {s.strip() for s in args.sources.split(",") if s.strip()} if args.sources.strip() else None

    if args.prepare_only or not manifest_path.is_file():
        print("[pretrain] Assembling/updating 100% lossless >=44.1/48 kHz commercial-clean corpus in GCS...", flush=True)
        res = build_and_prepare_clean_corpus(
            work_dir=work_dir,
            gcs_dest=f"gs://{args.bucket}/{args.clean_prefix}",
            voice_cache_dir=voice_cache_dir,
            device="cuda",
            runtime_prepared_root=prepared_root,
            only_sources=only_sources,
        )
        manifest_path = Path(res["manifest_path"])
        feat_dir = Path(res["feat_dir"])
        if args.prepare_only:
            print(f"[pretrain] --prepare-only complete: {res['num_train_slices']:,} train slices, {res['num_speakers']} speakers.", flush=True)
            return
    else:
        print(f"[pretrain] Zero-copy reusing GCS-mounted manifest: {manifest_path}", flush=True)

    # Auto-resume from GCS using explicit persisted `stage.json` + `latest_ckpt.pt`
    stage_state = _load_stage_state(bucket, args.clean_prefix, args.stage1_steps, args.stage2_steps)
    resume_blob = bucket.blob(f"{args.clean_prefix}/checkpoints/resume/latest_ckpt.pt")
    local_ckpt = out_dir / "latest_ckpt.pt"
    if not local_ckpt.is_file() and resume_blob.exists():
        print("[pretrain] Downloading resume checkpoint from GCS...", flush=True)
        tmp_ckpt = local_ckpt.with_suffix(".pt.part")
        resume_blob.download_to_filename(str(tmp_ckpt))
        os.replace(tmp_ckpt, local_ckpt)
    cur_step = _read_ckpt_step(local_ckpt)
    # Reconcile stage_state if checkpoint already passed stage1_steps before stage.json write
    if cur_step >= args.stage1_steps and not stage_state["stage1_done"]:
        stage_state["stage1_done"] = True
        stage_state["stage"] = 2
    if cur_step > args.stage1_steps and not stage_state["stage2_entered"]:
        stage_state["stage2_entered"] = True
    stage_state["last_step"] = max(int(stage_state.get("last_step", 0)), cur_step)
    _save_stage_state(bucket, args.clean_prefix, stage_state)
    print(
        f"[pretrain] Stage state: {stage_state} | cur_step={cur_step} "
        f"(Stage 1 -> {args.stage1_steps}, Stage 2 -> {args.stage1_steps + args.stage2_steps})",
        flush=True,
    )

    stop_sync = threading.Event()
    sync_thread = threading.Thread(
        target=_sync_milestones_to_gcs,
        args=(bucket, out_dir, args.clean_prefix, manifest_path, feat_dir, stop_sync),
        kwargs={"eval_every": args.eval_every},
        daemon=True,
    )
    sync_thread.start()

    handed_off = False
    try:
        # Stage 1: Broad 500-600h multilingual speech + expressive singing
        if not stage_state["stage1_done"]:
            ok = _run_hsvc_stage(
                stage_name=f"Stage 1 (0->{args.stage1_steps}, singing={args.singing_ratio:.2f})",
                manifest_path=manifest_path,
                feat_dir=feat_dir,
                out_dir=out_dir,
                export_prefix=args.export_prefix,
                target_steps=args.stage1_steps,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                lr_g=args.lr_g,
                lr_d=args.lr_d,
                warmup_steps=args.warmup_steps,
                adv_warmup=args.adv_warmup,
                swap_start=args.swap_start,
                singing_ratio=args.singing_ratio,
                save_every=args.save_every,
                resume=(cur_step > 0),
                reset_scheduler=False,
                run_start_mono=run_start_mono,
                max_wall_sec=args.max_wall_sec,
                config_arg="48000_v4_spec",
                swap_disc_weight=args.swap_disc_weight,
            )
            cur_step = _read_ckpt_step(local_ckpt)
            stage_state["last_step"] = max(int(stage_state.get("last_step", 0)), cur_step)
            if not ok:
                _save_stage_state(bucket, args.clean_prefix, stage_state)
                handed_off = True
            else:
                stage_state["stage1_done"] = True
                stage_state["stage"] = 2 if args.stage2_steps > 0 else 3
                _save_stage_state(bucket, args.clean_prefix, stage_state)
                _publish_checkpoint_bundle(
                    bucket,
                    out_dir,
                    f"{args.clean_prefix}/checkpoints/stage1",
                    args.export_prefix,
                    stage_label="stage1",
                )

        # Stage 2: Dedicated low-LR expressive singing & low-F0 chest-voice polish
        total_steps = args.stage1_steps + max(0, args.stage2_steps)
        if _STOP_REQUESTED.is_set():
            handed_off = True
        if not handed_off and args.stage2_steps > 0 and stage_state["stage1_done"] and not stage_state["stage2_done"]:
            reset_sched = (not stage_state["stage2_entered"]) and (cur_step <= args.stage1_steps)
            stage2_cfg_path = _build_stage2_config(
                out_dir,
                stft_mag_weight=args.stage2_stft_mag_weight,
                stft_sc_weight=args.stage2_stft_sc_weight,
                mel_weight=args.stage2_mel_weight,
                ema_decay=args.stage2_ema_decay,
            )
            ok = _run_hsvc_stage(
                stage_name=(
                    f"Stage 2 Polish ({args.stage1_steps}->{total_steps}, "
                    f"lr_g={args.stage2_lr_g:.1e}, lr_d={args.stage2_lr_d:.1e}, "
                    f"swap_d={args.stage2_swap_disc_weight:.2g}, singing={args.stage2_singing_ratio:.2f}, "
                    f"reset_sched={reset_sched})"
                ),
                manifest_path=manifest_path,
                feat_dir=feat_dir,
                out_dir=out_dir,
                export_prefix=args.export_prefix,
                target_steps=total_steps,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                lr_g=args.stage2_lr_g,
                lr_d=args.stage2_lr_d,
                warmup_steps=1000,
                adv_warmup=0,
                swap_start=0,
                singing_ratio=args.stage2_singing_ratio,
                save_every=args.save_every,
                resume=True,
                reset_scheduler=reset_sched,
                run_start_mono=run_start_mono,
                max_wall_sec=args.max_wall_sec,
                config_arg=str(stage2_cfg_path),
                swap_disc_weight=args.stage2_swap_disc_weight,
            )
            cur_step = _read_ckpt_step(local_ckpt)
            stage_state["last_step"] = max(int(stage_state.get("last_step", 0)), cur_step)
            if cur_step > args.stage1_steps:
                stage_state["stage2_entered"] = True
            if not ok:
                _save_stage_state(bucket, args.clean_prefix, stage_state)
                handed_off = True
            else:
                stage_state["stage2_done"] = True
                stage_state["stage2_entered"] = True
                stage_state["stage"] = 3
                _save_stage_state(bucket, args.clean_prefix, stage_state)
    finally:
        stop_sync.set()
        sync_thread.join(timeout=300)

    if handed_off or _STOP_REQUESTED.is_set():
        _flush_checkpoint_for_resume(bucket, args.clean_prefix, stage_state, out_dir, local_ckpt)
        print(
            f"[pretrain] Latest checkpoint & stage.json flushed to GCS. "
            f"Exiting with code {EXIT_CODE_RESUME} to trigger Cloud Run auto-resume retry.",
            flush=True,
        )
        sys.exit(EXIT_CODE_RESUME)

    final_base_pth = out_dir / f"{args.export_prefix}.pth"
    if not final_base_pth.is_file():
        latest_blob = bucket.blob(f"{args.clean_prefix}/checkpoints/latest/{args.export_prefix}.pth")
        if latest_blob.exists():
            tmp_base = final_base_pth.with_suffix(".pth.part")
            latest_blob.download_to_filename(str(tmp_base))
            os.replace(tmp_base, final_base_pth)
    else:
        final_eval = _eval_milestone_multiband(
            final_base_pth,
            manifest_path,
            feat_dir,
            step=max(cur_step, args.stage1_steps + max(0, args.stage2_steps)),
        )
        if final_eval is not None:
            eval_log_path = out_dir / "eval_history.jsonl"
            with eval_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(final_eval) + "\n")
            bucket.blob(f"{args.clean_prefix}/checkpoints/eval_history.jsonl").upload_from_filename(
                str(eval_log_path), timeout=120
            )
        final_base_pth = _publish_checkpoint_bundle(
            bucket,
            out_dir,
            f"{args.clean_prefix}/checkpoints/latest",
            args.export_prefix,
            stage_label="stage2_final",
            eval_metrics=final_eval,
            enforce_quality_gates=True,
        )

    # Stage 3: Chained speaker-balanced 2-phase HSVCReferenceEncoder (ref_enc.pth) on final polished base
    if not stage_state["stage3_done"]:
        ref_out_dir = work_dir / "ref_enc"
        ref_out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[pretrain] Starting Stage 3 HSVCReferenceEncoder training ({args.refenc_steps} steps)...", flush=True)
        ref_pth = train_reference_encoder(
            base_checkpoint=final_base_pth,
            manifest_path=manifest_path,
            feat_dir=feat_dir,
            out_dir=ref_out_dir,
            steps=args.refenc_steps,
            batch_size=32,
            device="cuda",
            gcs_ckpt_blob=bucket.blob(f"{args.clean_prefix}/checkpoints/resume/ref_enc_ckpt.pt"),
            run_start_mono=run_start_mono,
            max_wall_sec=args.max_wall_sec,
            stop_event=_STOP_REQUESTED,
            enforce_quality_gates=True,
        )
        ref_ckpt_local = ref_out_dir / "ref_enc_ckpt.pt"
        if ref_ckpt_local.is_file():
            stage_state["refenc_step"] = _read_ckpt_step(ref_ckpt_local)
        if ref_pth is None or _STOP_REQUESTED.is_set():
            _save_stage_state(bucket, args.clean_prefix, stage_state)
            print(
                f"[pretrain] Stage 3 ref_enc checkpoint flushed to GCS. "
                f"Exiting with code {EXIT_CODE_RESUME} for Cloud Run auto-resume retry.",
                flush=True,
            )
            sys.exit(EXIT_CODE_RESUME)
        ref_eval_path = ref_out_dir / "ref_enc_eval.json"
        ref_eval_metrics = json.loads(ref_eval_path.read_text(encoding="utf-8")) if ref_eval_path.is_file() else {}
        from refenc import verify_refenc_quality_gates

        ref_gate_report = verify_refenc_quality_gates(ref_eval_metrics)
        ref_sha = _sha256_file(ref_pth)
        ref_fp16_pth = ref_out_dir / "ref_enc_fp16.pth"
        ref_latest = f"{args.clean_prefix}/ref_enc/latest"
        bucket.blob(f"{ref_latest}/ref_enc.pth").upload_from_filename(str(ref_pth), timeout=300)
        sha_payload: dict[str, Any] = {
            "commercial_clean": True,
            "full_bandwidth_48k": True,
            "lossless_only": True,
            "base_sha256": _sha256_file(final_base_pth),
            "ref_enc.pth": {"sha256": ref_sha, "bytes": ref_pth.stat().st_size},
            "eval_metrics": ref_eval_metrics,
            "quality_gates": ref_gate_report,
        }
        if ref_fp16_pth.is_file():
            bucket.blob(f"{ref_latest}/ref_enc_fp16.pth").upload_from_filename(str(ref_fp16_pth), timeout=300)
            sha_payload["ref_enc_fp16.pth"] = {"sha256": _sha256_file(ref_fp16_pth), "bytes": ref_fp16_pth.stat().st_size}
        sha_json = ref_out_dir / "sha256.json"
        sha_json.write_text(json.dumps(sha_payload, indent=2), encoding="utf-8")
        bucket.blob(f"{ref_latest}/sha256.json").upload_from_filename(str(sha_json), timeout=120)
        stage_state["refenc_step"] = int(args.refenc_steps)
        stage_state["stage3_done"] = True
        _save_stage_state(bucket, args.clean_prefix, stage_state)
    print(f"[pretrain] ALL 3 STAGES DONE! Clean full-band HSVC-Base-48k + ref_enc.pth published to gs://{args.bucket}/{args.clean_prefix}/", flush=True)


if __name__ == "__main__":
    main()
