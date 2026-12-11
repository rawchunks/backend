"""Cloud Run GPU Job entrypoint (`voice-train`) for per-user HSVC v4.1 voice training.

Receives job overrides via environment variables, downloads verified vocal clips from
backend API using ephemeral per-job HMAC token (zero R2/CF credentials in container),
stages base weights strictly from private GCS (`HSVC_BASE_GCS`, zero HuggingFace calls),
trains HSVC v4.1 (`48000_v4_spec`, MIT SwiftF0), exports FP16 `model.pth` + FAISS `model.index`,
streams throttled non-blocking epoch progress callbacks, and uploads artifacts in parallel
directly to R2 via pre-signed PUT URLs.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Optional
import urllib.parse

import httpx
import numpy as np
import torch

from audio import read_audio, resample_audio, write_wav_float32_mono

DEFAULT_VOICE_GCS = "gs://rawchunks-acestep-us-central1/voice/"
DEFAULT_HSVC_BASE_GCS = "gs://rawchunks-acestep-us-central1/hsvc-clean/checkpoints/latest/"
MODEL_TAG = "hsvc-48k"
CONFIG_NAME = "48000_v4_spec"
DEFAULT_BATCH_SIZE = 6
DEFAULT_TARGET_EPOCHS = 50
DEFAULT_MIN_STEPS = 150
GCS_DOWNLOAD_WORKERS = 8
UPLOAD_WORKERS = 3
PROGRESS_MIN_INTERVAL_SEC = 2.0
ACTIVE_FRAME_SEC = 0.1
ACTIVE_FRAME_DBFS = -45.0
MIN_ACTIVE_VOCAL_SEC = 1.5
MIN_PEAK_VOCAL_DBFS = -40.0
USER_SILENT_VOCAL_ERROR = (
    "No audible vocals detected in the provided audio clip. "
    "Please upload or select a clip with clear singing or speech."
)


class SilentAudioError(ValueError):
    """Raised when decoded/denoised training clips lack sufficient audible vocal signal."""


def analyze_wave_activity(wav: np.ndarray, sample_rate: int = 48000) -> dict[str, float]:
    """Compute vectorized 100 ms frame vocal activity against a -45 dBFS gate."""
    mono = np.ascontiguousarray(wav, dtype=np.float32).reshape(-1)
    if mono.size == 0 or sample_rate <= 0:
        return {"duration_sec": 0.0, "active_sec": 0.0, "peak_dbfs": -120.0, "rms_dbfs": -120.0}
    duration_sec = float(mono.size) / float(sample_rate)
    peak = float(np.max(np.abs(mono)))
    peak_dbfs = 20.0 * math.log10(peak) if peak > 1e-6 else -120.0
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    rms_dbfs = 20.0 * math.log10(rms) if rms > 1e-6 else -120.0

    frame_len = max(1, int(round(ACTIVE_FRAME_SEC * float(sample_rate))))
    gate_rms = 10.0 ** (ACTIVE_FRAME_DBFS / 20.0)
    n_full = mono.size // frame_len
    active_sec = 0.0
    if n_full > 0:
        frames = mono[: n_full * frame_len].reshape(n_full, frame_len).astype(np.float64, copy=False)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        active_sec += float(np.sum(frame_rms >= gate_rms)) * (frame_len / float(sample_rate))
    rem = mono.size - (n_full * frame_len)
    if rem > 0:
        tail = mono[n_full * frame_len :].astype(np.float64, copy=False)
        tail_rms = float(np.sqrt(np.mean(tail * tail)))
        if tail_rms >= gate_rms:
            active_sec += float(rem) / float(sample_rate)

    return {
        "duration_sec": round(duration_sec, 3),
        "active_sec": round(active_sec, 3),
        "peak_dbfs": round(peak_dbfs, 2),
        "rms_dbfs": round(rms_dbfs, 2),
    }


def format_user_error(exc: BaseException) -> str:
    """Map internal silence/slicing exceptions to user-safe copy (full traceback stays on stderr)."""
    if isinstance(exc, SilentAudioError):
        return USER_SILENT_VOCAL_ERROR
    raw = str(exc).strip()
    if "no valid audio slices produced" in raw.lower():
        return USER_SILENT_VOCAL_ERROR
    return f"{type(exc).__name__}: {raw}" if raw else type(exc).__name__


def _same_origin(url_a: str, url_b: str) -> bool:
    """Return True iff both URLs have identical `(scheme, hostname, effective_port)` (prevents prefix auth leak)."""
    a = urllib.parse.urlsplit(str(url_a or "").strip())
    b = urllib.parse.urlsplit(str(url_b or "").strip())
    scheme_a = a.scheme.lower()
    scheme_b = b.scheme.lower()
    host_a = (a.hostname or "").lower()
    host_b = (b.hostname or "").lower()
    if not scheme_a or not scheme_b or not host_a or not host_b:
        return False
    if scheme_a != scheme_b or host_a != host_b:
        return False
    default_ports = {"http": 80, "https": 443}
    port_a = a.port if a.port is not None else default_ports.get(scheme_a)
    port_b = b.port if b.port is not None else default_ports.get(scheme_b)
    return port_a == port_b


def _parse_epoch_step_line(line: str) -> Optional[tuple[int, int]]:
    """Parse structured `epoch=<int> | step=<int>` log lines cleanly via `.split()`/`.partition()` (zero regex)."""
    ep: Optional[int] = None
    st: Optional[int] = None
    for part in line.split("|"):
        seg = part.strip()
        if "=" in seg:
            lhs, _, rhs = seg.partition("=")
            key_s = lhs.strip().lower()
            val_tok = rhs.strip().split()[0].rstrip(",;:") if rhs.strip() else ""
            if key_s == "epoch" and val_tok.isdigit():
                ep = int(val_tok)
                continue
            if key_s == "step" and val_tok.isdigit():
                st = int(val_tok)
                continue
        for tok in seg.split():
            key, eq, raw_val = tok.partition("=")
            if not eq:
                continue
            k_low = key.strip().lower()
            clean = raw_val.strip().rstrip(",;:")
            if k_low == "epoch" and clean.isdigit():
                ep = int(clean)
            elif k_low == "step" and clean.isdigit():
                st = int(clean)
    if ep is not None and st is not None:
        return ep, st
    return None


def _parse_gcs_uri(uri: str) -> tuple[str, str]:
    raw = uri.strip()
    if not raw.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {uri!r}")
    rest = raw[5:]
    bucket, _, prefix = rest.partition("/")
    if not bucket:
        raise ValueError(f"Invalid GCS URI: {uri!r}")
    return bucket, prefix.strip("/")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_gcs_prefix(
    gcs_uri: str,
    dest_dir: Path,
    *,
    max_workers: int = GCS_DOWNLOAD_WORKERS,
) -> list[Path]:
    from google.cloud import storage

    bucket_name, prefix = _parse_gcs_uri(gcs_uri)
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    prefix_slash = f"{prefix}/" if prefix and not prefix.endswith("/") else prefix
    dest_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    pending: list[tuple[Any, Path]] = []
    for blob in bucket.list_blobs(prefix=prefix_slash):
        if blob.name.endswith("/"):
            continue
        rel = blob.name[len(prefix_slash) :] if prefix_slash and blob.name.startswith(prefix_slash) else blob.name
        target = dest_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not (target.is_file() and target.stat().st_size == blob.size):
            pending.append((blob, target))
        downloaded.append(target)

    if pending:
        def _download_one(blob: Any, target: Path) -> Path:
            tmp = target.with_suffix(target.suffix + f".{os.getpid()}.{threading.get_ident()}.part")
            try:
                blob.download_to_filename(str(tmp))
                os.replace(tmp, target)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            return target

        workers = min(max(1, int(max_workers)), len(pending))
        if workers == 1:
            _download_one(*pending[0])
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_download_one, b, t) for b, t in pending]
                for fut in as_completed(futs):
                    fut.result()
    return downloaded


class CallbackClient:
    """HMAC-authenticated HTTP callback client talking exclusively to backend API."""

    def __init__(self, base_url: str, token: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {token}", "User-Agent": "rawchunks-voice-train"}
        self.client = httpx.Client(timeout=httpx.Timeout(connect=15.0, read=120.0, write=120.0, pool=30.0))

    def close(self) -> None:
        self.client.close()

    def download_clip(self, clip_spec: dict[str, Any], dest: Path) -> Path:
        if "url" in clip_spec and clip_spec["url"]:
            url = str(clip_spec["url"])
            hdrs = self.headers if _same_origin(url, self.base_url) else {"User-Agent": "rawchunks-voice-train"}
        else:
            idx = int(clip_spec["idx"])
            url = f"{self.base_url}/clip/{idx}"
            hdrs = self.headers
        with self.client.stream("GET", url, headers=hdrs, follow_redirects=True) as resp:
            resp.raise_for_status()
            with dest.open("wb") as out:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        out.write(chunk)
        if dest.stat().st_size == 0:
            raise ValueError(f"Downloaded empty clip from {url}")
        return dest

    def post_progress(
        self,
        *,
        stage: str,
        progress: float,
        epoch: int = 0,
        total_epochs: int = 0,
        step: int = 0,
        total_steps: int = 0,
    ) -> None:
        payload = {
            "stage": stage,
            "epoch": int(epoch),
            "total_epochs": int(total_epochs),
            "step": int(step),
            "total_steps": int(total_steps),
            "progress": round(max(0.0, min(1.0, float(progress))), 4),
        }
        try:
            self.client.post(f"{self.base_url}/progress", json=payload, headers=self.headers, timeout=15.0)
        except Exception as exc:
            print(f"[voice-train] Progress callback warning: {exc}", flush=True)

    def request_upload_urls(self, files_spec: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Request short-lived pre-signed R2 PUT URLs bound to exact SHA-256 + byte lengths."""
        for attempt in range(3):
            resp = self.client.post(
                f"{self.base_url}/upload-urls",
                json={"files": files_spec},
                headers=self.headers,
            )
            if resp.status_code < 500:
                resp.raise_for_status()
                body = resp.json()
                uploads = body.get("uploads") if isinstance(body, dict) else None
                if not isinstance(uploads, dict):
                    raise RuntimeError("Invalid /upload-urls response: missing uploads map")
                for spec in files_spec:
                    fname = str(spec["file"])
                    entry = uploads.get(fname)
                    if not isinstance(entry, dict) or not entry.get("url"):
                        raise RuntimeError(f"Missing presigned upload URL for {fname}")
                return uploads
            if attempt == 2:
                resp.raise_for_status()
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError("Failed to request presigned upload URLs")

    @staticmethod
    def put_presigned_file(url: str, path: Path, headers: dict[str, str]) -> None:
        """Upload one artifact directly to R2 via its pre-signed PUT URL (zero backend hop)."""
        data = path.read_bytes()
        put_headers = {str(k): str(v) for k, v in (headers or {}).items()}
        timeout = httpx.Timeout(connect=15.0, read=180.0, write=180.0, pool=30.0)
        with httpx.Client(timeout=timeout) as r2_client:
            for attempt in range(3):
                try:
                    resp = r2_client.put(url, content=data, headers=put_headers)
                    if resp.status_code < 500:
                        resp.raise_for_status()
                        return
                    if attempt == 2:
                        resp.raise_for_status()
                except httpx.HTTPError:
                    if attempt == 2:
                        raise
                time.sleep(1.5 * (attempt + 1))

    def upload_artifacts_parallel(
        self,
        artifacts: list[tuple[str, Path, str]],
        *,
        max_workers: int = UPLOAD_WORKERS,
    ) -> dict[str, dict[str, Any]]:
        """Upload model.pth, model.index, and manifest.json simultaneously directly to R2."""
        prepared: list[tuple[str, Path, str, str, int]] = []
        files_spec: list[dict[str, Any]] = []
        for filename, path, content_type in artifacts:
            digest = _sha256_file(path)
            size_bytes = path.stat().st_size
            prepared.append((filename, path, content_type, digest, size_bytes))
            files_spec.append(
                {
                    "file": filename,
                    "sha256": digest,
                    "bytes": size_bytes,
                    "content_type": content_type,
                }
            )
        uploads = self.request_upload_urls(files_spec)

        def _upload_one(item: tuple[str, Path, str, str, int]) -> tuple[str, dict[str, Any]]:
            filename, path, _, digest, size_bytes = item
            entry = uploads[filename]
            self.put_presigned_file(
                str(entry["url"]),
                path,
                dict(entry.get("headers") or {}),
            )
            return filename, {"sha256": digest, "bytes": size_bytes}

        results: dict[str, dict[str, Any]] = {}
        workers = min(max(1, int(max_workers)), max(1, len(prepared)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_upload_one, item) for item in prepared]
            for fut in as_completed(futs):
                fname, meta = fut.result()
                results[fname] = meta
        return results

    def post_complete(self, payload: dict[str, Any]) -> None:
        for attempt in range(3):
            resp = self.client.post(f"{self.base_url}/complete", json=payload, headers=self.headers)
            if resp.status_code < 500:
                resp.raise_for_status()
                return
            if attempt == 2:
                resp.raise_for_status()
            time.sleep(1.5 * (attempt + 1))


def _decode_to_48k_mono_wav(src: Path, dst: Path) -> tuple[float, dict[str, float]]:
    """Decode audio container to 48 kHz mono float32 WAV and measure vocal activity."""
    wav, sr = read_audio(src, always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.ascontiguousarray(wav, dtype=np.float32)
    if sr != 48000:
        wav = resample_audio(wav, sr, 48000, axis=-1)
    write_wav_float32_mono(dst, wav, 48000)
    return len(wav) / 48000.0, analyze_wave_activity(wav, 48000)


def _denoise_wav_inplace(wav_path: Path, denoiser_path: Path, device: str) -> dict[str, float]:
    from inworld.voice_isolation import VoiceIsolator

    audio, sr = read_audio(wav_path, always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    isolator = VoiceIsolator(str(denoiser_path), device=device, mode="offline")
    cleaned = isolator.isolate(audio, sr, output_sample_rate=48000)
    cleaned_np = np.clip(np.asarray(cleaned, dtype=np.float32).reshape(-1), -1.0, 1.0)
    write_wav_float32_mono(wav_path, cleaned_np, 48000)
    activity = analyze_wave_activity(cleaned_np, 48000)
    del isolator
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return activity


def _extract_stats_and_build_index(
    manifest_path: Path,
    feat_dir: Path,
    index_out: Path,
) -> tuple[Optional[float], Optional[float], float]:
    """Compute voiced median F0 Hz, F0 IQR (semitones), active duration, and build FAISS .index."""
    import faiss

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest.get("train") or []
    f0_chunks: list[np.ndarray] = []
    feat_chunks: list[np.ndarray] = []
    active_sec = 0.0

    for item in items:
        if item.get("quarantine_reason"):
            continue
        cid = str(item["id"])
        bucket = hashlib.md5(cid.encode("utf-8")).hexdigest()[:2]
        fp = feat_dir / bucket / f"{cid}.npz"
        if not fp.is_file():
            fp = feat_dir / f"{cid}.npz"
        if not fp.is_file():
            continue
        with np.load(str(fp)) as data:
            f0_key = "f0_100hz" if "f0_100hz" in data.files else ("f0" if "f0" in data.files else None)
            if f0_key is not None:
                f0 = data[f0_key].astype(np.float32)
                voiced = f0[f0 >= 46.875]
                if voiced.size > 0:
                    f0_chunks.append(voiced)
                active_sec += float(len(f0)) * 0.01
            if "content_q" in data.files and "content_scale" in data.files:
                c50 = data["content_q"].astype(np.float32) * data["content_scale"].astype(np.float32)[:, None]
                feat_chunks.append(c50)
            elif "content_50hz" in data.files:
                feat_chunks.append(data["content_50hz"].astype(np.float32))

    median_f0_hz: Optional[float] = None
    f0_iqr_st: Optional[float] = None
    if f0_chunks:
        all_voiced = np.concatenate(f0_chunks)
        if all_voiced.size > 0:
            median_f0_hz = round(float(np.median(all_voiced)), 2)
        if all_voiced.size >= 4:
            p25, p75 = np.percentile(all_voiced, [25.0, 75.0])
            if float(p25) > 0.0 and float(p75) >= float(p25):
                f0_iqr_st = round(float(12.0 * math.log2(float(p75) / float(p25))), 2)

    if not feat_chunks:
        raise RuntimeError("No ContentVec features produced for FAISS index")
    big_npy = np.ascontiguousarray(np.concatenate(feat_chunks, axis=0), dtype=np.float32)
    n_vecs, dim = big_npy.shape
    if n_vecs > 50_000:
        nlist = min(256, max(16, int(round(math.sqrt(n_vecs)))))
        quantizer = faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_L2)
        index.train(big_npy)
        index.add(big_npy)
        index.nprobe = min(16, nlist)
    else:
        index = faiss.IndexFlatL2(dim)
        index.add(big_npy)
    faiss.write_index(index, str(index_out))
    return median_f0_hz, f0_iqr_st, round(active_sec, 2)


class _ProgressStdoutTee(io.TextIOBase):
    """Intercept HSVC epoch logs on stdout and dispatch throttled non-blocking progress callbacks."""

    def __init__(
        self,
        orig: Any,
        cb: CallbackClient,
        total_epochs: int,
        total_steps: int,
        *,
        min_interval_sec: float = PROGRESS_MIN_INTERVAL_SEC,
    ) -> None:
        self._orig = orig
        self._cb = cb
        self._total_epochs = max(1, total_epochs)
        self._total_steps = max(1, total_steps)
        self._min_interval_sec = max(0.0, float(min_interval_sec))
        self._buf = ""
        self.last_epoch = 0
        self.last_step = 0
        self._lock = threading.Lock()
        self._has_work = threading.Event()
        self._stop = threading.Event()
        self._pending: Optional[dict[str, Any]] = None
        self._closed = False
        self._last_post_at = 0.0
        self._thread = threading.Thread(
            target=self._sender_loop,
            name="voice-train-progress-tee",
            daemon=True,
        )
        self._thread.start()

    def _sender_loop(self) -> None:
        while True:
            self._has_work.wait()
            with self._lock:
                closing = self._closed
                has_pending = self._pending is not None
            if closing and not has_pending:
                break
            if not closing and self._last_post_at > 0.0 and self._min_interval_sec > 0.0:
                remaining = self._min_interval_sec - (time.monotonic() - self._last_post_at)
                if remaining > 0.0:
                    self._stop.wait(timeout=remaining)
            with self._lock:
                payload = self._pending
                self._pending = None
                if not self._closed:
                    self._has_work.clear()
            if payload is not None:
                self._last_post_at = time.monotonic()
                self._cb.post_progress(**payload)
            with self._lock:
                if self._closed and self._pending is None:
                    break

    def write(self, s: str) -> int:
        self._orig.write(s)
        self._orig.flush()
        self._buf += s
        latest: Optional[dict[str, Any]] = None
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            parsed = _parse_epoch_step_line(line)
            if parsed is not None:
                ep, st = parsed
                if ep > self.last_epoch:
                    self.last_epoch = ep
                    self.last_step = st
                    frac = 0.25 + 0.65 * min(1.0, ep / float(self._total_epochs))
                    latest = {
                        "stage": "training",
                        "progress": frac,
                        "epoch": ep,
                        "total_epochs": self._total_epochs,
                        "step": st,
                        "total_steps": self._total_steps,
                    }
        if latest is not None:
            with self._lock:
                self._pending = latest
                self._has_work.set()
        return len(s)

    def flush(self) -> None:
        self._orig.flush()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            self._has_work.set()
        if self._thread.is_alive():
            self._thread.join(timeout=30.0)
        super().close()

    def __enter__(self) -> "_ProgressStdoutTee":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


@contextlib.contextmanager
def _lock_cudnn_benchmark_false():
    """Prevent HSVC's `cudnn.benchmark = True` from triggering a 24s cold autotune spike on Cloud Run."""
    torch.backends.cudnn.benchmark = False
    cudnn_mod = torch.backends.cudnn
    orig_setattr = type(cudnn_mod).__setattr__

    def _guarded_setattr(self: Any, name: str, value: Any) -> None:
        if name == "benchmark":
            value = False
        orig_setattr(self, name, value)

    type(cudnn_mod).__setattr__ = _guarded_setattr  # type: ignore[method-assign]
    try:
        yield
    finally:
        type(cudnn_mod).__setattr__ = orig_setattr  # type: ignore[method-assign]


def _resolve_base_checkpoints(base_dir: Path) -> tuple[Path, Path]:
    pths = sorted(base_dir.rglob("*.pth"))
    disc = next((p for p in pths if p.name.endswith("_d.pth")), None)
    gen = next((p for p in pths if not p.name.endswith("_d.pth") and not p.name.endswith("_fp16.pth")), None)
    if gen is None:
        gen = next((p for p in pths if not p.name.endswith("_d.pth")), None)
    if gen is None or disc is None:
        raise FileNotFoundError(
            f"Commercial-clean HSVC base checkpoints not found in {base_dir}. "
            f"Expected generator .pth and discriminator *_d.pth under HSVC_BASE_GCS "
            f"(waiting for 200k-step clean HSVC-Base-48k pretrain to publish)."
        )
    return gen, disc


def run_job() -> None:
    t0 = time.monotonic()
    job_id = os.environ["JOB_ID"].strip()
    callback_base_url = os.environ["CALLBACK_BASE_URL"].strip()
    callback_hmac = os.environ["CALLBACK_HMAC"].strip()
    clips_spec = json.loads(os.environ.get("CLIP_URLS_JSON", "[]"))
    if not isinstance(clips_spec, list) or not clips_spec:
        raise ValueError("CLIP_URLS_JSON must be a non-empty JSON array")

    target_epochs = max(10, int(os.environ.get("TARGET_EPOCHS", str(DEFAULT_TARGET_EPOCHS))))
    min_steps = max(50, int(os.environ.get("MIN_STEPS", str(DEFAULT_MIN_STEPS))))
    f0_method = os.environ.get("F0_METHOD", "swiftf0").strip().lower() or "swiftf0"
    voice_gcs = os.environ.get("VOICE_ASSETS_GCS", DEFAULT_VOICE_GCS).strip()
    base_gcs = os.environ.get("HSVC_BASE_GCS", DEFAULT_HSVC_BASE_GCS).strip()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cb = CallbackClient(callback_base_url, callback_hmac)
    work_root = Path(tempfile.mkdtemp(prefix=f"voice-train-{job_id[:12]}-"))
    try:
        cb.post_progress(stage="downloading", progress=0.05)
        raw_dir = work_root / "raw"
        wav_dir = work_root / "dataset" / "speaker"
        prep_dir = work_root / "prepared"
        out_dir = work_root / "output"
        cache_dir = work_root / "voice-assets"
        base_dir = work_root / "hsvc-base"
        for d in (raw_dir, wav_dir, prep_dir, out_dir, cache_dir, base_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Stage commercial-clean GCS assets in parallel (SwiftF0, ContentVec, optional Inworld denoiser, clean HSVC base)
        any_denoise = any(bool(item.get("denoise")) for item in clips_spec)
        gcs_tasks: list[tuple[str, Path]] = [
            (f"{voice_gcs.rstrip('/')}/hsvc-cache/", cache_dir / "hsvc-cache"),
            (base_gcs, base_dir),
        ]
        if any_denoise:
            gcs_tasks.append(
                (
                    f"{voice_gcs.rstrip('/')}/inworld-voice-isolator/",
                    cache_dir / "inworld-voice-isolator",
                )
            )
        with ThreadPoolExecutor(max_workers=len(gcs_tasks)) as stage_pool:
            stage_futs = [stage_pool.submit(_download_gcs_prefix, uri, dst) for uri, dst in gcs_tasks]
            for fut in as_completed(stage_futs):
                fut.result()

        base_gen, base_disc = _resolve_base_checkpoints(base_dir)
        checkpoint_fingerprint = _sha256_file(base_gen)

        swift_onnx = cache_dir / "hsvc-cache" / "predictors" / "swift.onnx"
        contentvec_dir = cache_dir / "hsvc-cache" / "embedders" / "contentvec"
        if not swift_onnx.is_file():
            raise FileNotFoundError(f"Missing SwiftF0 ONNX at {swift_onnx}")
        if not contentvec_dir.is_dir():
            raise FileNotFoundError(f"Missing ContentVec embedder at {contentvec_dir}")
        denoiser_path = cache_dir / "inworld-voice-isolator" / "denoiser.safetensors"

        # Download raw clips first, then decode to 48 kHz mono WAV and verify audible vocals early
        raw_clips: list[tuple[int, dict[str, Any], Path]] = []
        for i, item in enumerate(clips_spec):
            raw_clip = raw_dir / f"clip_{i:03d}.audio"
            cb.download_clip(item, raw_clip)
            raw_clips.append((i, item, raw_clip))

        cb.post_progress(stage="loading", progress=0.10)
        total_raw_sec = 0.0
        decoded_clips: list[tuple[dict[str, Any], Path, dict[str, float]]] = []
        for i, item, raw_clip in raw_clips:
            wav_clip = wav_dir / f"clip_{i:03d}.wav"
            dur_sec, act = _decode_to_48k_mono_wav(raw_clip, wav_clip)
            total_raw_sec += dur_sec
            raw_clip.unlink(missing_ok=True)
            decoded_clips.append((item, wav_clip, act))

        if any_denoise:
            cb.post_progress(stage="denoising", progress=0.14)
            updated_clips: list[tuple[dict[str, Any], Path, dict[str, float]]] = []
            for item, wav_clip, act in decoded_clips:
                if bool(item.get("denoise")):
                    act = _denoise_wav_inplace(wav_clip, denoiser_path, device)
                updated_clips.append((item, wav_clip, act))
            decoded_clips = updated_clips

        total_active_sec = sum(act["active_sec"] for _, _, act in decoded_clips)
        max_peak_dbfs = max((act["peak_dbfs"] for _, _, act in decoded_clips), default=-120.0)
        if total_active_sec < MIN_ACTIVE_VOCAL_SEC or max_peak_dbfs < MIN_PEAK_VOCAL_DBFS:
            raise SilentAudioError(USER_SILENT_VOCAL_ERROR)

        cb.post_progress(stage="preparing", progress=0.18)
        from hsvc.vc.prepare import prepare_dataset_hsvc
        from hsvc.vc.train import train_hsvc

        prep_res = prepare_dataset_hsvc(
            dataset_dir=str(wav_dir.parent),
            output_dir=str(prep_dir),
            sample_rate=48000,
            cut_mode="Automatic",
            normalization_mode="active_rms",
            highpass=True,
            embedder=str(contentvec_dir),
            f0_method=f0_method,
            swift_path=str(swift_onnx),
            device=device,
        )
        manifest_path = Path(prep_res["manifest_path"])
        feat_dir = Path(prep_res["feat_dir"])
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        n_slices = max(1, len([x for x in (manifest_data.get("train") or []) if not x.get("quarantine_reason")]))
        batch_size = min(DEFAULT_BATCH_SIZE, max(1, n_slices))
        steps_per_epoch = max(1, math.ceil(n_slices / float(batch_size)))
        eff_epochs = max(target_epochs, math.ceil(min_steps / float(steps_per_epoch)))
        expected_steps = eff_epochs * steps_per_epoch

        cb.post_progress(
            stage="training",
            progress=0.25,
            epoch=0,
            total_epochs=eff_epochs,
            step=0,
            total_steps=expected_steps,
        )

        t_train_start = time.monotonic()
        with _ProgressStdoutTee(sys.stdout, cb, eff_epochs, expected_steps) as tee:
            with _lock_cudnn_benchmark_false(), contextlib.redirect_stdout(tee):
                train_hsvc(
                    output_dir=str(out_dir),
                    model_name="model",
                    manifest_path=str(manifest_path),
                    feat_dir=str(feat_dir),
                    config_path=CONFIG_NAME,
                    base_package=str(base_gen),
                    base_discriminator=str(base_disc),
                    epochs=eff_epochs,
                    steps=0,
                    save_every_epoch=0,
                    save_only_latest=True,
                    save_every_weights=False,
                    fp16_export=True,
                    sample_rate=48000,
                    batch_size=batch_size,
                    device=device,
                    embedder=str(contentvec_dir),
                    cache_dir=str(cache_dir / "hsvc-cache"),
                )
            final_step = tee.last_step or expected_steps
        train_sec = round(time.monotonic() - t_train_start, 2)

        model_pth = out_dir / "model.pth"
        if not model_pth.is_file():
            raise RuntimeError("HSVC trainer did not produce model.pth")

        cb.post_progress(
            stage="indexing",
            progress=0.92,
            epoch=eff_epochs,
            total_epochs=eff_epochs,
            step=final_step,
            total_steps=expected_steps,
        )
        model_index = out_dir / "model.index"
        median_f0_hz, f0_iqr_st, active_sec = _extract_stats_and_build_index(manifest_path, feat_dir, model_index)

        recipe = {
            "model": MODEL_TAG,
            "config": CONFIG_NAME,
            "f0_method": f0_method,
            "epochs": eff_epochs,
            "steps": final_step,
            "batch_size": batch_size,
            "checkpoint_fingerprint": checkpoint_fingerprint,
        }
        settings_digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode("utf-8")).hexdigest()
        model_sha = _sha256_file(model_pth)
        index_sha = _sha256_file(model_index)

        metrics = {
            "median_f0_hz": median_f0_hz,
            "f0_iqr_st": f0_iqr_st,
            "active_sec": active_sec,
            "raw_sec": round(total_raw_sec, 2),
            "epochs": eff_epochs,
            "steps": final_step,
            "train_sec": train_sec,
            "f0_method": f0_method,
            "base_model": MODEL_TAG,
        }
        manifest_out = out_dir / "manifest.json"
        manifest_payload = {
            "job_id": job_id,
            "model": MODEL_TAG,
            "config": CONFIG_NAME,
            "checkpoint_fingerprint": checkpoint_fingerprint,
            "settings_digest": settings_digest,
            "artifact_digest": model_sha,
            "files": {
                "model.pth": {"sha256": model_sha, "bytes": model_pth.stat().st_size},
                "model.index": {"sha256": index_sha, "bytes": model_index.stat().st_size},
            },
            "metrics": metrics,
        }
        manifest_out.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

        cb.post_progress(
            stage="uploading",
            progress=0.95,
            epoch=eff_epochs,
            total_epochs=eff_epochs,
            step=final_step,
            total_steps=expected_steps,
        )
        t_upload_start = time.monotonic()
        uploaded = cb.upload_artifacts_parallel(
            [
                ("model.pth", model_pth, "application/octet-stream"),
                ("model.index", model_index, "application/octet-stream"),
                ("manifest.json", manifest_out, "application/json"),
            ]
        )
        upload_sec = round(time.monotonic() - t_upload_start, 2)
        metrics["upload_sec"] = upload_sec
        metrics["wall_sec"] = round(time.monotonic() - t0, 2)

        cb.post_complete(
            {
                "status": "ready",
                "checkpoint_fingerprint": checkpoint_fingerprint,
                "settings_digest": settings_digest,
                "artifact_digest": model_sha,
                "files": uploaded,
                "metrics": metrics,
            }
        )
        print(
            f"[voice-train] COMPLETE job={job_id} epochs={eff_epochs} steps={metrics['steps']} "
            f"train={train_sec}s upload={upload_sec}s wall={metrics['wall_sec']}s median_f0={median_f0_hz}Hz",
            flush=True,
        )
    except Exception as exc:
        err_detail = f"{type(exc).__name__}: {exc}"
        user_err = format_user_error(exc)
        print(f"[voice-train] FAILED job={job_id}: {err_detail}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        try:
            cb.post_complete({"status": "failed", "error": user_err[:1000]})
        except Exception as cb_exc:
            print(f"[voice-train] Failed-callback error: {cb_exc}", file=sys.stderr, flush=True)
        raise
    finally:
        cb.close()
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    run_job()
