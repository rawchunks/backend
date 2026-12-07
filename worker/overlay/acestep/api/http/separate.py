"""Durable queued Demucs and BS-RoFormer separation through the shared GPU executor."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import contextlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import RLock
from typing import Literal, Optional
import urllib.parse

import demucs.api
from fastapi import Depends, Header, HTTPException, Request
from pydantic import BaseModel
import torch

from acestep.api.gpu import is_shared_gpu_busy, run_gpu
from acestep.api.http.cancel import JobCancelledError, clear_cancelled, is_cancelled
from acestep.api.jobs.durable import QueueFull
from acestep.api.media import (
    cache_audio_files,
    fetch_cached_url,
    parse_audio_query_path,
    restore_cached_audio,
)
from acestep.api.net import DownloadError, MAX_AUDIO_BYTES, public_url

_DEMUCS_LOCK = RLock()
_ROFORMER_LOCK = RLock()
_demucs_separator = None
_roformer_separator = None
_roformer_model_key = None

_HTDEMUCS_CHECKPOINT_NAME = "955717e8-8726e21a.th"


def _resolve_htdemucs_cache():
    """Locate GCS-staged htdemucs weights locally to avoid external dl.fbaipublicfiles.com fetches."""
    candidates = []
    explicit = os.getenv("ACESTEP_DEMUCS_DIR", "").strip()
    if explicit:
        candidates.append(Path(explicit))
    for env_key in ("ACESTEP_CHECKPOINTS_DIR", "CHECKPOINTS_DIR"):
        root = os.getenv(env_key, "").strip()
        if root:
            base = Path(root)
            candidates.append(base / "demucs")
            candidates.append(base / "torch_hub" / "checkpoints")
            candidates.append(base / "hub" / "checkpoints")

    seen = set()
    for directory in candidates:
        key = str(directory)
        if key in seen or not directory.is_dir():
            continue
        seen.add(key)
        if (directory / "htdemucs.yaml").is_file() and any(directory.glob("*.th")):
            return "repo", directory
        ckpt = directory / _HTDEMUCS_CHECKPOINT_NAME
        if ckpt.is_file() and ckpt.stat().st_size > 0:
            hub = getattr(torch, "hub", None)
            get_dir = getattr(hub, "get_dir", None) if hub is not None else None
            if callable(get_dir):
                hub_ckpts = Path(get_dir()) / "checkpoints"
                hub_ckpts.mkdir(parents=True, exist_ok=True)
                target = hub_ckpts / _HTDEMUCS_CHECKPOINT_NAME
                if not target.exists():
                    try:
                        os.symlink(ckpt, target)
                    except OSError:
                        shutil.copy2(ckpt, target)
                return "torch_hub", target
    return None, None


def get_separator():
    global _demucs_separator
    with _DEMUCS_LOCK:
        if _demucs_separator is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            cache_kind, cache_path = _resolve_htdemucs_cache()
            if cache_kind == "repo" and cache_path is not None:
                _demucs_separator = demucs.api.Separator(model="htdemucs", repo=cache_path, device=device)
            else:
                _demucs_separator = demucs.api.Separator(model="htdemucs", device=device)
            if hasattr(_demucs_separator, "update_parameter"):
                _demucs_separator.update_parameter(shifts=0, overlap=0.1)
        return _demucs_separator


def _default_roformer_dir() -> Path:
    explicit = os.getenv("ACESTEP_ROFORMER_DIR", "").strip()
    if explicit:
        return Path(explicit)
    ckpt_root = os.getenv("ACESTEP_CHECKPOINTS_DIR", "").strip()
    if ckpt_root:
        return Path(ckpt_root) / "roformer"
    return Path("/checkpoints/roformer")


def get_roformer_separator(
    model_dir: Optional[Path] = None,
    model_file: Optional[str] = None,
    work_dir: Optional[Path] = None,
    single_stem: Optional[str] = None,
):
    """Return a GPU-resident BS-RoFormer separator singleton, loading weights only once per process."""
    global _roformer_separator, _roformer_model_key
    from audio_separator.separator import Separator

    resolved_dir = Path(model_dir) if model_dir is not None else _default_roformer_dir()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    resolved_file = str(model_file or os.getenv("ACESTEP_ROFORMER_MODEL", "model_bs_roformer_ep_317_sdr_12.9755.ckpt"))
    resolved_work_dir = Path(work_dir) if work_dir is not None else Path(os.getenv("ACESTEP_TMPDIR", "/tmp"))
    key = (str(resolved_dir.resolve()), resolved_file)
    with _ROFORMER_LOCK:
        if _roformer_separator is None or _roformer_model_key != key:
            cuda = bool(torch.cuda.is_available())
            use_native_fp16 = cuda and os.getenv("ACESTEP_ROFORMER_FP16", "true").strip().lower() in (
                "1",
                "true",
                "yes",
            )
            sep_kwargs = {
                "model_file_dir": str(resolved_dir),
                "output_dir": str(resolved_work_dir),
                "output_format": "WAV",
                "output_single_stem": single_stem,
                "sample_rate": 48000,
                "use_autocast": bool(cuda and not use_native_fp16),
                "use_native_fp16": use_native_fp16,
            }
            separator = Separator(**sep_kwargs)
            separator.load_model(model_filename=resolved_file)
            loaded_instance = getattr(separator, "model_instance", None)
            clear_gpu_fn = getattr(loaded_instance, "clear_gpu_cache", None) if loaded_instance is not None else None
            if callable(clear_gpu_fn) and not getattr(clear_gpu_fn, "_rawchunks_locked", False):

                def safe_clear_gpu_cache(*args, **kwargs):
                    if is_shared_gpu_busy():
                        return None
                    return clear_gpu_fn(*args, **kwargs)

                safe_clear_gpu_cache._rawchunks_locked = True
                loaded_instance.clear_gpu_cache = safe_clear_gpu_cache
            _roformer_separator = separator
            _roformer_model_key = key
        _roformer_separator.output_dir = str(resolved_work_dir)
        _roformer_separator.output_single_stem = single_stem
        model_instance = getattr(_roformer_separator, "model_instance", None)
        if model_instance is not None:
            model_instance.output_dir = str(resolved_work_dir)
            model_instance.output_single_stem = single_stem
        return _roformer_separator


class IsolateRequest(BaseModel):
    src_audio_path: str
    stem_type: Optional[Literal["all", "vocals", "drums", "bass", "other", "instrumental"]] = "all"
    model: Optional[Literal["htdemucs", "bs_roformer", "hybrid", "stems_cpp"]] = "htdemucs"
    audio_format: Optional[Literal["wav", "wav32", "flac", "mp3"]] = "wav"
    wait: bool = True


def _resolve_stems_cpp() -> tuple[Optional[Path], Optional[Path]]:
    """Locate optional stems.cpp native GGML/GGUF binary and checkpoint on the worker."""
    explicit_bin = os.getenv("ACESTEP_STEMS_CPP_BIN", "").strip()
    binary = Path(explicit_bin) if explicit_bin else None
    if binary is None or not binary.is_file():
        discovered = shutil.which("stems-cli") or shutil.which("stems")
        binary = Path(discovered) if discovered else None
    if binary is None or not binary.is_file():
        return None, None
    explicit_model = os.getenv("ACESTEP_STEMS_CPP_MODEL", "").strip()
    model_path = Path(explicit_model) if explicit_model else None
    if model_path is None or not model_path.is_file():
        ckpt_dir = _default_roformer_dir()
        ggufs = sorted(ckpt_dir.glob("*.gguf")) if ckpt_dir.is_dir() else []
        model_path = ggufs[0] if ggufs else None
    if model_path is None or not model_path.is_file():
        return None, None
    return binary, model_path


def _write_stem_audio(out_path: Path, data, samplerate: int, audio_format: str = "wav") -> Path:
    import soundfile as sf

    fmt = (audio_format or "wav").lower()
    if fmt == "wav32":
        target = out_path.with_suffix(".wav")
        sf.write(str(target), data, samplerate, subtype="FLOAT")
        return target
    if fmt == "flac":
        target = out_path.with_suffix(".flac")
        sf.write(str(target), data, samplerate, format="FLAC", subtype="PCM_24")
        return target
    if fmt == "mp3":
        target = out_path.with_suffix(".mp3")
        try:
            sf.write(str(target), data, samplerate, format="MP3")
            return target
        except Exception:
            wav_tmp = out_path.with_suffix(".tmp.wav")
            sf.write(str(wav_tmp), data, samplerate, subtype="PCM_16")
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(wav_tmp), "-codec:a", "libmp3lame", "-b:a", "320k", str(target)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            finally:
                wav_tmp.unlink(missing_ok=True)
            return target
    target = out_path.with_suffix(".wav")
    sf.write(str(target), data, samplerate, subtype="PCM_16")
    return target


def _execute_stems_cpp(temp_dir: Path, source: Path, job_id: str, stem_type: str, audio_format: str = "wav"):
    """Fast-path native C++/GGML GGUF separation via stems.cpp when installed on worker."""
    binary, model_path = _resolve_stems_cpp()
    if binary is None or model_path is None:
        return None
    import soundfile as sf

    work_dir = Path(tempfile.mkdtemp(prefix=f"stemscpp-{job_id}-", dir=str(temp_dir)))
    stems = {}
    paths = []
    try:
        subprocess.run(
            [str(binary), "-m", str(model_path), "-i", str(source), "-o", str(work_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=180,
        )
        produced = sorted(work_dir.glob("*.wav"))
        wanted = (
            ["vocals", "drums", "bass", "other", "instrumental"]
            if stem_type in ("all", None)
            else [stem_type]
        )
        for name in wanted:
            match = next((p for p in produced if name in p.stem.lower()), None)
            if match is None or not match.is_file():
                continue
            data, sr = sf.read(str(match), dtype="float32", always_2d=True)
            out_path = _write_stem_audio(temp_dir / f"{job_id}_{name}.wav", data.clip(-1.0, 1.0), sr, audio_format)
            paths.append(str(out_path))
            stems[name] = "/v1/audio?" + urllib.parse.urlencode({"path": str(out_path)})
        if not stems:
            return None
        return {
            "task_id": job_id,
            "status": "ready",
            "stems": stems,
            "audio_paths": paths,
            "metas": {"caption": ",".join(stems), "separator": "stems_cpp_gguf"},
        }
    except Exception:
        for path in paths:
            Path(path).unlink(missing_ok=True)
        return None
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _local_source(src: str, temp_dir: Path, store=None) -> Path:
    try:
        src, parsed = parse_audio_query_path(src, strict=True)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if parsed.scheme:
        raise HTTPException(400, "Unsupported source audio scheme")
    candidate = Path(src).resolve(strict=False)
    try:
        candidate.relative_to(temp_dir.resolve())
    except ValueError as exc:
        raise HTTPException(403, "Source audio is outside the audio directory") from exc
    if not candidate.is_file() and store is not None:
        restore_cached_audio(store, candidate)
    if not candidate.is_file():
        raise HTTPException(404, "Source audio file not found")
    if candidate.stat().st_size > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Source audio exceeds size limit")
    return candidate


def _execute_bs_roformer(temp_dir: Path, source: Path, job_id: str, stem_type: str, audio_format: str = "wav"):
    """Run GPU-resident BS-RoFormer ep.317 (12.98 dB vocal SDR) via audio-separator."""
    import soundfile as sf
    import torchaudio

    model_dir = _default_roformer_dir()
    model_dir.mkdir(parents=True, exist_ok=True)
    model_file = os.getenv("ACESTEP_ROFORMER_MODEL", "model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    single = "Vocals" if stem_type == "vocals" else ("Instrumental" if stem_type == "instrumental" else None)
    work_dir = Path(tempfile.mkdtemp(prefix=f"roformer-{job_id}-", dir=str(temp_dir)))
    stems = {}
    paths = []
    try:
        with _ROFORMER_LOCK:
            separator = get_roformer_separator(model_dir, model_file, work_dir, single)
            output_files = separator.separate(str(source))
        produced = [Path(p) if Path(p).is_absolute() else (work_dir / p) for p in output_files]
        target_names = (
            ["vocals"]
            if stem_type == "vocals"
            else (["instrumental"] if stem_type == "instrumental" else ["vocals", "instrumental"])
        )
        for name in target_names:
            match = next((p for p in produced if name in p.name.lower()), produced[0] if len(produced) == 1 else None)
            if match is None or not match.is_file():
                raise RuntimeError(f"BS-RoFormer did not produce {name}")
            data, sr = sf.read(str(match), dtype="float32", always_2d=True)
            if sr != 48000:
                wav = torchaudio.functional.resample(torch.from_numpy(data.T), sr, 48000)
                data = wav.clamp(-1.0, 1.0).numpy().T
            else:
                data = data.clip(-1.0, 1.0)
            out_path = _write_stem_audio(temp_dir / f"{job_id}_{name}.wav", data, 48000, audio_format)
            paths.append(str(out_path))
            stems[name] = "/v1/audio?" + urllib.parse.urlencode({"path": str(out_path)})
        return {
            "task_id": job_id,
            "status": "ready",
            "stems": stems,
            "audio_paths": paths,
            "metas": {"caption": ",".join(stems), "separator": "bs_roformer"},
        }
    except BaseException:
        for path in paths:
            try:
                Path(path).unlink()
            except FileNotFoundError:
                pass
        raise
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _execute(temp_dir: Path, source: Path, job_id: str, stem_type: str, model: str = "htdemucs", audio_format: str = "wav"):
    if model == "stems_cpp" or os.getenv("ACESTEP_USE_STEMS_CPP", "").strip().lower() in ("1", "true", "yes"):
        fast = _execute_stems_cpp(temp_dir, source, job_id, stem_type, audio_format)
        if fast is not None:
            return fast
        if model == "stems_cpp":
            model = "bs_roformer" if stem_type in ("vocals", "instrumental") else "hybrid"
    if model == "bs_roformer" and stem_type in ("all", "vocals", "instrumental", None):
        return _execute_bs_roformer(temp_dir, source, job_id, stem_type or "all", audio_format)
    if model == "hybrid":
        if stem_type in ("vocals", "instrumental"):
            return _execute_bs_roformer(temp_dir, source, job_id, stem_type, audio_format)
        if stem_type in ("all", None):
            roformer_res = _execute_bs_roformer(temp_dir, source, f"{job_id}_rf", "all", audio_format)
            inst_path = next((Path(p) for p in roformer_res["audio_paths"] if "instrumental" in Path(p).name.lower()), source)
            demucs_res = _execute(temp_dir, inst_path if inst_path.is_file() else source, job_id, "all", "htdemucs", audio_format)
            merged_stems = dict(demucs_res["stems"])
            merged_paths = list(demucs_res["audio_paths"])
            if "vocals" in roformer_res["stems"]:
                merged_stems["vocals"] = roformer_res["stems"]["vocals"]
                merged_paths = [p for p in merged_paths if not Path(p).name.startswith(f"{job_id}_vocals")] + [
                    p for p in roformer_res["audio_paths"] if "vocals" in Path(p).name.lower()
                ]
            if "instrumental" in roformer_res["stems"]:
                merged_stems["instrumental"] = roformer_res["stems"]["instrumental"]
                merged_paths.extend(p for p in roformer_res["audio_paths"] if "instrumental" in Path(p).name.lower())
            return {
                "task_id": job_id,
                "status": "ready",
                "stems": merged_stems,
                "audio_paths": merged_paths,
                "metas": {"caption": ",".join(merged_stems), "separator": "hybrid_bs_roformer_htdemucs"},
            }
    with _DEMUCS_LOCK:
        separator = get_separator()
        use_amp = torch.cuda.is_available() and hasattr(torch, "amp") and hasattr(torch.amp, "autocast")
        amp_dtype = (
            torch.bfloat16
            if (use_amp and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()
        no_grad_ctx = torch.no_grad() if hasattr(torch, "no_grad") else contextlib.nullcontext()
        with no_grad_ctx, amp_ctx:
            separated = None
            if use_amp and hasattr(separator, "separate_tensor"):
                try:
                    import soundfile as sf
                    import torchaudio

                    data, sr = sf.read(str(source), dtype="float32", always_2d=True)
                    wav = torch.from_numpy(data.T).to("cuda", non_blocking=True)
                    if sr != separator.samplerate:
                        wav = torchaudio.functional.resample(wav, sr, separator.samplerate)
                    _, separated = separator.separate_tensor(wav, separator.samplerate)
                except Exception:
                    separated = None
            if separated is None:
                _, separated = separator.separate_audio_file(str(source))
    order = ["vocals", "drums", "bass", "other"] if stem_type in ("all", None) else [stem_type]
    if stem_type == "instrumental" and all(name in separated for name in ("drums", "bass", "other")):
        separated["instrumental"] = separated["drums"] + separated["bass"] + separated["other"]
    stems = {}
    paths = []
    tasks = []

    def _save_stem(item):
        tensor, out_path = item
        if hasattr(tensor, "detach"):
            try:
                arr = (
                    tensor.numpy()
                    if getattr(tensor, "dtype", None) == torch.int16
                    else tensor.detach().cpu().clamp(-1.0, 1.0).numpy()
                )
                if arr.ndim == 2:
                    arr = arr.T
                _write_stem_audio(Path(out_path), arr, separator.samplerate, audio_format)
                return
            except Exception:
                pass
        demucs.api.save_audio(tensor, out_path, samplerate=separator.samplerate)

    ext = "flac" if audio_format == "flac" else ("mp3" if audio_format == "mp3" else "wav")
    try:
        for name in order:
            if name not in separated:
                if stem_type not in ("all", None):
                    raise RuntimeError(f"Separator did not produce {name}")
                continue
            tensor = separated[name]
            if audio_format == "wav" and hasattr(tensor, "detach") and getattr(tensor, "is_cuda", False):
                try:
                    tensor = (tensor.detach().clamp(-1.0, 1.0) * 32767.0).to(torch.int16).cpu()
                except Exception:
                    pass
            path = temp_dir / f"{job_id}_{name}.{ext}"
            paths.append(str(path))
            stems[name] = "/v1/audio?" + urllib.parse.urlencode({"path": str(path)})
            tasks.append((tensor, str(path)))
        if len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(5, len(tasks))) as pool:
                list(pool.map(_save_stem, tasks))
        elif tasks:
            _save_stem(tasks[0])
        return {
            "task_id": job_id,
            "status": "ready",
            "stems": stems,
            "audio_paths": paths,
            "metas": {"caption": ",".join(stems)},
        }
    except BaseException:
        for path in paths:
            try:
                Path(path).unlink()
            except FileNotFoundError:
                pass
        raise


async def execute_separation_job(state, store, job_id: str, req: dict):
    store.mark_running(job_id)
    temp_dir = Path(state.temp_audio_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    src = req["src_audio_path"]
    remote = urllib.parse.urlsplit(src).scheme in ("http", "https")
    # Raw task IDs never form filesystem names; caller idempotency keys are
    # accepted by the queue only when safe for public task identifiers.
    shm_dir = (
        Path("/dev/shm")
        if remote and not os.getenv("K_SERVICE") and os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)
        else temp_dir
    )
    input_path = shm_dir / f"{job_id}_input.audio"
    try:
        if is_cancelled(store, job_id):
            raise JobCancelledError("Cancelled by user")
        if remote:
            source = await asyncio.to_thread(fetch_cached_url, src, temp_target=input_path, max_files=16)
        else:
            source = _local_source(src, temp_dir, store)
        if is_cancelled(store, job_id):
            raise JobCancelledError("Cancelled by user")
        result = await run_gpu(
            state,
            _execute,
            temp_dir,
            source,
            job_id,
            req.get("stem_type", "all"),
            req.get("model", "htdemucs"),
            req.get("audio_format", "wav"),
            shared=True,
        )
        if os.environ.get("ACESTEP_CACHE_STEMS_IN_REDIS", "").lower() in ("1", "true", "yes"):
            audio_paths = result.get("audio_paths") or []
            await asyncio.to_thread(cache_audio_files, store, audio_paths, max_workers=5)
        store.mark_succeeded(job_id, result)
    except JobCancelledError:
        store.mark_failed(job_id, "Cancelled by user")
    except BaseException as exc:
        store.mark_failed(job_id, str(exc))
        raise
    finally:
        clear_cancelled(job_id)
        if remote:
            try:
                input_path.unlink()
            except FileNotFoundError:
                pass


def register_separate_route(app, verify_api_key, wrap_response, store):
    @app.post("/isolate")
    @app.post("/v1/isolate")
    async def separate_endpoint(
        req: IsolateRequest,
        request: Request,
        idempotency_key: Optional[str] = Header(None),
        _: None = Depends(verify_api_key),
    ):
        if not req.src_audio_path:
            raise HTTPException(400, "src_audio_path is required")
        src = req.src_audio_path
        if urllib.parse.urlsplit(src).scheme not in ("http", "https"):
            _local_source(src, Path(request.app.state.temp_audio_dir), store)
        else:
            try:
                await asyncio.to_thread(public_url, src)
            except DownloadError as exc:
                raise HTTPException(exc.status_code, exc.detail) from exc
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(500, f"Separation failed: {exc}") from exc
        try:
            record, _ = app.state.job_queue.admit(req, kind="separate", job_id=idempotency_key)
        except QueueFull as exc:
            raise HTTPException(429, "Server busy: queue is full") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if not req.wait:
            return wrap_response({"task_id": record.job_id, "status": record.status})
        wait_timeout = float(os.environ.get("ACESTEP_ISOLATE_WAIT_TIMEOUT_SEC", "20.0"))
        exec_fn = getattr(app.state, "execute_job_by_id", None)
        try:
            if exec_fn is not None:
                await asyncio.wait_for(exec_fn(record.job_id), timeout=wait_timeout)
            record = await asyncio.wait_for(app.state.job_queue.wait(record.job_id), timeout=wait_timeout)
        except asyncio.TimeoutError:
            cur = store.get(record.job_id) or record
            return wrap_response({"task_id": record.job_id, "status": cur.status})
        if record.status == "failed":
            raise HTTPException(500, f"Separation failed: {record.error}")
        return wrap_response(record.result)
