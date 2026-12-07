"""Role-aware durable training admission, schema, checkpoint inspection, and HTTP routes."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Literal, Optional
from urllib.parse import urlparse
from uuid import uuid4

from fastapi import Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from acestep.api.artifacts import ADAPTER_FILES
from acestep.api.audio import _sweep_stale_training_roots
from acestep.api.jobs.durable import QueueFull

TRAINING_MODELS = ("acestep-v15-xl-sft",)


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lora_rank: int = Field(32, ge=1, le=32)
    lora_alpha: int = Field(32, ge=1, le=64)
    lora_dropout: float = Field(0.08, ge=0, lt=1)
    learning_rate: float = Field(1e-4, gt=0, le=1)
    train_epochs: int = Field(60, ge=1, le=10000)
    train_batch_size: int = Field(1, ge=1, le=32)
    gradient_accumulation: int = Field(2, ge=1, le=1024)
    warmup_steps: int = Field(30, ge=0, le=5000)
    target_steps: Optional[int] = Field(None, ge=1, le=20000)
    save_every_n_epochs: int = Field(20, ge=1)
    snr_gamma: float = Field(5.0, ge=0.0, le=20.0)
    cfg_ratio: float = Field(0.15, ge=0.0, le=0.5)
    training_seed: int = 42
    gradient_checkpointing: Literal[True] = True
    # These are supplied from the selected checkpoint and checked at admission.
    timestep_mu: Optional[float] = None
    timestep_sigma: Optional[float] = None
    data_proportion: Optional[float] = None

    @model_validator(mode="after")
    def finite(self):
        for value in self.model_dump().values():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Training configuration must be finite")
        return self


class StartTrainingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: Literal["acestep-v15-xl-sft"]
    source_audio_url: Optional[str] = None
    mix_audio_url: Optional[str] = None
    tensor_dir: Optional[str] = None
    sample_metadata: dict[str, Any] = Field(default_factory=dict)
    training_config: TrainingConfig = Field(default_factory=TrainingConfig)
    checkpoint_fingerprint: Optional[str] = Field(None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def source(self):
        if bool(self.source_audio_url) == bool(self.tensor_dir):
            raise ValueError("Exactly one source_audio_url or tensor_dir is required")
        for url_val in (self.source_audio_url, self.mix_audio_url):
            if url_val:
                parsed = urlparse(url_val)
                if parsed.scheme not in ("http", "https") or not parsed.netloc:
                    raise ValueError("source_audio_url must be an HTTP URL")
        json.dumps(self.sample_metadata, allow_nan=False)
        return self


def checkpoint_root() -> Path:
    from acestep.model_downloader import get_checkpoints_dir

    return Path(get_checkpoints_dir())


def training_options(state: Any) -> dict[str, Any]:
    models = []
    for model in TRAINING_MODELS:
        info = state.training_checkpoints[model]
        config = TrainingConfig(**info["timetable"]).model_dump()
        models.append({"model": model, "checkpoint_fingerprint": info["fingerprint"], "training_config": config})
    return {"role": "training", "models": models, "max_audio_duration": 240.0}


def load_training_checkpoints(
    root: Path,
    existing_fingerprints: Optional[dict[str, str]] = None,
) -> dict[str, dict[str, Any]]:
    from acestep.api.adapters import checkpoint_fingerprint

    checkpoints: dict[str, dict[str, Any]] = {}
    for model in TRAINING_MODELS:
        directory = root / model
        if not (directory / "silence_latent.pt").is_file():
            raise RuntimeError(f"Exact model silence_latent.pt is missing: {model}")
        cfg = json.loads((directory / "config.json").read_text())
        if cfg.get("hidden_size") != 2560 or cfg.get("model_version") != ("turbo" if model.endswith("turbo") else "base"):
            raise RuntimeError(f"Unexpected XL checkpoint config: {model}")
        timetable = {key: cfg[key] for key in ("timestep_mu", "timestep_sigma", "data_proportion")}
        if any(not math.isfinite(float(x)) for x in timetable.values()):
            raise RuntimeError(f"Nonfinite checkpoint timetable: {model}")
        fingerprint = (existing_fingerprints or {}).get(model) or checkpoint_fingerprint(directory)
        checkpoints[model] = {"fingerprint": fingerprint, "timetable": timetable}
    return checkpoints


def initialize_training_runtime(state: Any) -> None:
    """Validate exact phase components without loading generation handlers."""
    from acestep.api.model_download import ensure_model_downloaded
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Training role requires a CUDA GPU")
    root = checkpoint_root()
    state._checkpoint_dir = str(root)
    for model in TRAINING_MODELS:
        ensure_model_downloaded(model, str(root))
    state.training_checkpoints = load_training_checkpoints(root)
    state.checkpoint_fingerprints = {m: info["fingerprint"] for m, info in state.training_checkpoints.items()}
    for component in ("vae", "Qwen3-Embedding-0.6B", os.getenv("ACESTEP_LM_MODEL_PATH", "acestep-5Hz-lm-4B")):
        ensure_model_downloaded(component, str(root))
    from acestep.training.path_safety import set_safe_root

    set_safe_root(state.training_artifact_root)
    _sweep_stale_training_roots(Path(state.training_artifact_root))
    state.training_ready = True


def job_root(state: Any, task_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", task_id):
        raise HTTPException(400, "Invalid task identifier")
    return Path(state.training_artifact_root) / task_id


def prepare_training_request(state: Any, body: dict, *, adapter_type: str = "lora") -> dict[str, Any]:
    body = dict(body)
    body.setdefault("model", TRAINING_MODELS[0])
    flat_fields = {key: body.pop(key) for key in list(body) if key in TrainingConfig.model_fields}
    if flat_fields:
        body["training_config"] = {**flat_fields, **body.get("training_config", {})}
    body.pop("lora_output_dir", None)
    body.pop("output_dir", None)
    body.pop("use_fp8", None)
    body.pop("training_shift", None)
    lokr = {key: body.pop(key) for key in list(body) if key.startswith("lokr_")}
    req = StartTrainingRequest(**body)
    info = state.training_checkpoints[req.model]
    if req.checkpoint_fingerprint and req.checkpoint_fingerprint != info["fingerprint"]:
        raise ValueError("Training checkpoint fingerprint changed")
    config = req.training_config.model_dump()
    for key, value in info["timetable"].items():
        if config[key] is not None and config[key] != value:
            raise ValueError("Training timetable must match the exact checkpoint")
        config[key] = value
    payload = req.model_dump()
    payload.update(training_config=config, checkpoint_fingerprint=info["fingerprint"], adapter_type=adapter_type)
    if adapter_type == "lokr":
        from acestep.training.engine import AdapterLoKRConfig

        names = {
            "lokr_linear_dim": "linear_dim",
            "lokr_linear_alpha": "linear_alpha",
            "lokr_factor": "factor",
            "lokr_decompose_both": "decompose_both",
            "lokr_use_tucker": "use_tucker",
            "lokr_use_scalar": "use_scalar",
            "lokr_weight_decompose": "weight_decompose",
        }
        payload["lokr_config"] = AdapterLoKRConfig(**{names[k]: v for k, v in lokr.items()}).to_dict()
    return payload


async def admit_training(state: Any, request: Request, payload: dict, *, kind: str = "training") -> dict[str, Any]:
    identifier = request.headers.get("Idempotency-Key") or str(uuid4())
    if payload.get("tensor_dir"):
        payload = dict(payload)
        try:
            source = Path(payload["tensor_dir"]).resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise HTTPException(400, "Tensor input directory is unavailable") from exc
        if not source.is_dir() or not list(source.glob("*.pt")):
            raise HTTPException(400, "No preprocessed tensor files found")
        snapshot_root = job_root(state, identifier) / "admitted-tensors"
        digest = hashlib.sha256()
        for path in sorted(source.glob("*.pt")):
            if path.is_symlink():
                raise HTTPException(400, "Tensor input cannot use symlinks")
            digest.update(path.name.encode() + b"\0")
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
        payload["tensor_digest"] = digest.hexdigest()
        payload["tensor_snapshot_dir"] = str(snapshot_root / payload["tensor_digest"])
        destination = Path(payload["tensor_snapshot_dir"])
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix="snapshot-", dir=destination.parent))
            try:
                for path in source.glob("*.pt"):
                    await asyncio.to_thread(shutil.copyfile, path, temporary / path.name)
                os.replace(temporary, destination)
            finally:
                shutil.rmtree(temporary, ignore_errors=True)
    try:
        record, position = await asyncio.to_thread(state.job_queue.admit, payload, kind=kind, job_id=identifier)
    except QueueFull as exc:
        raise HTTPException(429, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    state.job_store.client.set(state.job_store.key("latest:" + payload.get("operation", "train")), record.job_id)
    return {"task_id": record.job_id, "queue_position": max(0, position)}


def durable_status(state: Any, task_id: Optional[str]) -> dict[str, Any]:
    record = state.job_store.get(task_id) if task_id else None
    if record is None:
        raise HTTPException(404, "Training task not found")
    return {
        "task_id": record.job_id,
        "status": record.status,
        "stage": record.stage,
        "step": getattr(record, "step", 0),
        "total_steps": getattr(record, "total_steps", 0),
        "loss": getattr(record, "loss", None),
        "error": record.error,
        "result": record.result,
        "current": getattr(record, "step", 0),
        "total": getattr(record, "total_steps", 0),
        "progress": record.progress,
    }


def query_training_results(store: Any, raw_ids: Any) -> list[dict[str, Any]]:
    from acestep.api.http.query_result_service import collect_query_results, parse_task_id_list

    ids = parse_task_id_list(raw_ids)
    return collect_query_results(
        ids,
        None,
        store,
        lambda value: 1 if value == "succeeded" else 2 if value == "failed" else 0,
        "",
        3600,
        lambda: "",
    )


def cancel_training_task(state: Any, task_id: Optional[str] = None) -> dict[str, Any]:
    resolved = task_id or state.job_store.client.get(state.job_store.key("latest:train"))
    current = durable_status(state, resolved)
    state.job_store.client.hset(state.job_store.key("cancellations"), resolved, "1")
    return {"task_id": resolved, "message": "Cancellation requested", "status": current["status"]}


def resolve_artifact_entry(state: Any, task_id: str, filename: str) -> dict[str, Any]:
    current = durable_status(state, task_id)
    artifact = (current.get("result") or {}).get("artifact", {})
    entry = next((f for f in artifact.get("files", []) if f.get("filename") == filename), None)
    if current["status"] != "succeeded" or filename not in ADAPTER_FILES or not entry:
        raise HTTPException(404, "Validated artifact file not found")
    return entry


def register_training_routes(app: Any, verify_api_key: Any, wrap_response: Any) -> None:
    @app.get("/v1/training/options")
    async def options(_: None = Depends(verify_api_key)):
        return wrap_response(training_options(app.state))

    async def start(request: Request, adapter_type: str = "lora"):
        try:
            payload = prepare_training_request(app.state, await request.json(), adapter_type=adapter_type)
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return wrap_response(await admit_training(app.state, request, payload))

    @app.post("/v1/training/start")
    async def start_lora(request: Request, _: None = Depends(verify_api_key)):
        return await start(request)

    @app.post("/v1/training/start_lokr")
    async def start_lokr(request: Request, _: None = Depends(verify_api_key)):
        return await start(request, "lokr")

    @app.post("/v1/training/stop")
    async def stop(request: Request, _: None = Depends(verify_api_key)):
        body = await request.json() if await request.body() else {}
        return wrap_response(cancel_training_task(app.state, body.get("task_id")))

    @app.get("/v1/training/status")
    async def status(task_id: Optional[str] = None, _: None = Depends(verify_api_key)):
        task_id = task_id or app.state.job_store.client.get(app.state.job_store.key("latest:train"))
        return wrap_response(durable_status(app.state, task_id))

    @app.post("/v1/training/query_result")
    async def query(request: Request, _: None = Depends(verify_api_key)):
        body = await request.json()
        return wrap_response(query_training_results(app.state.job_store, body.get("task_id_list", [])))

    @app.get("/v1/training/artifact/{task_id}/{filename}")
    async def artifact(task_id: str, filename: str, _: None = Depends(verify_api_key)):
        entry = resolve_artifact_entry(app.state, task_id, filename)
        path = job_root(app.state, task_id) / "artifact" / filename
        if not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != entry["digest"]:
            raise HTTPException(409, "Validated artifact was modified")
        return FileResponse(path, media_type=ADAPTER_FILES[filename], filename=filename)

    @app.post("/v1/training/export")
    async def export(request: Request, _: None = Depends(verify_api_key)):
        body = await request.json()
        task_id = body.get("task_id")
        if not task_id:
            raise HTTPException(400, "Export requires an exact successful task_id")
        current = durable_status(app.state, task_id)
        artifact_data = (current.get("result") or {}).get("artifact")
        if current["status"] != "succeeded" or not artifact_data:
            raise HTTPException(409, "Training task has no validated artifact")
        return wrap_response({"task_id": task_id, "artifact": artifact_data})

    @app.post("/v1/training/load_tensor_info")
    async def tensor_info(request: Request, _: None = Depends(verify_api_key)):
        directory = Path((await request.json()).get("tensor_dir", ""))
        if not directory.is_dir() or not list(directory.glob("*.pt")):
            raise HTTPException(400, "No preprocessed tensors found")
        return wrap_response({"tensor_dir": str(directory), "num_samples": len(list(directory.glob("*.pt")))})


def register_dataset_jobs(app: Any, verify_api_key: Any, wrap_response: Any) -> None:
    async def submit(request: Request, operation: str, sync: bool = False):
        body = await request.json()
        builder = app.state.dataset_builder
        if builder is None:
            raise HTTPException(400, "No dataset loaded")
        model = body.get("model", TRAINING_MODELS[0])
        if model not in TRAINING_MODELS:
            raise HTTPException(400, "Dataset jobs require an exact supported XL model")
        if body.get("lm_model_path") and body["lm_model_path"] != os.getenv("ACESTEP_LM_MODEL_PATH", "acestep-5Hz-lm-4B"):
            raise HTTPException(400, "Labeling uses the configured existing LM")
        snapshot = {
            "operation": operation,
            "model": model,
            "samples": [s.to_dict() for s in builder.samples],
            "dataset_metadata": builder.metadata.to_dict(),
        }
        result = await admit_training(app.state, request, snapshot)
        if sync:
            record = await app.state.job_queue.wait(result["task_id"])
            if record.status == "failed":
                raise HTTPException(500, record.error)
            return wrap_response(record.result)
        return wrap_response(result)

    @app.post("/v1/dataset/auto_label")
    async def label(request: Request, _: None = Depends(verify_api_key)):
        return await submit(request, "label", True)

    @app.post("/v1/dataset/auto_label_async")
    async def label_async(request: Request, _: None = Depends(verify_api_key)):
        return await submit(request, "label")

    @app.post("/v1/dataset/preprocess")
    async def preprocess(request: Request, _: None = Depends(verify_api_key)):
        return await submit(request, "preprocess", True)

    @app.post("/v1/dataset/preprocess_async")
    async def preprocess_async(request: Request, _: None = Depends(verify_api_key)):
        return await submit(request, "preprocess")

    @app.get("/v1/dataset/auto_label_status/{task_id}")
    @app.get("/v1/dataset/preprocess_status/{task_id}")
    async def status(task_id: str, _: None = Depends(verify_api_key)):
        return wrap_response(durable_status(app.state, task_id))

    @app.get("/v1/dataset/auto_label_status")
    async def latest_label(_: None = Depends(verify_api_key)):
        task_id = app.state.job_store.client.get(app.state.job_store.key("latest:label"))
        return wrap_response(durable_status(app.state, task_id)) if task_id else wrap_response({"status": "idle", "task_id": None})

    @app.get("/v1/dataset/preprocess_status")
    async def latest_preprocess(_: None = Depends(verify_api_key)):
        task_id = app.state.job_store.client.get(app.state.job_store.key("latest:preprocess"))
        return wrap_response(durable_status(app.state, task_id)) if task_id else wrap_response({"status": "idle", "task_id": None})
