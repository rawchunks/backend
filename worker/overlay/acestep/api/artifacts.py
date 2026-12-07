"""Trained LoRA/LoKR adapter validation, manifest packaging, and R2 staging upload."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any

from acestep.api.adapters import r2_upload

ADAPTER_FILES = {
    "manifest.json": "application/json",
    "adapter_config.json": "application/json",
    "adapter_model.safetensors": "application/octet-stream",
    "lokr_weights.safetensors": "application/octet-stream",
}


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    os.replace(temporary, path)


def validate_lora(output: Path, rank: int, alpha: int) -> float:
    """Validate every paired factor and the effective B@A update on CPU."""
    import torch
    from safetensors.torch import load_file

    config = json.loads((output / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config.get("r") != rank or config.get("lora_alpha") != alpha:
        raise ValueError("Saved adapter configuration does not match the training job")
    if (
        config.get("bias", "none") != "none"
        or config.get("use_dora", False)
        or config.get("rank_pattern")
        or config.get("alpha_pattern")
    ):
        raise ValueError("Unsupported adapter configuration")
    weights = load_file(str(output / "adapter_model.safetensors"), device="cpu")
    if not weights:
        raise ValueError("Saved adapter is empty")
    pairs: dict[str, dict[str, Any]] = {}
    for key, tensor in weights.items():
        match = re.fullmatch(r"(.+)\.lora_([AB])(?:\.default)?\.weight", key)
        if not match or tensor.ndim != 2 or not tensor.is_floating_point() or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Invalid adapter tensor: {key}")
        pairs.setdefault(match[1], {})[match[2]] = tensor
    norm_squared = 0.0
    for name, pair in pairs.items():
        if set(pair) != {"A", "B"} or pair["A"].shape[0] != rank or pair["B"].shape[1] != rank:
            raise ValueError(f"Invalid LoRA factor pair: {name}")
        a, b = pair["A"].double(), pair["B"].double()
        # Chunked exact product avoids materializing an entire XL weight matrix.
        for chunk in b.split(64):
            update = chunk @ a
            if not bool(torch.isfinite(update).all()):
                raise ValueError("Nonfinite effective LoRA update")
            norm_squared += float(update.square().sum()) * (alpha / rank) ** 2
    norm = math.sqrt(norm_squared)
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Saved LoRA has zero effective B@A update")
    return norm


def validate_lokr(trainer: Any, output: Path) -> float:
    """Require saved finite weights and a nonzero effective LyCORIS diff."""
    import torch
    from safetensors.torch import load_file

    weights = load_file(str(output / "lokr_weights.safetensors"), device="cpu")
    if not weights or any(not bool(torch.isfinite(t).all()) for t in weights.values()):
        raise ValueError("Invalid saved LoKR weights")
    network = getattr(trainer.module, "lycoris_net", None)
    modules = getattr(network, "loras", [])
    norm_squared = 0.0
    for module in modules:
        diff = module.get_diff_weight()
        diff = diff[0] if isinstance(diff, tuple) else diff
        if not torch.is_tensor(diff) or not bool(torch.isfinite(diff).all()):
            raise ValueError("Invalid effective LoKR update")
        norm_squared += float(diff.double().square().sum())
    norm = math.sqrt(norm_squared)
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Saved LoKR has zero effective update")
    return norm


def make_artifact(
    state: Any,
    task_id: str,
    request: dict[str, Any],
    output: Path,
    metrics: dict[str, Any],
    *,
    adapter_type: str = "lora",
) -> dict[str, Any]:
    filename = "adapter_model.safetensors" if adapter_type == "lora" else "lokr_weights.safetensors"
    names = ("adapter_config.json", filename)
    files = []
    for name in names:
        raw = (output / name).read_bytes()
        entry: dict[str, Any] = {
            "filename": name,
            "digest": hashlib.sha256(raw).hexdigest(),
            "content_type": ADAPTER_FILES[name],
        }
        r2_key = f"staging/{task_id}/{name}"
        r2_url = r2_upload(r2_key, raw, ADAPTER_FILES[name])
        if r2_url:
            entry["r2_key"] = r2_key
            entry["r2_url"] = r2_url
        files.append(entry)
    manifest_files = [
        {"filename": f["filename"], "digest": f["digest"], "content_type": f["content_type"]}
        for f in files
    ]
    trigger_tag = metrics.get("trigger_tag")
    manifest = {
        "schema_version": 1,
        "task_id": task_id,
        "model": request["model"],
        "checkpoint_fingerprint": request["checkpoint_fingerprint"],
        "adapter_type": adapter_type,
        "training_config": request["training_config"],
        "files": manifest_files,
        "metrics": metrics,
        **({"trigger_tag": trigger_tag} if isinstance(trigger_tag, str) and trigger_tag.strip() else {}),
    }
    write_json(output / "manifest.json", manifest)
    manifest_raw = (output / "manifest.json").read_bytes()
    digest = hashlib.sha256(manifest_raw).hexdigest()
    manifest_entry: dict[str, Any] = {
        "filename": "manifest.json",
        "digest": digest,
        "content_type": "application/json",
    }
    manifest_r2_key = f"staging/{task_id}/manifest.json"
    manifest_r2_url = r2_upload(manifest_r2_key, manifest_raw, "application/json")
    if manifest_r2_url:
        manifest_entry["r2_key"] = manifest_r2_key
        manifest_entry["r2_url"] = manifest_r2_url
    return {
        "files": files + [manifest_entry],
        "manifest": "manifest.json",
        "digest": digest,
        "checkpoint_fingerprint": request["checkpoint_fingerprint"],
        "metrics": metrics,
    }
