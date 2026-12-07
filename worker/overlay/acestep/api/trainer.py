"""Durable training, labeling, and preprocessing job execution on the GPU gate."""
from __future__ import annotations

import asyncio
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Optional

from acestep.api.artifacts import make_artifact, validate_lokr, validate_lora, write_json
from acestep.api.audio import (
    _deterministic_trigger_tag,
    _purge_training_scratch,
    _slice_vocal_chunks,
    _sweep_stale_training_roots,
    decode_audio,
)
from acestep.api.gpu import run_gpu
from acestep.api.net import download_url
from acestep.api.role import role
from acestep.api.training import job_root


def _progress(store: Any, task_id: str, *, stage: str, step: int = 0, total_steps: int = 0, loss: Any = None, progress: float = 0.02) -> None:
    store._update(
        task_id,
        {
            "stage": stage,
            "step": step,
            "total_steps": total_steps,
            "loss": loss,
            "progress": progress,
        },
    )


def _cancelled(store: Any, task_id: str) -> bool:
    return bool(store.client.hget(store.key("cancellations"), task_id))


def _check_cancel(store: Any, task_id: str) -> None:
    if _cancelled(store, task_id):
        raise RuntimeError("Training cancelled")


async def download_source(url: str, destination: Path) -> None:
    def _fetch() -> None:
        try:
            destination.unlink()
        except FileNotFoundError:
            pass
        download_url(
            url,
            destination,
            max_bytes=256 * 1024 * 1024,
            timeout=300.0,
            require_audio_mime=False,
            require_nonempty=True,
        )

    await asyncio.to_thread(_fetch)


def _merge_metadata(explicit: dict, generated: dict) -> dict:
    result = dict(explicit)
    aliases = {"genres": "genre", "vocal_language": "language"}
    for key, value in generated.items():
        key = aliases.get(key, key)
        if result.get(key) in (None, "") and value not in (None, ""):
            result[key] = value
    # Raw, bracketed user lyrics are the training text, without LM formatting.
    if explicit.get("raw_lyrics"):
        result["lyrics"] = explicit["raw_lyrics"]
    elif explicit.get("lyrics"):
        result["lyrics"] = explicit["lyrics"]
    if "is_instrumental" in explicit:
        result["is_instrumental"] = explicit["is_instrumental"]
    if (
        explicit.get("is_instrumental") is False
        and not (explicit.get("raw_lyrics") or explicit.get("lyrics"))
        and str(result.get("lyrics", "")).strip().casefold() == "[instrumental]"
    ):
        raise RuntimeError("Vocal sample labeling returned only [Instrumental]; no vocal transcription was produced")
    return result


def label_samples(state: Any, samples: list[dict], model: str, store: Any, task_id: str) -> list[dict]:
    """Load only the chosen encoder and existing LM; fill missing metadata."""
    _check_cancel(store, task_id)
    needs = [
        s
        for s in samples
        if any(s.get(k) in (None, "") for k in ("caption", "bpm", "keyscale", "timesignature"))
        or (not s.get("is_instrumental", False) and not (s.get("raw_lyrics") or s.get("lyrics")))
    ]
    if not needs:
        return [_merge_metadata(s, {}) for s in samples]
    from acestep.handler import AceStepHandler
    from acestep.llm_inference import LLMHandler

    handler, llm = AceStepHandler(), LLMHandler()
    try:
        from acestep.training.loader import _is_flash_attention_available

        use_fa = _is_flash_attention_available("cuda")
        _, ok = handler.initialize_service(
            project_root=str(Path(__file__).resolve().parents[2]),
            config_path=model,
            device="cuda",
            use_flash_attention=use_fa,
            compile_model=False,
            offload_to_cpu=False,
            offload_dit_to_cpu=True,
        )
        if not ok:
            raise RuntimeError("Exact XL model failed to load for sample labeling")
        # Decoder is unused by audio-code understanding and stays off the GPU.
        handler.model.decoder = None
        handler.text_encoder = None
        handler.model.to("cuda")
        handler.offload_dit_to_cpu = False
        # Bypass the generation loader's amplitude clamp for training samples.
        from acestep.training.dataset_builder_modules.preprocess_audio import load_audio_stereo

        handler.process_src_audio = lambda file: load_audio_stereo(file, 48000, 240)[0]
        lm_name = os.getenv("ACESTEP_LM_MODEL_PATH", "acestep-5Hz-lm-4B")
        status, ok = llm.initialize(
            checkpoint_dir=state._checkpoint_dir,
            lm_model_path=lm_name,
            backend=os.getenv("ACESTEP_LM_BACKEND", "pt"),
            device="cuda",
            offload_to_cpu=False,
            dtype=None,
        )
        if not ok:
            raise RuntimeError(f"Existing LM failed to initialize: {status}")
        merged = []
        for i, sample in enumerate(samples):
            _check_cancel(store, task_id)
            generated = {}
            if sample in needs:
                codes = handler.convert_src_audio_to_codes(sample["audio_path"])
                if not codes or codes.startswith("❌"):
                    raise RuntimeError("Sample audio-code encoding failed")
                generated, status = llm.understand_audio_from_codes(
                    audio_codes=codes, temperature=0.7, use_constrained_decoding=True
                )
                if not generated:
                    raise RuntimeError(f"Sample labeling failed: {status}")
            current = _merge_metadata(sample, generated)
            if not current.get("is_instrumental", False) and not current.get("lyrics"):
                raise RuntimeError("Vocal sample has no lyrics after labeling")
            current["labeled"] = True
            merged.append(current)
            _progress(
                store,
                task_id,
                stage="labeling",
                step=i + 1,
                total_steps=len(samples),
                progress=0.05 + 0.1 * (i + 1) / len(samples),
            )
        return merged
    finally:
        if getattr(llm, "llm_initialized", False):
            llm.unload()
        for name in ("model", "vae", "text_encoder"):
            component = getattr(handler, name, None)
            if component is not None and hasattr(component, "to"):
                component.to("cpu")
            setattr(handler, name, None)
        import gc
        import torch

        del handler, llm
        gc.collect()
        torch.cuda.empty_cache()


def consume_updates(trainer: Any, cancellation: dict, store: Any, task_id: str) -> tuple[int, float]:
    completed, step, loss, total_steps = False, 0, None, 0
    for update in trainer.train(training_state=cancellation):
        if _cancelled(store, task_id):
            cancellation["should_stop"] = True
        kind = getattr(update, "kind", None)
        if hasattr(update, "step"):
            current_step, current_loss, message = int(update.step), float(update.loss), str(update.msg)
        else:
            current_step, current_loss, message = int(update[0]), float(update[1]), str(update[2])
        if kind == "fail":
            raise RuntimeError(message)
        if not math.isfinite(current_loss):
            raise RuntimeError("Training produced nonfinite loss")
        if cancellation.get("should_stop"):
            raise RuntimeError("Training cancelled")
        if kind in ("step", "epoch", "complete"):
            if current_step < step:
                raise RuntimeError("Optimizer step regressed")
            step, loss = current_step, current_loss
            total_steps = max(
                total_steps,
                int(getattr(update, "steps_per_epoch", 0) or 0) * trainer.training_config.max_epochs,
            )
            _progress(
                store,
                task_id,
                stage="training",
                step=step,
                total_steps=max(total_steps, step),
                loss=loss,
                progress=min(0.9, 0.2 + 0.7 * step / max(total_steps, step, 1)),
            )
        if kind == "complete":
            completed = True
    if not completed or step <= 0 or loss is None:
        raise RuntimeError("Training did not complete positive optimizer steps")
    return step, loss


def _estimate_tensor_audio_seconds(tensor_dir: Path) -> float:
    import torch

    total_sec = 0.0
    for pt_file in sorted(tensor_dir.glob("*.pt")):
        try:
            data = torch.load(str(pt_file), map_location="cpu", weights_only=True)
            tl = data.get("target_latents")
            if tl is not None and hasattr(tl, "shape") and len(tl.shape) >= 1:
                total_sec += float(tl.shape[0]) / 25.0
        except Exception:
            pass
    return total_sec


def _train_blocking(
    state: Any,
    store: Any,
    task_id: str,
    request: dict[str, Any],
    tensor_dir: str,
    trigger_tag: Optional[str] = None,
) -> dict[str, Any]:
    from acestep.training.engine import AdapterLoKRConfig, AdapterLoRAConfig, AdapterTrainer, AdapterTrainingConfig
    from acestep.training.loader import load_decoder_for_training

    cfg = request["training_config"]
    output_root = job_root(state, task_id)
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=output_root))
    model = None
    trainer = None
    try:
        _check_cancel(store, task_id)
        variant = "xl_sft"
        model = load_decoder_for_training(state._checkpoint_dir, variant, "cuda", "bf16")
        num_tensors = len(list(Path(tensor_dir).glob("*.pt")))
        total_audio_sec = _estimate_tensor_audio_seconds(Path(tensor_dir))
        grad_accum = max(1, int(cfg["gradient_accumulation"]))
        batch_size = max(1, int(cfg["train_batch_size"]))
        steps_per_epoch = max(1, math.ceil(math.ceil(max(1, num_tensors) / batch_size) / grad_accum))
        raw_target = cfg.get("target_steps")
        target_steps = int(raw_target) if raw_target else max(220, min(1200, num_tensors * 25))
        effective_epochs = max(1, math.ceil(target_steps / steps_per_epoch))
        warmup_steps = max(10, int(round(0.10 * target_steps)))
        requested_rank = int(cfg["lora_rank"])
        requested_alpha = int(cfg["lora_alpha"])
        if total_audio_sec > 0.0 and total_audio_sec < 480.0 and requested_rank >= 32:
            effective_rank = 16
            effective_alpha = min(requested_alpha, 16)
        else:
            effective_rank = requested_rank
            effective_alpha = requested_alpha
        config = AdapterTrainingConfig(
            dataset_dir=tensor_dir,
            model_variant=variant,
            checkpoint_dir=state._checkpoint_dir,
            device="cuda",
            precision="bf16",
            output_dir=str(attempt),
            learning_rate=cfg["learning_rate"],
            batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            max_epochs=effective_epochs,
            save_every_n_epochs=cfg["save_every_n_epochs"],
            seed=cfg["training_seed"],
            gradient_checkpointing=True,
            num_workers=0,
            persistent_workers=False,
            pin_memory=False,
            log_every=1,
            warmup_steps=warmup_steps,
            cfg_ratio=float(cfg.get("cfg_ratio", 0.15)),
            snr_gamma=float(cfg.get("snr_gamma", 5.0)),
            timestep_mu=cfg["timestep_mu"],
            timestep_sigma=cfg["timestep_sigma"],
            data_proportion=cfg["data_proportion"],
            adapter_type=request.get("adapter_type", "lora"),
        )
        adapter = (
            AdapterLoKRConfig(**request["lokr_config"])
            if config.adapter_type == "lokr"
            else AdapterLoRAConfig(r=effective_rank, alpha=effective_alpha, dropout=cfg["lora_dropout"])
        )
        trainer = AdapterTrainer(model, adapter, config)
        steps, loss = consume_updates(trainer, {"should_stop": False}, store, task_id)
        _check_cancel(store, task_id)
        final = attempt / "final"
        if config.adapter_type == "lora":
            norm = validate_lora(final, effective_rank, effective_alpha)
        else:
            norm = validate_lokr(trainer, final)
            write_json(final / "adapter_config.json", {"adapter_type": "lokr", "lokr_config": request["lokr_config"]})
        metrics = {
            "optimizer_steps": steps,
            "final_loss": loss,
            "effective_update_norm": norm,
            "num_chunks": num_tensors,
            "effective_rank": effective_rank,
            "effective_alpha": effective_alpha,
            **({"trigger_tag": trigger_tag} if isinstance(trigger_tag, str) and trigger_tag.strip() else {}),
        }
        artifact = make_artifact(state, task_id, request, final, metrics, adapter_type=config.adapter_type)
        # Only this validated attempt can become the task's served artifact.
        served = output_root / "artifact"
        if served.exists():
            shutil.rmtree(served)
        os.replace(final, served)
        return {"artifact": artifact, "metrics": metrics}
    finally:
        if trainer is not None:
            trainer.module = None
            trainer.model = None
        if model is not None:
            model.to("cpu")
        import gc
        import torch

        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        shutil.rmtree(attempt, ignore_errors=True)


async def execute_training_job(state: Any, store: Any, task_id: str, request: dict[str, Any]) -> None:
    """Execute durable train/label/preprocess input within the shared worker."""
    if getattr(state, "role", role()) != "training":
        raise RuntimeError("Training jobs require the training role")
    store.mark_running(task_id)
    _progress(store, task_id, stage="running", progress=0.01)
    _sweep_stale_training_roots(Path(state.training_artifact_root), keep_task_id=task_id)
    root = job_root(state, task_id)
    root.mkdir(parents=True, exist_ok=True)
    _check_cancel(store, task_id)
    operation = request.get("operation", "train")
    samples = request.get("samples")
    trigger_tag: Optional[str] = None
    try:
        if request.get("source_audio_url"):
            _progress(store, task_id, stage="downloading")
            source = root / "source.audio"
            await download_source(request["source_audio_url"], source)
            _check_cancel(store, task_id)
            decoded = root / "source.wav"
            duration = await asyncio.to_thread(decode_audio, source, decoded)
            mix_decoded: Optional[Path] = None
            if request.get("mix_audio_url"):
                mix_source = root / "mix.audio"
                await download_source(request["mix_audio_url"], mix_source)
                _check_cancel(store, task_id)
                mix_decoded = root / "mix.wav"
                await asyncio.to_thread(decode_audio, mix_source, mix_decoded)
            explicit = dict(request.get("sample_metadata", {}))
            explicit.setdefault("is_instrumental", False)
            trigger_tag = _deterministic_trigger_tag(task_id, explicit)
            samples = await asyncio.to_thread(
                _slice_vocal_chunks,
                decoded,
                root / "chunks",
                duration,
                explicit,
                task_id,
                mix_decoded,
            )
        if samples is not None:
            if not samples:
                raise RuntimeError("Dataset is empty")
            if not request.get("source_audio_url"):
                normalized = []
                for index, sample in enumerate(samples):
                    source_path = Path(sample["audio_path"])
                    if not source_path.is_file():
                        raise RuntimeError("Dataset source audio is missing")
                    destination = root / f"sample-{index}.wav"
                    duration = await asyncio.to_thread(decode_audio, source_path, destination)
                    normalized.append(
                        {**sample, "audio_path": str(destination), "filename": destination.name, "duration": duration}
                    )
                samples = normalized
            _progress(store, task_id, stage="labeling", total_steps=len(samples), progress=0.05)
            samples = await run_gpu(state, label_samples, state, samples, request["model"], store, task_id)
            _check_cancel(store, task_id)
            dataset = root / "dataset.json"
            metadata = dict(request.get("dataset_metadata", {"name": task_id, "all_instrumental": False}))
            metadata["genre_ratio"] = 0
            metadata.setdefault("tag_position", "prepend")
            if trigger_tag:
                metadata["custom_tag"] = trigger_tag
            write_json(dataset, {"metadata": metadata, "samples": samples})
            _check_cancel(store, task_id)
            if operation == "label":
                result = {"samples": samples, "labeled_count": len(samples), "dataset_json": str(dataset)}
                builder = getattr(state, "dataset_builder", None)
                if builder is not None and [s.to_dict() for s in builder.samples] == request["samples"]:
                    from acestep.training.dataset_builder import AudioSample

                    updated_samples = [AudioSample.from_dict(sample) for sample in samples]
                    _check_cancel(store, task_id)
                    builder.samples = updated_samples
                    state.dataset_json_path = str(dataset)
                _check_cancel(store, task_id)
                store.mark_succeeded(task_id, result)
                return
            from acestep.training.preprocess import preprocess_audio_files

            tensor_dir = root / "tensors"
            # A recovered attempt rebuilds from its admitted audio instead of
            # treating partial or completed tensor files as a completed phase.
            if tensor_dir.exists():
                await asyncio.to_thread(shutil.rmtree, tensor_dir)
            _progress(store, task_id, stage="preprocessing", progress=0.15)

            def preprocess():
                _check_cancel(store, task_id)
                result = preprocess_audio_files(
                    audio_dir=None,
                    output_dir=str(tensor_dir),
                    checkpoint_dir=state._checkpoint_dir,
                    variant="xl_sft",
                    max_duration=240,
                    dataset_json=str(dataset),
                    device="cuda",
                    precision="bf16",
                    cancel_check=lambda: _cancelled(store, task_id),
                    progress_callback=lambda current, total, msg: _progress(
                        store,
                        task_id,
                        stage="preprocessing",
                        step=current,
                        total_steps=total,
                        progress=0.15 + 0.05 * current / max(total, 1),
                    ),
                )
                _check_cancel(store, task_id)
                if result.get("failed") or result.get("processed") != len(samples):
                    raise RuntimeError(f"Dataset preprocessing failed: {result}")
                return result

            processed = await run_gpu(state, preprocess)
            if operation == "preprocess":
                _check_cancel(store, task_id)
                store.mark_succeeded(task_id, {**processed, "tensor_dir": str(tensor_dir)})
                return
        else:
            # Copy durable admitted tensor bytes into the job root before training.
            tensor_dir = root / "tensors"
            snapshot = root / "input-tensors"
            source = Path(request.get("tensor_snapshot_dir") or request["tensor_dir"])
            if not snapshot.exists():
                await asyncio.to_thread(shutil.copytree, source, snapshot)
            if tensor_dir.exists():
                await asyncio.to_thread(shutil.rmtree, tensor_dir)
            await asyncio.to_thread(shutil.copytree, snapshot, tensor_dir)
        _check_cancel(store, task_id)
        if not tensor_dir.is_dir() or not list(tensor_dir.glob("*.pt")):
            raise RuntimeError("No preprocessed tensor files found")
        result = await run_gpu(state, _train_blocking, state, store, task_id, request, str(tensor_dir), trigger_tag)
        _check_cancel(store, task_id)
        store.mark_succeeded(task_id, result)
    finally:
        if operation == "train":
            await asyncio.to_thread(_purge_training_scratch, root)
