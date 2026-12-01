"""Self-contained flow-matching PEFT LoRA / LoKR adapter trainer with exact remainder gradient scaling."""

from __future__ import annotations

import logging
import math
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from acestep.training.data_module import PreprocessedDataModule
from acestep.training.lokr_utils import check_lycoris_available, inject_lokr_into_dit
from acestep.training.lora_injection import inject_lora_into_dit
from acestep.training.lora_utils import check_peft_available

logger = logging.getLogger(__name__)


@dataclass
class AdapterLoRAConfig:
    r: int = 32
    alpha: int = 32
    dropout: float = 0.08
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    bias: str = "none"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AdapterLoKRConfig:
    linear_dim: int = 32
    linear_alpha: int = 32
    factor: int = -1
    decompose_both: bool = False
    use_tucker: bool = False
    use_scalar: bool = False
    weight_decompose: bool = True
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AdapterTrainingConfig:
    dataset_dir: str = ""
    model_variant: str = "xl_sft"
    checkpoint_dir: str = ""
    device: str = "cuda"
    precision: str = "bf16"
    output_dir: str = ""
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    batch_size: int = 1
    gradient_accumulation_steps: int = 2
    max_epochs: int = 60
    save_every_n_epochs: int = 20
    seed: int = 42
    gradient_checkpointing: bool = True
    num_workers: int = 0
    persistent_workers: bool = False
    pin_memory: bool = False
    pin_memory_device: str = ""
    prefetch_factor: Optional[int] = None
    log_every: int = 1
    warmup_steps: int = 30
    cfg_ratio: float = 0.15
    snr_gamma: float = 5.0
    lm_context_ratio: float = 0.5
    timestep_mu: float = -0.4
    timestep_sigma: float = 1.0
    data_proportion: float = 0.5
    adapter_type: str = "lora"


@dataclass
class TrainingUpdate:
    step: int
    loss: float
    msg: str
    kind: str = "step"
    epoch: int = 0
    max_epochs: int = 0
    lr: float = 0.0
    steps_per_epoch: int = 0
    epoch_time: float = 0.0
    checkpoint_path: str = ""


AdapterConfig = Union[AdapterLoRAConfig, AdapterLoKRConfig]


def sample_timesteps(
    batch_size: int,
    device: torch.device | str,
    dtype: torch.dtype,
    data_proportion: float = 0.5,
    timestep_mu: float = -0.4,
    timestep_sigma: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single continuous logit-normal flow-matching timestep draw (r = t).

    Avoids max(t1, t2) squared-CDF skew so low-noise vocal timbre/formant
    timesteps (t <= 0.25) receive their full logit-normal probability mass.
    """
    t = torch.sigmoid(
        torch.randn((batch_size,), device=device, dtype=torch.float32) * timestep_sigma + timestep_mu
    ).to(dtype=dtype)
    return t, t


def compute_min_snr_weights(t: torch.Tensor, snr_gamma: float = 5.0) -> torch.Tensor:
    """Flow-matching Min-SNR-gamma weights in (0, 1] using SNR(t) = ((1 - t) / t)^2."""
    if snr_gamma <= 0.0:
        return torch.ones_like(t, dtype=torch.float32)
    t_f32 = t.float().clamp(min=1e-4, max=1.0 - 1e-4)
    snr = ((1.0 - t_f32) / t_f32).pow(2)
    clipped = torch.minimum(snr, torch.full_like(snr, float(snr_gamma)))
    return (clipped + 1.0) / (snr + 1.0)


def apply_cfg_dropout(
    encoder_hidden_states: torch.Tensor,
    null_condition_emb: torch.Tensor,
    cfg_ratio: float = 0.15,
) -> torch.Tensor:
    bsz = encoder_hidden_states.shape[0]
    mask = (torch.rand((bsz,), device=encoder_hidden_states.device, dtype=encoder_hidden_states.dtype) >= cfg_ratio).view(-1, 1, 1)
    return torch.where(mask, encoder_hidden_states, null_condition_emb.expand_as(encoder_hidden_states))


def _compute_dtype(device_type: str, precision: str) -> torch.dtype:
    if precision == "fp32":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    return torch.bfloat16 if device_type == "cuda" else torch.float32


def _enable_gradient_checkpointing(decoder: nn.Module) -> bool:
    candidates = [decoder]
    base = getattr(decoder, "base_model", None)
    if base is not None:
        candidates.append(base)
        inner = getattr(base, "model", None)
        if inner is not None:
            candidates.append(inner)
    for mod in candidates:
        if hasattr(mod, "gradient_checkpointing_enable"):
            try:
                mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                return True
            except TypeError:
                mod.gradient_checkpointing_enable()
                return True
            except Exception:
                pass
        if hasattr(mod, "gradient_checkpointing"):
            try:
                mod.gradient_checkpointing = True
                return True
            except Exception:
                pass
    return False


def _offload_non_decoder(model: nn.Module) -> None:
    for attr in ("encoder", "text_encoder", "tokenizer", "lyric_encoder", "timbre_encoder"):
        sub = getattr(model, attr, None)
        if sub is not None and hasattr(sub, "to"):
            try:
                sub.to("cpu")
            except Exception:
                pass


class FlowMatchingAdapterModule(nn.Module):
    """Per-step flow-matching LoRA/LoKR training step with continuous timesteps & CFG dropout."""

    def __init__(
        self,
        model: nn.Module,
        adapter_config: AdapterConfig,
        training_config: AdapterTrainingConfig,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.device = device
        self.device_type = device.type
        self.dtype = dtype
        self.training_config = training_config
        self.adapter_config = adapter_config
        self.adapter_type = training_config.adapter_type
        self.lycoris_net: Any = None
        self.last_training_loss: float = 0.0

        self._cfg_ratio = float(training_config.cfg_ratio)
        self._snr_gamma = float(getattr(training_config, "snr_gamma", 5.0))
        self._lm_context_ratio = float(getattr(training_config, "lm_context_ratio", 0.5))
        self._timestep_mu = float(training_config.timestep_mu)
        self._timestep_sigma = float(training_config.timestep_sigma)
        self._data_proportion = float(training_config.data_proportion)

        null_emb = getattr(model, "null_condition_emb", None)
        self._null_cond_emb = null_emb.detach().to(device=device, dtype=dtype) if torch.is_tensor(null_emb) else None

        if self.adapter_type == "lokr":
            if not check_lycoris_available():
                raise RuntimeError("LyCORIS is required for LoKR training")
            self.model, self.lycoris_net, self.adapter_info = inject_lokr_into_dit(model, adapter_config)
            self.model = self.model.to(device)
        else:
            if not check_peft_available():
                raise RuntimeError("PEFT is required for LoRA training")
            self.model, self.adapter_info = inject_lora_into_dit(model, adapter_config)
            self.model = self.model.to(device)

        _offload_non_decoder(self.model)
        self.force_input_grads = False
        if training_config.gradient_checkpointing:
            self.force_input_grads = _enable_gradient_checkpointing(self.model.decoder)

        self.model.decoder.train()

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.model.decoder.parameters() if p.requires_grad]

    def training_step(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        ctx = torch.autocast(device_type=self.device_type, dtype=self.dtype) if self.device_type == "cuda" and self.dtype != torch.float32 else nullcontext()
        with ctx:
            target_latents = batch["target_latents"].to(self.device, dtype=self.dtype)
            attention_mask = batch["attention_mask"].to(self.device, dtype=self.dtype)
            encoder_hidden_states = batch["encoder_hidden_states"].to(self.device, dtype=self.dtype)
            encoder_attention_mask = batch["encoder_attention_mask"].to(self.device, dtype=self.dtype)
            context_latents = batch["context_latents"].to(self.device, dtype=self.dtype)
            lm_context_latents = batch.get("lm_context_latents")
            bsz = target_latents.shape[0]
            if (
                lm_context_latents is not None
                and self._lm_context_ratio > 0.0
                and lm_context_latents.shape == context_latents.shape
            ):
                lm_ctx = lm_context_latents.to(self.device, dtype=self.dtype)
                use_lm_ctx = (torch.rand((bsz,), device=self.device) < self._lm_context_ratio).view(-1, 1, 1)
                context_latents = torch.where(use_lm_ctx, lm_ctx, context_latents)

            if self._null_cond_emb is not None and self._cfg_ratio > 0.0:
                encoder_hidden_states = apply_cfg_dropout(encoder_hidden_states, self._null_cond_emb, self._cfg_ratio)

            x1 = torch.randn_like(target_latents)
            x0 = target_latents
            t, r = sample_timesteps(
                batch_size=bsz,
                device=self.device,
                dtype=self.dtype,
                data_proportion=self._data_proportion,
                timestep_mu=self._timestep_mu,
                timestep_sigma=self._timestep_sigma,
            )
            t_ = t.unsqueeze(-1).unsqueeze(-1)
            xt = t_ * x1 + (1.0 - t_) * x0
            if self.force_input_grads:
                xt = xt.requires_grad_(True)

            decoder_outputs = self.model.decoder(
                hidden_states=xt,
                timestep=t,
                timestep_r=r,
                attention_mask=attention_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                context_latents=context_latents,
            )
            flow = x1 - x0
            per_elem = F.mse_loss(decoder_outputs[0].float(), flow.float(), reduction="none")
            frame_mask = attention_mask.float().unsqueeze(-1)
            denom = (frame_mask.sum(dim=(1, 2)) * per_elem.shape[-1]).clamp(min=1.0)
            per_sample = (per_elem * frame_mask).sum(dim=(1, 2)) / denom
            weights = compute_min_snr_weights(t, self._snr_gamma)
            loss = (per_sample * weights).mean()

        loss = loss.float()
        self.last_training_loss = float(loss.item())
        return loss


def _build_dual_context_loader(
    sample_paths: List[str],
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> torch.utils.data.DataLoader:
    """DataLoader preserving optional dual-regime ``lm_context_latents`` alongside ``context_latents``."""

    class _DualDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(sample_paths)

        def __getitem__(self, idx: int) -> Dict[str, Any]:
            data = torch.load(sample_paths[idx], map_location="cpu", weights_only=True)
            item: Dict[str, Any] = {
                "target_latents": data["target_latents"],
                "attention_mask": data["attention_mask"],
                "encoder_hidden_states": data["encoder_hidden_states"],
                "encoder_attention_mask": data["encoder_attention_mask"],
                "context_latents": data["context_latents"],
                "metadata": data.get("metadata", {}),
            }
            if "lm_context_latents" in data and data["lm_context_latents"] is not None:
                item["lm_context_latents"] = data["lm_context_latents"]
            return item

    def _pad_1d(t: torch.Tensor, target: int) -> torch.Tensor:
        if t.shape[0] >= target:
            return t
        return torch.cat([t, t.new_zeros(target - t.shape[0])], dim=0)

    def _pad_2d(t: torch.Tensor, target: int) -> torch.Tensor:
        if t.shape[0] >= target:
            return t
        return torch.cat([t, t.new_zeros(target - t.shape[0], t.shape[1])], dim=0)

    def _collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_t = max(s["target_latents"].shape[0] for s in batch)
        max_l = max(s["encoder_hidden_states"].shape[0] for s in batch)
        out: Dict[str, Any] = {
            "target_latents": torch.stack([_pad_2d(s["target_latents"], max_t) for s in batch]),
            "attention_mask": torch.stack([_pad_1d(s["attention_mask"], max_t) for s in batch]),
            "context_latents": torch.stack([_pad_2d(s["context_latents"], max_t) for s in batch]),
            "encoder_hidden_states": torch.stack([_pad_2d(s["encoder_hidden_states"], max_l) for s in batch]),
            "encoder_attention_mask": torch.stack([_pad_1d(s["encoder_attention_mask"], max_l) for s in batch]),
            "metadata": [s["metadata"] for s in batch],
        }
        if all("lm_context_latents" in s for s in batch):
            out["lm_context_latents"] = torch.stack([_pad_2d(s["lm_context_latents"], max_t) for s in batch])
        return out

    return torch.utils.data.DataLoader(
        _DualDataset(),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=_collate,
    )


def _build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(1, int(total_steps))
    warmup = max(0, min(int(warmup_steps), total - 1))

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class AdapterTrainer:
    """Flow-matching PEFT LoRA / LoKR trainer with exact remainder gradient scaling."""

    def __init__(
        self,
        model: nn.Module,
        adapter_config: AdapterConfig,
        training_config: AdapterTrainingConfig,
    ):
        self.model = model
        self.adapter_config = adapter_config
        self.training_config = training_config
        self.adapter_type = training_config.adapter_type
        self.module: Optional[FlowMatchingAdapterModule] = None
        self.is_training = False

    def _save_final(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        assert self.module is not None
        from safetensors.torch import load_file, save_file
        if self.adapter_type == "lokr":
            weights = {
                k: (v.detach().to(torch.bfloat16).cpu().contiguous() if v.is_floating_point() and v.dtype == torch.float32 else v.detach().cpu().contiguous())
                for k, v in self.module.lycoris_net.state_dict().items()
            }
            save_file(weights, str(output_dir / "lokr_weights.safetensors"))
        else:
            self.module.model.decoder.save_pretrained(str(output_dir), safe_serialization=True)
            sf_path = output_dir / "adapter_model.safetensors"
            if sf_path.is_file():
                raw = load_file(str(sf_path), device="cpu")
                casted = {
                    k: (v.to(torch.bfloat16).contiguous() if v.is_floating_point() and v.dtype == torch.float32 else v.contiguous())
                    for k, v in raw.items()
                }
                save_file(casted, str(sf_path))

    def train(
        self,
        training_state: Optional[Dict[str, Any]] = None,
    ) -> Generator[TrainingUpdate, None, None]:
        self.is_training = True
        cfg = self.training_config
        try:
            ds_dir = Path(cfg.dataset_dir)
            if not ds_dir.is_dir():
                yield TrainingUpdate(0, 0.0, f"[FAIL] Dataset directory not found: {ds_dir}", kind="fail")
                return

            torch.manual_seed(cfg.seed)
            random.seed(cfg.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(cfg.seed)

            device = torch.device(cfg.device)
            dtype = _compute_dtype(device.type, cfg.precision)

            self.module = FlowMatchingAdapterModule(
                model=self.model,
                adapter_config=self.adapter_config,
                training_config=cfg,
                device=device,
                dtype=dtype,
            )

            num_workers = 0 if sys.platform == "win32" else cfg.num_workers
            data_module = PreprocessedDataModule(
                tensor_dir=cfg.dataset_dir,
                batch_size=cfg.batch_size,
                num_workers=num_workers,
                pin_memory=cfg.pin_memory,
                prefetch_factor=cfg.prefetch_factor if num_workers > 0 else None,
                persistent_workers=cfg.persistent_workers if num_workers > 0 else False,
                pin_memory_device=cfg.pin_memory_device,
            )
            data_module.setup("fit")
            if len(data_module.train_dataset) == 0:
                yield TrainingUpdate(0, 0.0, "[FAIL] No valid samples found in dataset directory", kind="fail")
                return

            train_loader = _build_dual_context_loader(
                data_module.train_dataset.valid_paths,
                batch_size=cfg.batch_size,
                num_workers=num_workers,
                pin_memory=cfg.pin_memory,
            )
            grad_accum = max(1, int(cfg.gradient_accumulation_steps))
            steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
            total_steps = steps_per_epoch * cfg.max_epochs

            params = self.module.trainable_parameters()
            if not params:
                yield TrainingUpdate(0, 0.0, "[FAIL] No trainable adapter parameters found", kind="fail")
                return

            optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
            scheduler = _build_cosine_warmup_scheduler(optimizer, cfg.warmup_steps, total_steps)

            output_dir = Path(cfg.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            global_step = 0
            last_loss = 0.0
            optimizer.zero_grad(set_to_none=True)

            for epoch in range(cfg.max_epochs):
                if training_state and training_state.get("should_stop"):
                    break
                epoch_start = time.time()
                epoch_loss = 0.0
                num_updates = 0
                accumulated_loss = 0.0
                accumulation_step = 0

                for batch in train_loader:
                    if training_state and training_state.get("should_stop"):
                        break

                    loss = self.module.training_step(batch)
                    if not torch.isfinite(loss):
                        yield TrainingUpdate(global_step, float(loss.item()), "[FAIL] Nonfinite training loss", kind="fail")
                        return

                    scaled_loss = loss / grad_accum
                    scaled_loss.backward()
                    accumulated_loss += float(scaled_loss.item())
                    accumulation_step += 1

                    if accumulation_step >= grad_accum:
                        torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)

                        global_step += 1
                        avg_loss = accumulated_loss
                        last_loss = avg_loss
                        lr_val = scheduler.get_last_lr()[0]
                        if global_step % max(1, cfg.log_every) == 0:
                            yield TrainingUpdate(
                                step=global_step,
                                loss=avg_loss,
                                msg=f"Epoch {epoch + 1}/{cfg.max_epochs}, Step {global_step}, Loss: {avg_loss:.4f}",
                                kind="step",
                                epoch=epoch + 1,
                                max_epochs=cfg.max_epochs,
                                lr=lr_val,
                                steps_per_epoch=steps_per_epoch,
                            )
                        epoch_loss += avg_loss
                        num_updates += 1
                        accumulated_loss = 0.0
                        accumulation_step = 0

                # Exact remainder-flush gradient rescaling (prevents silent 1/grad_accum attenuation!)
                if accumulation_step > 0 and not (training_state and training_state.get("should_stop")):
                    remainder_scale = float(grad_accum) / float(accumulation_step)
                    for p in params:
                        if p.grad is not None:
                            p.grad.mul_(remainder_scale)
                    torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                    global_step += 1
                    avg_loss = accumulated_loss * remainder_scale
                    last_loss = avg_loss
                    lr_val = scheduler.get_last_lr()[0]
                    if global_step % max(1, cfg.log_every) == 0:
                        yield TrainingUpdate(
                            step=global_step,
                            loss=avg_loss,
                            msg=f"Epoch {epoch + 1}/{cfg.max_epochs}, Step {global_step}, Loss: {avg_loss:.4f}",
                            kind="step",
                            epoch=epoch + 1,
                            max_epochs=cfg.max_epochs,
                            lr=lr_val,
                            steps_per_epoch=steps_per_epoch,
                        )
                    epoch_loss += avg_loss
                    num_updates += 1
                    accumulated_loss = 0.0
                    accumulation_step = 0

                if training_state and training_state.get("should_stop"):
                    break

                avg_epoch_loss = epoch_loss / max(num_updates, 1)
                yield TrainingUpdate(
                    step=global_step,
                    loss=avg_epoch_loss,
                    msg=f"[OK] Epoch {epoch + 1}/{cfg.max_epochs} in {time.time() - epoch_start:.1f}s, Loss: {avg_epoch_loss:.4f}",
                    kind="epoch",
                    epoch=epoch + 1,
                    max_epochs=cfg.max_epochs,
                    steps_per_epoch=steps_per_epoch,
                    epoch_time=time.time() - epoch_start,
                )

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if global_step == 0:
                yield TrainingUpdate(0, 0.0, "[FAIL] Training completed 0 steps", kind="fail")
                return

            final_path = output_dir / "final"
            self._save_final(final_path)
            yield TrainingUpdate(
                step=global_step,
                loss=last_loss,
                msg=f"[OK] Training complete! Adapter saved to {final_path}",
                kind="complete",
                epoch=cfg.max_epochs,
                max_epochs=cfg.max_epochs,
                steps_per_epoch=steps_per_epoch,
            )
        except Exception as exc:
            logger.exception("Training failed")
            yield TrainingUpdate(0, 0.0, f"[FAIL] Training failed: {exc}", kind="fail")
        finally:
            self.is_training = False
