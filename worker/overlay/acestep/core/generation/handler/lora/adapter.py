"""Zero-overhead compiled static LoRA slot for ACE-Step 1.5 XL decoders.

Wraps the 256 decoder attention linear projections once at startup BEFORE
``torch.compile(layer.forward, dynamic=True)`` so TorchDynamo compiles exactly
two static Inductor graphs per layer:
  - ``_lora_active == False``: pure ``self.base(x)`` (DCE eliminates LoRA path -> 0 ms overhead).
  - ``_lora_active == True``:  fixed-shape ``(max_rank,)`` buffers + 0-D tensor ``_lora_scale``
    reused across every voice adapter and strength value via fused ``torch._foreach_copy_()``.
"""

from __future__ import annotations

from collections import OrderedDict
import json
import math
import os
from pathlib import Path
from threading import RLock, get_ident
import types
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
DEFAULT_MAX_RANK = 32
DEFAULT_VRAM_LRU_ENTRIES = 8
XL_HIDDEN_SIZE = 2560
XL_NUM_LAYERS = 32
CROSS_SLOT_SCALE = 0.85
SUPPORTED_STATIC_LORA_MODELS = frozenset({"acestep-v15-xl-sft", "acestep-v15-xl-base"})


class StaticLoRALinear(nn.Module):
    """Non-mutating static-buffer LoRA projection compiled into 2 Inductor graphs."""

    def __init__(self, base: nn.Linear, max_rank: int = DEFAULT_MAX_RANK) -> None:
        super().__init__()
        self.base = base
        self.max_rank = int(max_rank)
        self._lora_active: bool = False
        dev = base.weight.device
        dt = base.weight.dtype
        self.register_buffer(
            "_lora_A",
            torch.zeros((self.max_rank, base.in_features), device=dev, dtype=dt),
            persistent=False,
        )
        self.register_buffer(
            "_lora_B",
            torch.zeros((base.out_features, self.max_rank), device=dev, dtype=dt),
            persistent=False,
        )
        self.register_buffer(
            "_lora_scale",
            torch.zeros((), device=dev, dtype=dt),
            persistent=False,
        )
        mark_static = getattr(getattr(torch, "_dynamo", None), "mark_static", None)
        if callable(mark_static):
            for buf in (self._lora_A, self._lora_B, self._lora_scale):
                mark_static(buf)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self._lora_active:
            return out
        return out + F.linear(F.linear(x, self._lora_A), self._lora_B) * self._lora_scale


def _find_factor_key(weights: dict[str, torch.Tensor], module_key: str, side: str) -> str:
    exact = (
        f"base_model.model.{module_key}.lora_{side}.weight",
        f"base_model.model.{module_key}.lora_{side}.default.weight",
        f"{module_key}.lora_{side}.weight",
        f"{module_key}.lora_{side}.default.weight",
    )
    for candidate in exact:
        if candidate in weights:
            return candidate
    suffixes = (f".{module_key}.lora_{side}.weight", f".{module_key}.lora_{side}.default.weight")
    for key in weights:
        if key.endswith(suffixes):
            return key
    raise ValueError(f"Missing LoRA {side} factor for {module_key}")


class StaticLoRASlot:
    """Per-DiT-slot static LoRA controller with bounded L1 VRAM LRU cache and per-slot lock."""

    def __init__(
        self,
        decoder: nn.Module,
        *,
        slot_model: str = "",
        max_rank: int = DEFAULT_MAX_RANK,
        max_vram_entries: int = DEFAULT_VRAM_LRU_ENTRIES,
    ) -> None:
        self.lock = RLock()
        self.diffusion_lock = RLock()
        self.slot_model = slot_model
        self.max_rank = int(max_rank)
        self.max_vram_entries = max(1, int(max_vram_entries))
        self.modules: dict[str, StaticLoRALinear] = {}
        self._dst_A: list[torch.Tensor] = []
        self._dst_B: list[torch.Tensor] = []
        self._dst_scale: list[torch.Tensor] = []
        # LRU maps realpath -> (src_A_list, src_B_list, base_scale, rank, adapter_model)
        self._lru: OrderedDict[
            str,
            tuple[list[torch.Tensor], list[torch.Tensor], float, int, Optional[str]],
        ] = OrderedDict()
        self._loaded_key: Optional[str] = None
        self._active_name: Optional[str] = None
        self._active: bool = False
        self._strength: float = 1.0
        self._base_scale: float = 1.0
        self._cross_mult: float = 1.0
        self._tainted: bool = False
        self._tainted_reason: str = ""
        self._diffusion_owner: Optional[int] = None

        layers = getattr(decoder, "layers", None)
        if not layers:
            raise ValueError("Decoder has no transformer layers for StaticLoRASlot")
        for layer_idx, layer in enumerate(layers):
            for attn_name in ("self_attn", "cross_attn"):
                attn = getattr(layer, attn_name, None)
                if attn is None:
                    continue
                for proj_name in TARGET_PROJS:
                    linear = getattr(attn, proj_name, None)
                    if isinstance(linear, StaticLoRALinear):
                        wrapped = linear
                    elif isinstance(linear, nn.Linear):
                        linear.weight.requires_grad_(False)
                        if linear.bias is not None:
                            linear.bias.requires_grad_(False)
                        wrapped = StaticLoRALinear(linear, max_rank=self.max_rank)
                        setattr(attn, proj_name, wrapped)
                    else:
                        continue
                    key = f"layers.{layer_idx}.{attn_name}.{proj_name}"
                    self.modules[key] = wrapped
                    self._dst_A.append(wrapped._lora_A)
                    self._dst_B.append(wrapped._lora_B)
                    self._dst_scale.append(wrapped._lora_scale)

        if not self.modules:
            raise ValueError("No target attention linear projections found in decoder")

    @property
    def active(self) -> bool:
        return self._active

    @property
    def loaded(self) -> bool:
        return self._loaded_key is not None

    @property
    def active_name(self) -> Optional[str]:
        return self._active_name

    @property
    def strength(self) -> float:
        return self._strength

    @property
    def tainted(self) -> bool:
        return self._tainted

    def mark_tainted(self, reason: str = "") -> None:
        """Mark slot tainted without blocking on ``diffusion_lock`` (safe after child-thread timeout)."""
        self._tainted = True
        if reason:
            self._tainted_reason = reason

    def _set_active(self, active: bool) -> None:
        flag = bool(active)
        self._active = flag
        for mod in self.modules.values():
            mod._lora_active = flag

    @torch.no_grad()
    def _apply_effective_scale(self, strength: float) -> None:
        val = float(strength)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError("LoRA scale must be finite and within [0.0, 1.0]")
        self._strength = val
        eff = self._base_scale * val * self._cross_mult
        for buf in self._dst_scale:
            buf.fill_(eff)

    def _load_entry(self, adapter_dir: str) -> tuple[list[torch.Tensor], list[torch.Tensor], float, int, Optional[str]]:
        root = Path(adapter_dir)
        config_path = root / "adapter_config.json"
        sf_path = root / "adapter_model.safetensors"
        if not config_path.is_file() or not sf_path.is_file():
            raise ValueError(f"Adapter directory missing adapter_config.json or adapter_model.safetensors: {adapter_dir}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("peft_type") != "LORA":
            raise ValueError("Only PEFT LORA adapters are supported by StaticLoRASlot")
        if config.get("bias", "none") != "none" or config.get("use_dora", False):
            raise ValueError("Unsupported adapter bias or DoRA configuration")
        rank = int(config.get("r", 0) or 0)
        lora_alpha = float(config.get("lora_alpha", 0) or 0)
        if rank < 1 or rank > self.max_rank or not math.isfinite(lora_alpha) or lora_alpha <= 0.0:
            raise ValueError(f"Adapter rank={rank}, alpha={lora_alpha} invalid for max_rank={self.max_rank}")

        adapter_model: Optional[str] = None
        manifest_path = root / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest, dict) and isinstance(manifest.get("model"), str):
                adapter_model = manifest["model"]

        raw = load_file(str(sf_path), device="cpu")
        if not raw:
            raise ValueError(f"Adapter safetensors is empty: {sf_path}")

        src_A: list[torch.Tensor] = []
        src_B: list[torch.Tensor] = []
        for key, mod in self.modules.items():
            a_key = _find_factor_key(raw, key, "A")
            b_key = _find_factor_key(raw, key, "B")
            a_cpu = raw[a_key]
            b_cpu = raw[b_key]
            exp_a = (rank, mod.base.in_features)
            exp_b = (mod.base.out_features, rank)
            if tuple(a_cpu.shape) != exp_a or tuple(b_cpu.shape) != exp_b:
                raise ValueError(
                    f"Adapter tensor shape mismatch for {key}: got A={tuple(a_cpu.shape)}, B={tuple(b_cpu.shape)}, "
                    f"expected A={exp_a}, B={exp_b}"
                )
            if not (bool(torch.isfinite(a_cpu).all()) and bool(torch.isfinite(b_cpu).all())):
                raise ValueError(f"Non-finite LoRA weights detected for {key}")
            dev, dt = mod._lora_A.device, mod._lora_A.dtype
            a_pad = torch.zeros((self.max_rank, mod.base.in_features), device=dev, dtype=dt)
            b_pad = torch.zeros((mod.base.out_features, self.max_rank), device=dev, dtype=dt)
            a_pad[:rank, :].copy_(a_cpu.to(device=dev, dtype=dt, non_blocking=True))
            b_pad[:, :rank].copy_(b_cpu.to(device=dev, dtype=dt, non_blocking=True))
            src_A.append(a_pad)
            src_B.append(b_pad)

        base_scale = lora_alpha / float(rank)
        return src_A, src_B, base_scale, rank, adapter_model

    @torch.no_grad()
    def activate(
        self,
        adapter_dir: str,
        *,
        strength: float = 1.0,
        adapter_name: Optional[str] = None,
        adapter_model: Optional[str] = None,
    ) -> str:
        """Load or LRU-hit an adapter into the static GPU buffers and enable Graph 2."""
        if self._tainted:
            raise RuntimeError(
                f"StaticLoRASlot is tainted ({self._tainted_reason or 'timed-out diffusion'}); container recycling"
            )
        with self.lock:
            cache_key = os.path.realpath(adapter_dir)
            entry = self._lru.get(cache_key)
            if entry is None:
                entry = self._load_entry(adapter_dir)
                while len(self._lru) >= self.max_vram_entries:
                    _, evicted = self._lru.popitem(last=False)
                    del evicted
                self._lru[cache_key] = entry
            else:
                self._lru.move_to_end(cache_key)

            src_A, src_B, base_scale, _rank, manifest_model = entry
            effective_adapter_model = adapter_model or manifest_model
            cross_mult = (
                CROSS_SLOT_SCALE
                if (
                    effective_adapter_model
                    and self.slot_model
                    and effective_adapter_model != self.slot_model
                )
                else 1.0
            )
            active_name = (adapter_name or Path(cache_key).name).strip() or "voice"
            with self.diffusion_lock:
                if self._loaded_key != cache_key:
                    torch._foreach_copy_(self._dst_A, src_A)
                    torch._foreach_copy_(self._dst_B, src_B)
                    self._loaded_key = cache_key
                self._cross_mult = cross_mult
                self._base_scale = base_scale
                self._active_name = active_name
                self._apply_effective_scale(strength)
                self._set_active(True)
            return self._active_name

    def set_use_lora(self, enabled: bool) -> None:
        with self.lock:
            if enabled and not self.loaded:
                raise RuntimeError("No LoRA adapter loaded in static slot")
            with self.diffusion_lock:
                self._set_active(bool(enabled))

    @torch.no_grad()
    def set_scale(self, strength: float) -> None:
        with self.lock:
            with self.diffusion_lock:
                self._apply_effective_scale(strength)

    def deactivate(self, *, timeout: float = 2.0) -> bool:
        """Instantly switch back to pure Graph 1 (``self.base(x)``) without deadlocking on a wedged thread.

        Returns ``True`` when deactivated cleanly, or ``False`` if the slot is tainted
        because a timed-out child diffusion thread still owns ``diffusion_lock``.
        """
        if self._tainted:
            return False
        with self.lock:
            if self._tainted:
                return False
            me = get_ident()
            owner = self._diffusion_owner
            if owner is not None and owner != me:
                if not self.diffusion_lock.acquire(timeout=max(0.0, float(timeout))):
                    self.mark_tainted("diffusion_lock still held by another thread during deactivate")
                    return False
                try:
                    self._set_active(False)
                    return True
                finally:
                    self.diffusion_lock.release()
            if not self.diffusion_lock.acquire(timeout=max(0.0, float(timeout))):
                self.mark_tainted("diffusion_lock timeout during deactivate")
                return False
            try:
                self._set_active(False)
                return True
            finally:
                self.diffusion_lock.release()

    def unload(self) -> None:
        with self.lock:
            with self.diffusion_lock:
                self._set_active(False)
                self._loaded_key = None
                self._active_name = None
                self._strength = 1.0

    @torch.no_grad()
    def warm_active(self) -> None:
        """Enable Graph 2 with zeroed buffers for startup TorchInductor warmup."""
        with self.lock:
            with self.diffusion_lock:
                for buf in self._dst_A:
                    buf.zero_()
                for buf in self._dst_B:
                    buf.zero_()
                for buf in self._dst_scale:
                    buf.fill_(1.0)
                self._loaded_key = None
                self._set_active(True)

    def clear_cache(self) -> None:
        with self.lock:
            with self.diffusion_lock:
                self._set_active(False)
                self._lru.clear()
                self._loaded_key = None
                self._active_name = None

    def status(self) -> dict[str, Any]:
        with self.lock:
            adapters = [self._active_name] if (self._loaded_key and self._active_name) else []
            return {
                "loaded": self.loaded,
                "active": self._active,
                "scale": self._strength,
                "active_adapter": self._active_name if self.loaded else None,
                "adapters": adapters,
                "scales": {self._active_name: self._strength} if adapters else {},
                "synthetic_default_mode": False,
                "vram_cached_adapters": len(self._lru),
                "max_rank": self.max_rank,
            }


def _bind_handler_static_controls(handler: Any, slot: StaticLoRASlot) -> None:
    """Bind handler LoRA control methods onto the static slot so HTTP routes stay consistent."""

    def _set_use_lora(self_handler: Any, use_lora: bool) -> str:
        try:
            slot.set_use_lora(bool(use_lora))
            self_handler.use_lora = bool(use_lora)
            return f"✅ LoRA {'enabled' if use_lora else 'disabled'}"
        except Exception as exc:
            return f"❌ Failed to toggle LoRA: {exc}"

    def _set_lora_scale(self_handler: Any, *args: Any, **kwargs: Any) -> str:
        if len(args) == 2:
            scale = float(args[1])
        elif len(args) == 1:
            scale = float(args[0])
        elif "scale" in kwargs:
            scale = float(kwargs["scale"])
        else:
            return "❌ Missing LoRA scale"
        try:
            slot.set_scale(scale)
            self_handler.lora_scale = scale
            return f"✅ LoRA scale set to {scale:.2f}"
        except Exception as exc:
            return f"❌ Failed to set LoRA scale: {exc}"

    def _get_lora_status(self_handler: Any) -> dict[str, Any]:
        return slot.status()

    handler.set_use_lora = types.MethodType(_set_use_lora, handler)
    handler.set_lora_scale = types.MethodType(_set_lora_scale, handler)
    handler.get_lora_status = types.MethodType(_get_lora_status, handler)


def attach_static_lora_slot(
    model_or_handler: Any,
    *,
    slot_model: str = "",
    max_rank: int = DEFAULT_MAX_RANK,
    max_vram_entries: int = DEFAULT_VRAM_LRU_ENTRIES,
) -> Optional[StaticLoRASlot]:
    """Attach (or return existing) ``StaticLoRASlot`` on a handler or model decoder."""
    handler = model_or_handler if hasattr(model_or_handler, "model") else None
    model = handler.model if handler is not None else model_or_handler
    if model is None:
        return None
    decoder = getattr(model, "decoder", None)
    if not isinstance(decoder, nn.Module):
        return None
    existing = getattr(decoder, "_static_lora_slot", None)
    if isinstance(existing, StaticLoRASlot):
        if slot_model and not existing.slot_model:
            existing.slot_model = slot_model
        if handler is not None:
            _bind_handler_static_controls(handler, existing)
        return existing
    slot = StaticLoRASlot(
        decoder,
        slot_model=slot_model,
        max_rank=max_rank,
        max_vram_entries=max_vram_entries,
    )
    decoder._static_lora_slot = slot
    if handler is not None:
        _bind_handler_static_controls(handler, slot)
    return slot
