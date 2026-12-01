"""Static-slot LoRA adapter load/unload lifecycle management (zero PeftModel mutation)."""

from __future__ import annotations

import os
from typing import Optional

from loguru import logger

from acestep.core.generation.handler.lora.adapter import (
    StaticLoRASlot,
    attach_static_lora_slot,
)


def _default_adapter_name_from_path(lora_path: str) -> str:
    """Derive a clean adapter name from a directory path."""
    cleaned = lora_path.rstrip("/\\")
    base = os.path.basename(cleaned)
    return base if base else "voice"


def _require_static_slot(handler) -> StaticLoRASlot:
    model = getattr(handler, "model", None)
    if model is None or getattr(model, "decoder", None) is None:
        raise RuntimeError("Model decoder not initialized")
    slot = getattr(model.decoder, "_static_lora_slot", None)
    if isinstance(slot, StaticLoRASlot):
        return slot
    attached = attach_static_lora_slot(handler)
    if attached is None:
        raise RuntimeError("StaticLoRASlot could not be attached to decoder")
    return attached


def add_lora(self, lora_path: str, adapter_name: Optional[str] = None) -> str:
    """Load an adapter into the pre-allocated StaticLoRASlot with zero weight mutation."""
    if self.model is None:
        return "❌ Model not initialized. Please initialize service first."
    if not lora_path or not lora_path.strip():
        return "❌ Please provide a LoRA path."
    lora_path = lora_path.strip()
    if not os.path.isdir(lora_path):
        return f"❌ LoRA path not found: {lora_path}"

    effective_name = (
        adapter_name.strip()
        if isinstance(adapter_name, str) and adapter_name.strip()
        else _default_adapter_name_from_path(lora_path)
    )
    try:
        slot = _require_static_slot(self)
        active = slot.activate(lora_path, strength=1.0, adapter_name=effective_name)
        self.lora_loaded = True
        self.use_lora = True
        self.lora_scale = 1.0
        self._adapter_type = "lora"
        self._active_loras = {active: 1.0}
        self._lora_active_adapter = active
        logger.info(f"Static LoRA adapter '{active}' activated from {lora_path}")
        return f"✅ LoRA '{active}' loaded from {lora_path}"
    except Exception as exc:
        logger.exception("Failed to activate static LoRA adapter")
        return f"❌ Failed to load LoRA: {exc}"


def load_lora(self, lora_path: str) -> str:
    """Load a single adapter into the StaticLoRASlot."""
    return self.add_lora(lora_path, adapter_name=None)


def add_voice_lora(self, lora_path: str, scale: float = 1.0) -> str:
    """Load a voice adapter and apply its strength."""
    msg = self.add_lora(lora_path, adapter_name="voice")
    if not msg.startswith("✅"):
        return msg
    return self.set_lora_scale(scale)


def remove_lora(self, adapter_name: str) -> str:
    """Deactivate and unload the active static LoRA adapter."""
    if not getattr(self, "lora_loaded", False):
        return "⚠️ No LoRA adapter loaded."
    return self.unload_lora()


def unload_lora(self) -> str:
    """Deactivate static LoRA buffers (instant Graph 1 restoration, zero CPU copy)."""
    if not getattr(self, "lora_loaded", False):
        return "⚠️ No LoRA adapter loaded."
    try:
        slot = getattr(getattr(self.model, "decoder", None), "_static_lora_slot", None)
        if isinstance(slot, StaticLoRASlot):
            slot.unload()
        self.lora_loaded = False
        self.use_lora = False
        self._adapter_type = None
        self.lora_scale = 1.0
        self._active_loras = {}
        self._lora_active_adapter = None
        logger.info("Static LoRA deactivated; base model Graph 1 restored")
        return "✅ LoRA unloaded, using base model"
    except Exception as exc:
        logger.exception("Failed to unload static LoRA")
        return f"❌ Failed to unload LoRA: {exc}"
