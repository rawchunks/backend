"""Local pytest bootstrap for tests/worker/ when upstream ACE-Step base image is absent."""
from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
import sys
import types
from typing import Any

import pytest


def _install_local_worker_overlay_env() -> None:
    if sys.platform == "darwin":
        # Prevent macOS arm64 libomp double-init abort when torch + faiss-cpu coexist in one pytest process.
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        if importlib.util.find_spec("faiss") is not None:
            import faiss as _faiss

            _faiss.omp_set_num_threads(1)
    backend_root = Path(__file__).resolve().parents[2]
    overlay_root = backend_root / "worker" / "overlay"
    if str(overlay_root) not in sys.path:
        sys.path.insert(0, str(overlay_root))

    # Inside the GPU worker container, upstream acestep.constants is already installed.
    existing_const = sys.modules.get("acestep.constants")
    if existing_const is not None:
        if getattr(existing_const, "__spec__", None) is not None:
            return
    elif importlib.util.find_spec("acestep.constants") is not None:
        return

    for pkg, path in [
        ("acestep", overlay_root / "acestep"),
        ("acestep.api", overlay_root / "acestep" / "api"),
        ("acestep.api.http", overlay_root / "acestep" / "api" / "http"),
        ("acestep.api.jobs", overlay_root / "acestep" / "api" / "jobs"),
        ("acestep.core", overlay_root / "acestep" / "core"),
        ("acestep.core.generation", overlay_root / "acestep" / "core" / "generation"),
        ("acestep.core.generation.handler", overlay_root / "acestep" / "core" / "generation" / "handler"),
        ("acestep.core.generation.handler.lora", overlay_root / "acestep" / "core" / "generation" / "handler" / "lora"),
        ("acestep.training", overlay_root / "acestep" / "training"),
    ]:
        existing = sys.modules.get(pkg)
        if existing is None or not hasattr(existing, "__path__"):
            mod = types.ModuleType(pkg)
            mod.__path__ = [str(path)]
            sys.modules[pkg] = mod

    if "acestep.constants" not in sys.modules:
        constants = types.ModuleType("acestep.constants")
        constants.DEFAULT_DIT_INSTRUCTION = "Fill the audio semantic mask based on the given conditions:"
        constants.SFT_GEN_PROMPT = "Generate music"
        constants.TASK_INSTRUCTIONS = {
            "text2music": constants.DEFAULT_DIT_INSTRUCTION,
            "cover": "Generate audio semantic tokens based on the given conditions:",
            "repaint": "Repaint the mask area based on the given conditions:",
            "lego": "Generate the {TRACK_NAME} track based on the audio context:",
            "extract": "Extract the {TRACK_NAME} track from the audio:",
            "complete": "Complete the input track with {TRACK_CLASSES}:",
        }
        constants.TASK_TYPES_BASE = ("text2music", "cover", "repaint", "lego", "extract", "complete")
        constants.TASK_TYPES_TURBO = ("text2music", "cover", "repaint")
        constants.TASK_TYPES = constants.TASK_TYPES_BASE
        constants.BPM_MIN = 30
        constants.BPM_MAX = 300
        constants.DURATION_MAX = 600
        constants.VALID_TIME_SIGNATURES = ("2", "3", "4", "6")
        constants.VALID_LANGUAGES = ("en", "zh", "ja", "ko", "es", "fr", "de", "it", "pt", "ru", "unknown")
        constants.VALID_KEYSCALES = ("", "C major", "A minor")
        sys.modules["acestep.constants"] = constants

    if "acestep.inference" not in sys.modules:
        inference = types.ModuleType("acestep.inference")

        class GenerationParams:
            def __init__(self, **kwargs: Any) -> None:
                self.__dict__.update(kwargs)

        class GenerationConfig:
            def __init__(self, **kwargs: Any) -> None:
                self.__dict__.update(kwargs)

        inference.GenerationParams = GenerationParams
        inference.GenerationConfig = GenerationConfig
        inference.generate_music = lambda *_a, **_kw: None
        inference.create_sample = lambda *_a, **_kw: None
        inference.format_sample = lambda *_a, **_kw: None
        sys.modules["acestep.inference"] = inference

    if "acestep.gpu_config" not in sys.modules:
        gpu_cfg = types.ModuleType("acestep.gpu_config")
        gpu_cfg.DIT_INFERENCE_VRAM_PER_BATCH = 2.0
        gpu_cfg.VRAM_AUTO_OFFLOAD_THRESHOLD_GB = 20.0
        gpu_cfg.VRAM_SAFETY_MARGIN_GB = 2.0
        _state = types.SimpleNamespace(
            gpu_memory_gb=80.0,
            tier="tier6b",
            max_duration_with_lm=240.0,
            max_duration_without_lm=240.0,
            max_batch_size_with_lm=8,
            max_batch_size_without_lm=8,
            init_lm_default=True,
            recommended_lm_model="acestep-5Hz-lm-4B",
            available_lm_models=["acestep-5Hz-lm-4B"],
            lm_backend_restriction="all",
        )
        gpu_cfg.get_gpu_config = lambda *_a, **_kw: _state
        gpu_cfg.set_global_gpu_config = lambda cfg: cfg
        gpu_cfg.get_dit_type_from_path = lambda p="": "turbo" if "turbo" in str(p).lower() else "sft"
        gpu_cfg.get_effective_free_vram_gb = lambda *_a, **_kw: 80.0
        gpu_cfg.resolve_lm_backend = lambda backend="vllm", *_a, **_kw: backend
        sys.modules["acestep.gpu_config"] = gpu_cfg

    if "acestep.model_downloader" not in sys.modules:
        md = types.ModuleType("acestep.model_downloader")
        md.DEFAULT_VAE_VARIANT = "vae"
        md.MAIN_MODEL_COMPONENTS = ("vae", "Qwen3-Embedding-0.6B")
        md.MAIN_MODEL_REPO = "ACE-Step/Ace-Step1.5"
        md.SUBMODEL_REGISTRY = {}
        md.get_checkpoints_dir = lambda root=None: Path(root) if root else Path(os.getenv("ACESTEP_CHECKPOINTS_DIR", "/tmp/checkpoints"))
        md.check_main_model_exists = lambda *_a, **_kw: True
        md.check_model_exists = lambda *_a, **_kw: True
        md.check_vae_exists = lambda *_a, **_kw: True
        md.ensure_dit_model = lambda *_a, **_kw: (True, "ok")
        md.ensure_main_model = lambda *_a, **_kw: (True, "ok")
        md.ensure_vae_model = lambda *_a, **_kw: (True, "ok")
        md.resolve_vae_path = lambda ckpt_dir, *_a, **_kw: Path(ckpt_dir) / "vae"
        md._check_code_mismatch = lambda *_a, **_kw: False
        md._sync_model_code_files = lambda *_a, **_kw: None
        sys.modules["acestep.model_downloader"] = md

    if "acestep.api.server_utils" not in sys.modules:
        su = types.ModuleType("acestep.api.server_utils")
        su.env_bool = lambda key, default=False: (
            os.getenv(key, "").strip().lower() in ("1", "true", "yes")
            if os.getenv(key) is not None
            else bool(default)
        )
        su.get_model_name = lambda path="": Path(str(path)).name if path else ""
        su.is_instrumental = lambda lyrics="": not bool(str(lyrics or "").strip()) or str(lyrics).strip().lower() == "[inst]"
        su.map_status = lambda status="queued": {"queued": 0, "running": 0, "succeeded": 1, "failed": 2}.get(str(status), 0)
        su.parse_description_hints = lambda *_a, **_kw: {}
        su.parse_timesteps = lambda val=None: (
            [float(x.strip()) for x in str(val).split(",") if x.strip()] if isinstance(val, str) and val.strip() else None
        )
        sys.modules["acestep.api.server_utils"] = su

    if "acestep.api.job_runtime_state" not in sys.modules:
        jrs = types.ModuleType("acestep.api.job_runtime_state")
        jrs.cleanup_job_temp_files = lambda *_a, **_kw: None
        jrs.ensure_models_initialized = lambda *_a, **_kw: None
        jrs.update_progress_job_cache = lambda *_a, **_kw: None
        jrs.update_terminal_job_cache = lambda *_a, **_kw: None
        sys.modules["acestep.api.job_runtime_state"] = jrs

    if "acestep.api.http.release_task_param_parser" not in sys.modules:
        pp = types.ModuleType("acestep.api.http.release_task_param_parser")

        def _to_int(v: Any, default: Any = None) -> Any:
            if v is None or v == "":
                return default
            try:
                return int(v)
            except (TypeError, ValueError):
                return default

        def _to_float(v: Any, default: Any = None) -> Any:
            if v is None or v == "":
                return default
            try:
                return float(v)
            except (TypeError, ValueError):
                return default

        class RequestParser:
            def __init__(self, raw: dict[str, Any]) -> None:
                self._raw = dict(raw or {})

            def str(self, key: str, default: str = "") -> str:
                val = self._raw.get(key)
                return str(val) if val is not None else default

            def int(self, key: str, default: Any = None) -> Any:
                return _to_int(self._raw.get(key), default)

            def float(self, key: str, default: Any = None) -> Any:
                return _to_float(self._raw.get(key), default)

            def bool(self, key: str, default: bool = False) -> bool:
                val = self._raw.get(key)
                if val is None:
                    return default
                if isinstance(val, bool):
                    return val
                return str(val).strip().lower() in ("1", "true", "yes")

            def raw(self, key: str, default: Any = None) -> Any:
                return self._raw.get(key, default)

        pp.RequestParser = RequestParser
        pp._to_int = _to_int
        pp._to_float = _to_float
        sys.modules["acestep.api.http.release_task_param_parser"] = pp

    if "acestep.core.generation.handler.repaint_waveform_splice" not in sys.modules:
        rws = types.ModuleType("acestep.core.generation.handler.repaint_waveform_splice")
        rws.apply_repaint_waveform_splice = lambda pred, *_a, **_kw: pred
        sys.modules["acestep.core.generation.handler.repaint_waveform_splice"] = rws

    if "acestep.ui.gradio.events.results.generation_info" not in sys.modules:
        for pkg in ("acestep.ui", "acestep.ui.gradio", "acestep.ui.gradio.events", "acestep.ui.gradio.events.results"):
            sys.modules.setdefault(pkg, types.ModuleType(pkg))
        gi = types.ModuleType("acestep.ui.gradio.events.results.generation_info")
        gi._build_generation_info = lambda *_a, **_kw: ""
        sys.modules["acestep.ui.gradio.events.results.generation_info"] = gi

    if "acestep.api.runtime_helpers" not in sys.modules:
        rh = types.ModuleType("acestep.api.runtime_helpers")
        rh.append_jsonl = lambda *_a, **_kw: None
        rh.atomic_write_json = lambda *_a, **_kw: None
        rh.start_tensorboard = lambda *_a, **_kw: None
        rh.stop_tensorboard = lambda *_a, **_kw: None
        rh.temporary_llm_model = lambda *_a, **_kw: None
        sys.modules["acestep.api.runtime_helpers"] = rh

    if "acestep.api.startup_llm_init" not in sys.modules:
        sli = types.ModuleType("acestep.api.startup_llm_init")
        sli.initialize_llm_at_startup = lambda *_a, **_kw: None
        sys.modules["acestep.api.startup_llm_init"] = sli

    if "acestep.api.http.auth" not in sys.modules:
        auth_mod = types.ModuleType("acestep.api.http.auth")
        auth_mod.set_api_key = lambda *_a, **_kw: None
        auth_mod.verify_api_key = lambda *_a, **_kw: None
        auth_mod.verify_token_from_request = lambda *_a, **_kw: None
        sys.modules["acestep.api.http.auth"] = auth_mod


_install_local_worker_overlay_env()


@pytest.fixture(autouse=True)
def _sync_acestep_package_attrs() -> None:
    """Ensure parent.child attributes match sys.modules for every loaded acestep.* module before worker tests."""
    _install_local_worker_overlay_env()
    importlib.import_module("acestep.api.http.watermark")
    for name, mod in list(sys.modules.items()):
        if not name.startswith("acestep.") or mod is None or "." not in name:
            continue
        parent_name, child_name = name.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is not None and getattr(parent, child_name, None) is not mod:
            setattr(parent, child_name, mod)

