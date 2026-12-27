"""Real PyTorch / NumPy / ONNX / ONNXRuntime behavioral tests for backend GPU worker & Gate 4 retrain."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
from typing import Any

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[2]
WORKER_DIR = BACKEND_ROOT / "worker"
OVERLAY_DIR = WORKER_DIR / "overlay"
RETRAIN_DIR = WORKER_DIR / "retrain"
TRAIN_DIR = WORKER_DIR / "train"
VERIFY_DIR = BACKEND_ROOT / "verify"

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_ORT = importlib.util.find_spec("onnxruntime") is not None


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _install_overlay_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    for pkg, path in [
        ("acestep", OVERLAY_DIR / "acestep"),
        ("acestep.api", OVERLAY_DIR / "acestep" / "api"),
        ("acestep.api.http", OVERLAY_DIR / "acestep" / "api" / "http"),
        ("acestep.api.jobs", OVERLAY_DIR / "acestep" / "api" / "jobs"),
        ("acestep.core", OVERLAY_DIR / "acestep" / "core"),
        ("acestep.core.generation", OVERLAY_DIR / "acestep" / "core" / "generation"),
        ("acestep.core.generation.handler", OVERLAY_DIR / "acestep" / "core" / "generation" / "handler"),
        ("acestep.training", OVERLAY_DIR / "acestep" / "training"),
    ]:
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, pkg, mod)

    for key in list(sys.modules):
        if key.startswith("acestep.") and key not in (
            "acestep.api",
            "acestep.api.http",
            "acestep.api.jobs",
            "acestep.core",
            "acestep.core.generation",
            "acestep.core.generation.handler",
            "acestep.training",
        ):
            monkeypatch.delitem(sys.modules, key, raising=False)

    loguru = types.ModuleType("loguru")
    loguru.logger = types.SimpleNamespace(
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        error=lambda *a, **k: None,
        debug=lambda *a, **k: None,
    )
    monkeypatch.setitem(sys.modules, "loguru", loguru)

    constants = types.ModuleType("acestep.constants")
    constants.DEFAULT_DIT_INSTRUCTION = "Generate music"
    monkeypatch.setitem(sys.modules, "acestep.constants", constants)

    inference = types.ModuleType("acestep.inference")

    class _GenerationParams:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class _GenerationConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    inference.GenerationParams = _GenerationParams
    inference.GenerationConfig = _GenerationConfig
    monkeypatch.setitem(sys.modules, "acestep.inference", inference)

    demucs = types.ModuleType("demucs")
    demucs_api = types.ModuleType("demucs.api")
    demucs.api = demucs_api
    monkeypatch.setitem(sys.modules, "demucs", demucs)
    monkeypatch.setitem(sys.modules, "demucs.api", demucs_api)

    splice_mod = types.ModuleType("acestep.core.generation.handler.repaint_waveform_splice")
    splice_mod.apply_repaint_waveform_splice = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "acestep.core.generation.handler.repaint_waveform_splice", splice_mod)

    gpu_cfg = types.ModuleType("acestep.gpu_config")
    gpu_cfg.DIT_INFERENCE_VRAM_PER_BATCH = 1.0
    gpu_cfg.VRAM_SAFETY_MARGIN_GB = 1.0
    gpu_cfg.VRAM_AUTO_OFFLOAD_THRESHOLD_GB = 16.0
    gpu_cfg.get_dit_type_from_path = lambda _p: "xl_turbo"
    gpu_cfg.get_effective_free_vram_gb = lambda: 80.0
    gpu_cfg.get_gpu_config = lambda: types.SimpleNamespace(gpu_memory_gb=96.0)
    gpu_cfg.set_global_gpu_config = lambda _c: None
    monkeypatch.setitem(sys.modules, "acestep.gpu_config", gpu_cfg)


# ---------------------------------------------------------------------------
# 1. DirectAudioEdit Real Diffusion Loop + Zero Drift Outside Edit Window
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for DirectAudioEdit tensor execution")
def test_direct_audio_edit_real_diffusion_loop_and_zero_drift(monkeypatch: pytest.MonkeyPatch):
    import torch

    _install_overlay_packages(monkeypatch)
    # Minimal tqdm stub if tqdm absent
    if importlib.util.find_spec("tqdm") is None:
        tqdm_mod = types.ModuleType("tqdm")
        tqdm_mod.tqdm = lambda it, **_kw: it
        monkeypatch.setitem(sys.modules, "tqdm", tqdm_mod)

    from acestep.core.generation.handler import generate_music as gm_mod
    from acestep.core.generation.handler import service_generate_execute as sge_mod

    # 1a. Verify direct_audio_edit_velocity exact formula v = v_src + gamma*(v_tgt - v_src)*mask
    v_src = torch.full((1, 8, 4), 0.25)
    v_tgt = torch.full((1, 8, 4), 1.25)
    mask = torch.tensor([[[0.0], [0.0], [1.0], [1.0], [0.5], [0.0], [0.0], [0.0]]])
    v_eff = gm_mod.direct_audio_edit_velocity(v_tgt, v_src, edit_mask=mask, scale=1.5)
    # Untouched frames retain exact source velocity v_src (zero contrast drift)
    assert torch.allclose(v_eff[:, :2, :], v_src[:, :2, :], atol=1e-7)
    assert torch.allclose(v_eff[:, 5:, :], v_src[:, 5:, :], atol=1e-7)
    # Inside mask == 1.0: 0.25 + 1.5*(1.25 - 0.25) = 1.75
    assert torch.allclose(v_eff[:, 2:4, :], torch.full((1, 2, 4), 1.75), atol=1e-6)
    # Half-mask frame 4: 0.25 + 0.5*1.5*(1.25 - 0.25) = 1.0
    assert torch.allclose(v_eff[:, 4:5, :], torch.full((1, 1, 4), 1.0), atol=1e-6)
    # Contrast delta is strictly 0.0 outside mask
    dv = gm_mod.direct_audio_edit_contrast(v_tgt, v_src, edit_mask=mask, scale=1.5)
    assert torch.allclose(dv[:, :2, :], torch.zeros_like(dv[:, :2, :]), atol=1e-7)
    assert torch.allclose(dv[:, 5:, :], torch.zeros_like(dv[:, 5:, :]), atol=1e-7)

    # 1b. Full end-to-end diffusion loop inside ServiceGenerateExecuteMixin
    torch.manual_seed(7)
    t_frames = 100  # 4.0 sec @ 25 Hz
    d_lat = 64
    src_latents = torch.randn((1, t_frames, d_lat), dtype=torch.float32)
    step_calls: list[dict[str, Any]] = []

    class _DeterministicDiTDecoder(torch.nn.Module):
        def forward(
            self,
            *,
            hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            timestep_r: torch.Tensor,
            attention_mask: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            encoder_attention_mask: torch.Tensor,
            context_latents: torch.Tensor,
            use_cache: bool | None = None,
            past_key_values: Any = None,
        ) -> tuple[torch.Tensor]:
            # Distinguish source vs target branches deterministically via encoder_hidden_states mean
            branch_bias = encoder_hidden_states.mean(dim=(1, 2), keepdim=True)  # [B_eff, 1, 1]
            step_calls.append(
                {
                    "batch": int(hidden_states.shape[0]),
                    "t": float(timestep[0].item()),
                    "use_cache": use_cache,
                    "kv_id": id(past_key_values) if past_key_values is not None else None,
                }
            )
            return (0.1 * hidden_states + branch_bias,)

    class _FakeModel:
        def __init__(self) -> None:
            self.decoder = _DeterministicDiTDecoder()

        def prepare_condition(self, **kwargs: Any):
            b = int(kwargs["text_hidden_states"].shape[0])
            # Return distinct encoder_hidden_states encoding the mean of text_hidden_states
            enc_h = kwargs["text_hidden_states"].clone()
            enc_m = torch.ones((b, enc_h.shape[1]), dtype=torch.float32)
            ctx = kwargs["refer_audio_acoustic_hidden_states_packed"][:, :, :d_lat]
            return enc_h, enc_m, ctx

        def generate_audio(self, **_kwargs: Any):
            raise AssertionError("DirectAudioEdit repaint must execute _run_direct_audio_edit_diffusion, not vanilla generate_audio")

    class _Handler(sge_mod.ServiceGenerateExecuteMixin):
        def __init__(self) -> None:
            self.device = "cpu"
            self.dtype = torch.float32
            self.model = _FakeModel()
            self.silence_latent = torch.zeros((1, t_frames, d_lat), dtype=torch.float32)
            self.use_flash_attention = False

        def _load_model_context(self, _name: str):
            import contextlib
            return contextlib.nullcontext()

        def _check_cancel(self) -> None:
            return None

    handler = _Handler()
    flow_edit_ctx = {
        "direct_audio_edit": True,
        "task_type": "repaint",
        "edit_bounds": (1.0, 2.0),  # frames [25, 50)
        "contrast_scale": 1.25,
        "repaint_crossfade_frames": 0,
        "source_caption": "original",
        "target_caption": "edited",
        "source_text_hidden_states": torch.full((1, 4, d_lat), 0.2),
        "source_text_attention_mask": torch.ones((1, 4)),
        "source_lyric_hidden_states": torch.zeros((1, 4, d_lat)),
        "source_lyric_attention_mask": torch.ones((1, 4)),
    }
    payload = {
        "text_hidden_states": torch.full((1, 4, d_lat), 0.8),
        "text_attention_mask": torch.ones((1, 4)),
        "lyric_hidden_states": torch.zeros((1, 4, d_lat)),
        "lyric_attention_mask": torch.ones((1, 4)),
        "refer_audio_acoustic_hidden_states_packed": torch.zeros((1, t_frames, d_lat)),
        "refer_audio_order_mask": torch.zeros((1,), dtype=torch.long),
        "src_latents": src_latents.clone(),
        "chunk_mask": torch.ones((1, t_frames, d_lat)),
        "is_covers": torch.tensor([True]),
        "precomputed_lm_hints_25Hz": None,
        "non_cover_text_hidden_states": torch.full((1, 4, d_lat), 0.2),
        "non_cover_text_attention_masks": torch.ones((1, 4)),
        "flow_edit_ctx": flow_edit_ctx,
    }
    generate_kwargs = handler._build_service_generate_kwargs(
        payload=payload,
        seed_param=[42],
        infer_steps=4,
        guidance_scale=1.0,
        audio_cover_strength=1.0,
        cover_noise_strength=0.0,
        infer_method="ode",
        use_adg=False,
        cfg_interval_start=0.0,
        cfg_interval_end=1.0,
        shift=1.0,
        timesteps=None,
    )
    outputs, _, _, _ = handler._execute_service_generate_diffusion(
        payload=payload,
        generate_kwargs=generate_kwargs,
        seed_param=[42],
        infer_method="ode",
        shift=1.0,
        audio_cover_strength=1.0,
        flow_edit_ctx=flow_edit_ctx,
    )
    assert outputs["direct_audio_edit_steps"] == 4
    assert len(step_calls) == 4
    assert all(c["batch"] == 2 for c in step_calls)  # batched [v_src, v_tgt] contrast per step
    assert all(c["use_cache"] is True for c in step_calls)
    assert len({c["kv_id"] for c in step_calls}) == 1 and step_calls[0]["kv_id"] is not None
    out_lat = outputs["target_latents"]
    assert out_lat.shape == src_latents.shape
    # EXACT 0.0 max abs drift outside [25, 50)
    assert float((out_lat[:, :25, :] - src_latents[:, :25, :]).abs().max().item()) == 0.0
    assert float((out_lat[:, 50:, :] - src_latents[:, 50:, :]).abs().max().item()) == 0.0
    # Edited span [25, 50) genuinely changed by contrast velocity
    edited_delta = float((out_lat[:, 25:50, :] - src_latents[:, 25:50, :]).abs().mean().item())
    assert edited_delta > 0.1


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for DirectAudioEdit 4-way CFG and sync tests")
def test_direct_audio_edit_4way_paired_cfg_kv_cache_and_zero_item_sync(monkeypatch: pytest.MonkeyPatch):
    import contextlib
    import torch

    if importlib.util.find_spec("transformers") is None:
        pytest.skip("transformers required for EncoderDecoderCache verification")

    _install_overlay_packages(monkeypatch)
    if importlib.util.find_spec("tqdm") is None:
        tqdm_mod = types.ModuleType("tqdm")
        tqdm_mod.tqdm = lambda it, **_kw: it
        monkeypatch.setitem(sys.modules, "tqdm", tqdm_mod)

    from acestep.api import kernels as kernels_mod
    from acestep.core.generation.handler import service_generate_execute as sge_mod

    torch.manual_seed(19)
    bsz, t_frames, d_lat, enc_len = 2, 50, 16, 6

    class _MiniSelfAttn(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(dim, dim, bias=False)
            self.k_proj = torch.nn.Linear(dim, dim, bias=False)
            self.v_proj = torch.nn.Linear(dim, dim, bias=False)
            self.out_proj = torch.nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (x.shape[-1] ** 0.5), dim=-1)
            return self.out_proj(torch.bmm(attn, v))

    class _MiniCrossAttn(torch.nn.Module):
        def __init__(self, dim: int, layer_idx: int) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.head_dim = dim
            self.q_proj = torch.nn.Linear(dim, dim, bias=False)
            self.k_proj = torch.nn.Linear(dim, dim, bias=False)
            self.v_proj = torch.nn.Linear(dim, dim, bias=False)
            self.k_norm = torch.nn.Identity()
            self.out_proj = torch.nn.Linear(dim, dim, bias=False)
            self.kv_compute_count = 0

        def forward(self, x: torch.Tensor, enc: torch.Tensor, past_key_values: Any = None) -> torch.Tensor:
            q = self.q_proj(x)
            cross_cache = getattr(past_key_values, "cross_attention_cache", None)
            is_updated = getattr(past_key_values, "is_updated", None)
            if cross_cache is not None and is_updated is not None and is_updated.get(self.layer_idx, False):
                k = cross_cache.layers[self.layer_idx].keys.transpose(1, 2).squeeze(2)
                v = cross_cache.layers[self.layer_idx].values.transpose(1, 2).squeeze(2)
            else:
                self.kv_compute_count += 1
                k = self.k_norm(self.k_proj(enc))
                v = self.v_proj(enc)
                if cross_cache is not None:
                    cross_cache.update(k.unsqueeze(1), v.unsqueeze(1), self.layer_idx)
                    if is_updated is not None:
                        is_updated[self.layer_idx] = True
            attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (x.shape[-1] ** 0.5), dim=-1)
            return self.out_proj(torch.bmm(attn, v))

    class _MiniLayer(torch.nn.Module):
        def __init__(self, dim: int, layer_idx: int) -> None:
            super().__init__()
            self.use_cross_attention = True
            self.self_attn = _MiniSelfAttn(dim)
            self.cross_attn = _MiniCrossAttn(dim, layer_idx)

        def forward(self, x: torch.Tensor, enc: torch.Tensor, past_key_values: Any = None) -> torch.Tensor:
            return x + 0.1 * self.self_attn(x) + 0.1 * self.cross_attn(x, enc, past_key_values=past_key_values)

    class _MiniDecoder(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(use_cache=True)
            self.condition_embedder = torch.nn.Linear(dim, dim, bias=False)
            self.layers = torch.nn.ModuleList([_MiniLayer(dim, 0), _MiniLayer(dim, 1)])
            self.calls: list[dict[str, Any]] = []

        def forward(
            self,
            *,
            hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            timestep_r: torch.Tensor,
            attention_mask: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            encoder_attention_mask: torch.Tensor,
            context_latents: torch.Tensor,
            use_cache: bool | None = None,
            past_key_values: Any = None,
        ) -> tuple[torch.Tensor, Any]:
            self.calls.append(
                {
                    "batch": int(hidden_states.shape[0]),
                    "use_cache": use_cache,
                    "kv_id": id(past_key_values) if past_key_values is not None else None,
                }
            )
            h = hidden_states + 0.05 * context_latents + 0.02 * timestep.view(-1, 1, 1)
            emb_enc = self.condition_embedder(encoder_hidden_states)
            for layer in self.layers:
                h = layer(h, emb_enc, past_key_values=past_key_values)
            return (h, past_key_values)

    class _MiniModel:
        def __init__(self, dim: int) -> None:
            self.decoder = _MiniDecoder(dim)
            self.null_condition_emb = torch.randn((1, 1, dim), dtype=torch.float32)

        def prepare_condition(self, **kwargs: Any):
            enc_h = kwargs["text_hidden_states"].clone()
            enc_m = kwargs["text_attention_mask"].clone()
            ctx = kwargs["src_latents"].clone()
            return enc_h, enc_m, ctx

        def generate_audio(self, **_kwargs: Any):
            raise AssertionError("DirectAudioEdit must not call generate_audio")

    class _Handler(sge_mod.ServiceGenerateExecuteMixin):
        def __init__(self, model: _MiniModel) -> None:
            self.device = "cpu"
            self.dtype = torch.float32
            self.model = model
            self.silence_latent = torch.zeros((1, t_frames, d_lat), dtype=torch.float32)
            self.use_flash_attention = False

        def _load_model_context(self, _name: str):
            return contextlib.nullcontext()

    model = _MiniModel(d_lat)
    kernels_mod.install_windowed_cfg_acceleration(model)
    handler = _Handler(model)

    src_latents = torch.randn((bsz, t_frames, d_lat), dtype=torch.float32)
    src_text = torch.randn((bsz, enc_len, d_lat), dtype=torch.float32)
    tar_text = torch.randn((bsz, enc_len, d_lat), dtype=torch.float32)

    flow_edit_ctx = {
        "direct_audio_edit": True,
        "task_type": "repaint",
        "edit_bounds": (0.4, 1.2),  # frames [10, 30)
        "contrast_scale": 1.15,
        "repaint_crossfade_frames": 0,
        "source_text_hidden_states": src_text,
        "source_text_attention_mask": torch.ones((bsz, enc_len)),
        "source_lyric_hidden_states": torch.zeros((bsz, enc_len, d_lat)),
        "source_lyric_attention_mask": torch.ones((bsz, enc_len)),
    }
    payload = {
        "text_hidden_states": tar_text,
        "text_attention_mask": torch.ones((bsz, enc_len)),
        "lyric_hidden_states": torch.zeros((bsz, enc_len, d_lat)),
        "lyric_attention_mask": torch.ones((bsz, enc_len)),
        "refer_audio_acoustic_hidden_states_packed": torch.zeros((bsz, t_frames, d_lat)),
        "refer_audio_order_mask": torch.zeros((bsz,), dtype=torch.long),
        "src_latents": src_latents.clone(),
        "target_latents": src_latents.clone(),
        "chunk_mask": torch.ones((bsz, t_frames, d_lat)),
        "is_covers": torch.ones((bsz,), dtype=torch.long),
        "precomputed_lm_hints_25Hz": None,
        "non_cover_text_hidden_states": src_text,
        "non_cover_text_attention_masks": torch.ones((bsz, enc_len)),
    }
    # 4 steps -> t_sched = [1.0, 0.75, 0.5, 0.25, 0.0]; cfg_interval [0.4, 0.8] applies CFG on steps 1 & 2,
    # non-CFG on steps 0 & 3 so both 4-way paired CFG and 2-way paired caches are exercised in one run.
    gen_kwargs = handler._build_service_generate_kwargs(
        payload=payload,
        seed_param=[101, 202],
        infer_steps=4,
        guidance_scale=3.5,
        audio_cover_strength=1.0,
        cover_noise_strength=0.0,
        infer_method="ode",
        use_adg=False,
        cfg_interval_start=0.4,
        cfg_interval_end=0.8,
        shift=1.0,
        timesteps=None,
    )

    # Track total cross_attn.k_proj executions across all steps via forward hooks
    k_proj_counts = [0 for _ in model.decoder.layers]
    k_proj_handles = []
    for idx_l, layer in enumerate(model.decoder.layers):
        def _count_k(_m: Any, _inp: Any, _out: Any, i: int = idx_l) -> None:
            k_proj_counts[i] += 1

        k_proj_handles.append(layer.cross_attn.k_proj.register_forward_hook(_count_k))

    # Track .item() calls inside the diffusion step loop (must be strictly 0!)
    item_calls_in_loop = 0
    orig_item = torch.Tensor.item
    orig_build = sge_mod._build_shifted_timesteps

    class _TrackedScheduleTensor(torch.Tensor):
        def item(self, *args: Any, **kwargs: Any):
            nonlocal item_calls_in_loop
            item_calls_in_loop += 1
            return orig_item(self, *args, **kwargs)

    def _tracked_build(*args: Any, **kwargs: Any):
        return orig_build(*args, **kwargs).as_subclass(_TrackedScheduleTensor)

    monkeypatch.setattr(sge_mod, "_build_shifted_timesteps", _tracked_build)
    try:
        out_paired, _, _, _ = handler._execute_service_generate_diffusion(
            payload=payload,
            generate_kwargs=gen_kwargs,
            seed_param=[101, 202],
            infer_method="ode",
            shift=1.0,
            audio_cover_strength=1.0,
            flow_edit_ctx=flow_edit_ctx,
        )
    finally:
        monkeypatch.setattr(sge_mod, "_build_shifted_timesteps", orig_build)
        for h in k_proj_handles:
            h.remove()

    # (a) Zero per-step .item() syncs on t_sched
    assert item_calls_in_loop == 0
    # (b) Exactly 1 decoder invocation per step (4 total, NOT 8!)
    assert out_paired["direct_audio_edit_steps"] == 4
    assert len(model.decoder.calls) == 4
    assert [c["batch"] for c in model.decoder.calls] == [2 * bsz, 4 * bsz, 4 * bsz, 2 * bsz]
    assert all(c["use_cache"] is True for c in model.decoder.calls)
    # 2-way calls share one persistent EncoderDecoderCache; 4-way CFG calls share another
    assert model.decoder.calls[0]["kv_id"] == model.decoder.calls[3]["kv_id"]
    assert model.decoder.calls[1]["kv_id"] == model.decoder.calls[2]["kv_id"]
    assert model.decoder.calls[0]["kv_id"] != model.decoder.calls[1]["kv_id"]
    # _prepopulate_cross_attn_cache populated cross_attention_cache ONCE per cache (2 total across 4 steps, 0 layer recompute)
    assert k_proj_counts == [2, 2]
    assert all(layer.cross_attn.kv_compute_count == 0 for layer in model.decoder.layers)
    # DirectAudioEditKVPreserver blended all 2 layers x (k, v) x 4 steps = 16 paired blends
    assert out_paired["direct_audio_edit_kv_blends"] == 16

    # Verify per-item [B, T, 1] edit_mask broadcasts 1-to-1 across 4-way [src_c, src_u, tar_c, tar_u] in paired mode
    per_item_mask = torch.zeros((bsz, t_frames, 1), dtype=torch.float32)
    per_item_mask[0, :15, :] = 1.0  # item 0 edits [0, 15), preserves [15, 50)
    per_item_mask[1, 25:, :] = 1.0  # item 1 preserves [0, 25), edits [25, 50)
    with kernels_mod.direct_audio_edit_kv_context(model.decoder, edit_mask=per_item_mask) as kv_p:
        assert kv_p is not None
        kv_p.set_mode("paired")
        k_in = torch.randn((4 * bsz, t_frames, d_lat), dtype=torch.float32)
        k_out = model.decoder.layers[0].self_attn.k_proj(k_in)
        k_src, k_tar = k_out.chunk(2, dim=0)
        # Item 0 (indices 0 & bsz=2 in half): preserved on [15, 50) -> tar matches src exactly
        assert torch.allclose(k_tar[0, 15:, :], k_src[0, 15:, :], atol=1e-6)
        assert torch.allclose(k_tar[bsz, 15:, :], k_src[bsz, 15:, :], atol=1e-6)
        # Item 1 (indices 1 & bsz+1=3 in half): preserved on [0, 25) -> tar matches src exactly
        assert torch.allclose(k_tar[1, :25, :], k_src[1, :25, :], atol=1e-6)
        assert torch.allclose(k_tar[bsz + 1, :25, :], k_src[bsz + 1, :25, :], atol=1e-6)
        kv_p.set_mode("off")

    # (c) Exact numerical parity against unbatched 2-call reference (source -> target sequential with KV preservation)
    ref_calls_before = len(model.decoder.calls)
    from acestep.core.generation.handler.generate_music import apply_direct_audio_edit_step, build_bar_localized_edit_mask

    edit_mask = build_bar_localized_edit_mask(t_frames, frame_rate_hz=25.0, start_sec=0.4, end_sec=1.2)
    t_sched_ref = [1.0, 0.75, 0.5, 0.25, 0.0]
    gens_ref = sge_mod._make_step_generators([101, 202], bsz, torch.device("cpu"))
    z_ref = src_latents.clone()
    attn_mask = torch.ones((bsz, t_frames), dtype=torch.float32)
    null_hs = model.null_condition_emb.expand_as(src_text)
    with torch.inference_mode():
        with kernels_mod.direct_audio_edit_kv_context(model.decoder, edit_mask=edit_mask) as ref_kv:
            assert ref_kv is not None
            for step_idx in range(4):
                t_f = t_sched_ref[step_idx]
                dt = t_sched_ref[step_idx + 1] - t_f
                eps = sge_mod._draw_shared_noise(src_latents.shape, gens_ref, device="cpu", dtype=torch.float32)
                z_src_t = (1.0 - t_f) * src_latents + t_f * eps
                z_tar_t = z_ref + z_src_t - src_latents
                apply_cfg = 0.4 <= t_f <= 0.8

                def _ref_branch(zt: torch.Tensor, enc: torch.Tensor) -> torch.Tensor:
                    if apply_cfg:
                        x_in = torch.cat([zt, zt], dim=0)
                        t_vec = torch.full((2 * bsz,), t_f, dtype=torch.float32)
                        raw = model.decoder(
                            hidden_states=x_in,
                            timestep=t_vec,
                            timestep_r=t_vec,
                            attention_mask=torch.cat([attn_mask, attn_mask], dim=0),
                            encoder_hidden_states=torch.cat([enc, null_hs], dim=0),
                            encoder_attention_mask=torch.ones((2 * bsz, enc_len)),
                            context_latents=torch.cat([src_latents, src_latents], dim=0),
                            use_cache=False,
                        )
                        vc, vu = raw[0].chunk(2, dim=0)
                        return vu + 3.5 * (vc - vu)
                    t_vec = torch.full((bsz,), t_f, dtype=torch.float32)
                    raw = model.decoder(
                        hidden_states=zt,
                        timestep=t_vec,
                        timestep_r=t_vec,
                        attention_mask=attn_mask,
                        encoder_hidden_states=enc,
                        encoder_attention_mask=torch.ones((bsz, enc_len)),
                        context_latents=src_latents,
                        use_cache=False,
                    )
                    return raw[0]

                ref_kv.set_mode("source")
                v_src_ref = _ref_branch(z_src_t, src_text)
                ref_kv.set_mode("target")
                v_tar_ref = _ref_branch(z_tar_t, tar_text)
                ref_kv.set_mode("off")
                z_ref = apply_direct_audio_edit_step(z_ref, v_tar_ref, v_src_ref, dt=dt, edit_mask=edit_mask, scale=1.15)

    assert len(model.decoder.calls) - ref_calls_before == 8  # reference needed 2 calls/step
    max_abs_diff = float((out_paired["target_latents"] - z_ref).abs().max().item())
    assert max_abs_diff < 1e-5, f"4-way paired CFG diverged from 2-call reference: max_abs_diff={max_abs_diff}"
    # Exact 0.0 drift outside edited frames [10, 30)
    assert float((out_paired["target_latents"][:, :10, :] - src_latents[:, :10, :]).abs().max().item()) == 0.0
    assert float((out_paired["target_latents"][:, 30:, :] - src_latents[:, 30:, :]).abs().max().item()) == 0.0

    # (d) Shape-mismatch fallback also reuses persistent EncoderDecoderCache per branch+CFG mode
    model.decoder.calls.clear()
    mismatch_ctx = {
        **flow_edit_ctx,
        "source_text_hidden_states": torch.randn((bsz, enc_len + 3, d_lat), dtype=torch.float32),
        "source_text_attention_mask": torch.ones((bsz, enc_len + 3)),
    }
    handler._execute_service_generate_diffusion(
        payload=payload,
        generate_kwargs=gen_kwargs,
        seed_param=[101, 202],
        infer_method="ode",
        shift=1.0,
        audio_cover_strength=1.0,
        flow_edit_ctx=mismatch_ctx,
    )
    assert len(model.decoder.calls) == 8  # 2 calls per step on shape mismatch
    assert all(c["use_cache"] is True and c["kv_id"] is not None for c in model.decoder.calls)
    # Step 0 & Step 3 share non-CFG src/tar caches; Step 1 & Step 2 share CFG src/tar caches
    assert model.decoder.calls[0]["kv_id"] == model.decoder.calls[6]["kv_id"]
    assert model.decoder.calls[1]["kv_id"] == model.decoder.calls[7]["kv_id"]
    assert model.decoder.calls[2]["kv_id"] == model.decoder.calls[4]["kv_id"]
    assert model.decoder.calls[3]["kv_id"] == model.decoder.calls[5]["kv_id"]


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for _fast_decoder_forward sync test")
def test_windowed_cfg_fast_decoder_forward_zero_item_syncs(monkeypatch: pytest.MonkeyPatch):
    import torch

    if importlib.util.find_spec("transformers") is None:
        pytest.skip("transformers required for windowed CFG cache verification")

    _install_overlay_packages(monkeypatch)
    from acestep.api import kernels as kernels_mod

    orig_item = torch.Tensor.item
    item_sync_count = 0

    class _NoSyncTimestep(torch.Tensor):
        def item(self, *args: Any, **kwargs: Any):
            nonlocal item_sync_count
            item_sync_count += 1
            return orig_item(self, *args, **kwargs)

    seen_batches: list[int] = []

    class _StubDecoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(use_cache=True)

        def forward(
            self,
            hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            timestep_r: torch.Tensor,
            attention_mask: torch.Tensor | None,
            encoder_hidden_states: torch.Tensor | None,
            encoder_attention_mask: torch.Tensor | None,
            context_latents: torch.Tensor | None,
            use_cache: bool | None = None,
            past_key_values: Any = None,
        ) -> tuple[torch.Tensor, Any]:
            seen_batches.append(int(hidden_states.shape[0]))
            return (hidden_states * 0.5, past_key_values)

    class _StubModel:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(is_turbo=False)
            self.decoder = _StubDecoder()

        def generate_audio(self, **kwargs: Any) -> dict[str, Any]:
            from transformers.cache_utils import DynamicCache, EncoderDecoderCache

            steps = int(kwargs.get("infer_steps") or 4)
            shift = float(kwargs.get("shift") or 1.0)
            custom_ts = kwargs.get("timesteps")
            if custom_ts is not None:
                sched = [float(v) for v in (custom_ts.tolist() if torch.is_tensor(custom_ts) else custom_ts)]
                if len(sched) >= 2 and sched[-1] == 0.0:
                    sched = sched[:-1]
            else:
                sched = []
                for i in range(steps):
                    lin = 1.0 - float(i) / float(steps)
                    sched.append((shift * lin) / (1.0 + (shift - 1.0) * lin) if abs(shift - 1.0) > 1e-6 else lin)

            kv = EncoderDecoderCache(DynamicCache(), DynamicCache())
            x = torch.randn((2, 8, 4))
            enc = torch.randn((2, 3, 4))
            for t_val in sched:
                t_tensor = torch.full((2,), t_val, dtype=torch.float32).as_subclass(_NoSyncTimestep)
                out = self.decoder(
                    hidden_states=x,
                    timestep=t_tensor,
                    timestep_r=t_tensor,
                    attention_mask=torch.ones((2, 8)),
                    encoder_hidden_states=enc,
                    encoder_attention_mask=torch.ones((2, 3)),
                    context_latents=x,
                    use_cache=True,
                    past_key_values=kv,
                )
                assert out[0].shape == (2, 8, 4)
            return {"ok": True}

    model = _StubModel()
    kernels_mod.install_windowed_cfg_acceleration(model)

    # 1. Standard Euler with infer_steps=5, shift=3.0, cfg_interval=[0.7, 1.0] -> zero .item() calls!
    #    t_sched for steps=5, shift=3.0: [1.0, 0.9231, 0.8182, 0.6667, 0.4286]
    #    Steps 0,1,2 (>= 0.7) keep full CFG batch=2; steps 3,4 (< 0.7) slice to half-batch=1.
    item_sync_count = 0
    seen_batches.clear()
    model.generate_audio(
        infer_steps=5,
        shift=3.0,
        diffusion_guidance_scale=7.0,
        cfg_interval_start=0.7,
        cfg_interval_end=1.0,
        sampler_mode="euler",
    )
    assert item_sync_count == 0
    assert seen_batches == [2, 2, 2, 1, 1]

    # 2. Custom timesteps tensor with shift=1.0, cfg_interval=[0.3, 0.8] -> zero .item() calls in loop!
    item_sync_count = 0
    seen_batches.clear()
    model.generate_audio(
        infer_steps=4,
        shift=1.0,
        timesteps=torch.tensor([0.95, 0.70, 0.45, 0.20, 0.0], dtype=torch.float32),
        diffusion_guidance_scale=7.0,
        cfg_interval_start=0.3,
        cfg_interval_end=0.8,
        sampler_mode="euler",
    )
    assert item_sync_count == 0
    assert seen_batches == [1, 2, 2, 1]

    # 3. Non-Euler sampler (heun) disables static cursor safely and still windows accurately
    item_sync_count = 0
    seen_batches.clear()
    model.generate_audio(
        infer_steps=4,
        shift=1.0,
        timesteps=torch.tensor([0.95, 0.50, 0.10], dtype=torch.float32),
        diffusion_guidance_scale=7.0,
        cfg_interval_start=0.3,
        cfg_interval_end=0.8,
        sampler_mode="heun",
    )
    assert seen_batches == [1, 2, 1]
    assert item_sync_count == 3  # explicitly read timestep directly instead of risking a stale cursor


# ---------------------------------------------------------------------------
# 2. Structured MusicLayout + midi_events Conditioning (Zero Dead Helpers)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for layout conditioning tensor proof")
def test_structured_music_layout_and_midi_events_conditioning_runtime(monkeypatch: pytest.MonkeyPatch):
    import torch

    _install_overlay_packages(monkeypatch)
    from acestep.api import job_generation_setup as jgs
    from acestep.api.http import release_task_models as rtm
    from acestep.core.generation.handler import service_generate_execute as sge_mod

    # Zero dead legacy helper
    assert not hasattr(jgs, "format_music_layout_conditioning")

    req = rtm.GenerateMusicRequest(
        prompt="punchy analog funk",
        sections=[
            {"label": "Intro", "startBar": 0, "endBar": 2, "chords": ["Am7", "D9"], "activeTracks": ["drums", "bass"]},
            {"label": "Chorus", "startBar": 2, "endBar": 4, "chords": ["Gmaj7", "Em7"], "activeTracks": ["vocals", "guitar"]},
        ],
        midi_events=[
            {"pitch": 60, "start_sec": 0.4, "end_sec": 1.2, "velocity": 115},
            {"pitch": 67, "start_sec": 2.0, "end_sec": 3.0, "velocity": 96},
        ],
        lego_context_track_ids=["drums", "bass"],
        audio_code_string="<|audio_code_7|>",
    )
    setup = jgs.build_generation_setup(
        req=req,
        caption="punchy analog funk",
        lyrics="[Verse]\nkeep moving",
        bpm=120,
        key_scale="A minor",
        time_signature="4",
        audio_duration=8.0,
        thinking=False,
        sample_mode=False,
        format_has_duration=False,
        use_cot_caption=False,
        use_cot_language=False,
        lm_top_k=0,
        lm_top_p=0.9,
        parse_timesteps=lambda _t: None,
        is_instrumental=lambda _l: False,
        default_dit_instruction="Generate music",
        task_instructions={},
    )
    assert setup.params.caption == "punchy analog funk"
    assert "[Intro 0-2 | chords=Am7,D9 | tracks=drums,bass]" in setup.params.lyrics
    assert "[Chorus 2-4 | chords=Gmaj7,Em7 | tracks=vocals,guitar]" in setup.params.lyrics
    assert "[MIDI notes=2 pcs=0,7 roles=melody]" in setup.params.lyrics
    assert "[LegoContext drums,bass]" in setup.params.lyrics

    # Untrained synthetic 64-dim sin/cos latent corruption MUST be absent; midi_events & sections remain structured metadata
    assert not hasattr(jgs, "build_layout_conditioning_tensor")
    assert len(setup.extras.music_layout["midi_events"]) == 2
    assert len(setup.extras.music_layout["sections"]) == 2

    # Verify _execute_service_generate_diffusion passes precomputed_lm_hints_25Hz through uncorrupted
    captured: dict[str, Any] = {}

    class _CaptureModel:
        def prepare_condition(self, **kwargs: Any):
            captured["hints_prepare"] = kwargs["precomputed_lm_hints_25Hz"].clone()
            b = int(kwargs["text_hidden_states"].shape[0])
            return kwargs["text_hidden_states"], torch.ones((b, 4)), kwargs["src_latents"]

        def generate_audio(self, **kwargs: Any):
            captured["hints_gen"] = kwargs["precomputed_lm_hints_25Hz"].clone()
            return {"target_latents": kwargs["src_latents"].clone(), "time_costs": {}}

    class _CapHandler(sge_mod.ServiceGenerateExecuteMixin):
        def __init__(self) -> None:
            self.device = "cpu"
            self.dtype = torch.float32
            self.model = _CaptureModel()
            self.silence_latent = torch.zeros((1, 100, 64), dtype=torch.float32)
            self.use_flash_attention = False

        def _load_model_context(self, _name: str):
            import contextlib
            return contextlib.nullcontext()

        def _check_cancel(self) -> None:
            return None

    cap_handler = _CapHandler()
    base_hints = torch.zeros((1, 100, 64), dtype=torch.float32)
    payload = {
        "text_hidden_states": torch.zeros((1, 4, 64)),
        "text_attention_mask": torch.ones((1, 4)),
        "lyric_hidden_states": torch.zeros((1, 4, 64)),
        "lyric_attention_mask": torch.ones((1, 4)),
        "refer_audio_acoustic_hidden_states_packed": torch.zeros((1, 100, 64)),
        "refer_audio_order_mask": torch.zeros((1,), dtype=torch.long),
        "src_latents": torch.zeros((1, 100, 64)),
        "chunk_mask": torch.ones((1, 100, 64)),
        "is_covers": torch.tensor([False]),
        "precomputed_lm_hints_25Hz": base_hints.clone(),
        "music_layout": setup.extras.music_layout,
        "non_cover_text_hidden_states": None,
        "non_cover_text_attention_masks": None,
        "flow_edit_ctx": None,
    }
    gen_kwargs = cap_handler._build_service_generate_kwargs(
        payload=payload,
        seed_param=[1],
        infer_steps=4,
        guidance_scale=1.0,
        audio_cover_strength=1.0,
        cover_noise_strength=0.0,
        infer_method="ode",
        use_adg=False,
        cfg_interval_start=0.0,
        cfg_interval_end=1.0,
        shift=1.0,
        timesteps=None,
    )
    cap_handler._execute_service_generate_diffusion(
        payload=payload,
        generate_kwargs=gen_kwargs,
        seed_param=[1],
        infer_method="ode",
        shift=1.0,
        audio_cover_strength=1.0,
        flow_edit_ctx=None,
    )
    assert "hints_prepare" in captured and "hints_gen" in captured
    assert torch.equal(captured["hints_prepare"], base_hints)
    assert torch.equal(captured["hints_prepare"], captured["hints_gen"])


# ---------------------------------------------------------------------------
# 3. nanovllm.py Blackwell sm_120 Attention & Active FP8 KV Cache Quantization
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for FP8 KV-cache runtime proof")
def test_nanovllm_blackwell_attention_and_active_fp8_kv_cache(monkeypatch: pytest.MonkeyPatch):
    import torch

    _install_overlay_packages(monkeypatch)
    from acestep.api import nanovllm as nv

    # Attention backend enforcement rejects cutile explicitly
    assert nv.resolve_attention_backend("flash_attn_2") == "flash_attn_2"
    assert nv.resolve_attention_backend("sdpa") == "sdpa"
    with pytest.raises(ValueError, match="cutile"):
        nv.resolve_attention_backend("cutile")

    assert nv.resolve_kv_cache_dtype("fp8_e4m3") == torch.float8_e4m3fn
    assert nv.resolve_kv_cache_dtype("bf16") == torch.bfloat16

    # Build real Attention layer holding BF16 paged KV cache and hook via install_attention_and_kv_cache
    num_blocks, block_size, num_kv_heads, head_dim = 4, 8, 2, 16

    class _MockAttention(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = num_kv_heads
            self.num_kv_heads = num_kv_heads
            self.scale = head_dim ** -0.5
            self.k_cache = torch.zeros((num_blocks, block_size, num_kv_heads, head_dim), dtype=torch.bfloat16)
            self.v_cache = torch.zeros((num_blocks, block_size, num_kv_heads, head_dim), dtype=torch.bfloat16)

        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            raise AssertionError("Hooked FP8 forward must replace vanilla forward")

    attn = _MockAttention()
    model = torch.nn.Module()
    model.attn = attn
    runner = types.SimpleNamespace(model=model, graphs={"stale": True}, graph_vars={"x": 1}, kv_cache=None)

    ctx_box: dict[str, Any] = {}
    summary = nv.install_attention_and_kv_cache(
        runner,
        attention_backend="flash_attn_2",
        kv_dtype="fp8_e4m3",
        get_context_fn=lambda: ctx_box["ctx"],
    )
    assert summary == {"backend": "flash_attn_2", "kv_dtype": "fp8_e4m3", "layers": 1}
    assert runner.graphs == {}  # stale BF16 CUDA graphs invalidated
    assert attn.k_cache.dtype == torch.float8_e4m3fn
    assert attn.v_cache.dtype == torch.float8_e4m3fn
    assert attn.k_cache.element_size() == 1  # exact 50% byte savings vs 2-byte BF16

    torch.manual_seed(11)
    seq_len = 5
    q = torch.randn((seq_len, num_kv_heads, head_dim), dtype=torch.bfloat16)
    k = torch.randn((seq_len, num_kv_heads, head_dim), dtype=torch.bfloat16)
    v = torch.randn((seq_len, num_kv_heads, head_dim), dtype=torch.bfloat16)

    # 1) Prefill write through hooked forward -> populates FP8 k_cache/v_cache + per-head scales
    ctx_box["ctx"] = types.SimpleNamespace(
        is_prefill=True,
        slot_mapping=torch.arange(seq_len, dtype=torch.long),
        cu_seqlens_q=torch.tensor([0, seq_len], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, seq_len], dtype=torch.int32),
        max_seqlen_q=seq_len,
        max_seqlen_k=seq_len,
        block_tables=None,
        context_lens=None,
    )
    out_prefill = attn(q, k, v)
    assert out_prefill.shape == q.shape
    assert float(attn.k_scale[0, :seq_len].max().item()) > 0.0
    assert float(attn.v_scale[0, :seq_len].max().item()) > 0.0

    # 2) Decode step reads paged FP8 KV blocks via KvQuantizer.gather_dequantized + attends against all 6 tokens
    q_dec = torch.randn((1, num_kv_heads, head_dim), dtype=torch.bfloat16)
    k_new = torch.randn((1, num_kv_heads, head_dim), dtype=torch.bfloat16)
    v_new = torch.randn((1, num_kv_heads, head_dim), dtype=torch.bfloat16)
    ctx_box["ctx"] = types.SimpleNamespace(
        is_prefill=False,
        slot_mapping=torch.tensor([seq_len], dtype=torch.long),
        block_tables=torch.tensor([[0]], dtype=torch.long),
        context_lens=torch.tensor([seq_len + 1], dtype=torch.int32),
    )
    out_decode = attn(q_dec, k_new, v_new)  # [1, 1, H, D]
    assert out_decode.shape == (1, 1, num_kv_heads, head_dim)

    # Exact BF16 decode reference over concatenated [k, k_new] / [v, v_new]
    k_all = torch.cat([k, k_new], dim=0).float()
    v_all = torch.cat([v, v_new], dim=0).float()
    scores = torch.einsum("hd,khd->hk", q_dec[0].float(), k_all) * (head_dim ** -0.5)
    ref_dec = torch.einsum("hk,khd->hd", torch.softmax(scores, dim=-1), v_all)
    cos = torch.nn.functional.cosine_similarity(out_decode[0, 0].float().reshape(-1), ref_dec.reshape(-1), dim=0)
    assert float(cos.item()) > 0.995
    assert float((out_decode[0, 0].float() - ref_dec).abs().max().item()) < 0.06


# ---------------------------------------------------------------------------
# 4. 4B LM Fail-Closed Defaults + ScragVAE Loader + stage.py Manifest Hashing
# ---------------------------------------------------------------------------


def test_lm_4b_defaults_scragvae_loader_and_stage_manifest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _install_overlay_packages(monkeypatch)

    # 4a. model_init_service & reinitialize_route default to acestep-5Hz-lm-4B
    dl_mod = types.ModuleType("acestep.model_downloader")
    dl_mod.get_checkpoints_dir = lambda: tmp_path
    monkeypatch.setitem(sys.modules, "acestep.model_downloader", dl_mod)
    gpu_cfg = types.ModuleType("acestep.gpu_config")
    gpu_cfg.VRAM_AUTO_OFFLOAD_THRESHOLD_GB = 16.0
    gpu_cfg.get_gpu_config = lambda: types.SimpleNamespace(gpu_memory_gb=96.0)
    gpu_cfg.set_global_gpu_config = lambda _c: None
    monkeypatch.setitem(sys.modules, "acestep.gpu_config", gpu_cfg)
    llm_init = types.ModuleType("acestep.api.startup_llm_init")
    llm_init.initialize_llm_at_startup = lambda **kw: None
    monkeypatch.setitem(sys.modules, "acestep.api.startup_llm_init", llm_init)
    for stub_name in (
        "acestep.api.http.separate",
        "acestep.api.http.watermark",
        "acestep.api.nanovllm",
        "acestep.api.kernels",
        "acestep.api.gpu",
    ):
        monkeypatch.setitem(sys.modules, stub_name, types.ModuleType(stub_name))

    from acestep.api import startup_model_init as smi

    monkeypatch.delenv("ACESTEP_LM_MODEL_PATH", raising=False)
    assert smi._resolve_lm_model_name(lambda x: x, 24.0) == "acestep-5Hz-lm-4B"
    assert smi._resolve_lm_model_name(lambda x: x, 96.0) == "acestep-5Hz-lm-4B"

    # 4b. training/loader.py resolves ACESTEP_VAE_CHECKPOINT=scragvae cleanly & fails closed if missing
    if not HAS_TORCH:
        torch_stub = types.ModuleType("torch")
        torch_stub.bfloat16 = "bf16"
        torch_stub.float16 = "fp16"
        torch_stub.float32 = "fp32"
        monkeypatch.setitem(sys.modules, "torch", torch_stub)
    loaded_vae_paths: list[str] = []

    class _FakeOobleck:
        @classmethod
        def from_pretrained(cls, path: str):
            loaded_vae_paths.append(path)
            return cls()

        def to(self, **_kw: Any):
            return self

        def eval(self):
            return self

    diffusers_stub = types.ModuleType("diffusers")
    diffusers_models = types.ModuleType("diffusers.models")
    diffusers_models.AutoencoderOobleck = _FakeOobleck
    diffusers_stub.models = diffusers_models
    monkeypatch.setitem(sys.modules, "diffusers", diffusers_stub)
    monkeypatch.setitem(sys.modules, "diffusers.models", diffusers_models)
    from acestep.training import loader as train_loader

    scrag_dir = tmp_path / "scragvae"
    scrag_dir.mkdir(parents=True)
    monkeypatch.setenv("ACESTEP_VAE_CHECKPOINT", "scragvae")
    assert train_loader.resolve_vae_checkpoint_path(str(tmp_path)) == scrag_dir
    train_loader.load_vae(str(tmp_path))
    assert loaded_vae_paths == [str(scrag_dir)]
    monkeypatch.setenv("ACESTEP_VAE_CHECKPOINT", "nonexistent_vae")
    with pytest.raises(FileNotFoundError, match="VAE directory not found"):
        train_loader.load_vae(str(tmp_path))
    monkeypatch.delenv("ACESTEP_VAE_CHECKPOINT", raising=False)

    # 4c. worker/stage.py real hashing + composite SHA-256 + atomic manifest update
    stage_mod = _load_module("worker_stage_runtime_test", WORKER_DIR / "stage.py")
    ckpt_dir = tmp_path / "acestep-5Hz-lm-4B"
    ckpt_dir.mkdir()
    (ckpt_dir / "model-00001-of-00002.safetensors").write_bytes(b"shard-one-payload")
    (ckpt_dir / "model-00002-of-00002.safetensors").write_bytes(b"shard-two-payload")
    staged = stage_mod.collect_local_files(ckpt_dir)
    assert len(staged) == 2
    comp = stage_mod.composite_sha256(staged)
    assert len(comp) == 64

    manifest_copy = tmp_path / "weights.json"
    manifest_copy.write_text((WORKER_DIR / "weights.json").read_text(encoding="utf-8"), encoding="utf-8")
    updated = stage_mod.update_weights_manifest(
        manifest_copy,
        model_id="acestep-5Hz-lm-4B",
        sha256_hex=comp,
        shards={f.relative_path: f.sha256 for f in staged},
    )
    assert updated["sha256"] == comp
    assert updated["status"] == "verified-gcs"
    assert len(updated["shards"]) == 2
    # Reject invalid non-64-hex hash
    with pytest.raises(ValueError, match="64-hex"):
        stage_mod.update_weights_manifest(manifest_copy, model_id="acestep-5Hz-lm-4B", sha256_hex="not-a-sha256")


# ---------------------------------------------------------------------------
# 5. VibE-SVC2 F0 Vibrato Synthesis & Vocal-Fry Subharmonic Correction
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_NUMPY, reason="NumPy required for VibE-SVC2 F0 DSP tests")
def test_vibe_svc2_f0_vibrato_and_vocal_fry_subharmonic_correction(monkeypatch: pytest.MonkeyPatch):
    import numpy as np

    _install_overlay_packages(monkeypatch)
    audio_utils = types.ModuleType("acestep.audio_utils")
    audio_utils.read_audio_array = lambda *_a, **_kw: (np.zeros((16000, 1), dtype=np.float32), 16000)
    audio_utils.write_audio_array = lambda p, *_a, **_kw: p
    audio_utils.resample_audio = lambda x, *_a, **_kw: x
    monkeypatch.setitem(sys.modules, "acestep.audio_utils", audio_utils)

    if importlib.util.find_spec("rotary_embedding_torch") is None:
        rot = types.ModuleType("rotary_embedding_torch")
        rot.RotaryEmbedding = object
        rot.apply_rotary_emb = lambda *a, **kw: None
        monkeypatch.setitem(sys.modules, "rotary_embedding_torch", rot)

    pytest.importorskip("torch")
    from acestep.api.http import swap as swap_mod

    # 5a. Schema accepts both snake_case and camelCase VibE-SVC2 fields (strict numeric fry_correction, default 0.0)
    r1 = swap_mod.SwapRequest(
        src_audio_path="https://cdn.example.com/a.wav",
        model_url="https://cdn.example.com/m.pth",
        model_digest="a" * 64,
        vibrato_rate=5.8,
        vibrato_depth=45.0,
        fry_correction=0.8,
    )
    assert r1.vibrato_rate == 5.8 and r1.vibrato_depth == 45.0 and r1.fry_correction == 0.8

    r2 = swap_mod.InstantSwapRequest(
        src_audio_path="https://cdn.example.com/a.wav",
        ref_audio_path="https://cdn.example.com/r.wav",
        vibratoRate=6.2,
        vibratoDepth=55.0,
        fryCorrection=0.0,
    )
    assert r2.vibrato_rate == 6.2 and r2.vibrato_depth == 55.0 and r2.fry_correction == 0.0

    # 5b. Subharmonic vocal fry (f/2) + octave doubling (2*f) repair while preserving real musical fifth (330 Hz) & silence (0 Hz)
    f0 = np.zeros(120, dtype=np.float64)
    f0[10:70] = 220.0
    f0[28:32] = 110.0  # 4-frame subharmonic vocal fry dip (f/2)
    f0[48:51] = 440.0  # 3-frame octave-doubling spike (2f)
    f0[70:100] = 330.0  # genuine sustained musical fifth (3/2 * 220 Hz)
    repaired = swap_mod.correct_vocal_fry_f0(f0, frame_rate_hz=100.0)
    assert np.all(repaired[:10] == 0.0) and np.all(repaired[100:] == 0.0)
    assert float(np.max(np.abs(repaired[28:32] - 220.0))) < 1.0
    assert float(np.max(np.abs(repaired[48:51] - 220.0))) < 1.0
    assert float(np.max(np.abs(repaired[70:100] - 330.0))) < 1.0

    # 5c. Vibrato rate/depth modulation FFT lock on 440 Hz sustained note
    f0_flat = np.full(240, 440.0, dtype=np.float64)
    f0_vib = swap_mod.apply_vibe_svc_f0_controls(
        f0_flat,
        frame_rate_hz=100.0,
        vibrato_rate=6.0,
        vibrato_depth=60.0,
        fry_correction=1.0,
    )
    cents = 1200.0 * np.log2(f0_vib[40:200] / 440.0)
    assert abs(float(np.mean(cents))) < 2.0
    peak_cents = float(np.max(np.abs(cents)))
    assert 50.0 <= peak_cents <= 66.0, f"Unexpected vibrato depth: {peak_cents:.2f} cents"
    freqs = np.fft.rfftfreq(len(cents), d=1.0 / 100.0)
    spec = np.abs(np.fft.rfft(cents * np.hanning(len(cents))))
    dom_hz = float(freqs[int(np.argmax(spec))])
    assert abs(dom_hz - 6.0) <= 0.7, f"Expected ~6.0 Hz vibrato, got {dom_hz:.2f} Hz"


# ---------------------------------------------------------------------------
# 6. pretrain.py SIGTERM Graceful Flush + Exit Code 75 Auto-Retry
# ---------------------------------------------------------------------------


def test_pretrain_sigterm_graceful_flush_and_exit_75(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    refenc_stub = types.ModuleType("refenc")
    refenc_stub.train_reference_encoder = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "refenc", refenc_stub)
    corpus_stub = types.ModuleType("corpus")
    corpus_stub.build_and_prepare_clean_corpus = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "corpus", corpus_stub)
    audio_stub = types.ModuleType("audio")
    audio_stub.read_audio = lambda *a, **kw: (None, 48000)
    monkeypatch.setitem(sys.modules, "audio", audio_stub)
    if not HAS_TORCH:
        torch_stub = types.ModuleType("torch")
        monkeypatch.setitem(sys.modules, "torch", torch_stub)
    if not HAS_NUMPY:
        np_stub = types.ModuleType("numpy")
        monkeypatch.setitem(sys.modules, "numpy", np_stub)

    pretrain_mod = _load_module("worker_train_pretrain_runtime_test", TRAIN_DIR / "pretrain.py")

    assert pretrain_mod.EXIT_CODE_RESUME == 75
    assert pretrain_mod.DEFAULT_MILESTONE_SYNC_SEC == 45.0

    # Zero-regex milestone parsing
    assert pretrain_mod._parse_milestone_step("HSVC-Base-48k_25k.pth") == 25000
    assert pretrain_mod._parse_milestone_step("HSVC-Base-48k_150k.pth") == 150000
    assert pretrain_mod._parse_milestone_step("G_latest.pth") is None
    assert pretrain_mod._parse_milestone_step("README.txt") is None

    # Spawn a real Python subprocess that traps SIGTERM and writes latest_ckpt.pt on exit
    ckpt_dir = tmp_path / "exp"
    ckpt_dir.mkdir()
    child_script = tmp_path / "child_trainer.py"
    child_script.write_text(
        "import signal, sys, time\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[1])\n"
        "def _h(s, _f):\n"
        "    (out / 'latest_ckpt.pt').write_bytes(b'flushed-on-sigterm')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, _h)\n"
        "while True:\n"
        "    time.sleep(0.05)\n",
        encoding="utf-8",
    )

    uploads: dict[str, bytes] = {}

    class _FakeBlob:
        def __init__(self, name: str) -> None:
            self.name = name

        def upload_from_filename(self, filename: str, timeout: int = 600) -> None:
            uploads[self.name] = Path(filename).read_bytes()

        def upload_from_string(self, data: str | bytes, content_type: str = "") -> None:
            uploads[self.name] = data.encode("utf-8") if isinstance(data, str) else bytes(data)

    class _FakeBucket:
        name = "test-bucket"

        def blob(self, name: str) -> _FakeBlob:
            return _FakeBlob(name)

    import subprocess as _real_subproc

    real_popen = _real_subproc.Popen
    monkeypatch.setattr(
        pretrain_mod.subprocess,
        "Popen",
        lambda _cmd, **kw: real_popen([sys.executable, str(child_script), str(ckpt_dir)], **kw),
    )

    pretrain_mod._STOP_REQUESTED.clear()
    import threading
    import time

    def _trigger_stop() -> None:
        time.sleep(0.25)
        pretrain_mod._STOP_REQUESTED.set()

    t = threading.Thread(target=_trigger_stop, daemon=True)
    t.start()
    try:
        completed = pretrain_mod._run_hsvc_stage(
            stage_name="stage1-test",
            manifest_path=tmp_path / "manifest.json",
            feat_dir=tmp_path / "feats",
            out_dir=ckpt_dir,
            export_prefix="HSVC-Base-48k",
            target_steps=1000,
            batch_size=8,
            num_workers=0,
            lr_g=1e-4,
            lr_d=1e-4,
            warmup_steps=10,
            adv_warmup=20,
            swap_start=30,
            singing_ratio=0.3,
            save_every=100,
            resume=False,
            reset_scheduler=False,
            run_start_mono=time.monotonic(),
            max_wall_sec=60,
        )
    finally:
        pretrain_mod._STOP_REQUESTED.clear()
    assert completed is False
    local_ckpt = ckpt_dir / "latest_ckpt.pt"
    assert local_ckpt.read_bytes() == b"flushed-on-sigterm"
    pretrain_mod._flush_checkpoint_for_resume(
        _FakeBucket(),
        "hsvc-clean",
        {"stage": 1, "completed": False},
        ckpt_dir,
        local_ckpt,
    )
    assert uploads["hsvc-clean/checkpoints/resume/latest_ckpt.pt"] == b"flushed-on-sigterm"
    assert "hsvc-clean/checkpoints/resume/stage.json" in uploads


def test_pretrain_stage2_mastering_config_and_studio_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("torch")
    import time
    import numpy as np

    sys.path.insert(0, str(TRAIN_DIR))
    try:
        pretrain_mod = _load_module("train_pretrain_stage2_test", TRAIN_DIR / "pretrain.py")
    finally:
        if str(TRAIN_DIR) in sys.path:
            sys.path.remove(str(TRAIN_DIR))

    from hsvc.vc.pretrain import get_config_path

    base_cfg = json.loads(Path(get_config_path("48000_v4_spec")).read_text(encoding="utf-8"))
    s2_path = pretrain_mod._build_stage2_config(
        tmp_path,
        stft_mag_weight=9.0,
        stft_sc_weight=4.5,
        mel_weight=34.0,
        ema_decay=0.9995,
    )
    assert Path(get_config_path(str(s2_path))) == s2_path
    s2_cfg = json.loads(s2_path.read_text(encoding="utf-8"))
    # Strict architecture parity with Stage 1 checkpoint
    assert s2_cfg["model"] == base_cfg["model"]
    assert s2_cfg["train"]["stft_mag_weight"] == 9.0
    assert s2_cfg["train"]["stft_sc_weight"] == 4.5
    assert s2_cfg["train"]["mel_weight"] == 34.0
    assert s2_cfg["train"]["ema_decay"] == 0.9995

    # Studio eval metrics sanity: identical audio -> 0.0 L1, 0.0 dB delta, 1.0 flatness ratio
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(7)
    sig = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) + 0.05 * rng.standard_normal(sr)).astype(np.float32)
    same = pretrain_mod._multiband_stft_l1(sig, sig, sr=sr)
    assert same["0-4k"] == 0.0 and same["4-12k"] == 0.0 and same["12-24k"] == 0.0
    assert abs(same["db_delta_4-12k"]) < 1e-3
    assert abs(same["db_delta_12-24k"]) < 1e-3
    assert abs(same["hf_flat_ratio"] - 1.0) < 1e-3

    quieter = pretrain_mod._multiband_stft_l1(sig, sig * 0.5, sr=sr)
    assert abs(quieter["db_delta_12-24k"] - (-6.02)) < 0.05

    # Verify _run_hsvc_stage forwards custom config_arg and swap_disc_weight=0.0
    seen_cmds: list[list[str]] = []

    class _FakeProc:
        returncode = 0

        def poll(self):
            return 0

    def _fake_popen(cmd, **_kw):
        seen_cmds.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr(pretrain_mod.subprocess, "Popen", _fake_popen)
    ok = pretrain_mod._run_hsvc_stage(
        stage_name="stage2-polish-test",
        manifest_path=tmp_path / "manifest.json",
        feat_dir=tmp_path / "feats",
        out_dir=tmp_path,
        export_prefix="HSVC-Base-48k",
        target_steps=340000,
        batch_size=48,
        num_workers=4,
        lr_g=4.5e-5,
        lr_d=1.2e-5,
        warmup_steps=1000,
        adv_warmup=0,
        swap_start=0,
        singing_ratio=0.75,
        save_every=5000,
        resume=True,
        reset_scheduler=True,
        run_start_mono=time.monotonic(),
        max_wall_sec=3600,
        config_arg=str(s2_path),
        swap_disc_weight=0.0,
    )
    assert ok is True
    assert len(seen_cmds) == 1
    cmd = seen_cmds[0]
    assert cmd[cmd.index("--config") + 1] == str(s2_path)
    assert cmd[cmd.index("--swap-disc-weight") + 1] == "0"
    assert cmd[cmd.index("--lr-g") + 1] == "4.5e-05"
    assert cmd[cmd.index("--lr-d") + 1] == "1.2e-05"


# ---------------------------------------------------------------------------
# 7. corpora.py Commercial-Clean Registry & Hard Blocklist
# ---------------------------------------------------------------------------


def test_corpora_registry_approves_clean_and_blocks_all_forbidden_datasets():
    corpora = _load_module("retrain_corpora_runtime_test", RETRAIN_DIR / "corpora.py")

    # Approved corpora validate cleanly for their intended targets
    clean_6stem = {
        "provenance": [
            {"corpus_id": "spdmx", "source": "SPDMX", "license": "CC-BY-4.0"},
            {"corpus_id": "guitarset", "source": "GuitarSet", "license": "CC-BY-4.0"},
            {"corpus_id": "vocalset", "source": "VocalSet", "license": "CC-BY-4.0"},
        ]
    }
    res = corpora.validate_manifest_for_target(clean_6stem, target="6stem")
    assert res["verified"] is True and res["target"] == "6stem"

    # SPDMX vocal caveat: SPDMX alone MUST fail for 6stem and hsvc (no vocals in SPDMX!)
    spdmx_only = {"provenance": [{"corpus_id": "spdmx", "source": "SPDMX", "license": "CC-BY-4.0"}]}
    with pytest.raises(ValueError, match="vocal"):
        corpora.validate_manifest_for_target(spdmx_only, target="6stem")
    with pytest.raises(ValueError, match="not cleared for target 'hsvc'"):
        corpora.validate_manifest_for_target(spdmx_only, target="hsvc")
    # SPDMX + GuitarSet passes for skey and muscriptor
    skey_ok = {
        "provenance": [
            {"corpus_id": "spdmx", "source": "SPDMX", "license": "CC-BY-4.0"},
            {"corpus_id": "guitarset", "source": "GuitarSet", "license": "CC-BY-4.0"},
        ]
    }
    assert corpora.validate_manifest_for_target(skey_ok, target="skey")["verified"] is True
    assert corpora.validate_manifest_for_target(skey_ok, target="muscriptor")["verified"] is True

    # Every blocked dataset MUST be hard-rejected even if stamped MIT or CC-BY-4.0
    for forbidden in (
        "MUSDB18",
        "MUSDB18-HQ",
        "MedleyDB",
        "MAESTRO",
        "Slakh2100",
        "VoxCeleb2",
        "CrowdioSet",
        "duality-kara2",
        "Deezer-Catalog",
        "MoisesDB",
        "htdemucs",
        "bs-roformer-ep317",
    ):
        bad = {"provenance": [{"source": forbidden, "license": "CC-BY-4.0"}]}
        with pytest.raises(ValueError, match="blocklist"):
            corpora.validate_manifest_for_target(bad, target="6stem")


# ---------------------------------------------------------------------------
# 8. BSRoFormerSeparator (msst.py & separate.py) + MIMO + Beyond SDR + Drum MIDI
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for BSRoFormer runtime proof")
def test_bsroformer_msst_forward_mimo_beyond_sdr_and_neural_drum_onsets(monkeypatch: pytest.MonkeyPatch):
    import numpy as np
    import torch

    _install_overlay_packages(monkeypatch)
    sys.path.insert(0, str(RETRAIN_DIR))
    try:
        msst_mod = _load_module("retrain_msst_runtime_test", RETRAIN_DIR / "msst.py")
    finally:
        if str(RETRAIN_DIR) in sys.path:
            sys.path.remove(str(RETRAIN_DIR))

    from acestep.api.http import separate as sep_mod

    # Zero backward-compat aliases
    assert not hasattr(msst_mod, "CleanBandSplitSeparator")
    assert not hasattr(sep_mod, "CleanBandSplitSeparator")

    # 8a. 6-stem forward + strict weight parity between retrain/msst.py and separate.py
    torch.manual_seed(3)
    m_train = msst_mod.BSRoFormerSeparator(
        n_stems=6, n_fft=512, hop_length=128, dim=32, depth=2, heads=4, max_bands=8, enable_onset_head=False
    ).eval()
    m_infer = sep_mod.BSRoFormerSeparator(
        n_stems=6, n_fft=512, hop_length=128, dim=32, depth=2, heads=4, max_bands=8, enable_onset_head=False
    ).eval()
    m_infer.load_state_dict(m_train.state_dict(), strict=True)

    mix = torch.randn((1, 2, 2048), dtype=torch.float32)
    with torch.no_grad():
        y_train = m_train(mix)
        y_infer = m_infer(mix)
    assert y_train.shape == (1, 6, 2, 2048)
    assert float((y_train - y_infer).abs().max().item()) < 1e-6

    # 8b. MIMO iterative projection achieves < -90 dBFS null residual
    stem_names = ("vocals", "drums", "bass", "guitar", "piano", "other")
    raw_stems = {name: y_infer[0, i].numpy() for i, name in enumerate(stem_names)}
    proj, null_db = sep_mod.mimo_iterative_project(mix[0].numpy(), raw_stems, passes=2, residual_stem=None)
    assert null_db < -90.0
    recon = sum(proj[n] for n in stem_names)
    assert float(np.max(np.abs(recon - mix[0].numpy()))) < 1e-5

    # 8c. drum_kit Separate-and-Detect forward_with_onsets + Beyond SDR backward gradients
    m_drum = msst_mod.BSRoFormerSeparator(
        n_stems=5, n_fft=512, hop_length=128, dim=32, depth=2, heads=4, max_bands=8, enable_onset_head=True
    ).train()
    pred_stems, onset_logits, vel_pred = m_drum.forward_with_onsets(mix)
    assert pred_stems.shape == (1, 5, 2, 2048)
    assert onset_logits is not None and vel_pred is not None
    assert onset_logits.shape[:2] == (1, 5) and vel_pred.shape == onset_logits.shape
    assert float(vel_pred.min().item()) >= 0.0 and float(vel_pred.max().item()) <= 1.0

    target_stems = torch.randn_like(pred_stems)
    onset_tgt, vel_tgt = msst_mod.build_drum_onset_targets_from_stems(
        target_stems, int(onset_logits.shape[-1]), hop_length=128
    )
    total_loss, loss_metrics = msst_mod.compute_mimo_separator_loss(
        pred_stems,
        target_stems,
        mix,
        drum_pcentre_weight=0.5,
        onset_logits=onset_logits,
        onset_targets=onset_tgt,
        velocity_pred=vel_pred,
        velocity_targets=vel_tgt,
    )
    assert loss_metrics["loss_pcentre"] > 0.0 and loss_metrics["loss_onset"] > 0.0
    assert torch.isfinite(total_loss)
    total_loss.backward()
    grads = [p.grad for p in m_drum.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)

    # 8d. Neural drum onset decoding produces exact MIDI notes 36/38/42
    probs = np.full((5, 40), 0.02, dtype=np.float32)
    vels = np.full((5, 40), 0.8, dtype=np.float32)
    probs[0, 5] = 0.92  # kick -> 36
    probs[1, 15] = 0.88  # snare -> 38
    probs[3, 25] = 0.77  # hihat -> 42
    logits_t = torch.logit(torch.from_numpy(probs))
    ev_retrain = msst_mod.decode_neural_drum_onsets(logits_t, torch.from_numpy(vels), sample_rate=48000, hop_length=512)
    ev_infer = sep_mod.decode_neural_drum_onsets(probs, vels, sample_rate=48000, hop_length=512)
    assert [e["midi_note"] for e in ev_retrain] == [36, 38, 42]
    assert [e["midi_note"] for e in ev_infer] == [36, 38, 42]


# ---------------------------------------------------------------------------
# 9. BeatThisLive Strict Causality + Shift-Tolerant BCE + FP32/FP16 ONNX Runtime
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (HAS_TORCH and HAS_ORT), reason="PyTorch + ONNXRuntime required for BeatThisLive tests")
def test_beat_this_live_strict_causality_shift_bce_and_fp16_onnx(tmp_path: Path):
    import numpy as np
    import onnxruntime as ort
    import torch

    sys.path.insert(0, str(RETRAIN_DIR))
    try:
        beat_mod = _load_module("retrain_beat_runtime_test", RETRAIN_DIR / "beat.py")
    finally:
        if str(RETRAIN_DIR) in sys.path:
            sys.path.remove(str(RETRAIN_DIR))

    # Zero backward-compat alias
    assert not hasattr(beat_mod, "CausalBeatTracker")

    torch.manual_seed(13)
    model = beat_mod.BeatThisLive(n_mels=128, dim=64, depth=2, heads=4).eval()
    x = torch.randn((2, 100, 128), dtype=torch.float32)
    with torch.no_grad():
        y_orig = model(x)
    assert y_orig.shape == (2, 100, 2)

    # STRICT CAUSALITY PROOF: perturbing frames t >= 50 MUST produce exact 0.0 diff on frames 0..49
    x_mut = x.clone()
    x_mut[:, 50:, :] += 10.0 * torch.randn_like(x_mut[:, 50:, :])
    with torch.no_grad():
        y_mut = model(x_mut)
    past_diff = float((y_orig[:, :50, :] - y_mut[:, :50, :]).abs().max().item())
    future_diff = float((y_orig[:, 50:, :] - y_mut[:, 50:, :]).abs().max().item())
    assert past_diff == 0.0, f"Causality violated! Future frames leaked into past by {past_diff}"
    assert future_diff > 0.01

    # Shift-tolerant BCE proof: predicting beat 1 frame adjacent incurs far lower loss than 3 frames away
    targets = torch.zeros((1, 20, 2), dtype=torch.float32)
    targets[0, 10, 0] = 1.0
    logits_adj = torch.full((1, 20, 2), -6.0)
    logits_adj[0, 11, 0] = 6.0  # +1 frame within ±1 collar
    logits_far = torch.full((1, 20, 2), -6.0)
    logits_far[0, 13, 0] = 6.0  # +3 frames outside collar
    loss_adj = float(beat_mod.shift_tolerant_bce_loss(logits_adj, targets).item())
    loss_far = float(beat_mod.shift_tolerant_bce_loss(logits_far, targets).item())
    assert loss_adj < 0.05 and loss_far > loss_adj * 10.0

    # Export FP32 + FP16 ONNX and run both in onnxruntime on dynamic sequence length T=73
    onnx_fp32, onnx_fp16, _onnx_int8 = beat_mod.export_beat_onnx(model, tmp_path)
    assert onnx_fp32.is_file() and onnx_fp16.is_file()
    assert onnx_fp16.stat().st_size < onnx_fp32.stat().st_size * 0.7

    x_dyn = torch.randn((1, 73, 128), dtype=torch.float32)
    with torch.no_grad():
        pt_out = model(x_dyn).numpy()
    sess32 = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
    sess16 = ort.InferenceSession(str(onnx_fp16), providers=["CPUExecutionProvider"])
    ort32_out = sess32.run(None, {"log_mel": x_dyn.numpy()})[0]
    ort16_out = sess16.run(None, {"log_mel": x_dyn.numpy()})[0]
    assert ort32_out.shape == (1, 73, 2) and ort16_out.shape == (1, 73, 2)
    assert float(np.max(np.abs(ort32_out - pt_out))) < 1e-4
    assert float(np.max(np.abs(ort16_out - pt_out))) < 5e-2


# ---------------------------------------------------------------------------
# 10. ReDimNet Multi-Scale 2D<->1D + TidyVoice NAP + verify/app.py ONNX Parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (HAS_TORCH and HAS_ORT), reason="PyTorch + ONNXRuntime required for ReDimNet tests")
def test_redimnet_2d_1d_tidyvoice_nap_and_verify_onnx_parity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import numpy as np
    import torch

    if importlib.util.find_spec("python_multipart") is None:
        pm_stub = types.ModuleType("python_multipart")
        pm_stub.__version__ = "0.0.20"
        monkeypatch.setitem(sys.modules, "python_multipart", pm_stub)

    sys.path.insert(0, str(RETRAIN_DIR))
    sys.path.insert(0, str(VERIFY_DIR))
    try:
        spk_mod = _load_module("retrain_speaker_runtime_test", RETRAIN_DIR / "speaker.py")
        verify_mod = _load_module("verify_app_runtime_test", VERIFY_DIR / "app.py")
    finally:
        for d in (str(RETRAIN_DIR), str(VERIFY_DIR)):
            if d in sys.path:
                sys.path.remove(d)

    # Zero backward-compat aliases
    assert not hasattr(spk_mod, "ReDimNet2Clean")
    assert not hasattr(spk_mod, "export_redimnet2_clean_onnx")

    torch.manual_seed(17)
    model = spk_mod.ReDimNet().train()
    head = spk_mod.AAMSoftmaxHead(spk_mod.EMBED_DIM, num_speakers=8)
    mel = torch.randn((4, 72, 120), dtype=torch.float32)
    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    embs = model(mel)
    assert embs.shape == (4, 192)
    assert torch.allclose(embs.norm(dim=-1), torch.ones(4), atol=1e-5)
    loss = head(embs, labels)
    loss.backward()
    assert torch.isfinite(loss)

    # TidyVoice 2026 NAP idempotency + cross-language nuisance removal
    rng = np.random.default_rng(23)
    dim = 192
    lang_dir = rng.standard_normal(dim)
    lang_dir /= np.linalg.norm(lang_dir)
    spk_vecs = [rng.standard_normal(dim) for _ in range(6)]
    spk_vecs = [v / np.linalg.norm(v) for v in spk_vecs]
    raw_embs, sids, langs = [], [], []
    for s_idx, sv in enumerate(spk_vecs):
        for lang, sign in (("en", +0.6), ("es", -0.6)):
            v = sv + sign * lang_dir + 0.02 * rng.standard_normal(dim)
            raw_embs.append(v / np.linalg.norm(v))
            sids.append(s_idx)
            langs.append(lang)
    emb_mat = np.stack(raw_embs, axis=0).astype(np.float32)
    nap = spk_mod.compute_tidyvoice_nap_matrix(emb_mat, sids, langs, rank=4)
    assert nap.shape == (192, 192)
    assert float(np.linalg.norm(nap - nap.T)) < 1e-4  # symmetric
    assert float(np.linalg.norm(nap @ nap - nap)) < 1e-4  # idempotent P^2 = P
    # Cross-language same-speaker distance collapses under NAP
    before = float(np.linalg.norm(emb_mat[0] - emb_mat[1]))
    after = float(np.linalg.norm(nap @ emb_mat[0] - nap @ emb_mat[1]))
    assert after < before * 0.25

    # Export Mel72-embedded [B, T] ONNX and execute directly inside verify/app.py:ReDimNet2Onnx
    model.eval()
    onnx_path = tmp_path / "redimnet2_clean.onnx"
    spk_mod.export_redimnet_onnx(model, onnx_path)
    runner = verify_mod.ReDimNet2Onnx(onnx_path, threads=1)
    pcm = [rng.standard_normal(32000).astype(np.float32) * 0.1 for _ in range(2)]
    out = runner.embed(pcm)
    assert out.shape == (2, 192)
    assert np.allclose(np.linalg.norm(out, axis=1), np.ones(2, dtype=np.float32), atol=1e-4)


# ---------------------------------------------------------------------------
# 11. ChromaNet (skey.py) Pitch-Equivariant Key Classifier + ONNX Runtime
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (HAS_TORCH and HAS_ORT), reason="PyTorch + ONNXRuntime required for ChromaNet tests")
def test_skey_chromanet_pitch_equivariance_and_onnx_runtime(tmp_path: Path):
    import numpy as np
    import onnxruntime as ort
    import torch

    sys.path.insert(0, str(RETRAIN_DIR))
    try:
        skey_mod = _load_module("retrain_skey_runtime_test", RETRAIN_DIR / "skey.py")
    finally:
        if str(RETRAIN_DIR) in sys.path:
            sys.path.remove(str(RETRAIN_DIR))

    # Transposition equivariance math check: C major (0) + 7 semitones -> G major (7); A minor (21) + 3 -> C minor (12)
    chroma_dummy = np.arange(36 * 10, dtype=np.float32).reshape(36, 10)
    rolled_maj, key_maj = skey_mod.transpose_chroma_and_key(chroma_dummy, 0, 7)
    assert key_maj == 7 and np.array_equal(rolled_maj[21], chroma_dummy[0])
    _, key_min = skey_mod.transpose_chroma_and_key(chroma_dummy, 21, 3)
    assert key_min == 12

    torch.manual_seed(29)
    model = skey_mod.ChromaNet(base_ch=16).train()
    x = torch.randn((2, 36, 96), dtype=torch.float32)
    y = model(x)
    assert y.shape == (2, 24)
    loss = torch.nn.functional.cross_entropy(y, torch.tensor([0, 21]))
    loss.backward()
    assert torch.isfinite(loss)

    model.eval()
    onnx_path = skey_mod.export_skey_onnx(model, tmp_path)
    assert onnx_path.is_file()
    x_dyn = torch.randn((1, 36, 64), dtype=torch.float32)
    with torch.no_grad():
        pt_out = model(x_dyn).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"chroma36": x_dyn.numpy()})[0]
    assert ort_out.shape == (1, 24)
    assert float(np.max(np.abs(ort_out - pt_out))) < 1e-4


# ---------------------------------------------------------------------------
# 12. MuScriptor (muscriptor.py) Multi-Instrument AMT + MIDI Decode + ONNX Runtime
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (HAS_TORCH and HAS_ORT), reason="PyTorch + ONNXRuntime required for MuScriptor tests")
def test_muscriptor_amt_forward_midi_decode_and_onnx_runtime(tmp_path: Path):
    import numpy as np
    import onnxruntime as ort
    import torch

    sys.path.insert(0, str(RETRAIN_DIR))
    try:
        amt_mod = _load_module("retrain_muscriptor_runtime_test", RETRAIN_DIR / "muscriptor.py")
    finally:
        if str(RETRAIN_DIR) in sys.path:
            sys.path.remove(str(RETRAIN_DIR))

    torch.manual_seed(31)
    model = amt_mod.MuScriptor(dim=64, depth=2, heads=4).train()
    mel = torch.randn((2, 80, 229), dtype=torch.float32)
    on_l, fr_l, off_l, vel_p = model(mel)
    for t in (on_l, fr_l, off_l, vel_p):
        assert t.shape == (2, 80, 88)
    assert float(vel_p.min().item()) >= 0.0 and float(vel_p.max().item()) <= 1.0

    tgt = torch.zeros((2, 80, 88), dtype=torch.float32)
    tgt[:, 10, 39] = 1.0  # C4 (MIDI 60)
    loss = amt_mod.compute_muscriptor_loss(on_l, fr_l, off_l, vel_p, tgt, tgt, tgt, tgt * 0.8)
    loss.backward()
    assert torch.isfinite(loss)

    # MIDI piano-roll decoding recovers planted C-major triad (60, 64, 67) accurately
    on_p = np.zeros((50, 88), dtype=np.float32)
    fr_p = np.zeros((50, 88), dtype=np.float32)
    off_p = np.zeros((50, 88), dtype=np.float32)
    vel_np = np.zeros((50, 88), dtype=np.float32)
    for pitch in (60, 64, 67):
        k = pitch - amt_mod.MIDI_MIN
        on_p[5, k] = 0.95
        fr_p[5:20, k] = 0.90
        off_p[20, k] = 0.90
        vel_np[5, k] = 0.75
    notes = amt_mod.decode_piano_roll_to_midi(on_p, fr_p, off_p, vel_np, frame_sec=0.02)
    assert [n["pitch"] for n in notes] == [60, 64, 67]
    assert all(abs(n["start_sec"] - 0.10) < 1e-4 and n["end_sec"] >= 0.40 for n in notes)

    # Export ONNX and verify all 4 outputs match PyTorch on dynamic length T=55
    model.eval()
    onnx_path = amt_mod.export_muscriptor_onnx(model, tmp_path)
    assert onnx_path.is_file()
    x_dyn = torch.randn((1, 55, 229), dtype=torch.float32)
    with torch.no_grad():
        pt_outs = [o.numpy() for o in model(x_dyn)]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"log_mel": x_dyn.numpy()})
    assert len(ort_outs) == 4
    for pt_o, ort_o in zip(pt_outs, ort_outs):
        assert ort_o.shape == (1, 55, 88)
        assert float(np.max(np.abs(ort_o - pt_o))) < 1e-4
