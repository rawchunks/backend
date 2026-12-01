"""Real PyTorch CPU tests for StaticLoRALinear, StaticLoRASlot, lifecycle, and GPU-gate isolation."""
from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

OVERLAY = Path(__file__).resolve().parents[2] / "worker/overlay/acestep"


@pytest.fixture
def static_lora(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    for name, path in [
        ("acestep", OVERLAY),
        ("acestep.api", OVERLAY / "api"),
        ("acestep.core", OVERLAY / "core"),
        ("acestep.core.generation", OVERLAY / "core/generation"),
        ("acestep.core.generation.handler", OVERLAY / "core/generation/handler"),
        ("acestep.core.generation.handler.lora", OVERLAY / "core/generation/handler/lora"),
    ]:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
    for mod in (
        "acestep.core.generation.handler.lora.adapter",
        "acestep.core.generation.handler.lora.lifecycle",
        "acestep.api.gpu",
    ):
        monkeypatch.delitem(sys.modules, mod, raising=False)
    adapter = importlib.import_module("acestep.core.generation.handler.lora.adapter")
    lifecycle = importlib.import_module("acestep.core.generation.handler.lora.lifecycle")
    gpu = importlib.import_module("acestep.api.gpu")
    return SimpleNamespace(torch=torch, adapter=adapter, lifecycle=lifecycle, gpu=gpu)


def _make_mini_decoder(torch, hidden: int = 8, num_layers: int = 2):
    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(hidden, hidden, bias=False)
            self.k_proj = torch.nn.Linear(hidden, hidden, bias=False)
            self.v_proj = torch.nn.Linear(hidden, hidden, bias=False)
            self.o_proj = torch.nn.Linear(hidden, hidden, bias=False)

        def forward(self, x):
            return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()
            self.cross_attn = Attn()

        def forward(self, x):
            return self.cross_attn(self.self_attn(x))

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer() for _ in range(num_layers)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    torch.manual_seed(13)
    return Decoder()


def _write_adapter_dir(root: Path, slot, *, rank: int, alpha: float, seed: int, model_name: str = "acestep-v15-xl-sft"):
    import torch
    from safetensors.torch import save_file

    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for key, mod in slot.modules.items():
        a = torch.randn((rank, mod.base.in_features), generator=gen, dtype=torch.float32) * 0.25
        b = torch.randn((mod.base.out_features, rank), generator=gen, dtype=torch.float32) * 0.25
        tensors[f"base_model.model.{key}.lora_A.weight"] = a
        tensors[f"base_model.model.{key}.lora_B.weight"] = b
    save_file(tensors, str(root / "adapter_model.safetensors"))
    (root / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": rank, "lora_alpha": alpha, "bias": "none", "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]})
    )
    (root / "manifest.json").write_text(json.dumps({"schema_version": 1, "model": model_name}))
    return tensors


def test_static_lora_exact_parity_zero_padding_and_base_restoration(static_lora, tmp_path):
    torch = static_lora.torch
    decoder = _make_mini_decoder(torch, hidden=8, num_layers=2)
    base_snapshot = {k: v.detach().clone() for k, v in decoder.state_dict().items()}
    host = SimpleNamespace(model=SimpleNamespace(decoder=decoder), lora_loaded=False, use_lora=False, lora_scale=1.0)
    slot = static_lora.adapter.attach_static_lora_slot(host, slot_model="acestep-v15-xl-sft", max_rank=32, max_vram_entries=8)

    dir_a = tmp_path / "voice_r32"
    dir_b = tmp_path / "voice_r16"
    weights_a = _write_adapter_dir(dir_a, slot, rank=32, alpha=32.0, seed=101)
    weights_b = _write_adapter_dir(dir_b, slot, rank=16, alpha=16.0, seed=202)

    samples = torch.randn((2, 4, 8), dtype=torch.float32)
    expected_base = decoder(samples).detach().clone()
    assert not slot.active

    # Exact linear parity for r=16 zero-padded into max_rank=32 static buffers
    slot.activate(str(dir_b), strength=0.75)
    assert slot.active
    first_key = "layers.0.self_attn.q_proj"
    mod = slot.modules[first_key]
    a_ref = weights_b[f"base_model.model.{first_key}.lora_A.weight"]
    b_ref = weights_b[f"base_model.model.{first_key}.lora_B.weight"]
    manual_y = torch.nn.functional.linear(samples, mod.base.weight) + (16.0 / 16.0) * 0.75 * torch.nn.functional.linear(
        torch.nn.functional.linear(samples, a_ref), b_ref
    )
    assert torch.allclose(mod(samples), manual_y, atol=1e-5, rtol=1e-5)
    slot.deactivate()

    # Sequential A -> B -> non-LoRA via production lora_job_context restores bit-identical Graph 1 base
    outputs = []
    for path, alpha in [(dir_a, 1.0), (dir_b, 0.75)]:
        with static_lora.gpu.lora_job_context(host, SimpleNamespace(lora_path=str(path), lora_alpha=alpha)):
            outputs.append(decoder(samples).detach().clone())
        assert not slot.active
        assert not host.use_lora
        assert not hasattr(decoder, "peft_config")
        assert torch.equal(decoder(samples), expected_base)

    # Non-LoRA request runs pure Graph 1
    with static_lora.gpu.lora_job_context(host, SimpleNamespace(lora_path=None)):
        assert not slot.active
        assert torch.equal(decoder(samples), expected_base)

    # Base weights were never mutated even once
    for key, original in base_snapshot.items():
        base_key = key.replace(".weight", ".base.weight") if ".base.weight" not in key else key
        assert torch.equal(decoder.state_dict()[base_key], original)
    assert not torch.equal(outputs[0], expected_base)
    assert not torch.equal(outputs[1], expected_base)
    assert not torch.equal(outputs[0], outputs[1])


def test_cross_slot_xl_base_applies_085_scaling_and_lru_eviction(static_lora, tmp_path):
    torch = static_lora.torch
    decoder = _make_mini_decoder(torch, hidden=8, num_layers=1)
    host = SimpleNamespace(model=SimpleNamespace(decoder=decoder), lora_loaded=False, use_lora=False, lora_scale=1.0)
    slot = static_lora.adapter.attach_static_lora_slot(host, slot_model="acestep-v15-xl-base", max_rank=32, max_vram_entries=8)

    sft_adapter = tmp_path / "sft_voice"
    _write_adapter_dir(sft_adapter, slot, rank=16, alpha=16.0, seed=7, model_name="acestep-v15-xl-sft")
    slot.activate(str(sft_adapter), strength=1.0, adapter_model="acestep-v15-xl-sft")
    first_scale = float(slot._dst_scale[0].item())
    assert pytest.approx(first_scale, rel=1e-5) == static_lora.adapter.CROSS_SLOT_SCALE

    # Activating 12 distinct voices must stay bounded at max_vram_entries=8
    for idx in range(12):
        d = tmp_path / f"voice_{idx}"
        _write_adapter_dir(d, slot, rank=16, alpha=16.0, seed=100 + idx, model_name="acestep-v15-xl-base")
        slot.activate(str(d), strength=0.8)
    assert len(slot._lru) == 8
    assert slot.status()["vram_cached_adapters"] == 8
    slot.deactivate()


def test_fault_preserves_resident_model_and_never_creates_zombie_slot(static_lora, tmp_path):
    torch = static_lora.torch
    decoder = _make_mini_decoder(torch, hidden=8, num_layers=1)
    host = SimpleNamespace(model=SimpleNamespace(decoder=decoder), lora_loaded=False, use_lora=False, lora_scale=1.0)
    slot = static_lora.adapter.attach_static_lora_slot(host, slot_model="acestep-v15-xl-sft", max_rank=32)
    app_state = SimpleNamespace(handler=host, _initialized=True)

    # Corrupt non-finite weights fail cleanly WITHOUT setting host.model = None
    bad_dir = tmp_path / "bad_nan"
    _write_adapter_dir(bad_dir, slot, rank=16, alpha=16.0, seed=3)
    from safetensors.torch import load_file, save_file
    raw = load_file(str(bad_dir / "adapter_model.safetensors"))
    first_key = next(iter(raw))
    raw[first_key].fill_(float("nan"))
    save_file(raw, str(bad_dir / "adapter_model.safetensors"))

    with pytest.raises(ValueError, match="Non-finite"):
        with static_lora.gpu.lora_job_context(host, SimpleNamespace(lora_path=str(bad_dir), lora_alpha=1.0), app_state=app_state):
            pass
    assert host.model is not None
    assert not slot.active
    assert app_state._initialized is True

    # If a fallback handler fails unload, mark slot unhealthy instead of zombie host.model = None
    mock_host = SimpleNamespace(
        model=object(),
        lora_loaded=False,
        load_lora=lambda p: "✅ ok",
        set_lora_scale=lambda s: "✅ ok",
        set_use_lora=lambda e: "✅ ok",
        unload_lora=lambda: "❌ unload failed",
    )
    app_state2 = SimpleNamespace(handler2=mock_host, _initialized2=True)
    with pytest.raises(RuntimeError, match="unload failed"):
        with static_lora.gpu.lora_job_context(mock_host, SimpleNamespace(lora_path="/x", lora_alpha=1.0), app_state=app_state2):
            pass
    assert mock_host.model is not None
    assert app_state2._initialized2 is False


def test_lifecycle_add_and_unload_delegate_to_static_slot(static_lora, tmp_path):
    torch = static_lora.torch
    decoder = _make_mini_decoder(torch, hidden=8, num_layers=1)
    host = SimpleNamespace(model=SimpleNamespace(decoder=decoder), lora_loaded=False, use_lora=False, lora_scale=1.0)
    host.add_lora = types.MethodType(static_lora.lifecycle.add_lora, host)
    host.load_lora = types.MethodType(static_lora.lifecycle.load_lora, host)
    host.unload_lora = types.MethodType(static_lora.lifecycle.unload_lora, host)
    slot = static_lora.adapter.attach_static_lora_slot(host, slot_model="acestep-v15-xl-sft", max_rank=32)

    vdir = tmp_path / "singer"
    _write_adapter_dir(vdir, slot, rank=16, alpha=16.0, seed=55)
    assert host.load_lora(str(vdir)).startswith("✅")
    assert host.lora_loaded and host.use_lora and slot.active
    assert host.set_lora_scale(0.5).startswith("✅")
    assert host.get_lora_status()["scale"] == pytest.approx(0.5)
    assert host.unload_lora().startswith("✅")
    assert not host.lora_loaded and not host.use_lora and not slot.active


def test_torch_compile_two_graphs_zero_recompiles_across_voices_and_strengths(static_lora, tmp_path):
    torch = static_lora.torch
    decoder = _make_mini_decoder(torch, hidden=8, num_layers=1)
    slot = static_lora.adapter.StaticLoRASlot(decoder, slot_model="acestep-v15-xl-sft", max_rank=32, max_vram_entries=8)

    voices = []
    for idx in range(5):
        vdir = tmp_path / f"v_{idx}"
        _write_adapter_dir(vdir, slot, rank=16 if idx % 2 == 0 else 32, alpha=16.0 if idx % 2 == 0 else 32.0, seed=300 + idx)
        voices.append(vdir)

    compile_calls = 0

    def counting_backend(gm, example_inputs):
        nonlocal compile_calls
        compile_calls += 1
        return gm.forward

    torch._dynamo.reset()
    compiled = torch.compile(decoder, backend=counting_backend, dynamic=True)
    x = torch.randn((2, 4, 8), dtype=torch.float32)

    # Graph 1: non-LoRA warmup
    slot.deactivate()
    y_base = compiled(x).detach().clone()
    after_base = compile_calls

    # Graph 2: startup warm_active() compiles active graph once
    slot.warm_active()
    _ = compiled(x)
    slot.deactivate()
    after_active = compile_calls
    assert after_active == after_base + 1

    # 5 distinct voices x 5 distinct strengths + non-LoRA checks: ZERO additional recompiles!
    for idx, vdir in enumerate(voices):
        strength = 0.2 + 0.15 * idx
        slot.activate(str(vdir), strength=strength)
        y_voice = compiled(x)
        assert not torch.equal(y_voice, y_base)
    slot.deactivate()
    assert torch.equal(compiled(x), y_base)
    assert compile_calls == after_active


def test_child_thread_diffusion_never_deadlocks_under_lora_job_context(static_lora, tmp_path):
    """Regression test: generate_music spawns a child thread for service_generate/_execute_service_generate_diffusion
    while the executor thread blocks in join() inside lora_job_context. Both StaticLoRASlot handlers (xl-sft/xl-base)
    and non-StaticLoRA handlers (xl-turbo) must execute child-thread diffusion with zero deadlock.
    """
    import threading

    torch = static_lora.torch
    samples = torch.randn((2, 4, 8), dtype=torch.float32)

    # 1) Handler WITH StaticLoRASlot (xl-sft / xl-base)
    decoder = _make_mini_decoder(torch, hidden=8, num_layers=1)
    sft_host = SimpleNamespace(
        model=SimpleNamespace(decoder=decoder),
        lora_loaded=False,
        use_lora=False,
        lora_scale=1.0,
        _prepare_text_conditioning_inputs=lambda *a, **k: None,
        _prepare_target_latents_and_wavs=lambda *a, **k: None,
        _execute_service_generate_diffusion=lambda x: decoder(x),
        _decode_generate_music_pred_latents=lambda *a, **k: None,
    )
    slot = static_lora.adapter.attach_static_lora_slot(sft_host, slot_model="acestep-v15-xl-base", max_rank=32)
    static_lora.gpu.ensure_threadsafe_handlers(SimpleNamespace(llm_handler=None), sft_host)
    vdir = tmp_path / "voice_mt"
    _write_adapter_dir(vdir, slot, rank=16, alpha=16.0, seed=77)

    # 2) Handler WITHOUT StaticLoRASlot (xl-turbo)
    turbo_decoder = _make_mini_decoder(torch, hidden=8, num_layers=1)
    turbo_host = SimpleNamespace(
        model=SimpleNamespace(decoder=turbo_decoder),
        lora_loaded=False,
        use_lora=False,
        lora_scale=1.0,
        _prepare_text_conditioning_inputs=lambda *a, **k: None,
        _prepare_target_latents_and_wavs=lambda *a, **k: None,
        _execute_service_generate_diffusion=lambda x: turbo_decoder(x),
        _decode_generate_music_pred_latents=lambda *a, **k: None,
    )
    static_lora.gpu.ensure_threadsafe_handlers(SimpleNamespace(llm_handler=None), turbo_host)

    def run_with_child_thread(host, req):
        out = {}
        err = {}

        def child():
            try:
                out["y"] = host._execute_service_generate_diffusion(samples)
            except BaseException as exc:
                err["e"] = exc

        with static_lora.gpu.lora_job_context(host, req):
            t = threading.Thread(target=child, daemon=True)
            t.start()
            t.join(timeout=2.0)
            assert not t.is_alive(), "Child diffusion thread deadlocked on slot_lock!"
        assert "e" not in err, f"Child thread failed: {err['e']}"
        return out["y"]

    y_base = run_with_child_thread(sft_host, SimpleNamespace(lora_path=None))
    y_lora = run_with_child_thread(sft_host, SimpleNamespace(lora_path=str(vdir), lora_alpha=0.8))
    y_after = run_with_child_thread(sft_host, SimpleNamespace(lora_path=None))
    y_turbo = run_with_child_thread(turbo_host, SimpleNamespace(lora_path=None))

    assert not torch.equal(y_base, y_lora)
    assert torch.equal(y_base, y_after)
    assert y_turbo.shape == samples.shape
    assert static_lora.gpu.slot_lock(sft_host) is not static_lora.gpu.diffusion_lock(sft_host)
    assert static_lora.gpu.slot_lock(turbo_host) is not static_lora.gpu.diffusion_lock(turbo_host)
