"""Phase 0 GPU worker unit tests: concurrency, <1s cancel, BS-RoFormer batching, VAE padding, GPU loudness, PCM_16, gRPC default, W1-W6 & D1."""
from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from acestep.api import cache as cache_mod
from acestep.api import gcs as gcs_mod
from acestep.api import gpu as gpu_mod
from acestep.api import job_generation_setup as setup_mod
from acestep.api import job_result_payload as payload_mod
from acestep.api import kernels as kernels_mod
from acestep.api import nanovllm as nanovllm_mod
from acestep.api import role as role_mod
from acestep.api import startup_model_init as startup_mod
from acestep.api import training as training_mod
from acestep.api.http import cancel as cancel_mod
from acestep.api.http import model_init_service as init_svc_mod
from acestep.api.http import query_result_service as query_mod
from acestep.api.http import release_task_models as rtm_mod
from acestep.api.http import release_task_request_builder as rtb_mod
from acestep.api.http import separate as separate_mod
from acestep.api.job_execution_runtime import run_one_job_runtime
from acestep.api.jobs import local_cache_updates as cache_upd_mod
from acestep.audio_utils import AudioSaver, read_audio_array, read_wav_info, write_audio_array
from acestep.core.generation.handler import generate_music as gm_mod
from acestep.core.generation.handler import io_audio as io_audio_mod
from acestep.core.generation.handler.generate_music_execute import GenerateMusicExecuteMixin
from acestep.core.generation.handler.lora.adapter import StaticLoRASlot
from acestep.core.generation.handler.vae_decode_chunks import VaeDecodeChunksMixin


class _TinyAttn(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(8, 8, bias=False)
        with torch.no_grad():
            self.q_proj.weight.copy_(torch.eye(8))


class _TinyLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _TinyAttn()


class _TinyDecoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_TinyLayer()])
        self.steps_run = 0
        self.step_sleep = 0.0
        self.on_step = None

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        self.steps_run += 1
        if self.on_step is not None:
            self.on_step(self.steps_run)
        if self.step_sleep:
            time.sleep(self.step_sleep)
        return self.layers[0].self_attn.q_proj(x)


def _dummy_service_inputs() -> dict:
    return {
        "captions_batch": ["test"],
        "lyrics_batch": [""],
        "metas_batch": [""],
        "vocal_languages_batch": ["en"],
        "target_wavs_tensor": None,
        "repainting_start_batch": None,
        "repainting_end_batch": None,
        "instructions_batch": [""],
        "audio_code_hints_batch": None,
        "should_return_intermediate": False,
    }


class _DummySlotHandler(GenerateMusicExecuteMixin):
    def __init__(self, offload: bool = False) -> None:
        self.device = "cpu"
        self.dtype = torch.float32
        self.offload_to_cpu = offload
        self.offload_dit_to_cpu = False
        self.use_lora = False
        self.lora_loaded = False
        self.lora_scale = 1.0
        self.model = types.SimpleNamespace(decoder=_TinyDecoder())
        self.slot = StaticLoRASlot(self.model.decoder, slot_model="acestep-v15-xl-sft", max_rank=4)
        self.model.decoder._static_lora_slot = self.slot
        self.deactivate_count = 0
        orig_deactivate = self.slot.deactivate

        def _counting_deactivate(*args, **kwargs):
            self.deactivate_count += 1
            return orig_deactivate(*args, **kwargs)

        self.slot.deactivate = _counting_deactivate

    def _start_diffusion_progress_estimator(self, **kwargs):
        return threading.Event(), None

    def _stop_diffusion_progress_estimator(self, stop_event, thread):
        stop_event.set()


def _write_test_lora(path: Path) -> str:
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(
        '{"peft_type": "LORA", "r": 2, "lora_alpha": 4, "target_modules": ["q_proj"]}',
        encoding="utf-8",
    )
    save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones((2, 8), dtype=torch.float32) * 0.25,
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones((8, 2), dtype=torch.float32) * 0.5,
        },
        str(path / "adapter_model.safetensors"),
    )
    return str(path)


class _MemoryJobStore:
    def __init__(self, remote_cancelled: set[str] | None = None) -> None:
        self.namespace = "test"
        self.remote_cancelled = remote_cancelled if remote_cancelled is not None else set()
        self.exists_calls = 0
        self.set_calls = 0
        self.client = self
        self.statuses: dict[str, tuple[str, object]] = {}

    def exists(self, key: str) -> int:
        self.exists_calls += 1
        jid = key.rsplit(":", 1)[-1]
        return 1 if jid in self.remote_cancelled else 0

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.set_calls += 1
        jid = key.rsplit(":", 1)[-1]
        self.remote_cancelled.add(jid)

    def get(self, jid: str):
        return None

    def mark_running(self, jid: str) -> None:
        self.statuses[jid] = ("running", None)

    def update_progress(self, jid: str, prog: float, stage: str = "") -> None:
        pass

    def mark_failed(self, jid: str, error: str) -> None:
        self.statuses[jid] = ("failed", error)

    def mark_succeeded(self, jid: str, result: object) -> None:
        self.statuses[jid] = ("succeeded", result)


class Phase0WorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        cancel_mod._CANCELLED_JOBS.clear()

    def test_01_four_concurrent_non_lora_jobs_overlap_on_same_slot(self) -> None:
        handler = _DummySlotHandler(offload=False)
        req = types.SimpleNamespace(lora_path=None)
        barrier = threading.Barrier(4, timeout=2.0)
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                with gpu_mod.lora_job_context(handler, req):
                    self.assertFalse(handler.use_lora)
                    self.assertFalse(handler.slot.active)
                    barrier.wait()
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=3.0)

        self.assertEqual(errors, [])
        self.assertEqual(handler.deactivate_count, 1)
        self.assertFalse(handler.use_lora)

    def test_02_lora_exclusive_isolation_and_base_weight_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lora_dir = _write_test_lora(Path(td) / "lora")
            handler = _DummySlotHandler(offload=False)
            x = torch.arange(8, dtype=torch.float32).unsqueeze(0)
            base_out = handler.model.decoder(x).clone()

            both_readers_in = threading.Barrier(2, timeout=2.0)
            readers_ready = threading.Event()
            release_readers = threading.Event()
            lora_started = threading.Event()
            release_lora = threading.Event()
            reader3_entered = threading.Event()
            observations: dict[str, object] = {}
            errors: list[BaseException] = []

            def reader(idx: int) -> None:
                try:
                    with gpu_mod.lora_job_context(handler, types.SimpleNamespace(lora_path=None)):
                        both_readers_in.wait()
                        readers_ready.set()
                        release_readers.wait(timeout=3.0)
                        observations[f"reader{idx}_lora_flag"] = handler.use_lora
                        observations[f"reader{idx}_out"] = handler.model.decoder(x).clone()
                except BaseException as exc:
                    errors.append(exc)

            def lora_writer() -> None:
                try:
                    readers_ready.wait(timeout=3.0)
                    req = types.SimpleNamespace(lora_path=lora_dir, lora_alpha=1.0)
                    with gpu_mod.lora_job_context(handler, req):
                        observations["lora_active"] = handler.slot.active
                        observations["lora_use_flag"] = handler.use_lora
                        observations["lora_out"] = handler.model.decoder(x).clone()
                        lora_started.set()
                        release_lora.wait(timeout=3.0)
                except BaseException as exc:
                    errors.append(exc)

            def reader3() -> None:
                try:
                    lora_started.wait(timeout=3.0)
                    with gpu_mod.lora_job_context(handler, types.SimpleNamespace(lora_path=None)):
                        observations["reader3_saw_release"] = release_lora.is_set()
                        observations["reader3_out"] = handler.model.decoder(x).clone()
                        reader3_entered.set()
                except BaseException as exc:
                    errors.append(exc)

            r1 = threading.Thread(target=reader, args=(1,))
            r2 = threading.Thread(target=reader, args=(2,))
            w = threading.Thread(target=lora_writer)
            r3 = threading.Thread(target=reader3)
            r1.start()
            r2.start()
            self.assertTrue(readers_ready.wait(timeout=2.0))
            w.start()
            time.sleep(0.1)
            self.assertFalse(lora_started.is_set())
            release_readers.set()
            r3.start()
            self.assertTrue(lora_started.wait(timeout=3.0))
            time.sleep(0.1)
            self.assertFalse(reader3_entered.is_set())
            release_lora.set()
            for t in (r1, r2, w, r3):
                t.join(timeout=3.0)

            self.assertEqual(errors, [])
            self.assertFalse(observations["reader1_lora_flag"])
            self.assertFalse(observations["reader2_lora_flag"])
            self.assertTrue(observations["lora_active"])
            self.assertTrue(observations["lora_use_flag"])
            self.assertTrue(observations["reader3_saw_release"])
            self.assertTrue(torch.equal(observations["reader1_out"], base_out))
            self.assertTrue(torch.equal(observations["reader2_out"], base_out))
            self.assertFalse(torch.equal(observations["lora_out"], base_out))
            self.assertTrue(torch.equal(observations["reader3_out"], base_out))
            self.assertFalse(handler.slot.active)
            self.assertFalse(handler.use_lora)

    def test_03_child_thread_diffusion_no_deadlock_non_lora_and_lora(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lora_dir = _write_test_lora(Path(td) / "lora")
            handler = _DummySlotHandler()
            handler._execute_service_generate_diffusion = lambda **kw: {"ok": True}
            gpu_mod.ensure_threadsafe_handlers(types.SimpleNamespace(), handler)
            handler.service_generate = lambda **kw: handler._execute_service_generate_diffusion()

            for req in (
                types.SimpleNamespace(lora_path=None),
                types.SimpleNamespace(lora_path=lora_dir, lora_alpha=1.0),
            ):
                with gpu_mod.lora_job_context(handler, req):
                    out = handler._run_generate_music_service_with_progress(
                        progress=lambda *a, **k: None,
                        actual_batch_size=1,
                        audio_duration=10.0,
                        inference_steps=8,
                        timesteps=None,
                        service_inputs=_dummy_service_inputs(),
                        refer_audios=None,
                        guidance_scale=1.0,
                        actual_seed_list=[42],
                        audio_cover_strength=1.0,
                        cover_noise_strength=0.0,
                        use_adg=False,
                        cfg_interval_start=0.0,
                        cfg_interval_end=1.0,
                        shift=1.0,
                        infer_method="ode",
                    )
                    self.assertEqual(out["outputs"], {"ok": True})

    def test_04_offload_to_cpu_serializes_non_lora_jobs(self) -> None:
        handler = _DummySlotHandler(offload=True)
        req = types.SimpleNamespace(lora_path=None)
        active = 0
        max_active = 0
        mu = threading.Lock()

        def worker() -> None:
            nonlocal active, max_active
            with gpu_mod.lora_job_context(handler, req):
                with mu:
                    active += 1
                    max_active = max(max_active, active)
                time.sleep(0.08)
                with mu:
                    active -= 1

        threads = [threading.Thread(target=worker) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=3.0)
        self.assertEqual(max_active, 1)

    def test_05_mid_step_dit_cancel_under_1s_and_handler_not_poisoned(self) -> None:
        handler = _DummySlotHandler()
        gpu_mod.ensure_threadsafe_handlers(types.SimpleNamespace(), handler)
        store = _MemoryJobStore()
        job_id = "job-cancel-dit"
        x = torch.arange(8, dtype=torch.float32).unsqueeze(0)
        base_out = handler.model.decoder(x).clone()
        handler.model.decoder.steps_run = 0

        def _on_step(step_num: int) -> None:
            if step_num == 3:
                cancel_mod.mark_cancelled(store, job_id)

        handler.model.decoder.on_step = _on_step
        handler.model.decoder.step_sleep = 0.02

        def _fake_diffusion(total_steps: int) -> torch.Tensor:
            y = x
            for _ in range(total_steps):
                y = handler.model.decoder(y)
            return y

        handler._execute_service_generate_diffusion = _fake_diffusion
        gpu_mod._wrap_diffusion_with_lock(handler)
        handler.service_generate = lambda **kw: handler._execute_service_generate_diffusion(kw["infer_steps"])

        t0 = time.monotonic()
        with self.assertRaises(cancel_mod.JobCancelledError):
            with cancel_mod.cancel_context(store, job_id):
                with gpu_mod.lora_job_context(handler, types.SimpleNamespace(lora_path=None)):
                    handler._run_generate_music_service_with_progress(
                        progress=lambda *a, **k: None,
                        actual_batch_size=1,
                        audio_duration=10.0,
                        inference_steps=50,
                        timesteps=None,
                        service_inputs=_dummy_service_inputs(),
                        refer_audios=None,
                        guidance_scale=1.0,
                        actual_seed_list=[42],
                        audio_cover_strength=1.0,
                        cover_noise_strength=0.0,
                        use_adg=False,
                        cfg_interval_start=0.0,
                        cfg_interval_end=1.0,
                        shift=1.0,
                        infer_method="ode",
                    )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 1.0)
        self.assertEqual(handler.model.decoder.steps_run, 3)

        handler.model.decoder.on_step = None
        handler.model.decoder.step_sleep = 0.0
        handler.model.decoder.steps_run = 0
        with cancel_mod.cancel_context(store, "job-after-cancel"):
            with gpu_mod.lora_job_context(handler, types.SimpleNamespace(lora_path=None)):
                out = handler._run_generate_music_service_with_progress(
                    progress=lambda *a, **k: None,
                    actual_batch_size=1,
                    audio_duration=10.0,
                    inference_steps=10,
                    timesteps=None,
                    service_inputs=_dummy_service_inputs(),
                    refer_audios=None,
                    guidance_scale=1.0,
                    actual_seed_list=[42],
                    audio_cover_strength=1.0,
                    cover_noise_strength=0.0,
                    use_adg=False,
                    cfg_interval_start=0.0,
                    cfg_interval_end=1.0,
                    shift=1.0,
                    infer_method="ode",
                )
        self.assertEqual(handler.model.decoder.steps_run, 10)
        self.assertTrue(torch.equal(out["outputs"], base_out))

    def test_06_queued_wait_cancel_in_slot_rwlock(self) -> None:
        rw = gpu_mod._SlotRWLock()
        store = _MemoryJobStore()

        writer_ready = threading.Event()
        release_writer = threading.Event()

        def hold_writer() -> None:
            with rw.exclusive():
                writer_ready.set()
                release_writer.wait(timeout=3.0)

        t_writer = threading.Thread(target=hold_writer)
        t_writer.start()
        self.assertTrue(writer_ready.wait(timeout=2.0))

        reader_exc: list[BaseException] = []
        t0 = time.monotonic()

        def queued_reader() -> None:
            try:
                with cancel_mod.cancel_context(store, "queued-reader"):
                    with rw.shared():
                        pass
            except BaseException as exc:
                reader_exc.append(exc)

        t_reader = threading.Thread(target=queued_reader)
        t_reader.start()
        time.sleep(0.05)
        cancel_mod.mark_cancelled(store, "queued-reader")
        t_reader.join(timeout=1.5)
        elapsed_a = time.monotonic() - t0
        release_writer.set()
        t_writer.join(timeout=2.0)

        self.assertEqual(len(reader_exc), 1)
        self.assertIsInstance(reader_exc[0], cancel_mod.JobCancelledError)
        self.assertLess(elapsed_a, 0.7)

    def test_07_nanovllm_mid_generation_cancel_resets_kv_cache(self) -> None:
        store = _MemoryJobStore()
        job_id = "job-cancel-lm"

        class _FakeRunner:
            def __init__(self) -> None:
                self.model = types.SimpleNamespace(lm_head=None, modules=lambda: [])
                self.steps = 0

            def run(self, seqs, is_prefill):
                self.steps += 1
                if self.steps == 5:
                    cancel_mod.mark_cancelled(store, job_id)
                return [1]

        class _FakeLLM:
            def __init__(self) -> None:
                self.model_runner = _FakeRunner()
                self.reset_calls = 0

            def reset(self) -> None:
                self.reset_calls += 1

            def _generate_impl(self, prompts, sampling_params, use_tqdm=False, unconditional_prompts=None):
                # Deliberately does NOT call self.reset() — nanovllm.py's cancel wrapper MUST invoke llm.reset().
                for _ in range(50):
                    self.model_runner.run([], is_prefill=True)
                return [{"token_ids": [1, 2, 3]}]

        fake_nv = types.ModuleType("nanovllm")
        fake_nv_utils = types.ModuleType("nanovllm.utils")
        fake_nv_ctx = types.ModuleType("nanovllm.utils.context")
        fake_nv_ctx.get_context = lambda: None
        fake_nv_ctx.reset_context = lambda: None
        fake_clp = types.ModuleType("acestep.constrained_logits_processor")
        fake_clp.FSMState = types.SimpleNamespace(CODES_GENERATION="codes")

        llm = _FakeLLM()
        llm_handler = types.SimpleNamespace(llm=llm, constrained_processor=None)
        with mock.patch.dict(
            sys.modules,
            {
                "nanovllm": fake_nv,
                "nanovllm.utils": fake_nv_utils,
                "nanovllm.utils.context": fake_nv_ctx,
                "acestep.constrained_logits_processor": fake_clp,
            },
        ), mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch, "empty", side_effect=lambda *a, **kw: torch.zeros(*a, dtype=kw.get("dtype", torch.float32))):
            nanovllm_mod.install_fast_nanovllm(llm_handler)

        self.assertTrue(getattr(llm.model_runner, "_fast_nanovllm_installed", False))

        with self.assertRaises(cancel_mod.JobCancelledError):
            with cancel_mod.cancel_context(store, job_id):
                llm._generate_impl([[1, 2]], object())
        self.assertEqual(llm.model_runner.steps, 5)
        self.assertEqual(llm.reset_calls, 1)

        # Direct _fast_run cancel path also calls llm.reset() once
        job_id_2 = "job-cancel-lm-direct"
        cancel_mod.mark_cancelled(store, job_id_2)
        with self.assertRaises(cancel_mod.JobCancelledError):
            with cancel_mod.cancel_context(store, job_id_2):
                llm.model_runner.run([], is_prefill=True)
        self.assertEqual(llm.reset_calls, 2)

    def test_08_vae_fixed_length_padding_prevents_triton_recompile_and_supports_cancel(self) -> None:
        store = _MemoryJobStore()

        class _RecordingVaeModel:
            def __init__(self, cancel_at: int | None = None) -> None:
                self.seen_lengths: list[int] = []
                self.cancel_at = cancel_at

            def decode(self, chunk: torch.Tensor):
                self.seen_lengths.append(int(chunk.shape[-1]))
                if self.cancel_at is not None and len(self.seen_lengths) == self.cancel_at:
                    cancel_mod.mark_cancelled(store, "job-vae")
                # Deterministic 2x upsample preserving frame index values
                up = chunk[:, :2, :].repeat_interleave(2, dim=-1)
                return types.SimpleNamespace(sample=up)

        class _FakeVaeHost(VaeDecodeChunksMixin):
            def __init__(self, cancel_at: int | None = None) -> None:
                self.device = "cpu"
                self.disable_tqdm = True
                self.vae = _RecordingVaeModel(cancel_at=cancel_at)

            def _empty_cache(self) -> None:
                pass

        # 8a: Direct decode shorter than chunk_size (e.g. 1090 < 1536) pads to exact 1536 and slices back
        host_direct = _FakeVaeHost()
        lat_short = torch.arange(1090, dtype=torch.float32).view(1, 1, 1090).repeat(1, 2, 1)
        out_direct = host_direct._tiled_decode_inner(lat_short, chunk_size=1536, overlap=64, offload_wav_to_cpu=False)
        self.assertEqual(host_direct.vae.seen_lengths, [1536])
        self.assertEqual(out_direct.shape, (1, 2, 1090 * 2))
        self.assertTrue(torch.equal(out_direct, lat_short.repeat_interleave(2, dim=-1)))

        # 8b: Tiled GPU decode on arbitrary length 5250 with chunk_size=1536, overlap=64 -> EVERY call is exact 1536!
        host_gpu = _FakeVaeHost()
        lat_long = torch.arange(5250, dtype=torch.float32).view(1, 1, 5250).repeat(1, 2, 1)
        out_gpu = host_gpu._tiled_decode_inner(lat_long, chunk_size=1536, overlap=64, offload_wav_to_cpu=False)
        self.assertTrue(all(L == 1536 for L in host_gpu.vae.seen_lengths), host_gpu.vae.seen_lengths)
        self.assertEqual(out_gpu.shape, (1, 2, 5250 * 2))
        self.assertTrue(torch.equal(out_gpu, lat_long.repeat_interleave(2, dim=-1)))

        # 8c: Tiled CPU-offload decode also pads every chunk (incl. first & tail) to exact 1536!
        host_offload = _FakeVaeHost()
        out_off = host_offload._tiled_decode_inner(lat_long, chunk_size=1536, overlap=64, offload_wav_to_cpu=True)
        self.assertTrue(all(L == 1536 for L in host_offload.vae.seen_lengths), host_offload.vae.seen_lengths)
        self.assertEqual(out_off.shape, (1, 2, 5250 * 2))
        self.assertTrue(torch.equal(out_off, lat_long.repeat_interleave(2, dim=-1)))

        # 8d: Mid-chunk cancellation aborts immediately
        host_cancel = _FakeVaeHost(cancel_at=2)
        with self.assertRaises(cancel_mod.JobCancelledError):
            with cancel_mod.cancel_context(store, "job-vae"):
                host_cancel._tiled_decode_inner(lat_long, chunk_size=1536, overlap=64, offload_wav_to_cpu=False)
        self.assertEqual(len(host_cancel.vae.seen_lengths), 2)

    def test_09_direct_gpu_batched_bs_roformer_zero_librosa_phase_coherent_and_cancellable(self) -> None:
        class _FakeRoFormerModel(torch.nn.Module):
            def __init__(self, vocal_gain: float = 0.4, multi_stem: bool = False) -> None:
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.zeros(1))
                self.vocal_gain = vocal_gain
                self.multi_stem = multi_stem
                self.batch_sizes: list[int] = []
                self.chunk_lengths: list[int] = []
                self.on_batch = None

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.batch_sizes.append(int(x.shape[0]))
                self.chunk_lengths.append(int(x.shape[-1]))
                if self.on_batch is not None:
                    self.on_batch(len(self.batch_sizes))
                vocals = x * self.vocal_gain
                if self.multi_stem:
                    return torch.stack([vocals, x - vocals], dim=1)
                return vocals

        def _make_fake_separator(model: _FakeRoFormerModel, dim_t: int = 21, hop: int = 441):
            cfg = types.SimpleNamespace(
                audio=types.SimpleNamespace(sample_rate=44100, hop_length=hop),
                model=types.SimpleNamespace(stft_hop_length=hop),
                inference=types.SimpleNamespace(dim_t=dim_t),
                training=types.SimpleNamespace(instruments=["Vocals", "Other"], target_instrument="Vocals"),
            )
            inst = types.SimpleNamespace(
                is_roformer=True,
                model_run=model,
                model_data_cfgdict=cfg,
                segment_size=dim_t,
                normalization_threshold=0.9,
                is_torch_compiled=False,
            )
            sep = mock.MagicMock()
            sep.model_instance = inst
            sep.separate.side_effect = AssertionError("Legacy librosa/pydub separator.separate() must NOT run!")
            return sep

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 12s stereo 48 kHz sine wave (non-zero amplitude 0.6)
            sr = 48000
            t = np.arange(sr * 12, dtype=np.float32) / sr
            wav_in = np.stack([0.6 * np.sin(2 * np.pi * 440.0 * t), 0.5 * np.cos(2 * np.pi * 660.0 * t)], axis=1)
            src_path = td_path / "mix.wav"
            write_audio_array(src_path, wav_in, sample_rate=sr, audio_format="wav")

            # 9a: Batched execution (batch_size=16, overlap=2) with chunk_size = 441*20 = 8820 (~0.2s) -> ~120 chunks in 8 batches!
            model = _FakeRoFormerModel(vocal_gain=0.4)
            fake_sep = _make_fake_separator(model, dim_t=21, hop=441)
            with mock.patch.object(separate_mod, "get_roformer_separator", return_value=fake_sep), \
                 mock.patch.dict(os.environ, {"ACESTEP_ROFORMER_BATCH_SIZE": "16", "ACESTEP_ROFORMER_OVERLAP": "2", "ACESTEP_ROFORMER_DIR": str(td_path)}, clear=False):
                res = separate_mod._execute_bs_roformer(td_path, src_path, "sep-batch", "all", "wav")

            self.assertGreater(max(model.batch_sizes), 1, f"Expected true batching > 1, got {model.batch_sizes}")
            self.assertEqual(model.batch_sizes[0], 16)
            self.assertTrue(all(L == 8820 for L in model.chunk_lengths))
            self.assertEqual(set(res["stems"].keys()), {"vocals", "instrumental"})

            voc_path = td_path / "sep-batch_vocals.wav"
            ins_path = td_path / "sep-batch_instrumental.wav"
            self.assertEqual(read_wav_info(voc_path).subtype, "PCM_16")
            self.assertEqual(read_wav_info(voc_path).samplerate, 48000)
            self.assertEqual(read_wav_info(ins_path).subtype, "PCM_16")

            voc_data, _ = read_audio_array(voc_path, always_2d=True)
            ins_data, _ = read_audio_array(ins_path, always_2d=True)
            # Phase-coherent GPU residual: vocals + instrumental matches mix (~0.4 / 0.6 split!)
            n = min(len(wav_in), len(voc_data), len(ins_data))
            mid = slice(sr, n - sr)  # interior away from resample filter edges
            voc_rms = float(np.sqrt(np.mean(voc_data[mid] ** 2)))
            ins_rms = float(np.sqrt(np.mean(ins_data[mid] ** 2)))
            mix_rms = float(np.sqrt(np.mean(wav_in[mid] ** 2)))
            self.assertAlmostEqual(voc_rms / mix_rms, 0.4, delta=0.02)
            self.assertAlmostEqual(ins_rms / mix_rms, 0.6, delta=0.02)
            sum_err = float(np.sqrt(np.mean(((voc_data[mid] + ins_data[mid]) - wav_in[mid]) ** 2)))
            self.assertLess(sum_err, 0.01)

            # 9b: Per-batch cancellation aborts immediately on batch 2
            store = _MemoryJobStore()
            model_c = _FakeRoFormerModel(vocal_gain=0.4, multi_stem=True)
            model_c.on_batch = lambda b: cancel_mod.mark_cancelled(store, "sep-cancel") if b == 2 else None
            fake_sep_c = _make_fake_separator(model_c, dim_t=21, hop=441)
            with mock.patch.object(separate_mod, "get_roformer_separator", return_value=fake_sep_c), \
                 mock.patch.dict(os.environ, {"ACESTEP_ROFORMER_BATCH_SIZE": "8", "ACESTEP_ROFORMER_OVERLAP": "2", "ACESTEP_ROFORMER_DIR": str(td_path)}, clear=False):
                with self.assertRaises(cancel_mod.JobCancelledError):
                    with cancel_mod.cancel_context(store, "sep-cancel"):
                        separate_mod._execute_bs_roformer(td_path, src_path, "sep-cancel", "all", "wav")
            self.assertEqual(len(model_c.batch_sizes), 2)

            # 9c: Short clip (< chunk_size) pads cleanly and returns exact duration
            short_in = wav_in[:2000]
            short_path = td_path / "short.wav"
            write_audio_array(short_path, short_in, sample_rate=sr, audio_format="wav")
            model_s = _FakeRoFormerModel(vocal_gain=0.5)
            fake_sep_s = _make_fake_separator(model_s, dim_t=21, hop=441)
            with mock.patch.object(separate_mod, "get_roformer_separator", return_value=fake_sep_s), \
                 mock.patch.dict(os.environ, {"ACESTEP_ROFORMER_DIR": str(td_path)}, clear=False):
                res_s = separate_mod._execute_bs_roformer(td_path, short_path, "sep-short", "vocals", "wav")
            self.assertEqual(model_s.chunk_lengths, [8820])
            self.assertIn("vocals", res_s["stems"])

    def test_10_gpu_loudness_match_and_metas_and_pcm16_wav(self) -> None:
        sr = 48000
        # 10a: Global loudness match (cover/complete) boosts quiet generated audio to match reference RMS
        t = torch.arange(sr * 2, dtype=torch.float32) / sr
        tone = torch.sin(2 * math.pi * 440.0 * t).unsqueeze(0).repeat(2, 1)
        ref_wav = (tone * 0.4).unsqueeze(0)   # RMS ~= 0.283
        gen_wav = (tone * 0.1).unsqueeze(0)   # RMS ~= 0.071 -> needs 4.0x gain (clamped at max_gain=4.0)

        matched, did_match = gm_mod._match_loudness_gpu(gen_wav, ref_wav, sr)
        self.assertTrue(did_match)
        out_rms = gm_mod._measure_tensor_rms_gpu(matched[0], sr)
        ref_rms = gm_mod._measure_tensor_rms_gpu(ref_wav[0], sr)
        self.assertAlmostEqual(out_rms, ref_rms, delta=0.005)

        # 10b: Soft-knee true-peak protection (-1.0 dBFS knee / -0.26 dBFS ceiling = 0.97)
        hot_gen = (tone * 0.5).unsqueeze(0)
        hot_ref = (tone * 1.5).unsqueeze(0)  # raw gain = 3.0 -> scaled peak = 1.5 > 0.891
        limited, did_hot = gm_mod._match_loudness_gpu(hot_gen, hot_ref, sr)
        self.assertTrue(did_hot)
        self.assertLessEqual(float(limited.abs().max().item()), 0.97 + 1e-5)

        # 10c: Regional loudness match (repaint) modifies ONLY [0.5s, 1.5s] with smooth 25ms ramps
        reg_matched, did_reg = gm_mod._match_loudness_gpu(
            gen_wav,
            ref_wav,
            sr,
            repainting_starts=[0.5],
            repainting_ends=[1.5],
        )
        self.assertTrue(did_reg)
        # Samples before 0.5s and after 1.5s untouched!
        self.assertTrue(torch.equal(reg_matched[:, :, : int(0.5 * sr)], gen_wav[:, :, : int(0.5 * sr)]))
        self.assertTrue(torch.equal(reg_matched[:, :, int(1.5 * sr) :], gen_wav[:, :, int(1.5 * sr) :]))
        # Interior [0.6s, 1.4s] matches ref_wav RMS!
        mid_rms = gm_mod._measure_tensor_rms_gpu(reg_matched[0], sr, (0.6, 1.4))
        self.assertAlmostEqual(mid_rms, ref_rms, delta=0.005)

        # 10d: Silent reference region (e.g. extend tail) falls back to full reference RMS
        ext_ref = ref_wav.clone()
        ext_ref[:, :, int(1.0 * sr) :] = 0.0
        ext_matched, did_ext = gm_mod._match_loudness_gpu(
            gen_wav,
            ext_ref,
            sr,
            repainting_starts=[1.0],
            repainting_ends=[2.0],
        )
        self.assertTrue(did_ext)
        ext_mid_rms = gm_mod._measure_tensor_rms_gpu(ext_matched[0], sr, (1.1, 1.9))
        self.assertAlmostEqual(ext_mid_rms, ref_rms, delta=0.005)

        # 10e: worker_loudness_matched propagates through job_result_payload -> query_result_service & local_cache_updates
        gen_result = types.SimpleNamespace(
            audios=[{"path": "/tmp/out.wav", "params": {"seed": 7}}],
            extra_outputs={"lm_metadata": {"bpm": 120}, "time_costs": {}, "worker_loudness_matched": True},
            status_message="ok",
        )
        params = types.SimpleNamespace(
            cot_bpm=None, cot_duration=None, cot_keyscale="", cot_timesignature="", caption="p", lyrics="l"
        )
        resp = payload_mod.build_generation_success_response(
            result=gen_result,
            params=params,
            bpm=120,
            audio_duration=10.0,
            key_scale="C major",
            time_signature="4",
            original_prompt="p",
            original_lyrics="l",
            inference_steps=8,
            path_to_audio_url=lambda p: f"/v1/audio?path={p}",
            build_generation_info=lambda **kw: "info",
            lm_model_name="lm",
            dit_model_name="dit",
        )
        self.assertTrue(resp["metas"].get("worker_loudness_matched"))

        rec = types.SimpleNamespace(
            env="prod",
            created_at=1000,
            status="succeeded",
            result=resp,
            progress=1.0,
            stage="succeeded",
            progress_text="",
            error=None,
        )
        q_item = query_mod._build_store_result_payload("job-1", rec, lambda s: 1, lambda: "")
        parsed = json.loads(q_item["result"])
        self.assertTrue(parsed[0]["metas"].get("worker_loudness_matched"))

        saved_cache: dict[str, str] = {}
        fake_cache = types.SimpleNamespace(set=lambda k, v, ex=None: saved_cache.__setitem__(k, v))
        cache_upd_mod.update_local_cache(
            local_cache=fake_cache,
            store=types.SimpleNamespace(get=lambda _: rec),
            job_id="job-1",
            result=resp,
            status="succeeded",
            map_status=lambda s: 1,
            result_key_prefix="p:",
            result_expire_seconds=60,
        )
        cached_val = saved_cache["p:job-1"]
        cached_parsed = json.loads(cached_val) if isinstance(cached_val, str) else cached_val
        self.assertTrue(cached_parsed[0]["metas"].get("worker_loudness_matched"))

        # 10f: AudioSaver writes PCM_16 for "wav" (half size!) and FLOAT for "wav32"
        with tempfile.TemporaryDirectory() as td:
            saver = AudioSaver(default_format="wav")
            wav16_path = saver.save_audio(ref_wav[0], Path(td) / "out16.wav", sample_rate=sr, format="wav")
            wav32_path = saver.save_audio(ref_wav[0], Path(td) / "out32.wav", sample_rate=sr, format="wav32")
            self.assertEqual(read_wav_info(wav16_path).subtype, "PCM_16")
            self.assertEqual(read_wav_info(wav32_path).subtype, "FLOAT")
            self.assertLess(Path(wav16_path).stat().st_size, Path(wav32_path).stat().st_size * 0.6)

    def test_11_gcs_transport_default_and_sm120_manifests_pinned(self) -> None:
        gcs_src = Path(gcs_mod.__file__).read_text(encoding="utf-8")
        cache_src = Path(cache_mod.__file__).read_text(encoding="utf-8")
        # Regional bucket rawchunks-acestep-us-central1 rejects BidiReadObject (GRPC_BIDI_READ_OBJECT_NOT_ALLOWLISTED),
        # so multi-range HTTPS is the production default while DirectPath gRPC remains selectable via env.
        self.assertIn('(os.getenv("ACESTEP_GCS_TRANSPORT") or "https")', gcs_src)
        self.assertIn('(os.getenv("ACESTEP_GCS_TRANSPORT") or "https")', cache_src)

        backend_root = Path(__file__).resolve().parents[2]
        k8s_yaml = backend_root / "k8s" / "acestep-xl-15.yaml"
        self.assertFalse(k8s_yaml.exists(), "stale k8s/acestep-xl-15.yaml must be deleted")

        cr_yaml = backend_root / "deploy" / "gpu.yaml"
        self.assertTrue(cr_yaml.is_file(), "deploy/gpu.yaml not found")
        cr_text = cr_yaml.read_text(encoding="utf-8")
        for expected in (
            "nvidia-rtx-pro-6000",
            "containerConcurrency: 12",
            "ACESTEP_GCS_TRANSPORT",
            "ACESTEP_GCS_WORKERS",
            "ACESTEP_COMPILE_CACHE_GCS",
            "ACESTEP_COMPILE_MODEL",
            "TORCHINDUCTOR_FX_GRAPH_CACHE",
            "TORCHINDUCTOR_AUTOGRAD_CACHE",
            "TORCHINDUCTOR_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "HF_HUB_OFFLINE",
            "ACESTEP_CACHE_STEMS_IN_REDIS",
            "ACESTEP_LM_BACKEND",
            "ACESTEP_LM_GPU_MEMORY_UTILIZATION",
            "ACESTEP_VAE_DECODE_CHUNK_SIZE",
            "ACESTEP_HTTP_WORKERS",
            "ACESTEP_GEN_LANE_LIMIT",
            "ACESTEP_UTILITY_LANE_LIMIT",
            "ACESTEP_VALKEY_UPLOAD_TIMEOUT_SEC",
            "ACESTEP_INIT_SWAPPER",
            "ACESTEP_INIT_ISOLATOR",
            "VALKEY_REQUESTS_PASSWORD",
            "name: hf-token",
            "TORCH_CUDA_ARCH_LIST",
            "flash_attn_2",
            "ACESTEP_MSST_BATCH_SIZE",
            "ACESTEP_LM_KV_DTYPE",
            "value: fp8_e4m3",
            "PYTORCH_CUDA_ALLOC_CONF",
            "ACESTEP_CLEAN_ROOM_ONLY",
        ):
            self.assertIn(expected, cr_text)
        for forbidden in (
            "GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS",
            "ACESTEP_INIT_DEMUCS",
            "ACESTEP_TRAINING_URL",
            "ACESTEP_MAX_EXECUTORS",
            "ACESTEP_ROFORMER_BATCH_SIZE",
            "ACESTEP_ROFORMER_FP16",
        ):
            self.assertNotIn(forbidden, cr_text)

        deploy_mjs = (backend_root / "deploy.mjs").read_text(encoding="utf-8")
        self.assertIn("config: 'worker/cloudbuild.yaml'", deploy_mjs)
        self.assertIn("--set-env-vars", deploy_mjs)
        self.assertIn("--set-secrets", deploy_mjs)
        self.assertIn("--task-timeout", deploy_mjs)
        self.assertIn("900s", deploy_mjs)
        self.assertIn("ACESTEP_GCS_TRANSPORT=https", deploy_mjs)
        self.assertIn("ACESTEP_MSST_BATCH_SIZE=8", deploy_mjs)
        self.assertIn("ACESTEP_LM_KV_DTYPE=fp8_e4m3", deploy_mjs)
        self.assertNotIn("ACESTEP_ROFORMER_FP16", deploy_mjs)
        self.assertIn("ACESTEP_ATTENTION_BACKEND=flash_attn_2", deploy_mjs)
        self.assertIn("ACESTEP_COMPILE_CACHE_GCS=", deploy_mjs)
        self.assertIn("ACESTEP_LM_BACKEND=vllm", deploy_mjs)
        self.assertIn("HF_TOKEN=hf-token:latest", deploy_mjs)
        self.assertNotIn("acestep-xl-15.yaml", deploy_mjs)

    def test_12_cold_start_skips_stock_vae_and_start_lokr_removed(self) -> None:
        # 12a: scragvae skips stock vae
        dl_calls: list[str] = []
        state = types.SimpleNamespace(
            handler=mock.MagicMock(),
            llm_handler=mock.MagicMock(),
            _config_path="acestep-v15-xl-turbo",
            _initialized=False,
            _init_error=None,
        )
        state.handler.initialize_service.return_value = ("✅ ok", True)
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"ACESTEP_VAE_CHECKPOINT": "scragvae"}, clear=False), \
                 mock.patch.object(init_svc_mod, "get_checkpoints_dir", return_value=Path(td)), \
                 mock.patch.object(init_svc_mod, "get_gpu_config", return_value=types.SimpleNamespace(gpu_memory_gb=96.0)):
                init_svc_mod.initialize_models_for_request(
                    app_state=state,
                    model_name="acestep-v15-xl-turbo",
                    init_llm=False,
                    requested_lm_model_path=None,
                    get_project_root=lambda: td,
                    get_model_name=lambda p: p,
                    ensure_model_downloaded=lambda name, d: (dl_calls.append(name) or d),
                    env_bool=lambda k, d=False: d,
                )
        self.assertEqual(dl_calls, ["acestep-v15-xl-turbo"])

        # 12b: /v1/training/start_lokr removed & rejected
        self.assertNotIn("/v1/training/start_lokr", role_mod._QUEUED_TRAINING_CONTROL_PATHS)
        app = FastAPI()
        training_mod.register_training_routes(app, lambda: None, lambda data: {"data": data})
        client = TestClient(app)
        self.assertEqual(client.post("/v1/training/start_lokr", json={}).status_code, 404)
        with self.assertRaises(ValueError):
            training_mod.prepare_training_request(types.SimpleNamespace(), {"tensor_dir": "/tmp/t"}, adapter_type="lokr")

    def test_13_run_one_job_runtime_end_to_end_cancel_and_recovery(self) -> None:
        store = _MemoryJobStore()
        handler = _DummySlotHandler()
        executor = ThreadPoolExecutor(max_workers=2)

        async def _ensure_init(_state):
            return None

        def _build_blocking(sel_handler, _model_name):
            x = torch.arange(8, dtype=torch.float32).unsqueeze(0)
            for _ in range(20):
                x = sel_handler.model.decoder(x)
            return {"audio_paths": [], "metas": {}}

        async def _run() -> None:
            app_state = types.SimpleNamespace(
                job_store=store,
                executor=executor,
                handler=handler,
                temp_audio_files=[],
                stats_lock=asyncio.Lock(),
                recent_durations=[],
                avg_job_seconds=1.0,
            )
            with mock.patch("acestep.api.adapters.prepare_job_adapter", new=mock.AsyncMock()), \
                 mock.patch("acestep.api.media.cache_audio_files"):
                handler.model.decoder.steps_run = 0
                handler.model.decoder.on_step = (
                    lambda s: cancel_mod.mark_cancelled(store, "rt-cancel") if s == 2 else None
                )
                await run_one_job_runtime(
                    app_state=app_state,
                    store=types.SimpleNamespace(),
                    job_id="rt-cancel",
                    req=types.SimpleNamespace(model="acestep-v15-xl-turbo", lora_path=None),
                    ensure_models_initialized_fn=_ensure_init,
                    select_generation_handler_fn=lambda **kw: (handler, "acestep-v15-xl-turbo"),
                    get_model_name=lambda m: m,
                    build_blocking_result_fn=_build_blocking,
                    update_progress_job_cache_fn=lambda **kw: None,
                    update_terminal_job_cache_fn=lambda **kw: None,
                    map_status=lambda s: s,
                    result_key_prefix="res:",
                    result_expire_seconds=60,
                    log_fn=lambda _msg: None,
                )
                self.assertEqual(handler.model.decoder.steps_run, 2)
                self.assertEqual(store.statuses["rt-cancel"][0], "failed")

                handler.model.decoder.steps_run = 0
                handler.model.decoder.on_step = None
                await run_one_job_runtime(
                    app_state=app_state,
                    store=types.SimpleNamespace(),
                    job_id="rt-ok",
                    req=types.SimpleNamespace(model="acestep-v15-xl-turbo", lora_path=None),
                    ensure_models_initialized_fn=_ensure_init,
                    select_generation_handler_fn=lambda **kw: (handler, "acestep-v15-xl-turbo"),
                    get_model_name=lambda m: m,
                    build_blocking_result_fn=_build_blocking,
                    update_progress_job_cache_fn=lambda **kw: None,
                    update_terminal_job_cache_fn=lambda **kw: None,
                    map_status=lambda s: s,
                    result_key_prefix="res:",
                    result_expire_seconds=60,
                    log_fn=lambda _msg: None,
                )
                self.assertEqual(handler.model.decoder.steps_run, 20)
                self.assertEqual(store.statuses["rt-ok"][0], "succeeded")

        try:
            asyncio.run(_run())
        finally:
            executor.shutdown(wait=True)

    def test_14_roformer_uses_cfg_audio_chunk_size_and_startup_warmup(self) -> None:
        # 14a: Must prefer cfg.audio.chunk_size (352800 = 8.0s) even when dim_t=256 (112455 = 2.55s)
        cfg = types.SimpleNamespace(
            audio=types.SimpleNamespace(sample_rate=44100, hop_length=441, chunk_size=352800),
            model=types.SimpleNamespace(stft_hop_length=441),
            inference=types.SimpleNamespace(dim_t=256),
            training=types.SimpleNamespace(instruments=["Vocals", "Instrumental"], target_instrument="Vocals"),
        )
        inst = types.SimpleNamespace(
            is_roformer=True,
            model_data_cfgdict=cfg,
            segment_size=256,
            is_native_fp16=False,
            is_torch_compiled=False,
        )
        self.assertEqual(separate_mod._resolve_roformer_chunk_size(inst, cfg), 352800)

        # Fallback to stft_hop_length * (dim_t - 1) only when cfg.audio.chunk_size is absent
        cfg_no_cs = types.SimpleNamespace(
            audio=types.SimpleNamespace(sample_rate=44100, hop_length=441),
            model=types.SimpleNamespace(stft_hop_length=441),
            inference=types.SimpleNamespace(dim_t=801),
        )
        self.assertEqual(separate_mod._resolve_roformer_chunk_size(inst, cfg_no_cs), 352800)

        # 14b: warmup_roformer_separator runs 1 dummy [1, 2, chunk_size] pass
        seen_shapes: list[tuple[int, ...]] = []

        class _WarmModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                seen_shapes.append(tuple(x.shape))
                return x

        warm_cfg = types.SimpleNamespace(
            audio=types.SimpleNamespace(sample_rate=44100, hop_length=441, chunk_size=8820),
            model=types.SimpleNamespace(stft_hop_length=441),
            inference=types.SimpleNamespace(dim_t=256),
        )
        warm_inst = types.SimpleNamespace(
            is_roformer=True,
            model_run=_WarmModel(),
            model_data_cfgdict=warm_cfg,
            segment_size=256,
            is_native_fp16=True,
            is_torch_compiled=False,
        )
        separate_mod.warmup_roformer_separator(types.SimpleNamespace(model_instance=warm_inst))
        self.assertEqual(seen_shapes, [(1, 2, 8820)])

    def test_15_startup_warms_vae_after_llm_and_warms_audioseal_and_roformer(self) -> None:
        events: list[str] = []

        app = FastAPI()
        app.state.gpu_config = types.SimpleNamespace(gpu_memory_gb=96.0)
        handler = mock.MagicMock()
        handler.initialize_service.return_value = ("✅ ok", True)
        handler.model = None
        handler.vae = object()
        handler2 = mock.MagicMock()
        handler2.vae = None
        llm_handler = mock.MagicMock()
        app.state.handler = handler
        app.state.handler2 = handler2
        app.state.llm_handler = llm_handler

        fake_wm_gen = object()
        with tempfile.TemporaryDirectory() as td:
            env = {
                "ACESTEP_GCS_BUCKET": "",
                "ACESTEP_VAE_CHECKPOINT": "scragvae",
                "ACESTEP_CONFIG_PATH": "acestep-v15-xl-turbo",
                "ACESTEP_INIT_LLM": "true",
                "ACESTEP_INIT_MSST": "true",
                "ACESTEP_WATERMARK_ENABLED": "true",
                "ACESTEP_DEVICE": "cpu",
            }
            with mock.patch.dict(os.environ, env, clear=False), \
                 mock.patch.object(startup_mod, "get_checkpoints_dir", return_value=Path(td)), \
                 mock.patch.object(startup_mod, "initialize_llm_at_startup", side_effect=lambda **kw: events.append("llm_init")), \
                 mock.patch.object(startup_mod.nanovllm, "install_fast_nanovllm", side_effect=lambda *a: events.append("llm_fast")), \
                 mock.patch.object(startup_mod.nanovllm, "warmup_llm_pipeline", side_effect=lambda *a: events.append("llm_warmup")), \
                 mock.patch.object(startup_mod.kernels, "compile_and_warmup_vae_decoder", side_effect=lambda *a: events.append("vae_warmup")), \
                 mock.patch("acestep.api.http.watermark.get_generator", side_effect=lambda: (events.append("wm_load") or fake_wm_gen)), \
                 mock.patch("acestep.api.http.watermark.watermark_waveform", side_effect=lambda wav, **kw: (events.append("wm_warmup") or wav)), \
                 mock.patch("acestep.api.http.separate.is_msst_ready", side_effect=lambda mode: mode in ("6stem", "drum_kit")), \
                 mock.patch("acestep.api.http.separate.warmup_msst_separator", side_effect=lambda mode: events.append(f"msst_warmup:{mode}")), \
                 mock.patch("acestep.api.http.separate.get_separator", side_effect=AssertionError("Legacy demucs must not warm under default clean-room boot")), \
                 mock.patch("acestep.api.http.separate.get_roformer_separator", side_effect=AssertionError("Legacy roformer must not warm under default clean-room boot")):
                os.environ.pop("ACESTEP_CLEAN_ROOM_ONLY", None)
                startup_mod.do_model_initialization(
                    app=app,
                    handler=handler,
                    llm_handler=llm_handler,
                    handler2=handler2,
                    handler3=None,
                    config_path2="",
                    config_path3="",
                    get_project_root=lambda: td,
                    get_model_name=lambda p: p,
                    ensure_model_downloaded=lambda name, d: os.path.join(d, name),
                    env_bool=lambda k, d=False: os.getenv(k, str(d)).lower() in ("1", "true", "yes"),
                )

        self.assertIn("llm_warmup", events)
        self.assertIn("vae_warmup", events)
        self.assertGreater(events.index("vae_warmup"), events.index("llm_warmup"), f"VAE must warm AFTER LLM: {events}")
        self.assertIn("wm_load", events)
        self.assertIn("wm_warmup", events)
        self.assertIn("msst_warmup:6stem", events)
        self.assertIn("msst_warmup:drum_kit", events)
        self.assertGreater(events.index("msst_warmup:6stem"), events.index("wm_warmup"))
        self.assertIs(handler2.vae, handler.vae)

    def test_16_roformer_tukey_cola_1s_overlap_identity_and_30_chunks(self) -> None:
        # 16a: Default 1.0s Tukey COLA schedule for 210s @ 44.1 kHz, chunk_size=352800 (8.0s)
        chunk_size = 352_800
        sr = 44_100
        total_210s = 210 * sr  # 9,261,000 samples
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ACESTEP_ROFORMER_OVERLAP", None)
            os.environ.pop("ACESTEP_ROFORMER_OVERLAP_SEC", None)
            step, window, is_tukey = separate_mod._resolve_roformer_schedule(chunk_size, sr, torch.device("cpu"))
        self.assertTrue(is_tukey)
        self.assertEqual(step, 308_700)  # 7.0s stride = 8.0s - 1.0s overlap
        starts_tukey = separate_mod._roformer_chunk_starts(total_210s, chunk_size, step)
        self.assertEqual(len(starts_tukey), 30, f"Expected 30 chunks (2 batches of 16), got {len(starts_tukey)}")

        # Compare against explicit ACESTEP_ROFORMER_OVERLAP=2 (52 chunks / 4 batches)
        with mock.patch.dict(os.environ, {"ACESTEP_ROFORMER_OVERLAP": "2"}, clear=False):
            step_ov2, _, is_tukey_ov2 = separate_mod._resolve_roformer_schedule(chunk_size, sr, torch.device("cpu"))
        self.assertFalse(is_tukey_ov2)
        starts_ov2 = separate_mod._roformer_chunk_starts(total_210s, chunk_size, step_ov2)
        self.assertEqual(len(starts_ov2), 52)

        # Verify exact COLA interior sum w[k] + w[chunk_size - ov + k] == 1.0
        ov = chunk_size - step
        cola_sum = window[:ov] + window[chunk_size - ov :]
        self.assertLess(float((cola_sum - 1.0).abs().max().item()), 1e-6)

        # 16b: End-to-end identity reconstruction through _run_roformer_gpu_batched (max_err < 1e-5)
        class _IdentityModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))
                self.chunks_seen = 0

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.chunks_seen += int(x.shape[0])
                return x

        small_chunk = 8_000
        small_sr = 4_000  # 2.0s chunk, 0.25s = 1000-sample overlap -> stride 7000
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "id.wav"
            # Non-multiple length (25,321 samples @ 4000 Hz) to exercise first, middle, and tail overlap
            n_samples = 25_321
            t = np.arange(n_samples, dtype=np.float32) / small_sr
            sig = np.stack([0.5 * np.sin(2 * np.pi * 220.0 * t), 0.4 * np.cos(2 * np.pi * 330.0 * t)], axis=1)
            write_audio_array(src_path, sig, sample_rate=small_sr, audio_format="wav32")

            id_model = _IdentityModel()
            cfg = types.SimpleNamespace(
                audio=types.SimpleNamespace(sample_rate=small_sr, hop_length=100, chunk_size=small_chunk),
                model=types.SimpleNamespace(stft_hop_length=100),
                inference=types.SimpleNamespace(dim_t=81),
                training=types.SimpleNamespace(instruments=["Vocals", "Instrumental"], target_instrument="Vocals"),
            )
            inst = types.SimpleNamespace(
                is_roformer=True,
                model_run=id_model,
                model_data_cfgdict=cfg,
                segment_size=81,
                normalization_threshold=0.9,
                is_native_fp16=False,
                is_torch_compiled=False,
            )
            with mock.patch.dict(os.environ, {"ACESTEP_ROFORMER_OVERLAP_SEC": "0.05"}, clear=False):
                os.environ.pop("ACESTEP_ROFORMER_OVERLAP", None)
                # Keep model_sr == 48000 to verify pure Tukey COLA reconstruction without resample filter ripple
                cfg.audio.sample_rate = 48_000
                write_audio_array(src_path, sig, sample_rate=48_000, audio_format="wav32")
                # chunk_size=8000, 0.05s overlap = 2400 samples -> step=5600 -> 5 chunks for 25321 samples
                stems = separate_mod._run_roformer_gpu_batched(inst, src_path, "all", "wav32")

            recon_voc = stems["vocals"]
            recon_ins = stems["instrumental"]
            max_err = float(np.max(np.abs(recon_voc - sig)))
            ins_err = float(np.max(np.abs(recon_ins)))
            self.assertLess(max_err, 1e-5, f"Tukey COLA identity max_err={max_err}")
            self.assertLess(ins_err, 1e-5, f"Residual instrumental should be ~0 for identity model, got {ins_err}")
            self.assertEqual(id_model.chunks_seen, 5)

    def test_17_src_audio_local_path_hit_fallback_and_traversal_rejection(self) -> None:
        # 17a: Schema + request builder parse src_audio_local_path from body and overrides
        class _MiniParser:
            def __init__(self, data: dict) -> None:
                self._d = data

            def str(self, k: str, default: str = "") -> str:
                v = self._d.get(k)
                return str(v) if v is not None else default

            def bool(self, k: str, default: bool = False) -> bool:
                v = self._d.get(k)
                return bool(v) if v is not None else default

            def int(self, k: str, default=None):
                v = self._d.get(k)
                return int(v) if v is not None else default

            def float(self, k: str, default=None):
                v = self._d.get(k)
                return float(v) if v is not None else default

            def get(self, k: str, default=None):
                return self._d.get(k, default)

        built = rtb_mod.build_generate_music_request(
            _MiniParser({
                "src_audio_path": "https://cdn.example.com/song.wav",
                "src_audio_local_path": "/tmp/acestep/api_audio/abc.wav",
            }),
            rtm_mod.GenerateMusicRequest,
            "Generate music",
            0.85,
            2.5,
            0.9,
        )
        self.assertEqual(built.src_audio_local_path, "/tmp/acestep/api_audio/abc.wav")

        built_override = rtb_mod.build_generate_music_request(
            _MiniParser({"src_audio_path": "https://cdn.example.com/song.wav"}),
            rtm_mod.GenerateMusicRequest,
            "Generate music",
            0.85,
            2.5,
            0.9,
            src_audio_local_path="/tmp/acestep/api_audio/override.wav",
        )
        self.assertEqual(built_override.src_audio_local_path, "/tmp/acestep/api_audio/override.wav")

        with tempfile.TemporaryDirectory() as outer_td:
            outer = Path(outer_td)
            allowed_root = outer / "worker_tmp"
            api_audio = allowed_root / "api_audio"
            api_audio.mkdir(parents=True)
            hit_file = api_audio / "fresh.wav"
            hit_file.write_bytes(b"RIFF1234WAVE")
            empty_file = api_audio / "empty.wav"
            empty_file.write_bytes(b"")
            outside_file = outer / "secret.wav"
            outside_file.write_bytes(b"SECRET")
            escape_link = api_audio / "escape.wav"
            escape_link.symlink_to(outside_file)

            with mock.patch.dict(os.environ, {"ACESTEP_TMPDIR": str(allowed_root)}, clear=False):
                # 17b: Local hit uses local path directly (zero remote download for src, ref still resolves)
                calls: list[str] = []

                def _fake_resolve(url, store=None):
                    calls.append(url)
                    return f"/dev/shm/downloaded_{len(calls)}.wav"

                req_hit = types.SimpleNamespace(
                    src_audio_path="https://cdn.example.com/song.wav",
                    src_audio_local_path=str(hit_file),
                    reference_audio_path="https://cdn.example.com/ref.wav",
                )
                with mock.patch.object(io_audio_mod, "resolve_audio_source", side_effect=_fake_resolve):
                    io_audio_mod.resolve_job_audio_inputs(req_hit)
                self.assertEqual(req_hit.src_audio_path, str(hit_file.resolve()))
                self.assertEqual(calls, ["https://cdn.example.com/ref.wav"])
                self.assertEqual(req_hit.reference_audio_path, "/dev/shm/downloaded_1.wav")

                # 17c: Missing file, 0-byte file, outside path, dotdot traversal, symlink escape, relative path, URL all fall back
                bad_hints = [
                    str(api_audio / "missing.wav"),
                    str(empty_file),
                    str(outside_file),
                    f"{api_audio}/../../secret.wav",
                    str(escape_link),
                    "api_audio/fresh.wav",
                    "https://cdn.example.com/song.wav",
                    str(api_audio),  # directory, not file
                ]
                for hint in bad_hints:
                    calls.clear()
                    req_fb = types.SimpleNamespace(
                        src_audio_path="https://cdn.example.com/song.wav",
                        src_audio_local_path=hint,
                        reference_audio_path=None,
                    )
                    with mock.patch.object(io_audio_mod, "resolve_audio_source", side_effect=_fake_resolve):
                        io_audio_mod.resolve_job_audio_inputs(req_fb)
                    self.assertEqual(calls, ["https://cdn.example.com/song.wav"], f"Hint should have fallen back: {hint}")
                    self.assertEqual(req_fb.src_audio_path, "/dev/shm/downloaded_1.wav")

    def test_18_startup_runs_final_vae_5250_warmup_on_executor_after_all_models_and_threadsafe(self) -> None:
        events: list[str] = []
        main_tid = threading.get_ident()
        observed: dict[str, object] = {}

        class _DummyVae(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
                self.dtype = torch.bfloat16

        from contextlib import contextmanager

        @contextmanager
        def _fake_load_ctx(name: str):
            events.append(f"load_ctx:{name}")
            yield

        def _fake_tiled_decode(latents: torch.Tensor, offload_wav_to_cpu: bool = False):
            events.append("final_vae_5250")
            observed["tid"] = threading.get_ident()
            observed["shape"] = tuple(latents.shape)
            observed["dtype"] = latents.dtype
            observed["contiguous"] = latents.is_contiguous()
            observed["offload"] = offload_wav_to_cpu
            return torch.zeros((1, 2, 16))

        executor = ThreadPoolExecutor(max_workers=1)
        try:
            app = FastAPI()
            app.state.gpu_config = types.SimpleNamespace(gpu_memory_gb=96.0)
            app.state.executor = executor
            handler = mock.MagicMock()
            handler.initialize_service.return_value = ("✅ ok", True)
            handler.model = None
            handler.vae = _DummyVae()
            handler._load_model_context = _fake_load_ctx
            handler.tiled_decode = _fake_tiled_decode
            llm_handler = mock.MagicMock()
            app.state.handler = handler
            app.state.llm_handler = llm_handler

            with tempfile.TemporaryDirectory() as td:
                env = {
                    "ACESTEP_GCS_BUCKET": "",
                    "ACESTEP_VAE_CHECKPOINT": "scragvae",
                    "ACESTEP_CONFIG_PATH": "acestep-v15-xl-turbo",
                    "ACESTEP_INIT_LLM": "true",
                    "ACESTEP_INIT_MSST": "true",
                    "ACESTEP_WATERMARK_ENABLED": "true",
                    "ACESTEP_DEVICE": "cpu",
                }
                with mock.patch.dict(os.environ, env, clear=False), \
                     mock.patch.object(startup_mod, "get_checkpoints_dir", return_value=Path(td)), \
                     mock.patch.object(torch.cuda, "is_available", return_value=True), \
                     mock.patch.object(torch.cuda, "synchronize"), \
                     mock.patch.object(startup_mod, "initialize_llm_at_startup", side_effect=lambda **kw: events.append("llm_init")), \
                     mock.patch.object(startup_mod.nanovllm, "install_fast_nanovllm"), \
                     mock.patch.object(startup_mod.nanovllm, "warmup_llm_pipeline", side_effect=lambda *a: events.append("llm_warmup")), \
                     mock.patch.object(startup_mod.kernels, "compile_and_warmup_vae_decoder", side_effect=lambda *a: events.append("vae_compile")), \
                     mock.patch("acestep.api.http.watermark.get_generator", return_value=object()), \
                     mock.patch("acestep.api.http.watermark.watermark_waveform", side_effect=lambda wav, **kw: (events.append("wm_warmup") or wav)), \
                     mock.patch("acestep.api.http.separate.is_msst_ready", side_effect=lambda mode: mode in ("6stem", "drum_kit")), \
                     mock.patch("acestep.api.http.separate.warmup_msst_separator", side_effect=lambda mode: events.append(f"msst_warmup:{mode}")), \
                     mock.patch("acestep.api.http.separate.get_separator", side_effect=AssertionError("Legacy demucs must not load on clean-room boot")), \
                     mock.patch("acestep.api.http.separate.get_roformer_separator", side_effect=AssertionError("Legacy roformer must not load on clean-room boot")), \
                     mock.patch("acestep.api.gpu.ensure_all_handlers_threadsafe", side_effect=lambda *a: events.append("threadsafe")):
                    os.environ.pop("ACESTEP_CLEAN_ROOM_ONLY", None)
                    # Avoid moving dummy_wm to real cuda device on CPU-only test container
                    orig_zeros = torch.zeros
                    with mock.patch.object(
                        torch,
                        "zeros",
                        side_effect=lambda *a, **kw: orig_zeros(*a, **{**kw, "device": "cpu"}),
                    ):
                        startup_mod.do_model_initialization(
                            app=app,
                            handler=handler,
                            llm_handler=llm_handler,
                            handler2=None,
                            handler3=None,
                            config_path2="",
                            config_path3="",
                            get_project_root=lambda: td,
                            get_model_name=lambda p: p,
                            ensure_model_downloaded=lambda name, d: os.path.join(d, name),
                            env_bool=lambda k, d=False: os.getenv(k, str(d)).lower() in ("1", "true", "yes"),
                        )

            self.assertIn("final_vae_5250", events)
            final_idx = events.index("final_vae_5250")
            for prior in ("llm_warmup", "vae_compile", "wm_warmup", "msst_warmup:6stem", "msst_warmup:drum_kit", "threadsafe", "load_ctx:vae"):
                self.assertIn(prior, events)
                self.assertLess(events.index(prior), final_idx, f"{prior} must precede final_vae_5250: {events}")
            self.assertNotEqual(observed["tid"], main_tid, "Final VAE warmup must execute on app.state.executor thread")
            self.assertEqual(observed["shape"], (1, 64, 5250))
            self.assertEqual(observed["dtype"], torch.bfloat16)
            self.assertTrue(observed["contiguous"])
            self.assertFalse(observed["offload"])
        finally:
            executor.shutdown(wait=True)

    def test_19_w3_latent_string_and_generation_extras_and_constrained_decoding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lat_path = Path(td) / "repaint.pt"
            expected = torch.randn((1, 8, 64), dtype=torch.float32)
            torch.save({"latents": expected}, str(lat_path))

            resolved = io_audio_mod.resolve_latent_source(str(lat_path))
            self.assertIsNotNone(resolved)
            self.assertTrue(torch.equal(resolved, expected))

            class _Params:
                def __init__(self, **kw) -> None:
                    self.__dict__.update(kw)

            class _Config:
                def __init__(self, **kw) -> None:
                    self.__dict__.update(kw)

            req = rtm_mod.GenerateMusicRequest(
                prompt="ambient synth",
                constrained_decoding=False,
                source_repaint_latents=str(lat_path),
                flow_edit_morph=True,
                flow_edit_source_caption="old caption",
                retake_variance=0.35,
                audio_code_string="<|audio_code_1|>",
            )
            with mock.patch.multiple(setup_mod, GenerationParams=_Params, GenerationConfig=_Config):
                setup = setup_mod.build_generation_setup(
                    req=req,
                    caption="ambient synth",
                    lyrics="",
                    bpm=120,
                    key_scale="C major",
                    time_signature="4",
                    audio_duration=10.0,
                    thinking=False,
                    sample_mode=False,
                    format_has_duration=False,
                    use_cot_caption=False,
                    use_cot_language=False,
                    lm_top_k=0,
                    lm_top_p=0.9,
                    parse_timesteps=lambda _t: None,
                    is_instrumental=lambda _l: True,
                    default_dit_instruction="gen",
                    task_instructions={},
                )
            self.assertFalse(setup.params.use_constrained_decoding)
            self.assertTrue(setup.extras.flow_edit_morph)
            self.assertEqual(setup.extras.flow_edit_source_caption, "old caption")
            self.assertAlmostEqual(setup.extras.retake_variance, 0.35)
            self.assertEqual(setup.extras.audio_code_string, "<|audio_code_1|>")
            self.assertTrue(torch.equal(setup.extras.source_repaint_latents, expected))
            self.assertTrue(torch.equal(setup.params.source_repaint_latents, expected))

    def test_20_w5_lora_timeout_taint_manual_lora_reentrancy_and_shift_cfg(self) -> None:
        # 20a: StaticLoRASlot tainting avoids deadlock when diffusion_lock is stuck
        handler = _DummySlotHandler()
        dlock = gpu_mod.diffusion_lock(handler)
        dlock.acquire()
        try:
            handler._slot_tainted = True
            handler.slot.mark_tainted("timeout")
            self.assertTrue(handler.slot.tainted)
            self.assertFalse(handler.slot.deactivate(timeout=0.05))
        finally:
            dlock.release()

        # 20b: _rawchunks_manual_lora preserved across non-LoRA job _ensure_base_mode
        h_manual = _DummySlotHandler()
        h_manual._rawchunks_manual_lora = {"adapter": "manual"}
        with gpu_mod.lora_job_context(h_manual, types.SimpleNamespace(lora_path=None)):
            pass
        self.assertEqual(h_manual.deactivate_count, 0)

        # 20c: gpu_shared_call thread-local reentrancy does not deadlock
        def _nested_shared() -> str:
            return gpu_mod.gpu_shared_call(lambda: "ok")

        self.assertEqual(gpu_mod.gpu_shared_call(_nested_shared), "ok")

        # 20d: shift >= 2.5 enforces cfg_interval_end = 1.0
        self.assertEqual(kernels_mod.normalize_cfg_interval_end(2.5, 0.7), 1.0)
        self.assertEqual(kernels_mod.normalize_cfg_interval_end(3.0, 0.5), 1.0)
        self.assertEqual(kernels_mod.normalize_cfg_interval_end(1.5, 0.7), 0.7)

        # 20e: _build_cfg_t_schedule builds exact CPU float schedule for Euler and returns None when non-static
        sched_euler = kernels_mod._build_cfg_t_schedule(infer_steps=4, shift=1.0, timesteps=None)
        self.assertEqual(sched_euler, [1.0, 0.75, 0.5, 0.25])
        sched_custom = kernels_mod._build_cfg_t_schedule(infer_steps=4, shift=1.0, timesteps=[0.9, 0.6, 0.3, 0.0])
        self.assertEqual(sched_custom, [0.9, 0.6, 0.3])
        self.assertIsNone(kernels_mod._build_cfg_t_schedule(infer_steps=4, shift=1.0, timesteps=None, sampler_mode="heun"))
        self.assertIsNone(kernels_mod._build_cfg_t_schedule(infer_steps=4, shift=1.0, timesteps=None, cover_noise_strength=0.25))
        self.assertIsNone(kernels_mod._build_cfg_t_schedule(infer_steps=None, shift=1.0, timesteps=None))

    def test_21_w6_cancel_lru_cap_weights_manifest_and_role_lokr_404(self) -> None:
        # 21a: _CANCELLED_JOBS LRU capped at MAX_CANCELLED_JOBS
        orig_max = cancel_mod._MAX_CANCELLED_JOBS
        try:
            cancel_mod._MAX_CANCELLED_JOBS = 10
            cancel_mod._CANCELLED_JOBS.clear()
            for i in range(25):
                cancel_mod.mark_cancelled(None, f"job-{i}")
            self.assertLessEqual(len(cancel_mod._CANCELLED_JOBS), 10)
            self.assertTrue(cancel_mod.is_cancelled(None, "job-24"))
            self.assertFalse(cancel_mod.is_cancelled(None, "job-0"))
        finally:
            cancel_mod._MAX_CANCELLED_JOBS = orig_max
            cancel_mod._CANCELLED_JOBS.clear()

        # 21b: weights.json exists and documents Gate 4 governance metadata
        manifest_path = Path(__file__).resolve().parents[2] / "worker" / "weights.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertIsInstance(manifest["models"], list)
        self.assertGreaterEqual(len(manifest["models"]), 10)
        for entry in manifest["models"]:
            for field in ("model_id", "code_license", "weight_license", "training_data_audit", "commercial_clean", "clean_room_retrain_required"):
                self.assertIn(field, entry, f"Missing {field} in weights.json for {entry}")

    def test_22_phase6_direct_audio_edit_contrast_mimo_null_and_drum_onsets(self) -> None:
        # 22a: DirectAudioEdit bar-localized contrast enforces exact 0.0 drift outside edited bars
        mask = gm_mod.build_bar_localized_edit_mask(
            200,
            frame_rate_hz=25.0,
            sections=[{"label": "Chorus", "start_bar": 1, "end_bar": 2}],
            bpm=120.0,
            beats_per_bar=4,
            crossfade_frames=0,
        )
        self.assertEqual(tuple(mask.shape), (1, 200, 1))
        z0 = torch.randn((1, 200, 64), dtype=torch.float32)
        v_src = torch.randn((1, 200, 64), dtype=torch.float32)
        v_tgt = torch.randn((1, 200, 64), dtype=torch.float32)
        z1 = gm_mod.apply_direct_audio_edit_step(z0, v_tgt, v_src, 0.25, edit_mask=mask, scale=1.0)
        # Bar 1..2 at 120 BPM (2.0s/bar) @ 25 Hz -> frames 50..100
        self.assertEqual(float((z1[:, :50, :] - z0[:, :50, :]).abs().max()), 0.0)
        self.assertEqual(float((z1[:, 100:, :] - z0[:, 100:, :]).abs().max()), 0.0)
        expected_mid = z0[:, 50:100, :] + 0.25 * (v_tgt[:, 50:100, :] - v_src[:, 50:100, :])
        self.assertLess(float((z1[:, 50:100, :] - expected_mid).abs().max()), 1e-6)

        # 22b: Sony MIMO iterative mixture-consistent projection achieves < -90 dBFS null on 6stem & drum_kit
        sr = 48000
        t = np.arange(sr * 2, dtype=np.float32) / float(sr)
        raw_6 = {
            "vocals": np.stack([0.25 * np.sin(2 * np.pi * 440 * t), 0.22 * np.sin(2 * np.pi * 440 * t)], axis=0),
            "drums": np.stack([0.20 * np.sin(2 * np.pi * 80 * t), 0.20 * np.sin(2 * np.pi * 80 * t)], axis=0),
            "bass": np.stack([0.18 * np.sin(2 * np.pi * 55 * t), 0.18 * np.sin(2 * np.pi * 55 * t)], axis=0),
            "guitar": np.stack([0.12 * np.sin(2 * np.pi * 330 * t), 0.15 * np.sin(2 * np.pi * 330 * t)], axis=0),
            "piano": np.stack([0.14 * np.sin(2 * np.pi * 523 * t), 0.14 * np.sin(2 * np.pi * 523 * t)], axis=0),
            "other": np.stack([0.08 * np.sin(2 * np.pi * 880 * t), 0.08 * np.sin(2 * np.pi * 880 * t)], axis=0),
        }
        mix = sum(raw_6.values())
        noisy_est = {k: v * 0.87 for k, v in raw_6.items()}
        projected, null_db = separate_mod.mimo_iterative_project(mix, noisy_est, passes=2)
        self.assertLess(null_db, -90.0)
        recon = sum(v.astype(np.float64) for v in projected.values())
        self.assertLess(float(np.max(np.abs(mix.astype(np.float64) - recon))), 1e-5)

        # 22c: 5-piece drum_kit + phase-invert room_residual null < -90 dBFS + midi_onsets detection
        kit = {k: np.zeros((2, sr * 2), dtype=np.float32) for k in ("kick", "snare", "toms", "hihat", "cymbals")}
        env = np.exp(-np.arange(2400, dtype=np.float32) / 400.0)
        kick_hit = 0.8 * np.sin(2 * np.pi * 70.0 * np.arange(2400, dtype=np.float32) / sr) * env
        snare_hit = 0.7 * np.sin(2 * np.pi * 400.0 * np.arange(2400, dtype=np.float32) / sr) * env
        hihat_hit = 0.5 * np.sin(2 * np.pi * 9000.0 * np.arange(2400, dtype=np.float32) / sr) * env
        for b_sec in (0.25, 1.25):
            idx = int(b_sec * sr)
            kit["kick"][:, idx : idx + 2400] += kick_hit
        for b_sec in (0.75, 1.75):
            idx = int(b_sec * sr)
            kit["snare"][:, idx : idx + 2400] += snare_hit
        for b_sec in (0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75):
            idx = int(b_sec * sr)
            kit["hihat"][:, idx : idx + 2400] += hihat_hit
        drum_mix = sum(kit.values()) + 0.05 * np.sin(2 * np.pi * 220 * t)[None, :]
        kit_proj, kit_null_db = separate_mod.mimo_iterative_project(
            drum_mix, kit, passes=2, residual_stem="room_residual"
        )
        self.assertIn("room_residual", kit_proj)
        self.assertLess(kit_null_db, -90.0)

        hop = 512
        n_frames = int(np.ceil((sr * 2) / hop))
        probs = np.zeros((5, n_frames), dtype=np.float32)
        vels = np.zeros((5, n_frames), dtype=np.float32)
        for b_sec in (0.25, 1.25):
            fi = int(round(b_sec * sr / hop))
            probs[0, fi] = 0.92
            vels[0, fi] = 0.85
        for b_sec in (0.75, 1.75):
            fi = int(round(b_sec * sr / hop))
            probs[1, fi] = 0.88
            vels[1, fi] = 0.78
        for b_sec in (0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75):
            fi = int(round(b_sec * sr / hop))
            probs[3, fi] = 0.81
            vels[3, fi] = 0.65
        onsets = separate_mod.decode_neural_drum_onsets(
            probs, vels, sample_rate=sr, hop_length=hop, bpm=120.0
        )
        notes = {ev["midi_note"] for ev in onsets}
        self.assertTrue({36, 38, 42}.issubset(notes), f"Expected kick/snare/hihat MIDI notes, got {notes}")
        for ev in onsets:
            self.assertGreaterEqual(ev["velocity"], 1)
            self.assertLessEqual(ev["velocity"], 127)
            self.assertGreaterEqual(ev["beat_phase"], 0.0)
            self.assertLess(ev["beat_phase"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
