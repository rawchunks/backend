"""Fast nanovllm decode acceleration and 5Hz LM startup warmup."""
from __future__ import annotations

import types
from typing import Any

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def install_fast_nanovllm(llm_handler: Any) -> None:
    """Eliminate per-token nanovllm GPU->CPU debug/penalty syncs, tqdm overhead, and 217K lm_head waste."""
    if torch is None or not torch.cuda.is_available():
        return
    llm = getattr(llm_handler, "llm", None)
    runner = getattr(llm, "model_runner", None)
    if llm is None or runner is None or getattr(runner, "_fast_nanovllm_installed", False):
        return
    try:
        import torch.nn.functional as F
        from nanovllm.utils.context import get_context, reset_context
        from acestep.constrained_logits_processor import FSMState

        orig_generate_impl = llm._generate_impl

        def _quiet_generate_impl(self_e: Any, prompts: Any, sampling_params: Any, use_tqdm: bool = False, unconditional_prompts: Any = None):
            return orig_generate_impl(prompts, sampling_params, use_tqdm=False, unconditional_prompts=unconditional_prompts)

        llm._generate_impl = types.MethodType(_quiet_generate_impl, llm)

        def _fast_prepare_sample(self_r: Any, seqs: list[Any], is_cfg_batch: bool = False):
            target_seqs = seqs[: len(seqs) // 2] if is_cfg_batch else seqs
            num_seqs = len(target_seqs)
            top_ks_is_zero = True
            top_ps_is_one = True
            rep_is_one = True
            for i, seq in enumerate(target_seqs):
                self_r._cpu_temperatures[i] = seq.temperature
                self_r._cpu_cfg_scales[i] = seq.cfg_scale
                self_r._cpu_top_ks[i] = seq.top_k if seq.top_k is not None else 0
                if seq.top_k is not None and seq.top_k > 0:
                    top_ks_is_zero = False
                self_r._cpu_top_ps[i] = seq.top_p if seq.top_p is not None else 1.0
                if seq.top_p is not None and seq.top_p < 1.0:
                    top_ps_is_one = False
                self_r._cpu_repetition_penalties[i] = seq.repetition_penalty if seq.repetition_penalty is not None else 1.0
                if seq.repetition_penalty is not None and seq.repetition_penalty != 1.0:
                    rep_is_one = False
            temperatures = self_r._cpu_temperatures[:num_seqs].cuda(non_blocking=True)
            cfg_scales = self_r._cpu_cfg_scales[:num_seqs].cuda(non_blocking=True)
            top_ks = self_r._cpu_top_ks[:num_seqs].cuda(non_blocking=True) if not top_ks_is_zero else None
            top_ps = self_r._cpu_top_ps[:num_seqs].cuda(non_blocking=True) if not top_ps_is_one else None
            repetition_penalties = self_r._cpu_repetition_penalties[:num_seqs].cuda(non_blocking=True) if not rep_is_one else None
            return temperatures, cfg_scales, top_ks, top_ps, repetition_penalties

        @torch.inference_mode()
        def _run_model_hidden(self_r: Any, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool) -> torch.Tensor:
            if is_prefill or self_r.enforce_eager or input_ids.size(0) > 512:
                return self_r.model(input_ids, positions)
            bs = input_ids.size(0)
            context = get_context()
            max_num_blocks = self_r.graph_vars["block_tables"].size(1)
            if (
                context.block_tables.size(1) > max_num_blocks
                or context.block_tables.size(0) != bs
                or context.slot_mapping.size(0) != bs
                or context.context_lens.size(0) != bs
            ):
                return self_r.model(input_ids, positions)
            graph = self_r.graphs[next(x for x in self_r.graph_bs if x >= bs)]
            graph_vars = self_r.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs].fill_(-1)
            graph_vars["block_tables"][:bs, : context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return graph_vars["outputs"][:bs]

        @torch.inference_mode()
        def _fast_run_model(self_r: Any, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool) -> torch.Tensor:
            return self_r.model.compute_logits(_run_model_hidden(self_r, input_ids, positions, is_prefill))

        audio_start = None
        audio_count = 0
        audio_lm_weight = None
        eos_id = None
        eos_lm_weight = None
        proc_init = getattr(llm_handler, "constrained_processor", None)
        lm_head = getattr(runner.model, "lm_head", None)
        lm_weight = getattr(lm_head, "weight", None)
        if proc_init is not None and lm_weight is not None and getattr(lm_head, "tp_size", 1) == 1:
            raw_ids = sorted(getattr(proc_init, "audio_code_token_ids", ()) or ())
            if raw_ids and raw_ids == list(range(raw_ids[0], raw_ids[0] + len(raw_ids))):
                audio_start = raw_ids[0]
                audio_count = len(raw_ids)
                audio_lm_weight = lm_weight.narrow(0, audio_start, audio_count)
                eos_id = getattr(proc_init, "eos_token_id", None)
                if eos_id is not None and 0 <= eos_id < lm_weight.size(0):
                    eos_lm_weight = lm_weight.narrow(0, eos_id, 1)

        orig_run = runner.run

        @torch.inference_mode()
        def _fast_run(self_r: Any, seqs: list[Any], is_prefill: bool):
            if (
                not is_prefill
                and self_r.rank == 0
                and audio_lm_weight is not None
                and len(seqs) >= 2
                and len(seqs) % 2 == 0
                and seqs[0].cfg_scale > 1.0
                and seqs[0].paired_seq is not None
            ):
                num_cond = len(seqs) // 2
                cond_seqs = seqs[:num_cond]
                if all(
                    s.cfg_scale > 1.0
                    and s.paired_seq is not None
                    and not getattr(s, "is_unconditional", False)
                    and getattr(getattr(s, "logits_processor", None), "enabled", False)
                    and getattr(getattr(s, "logits_processor", None), "state", None) == FSMState.CODES_GENERATION
                    and (s.repetition_penalty is None or s.repetition_penalty == 1.0)
                    for s in cond_seqs
                ):
                    procs = [s.logits_processor for s in cond_seqs]
                    target_codes_list = [getattr(p, "target_codes", None) for p in procs]
                    codes_counts = [getattr(p, "codes_count", 0) for p in procs]
                    proc_eos_list = [getattr(p, "eos_token_id", eos_id) for p in procs]
                    done_flags = [
                        tc is not None and pe is not None and cc >= tc
                        for tc, pe, cc in zip(target_codes_list, proc_eos_list, codes_counts)
                    ]
                    if all(done_flags):
                        out_tokens = []
                        updated_procs: set[int] = set()
                        for s, pe in zip(cond_seqs, proc_eos_list):
                            if s.logits_processor_update_state is not None:
                                proc_id = id(s.logits_processor)
                                if proc_id not in updated_procs:
                                    s.logits_processor_update_state(pe)
                                    updated_procs.add(proc_id)
                            out_tokens.append(pe)
                        return out_tokens

                    input_ids, positions = self_r.prepare_decode(seqs)
                    hidden = _run_model_hidden(self_r, input_ids, positions, False)
                    reset_context()
                    logits_all = F.linear(hidden, audio_lm_weight)
                    any_include_eos = any(
                        tc is None and pe is not None and eos_lm_weight is not None
                        for tc, pe in zip(target_codes_list, proc_eos_list)
                    )
                    if any_include_eos:
                        logits_all = torch.cat((logits_all, F.linear(hidden, eos_lm_weight)), dim=-1)
                    cond_logits = logits_all[:num_cond]
                    uncond_logits = logits_all[num_cond:]
                    if num_cond == 1:
                        cfg_scale = float(cond_seqs[0].cfg_scale)
                        logits_cfg = uncond_logits + cfg_scale * (cond_logits - uncond_logits)
                    else:
                        cfg_scales = torch.tensor(
                            [float(s.cfg_scale) for s in cond_seqs],
                            device=cond_logits.device,
                            dtype=cond_logits.dtype,
                        ).unsqueeze(-1)
                        logits_cfg = uncond_logits + cfg_scales * (cond_logits - uncond_logits)
                    if any_include_eos:
                        for i, (tc, pe) in enumerate(zip(target_codes_list, proc_eos_list)):
                            if tc is not None or pe is None:
                                logits_cfg[i, audio_count] = float("-inf")
                    codes_temps = [getattr(p, "codes_temperature", None) for p in procs]
                    use_sampler = any(
                        (s.top_k is not None and s.top_k > 0)
                        or (s.top_p is not None and s.top_p < 1.0)
                        for s in cond_seqs
                    )
                    if use_sampler:
                        for i, ct in enumerate(codes_temps):
                            if ct is not None:
                                logits_cfg[i].div_(max(float(ct), 1e-6))
                        temperatures, _, top_ks, top_ps, _ = _fast_prepare_sample(self_r, seqs, is_cfg_batch=True)
                        picked_list = self_r.sampler(
                            logits_cfg, temperatures, top_ks=top_ks, top_ps=top_ps, repetition_penalties=None
                        ).tolist()
                    else:
                        logits_f = logits_cfg.float()
                        eff_temps = [
                            float(s.temperature) * (max(float(ct), 1e-6) if ct is not None else 1.0)
                            for s, ct in zip(cond_seqs, codes_temps)
                        ]
                        if any(t != 1.0 for t in eff_temps):
                            t_tensor = torch.tensor(
                                [max(t, 1e-6) for t in eff_temps],
                                device=logits_f.device,
                                dtype=logits_f.dtype,
                            ).unsqueeze(-1)
                            logits_f.div_(t_tensor)
                        probs = torch.softmax(logits_f, dim=-1)
                        picked_list = probs.div_(
                            torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
                        ).argmax(dim=-1).tolist()
                    out_tokens = []
                    updated_procs: set[int] = set()
                    for s, picked, done, tc, pe in zip(
                        cond_seqs, picked_list, done_flags, target_codes_list, proc_eos_list
                    ):
                        if done:
                            token_id = pe
                        elif any_include_eos and tc is None and picked == audio_count:
                            token_id = pe
                        else:
                            token_id = audio_start + int(picked)
                        if s.logits_processor_update_state is not None:
                            proc_id = id(s.logits_processor)
                            if proc_id not in updated_procs:
                                s.logits_processor_update_state(token_id)
                                updated_procs.add(proc_id)
                        out_tokens.append(token_id)
                    return out_tokens
            return orig_run(seqs, is_prefill)

        # Unwrap nanovllm Sampler (and any compiled helper methods) from @torch.compile:
        # PyTorch 2.10 TorchInductor SplitScan fails codegen for dynamic-batch cumsum over 217K vocab.
        sampler_unwrapped = False
        sampler_obj = getattr(runner, "sampler", None)
        if sampler_obj is not None:
            if hasattr(sampler_obj, "_orig_mod"):
                sampler_obj = sampler_obj._orig_mod
                runner.sampler = sampler_obj
                sampler_unwrapped = True
            for attr_name in ("forward", "_apply_top_p", "_apply_top_k", "_sample"):
                cls_fn = getattr(type(sampler_obj), attr_name, None)
                orig_fn = cls_fn
                while orig_fn is not None:
                    inner = getattr(orig_fn, "_torchdynamo_orig_callable", None) or getattr(orig_fn, "__wrapped__", None)
                    if inner is None or inner is orig_fn:
                        break
                    orig_fn = inner
                if orig_fn is not None and orig_fn is not cls_fn:
                    setattr(sampler_obj, attr_name, types.MethodType(orig_fn, sampler_obj))
                    sampler_unwrapped = True
                    continue
                inst_fn = getattr(sampler_obj, attr_name, None)
                orig_inst = inst_fn
                while orig_inst is not None:
                    inner = getattr(orig_inst, "_torchdynamo_orig_callable", None) or getattr(orig_inst, "__wrapped__", None)
                    if inner is None or inner is orig_inst:
                        break
                    orig_inst = inner
                if orig_inst is not None and orig_inst is not inst_fn:
                    setattr(sampler_obj, attr_name, orig_inst)
                    sampler_unwrapped = True

        runner.prepare_sample = types.MethodType(_fast_prepare_sample, runner)
        runner.run_model = types.MethodType(_fast_run_model, runner)
        runner.run = types.MethodType(_fast_run, runner)
        runner._fast_nanovllm_installed = True
        print(
            f"[API Server] Fast nanovllm decode installed "
            f"(zero-sync run_model/prepare_sample, tqdm=off, audio_lm_head={audio_count}@{audio_start}, sampler_eager={sampler_unwrapped})"
        )
    except Exception as exc:
        print(f"[API Server] Warning: Fast nanovllm acceleration skipped: {exc}")


def warmup_llm_pipeline(llm_handler: Any) -> None:
    """Warm up 5Hz LM Phase 1 (CoT) and Phase 2 (codes) for batch_size 1 and 2 with top_p=0.9."""
    if llm_handler is None or not getattr(llm_handler, "llm_initialized", False):
        return
    try:
        for bsz, seeds in ((1, [42]), (2, [42, 43])):
            llm_handler.generate_with_stop_condition(
                caption="Warmup ambient synth pad",
                lyrics="[Instrumental]",
                infer_type="llm_dit",
                temperature=0.85,
                top_p=0.9,
                cfg_scale=2.0,
                target_duration=1.0,
                use_cot_metas=True,
                use_cot_caption=False,
                use_cot_language=False,
                batch_size=bsz,
                seeds=seeds,
            )
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
        print("[API Server] 5Hz LM Phase 1 + Phase 2 pipeline warmed up (batch_size=1,2, top_p=0.9)")
    except Exception as exc:
        print(f"[API Server] Warning: 5Hz LM warmup skipped: {exc}")
