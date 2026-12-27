"""Fast nanovllm decode acceleration, Blackwell sm_120 FlashAttention-2 & FP8 E4M3 KV cache, and 5Hz LM warmup."""
from __future__ import annotations

from collections import deque
import contextvars
import copy
import os
import threading
import types
from typing import Any, Callable, Optional

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

FP8_E4M3_MAX = 448.0
DEFAULT_KV_CACHE_DTYPE = "fp8_e4m3"
DEFAULT_KV_MEMORY_UTILIZATION = 0.50
DEFAULT_CONTINUOUS_BATCH_MAX_SEQS = 32
DEFAULT_BATCH_COALESCE_WINDOW_SEC = 0.002
FAST_NUCLEUS_TOP_K = 2048
AUDIO_REPEAT_WINDOW = 32
AUDIO_FREQUENCY_PENALTY = 0.45
AUDIO_CONSECUTIVE_PENALTY = 0.65
AUDIO_COARSE_FSQ_STRIDE = 512
AUDIO_COARSE_WINDOW_FREE = 6
AUDIO_COARSE_FREQ_PENALTY = 0.35
AUDIO_COARSE_CONSEC_FREE = 3
AUDIO_COARSE_CONSEC_PENALTY = 0.70
AUDIO_FADEOUT_TAIL_CODES = 20
_SUPPORTED_ATTENTION_BACKENDS = ("flash_attn_2", "sdpa")
_FORBIDDEN_ATTENTION_BACKENDS = ("cutile", "cu_tile", "triton_cutile")


def resolve_kv_memory_utilization(explicit: Optional[float] = None) -> float:
    """Resolve target nanovllm gpu_memory_utilization (default 0.50 on 96 GB GPU -> ~10 GB KV cache)."""
    if explicit is not None:
        return max(0.10, min(0.85, float(explicit)))
    raw = (os.getenv("ACESTEP_LM_GPU_MEMORY_UTILIZATION") or "").strip()
    if raw:
        try:
            return max(0.10, min(0.85, float(raw)))
        except ValueError:
            pass
    return DEFAULT_KV_MEMORY_UTILIZATION


def configure_kv_memory_utilization(llm_handler: Any = None, *, target_utilization: Optional[float] = None) -> float:
    """Raise nanovllm adaptive gpu_memory_utilization floor (0.415 -> 0.50) before LLM initialization."""
    target = resolve_kv_memory_utilization(target_utilization)

    def _patch_fn(owner: Any, attr: str = "get_gpu_memory_utilization") -> None:
        orig = getattr(owner, attr, None)
        if not callable(orig) or getattr(orig, "_rawchunks_kv_util_patched", False):
            return

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            res = orig(*args, **kwargs)
            if isinstance(res, tuple):
                if not res:
                    return res
                return (max(float(res[0]), target), *res[1:])
            if isinstance(res, list):
                if not res:
                    return res
                return [max(float(res[0]), target), *res[1:]]
            return max(float(res), target)

        _wrapped._rawchunks_kv_util_patched = True  # type: ignore[attr-defined]
        setattr(owner, attr, _wrapped)

    try:
        import acestep.llm_inference as llm_inf

        _patch_fn(llm_inf)
    except ImportError:
        pass

    if llm_handler is not None:
        _patch_fn(llm_handler)
    return target


def _clone_constrained_processor(proc: Any) -> Any:
    """Create a thread-isolated copy of a constrained FSM logits processor keeping heavy refs shared."""
    clone = copy.copy(proc)
    state = getattr(clone, "__dict__", None)
    if isinstance(state, dict):
        for key, val in list(state.items()):
            if isinstance(val, list):
                state[key] = list(val)
            elif isinstance(val, dict):
                state[key] = dict(val)
            elif isinstance(val, set):
                state[key] = set(val)
            elif isinstance(val, bytearray):
                state[key] = bytearray(val)
    return clone


class _ThreadLocalProcessorProxy:
    """Per-thread proxy isolating mutable FSM state (`state`, `target_codes`, `codes_count`) across concurrent requests."""

    def __init__(self, base: Any) -> None:
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_tls", threading.local())

    def _current(self) -> Any:
        tls = object.__getattribute__(self, "_tls")
        inst = getattr(tls, "proc", None)
        if inst is None:
            inst = _clone_constrained_processor(object.__getattribute__(self, "_base"))
            tls.proc = inst
        return inst

    def __getattr__(self, name: str) -> Any:
        return getattr(self._current(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._current(), name, value)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._current()(*args, **kwargs)


def _unwrap_sampling_params_for_thread(sampling_params: Any, count: int) -> list[Any]:
    """Normalize sampling_params to a per-prompt list with concrete thread-isolated logits_processor instances."""
    sp_list = list(sampling_params) if isinstance(sampling_params, (list, tuple)) else [sampling_params] * count
    if len(sp_list) == 1 and count > 1:
        sp_list = [sp_list[0]] * count
    resolved_proxies: dict[int, Any] = {}
    out: list[Any] = []
    for sp in sp_list:
        lp = getattr(sp, "logits_processor", None)
        if isinstance(lp, _ThreadLocalProcessorProxy):
            pid = id(lp)
            current_inst = lp._current()
            base_inst = object.__getattribute__(lp, "_base")
            concrete = resolved_proxies.get(pid)
            if concrete is None:
                concrete = _clone_constrained_processor(current_inst)
                resolved_proxies[pid] = concrete
            sp_copy = copy.copy(sp)
            sp_copy.logits_processor = concrete
            upd = getattr(sp_copy, "logits_processor_update_state", None)
            upd_self = getattr(upd, "__self__", None) if callable(upd) else None
            if callable(upd) and (upd_self is lp or upd_self is current_inst or upd_self is base_inst):
                fn_name = getattr(upd, "__name__", "update_state")
                sp_copy.logits_processor_update_state = getattr(concrete, fn_name, concrete.update_state)
            out.append(sp_copy)
        else:
            out.append(sp)
    return out


class _BatchRequest:
    __slots__ = (
        "prompts",
        "sampling_params",
        "unconditional_prompts",
        "is_cfg",
        "cancel_check",
        "seq_ids",
        "all_seq_objs",
        "outputs",
        "result",
        "error",
        "done",
    )

    def __init__(
        self,
        prompts: list[Any],
        sampling_params: list[Any],
        unconditional_prompts: Optional[list[Any]],
        cancel_check: Callable[[], None],
    ) -> None:
        self.prompts = prompts
        self.sampling_params = sampling_params
        self.unconditional_prompts = unconditional_prompts
        self.is_cfg = unconditional_prompts is not None or any(
            float(getattr(sp, "cfg_scale", 1.0) or 1.0) > 1.0 for sp in sampling_params
        )
        self.cancel_check = cancel_check
        self.seq_ids: list[int] = []
        self.all_seq_objs: list[Any] = []
        self.outputs: dict[int, dict[str, Any]] = {}
        self.result: Optional[list[dict[str, Any]]] = None
        self.error: Optional[BaseException] = None
        self.done = threading.Event()

    @property
    def slot_cost(self) -> int:
        return len(self.prompts) * (2 if self.is_cfg else 1)


class ContinuousBatchScheduler:
    """Single-driver-thread continuous-batching scheduler for nanovllm LLMEngine.

    Concurrently arriving requests from multiple HTTP worker threads are queued and
    batched step-by-step on one dedicated GPU driver thread (preserving strict CFG
    cohort pairing, per-request FSM isolation, and per-request cancellation without
    disrupting healthy concurrent generations).
    """

    def __init__(
        self,
        llm: Any,
        *,
        reset_context_fn: Optional[Callable[[], None]] = None,
        cancel_check_fn: Optional[Callable[[], None]] = None,
        cancel_error_cls: type[BaseException] = RuntimeError,
        max_batch_seqs: int = DEFAULT_CONTINUOUS_BATCH_MAX_SEQS,
        coalesce_window_sec: float = DEFAULT_BATCH_COALESCE_WINDOW_SEC,
    ) -> None:
        self.llm = llm
        self._reset_context = reset_context_fn
        self._default_cancel_check = cancel_check_fn
        self._cancel_error_cls = cancel_error_cls
        cfg_max = getattr(getattr(llm, "scheduler", None), "max_num_seqs", None)
        cap = int(cfg_max) if isinstance(cfg_max, int) and cfg_max > 0 else max_batch_seqs
        self.max_batch_seqs = max(2, min(int(max_batch_seqs), cap))
        self.coalesce_window_sec = max(0.0, float(coalesce_window_sec))
        self._cond = threading.Condition(threading.Lock())
        self._pending: list[_BatchRequest] = []
        self._stop = False
        self._driver = threading.Thread(
            target=self._driver_loop,
            name="nanovllm-continuous-batch",
            daemon=True,
        )
        self._driver.start()

    def close(self, timeout: float = 5.0) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._driver.is_alive():
            self._driver.join(timeout=timeout)

    def _decode_tokens(self, token_ids: list[int]) -> str:
        tok = getattr(self.llm, "tokenizer", None)
        decode_fn = getattr(tok, "decode", None) if tok is not None else None
        if not callable(decode_fn):
            return ""
        try:
            return str(decode_fn(token_ids))
        except Exception:
            return ""

    def _add_one_prompt(
        self,
        prompt: Any,
        sp: Any,
        uncond_prompt: Any,
    ) -> tuple[int, list[Any]]:
        scheduler = getattr(self.llm, "scheduler", None)
        waiting = getattr(scheduler, "waiting", None)
        before_ids = {getattr(s, "seq_id", None) for s in waiting} if waiting is not None else set()

        if uncond_prompt is not None:
            ret = self.llm.add_request(prompt, sp, unconditional_prompt=uncond_prompt)
        else:
            ret = self.llm.add_request(prompt, sp)

        added_objs: list[Any] = []
        if waiting is not None:
            for seq in waiting:
                sid = getattr(seq, "seq_id", None)
                if sid is not None and sid not in before_ids:
                    added_objs.append(seq)

        if isinstance(ret, int):
            return ret, added_objs
        if hasattr(ret, "seq_id"):
            return int(ret.seq_id), added_objs
        for seq in added_objs:
            if not getattr(seq, "is_unconditional", False):
                return int(seq.seq_id), added_objs
        if added_objs:
            return int(added_objs[0].seq_id), added_objs
        raise RuntimeError("nanovllm add_request did not enqueue a sequence with seq_id")

    def _abort_request_sequences(self, req: _BatchRequest, remaining_active: int) -> None:
        scheduler = getattr(self.llm, "scheduler", None)
        abort_ids = {getattr(s, "seq_id", None) for s in req.all_seq_objs} | set(req.seq_ids)
        for seq in list(req.all_seq_objs):
            paired = getattr(seq, "paired_seq", None)
            if paired is not None and hasattr(paired, "seq_id"):
                abort_ids.add(paired.seq_id)
        abort_ids.discard(None)

        if scheduler is not None and abort_ids:
            block_manager = getattr(scheduler, "block_manager", None)
            for queue_name in ("waiting", "running"):
                q = getattr(scheduler, queue_name, None)
                if q is None:
                    continue
                kept = []
                removed = []
                for seq in list(q):
                    if getattr(seq, "seq_id", None) in abort_ids:
                        removed.append(seq)
                    else:
                        kept.append(seq)
                if removed:
                    if hasattr(q, "clear") and hasattr(q, "extend"):
                        q.clear()
                        q.extend(kept)
                    else:
                        setattr(scheduler, queue_name, type(q)(kept))
                    for seq in removed:
                        if block_manager is not None and getattr(seq, "block_table", None):
                            try:
                                block_manager.deallocate(seq)
                            except Exception:
                                pass

        if remaining_active <= 0:
            if callable(self._reset_context):
                try:
                    self._reset_context()
                except Exception:
                    pass
            if hasattr(self.llm, "reset"):
                try:
                    self.llm.reset()
                except Exception:
                    pass

    def _driver_loop(self) -> None:
        active_cohort: Optional[bool] = None
        last_cohort: Optional[bool] = None
        active_reqs: list[_BatchRequest] = []
        seq_to_req: dict[int, tuple[_BatchRequest, int]] = {}

        while True:
            admitted: list[_BatchRequest] = []
            with self._cond:
                while not active_reqs and not self._pending and not self._stop:
                    self._cond.wait(timeout=0.5)
                if self._stop and not active_reqs and not self._pending:
                    return
                if not active_reqs:
                    active_cohort = None
                if self._pending:
                    starting_fresh = not active_reqs
                    if starting_fresh and self.coalesce_window_sec > 0.0:
                        pending_slots = sum(r.slot_cost for r in self._pending)
                        if pending_slots < self.max_batch_seqs:
                            self._cond.wait(timeout=self.coalesce_window_sec)
                    if active_cohort is None:
                        if last_cohort is not None and any(r.is_cfg != last_cohort for r in self._pending):
                            active_cohort = not last_cohort
                        else:
                            active_cohort = self._pending[0].is_cfg
                    opposite_waiting = any(r.is_cfg != active_cohort for r in self._pending)
                    # Admit a full batch on fresh waves and continuously when homogeneous; once opposite-cohort
                    # requests wait, drain active_reqs cleanly so non-CFG calls never starve behind CFG load.
                    if starting_fresh or not opposite_waiting:
                        used_slots = sum(r.slot_cost for r in active_reqs)
                        idx = 0
                        while idx < len(self._pending):
                            cand = self._pending[idx]
                            if cand.is_cfg == active_cohort and (
                                (starting_fresh and not admitted)
                                or used_slots + cand.slot_cost <= self.max_batch_seqs
                            ):
                                admitted.append(self._pending.pop(idx))
                                used_slots += cand.slot_cost
                            else:
                                idx += 1
                    if admitted or active_reqs:
                        last_cohort = active_cohort

            # Enqueue admitted cohort requests into nanovllm
            for req in admitted:
                try:
                    req.cancel_check()
                    uncond_list = req.unconditional_prompts or [None] * len(req.prompts)
                    for p_idx, (prompt, sp, up) in enumerate(zip(req.prompts, req.sampling_params, uncond_list)):
                        sid, objs = self._add_one_prompt(prompt, sp, up)
                        req.seq_ids.append(sid)
                        req.all_seq_objs.extend(objs)
                        seq_to_req[sid] = (req, p_idx)
                    active_reqs.append(req)
                except BaseException as exc:
                    for sid in req.seq_ids:
                        seq_to_req.pop(sid, None)
                    self._abort_request_sequences(req, len(active_reqs))
                    req.error = exc
                    req.done.set()

            if not active_reqs:
                active_cohort = None
                continue

            # Cooperative cancellation check per active request before stepping
            for req in list(active_reqs):
                try:
                    req.cancel_check()
                except BaseException as exc:
                    active_reqs.remove(req)
                    for sid in req.seq_ids:
                        seq_to_req.pop(sid, None)
                    self._abort_request_sequences(req, len(active_reqs))
                    req.error = exc
                    req.done.set()

            if not active_reqs:
                active_cohort = None
                continue

            try:
                outputs, _ = self.llm.step()
            except BaseException as exc:
                if callable(self._reset_context):
                    try:
                        self._reset_context()
                    except Exception:
                        pass
                if hasattr(self.llm, "reset"):
                    try:
                        self.llm.reset()
                    except Exception:
                        pass
                for req in active_reqs:
                    req.error = exc
                    req.done.set()
                active_reqs.clear()
                seq_to_req.clear()
                active_cohort = None
                continue

            for seq_id, token_ids in outputs:
                entry = seq_to_req.pop(seq_id, None)
                if entry is None:
                    continue
                req, p_idx = entry
                tok_list = list(token_ids)
                req.outputs[p_idx] = {
                    "text": self._decode_tokens(tok_list),
                    "token_ids": tok_list,
                }
                if len(req.outputs) >= len(req.prompts):
                    req.result = [req.outputs[i] for i in range(len(req.prompts))]
                    if req in active_reqs:
                        active_reqs.remove(req)
                    req.done.set()

            if active_reqs and self.llm.is_finished():
                for req in list(active_reqs):
                    req.error = RuntimeError("nanovllm engine finished before all batched sequences completed")
                    for sid in req.seq_ids:
                        seq_to_req.pop(sid, None)
                    active_reqs.remove(req)
                    req.done.set()
                active_cohort = None

    def generate_impl(
        self,
        prompts: Any,
        sampling_params: Any,
        use_tqdm: bool = False,
        unconditional_prompts: Any = None,
    ) -> list[dict[str, Any]]:
        _ = use_tqdm
        prompt_list = list(prompts) if isinstance(prompts, (list, tuple)) else [prompts]
        if not prompt_list:
            return []
        uncond_list: Optional[list[Any]] = None
        if unconditional_prompts is not None:
            uncond_list = (
                list(unconditional_prompts)
                if isinstance(unconditional_prompts, (list, tuple))
                else [unconditional_prompts]
            )
            if len(uncond_list) != len(prompt_list):
                raise ValueError(
                    f"unconditional_prompts length ({len(uncond_list)}) != prompts length ({len(prompt_list)})"
                )
        sp_list = _unwrap_sampling_params_for_thread(sampling_params, len(prompt_list))

        caller_ctx = contextvars.copy_context()
        base_check = self._default_cancel_check

        def _check_caller_cancel() -> None:
            if callable(base_check):
                caller_ctx.run(base_check)

        _check_caller_cancel()
        req = _BatchRequest(prompt_list, sp_list, uncond_list, _check_caller_cancel)
        with self._cond:
            self._pending.append(req)
            self._cond.notify_all()

        req.done.wait()
        if req.error is not None:
            raise req.error
        return req.result or []

    async def generate_async(
        self,
        prompts: Any,
        sampling_params: Any,
        use_tqdm: bool = False,
        unconditional_prompts: Any = None,
    ) -> list[dict[str, Any]]:
        """Async entry point allowing coroutine callers to feed ContinuousBatchScheduler without blocking the event loop."""
        import asyncio

        return await asyncio.to_thread(
            self.generate_impl,
            prompts,
            sampling_params,
            use_tqdm=use_tqdm,
            unconditional_prompts=unconditional_prompts,
        )


def _sync_remaining_fsm_states(seqs: list[Any], out_tokens: Any) -> None:
    """Propagate FSM update_state to target_seqs[1:] after upstream model_runner.run updates only seqs[0]."""
    if not isinstance(out_tokens, (list, tuple)) or len(out_tokens) <= 1 or not seqs:
        return
    is_cfg_batch = (
        len(seqs) >= 2
        and len(seqs) % 2 == 0
        and float(getattr(seqs[0], "cfg_scale", 1.0) or 1.0) > 1.0
        and getattr(seqs[0], "paired_seq", None) is not None
    )
    target_seqs = seqs[: len(seqs) // 2] if is_cfg_batch else seqs
    if len(target_seqs) != len(out_tokens):
        return
    updated_procs: set[int] = set()
    first_lp = getattr(target_seqs[0], "logits_processor", None)
    first_upd = getattr(target_seqs[0], "logits_processor_update_state", None)
    if first_lp is not None:
        updated_procs.add(id(first_lp))
    elif callable(first_upd):
        updated_procs.add(id(first_upd))
    for s, tok in zip(target_seqs[1:], out_tokens[1:]):
        upd = getattr(s, "logits_processor_update_state", None)
        if callable(upd):
            lp = getattr(s, "logits_processor", None)
            proc_id = id(lp) if lp is not None else id(upd)
            if proc_id not in updated_procs:
                upd(tok)
                updated_procs.add(proc_id)


def apply_audio_repetition_penalty(
    logits: torch.Tensor,
    cond_seqs: list[Any],
    audio_count: int,
    target_codes_list: list[Optional[int]],
    codes_counts: list[int],
    *,
    window: int = AUDIO_REPEAT_WINDOW,
    freq_penalty: float = AUDIO_FREQUENCY_PENALTY,
    consec_penalty: float = AUDIO_CONSECUTIVE_PENALTY,
    coarse_stride: int = AUDIO_COARSE_FSQ_STRIDE,
    coarse_window_free: int = AUDIO_COARSE_WINDOW_FREE,
    coarse_freq_penalty: float = AUDIO_COARSE_FREQ_PENALTY,
    coarse_consec_free: int = AUDIO_COARSE_CONSEC_FREE,
    coarse_consec_penalty: float = AUDIO_COARSE_CONSEC_PENALTY,
    tail_codes: int = AUDIO_FADEOUT_TAIL_CODES,
) -> None:
    """Apply GPU-resident sliding-window frequency & consecutive-repeat damping on audio-code logits.

    Breaks exact single-token loops (A A A...), multi-token oscillations (A B A B...), and coarse
    FSQ-cell alias drones (fine variants sharing `code % 512` in ACE-Step's [8,8,8,5,5,5] codebook)
    without hardcoding codebook token IDs, while leaving musical phrasing (via dead zones),
    long-range chorus repetition, and natural end-of-track fadeouts untouched.
    """
    if audio_count <= 0 or not cond_seqs:
        return

    use_coarse = (
        coarse_stride > 1
        and audio_count % coarse_stride == 0
        and (coarse_freq_penalty > 0.0 or coarse_consec_penalty > 0.0)
    )

    rep_rows: list[int] = []
    rep_cols: list[int] = []
    rep_vals: list[float] = []
    pen_rows: list[int] = []
    pen_cols: list[int] = []
    pen_vals: list[float] = []
    coarse_rows: list[int] = []
    coarse_cells: list[int] = []
    coarse_vals: list[float] = []

    for i, (seq, tc, cc) in enumerate(zip(cond_seqs, target_codes_list, codes_counts)):
        explicit_rep = getattr(seq, "repetition_penalty", None)
        if explicit_rep is not None and float(explicit_rep) > 1.0:
            seen = getattr(seq, "_rawchunks_audio_seen", None)
            if seen:
                rp = float(explicit_rep)
                for col in seen:
                    if 0 <= col < audio_count:
                        rep_rows.append(i)
                        rep_cols.append(col)
                        rep_vals.append(rp)

        in_fadeout_tail = tc is not None and tail_codes > 0 and cc >= max(0, tc - tail_codes)
        if in_fadeout_tail or (
            freq_penalty <= 0.0
            and consec_penalty <= 0.0
            and not use_coarse
        ):
            continue

        hist = getattr(seq, "_rawchunks_audio_hist", None)
        if not hist:
            continue

        counts: dict[int, int] = {}
        cell_counts: dict[int, int] = {}
        for col in hist:
            if 0 <= col < audio_count:
                counts[col] = counts.get(col, 0) + 1
                if use_coarse:
                    cell = col % coarse_stride
                    cell_counts[cell] = cell_counts.get(cell, 0) + 1
        if not counts:
            continue

        last_col = hist[-1]
        consec_run = 0
        for col in reversed(hist):
            if col == last_col:
                consec_run += 1
            else:
                break

        for col, cnt in counts.items():
            pen = freq_penalty * cnt
            if col == last_col and consec_run >= 3 and consec_penalty > 0.0:
                pen += consec_penalty * (consec_run - 2)
            if pen > 0.0:
                pen_rows.append(i)
                pen_cols.append(col)
                pen_vals.append(pen)

        if use_coarse and cell_counts:
            last_cell = last_col % coarse_stride
            consec_cell = 0
            for col in reversed(hist):
                if 0 <= col < audio_count and (col % coarse_stride) == last_cell:
                    consec_cell += 1
                else:
                    break

            for cell, cnt in cell_counts.items():
                cpen = 0.0
                if coarse_freq_penalty > 0.0 and cnt > coarse_window_free:
                    cpen += coarse_freq_penalty * (cnt - coarse_window_free)
                if (
                    cell == last_cell
                    and coarse_consec_penalty > 0.0
                    and consec_cell > coarse_consec_free
                ):
                    cpen += coarse_consec_penalty * (consec_cell - coarse_consec_free)
                if cpen > 0.0:
                    coarse_rows.append(i)
                    coarse_cells.append(cell)
                    coarse_vals.append(cpen)

    if rep_rows:
        r_idx = torch.tensor(rep_rows, device=logits.device, dtype=torch.long)
        c_idx = torch.tensor(rep_cols, device=logits.device, dtype=torch.long)
        rp_t = torch.tensor(rep_vals, device=logits.device, dtype=logits.dtype)
        cur = logits[r_idx, c_idx]
        logits[r_idx, c_idx] = torch.where(cur > 0, cur / rp_t, cur * rp_t)

    if pen_rows:
        r_idx = torch.tensor(pen_rows, device=logits.device, dtype=torch.long)
        c_idx = torch.tensor(pen_cols, device=logits.device, dtype=torch.long)
        p_t = torch.tensor(pen_vals, device=logits.device, dtype=logits.dtype)
        logits[r_idx, c_idx] = logits[r_idx, c_idx] - p_t

    if coarse_rows:
        fine_count = audio_count // coarse_stride
        cell_delta = torch.zeros((logits.size(0), coarse_stride), device=logits.device, dtype=logits.dtype)
        cr_idx = torch.tensor(coarse_rows, device=logits.device, dtype=torch.long)
        cc_idx = torch.tensor(coarse_cells, device=logits.device, dtype=torch.long)
        cp_t = torch.tensor(coarse_vals, device=logits.device, dtype=logits.dtype)
        cell_delta[cr_idx, cc_idx] = cp_t
        logits[:, :audio_count].unflatten(1, (fine_count, coarse_stride)).sub_(cell_delta.unsqueeze(1))


def _record_audio_code_history(
    seq: Any,
    local_code: int,
    audio_count: int,
    *,
    window: int = AUDIO_REPEAT_WINDOW,
) -> None:
    if not (0 <= local_code < audio_count):
        return
    hist = getattr(seq, "_rawchunks_audio_hist", None)
    if hist is None:
        hist = deque(maxlen=max(1, int(window)))
        setattr(seq, "_rawchunks_audio_hist", hist)
    hist.append(local_code)
    explicit_rep = getattr(seq, "repetition_penalty", None)
    if explicit_rep is not None and float(explicit_rep) > 1.0:
        seen = getattr(seq, "_rawchunks_audio_seen", None)
        if seen is None:
            seen = set()
            setattr(seq, "_rawchunks_audio_seen", seen)
        seen.add(local_code)


def fast_nucleus_sample(
    logits: torch.Tensor,
    temperatures: Optional[torch.Tensor] = None,
    *,
    top_ks: Optional[torch.Tensor] = None,
    top_ps: Optional[torch.Tensor] = None,
    max_k: int = FAST_NUCLEUS_TOP_K,
) -> torch.Tensor:
    """GPU-resident exact top-k/top-p nucleus sampling with fast top-k probe and full-vocab fallback."""
    logits_f = logits.float()
    if temperatures is not None:
        t = temperatures.to(device=logits_f.device, dtype=logits_f.dtype).clamp_min(1e-6)
        if t.ndim == 1:
            t = t.unsqueeze(-1)
        logits_f = logits_f / t

    vocab = int(logits_f.shape[-1])
    if top_ks is None and top_ps is None:
        probs = torch.softmax(logits_f, dim=-1)
        return probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)

    tk_tensor: Optional[torch.Tensor] = None
    if top_ks is not None:
        tk_tensor = top_ks.to(device=logits_f.device, dtype=torch.long)
        if tk_tensor.ndim == 1:
            tk_tensor = tk_tensor.unsqueeze(-1)

    tp_tensor: Optional[torch.Tensor] = None
    if top_ps is not None:
        tp_tensor = top_ps.to(device=logits_f.device, dtype=logits_f.dtype)
        if tp_tensor.ndim == 1:
            tp_tensor = tp_tensor.unsqueeze(-1)

    k = min(vocab, max(1, int(max_k)))
    top_vals, top_idx = torch.topk(logits_f, k=k, dim=-1, largest=True, sorted=True)
    log_z = torch.logsumexp(logits_f, dim=-1, keepdim=True)
    top_probs = torch.where(
        torch.isfinite(top_vals),
        torch.exp(top_vals - log_z),
        torch.zeros_like(top_vals),
    )

    if tp_tensor is not None and k < vocab:
        # Never truncate nucleus mass on flat-entropy steps where top-k hasn't reached top_p.
        needs_wider = (tp_tensor < 1.0) & (top_probs.sum(dim=-1, keepdim=True) < tp_tensor)
        if tk_tensor is not None:
            needs_wider = needs_wider & ((tk_tensor <= 0) | (tk_tensor > k))
        if bool(needs_wider.any()):
            k = vocab
            top_vals, top_idx = torch.sort(logits_f, dim=-1, descending=True)
            top_probs = torch.where(
                torch.isfinite(top_vals),
                torch.exp(top_vals - log_z),
                torch.zeros_like(top_vals),
            )

    ranks = torch.arange(k, device=logits_f.device, dtype=torch.long).unsqueeze(0)
    keep = torch.ones_like(top_probs, dtype=torch.bool)

    if tk_tensor is not None:
        tk_eff = torch.where(tk_tensor > 0, tk_tensor, torch.full_like(tk_tensor, k))
        keep = keep & (ranks < tk_eff)

    if tp_tensor is not None:
        cum_before = torch.cumsum(top_probs, dim=-1) - top_probs
        keep = keep & ((tp_tensor >= 1.0) | (cum_before < tp_tensor))

    keep[:, 0] = True
    masked_probs = torch.where(keep, top_probs, torch.zeros_like(top_probs))
    gumbel_scores = masked_probs / torch.empty_like(masked_probs).exponential_(1).clamp_min_(1e-10)
    picked_rank = gumbel_scores.argmax(dim=-1, keepdim=True)
    return top_idx.gather(-1, picked_rank).squeeze(-1)


def resolve_attention_backend(explicit: Optional[str] = None) -> str:
    """Resolve and validate the Blackwell sm_120 attention backend (strictly forbids CuTile)."""
    raw = (explicit if explicit is not None else os.getenv("ACESTEP_ATTENTION_BACKEND", "flash_attn_2")).strip().lower()
    if not raw:
        raw = "flash_attn_2"
    if raw in _FORBIDDEN_ATTENTION_BACKENDS:
        raise ValueError(
            f"Unsupported attention backend '{raw}': Blackwell sm_120 (128 KB unified SMEM, 99 KB max dynamic) "
            "requires flash_attn_2 or sdpa and cannot run CuTile."
        )
    if raw not in _SUPPORTED_ATTENTION_BACKENDS:
        raise ValueError(
            f"Unsupported ACESTEP_ATTENTION_BACKEND '{raw}'; expected one of {_SUPPORTED_ATTENTION_BACKENDS}"
        )
    return raw


def resolve_kv_cache_dtype(explicit: Optional[str] = None) -> Any:
    """Resolve KV-cache storage dtype from ACESTEP_LM_KV_DTYPE (default fp8_e4m3 for CUDA-graph FlashInfer decode)."""
    if torch is None:
        return None
    raw = (
        explicit if explicit is not None else os.getenv("ACESTEP_LM_KV_DTYPE", DEFAULT_KV_CACHE_DTYPE)
    ).strip().lower()
    if not raw or raw in ("fp8", "fp8_e4m3", "float8_e4m3fn"):
        fp8_dtype = getattr(torch, "float8_e4m3fn", None)
        if fp8_dtype is None:
            raise RuntimeError("ACESTEP_LM_KV_DTYPE=fp8_e4m3 requested but torch.float8_e4m3fn is unavailable")
        return fp8_dtype
    if raw in ("bf16", "bfloat16"):
        return torch.bfloat16
    if raw in ("fp16", "float16"):
        return torch.float16
    raise ValueError(f"Unsupported ACESTEP_LM_KV_DTYPE '{raw}'; expected fp8_e4m3, bf16, or fp16")


_STORE_FP8_KVCACHE_KERNEL: Any = None


def _get_store_fp8_kvcache_kernel() -> Any:
    """Lazily compile the CUDA-graph-safe Triton FP8 E4M3FN paged KV store kernel."""
    global _STORE_FP8_KVCACHE_KERNEL
    if _STORE_FP8_KVCACHE_KERNEL is not None:
        return _STORE_FP8_KVCACHE_KERNEL
    try:
        import triton
        import triton.language as tl
    except ImportError:
        return None

    @triton.jit
    def _store_fp8_kvcache_kernel(
        k_ptr,
        v_ptr,
        k_cache_ptr,
        v_cache_ptr,
        k_scale_ptr,
        v_scale_ptr,
        slot_mapping_ptr,
        stride_k_tok,
        stride_k_head,
        stride_v_tok,
        stride_v_head,
        stride_c_slot,
        stride_c_head,
        stride_s_slot,
        stride_s_head,
        head_dim: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tok_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        slot = tl.load(slot_mapping_ptr + tok_idx)
        if slot < 0:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < head_dim
        k_row = tl.load(k_ptr + tok_idx * stride_k_tok + head_idx * stride_k_head + offs, mask=mask, other=0.0).to(tl.float32)
        v_row = tl.load(v_ptr + tok_idx * stride_v_tok + head_idx * stride_v_head + offs, mask=mask, other=0.0).to(tl.float32)
        k_scale = tl.maximum(tl.max(tl.abs(k_row), axis=0), 1e-6) / 448.0
        v_scale = tl.maximum(tl.max(tl.abs(v_row), axis=0), 1e-6) / 448.0
        k_q = tl.clamp(k_row / k_scale, -448.0, 448.0).to(tl.float8e4nv)
        v_q = tl.clamp(v_row / v_scale, -448.0, 448.0).to(tl.float8e4nv)
        c_base = slot * stride_c_slot + head_idx * stride_c_head + offs
        tl.store(k_cache_ptr + c_base, k_q, mask=mask)
        tl.store(v_cache_ptr + c_base, v_q, mask=mask)
        s_off = slot * stride_s_slot + head_idx * stride_s_head
        tl.store(k_scale_ptr + s_off, k_scale)
        tl.store(v_scale_ptr + s_off, v_scale)

    _STORE_FP8_KVCACHE_KERNEL = _store_fp8_kvcache_kernel
    return _STORE_FP8_KVCACHE_KERNEL


class KvQuantizer:
    """Per-token per-head dynamic FP8 E4M3FN KV-cache quantizer/dequantizer for Blackwell sm_120."""

    def __init__(self, max_val: float = FP8_E4M3_MAX) -> None:
        self.max_val = float(max_val)

    def quantize(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize [..., head_dim] float tensor -> (fp8_e4m3fn [..., head_dim], fp32 scale [...])."""
        x_f32 = tensor.float()
        scale = (x_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / self.max_val).to(torch.float32)
        q = (x_f32 / scale).clamp(-self.max_val, self.max_val).to(torch.float8_e4m3fn)
        return q, scale.squeeze(-1)

    def dequantize(
        self,
        quantized: torch.Tensor,
        scale: torch.Tensor,
        *,
        dtype: Any = None,
    ) -> torch.Tensor:
        """Dequantize fp8_e4m3fn [..., head_dim] with fp32 scale [...] back to compute dtype."""
        out = quantized.float() * scale.unsqueeze(-1)
        return out.to(dtype=dtype) if dtype is not None else out

    def store_paged(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Quantize incoming K/V [N, H_kv, D] to FP8 E4M3 and scatter into paged KV cache slots (CUDA-graph safe)."""
        num_tokens, num_kv_heads, head_dim = int(key.shape[0]), int(key.shape[1]), int(key.shape[2])
        if num_tokens <= 0:
            return
        k_flat = k_cache.reshape(-1, num_kv_heads, head_dim)
        v_flat = v_cache.reshape(-1, num_kv_heads, head_dim)
        ks_flat = k_scale.reshape(-1, num_kv_heads)
        vs_flat = v_scale.reshape(-1, num_kv_heads)

        if key.is_cuda:
            kernel = _get_store_fp8_kvcache_kernel()
            if kernel is not None:
                import triton

                k_c = key.contiguous()
                v_c = value.contiguous()
                slots = slot_mapping.contiguous()
                block_d = triton.next_power_of_2(head_dim)
                kernel[(num_tokens, num_kv_heads)](
                    k_c,
                    v_c,
                    k_flat,
                    v_flat,
                    ks_flat,
                    vs_flat,
                    slots,
                    k_c.stride(0),
                    k_c.stride(1),
                    v_c.stride(0),
                    v_c.stride(1),
                    k_flat.stride(0),
                    k_flat.stride(1),
                    ks_flat.stride(0),
                    ks_flat.stride(1),
                    head_dim=head_dim,
                    BLOCK_D=block_d,
                )
                return

        # Static-shape CPU path (unit tests on non-CUDA hosts).
        valid = slot_mapping >= 0
        valid_slots = slot_mapping.clamp_min(0).long()
        k_q, k_s = self.quantize(key)
        v_q, v_s = self.quantize(value)
        mask_kv = valid[:, None, None]
        mask_s = valid[:, None]
        k_flat[valid_slots] = torch.where(mask_kv, k_q, k_flat[valid_slots])
        v_flat[valid_slots] = torch.where(mask_kv, v_q, v_flat[valid_slots])
        ks_flat[valid_slots] = torch.where(mask_s, k_s, ks_flat[valid_slots])
        vs_flat[valid_slots] = torch.where(mask_s, v_s, vs_flat[valid_slots])

    def gather_dequantized(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        block_indices: torch.Tensor,
        seq_len: int,
        *,
        dtype: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather paged FP8 blocks for one sequence and dequantize to [seq_len, H_kv, D]."""
        num_kv_heads, head_dim = int(k_cache.shape[2]), int(k_cache.shape[3])
        idx = block_indices.long()
        kq = k_cache[idx].reshape(-1, num_kv_heads, head_dim)[:seq_len]
        vq = v_cache[idx].reshape(-1, num_kv_heads, head_dim)[:seq_len]
        ks = k_scale[idx].reshape(-1, num_kv_heads)[:seq_len]
        vs = v_scale[idx].reshape(-1, num_kv_heads)[:seq_len]
        return (
            self.dequantize(kq, ks, dtype=dtype),
            self.dequantize(vq, vs, dtype=dtype),
        )


_QUANTIZE_PAD16_FP8_KERNEL: Any = None


def _get_quantize_pad16_fp8_kernel() -> Any:
    """Lazily compile fused single-CTA Triton BF16/FP16 -> FP8 E4M3FN + 16-row pad kernel for CUDA-graph decode."""
    global _QUANTIZE_PAD16_FP8_KERNEL
    if _QUANTIZE_PAD16_FP8_KERNEL is not None:
        return _QUANTIZE_PAD16_FP8_KERNEL
    try:
        import triton
        import triton.language as tl
    except ImportError:
        return None

    @triton.jit
    def _quantize_pad16_fp8_kernel(
        x_ptr,
        xq_ptr,
        scale_ptr,
        m_orig,
        K,
        stride_xm,
        stride_xk,
        stride_qm,
        stride_qk,
        BLOCK_K: tl.constexpr,
    ):
        rows = tl.arange(0, 16)
        row_valid = rows < m_orig
        row_all = rows < 16
        absmax = tl.full([], 0.0, tl.float32)
        for k0 in range(0, K, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            mask = row_valid[:, None] & (cols[None, :] < K)
            vals = tl.load(
                x_ptr + rows[:, None] * stride_xm + cols[None, :] * stride_xk,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            absmax = tl.maximum(absmax, tl.max(tl.abs(vals)))
        absmax = tl.maximum(absmax, 1e-6)
        scale = absmax / 448.0
        inv_scale = 448.0 / absmax
        tl.store(scale_ptr, scale)
        for k0 in range(0, K, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            in_k = cols[None, :] < K
            mask_in = row_valid[:, None] & in_k
            mask_out = row_all[:, None] & in_k
            vals = tl.load(
                x_ptr + rows[:, None] * stride_xm + cols[None, :] * stride_xk,
                mask=mask_in,
                other=0.0,
            ).to(tl.float32)
            q = tl.clamp(vals * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(
                xq_ptr + rows[:, None] * stride_qm + cols[None, :] * stride_qk,
                q,
                mask=mask_out,
            )

    _QUANTIZE_PAD16_FP8_KERNEL = _quantize_pad16_fp8_kernel
    return _QUANTIZE_PAD16_FP8_KERNEL


def _fp8_w8a8_forward(self_m: Any, x: torch.Tensor) -> torch.Tensor:
    """Blackwell sm_120 CUDA-graph-safe FP8 E4M3FN W8A8 linear projection (fused Triton quant+pad16 on decode)."""
    orig_shape = x.shape
    k_dim = int(orig_shape[-1])
    x2d = x.reshape(-1, k_dim)
    m_orig = int(x2d.shape[0])
    out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    scale_b = self_m._fp8_weight_scale

    if x.is_cuda:
        if 0 < m_orig <= 16:
            q_kernel = _get_quantize_pad16_fp8_kernel()
            if q_kernel is not None:
                x_c = x2d.contiguous()
                x_q = torch.empty((16, k_dim), device=x.device, dtype=torch.float8_e4m3fn)
                scale_a = torch.empty((1,), device=x.device, dtype=torch.float32)
                q_kernel[(1,)](
                    x_c,
                    x_q,
                    scale_a,
                    m_orig,
                    k_dim,
                    x_c.stride(0),
                    x_c.stride(1),
                    x_q.stride(0),
                    x_q.stride(1),
                    BLOCK_K=256,
                )
                out = torch._scaled_mm(
                    x_q,
                    self_m.weight.t(),
                    scale_a=scale_a,
                    scale_b=scale_b,
                    out_dtype=out_dtype,
                    use_fast_accum=True,
                )
                if m_orig < 16:
                    out = out[:m_orig]
                bias = getattr(self_m, "bias", None)
                if bias is not None:
                    out = out + bias
                return out.reshape(*orig_shape[:-1], int(out.shape[-1]))

        x_f32 = x2d.float()
        x_absmax = x_f32.abs().amax().clamp_min(1e-6)
        scale_a = (x_absmax / FP8_E4M3_MAX).to(dtype=torch.float32).reshape(1)
        x_q = (x_f32 * (FP8_E4M3_MAX / x_absmax)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        pad_m = (16 - (m_orig % 16)) % 16
        if pad_m:
            x_q = F.pad(x_q, (0, 0, 0, pad_m))
        out = torch._scaled_mm(
            x_q.contiguous(),
            self_m.weight.t(),
            scale_a=scale_a,
            scale_b=scale_b,
            out_dtype=out_dtype,
            use_fast_accum=True,
        )
        if pad_m:
            out = out[:m_orig]
    else:
        # CPU host execution for unit tests (torch._scaled_mm is CUDA-only).
        x_f32 = x2d.float()
        x_absmax = x_f32.abs().amax().clamp_min(1e-6)
        scale_a = (x_absmax / FP8_E4M3_MAX).to(dtype=torch.float32).reshape(1)
        x_q = (x_f32 * (FP8_E4M3_MAX / x_absmax)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        w_deq = self_m.weight.float() * scale_b
        out = F.linear(x_q.float() * scale_a, w_deq).to(dtype=x.dtype)

    bias = getattr(self_m, "bias", None)
    if bias is not None:
        out = out + bias
    return out.reshape(*orig_shape[:-1], int(out.shape[-1]))


def install_fp8_w8a8_lm_weights(
    runner: Any,
    *,
    enabled: Optional[bool] = None,
) -> dict[str, Any]:
    """Quantize 5Hz LM transformer block linear weights to FP8 E4M3FN W8A8 for Blackwell sm_120.

    Keeps ``embed_tokens`` and ``lm_head`` in native BF16 for exact audio-code logit fidelity while
    halving HBM weight bandwidth and VRAM footprint across all transformer QKV/O/MLP projections.
    """
    if torch is None or getattr(torch, "float8_e4m3fn", None) is None:
        return {"enabled": False, "quantized_modules": 0, "bytes_reclaimed": 0}
    model = getattr(runner, "model", None)
    if model is None:
        return {"enabled": False, "quantized_modules": 0, "bytes_reclaimed": 0}

    if enabled is None:
        if not torch.cuda.is_available():
            return {"enabled": False, "quantized_modules": 0, "bytes_reclaimed": 0}
        major, minor = torch.cuda.get_device_capability(0)
        enabled = (major, minor) >= (8, 9)
    if not enabled:
        return {"enabled": False, "quantized_modules": 0, "bytes_reclaimed": 0}

    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return {"enabled": False, "quantized_modules": 0, "bytes_reclaimed": 0}

    quantized = 0
    bytes_reclaimed = 0
    with torch.no_grad():
        for layer in layers:
            for name, mod in layer.named_modules():
                if mod is layer or getattr(mod, "_rawchunks_fp8_w8a8", False):
                    continue
                if "norm" in name.lower() or "embed" in name.lower():
                    continue
                if isinstance(mod, torch.nn.Embedding):
                    continue
                weight = getattr(mod, "weight", None)
                if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
                    continue
                if weight.dtype == torch.float8_e4m3fn:
                    continue
                if not weight.is_floating_point():
                    continue
                if int(getattr(mod, "tp_size", 1)) != 1:
                    continue
                out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
                if out_f % 16 != 0 or in_f % 16 != 0:
                    continue

                orig_bytes = weight.numel() * weight.element_size()
                dev = weight.device
                w_f32 = weight.detach().float()
                w_absmax = w_f32.abs().amax().clamp_min(1e-6)
                scale_b = (w_absmax / FP8_E4M3_MAX).to(device=dev, dtype=torch.float32).reshape(1)
                w_fp8 = (
                    (w_f32 * (FP8_E4M3_MAX / w_absmax))
                    .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
                    .to(torch.float8_e4m3fn)
                    .contiguous()
                )
                del w_f32
                mod.weight = torch.nn.Parameter(w_fp8, requires_grad=False)
                if hasattr(mod, "register_buffer"):
                    mod.register_buffer("_fp8_weight_scale", scale_b, persistent=False)
                else:
                    mod._fp8_weight_scale = scale_b
                mod.forward = types.MethodType(_fp8_w8a8_forward, mod)
                mod._rawchunks_fp8_w8a8 = True
                quantized += 1
                bytes_reclaimed += max(0, orig_bytes - (w_fp8.numel() * w_fp8.element_size()))

    if quantized > 0 and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "enabled": quantized > 0,
        "quantized_modules": quantized,
        "bytes_reclaimed": bytes_reclaimed,
    }


def _build_flashinfer_decode_metadata(
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    bs: int,
    padded_bs: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build host int32 (indptr, indices, last_page_len) for FlashInfer paged decode with ONE bulk H2D/D2H."""
    ctx_list = context_lens[:bs].to("cpu", non_blocking=False).tolist()
    bt_rows = block_tables[:bs].to("cpu", non_blocking=False).tolist()
    indptr = [0]
    indices: list[int] = []
    last_page_len: list[int] = []
    for i in range(bs):
        ctx_len = max(1, int(ctx_list[i]))
        n_pages = (ctx_len + block_size - 1) // block_size
        row = bt_rows[i]
        for p in range(n_pages):
            blk = int(row[p]) if p < len(row) else 0
            indices.append(blk if blk >= 0 else 0)
        indptr.append(len(indices))
        last_page_len.append(((ctx_len - 1) % block_size) + 1)
    for _ in range(bs, padded_bs):
        indices.append(0)
        indptr.append(len(indices))
        last_page_len.append(1)
    return (
        torch.tensor(indptr, dtype=torch.int32),
        torch.tensor(indices, dtype=torch.int32),
        torch.tensor(last_page_len, dtype=torch.int32),
    )


def _build_flashinfer_prefill_metadata(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    block_tables: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build host int32 (qo_indptr, kv_indptr, kv_indices, kv_last_page_len) for paged prefill."""
    qo_list = [int(v) for v in cu_seqlens_q.to("cpu", non_blocking=False).tolist()]
    k_list = [int(v) for v in cu_seqlens_k.to("cpu", non_blocking=False).tolist()]
    bt_rows = block_tables.to("cpu", non_blocking=False).tolist()
    num_seqs = max(0, len(qo_list) - 1)
    kv_indptr = [0]
    kv_indices: list[int] = []
    kv_last_page_len: list[int] = []
    for i in range(num_seqs):
        k_len = max(1, k_list[i + 1] - k_list[i])
        n_pages = (k_len + block_size - 1) // block_size
        row = bt_rows[i]
        for p in range(n_pages):
            blk = int(row[p]) if p < len(row) else 0
            kv_indices.append(blk if blk >= 0 else 0)
        kv_indptr.append(len(kv_indices))
        kv_last_page_len.append(((k_len - 1) % block_size) + 1)
    return (
        torch.tensor(qo_list, dtype=torch.int32),
        torch.tensor(kv_indptr, dtype=torch.int32),
        torch.tensor(kv_indices, dtype=torch.int32),
        torch.tensor(kv_last_page_len, dtype=torch.int32),
    )


class _FlashInferFp8PagedManager:
    """CUDA-graph-safe FlashInfer v0.7.8 FA2 FP8 E4M3FN paged KV decode & prefill manager.

    Strictly pins ``backend="fa2"`` (NEVER CuTile) with ``use_token_head_sf=True`` so FlashInfer
    dequantizes our per-(token, head) FP32 scales in-kernel inside captured CUDA graphs.
    """

    def __init__(
        self,
        *,
        device: Any,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int,
        scale: float,
        graph_bs: list[int],
        max_num_blocks_per_seq: int,
        workspace_bytes: int = 128 * 1024 * 1024,
    ) -> None:
        import flashinfer

        self.device = device
        self.num_qo_heads = int(num_qo_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.block_size = int(block_size)
        self.scale = float(scale)
        self.max_num_blocks_per_seq = max(1, int(max_num_blocks_per_seq))
        self.workspace = torch.zeros(workspace_bytes, dtype=torch.uint8, device=device)

        self.graph_wrappers: dict[int, Any] = {}
        for g_bs in graph_bs:
            bs_i = int(g_bs)
            indptr_buf = torch.zeros(bs_i + 1, dtype=torch.int32, device=device)
            indices_buf = torch.zeros(bs_i * self.max_num_blocks_per_seq, dtype=torch.int32, device=device)
            last_len_buf = torch.ones(bs_i, dtype=torch.int32, device=device)
            self.graph_wrappers[bs_i] = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self.workspace,
                kv_layout="NHD",
                use_cuda_graph=True,
                use_tensor_cores=True,
                paged_kv_indptr_buffer=indptr_buf,
                paged_kv_indices_buffer=indices_buf,
                paged_kv_last_page_len_buffer=last_len_buf,
                backend="fa2",
            )

        self.eager_decode_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            self.workspace,
            kv_layout="NHD",
            use_cuda_graph=False,
            use_tensor_cores=True,
            backend="fa2",
        )
        self.prefill_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self.workspace,
            kv_layout="NHD",
            backend="fa2",
        )
        self.active_decode_wrapper: Any = self.eager_decode_wrapper
        self._last_prefill_context_id: int = -1

    def plan_decode(
        self,
        g_bs: Optional[int],
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        bs: int,
        *,
        q_dtype: Any,
    ) -> Any:
        padded_bs = int(g_bs) if (g_bs is not None and int(g_bs) in self.graph_wrappers) else int(bs)
        wrapper = self.graph_wrappers[padded_bs] if (g_bs is not None and padded_bs in self.graph_wrappers) else self.eager_decode_wrapper
        indptr, indices, last_page_len = _build_flashinfer_decode_metadata(
            block_tables, context_lens, int(bs), padded_bs, self.block_size
        )
        wrapper.plan(
            indptr,
            indices,
            last_page_len,
            num_qo_heads=self.num_qo_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            page_size=self.block_size,
            pos_encoding_mode="NONE",
            q_data_type=q_dtype,
            kv_data_type=torch.float8_e4m3fn,
            sm_scale=self.scale,
            use_token_head_sf=True,
        )
        self.active_decode_wrapper = wrapper
        return wrapper

    def ensure_prefill_planned(self, context: Any, *, q_dtype: Any) -> Any:
        ctx_key = id(context)
        if self._last_prefill_context_id != ctx_key:
            qo_indptr, kv_indptr, kv_indices, kv_last_page_len = _build_flashinfer_prefill_metadata(
                context.cu_seqlens_q,
                context.cu_seqlens_k,
                context.block_tables,
                self.block_size,
            )
            self.prefill_wrapper.plan(
                qo_indptr,
                kv_indptr,
                kv_indices,
                kv_last_page_len,
                num_qo_heads=self.num_qo_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim_qk=self.head_dim,
                page_size=self.block_size,
                causal=True,
                pos_encoding_mode="NONE",
                q_data_type=q_dtype,
                kv_data_type=torch.float8_e4m3fn,
                sm_scale=self.scale,
                use_token_head_sf=True,
            )
            self._last_prefill_context_id = ctx_key
        return self.prefill_wrapper

    def reset_step_cache(self) -> None:
        self._last_prefill_context_id = -1

    def run_decode(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
    ) -> torch.Tensor:
        squeeze_4d = q.ndim == 4
        q_3d = q.squeeze(1) if squeeze_4d else q
        out = self.active_decode_wrapper.run(
            q_3d,
            (k_cache, v_cache),
            kv_cache_sf=(k_scale, v_scale),
        )
        return out.unsqueeze(1) if squeeze_4d else out

    def run_prefill(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
    ) -> torch.Tensor:
        return self.prefill_wrapper.run(
            q,
            (k_cache, v_cache),
            kv_cache_sf=(k_scale, v_scale),
        )


def _recapture_fp8_cudagraphs(
    runner: Any,
    fi_mgr: _FlashInferFp8PagedManager,
    *,
    q_dtype: Any,
) -> int:
    """Re-capture nanovllm CUDA graphs with FP8 KV FlashInfer decode + FP8 W8A8 linear weights active."""
    if not torch.cuda.is_available() or getattr(runner, "enforce_eager", False):
        return 0
    graph_bs = list(getattr(runner, "graph_bs", None) or ())
    graph_vars = getattr(runner, "graph_vars", None)
    if not graph_bs or not isinstance(graph_vars, dict):
        return 0
    from nanovllm.utils.context import reset_context, set_context

    input_ids = graph_vars["input_ids"]
    positions = graph_vars["positions"]
    slot_mapping = graph_vars["slot_mapping"]
    context_lens = graph_vars["context_lens"]
    block_tables = graph_vars["block_tables"]
    outputs = graph_vars["outputs"]

    sorted_bs = list(reversed(sorted(int(x) for x in graph_bs)))
    new_graphs: dict[int, Any] = {}
    graph_pool = None
    try:
        # Pre-flight the largest batch size (loads prebuilt FlashInfer AOT .so + cuBLASLt FP8)
        # BEFORE clearing runner.graphs so any kernel load error never leaves runner.graphs empty.
        max_bs = sorted_bs[0]
        with torch.inference_mode():
            slot_mapping[:max_bs].fill_(-1)
            context_lens[:max_bs].fill_(1)
            block_tables[:max_bs].fill_(-1)
            block_tables[:max_bs, 0].zero_()
            fi_mgr.plan_decode(max_bs, block_tables[:max_bs], context_lens[:max_bs], max_bs, q_dtype=q_dtype)
            set_context(
                False,
                slot_mapping=slot_mapping[:max_bs],
                context_lens=context_lens[:max_bs],
                block_tables=block_tables[:max_bs],
            )
            outputs[:max_bs] = runner.model(input_ids[:max_bs], positions[:max_bs])
            reset_context()
            torch.cuda.synchronize()

        runner.graphs = {}
        torch.cuda.empty_cache()

        with torch.inference_mode():
            for bs in sorted_bs:
                slot_mapping[:bs].fill_(-1)
                context_lens[:bs].fill_(1)
                block_tables[:bs].fill_(-1)
                block_tables[:bs, 0].zero_()
                fi_mgr.plan_decode(bs, block_tables[:bs], context_lens[:bs], bs, q_dtype=q_dtype)
                set_context(
                    False,
                    slot_mapping=slot_mapping[:bs],
                    context_lens=context_lens[:bs],
                    block_tables=block_tables[:bs],
                )
                # Warmup ensures cuBLASLt FP8 & FlashInfer plan buffers are settled before capture.
                outputs[:bs] = runner.model(input_ids[:bs], positions[:bs])
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=graph_pool):
                    outputs[:bs] = runner.model(input_ids[:bs], positions[:bs])
                if graph_pool is None:
                    graph_pool = graph.pool()
                new_graphs[bs] = graph
                reset_context()
                torch.cuda.synchronize()

        runner.graphs = new_graphs
        runner.graph_pool = graph_pool
        runner.enforce_eager = False
        return len(new_graphs)
    except Exception:
        reset_context()
        raise


def _run_sdpa_attention(
    qi: torch.Tensor,
    ki: torch.Tensor,
    vi: torch.Tensor,
    *,
    scale: float,
    is_causal: bool,
    enable_gqa: bool,
    prefer_flash: bool,
) -> torch.Tensor:
    """Execute PyTorch SDPA, preferring FlashAttention-2 SDP kernel on CUDA Blackwell sm_120."""
    if prefer_flash and qi.is_cuda and hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            return F.scaled_dot_product_attention(
                qi, ki, vi, scale=scale, is_causal=is_causal, enable_gqa=enable_gqa
            )
    return F.scaled_dot_product_attention(
        qi, ki, vi, scale=scale, is_causal=is_causal, enable_gqa=enable_gqa
    )


def install_attention_and_kv_cache(
    runner: Any,
    *,
    attention_backend: Optional[str] = None,
    kv_dtype: Optional[str] = None,
    get_context_fn: Any = None,
    enable_fp8_weights: Optional[bool] = None,
) -> dict[str, Any]:
    """Wire Blackwell sm_120 FlashInfer FA2 FP8 E4M3 paged KV cache, FP8 W8A8 weights, and CUDA graphs into nanovllm.

    Replaces the eager per-sequence Python ``.item()`` FP8 decode loop with CUDA-graph-safe
    FlashInfer v0.7.8 ``BatchDecodeWithPagedKVCacheWrapper`` (``backend="fa2"``, ``use_token_head_sf=True``)
    and re-captures CUDA graphs so Blackwell decode stays 100% graph-accelerated.
    """
    if torch is None:
        return {"backend": "none", "kv_dtype": "none", "layers": 0, "fp8_w8a8": False, "cudagraphs": 0}
    backend = resolve_attention_backend(attention_backend)
    target_dtype = resolve_kv_cache_dtype(kv_dtype)
    if get_context_fn is None:
        from nanovllm.utils.context import get_context as get_context_fn

    attn_modules = [
        m
        for m in runner.model.modules()
        if hasattr(m, "k_cache") and hasattr(m, "v_cache") and callable(getattr(m, "forward", None))
    ]
    if not attn_modules:
        return {"backend": backend, "kv_dtype": str(target_dtype), "layers": 0, "fp8_w8a8": False, "cudagraphs": 0}

    flash_varlen_fn = None
    if backend == "flash_attn_2":
        try:
            from flash_attn import flash_attn_varlen_func

            flash_varlen_fn = flash_attn_varlen_func
        except ImportError:
            flash_varlen_fn = None

    use_fp8 = target_dtype == getattr(torch, "float8_e4m3fn", None)
    if use_fp8:
        quantizer = KvQuantizer()
        first_mod = attn_modules[0]
        first_k = first_mod.k_cache
        first_param = next(iter(runner.model.parameters()), None)
        q_dtype = first_param.dtype if (first_param is not None and first_param.is_floating_point()) else torch.bfloat16
        w8a8_info = install_fp8_w8a8_lm_weights(runner, enabled=enable_fp8_weights)

        fi_mgr: Optional[_FlashInferFp8PagedManager] = None
        if isinstance(first_k, torch.Tensor) and first_k.numel() > 0:
            num_layers = len(attn_modules)
            num_blocks, block_size, num_kv_heads, head_dim = (
                int(first_k.shape[0]),
                int(first_k.shape[1]),
                int(first_k.shape[2]),
                int(first_k.shape[3]),
            )
            cache_dev = first_k.device
            # Reallocate paged KV cache in 1-byte FP8 E4M3FN (50% reduction vs BF16) + compact FP32 head scales.
            fp8_kv_cache = torch.zeros(
                (2, num_layers, num_blocks, block_size, num_kv_heads, head_dim),
                dtype=torch.float8_e4m3fn,
                device=cache_dev,
            )
            fp8_kv_scales = torch.ones(
                (2, num_layers, num_blocks, block_size, num_kv_heads),
                dtype=torch.float32,
                device=cache_dev,
            )
            if hasattr(runner, "kv_cache"):
                runner.kv_cache = fp8_kv_cache
            runner.kv_scales = fp8_kv_scales
            for layer_idx, mod in enumerate(attn_modules):
                mod.k_cache = fp8_kv_cache[0, layer_idx]
                mod.v_cache = fp8_kv_cache[1, layer_idx]
                mod.k_scale = fp8_kv_scales[0, layer_idx]
                mod.v_scale = fp8_kv_scales[1, layer_idx]

            if cache_dev.type == "cuda":
                graph_bs = [int(x) for x in (getattr(runner, "graph_bs", None) or ())]
                g_vars = getattr(runner, "graph_vars", None)
                max_blocks_seq = (
                    int(g_vars["block_tables"].size(1))
                    if isinstance(g_vars, dict) and "block_tables" in g_vars
                    else max(1, (4096 + block_size - 1) // block_size)
                )
                fi_mgr = _FlashInferFp8PagedManager(
                    device=cache_dev,
                    num_qo_heads=int(first_mod.num_heads),
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    block_size=block_size,
                    scale=float(first_mod.scale),
                    graph_bs=graph_bs,
                    max_num_blocks_per_seq=max_blocks_seq,
                )
                runner._rawchunks_fp8_fi_mgr = fi_mgr
                runner._rawchunks_fp8_q_dtype = q_dtype

        def _make_fp8_forward(prefer_flash: bool, mgr: Optional[_FlashInferFp8PagedManager]):
            def _fp8_forward(self_m: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                context = get_context_fn()
                k_cache, v_cache = self_m.k_cache, self_m.v_cache
                k_scale = getattr(self_m, "k_scale", None)
                v_scale = getattr(self_m, "v_scale", None)
                if (
                    isinstance(k_cache, torch.Tensor)
                    and k_cache.numel() > 0
                    and k_scale is not None
                    and v_scale is not None
                    and context.slot_mapping is not None
                ):
                    quantizer.store_paged(k, v, k_cache, v_cache, k_scale, v_scale, context.slot_mapping)

                num_heads = int(self_m.num_heads)
                num_kv_heads = int(self_m.num_kv_heads)
                scale = float(self_m.scale)
                enable_gqa = num_heads != num_kv_heads

                if context.is_prefill:
                    if context.block_tables is None:
                        if prefer_flash and flash_varlen_fn is not None and q.is_cuda:
                            return flash_varlen_fn(
                                q,
                                k,
                                v,
                                max_seqlen_q=context.max_seqlen_q,
                                cu_seqlens_q=context.cu_seqlens_q,
                                max_seqlen_k=context.max_seqlen_k,
                                cu_seqlens_k=context.cu_seqlens_k,
                                softmax_scale=scale,
                                causal=True,
                                block_table=None,
                            )
                        num_seqs = int(context.cu_seqlens_q.shape[0]) - 1
                        outputs = []
                        for i in range(num_seqs):
                            qs = int(context.cu_seqlens_q[i].item())
                            qe = int(context.cu_seqlens_q[i + 1].item())
                            ks_i = int(context.cu_seqlens_k[i].item())
                            ke_i = int(context.cu_seqlens_k[i + 1].item())
                            qi = q[qs:qe].unsqueeze(0).transpose(1, 2)
                            ki = k[ks_i:ke_i].unsqueeze(0).transpose(1, 2)
                            vi = v[ks_i:ke_i].unsqueeze(0).transpose(1, 2)
                            oi = _run_sdpa_attention(
                                qi, ki, vi, scale=scale, is_causal=True, enable_gqa=enable_gqa, prefer_flash=prefer_flash
                            )
                            outputs.append(oi.transpose(1, 2).squeeze(0))
                        return torch.cat(outputs, dim=0)

                    if mgr is not None and q.is_cuda:
                        mgr.ensure_prefill_planned(context, q_dtype=q.dtype)
                        return mgr.run_prefill(q, k_cache, v_cache, k_scale, v_scale)

                    block_sz = int(k_cache.shape[1])
                    num_seqs = int(context.cu_seqlens_q.shape[0]) - 1
                    outputs = []
                    for i in range(num_seqs):
                        qs = int(context.cu_seqlens_q[i].item())
                        qe = int(context.cu_seqlens_q[i + 1].item())
                        k_len = int(context.cu_seqlens_k[i + 1].item() - context.cu_seqlens_k[i].item())
                        num_blocks_needed = (k_len + block_sz - 1) // block_sz
                        block_indices = context.block_tables[i, :num_blocks_needed]
                        ki, vi = quantizer.gather_dequantized(
                            k_cache, v_cache, k_scale, v_scale, block_indices, k_len, dtype=q.dtype
                        )
                        qi = q[qs:qe].unsqueeze(0).transpose(1, 2)
                        oi = _run_sdpa_attention(
                            qi,
                            ki.unsqueeze(0).transpose(1, 2),
                            vi.unsqueeze(0).transpose(1, 2),
                            scale=scale,
                            is_causal=True,
                            enable_gqa=enable_gqa,
                            prefer_flash=prefer_flash,
                        )
                        outputs.append(oi.transpose(1, 2).squeeze(0))
                    return torch.cat(outputs, dim=0)

                # Decode: fused CUDA-graph-safe FlashInfer FA2 FP8 E4M3FN kernel on CUDA.
                if mgr is not None and q.is_cuda:
                    return mgr.run_decode(q, k_cache, v_cache, k_scale, v_scale)
                if q.is_cuda:
                    raise RuntimeError(
                        "CUDA FP8 KV decode requires FlashInfer FA2 paged manager (eager Python .item() loop is forbidden)"
                    )

                # Non-CUDA CPU path (unit tests only).
                q_dec = q.unsqueeze(1) if q.ndim == 3 else q
                batch_size = int(q_dec.shape[0])
                block_sz = int(k_cache.shape[1])
                outputs = []
                for i in range(batch_size):
                    ctx_len = int(context.context_lens[i].item())
                    num_blocks_needed = (ctx_len + block_sz - 1) // block_sz
                    block_indices = context.block_tables[i, :num_blocks_needed]
                    ki, vi = quantizer.gather_dequantized(
                        k_cache, v_cache, k_scale, v_scale, block_indices, ctx_len, dtype=q.dtype
                    )
                    qi = q_dec[i].unsqueeze(0).transpose(1, 2)
                    oi = _run_sdpa_attention(
                        qi,
                        ki.unsqueeze(0).transpose(1, 2),
                        vi.unsqueeze(0).transpose(1, 2),
                        scale=scale,
                        is_causal=False,
                        enable_gqa=enable_gqa,
                        prefer_flash=prefer_flash,
                    )
                    outputs.append(oi.transpose(1, 2).squeeze(0))
                return torch.stack(outputs, dim=0)

            return _fp8_forward

        fp8_fn = _make_fp8_forward(backend == "flash_attn_2", fi_mgr)
        for mod in attn_modules:
            mod.forward = types.MethodType(fp8_fn, mod)

        cudagraph_count = 0
        if fi_mgr is not None and hasattr(runner, "graphs") and getattr(runner, "graph_bs", None):
            cudagraph_count = _recapture_fp8_cudagraphs(runner, fi_mgr, q_dtype=q_dtype)
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "backend": "flashinfer_fa2" if fi_mgr is not None else backend,
            "kv_dtype": "fp8_e4m3",
            "layers": len(attn_modules),
            "fp8_w8a8": bool(w8a8_info["enabled"]),
            "fp8_w8a8_modules": int(w8a8_info["quantized_modules"]),
            "fp8_w8a8_reclaimed_mb": round(w8a8_info["bytes_reclaimed"] / (1024 * 1024), 1),
            "cudagraphs": cudagraph_count,
        }

    # Explicit BF16/FP16 native KV path: keep Blackwell CUDA Graphs active with 0 .item() stalls/token.
    if backend == "sdpa":
        for mod in attn_modules:
            sdpa_method = getattr(mod, "_forward_sdpa", None)
            if callable(sdpa_method):
                def _sdpa_only_forward(self_m: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                    from nanovllm.layers.attention import store_kvcache

                    context = get_context_fn()
                    if self_m.k_cache.numel() and self_m.v_cache.numel():
                        store_kvcache(k, v, self_m.k_cache, self_m.v_cache, context.slot_mapping)
                    return self_m._forward_sdpa(q, k, v, self_m.k_cache, self_m.v_cache, context)

                mod.forward = types.MethodType(_sdpa_only_forward, mod)

    return {
        "backend": backend,
        "kv_dtype": str(target_dtype).replace("torch.", ""),
        "layers": len(attn_modules),
        "fp8_w8a8": False,
        "cudagraphs": len(getattr(runner, "graphs", None) or ()),
    }


def install_fast_nanovllm(llm_handler: Any) -> None:
    """Eliminate per-token nanovllm GPU->CPU debug/penalty syncs, tqdm overhead, and 217K lm_head waste."""
    if torch is None or not torch.cuda.is_available():
        return
    llm = getattr(llm_handler, "llm", None)
    runner = getattr(llm, "model_runner", None)
    if llm is None or runner is None or getattr(runner, "_fast_nanovllm_installed", False):
        return
    try:
        from nanovllm.utils.context import get_context, reset_context
        from acestep.constrained_logits_processor import FSMState

        from acestep.api.http.cancel import JobCancelledError, check_active_job_cancelled

        kv_info = install_attention_and_kv_cache(runner, get_context_fn=get_context)

        def _check_cancel() -> None:
            check_active_job_cancelled()

        def _reset_llm_once(exc: JobCancelledError) -> None:
            if getattr(exc, "_nanovllm_reset_done", False):
                return
            setattr(exc, "_nanovllm_reset_done", True)
            try:
                reset_context()
            except Exception as reset_exc:
                print(f"[API Server] Warning: nanovllm reset_context failed during cancellation cleanup: {reset_exc}")
            if hasattr(llm, "reset"):
                llm.reset()

        orig_generate_impl = llm._generate_impl
        continuous_batch_enabled = os.getenv("ACESTEP_LM_CONTINUOUS_BATCH", "true").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        supports_continuous_batch = (
            continuous_batch_enabled
            and callable(getattr(llm, "add_request", None))
            and callable(getattr(llm, "step", None))
            and callable(getattr(llm, "is_finished", None))
            and getattr(llm, "scheduler", None) is not None
        )

        if supports_continuous_batch:
            base_proc = getattr(llm_handler, "constrained_processor", None)
            if base_proc is not None and not isinstance(base_proc, _ThreadLocalProcessorProxy):
                llm_handler.constrained_processor = _ThreadLocalProcessorProxy(base_proc)
            batch_scheduler = ContinuousBatchScheduler(
                llm,
                reset_context_fn=reset_context,
                cancel_check_fn=_check_cancel,
                cancel_error_cls=JobCancelledError,
            )
            llm._rawchunks_batch_scheduler = batch_scheduler

            def _batched_generate(
                self_e: Any,
                prompts: Any,
                sampling_params: Any,
                use_tqdm: bool = False,
                unconditional_prompts: Any = None,
            ):
                return batch_scheduler.generate_impl(
                    prompts,
                    sampling_params,
                    use_tqdm=False,
                    unconditional_prompts=unconditional_prompts,
                )

            llm._generate_impl = types.MethodType(_batched_generate, llm)
            llm.generate = types.MethodType(_batched_generate, llm)
            llm_handler._rawchunks_continuous_batch = True
        else:
            def _quiet_generate_impl(self_e: Any, prompts: Any, sampling_params: Any, use_tqdm: bool = False, unconditional_prompts: Any = None):
                try:
                    _check_cancel()
                    return orig_generate_impl(prompts, sampling_params, use_tqdm=False, unconditional_prompts=unconditional_prompts)
                except JobCancelledError as exc:
                    _reset_llm_once(exc)
                    raise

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
            fi_mgr = getattr(self_r, "_rawchunks_fp8_fi_mgr", None)
            q_dt = getattr(self_r, "_rawchunks_fp8_q_dtype", torch.bfloat16)
            if is_prefill:
                if fi_mgr is not None:
                    fi_mgr.reset_step_cache()
                return self_r.model(input_ids, positions)
            bs = input_ids.size(0)
            context = get_context()
            if self_r.enforce_eager or bs > 512 or not getattr(self_r, "graphs", None):
                if fi_mgr is not None and context.block_tables is not None and context.context_lens is not None:
                    fi_mgr.plan_decode(None, context.block_tables, context.context_lens, bs, q_dtype=q_dt)
                return self_r.model(input_ids, positions)
            max_num_blocks = self_r.graph_vars["block_tables"].size(1)
            if (
                context.block_tables.size(1) > max_num_blocks
                or context.block_tables.size(0) != bs
                or context.slot_mapping.size(0) != bs
                or context.context_lens.size(0) != bs
            ):
                if fi_mgr is not None and context.block_tables is not None and context.context_lens is not None:
                    fi_mgr.plan_decode(None, context.block_tables, context.context_lens, bs, q_dtype=q_dt)
                return self_r.model(input_ids, positions)
            g_bs = next((x for x in self_r.graph_bs if x >= bs and x in self_r.graphs), None)
            if g_bs is None:
                if fi_mgr is not None and context.block_tables is not None and context.context_lens is not None:
                    fi_mgr.plan_decode(None, context.block_tables, context.context_lens, bs, q_dtype=q_dt)
                return self_r.model(input_ids, positions)
            graph = self_r.graphs[g_bs]
            graph_vars = self_r.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs].fill_(-1)
            graph_vars["block_tables"][:bs, : context.block_tables.size(1)] = context.block_tables
            if fi_mgr is not None:
                fi_mgr.plan_decode(g_bs, context.block_tables, context.context_lens, bs, q_dtype=q_dt)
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

        def _fast_run_body(self_r: Any, seqs: list[Any], is_prefill: bool):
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
                    apply_audio_repetition_penalty(
                        logits_cfg,
                        cond_seqs,
                        audio_count,
                        target_codes_list,
                        codes_counts,
                    )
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
                        max_req_k = max(
                            (int(s.top_k) for s in cond_seqs if s.top_k is not None and s.top_k > 0),
                            default=0,
                        )
                        picked_list = fast_nucleus_sample(
                            logits_cfg,
                            temperatures,
                            top_ks=top_ks,
                            top_ps=top_ps,
                            max_k=max(FAST_NUCLEUS_TOP_K, max_req_k),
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
                            local_idx = int(picked)
                            _record_audio_code_history(s, local_idx, audio_count)
                            token_id = audio_start + local_idx
                        if s.logits_processor_update_state is not None:
                            proc_id = id(s.logits_processor)
                            if proc_id not in updated_procs:
                                s.logits_processor_update_state(token_id)
                                updated_procs.add(proc_id)
                        out_tokens.append(token_id)
                    return out_tokens
            out_tokens = orig_run(seqs, is_prefill)
            if getattr(self_r, "rank", 0) == 0:
                _sync_remaining_fsm_states(seqs, out_tokens)
            return out_tokens

        @torch.inference_mode()
        def _fast_run(self_r: Any, seqs: list[Any], is_prefill: bool):
            try:
                _check_cancel()
                return _fast_run_body(self_r, seqs, is_prefill)
            except JobCancelledError as exc:
                _reset_llm_once(exc)
                raise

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

            orig_sampler_forward = getattr(sampler_obj, "forward", None)
            if callable(orig_sampler_forward) and not getattr(sampler_obj, "_fast_nucleus_installed", False):
                def _fast_sampler_forward(
                    self_s: Any,
                    logits: torch.Tensor,
                    temperatures: Optional[torch.Tensor] = None,
                    top_ks: Optional[torch.Tensor] = None,
                    top_ps: Optional[torch.Tensor] = None,
                    repetition_penalties: Optional[torch.Tensor] = None,
                    *args: Any,
                    **kwargs: Any,
                ) -> torch.Tensor:
                    if repetition_penalties is None and not args and not kwargs:
                        return fast_nucleus_sample(
                            logits,
                            temperatures,
                            top_ks=top_ks,
                            top_ps=top_ps,
                        )
                    return orig_sampler_forward(
                        logits,
                        temperatures,
                        top_ks=top_ks,
                        top_ps=top_ps,
                        repetition_penalties=repetition_penalties,
                        *args,
                        **kwargs,
                    )

                sampler_obj.forward = types.MethodType(_fast_sampler_forward, sampler_obj)
                sampler_obj._fast_nucleus_installed = True

        runner.prepare_sample = types.MethodType(_fast_prepare_sample, runner)
        runner.run_model = types.MethodType(_fast_run_model, runner)
        runner.run = types.MethodType(_fast_run, runner)
        runner._fast_nanovllm_installed = True
        print(
            f"[API Server] Fast nanovllm decode installed "
            f"(backend={kv_info['backend']}, kv_dtype={kv_info['kv_dtype']}, layers={kv_info['layers']}, "
            f"fp8_w8a8={kv_info.get('fp8_w8a8', False)}, cudagraphs={kv_info.get('cudagraphs', 0)}, "
            f"audio_lm_head={audio_count}@{audio_start}, sampler_eager={sampler_unwrapped}, "
            f"continuous_batch={supports_continuous_batch})"
        )
    except Exception as exc:
        print(f"[API Server] Error: Fast nanovllm acceleration failed: {exc}", flush=True)
        raise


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
