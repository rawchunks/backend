"""Shared GPU gate and per-slot StaticLoRA isolation with zero weight mutation."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from functools import partial
import os
import threading
from threading import Condition, RLock, get_ident
import time
import types
from typing import Any, Callable, Iterator, Optional

GPU_LOCK = RLock()
_RW_COND = Condition(RLock())
_SHARED_TLS = threading.local()
_shared_active = 0
_exclusive_owner = None
_exclusive_depth = 0
_exclusive_waiting = 0
_tainted_recycle_scheduled = False
_LLM_LIFECYCLE_LOCK = RLock()
_TOKENIZER_LOCK = RLock()
_VAE_LOCK = RLock()
_WRAP_LOCK = RLock()
_HANDLER_LOCKS_GUARD = RLock()
_HANDLER_LOCKS: dict[int, RLock] = {}
_DIFFUSION_LOCKS: dict[int, RLock] = {}
_SLOT_RWLOCKS: dict[int, "_SlotRWLock"] = {}
_LLM_BATCHERS: dict[int, "AsyncLLMBatcher"] = {}
_PENDING_DIFFUSION_LORA: ContextVar[Optional[tuple[Any, Any, Any]]] = ContextVar(
    "acestep_pending_diffusion_lora",
    default=None,
)

_LLM_ALWAYS_LOCKED_METHODS = frozenset(
    {
        "_run_pt",
        "_run_pt_single",
        "initialize",
        "unload",
        "get_hf_model_for_scoring",
    }
)


class AsyncLLMBatcher:
    """Lock-free concurrent LLM request batcher feeding nanovllm's ContinuousBatchScheduler.

    Replaces coarse ``_LLM_LOCK`` serialization so concurrent ``gen_lane`` workers
    (up to ``max_batch_seqs=32``) prepare prompts, run isolated thread-local FSMs,
    and decode together inside ``ContinuousBatchScheduler`` instead of queueing
    sequentially. Only non-vllm (``pt``/``mlx``) or lifecycle methods acquire
    ``_LLM_LIFECYCLE_LOCK``.
    """

    def __init__(self, llm_handler: Any, *, max_batch_seqs: int = 32) -> None:
        self._handler = llm_handler
        self.max_batch_seqs = max(1, int(max_batch_seqs))
        self._slots = threading.BoundedSemaphore(self.max_batch_seqs)

    def _can_batch_concurrently(self) -> bool:
        return (
            getattr(self._handler, "llm_backend", "vllm") == "vllm"
            and (
                getattr(self._handler, "_rawchunks_continuous_batch", False)
                or getattr(getattr(self._handler, "llm", None), "_rawchunks_batch_scheduler", None) is not None
            )
        )

    def run_sync(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        _check_cancel()
        if self._can_batch_concurrently():
            while not self._slots.acquire(timeout=0.05):
                _check_cancel()
            try:
                _check_cancel()
                return fn(*args, **kwargs)
            finally:
                self._slots.release()
        with _cancellable_lock(_LLM_LIFECYCLE_LOCK):
            return fn(*args, **kwargs)

    async def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Async entry point submitting an LLM operation into the concurrent batcher."""
        return await asyncio.to_thread(self.run_sync, fn, *args, **kwargs)


def llm_batcher(llm_handler: Any) -> AsyncLLMBatcher:
    """Return the per-handler AsyncLLMBatcher feeding ContinuousBatchScheduler."""
    existing = getattr(llm_handler, "_rawchunks_llm_batcher", None)
    if isinstance(existing, AsyncLLMBatcher):
        return existing
    with _HANDLER_LOCKS_GUARD:
        existing = getattr(llm_handler, "_rawchunks_llm_batcher", None)
        if isinstance(existing, AsyncLLMBatcher):
            return existing
        key = id(llm_handler)
        batcher = _LLM_BATCHERS.get(key)
        if batcher is None:
            batcher = AsyncLLMBatcher(llm_handler)
            try:
                setattr(llm_handler, "_rawchunks_llm_batcher", batcher)
            except Exception:
                _LLM_BATCHERS[key] = batcher
        return batcher


def _check_cancel() -> None:
    try:
        from acestep.api.http.cancel import check_active_job_cancelled
    except ImportError:
        return
    check_active_job_cancelled()


@contextmanager
def _cancellable_lock(
    lock: RLock,
    poll_sec: float = 0.05,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Iterator[None]:
    """Acquire *lock* with 0.05s timeout polling so queued jobs cancel in <1s."""
    def _poll_cancel() -> None:
        _check_cancel()
        if cancel_check is not None:
            cancel_check()

    _poll_cancel()
    while not lock.acquire(timeout=poll_sec):
        _poll_cancel()
    try:
        _poll_cancel()
        yield
    finally:
        lock.release()


class _SlotRWLock:
    """Reentrant per-slot reader-writer lock with writer preference and atomic 0->1 prep.

    Non-LoRA jobs (``lora_path is None``) acquire shared access concurrently so
    multiple HTTP workers can overlap 5Hz LM, text embedding, VAE, DiT, AudioSeal,
    and audio I/O on a 96 GB GPU. LoRA jobs acquire exclusive access on that slot
    only, preventing adapter activation or ``use_lora`` mutations from racing with
    in-flight non-LoRA runs.
    """

    def __init__(self) -> None:
        self._cond = Condition(RLock())
        self._shared_counts: dict[int, int] = {}
        self._shared_preparing: bool = False
        self._exclusive_owner: Optional[int] = None
        self._exclusive_depth: int = 0
        self._exclusive_waiting: int = 0

    @contextmanager
    def shared(self, on_first_shared: Optional[Callable[[], None]] = None) -> Iterator[None]:
        me = get_ident()
        mode = "shared"
        prepare_needed = False
        _check_cancel()
        while True:
            with self._cond:
                if self._exclusive_owner == me:
                    self._exclusive_depth += 1
                    mode = "exclusive"
                    break
                if me in self._shared_counts:
                    self._shared_counts[me] += 1
                    break
                if (
                    self._exclusive_owner is None
                    and self._exclusive_waiting == 0
                    and not self._shared_preparing
                ):
                    if not self._shared_counts:
                        self._shared_preparing = True
                        prepare_needed = True
                    else:
                        self._shared_counts[me] = 1
                    break
                self._cond.wait(timeout=0.05)
            _check_cancel()
        if prepare_needed:
            try:
                if on_first_shared is not None:
                    on_first_shared()
            except BaseException:
                with self._cond:
                    self._shared_preparing = False
                    self._cond.notify_all()
                raise
            with self._cond:
                self._shared_preparing = False
                self._shared_counts[me] = 1
                self._cond.notify_all()
        try:
            yield
        finally:
            with self._cond:
                if mode == "exclusive":
                    self._exclusive_depth -= 1
                    if self._exclusive_depth == 0:
                        self._exclusive_owner = None
                        self._cond.notify_all()
                else:
                    remaining = self._shared_counts.get(me, 0) - 1
                    if remaining > 0:
                        self._shared_counts[me] = remaining
                    else:
                        self._shared_counts.pop(me, None)
                        if not self._shared_counts:
                            self._cond.notify_all()

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        me = get_ident()
        _check_cancel()
        with self._cond:
            if self._exclusive_owner == me:
                self._exclusive_depth += 1
                acquired = True
            else:
                if me in self._shared_counts:
                    raise RuntimeError("Cannot upgrade shared slot lock to exclusive on the same thread")
                self._exclusive_waiting += 1
                acquired = False
        if not acquired:
            try:
                while True:
                    with self._cond:
                        if (
                            self._exclusive_owner is None
                            and not self._shared_counts
                            and not self._shared_preparing
                        ):
                            self._exclusive_owner = me
                            self._exclusive_depth = 1
                            break
                        self._cond.wait(timeout=0.05)
                    _check_cancel()
            finally:
                with self._cond:
                    self._exclusive_waiting -= 1
                    if self._exclusive_owner is None and self._exclusive_waiting == 0:
                        self._cond.notify_all()
        try:
            yield
        finally:
            with self._cond:
                self._exclusive_depth -= 1
                if self._exclusive_depth == 0:
                    self._exclusive_owner = None
                    self._cond.notify_all()


def slot_rwlock(handler: Any) -> _SlotRWLock:
    """Return the per-slot reader-writer lock for *handler*."""
    existing = getattr(handler, "_rawchunks_slot_rwlock", None)
    if isinstance(existing, _SlotRWLock):
        return existing
    with _HANDLER_LOCKS_GUARD:
        existing = getattr(handler, "_rawchunks_slot_rwlock", None)
        if isinstance(existing, _SlotRWLock):
            return existing
        key = id(handler)
        rw = _SLOT_RWLOCKS.get(key)
        if rw is None:
            rw = _SlotRWLock()
            try:
                setattr(handler, "_rawchunks_slot_rwlock", rw)
            except Exception:
                _SLOT_RWLOCKS[key] = rw
        return rw

_LLM_LOCKED_METHODS = (
    "generate_with_stop_condition",
    "understand_audio_from_codes",
    "create_sample_from_query",
    "format_sample_from_input",
    "generate_from_formatted_prompt",
    "build_formatted_prompt",
    "build_formatted_prompt_with_cot",
    "build_formatted_prompt_for_understanding",
    "build_formatted_prompt_for_inspiration",
    "build_formatted_prompt_for_format",
    "_setup_constrained_processor",
    "_build_logits_processor",
    "_generate_with_constrained_decoding",
    "_generate_with_cfg_custom",
    "_run_vllm",
    "_run_pt",
    "_run_pt_single",
    "initialize",
    "unload",
    "get_hf_model_for_scoring",
)

_TOKENIZER_LOCKED_METHODS = (
    "_prepare_text_conditioning_inputs",
    "infer_text_embeddings",
    "infer_lyric_embeddings",
    "get_text_embeddings",
    "get_text_embeddings_batch",
)

_VAE_LOCKED_METHODS = (
    "_prepare_target_latents_and_wavs",
    "_decode_generate_music_pred_latents",
    "_encode_audio_to_latents",
    "infer_refer_latent",
    "tiled_encode",
    "tiled_decode",
    "convert_src_audio_to_codes",
)


def is_shared_gpu_busy() -> bool:
    return _shared_active > 1


def _get_static_lora_slot(handler: Any) -> Any:
    model = getattr(handler, "model", None)
    decoder = getattr(model, "decoder", None) if model is not None else None
    return getattr(decoder, "_static_lora_slot", None)


def slot_lock(handler: Any) -> RLock:
    """Return the outer per-slot job lock (never acquired by child diffusion threads)."""
    slot = _get_static_lora_slot(handler)
    if slot is not None and getattr(slot, "lock", None) is not None:
        return slot.lock
    key = id(handler)
    with _HANDLER_LOCKS_GUARD:
        lock = _HANDLER_LOCKS.get(key)
        if lock is None:
            lock = RLock()
            _HANDLER_LOCKS[key] = lock
        return lock


def diffusion_lock(handler: Any) -> RLock:
    """Return the inner per-slot diffusion lock (distinct from ``slot_lock``).

    ``generate_music`` executes ``service_generate`` on a child thread while the
    executor thread blocks in ``thread.join()`` holding ``slot_lock``. Keeping
    diffusion serialization on a separate inner lock prevents cross-thread
    self-deadlock while still preventing LoRA buffer mutations mid-kernel.
    """
    slot = _get_static_lora_slot(handler)
    if slot is not None and getattr(slot, "diffusion_lock", None) is not None:
        return slot.diffusion_lock
    key = id(handler)
    with _HANDLER_LOCKS_GUARD:
        lock = _DIFFUSION_LOCKS.get(key)
        if lock is None:
            lock = RLock()
            _DIFFUSION_LOCKS[key] = lock
        return lock


def _wrap_method_with_lock(obj: Any, name: str, lock: RLock) -> None:
    fn = getattr(obj, name, None)
    if not callable(fn) or getattr(fn, "_rawchunks_locked", False):
        return

    def wrapped(*args, **kwargs):
        with _cancellable_lock(lock):
            return fn(*args, **kwargs)

    wrapped._rawchunks_locked = True
    setattr(obj, name, wrapped)


def _wrap_llm_method_with_batcher(obj: Any, name: str, batcher: AsyncLLMBatcher) -> None:
    """Route concurrent vLLM methods through AsyncLLMBatcher; keep lifecycle/PT calls under _LLM_LIFECYCLE_LOCK."""
    fn = getattr(obj, name, None)
    if not callable(fn) or getattr(fn, "_rawchunks_locked", False):
        return
    always_lock = name in _LLM_ALWAYS_LOCKED_METHODS

    if always_lock:
        def wrapped(*args, **kwargs):
            with _cancellable_lock(_LLM_LIFECYCLE_LOCK):
                return fn(*args, **kwargs)
    else:
        def wrapped(*args, **kwargs):
            return batcher.run_sync(fn, *args, **kwargs)

    wrapped._rawchunks_locked = True
    setattr(obj, name, wrapped)


def _wrap_diffusion_with_lock(handler: Any) -> None:
    """Wrap ``_execute_service_generate_diffusion`` using dynamic ``diffusion_lock(handler)``.

    Resolving ``diffusion_lock(handler)`` at call time ensures the wrapper binds to
    ``StaticLoRASlot.diffusion_lock`` even when eager wrapping runs before model init.
    When ``lora_job_context(..., defer_to_diffusion=True)`` deferred slot lock / LoRA
    activation, acquires ``_SlotRWLock`` strictly around this DiT diffusion call so
    5Hz-LM, VAE, AudioSeal, and audio I/O overlap freely across concurrent jobs.
    """
    fn = getattr(handler, "_execute_service_generate_diffusion", None)
    if not callable(fn) or getattr(fn, "_rawchunks_locked", False):
        return

    def wrapped(*args, **kwargs):
        pending = _PENDING_DIFFUSION_LORA.get()
        if pending is not None and pending[0] is handler:
            _, req, app_state = pending
            with _immediate_lora_scope(handler, req, app_state=app_state):
                return _run_locked_diffusion(handler, fn, *args, **kwargs)
        return _run_locked_diffusion(handler, fn, *args, **kwargs)

    wrapped._rawchunks_locked = True
    setattr(handler, "_execute_service_generate_diffusion", wrapped)


def _run_locked_diffusion(handler: Any, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    slot = _get_static_lora_slot(handler)
    with _cancellable_lock(diffusion_lock(handler)):
        prev_owner = getattr(slot, "_diffusion_owner", None) if slot is not None else None
        if slot is not None:
            slot._diffusion_owner = get_ident()
        try:
            return fn(*args, **kwargs)
        finally:
            if slot is not None:
                slot._diffusion_owner = prev_owner


def _wrap_decoder_cancel(handler: Any) -> None:
    """Ensure ``model.decoder`` checks active job cancellation before every DiT diffusion step.

    Attaches BOTH a PyTorch ``register_forward_pre_hook`` (fires reliably through ``nn.Module.__call__``
    and ``torch.compile`` ``OptimizedModule`` wrappers) and a ``forward`` wrapper on both the decoder
    and its underlying ``_orig_mod`` (when compiled).
    """
    model = getattr(handler, "model", None)
    decoder = getattr(model, "decoder", None) if model is not None else None
    if decoder is None:
        return

    targets = [decoder]
    orig_mod = getattr(decoder, "_orig_mod", None)
    if orig_mod is not None and orig_mod is not decoder:
        targets.append(orig_mod)

    for target in targets:
        register_pre = getattr(target, "register_forward_pre_hook", None)
        if callable(register_pre) and not getattr(target, "_cancel_pre_hook_installed", False):
            def _cancel_pre_hook(_mod: Any, _inputs: Any) -> None:
                _check_cancel()

            register_pre(_cancel_pre_hook)
            target._cancel_pre_hook_installed = True
        if getattr(target, "_cancel_guarded", False):
            continue
        orig_forward = getattr(target, "forward", None)
        if callable(orig_forward):
            def _make_checked_forward(fn: Callable[..., Any]) -> Callable[..., Any]:
                def _cancel_checked_forward(_self: Any, *args: Any, **kwargs: Any) -> Any:
                    _check_cancel()
                    return fn(*args, **kwargs)
                return _cancel_checked_forward

            target.forward = types.MethodType(_make_checked_forward(orig_forward), target)
        target._cancel_guarded = True


def ensure_threadsafe_handlers(app_state: Any, selected_handler: Any) -> None:
    from acestep.api.kernels import install_fx_trace_thread_safety

    install_fx_trace_thread_safety()
    with _WRAP_LOCK:
        llm_handler = getattr(app_state, "llm_handler", None)
        if llm_handler is not None and not getattr(llm_handler, "_rawchunks_threadsafe", False):
            batcher = llm_batcher(llm_handler)
            for method_name in _LLM_LOCKED_METHODS:
                _wrap_llm_method_with_batcher(llm_handler, method_name, batcher)
            clear_llm_cache = getattr(llm_handler, "_clear_accelerator_cache", None)
            if callable(clear_llm_cache) and not getattr(clear_llm_cache, "_rawchunks_locked", False):
                def safe_clear_llm_cache(*args, **kwargs):
                    if is_shared_gpu_busy():
                        return None
                    return clear_llm_cache(*args, **kwargs)
                safe_clear_llm_cache._rawchunks_locked = True
                llm_handler._clear_accelerator_cache = safe_clear_llm_cache
            llm_handler._rawchunks_threadsafe = True
        if selected_handler is not None:
            if not getattr(selected_handler, "_rawchunks_threadsafe", False):
                for method_name in _TOKENIZER_LOCKED_METHODS:
                    _wrap_method_with_lock(selected_handler, method_name, _TOKENIZER_LOCK)
                for method_name in _VAE_LOCKED_METHODS:
                    _wrap_method_with_lock(selected_handler, method_name, _VAE_LOCK)
                _wrap_diffusion_with_lock(selected_handler)
                empty_fn = getattr(selected_handler, "_empty_cache", None)
                if callable(empty_fn) and not getattr(empty_fn, "_rawchunks_locked", False):
                    def safe_empty_cache(*args, **kwargs):
                        if is_shared_gpu_busy():
                            return None
                        return empty_fn(*args, **kwargs)
                    safe_empty_cache._rawchunks_locked = True
                    selected_handler._empty_cache = safe_empty_cache
                selected_handler._rawchunks_threadsafe = True
            _wrap_decoder_cancel(selected_handler)


def ensure_all_handlers_threadsafe(app_state: Any) -> None:
    """Wrap LLM and every configured DiT slot eagerly before serving HTTP traffic."""
    ensure_threadsafe_handlers(app_state, None)
    for suffix in ("", "2", "3"):
        handler = getattr(app_state, f"handler{suffix}", None)
        if handler is not None:
            ensure_threadsafe_handlers(app_state, handler)


def gpu_call(call: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    global _exclusive_owner, _exclusive_depth, _exclusive_waiting
    me = get_ident()
    if getattr(_SHARED_TLS, "depth", 0) > 0:
        raise RuntimeError("Cannot upgrade shared GPU lock to exclusive on the same thread")
    _check_cancel()
    with _RW_COND:
        if _exclusive_owner == me:
            _exclusive_depth += 1
            acquired = True
        else:
            _exclusive_waiting += 1
            acquired = False
    if not acquired:
        try:
            while True:
                with _RW_COND:
                    if _shared_active == 0 and _exclusive_owner is None:
                        _exclusive_owner = me
                        _exclusive_depth = 1
                        break
                    _RW_COND.wait(timeout=0.05)
                _check_cancel()
        finally:
            with _RW_COND:
                _exclusive_waiting -= 1
                if _exclusive_owner is None and _exclusive_waiting == 0:
                    _RW_COND.notify_all()
    try:
        with _cancellable_lock(GPU_LOCK):
            return call(*args, **kwargs)
    finally:
        with _RW_COND:
            _exclusive_depth -= 1
            if _exclusive_depth == 0:
                _exclusive_owner = None
                _RW_COND.notify_all()


def gpu_shared_call(call: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    global _shared_active
    me = get_ident()
    depth = getattr(_SHARED_TLS, "depth", 0)
    if depth > 0:
        _SHARED_TLS.depth = depth + 1
        try:
            _check_cancel()
            return call(*args, **kwargs)
        finally:
            _SHARED_TLS.depth = depth
    _check_cancel()
    while True:
        with _RW_COND:
            if (_exclusive_owner is None or _exclusive_owner == me) and _exclusive_waiting == 0:
                _shared_active += 1
                break
            _RW_COND.wait(timeout=0.05)
        _check_cancel()
    _SHARED_TLS.depth = 1
    try:
        return call(*args, **kwargs)
    finally:
        _SHARED_TLS.depth = 0
        with _RW_COND:
            _shared_active -= 1
            if _shared_active == 0:
                _RW_COND.notify_all()


async def run_gpu(state: Any, call: Callable[..., Any], *args: Any, shared: bool = False, **kwargs: Any) -> Any:
    runner = gpu_shared_call if shared else gpu_call
    future = asyncio.get_running_loop().run_in_executor(state.executor, partial(runner, call, *args, **kwargs))
    try:
        while not future.done():
            done, _ = await asyncio.wait({future}, timeout=0.05)
            if done:
                break
        return future.result()
    except asyncio.CancelledError:
        while not future.done():
            try:
                await asyncio.wait({future}, timeout=0.05)
            except asyncio.CancelledError:
                continue
        if not future.cancelled():
            with suppress(BaseException):
                future.exception()
        raise


def _mark_slot_unhealthy(app_state: Any, handler: Any) -> None:
    """Flip the owning slot's readiness flag so /health immediately returns 503."""
    if app_state is None or handler is None:
        return
    for suffix in ("", "2", "3"):
        if getattr(app_state, f"handler{suffix}", None) is handler:
            setattr(app_state, f"_initialized{suffix}", False)
            return


def _schedule_tainted_recycle(app_state: Any, handler: Any) -> None:
    """Mark a timed-out/tainted slot unhealthy and recycle the worker after active responses drain."""
    global _tainted_recycle_scheduled
    setattr(handler, "_slot_tainted", True)
    slot = _get_static_lora_slot(handler)
    if slot is not None and hasattr(slot, "mark_tainted"):
        slot.mark_tainted("timed-out diffusion thread still holds diffusion_lock")
    _mark_slot_unhealthy(app_state, handler)
    if "PYTEST_CURRENT_TEST" in os.environ or os.getenv("ACESTEP_DISABLE_TAINTED_EXIT") == "1":
        return
    with _WRAP_LOCK:
        if _tainted_recycle_scheduled:
            return
        _tainted_recycle_scheduled = True

    def _drain_and_exit() -> None:
        deadline = time.monotonic() + float(os.getenv("ACESTEP_TAINTED_DRAIN_SEC", "5.0"))
        while time.monotonic() < deadline:
            if _shared_active <= 0:
                break
            time.sleep(0.1)
        os._exit(1)

    threading.Thread(target=_drain_and_exit, name="tainted-slot-recycle", daemon=True).start()


def _success(result: Any, warning: bool = False) -> None:
    if not isinstance(result, str) or not result.startswith(("✅", "⚠") if warning else ("✅",)):
        raise RuntimeError(str(result))


@contextmanager
def _immediate_lora_scope(handler: Any, req: Any, app_state: Any = None) -> Iterator[None]:
    """Acquire per-slot RW lock and activate/deactivate LoRA immediately around the wrapped body."""
    path = getattr(req, "lora_path", None)
    slot = _get_static_lora_slot(handler)
    if getattr(handler, "_slot_tainted", False) is True or (slot is not None and getattr(slot, "tainted", False) is True):
        _schedule_tainted_recycle(app_state, handler)
        raise RuntimeError("Slot is tainted after diffusion timeout; container recycling")
    rw = slot_rwlock(handler)
    lock = slot_lock(handler)
    offload_serial = bool(
        getattr(handler, "offload_to_cpu", False)
        or getattr(handler, "offload_dit_to_cpu", False)
    )

    if not path:
        def _ensure_base_mode() -> None:
            if getattr(handler, "_rawchunks_manual_lora", None):
                return
            if slot is not None:
                with _cancellable_lock(lock):
                    ok = slot.deactivate()
                    handler.use_lora = False
                    if ok is False:
                        _schedule_tainted_recycle(app_state, handler)
            elif getattr(handler, "lora_loaded", False):
                dlock = diffusion_lock(handler)
                with _cancellable_lock(lock):
                    with _cancellable_lock(dlock):
                        _success(handler.set_use_lora(False), True)

        if offload_serial:
            with rw.exclusive():
                _ensure_base_mode()
                yield
            return

        with rw.shared(on_first_shared=_ensure_base_mode):
            yield
        return

    with rw.exclusive():
        with _cancellable_lock(lock):
            if slot is not None:
                try:
                    strength = float(getattr(req, "lora_alpha", 1.0))
                    adapter_model = getattr(req, "_lora_adapter_model", None)
                    active = slot.activate(path, strength=strength, adapter_model=adapter_model)
                    handler.lora_loaded = True
                    handler.use_lora = True
                    handler.lora_scale = strength
                    handler._adapter_type = "lora"
                    handler._lora_active_adapter = active
                except BaseException:
                    ok = slot.deactivate()
                    handler.use_lora = False
                    if ok is False or getattr(handler, "model", None) is None or getattr(handler.model, "decoder", None) is None:
                        _mark_slot_unhealthy(app_state, handler)
                    raise
                try:
                    yield
                finally:
                    if getattr(handler, "_slot_tainted", False) is True or getattr(slot, "tainted", False) is True:
                        handler.use_lora = False
                        _schedule_tainted_recycle(app_state, handler)
                    else:
                        ok = slot.deactivate()
                        handler.use_lora = False
                        if ok is False:
                            _schedule_tainted_recycle(app_state, handler)
                return

            dlock = diffusion_lock(handler)
            try:
                with _cancellable_lock(dlock):
                    _success(handler.load_lora(path))
                    _success(handler.set_lora_scale(getattr(req, "lora_alpha", 1.0)))
                    _success(handler.set_use_lora(True))
            except BaseException:
                try:
                    if dlock.acquire(timeout=2.0):
                        try:
                            _success(handler.unload_lora(), True)
                        finally:
                            dlock.release()
                    else:
                        _schedule_tainted_recycle(app_state, handler)
                except BaseException:
                    _mark_slot_unhealthy(app_state, handler)
                raise
            try:
                yield
            finally:
                if getattr(handler, "_slot_tainted", False) is True:
                    handler.use_lora = False
                    _schedule_tainted_recycle(app_state, handler)
                elif dlock.acquire(timeout=2.0):
                    try:
                        _success(handler.unload_lora(), True)
                    except BaseException:
                        _mark_slot_unhealthy(app_state, handler)
                        raise
                    finally:
                        dlock.release()
                else:
                    handler.use_lora = False
                    _schedule_tainted_recycle(app_state, handler)


@contextmanager
def lora_job_context(
    handler: Any,
    req: Any,
    app_state: Any = None,
    *,
    defer_to_diffusion: bool = False,
) -> Iterator[None]:
    """Per-slot RW-synchronized LoRA scope guaranteeing Graph 1 cleanup on exit.

    When ``defer_to_diffusion=True`` and the slot is GPU-resident with wrapped
    ``_execute_service_generate_diffusion``, defers ``_SlotRWLock.exclusive()`` /
    ``shared()`` strictly to DiT diffusion so 5Hz-LM, VAE, AudioSeal, and I/O
    overlap freely across concurrent jobs.
    """
    slot = _get_static_lora_slot(handler)
    if getattr(handler, "_slot_tainted", False) is True or (slot is not None and getattr(slot, "tainted", False) is True):
        _schedule_tainted_recycle(app_state, handler)
        raise RuntimeError("Slot is tainted after diffusion timeout; container recycling")
    offload_serial = bool(
        getattr(handler, "offload_to_cpu", False)
        or getattr(handler, "offload_dit_to_cpu", False)
    )
    diff_fn = getattr(handler, "_execute_service_generate_diffusion", None)
    if defer_to_diffusion and not offload_serial and getattr(diff_fn, "_rawchunks_locked", False):
        token = _PENDING_DIFFUSION_LORA.set((handler, req, app_state))
        try:
            yield
        finally:
            _PENDING_DIFFUSION_LORA.reset(token)
        return
    with _immediate_lora_scope(handler, req, app_state=app_state):
        yield


def apply_job_lora(handler: Any, req: Any, app_state: Any = None) -> Callable[[], None]:
    """Activate per-job LoRA state and return a cleanup callback that always restores base Graph 1."""
    ctx = lora_job_context(handler, req, app_state=app_state)
    ctx.__enter__()
    closed = False

    def cleanup() -> None:
        nonlocal closed
        if not closed:
            closed = True
            ctx.__exit__(None, None, None)

    return cleanup
