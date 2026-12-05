"""Shared GPU gate and per-slot StaticLoRA isolation with zero weight mutation."""
from __future__ import annotations

import asyncio
import builtins
from contextlib import contextmanager
from functools import partial, update_wrapper
from threading import Condition, RLock, get_ident
from typing import Any, Callable, Iterator

GPU_LOCK = RLock()
_RW_COND = Condition(RLock())
_shared_active = 0
_exclusive_owner = None
_exclusive_depth = 0
_exclusive_waiting = 0
_LLM_LOCK = RLock()
_TOKENIZER_LOCK = RLock()
_VAE_LOCK = RLock()
_WRAP_LOCK = RLock()
_FX_TRACE_LOCK: RLock | None = None
_FX_TRACE_OWNER_TID: int | None = None
_HANDLER_LOCKS_GUARD = RLock()
_HANDLER_LOCKS: dict[int, RLock] = {}
_DIFFUSION_LOCKS: dict[int, RLock] = {}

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
        with lock:
            return fn(*args, **kwargs)

    wrapped._rawchunks_locked = True
    setattr(obj, name, wrapped)


def _wrap_diffusion_with_lock(handler: Any) -> None:
    """Wrap ``_execute_service_generate_diffusion`` using dynamic ``diffusion_lock(handler)``.

    Resolving ``diffusion_lock(handler)`` at call time ensures the wrapper binds to
    ``StaticLoRASlot.diffusion_lock`` even when eager wrapping runs before model init.
    """
    fn = getattr(handler, "_execute_service_generate_diffusion", None)
    if not callable(fn) or getattr(fn, "_rawchunks_locked", False):
        return

    def wrapped(*args, **kwargs):
        with diffusion_lock(handler):
            return fn(*args, **kwargs)

    wrapped._rawchunks_locked = True
    setattr(handler, "_execute_service_generate_diffusion", wrapped)


def _get_fx_trace_lock() -> RLock:
    global _FX_TRACE_LOCK
    if _FX_TRACE_LOCK is None:
        try:
            from torch._dynamo import convert_frame
            lock = getattr(convert_frame, "compile_lock", None)
            if lock is not None:
                _FX_TRACE_LOCK = lock
                return _FX_TRACE_LOCK
        except Exception:
            pass
        _FX_TRACE_LOCK = RLock()
    return _FX_TRACE_LOCK


def _wrap_fx_callable_for_thread(new_fn: Any, orig_fn: Any, owner_tid: int) -> Any:
    def _thread_scoped(*args: Any, **kwargs: Any) -> Any:
        if get_ident() == owner_tid:
            return new_fn(*args, **kwargs)
        return orig_fn(*args, **kwargs)

    try:
        update_wrapper(_thread_scoped, new_fn)
    except Exception:
        pass
    return _thread_scoped


def install_fx_trace_thread_safety(symbolic_trace_mod: Any = None, fx_mod: Any = None) -> bool:
    """Scope ``torch.fx._symbolic_trace`` global patches to the active tracing thread.

    PyTorch 2.10's ``Tracer.trace()`` monkey-patches ``torch.nn.Module.__call__`` and
    ``__getattr__`` process-wide via ``_Patcher``. Under multi-threaded HTTP execution,
    a one-time Dynamo/FX recompile on one slot would otherwise hijack concurrent
    ``nn.Module`` calls on other threads into the active ``PythonKeyTracer``.
    Scoping ``_Patcher`` patches and ``is_fx_tracing()`` to ``owner_tid`` while
    serializing ``Tracer.trace()`` on ``compile_lock`` isolates concurrent workers with
    zero steady-state overhead when no trace is active.
    """
    with _WRAP_LOCK:
        if symbolic_trace_mod is None:
            try:
                import torch.fx as _fx
                from torch.fx import _symbolic_trace as _st
            except Exception:
                return False
            symbolic_trace_mod = _st
            if fx_mod is None:
                fx_mod = _fx

        if getattr(symbolic_trace_mod, "_rawchunks_fx_threadsafe", False):
            return True

        tracer_cls = getattr(symbolic_trace_mod, "Tracer", None)
        patcher_cls = getattr(symbolic_trace_mod, "_Patcher", None)
        if tracer_cls is None or patcher_cls is None:
            return False

        orig_trace = getattr(tracer_cls, "trace", None)
        if callable(orig_trace) and not getattr(orig_trace, "_rawchunks_locked", False):
            def _guarded_trace(self_tracer: Any, *args: Any, **kwargs: Any) -> Any:
                global _FX_TRACE_OWNER_TID
                lock = _get_fx_trace_lock()
                with lock:
                    prev_tid = _FX_TRACE_OWNER_TID
                    _FX_TRACE_OWNER_TID = get_ident()
                    try:
                        return orig_trace(self_tracer, *args, **kwargs)
                    finally:
                        _FX_TRACE_OWNER_TID = prev_tid

            _guarded_trace._rawchunks_locked = True
            tracer_cls.trace = _guarded_trace

        orig_patch_method = getattr(patcher_cls, "patch_method", None)
        if callable(orig_patch_method) and not getattr(orig_patch_method, "_rawchunks_locked", False):
            def _scoped_patch_method(
                self_patcher: Any,
                cls: type,
                name: str,
                new_fn: Any,
                deduplicate: bool = True,
            ) -> Any:
                orig_fn = getattr(cls, name)
                if deduplicate and getattr(orig_fn, "__fx_already_patched", False):
                    return None
                if callable(orig_fn) and callable(new_fn):
                    scoped = _wrap_fx_callable_for_thread(new_fn, orig_fn, get_ident())
                    return orig_patch_method(self_patcher, cls, name, scoped, deduplicate=deduplicate)
                return orig_patch_method(self_patcher, cls, name, new_fn, deduplicate=deduplicate)

            _scoped_patch_method._rawchunks_locked = True
            patcher_cls.patch_method = _scoped_patch_method

        orig_patch = getattr(patcher_cls, "patch", None)
        if callable(orig_patch) and not getattr(orig_patch, "_rawchunks_locked", False):
            def _scoped_patch(
                self_patcher: Any,
                frame_dict: dict[str, Any],
                name: str,
                new_fn: Any,
                deduplicate: bool = True,
            ) -> Any:
                if name in frame_dict:
                    orig_fn = frame_dict[name]
                    if deduplicate and getattr(orig_fn, "__fx_already_patched", False):
                        return None
                elif hasattr(builtins, name):
                    orig_fn = getattr(builtins, name)
                else:
                    return orig_patch(self_patcher, frame_dict, name, new_fn, deduplicate=deduplicate)
                if callable(orig_fn) and callable(new_fn):
                    scoped = _wrap_fx_callable_for_thread(new_fn, orig_fn, get_ident())
                    return orig_patch(self_patcher, frame_dict, name, scoped, deduplicate=deduplicate)
                return orig_patch(self_patcher, frame_dict, name, new_fn, deduplicate=deduplicate)

            _scoped_patch._rawchunks_locked = True
            patcher_cls.patch = _scoped_patch

        for fn_name in ("is_fx_tracing", "is_fx_symbolic_tracing"):
            orig_flag_fn = getattr(symbolic_trace_mod, fn_name, None)
            if callable(orig_flag_fn) and not getattr(orig_flag_fn, "_rawchunks_locked", False):
                def _make_scoped_flag(orig_fn: Callable[[], bool]) -> Callable[[], bool]:
                    def _scoped_flag() -> bool:
                        owner = _FX_TRACE_OWNER_TID
                        if owner is not None and get_ident() != owner:
                            return False
                        return orig_fn()

                    _scoped_flag._rawchunks_locked = True
                    return _scoped_flag

                scoped_flag_fn = _make_scoped_flag(orig_flag_fn)
                setattr(symbolic_trace_mod, fn_name, scoped_flag_fn)
                if fx_mod is not None and getattr(fx_mod, fn_name, None) is orig_flag_fn:
                    setattr(fx_mod, fn_name, scoped_flag_fn)

        symbolic_trace_mod._rawchunks_fx_threadsafe = True
        return True


def ensure_threadsafe_handlers(app_state: Any, selected_handler: Any) -> None:
    install_fx_trace_thread_safety()
    with _WRAP_LOCK:
        llm_handler = getattr(app_state, "llm_handler", None)
        if llm_handler is not None and not getattr(llm_handler, "_rawchunks_threadsafe", False):
            for method_name in _LLM_LOCKED_METHODS:
                _wrap_method_with_lock(llm_handler, method_name, _LLM_LOCK)
            clear_llm_cache = getattr(llm_handler, "_clear_accelerator_cache", None)
            if callable(clear_llm_cache) and not getattr(clear_llm_cache, "_rawchunks_locked", False):
                def safe_clear_llm_cache(*args, **kwargs):
                    if is_shared_gpu_busy():
                        return None
                    return clear_llm_cache(*args, **kwargs)
                safe_clear_llm_cache._rawchunks_locked = True
                llm_handler._clear_accelerator_cache = safe_clear_llm_cache
            llm_handler._rawchunks_threadsafe = True
        if selected_handler is not None and not getattr(selected_handler, "_rawchunks_threadsafe", False):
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
    with _RW_COND:
        if _exclusive_owner == me:
            _exclusive_depth += 1
        else:
            _exclusive_waiting += 1
            try:
                while _shared_active > 0 or _exclusive_owner is not None:
                    _RW_COND.wait()
                _exclusive_owner = me
                _exclusive_depth = 1
            finally:
                _exclusive_waiting -= 1
    try:
        with GPU_LOCK:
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
    with _RW_COND:
        while (_exclusive_owner is not None and _exclusive_owner != me) or _exclusive_waiting > 0:
            _RW_COND.wait()
        _shared_active += 1
    try:
        return call(*args, **kwargs)
    finally:
        with _RW_COND:
            _shared_active -= 1
            if _shared_active == 0:
                _RW_COND.notify_all()


async def run_gpu(state: Any, call: Callable[..., Any], *args: Any, shared: bool = False, **kwargs: Any) -> Any:
    runner = gpu_shared_call if shared else gpu_call
    future = asyncio.get_running_loop().run_in_executor(state.executor, partial(runner, call, *args, **kwargs))
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        await asyncio.shield(future)
        raise


def _mark_slot_unhealthy(app_state: Any, handler: Any) -> None:
    """Flip the owning slot's readiness flag so /health immediately returns 503."""
    if app_state is None or handler is None:
        return
    for suffix in ("", "2", "3"):
        if getattr(app_state, f"handler{suffix}", None) is handler:
            setattr(app_state, f"_initialized{suffix}", False)
            return


def _success(result: Any, warning: bool = False) -> None:
    if not isinstance(result, str) or not result.startswith(("✅", "⚠") if warning else ("✅",)):
        raise RuntimeError(str(result))


@contextmanager
def lora_job_context(handler: Any, req: Any, app_state: Any = None) -> Iterator[None]:
    """Per-slot synchronized LoRA scope guaranteeing Graph 1 cleanup on exit."""
    path = getattr(req, "lora_path", None)
    slot = _get_static_lora_slot(handler)
    lock = slot_lock(handler)
    with lock:
        if slot is not None:
            if not path:
                slot.deactivate()
                handler.use_lora = False
                yield
                return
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
                slot.deactivate()
                handler.use_lora = False
                if getattr(handler, "model", None) is None or getattr(handler.model, "decoder", None) is None:
                    _mark_slot_unhealthy(app_state, handler)
                raise
            try:
                yield
            finally:
                slot.deactivate()
                handler.use_lora = False
            return

        dlock = diffusion_lock(handler)
        if not path:
            if getattr(handler, "lora_loaded", False) and not getattr(handler, "_rawchunks_manual_lora", None):
                with dlock:
                    _success(handler.set_use_lora(False), True)
            yield
            return

        try:
            with dlock:
                _success(handler.load_lora(path))
                _success(handler.set_lora_scale(getattr(req, "lora_alpha", 1.0)))
                _success(handler.set_use_lora(True))
        except BaseException:
            try:
                with dlock:
                    _success(handler.unload_lora(), True)
            except BaseException:
                _mark_slot_unhealthy(app_state, handler)
            raise
        try:
            yield
        finally:
            try:
                with dlock:
                    _success(handler.unload_lora(), True)
            except BaseException:
                _mark_slot_unhealthy(app_state, handler)
                raise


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
