"""Lifespan bootstrap helpers for API server runtime state initialization."""

from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
import shutil
import sys
from threading import Lock
from typing import Any, Callable

from acestep.api.cache import configure_compile_cache
from acestep.api.gpu import ensure_all_handlers_threadsafe
from acestep.api.jobs.durable import DurableQueue
from acestep.api.role import is_http_execution, role


@dataclass
class LifespanRuntime:
    """Runtime objects returned after lifespan state initialization."""

    cache_root: str
    tmp_root: str
    handler: Any
    llm_handler: Any
    handler2: Any
    handler3: Any
    config_path2: str
    config_path3: str
    executor: ThreadPoolExecutor


def initialize_lifespan_runtime(
    *,
    app: Any,
    store: Any,
    queue_maxsize: int,
    avg_window: int,
    initial_avg_job_seconds: float,
    get_project_root: Callable[[], str],
    initialize_training_state_fn: Callable[[Any], None],
    ace_handler_cls: Callable[[], Any],
    llm_handler_cls: Callable[[], Any],
) -> LifespanRuntime:
    """Initialize process environment, model handlers, and app.state runtime fields."""

    for proxy_var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]:
        os.environ.pop(proxy_var, None)

    project_root = get_project_root()
    cache_root = os.path.join(project_root, ".cache", "acestep")
    tmp_root = (os.getenv("ACESTEP_TMPDIR") or os.path.join(cache_root, "tmp")).strip()
    checkpoints_root = (os.getenv("ACESTEP_CHECKPOINTS_DIR") or os.getenv("CHECKPOINTS_DIR") or "").strip()
    checkpoints_writable = bool(
        checkpoints_root and os.path.isdir(checkpoints_root) and os.access(checkpoints_root, os.W_OK)
    )
    if checkpoints_root and os.path.isdir(checkpoints_root) and not checkpoints_writable:
        writable_hf = os.path.join(tmp_root, "hf")
        os.makedirs(writable_hf, exist_ok=True)
        for sub in ("hub", "modules"):
            src = os.path.join(checkpoints_root, sub)
            dst = os.path.join(writable_hf, sub)
            if os.path.isdir(src) and not os.path.exists(dst):
                try:
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                except Exception as exc:
                    print(f"[API Server] Warning: failed to stage {sub} into {writable_hf}: {exc}")
        os.environ["HF_HOME"] = writable_hf
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    for path in (cache_root, tmp_root):
        try:
            os.makedirs(path, exist_ok=True)
        except Exception:
            pass

    if os.getenv("ACESTEP_TMPDIR"):
        os.environ["TMPDIR"] = tmp_root
        os.environ["TEMP"] = tmp_root
        os.environ["TMP"] = tmp_root
    else:
        os.environ.setdefault("TMPDIR", tmp_root)
        os.environ.setdefault("TEMP", tmp_root)
        os.environ.setdefault("TMP", tmp_root)

    configure_compile_cache(
        app,
        cache_root=cache_root,
        tmp_root=tmp_root,
        checkpoints_root=checkpoints_root,
        checkpoints_writable=checkpoints_writable,
    )

    app.state.role = role()
    app.state.training_ready = False
    app.state.training_artifact_root = os.getenv(
        "ACESTEP_TRAINING_ARTIFACT_ROOT", os.path.join(cache_root, "training")
    )
    os.makedirs(app.state.training_artifact_root, exist_ok=True)
    handler = ace_handler_cls() if app.state.role == "generation" else None
    llm_handler = llm_handler_cls()
    init_lock = asyncio.Lock()
    app.state._initialized = False
    app.state._init_error = None
    app.state._init_lock = init_lock

    app.state.llm_handler = llm_handler
    app.state._llm_initialized = False
    app.state._llm_init_error = None
    app.state._llm_init_lock = Lock()
    app.state._llm_lazy_load_disabled = False

    handler2 = None
    handler3 = None
    config_path2 = os.getenv("ACESTEP_CONFIG_PATH2", "").strip()
    config_path3 = os.getenv("ACESTEP_CONFIG_PATH3", "").strip()
    if config_path2 and app.state.role == "generation":
        handler2 = ace_handler_cls()
    if config_path3 and app.state.role == "generation":
        handler3 = ace_handler_cls()

    app.state.handler2 = handler2
    app.state.handler3 = handler3
    app.state._initialized2 = False
    app.state._initialized3 = False
    app.state._init_error2 = None
    app.state._init_error3 = None
    app.state._config_path = os.getenv("ACESTEP_CONFIG_PATH", "acestep-v15-turbo")
    app.state._config_path2 = config_path2
    app.state._config_path3 = config_path3

    max_workers = int(os.getenv("ACESTEP_API_WORKERS", "1"))
    if max_workers != 1:
        raise RuntimeError("One GPU executor is required")
    queue_workers = max(1, int(os.getenv("ACESTEP_QUEUE_WORKERS", "1")))
    gen_lanes = max(1, int(os.getenv("ACESTEP_GEN_LANE_LIMIT", "4")))
    utility_lanes = max(1, int(os.getenv("ACESTEP_UTILITY_LANE_LIMIT", "4")))
    if is_http_execution():
        default_http_workers = gen_lanes + utility_lanes
        raw_http_workers = os.getenv("ACESTEP_HTTP_WORKERS", "").strip()
        http_workers = max(1, int(raw_http_workers)) if raw_http_workers else default_http_workers
        executor_workers = max(queue_workers, http_workers)
    else:
        executor_workers = queue_workers
    executor = ThreadPoolExecutor(max_workers=executor_workers)
    app.state.executor_workers = executor_workers
    app.state.gen_lane_limit = gen_lanes
    app.state.utility_lane_limit = utility_lanes
    app.state.gen_lane_semaphore = asyncio.Semaphore(gen_lanes)
    app.state.utility_lane_semaphore = asyncio.Semaphore(utility_lanes)
    app.state._lane_semaphores_loop = None
    try:
        app.state._lane_semaphores_loop = asyncio.get_running_loop()
    except RuntimeError:
        app.state._lane_semaphores_loop = None

    app.state.job_queue = DurableQueue(store, maxsize=queue_maxsize)
    app.state.job_queue.app_state = app.state
    app.state.pending_ids = deque()
    app.state.pending_lock = asyncio.Lock()
    app.state.job_temp_files = {}
    app.state.job_temp_files_lock = asyncio.Lock()
    app.state.stats_lock = asyncio.Lock()
    app.state.recent_durations = deque(maxlen=avg_window)
    app.state.avg_job_seconds = initial_avg_job_seconds

    app.state.handler = handler
    app.state.executor = executor
    app.state.job_store = store
    app.state._python_executable = sys.executable
    ensure_all_handlers_threadsafe(app.state)
    initialize_training_state_fn(app)

    app.state.temp_audio_dir = os.path.join(tmp_root, "api_audio")
    os.makedirs(app.state.temp_audio_dir, exist_ok=True)
    app.state.local_cache = None  # Durable store is the query authority.

    return LifespanRuntime(
        cache_root=cache_root,
        tmp_root=tmp_root,
        handler=handler,
        llm_handler=llm_handler,
        handler2=handler2,
        handler3=handler3,
        config_path2=config_path2,
        config_path3=config_path3,
        executor=executor,
    )
