"""Service helpers for `/query_result` response shaping."""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Dict, List


def parse_task_id_list(task_id_list_raw: Any) -> Any:
    """Parse raw ``task_id_list`` input using legacy permissive semantics.

    Args:
        task_id_list_raw: Either a list of IDs or JSON-encoded text.

    Returns:
        Raw list value when already a list, parsed JSON value otherwise,
        or an empty list when JSON parsing fails.
    """

    if isinstance(task_id_list_raw, list):
        return task_id_list_raw
    try:
        return json.loads(task_id_list_raw)
    except Exception:
        return []


def _build_running_result_payload(
    task_id: str,
    data: str,
    current_time: float,
    task_timeout_seconds: int,
    get_log_last_message: Callable[[], str],
) -> Dict[str, Any]:
    """Return one cache-derived response item for the given task."""

    try:
        data_json = json.loads(data)
    except (TypeError, json.JSONDecodeError):
        data_json = []

    if (
        not isinstance(data_json, list)
        or len(data_json) <= 0
        or not isinstance(data_json[0], dict)
    ):
        return {"task_id": task_id, "result": data, "status": 2}

    first_item = data_json[0]
    status = first_item.get("status")
    create_time = first_item.get("create_time", 0)
    if status == 0 and (current_time - create_time) > task_timeout_seconds:
        return {"task_id": task_id, "result": data, "status": 2}
    return {
        "task_id": task_id,
        "result": data,
        "status": int(status) if status is not None else 1,
        "progress_text": get_log_last_message(),
    }


def _build_store_result_payload(
    task_id: str,
    record: Any,
    map_status: Callable[[str], int],
    get_log_last_message: Callable[[], str],
) -> Dict[str, Any]:
    """Return one store-derived response item for the given task."""

    env = getattr(record, "env", "development")
    create_time = getattr(record, "created_at", 0) or 0
    rec_status = getattr(record, "status", "queued")
    rec_result = getattr(record, "result", None)
    rec_error = getattr(record, "error", None)
    rec_progress = getattr(record, "progress", 0.0)
    rec_stage = getattr(record, "stage", "queued")
    rec_progress_text = getattr(record, "progress_text", "")
    status_int = map_status(rec_status)

    if rec_result and rec_status == "succeeded" and isinstance(rec_result, dict) and rec_result.get("artifact"):
        result_data = [{"artifact": rec_result["artifact"], "metrics": rec_result.get("metrics", {})}]
    elif rec_result and rec_status == "succeeded" and isinstance(rec_result, dict):
        if rec_result.get("status_message") in (
            "Full Hardware Analysis Success",
            "Audio Codes Extraction Success",
        ):
            result_data = [rec_result]
        else:
            audio_paths = rec_result.get("audio_paths", [])
            metas = rec_result.get("metas", {}) or {}
            raw_seed = str(rec_result.get("seed_value", "") or "")
            seed_parts = [part.strip() for part in raw_seed.split(",") if part.strip()]

            def _seed_for(index: int) -> Any:
                if index < len(seed_parts) and seed_parts[index].lstrip("-").isdigit():
                    return int(seed_parts[index])
                if len(seed_parts) == 1 and seed_parts[0].lstrip("-").isdigit():
                    return int(seed_parts[0])
                return None

            result_data = [
                {
                    "file": path,
                    "wave": "",
                    "status": status_int,
                    "create_time": int(create_time),
                    "env": env,
                    "prompt": metas.get("caption", ""),
                    "lyrics": metas.get("lyrics", ""),
                    "metas": {
                        **metas,
                        "prompt": rec_result.get("prompt", ""),
                        "lyrics": rec_result.get("lyrics", ""),
                        "seed": _seed_for(idx),
                        "bpm": metas.get("bpm"),
                        "duration": metas.get("duration"),
                        "genres": metas.get("genres", ""),
                        "keyscale": metas.get("keyscale", ""),
                        "timesignature": metas.get("timesignature", ""),
                    },
                }
                for idx, path in enumerate(audio_paths)
            ] if audio_paths else [{
                "file": "",
                "wave": "",
                "status": status_int,
                "create_time": int(create_time),
                "env": env,
                "prompt": metas.get("caption", ""),
                "lyrics": metas.get("lyrics", ""),
                "metas": {
                    **metas,
                    "prompt": rec_result.get("prompt", ""),
                    "lyrics": rec_result.get("lyrics", ""),
                    "bpm": metas.get("bpm"),
                    "duration": metas.get("duration"),
                    "genres": metas.get("genres", ""),
                    "keyscale": metas.get("keyscale", ""),
                    "timesignature": metas.get("timesignature", ""),
                },
            }]
    else:
        result_data = [{
            "file": "",
            "wave": "",
            "status": status_int,
            "create_time": int(create_time),
            "env": env,
            "prompt": "",
            "lyrics": "",
            "metas": {},
            "progress": float(rec_progress) if record else 0.0,
            "stage": rec_stage if record else "queued",
            "error": rec_error if rec_error else None,
        }]

    current_log = get_log_last_message() if status_int == 0 else rec_progress_text
    return {
        "task_id": task_id,
        "result": json.dumps(result_data, ensure_ascii=False),
        "status": status_int,
        "progress_text": current_log,
        "stage": rec_stage,
        "step": getattr(record, "step", 0),
        "total_steps": getattr(record, "total_steps", 0),
        "loss": getattr(record, "loss", None),
        "error": rec_error,
        **({"artifact": rec_result["artifact"]} if rec_status == "succeeded" and isinstance(rec_result, dict) and rec_result.get("artifact") else {}),
        **({"stems": rec_result["stems"]} if rec_status == "succeeded" and
            isinstance(rec_result, dict) and isinstance(rec_result.get("stems"), dict) else {}),
        **({"peaks": rec_result["peaks"]} if rec_status == "succeeded" and
            isinstance(rec_result, dict) and isinstance(rec_result.get("peaks"), dict) else {}),
    }


def collect_query_results(
    task_ids: Any,
    local_cache: Any,
    store: Any,
    map_status: Callable[[str], int],
    result_key_prefix: str,
    task_timeout_seconds: int,
    get_log_last_message: Callable[[], str],
) -> List[Dict[str, Any]]:
    """Collect legacy response items for each requested task ID.

    Args:
        task_ids: Parsed task ID payload to iterate with legacy behavior.
        local_cache: Cache object exposing ``get(key)``.
        store: In-memory store exposing ``get(task_id)``.
        map_status: Mapper from store status text to integer code.
        result_key_prefix: Prefix used for local-cache lookup keys.
        task_timeout_seconds: Timeout threshold for running cached jobs.
        get_log_last_message: Zero-arg callable returning current global log text.

    Returns:
        Ordered list of response items matching ``/query_result`` contract.
    """

    current_time = time.time()
    data_list = []
    for task_id in task_ids:
        record = store.get(task_id)
        if record:
            data_list.append(_build_store_result_payload(task_id, record, map_status, get_log_last_message))
            continue
        result_key = f"{result_key_prefix}{task_id}"
        if local_cache:
            data = local_cache.get(result_key)
            if data:
                data_list.append(
                    _build_running_result_payload(
                        task_id=task_id,
                        data=data,
                        current_time=current_time,
                        task_timeout_seconds=task_timeout_seconds,
                        get_log_last_message=get_log_last_message,
                    )
                )
                continue

        data_list.append({"task_id": task_id, "result": "[]", "status": 0})
    return data_list
