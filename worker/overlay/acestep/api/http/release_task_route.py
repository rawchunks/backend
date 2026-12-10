"""Legacy task submission with atomic durable admission."""
from __future__ import annotations
import os
import sys
import asyncio
from typing import Optional
from fastapi import Header,HTTPException,Request
from pydantic import ValidationError
from acestep.api.http.query_result_service import _build_store_result_payload
from acestep.api.http.release_task_request_parser import parse_release_task_request
from acestep.api.jobs.durable import QueueFull
from acestep.api.media import cache_audio_file
from acestep.api.worker_runtime import run_job_http_wait


def _wait_status_int(status: str) -> int:
    return {"queued": 0, "running": 0, "succeeded": 1, "failed": 2}.get(str(status or "").lower(), 0)

def register_release_task_route(app,verify_token_from_request,wrap_response,store,request_parser_cls,
        request_model_cls,validate_audio_path,save_upload_to_temp,upload_file_type,default_dit_instruction,
        lm_default_temperature,lm_default_cfg_scale,lm_default_top_p):
    @app.post('/release_task')
    async def create_music_generate_job(request:Request,authorization:Optional[str]=Header(None),
            idempotency_key:Optional[str]=Header(None)):
        try:
            req,temp_files=await parse_release_task_request(request=request,authorization=authorization,
                verify_token_from_request=verify_token_from_request,request_parser_cls=request_parser_cls,
                request_model_cls=request_model_cls,validate_audio_path=validate_audio_path,
                save_upload_to_temp=save_upload_to_temp,upload_file_type=upload_file_type,
                default_dit_instruction=default_dit_instruction,lm_default_temperature=lm_default_temperature,
                lm_default_cfg_scale=lm_default_cfg_scale,lm_default_top_p=lm_default_top_p)
        except ValidationError as exc:
            raise HTTPException(400, str(exc)) from exc
        for p in temp_files:
            await asyncio.to_thread(cache_audio_file, store, p)
        try:
            record,position=await asyncio.to_thread(
                app.state.job_queue.admit,req,temp_files=temp_files,job_id=idempotency_key)
        except BaseException as exc:
            # A transport failure may follow a committed Lua admission. Keep
            # inputs unless rejection is known, so a recovered job can read them.
            if not isinstance(exc,(QueueFull,ValueError,asyncio.CancelledError)):
                raise
            for path in temp_files:
                try: os.remove(path)
                except FileNotFoundError: pass
                except OSError as rm_exc:
                    print(f'[ReleaseTask] Failed to remove temp file {path}: {rm_exc}', file=sys.stderr)
            if isinstance(exc,QueueFull): raise HTTPException(429,'Server busy: queue is full') from exc
            if isinstance(exc,ValueError): raise HTTPException(409,str(exc)) from exc
            raise
        return wrap_response({'task_id':record.job_id,'status':record.status,'queue_position':position})

    @app.post('/wait')
    @app.post('/v1/wait')
    async def wait_for_task(request:Request,authorization:Optional[str]=Header(None)):
        try:
            body=await request.json()
        except Exception:
            body={}
        verify_token_from_request(body if isinstance(body,dict) else {},authorization)
        task_id=str((body if isinstance(body,dict) else {}).get('task_id') or '').strip()
        if not task_id:
            raise HTTPException(400,'task_id is required')
        timeout_sec=float(os.environ.get('ACESTEP_WAIT_TIMEOUT_SEC','540.0'))
        try:
            record,timed_out=await run_job_http_wait(app.state,store,task_id,timeout_sec)
        except RuntimeError as exc:
            raise HTTPException(404,'Unknown task') from exc
        if timed_out:
            return wrap_response({
                'task_id': task_id,
                'status': record.status if record else 'running',
                'timed_out': True,
            })
        payload = {
            'task_id': task_id,
            'status': record.status if record else 'failed',
            'timed_out': False,
        }
        if record is not None:
            payload['item'] = _build_store_result_payload(
                task_id,
                record,
                _wait_status_int,
                lambda: getattr(record, 'progress_text', '') or '',
            )
        return wrap_response(payload)
