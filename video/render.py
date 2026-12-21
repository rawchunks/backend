from __future__ import annotations

import base64
import hashlib
import json
import logging
import random
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from ltx_pipelines.utils.helpers import snap_frames_to_grid

import config
import engine as eng
import fleet
import media
import mp4
import stream
import upscale
from schemas import EditRequest, GenerateRequest, Shot, StanzaRequest, UpscaleRequest

logger = logging.getLogger("rawchunks.video.render")

router = APIRouter()


def _resolve_video_dims(
    tier: str,
    *,
    aspect: str | None,
    width: int | None,
    height: int | None,
    num_frames: int,
) -> tuple[int, int]:
    try:
        return config.resolve_dimensions(
            tier,
            aspect=aspect,
            width=width,
            height=height,
            num_frames=num_frames,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _materialize_shot_spec(
    tmp: Path,
    *,
    shot: Shot,
    shot_id: str,
    prefix: str,
    fps: float,
    out_path: Path,
    shared_refs: dict[str, Path] | None = None,
    carry_video_b64: str | None = None,
    carry_from_prev: bool = False,
    allow_prev_carry: bool = False,
    exact_cut_frame_idx: int | None = None,
    resolve_embed: bool = True,
) -> tuple[dict[str, Any], int, int, bool, int]:
    seed = shot.seed if shot.seed is not None else random.randint(1, 2_147_483_647)
    num_frames = snap_frames_to_grid(shot.num_frames)
    start_img = stream.materialize_input(tmp, f"{prefix}_start.jpg", shot.start_image_url, shot.start_image_b64)
    end_img = stream.materialize_input(tmp, f"{prefix}_end.jpg", shot.end_image_url, shot.end_image_b64)
    ref_guides = stream.materialize_ref_guides(tmp, prefix, shot.ref_guides, shared_refs)
    raw_audio = stream.materialize_input(tmp, f"{prefix}_audio.bin", shot.audio_url, shot.audio_b64)
    carry_mp4 = (
        stream.materialize_input(tmp, f"{prefix}_carry.mp4", None, carry_video_b64)
        if (carry_video_b64 and start_img is None)
        else None
    )

    carry_est = (
        shot.carry_frames
        if (carry_mp4 is not None or (carry_from_prev and start_img is None and allow_prev_carry))
        else 0
    )
    total_est = snap_frames_to_grid(carry_est + num_frames)
    audio_path = (
        media.pad_audio_to_duration(raw_audio, tmp / f"{prefix}_audio_pad.wav", total_est / fps)
        if raw_audio is not None
        else None
    )

    spec: dict[str, Any] = {
        "shot_id": shot_id,
        "seed": seed,
        "num_frames": num_frames,
        "sampler": shot.sampler,
        "num_steps": shot.num_steps,
        "hq_dev": shot.hq_dev,
        "lip_sync": shot.lip_sync,
        "start_img": str(start_img) if start_img else None,
        "start_strength": shot.start_strength,
        "end_img": str(end_img) if end_img else None,
        "end_frame_idx": shot.end_frame_idx,
        "end_strength": shot.end_strength,
        "ref_guides": ref_guides,
        "carry_frames": shot.carry_frames,
        "audio_path": str(audio_path) if audio_path else None,
        "audio_start_sec": shot.audio_start_sec,
        "use_generated_keyframes": shot.use_generated_keyframes,
        "out_path": str(out_path),
    }
    if resolve_embed:
        raw_emb = eng.ensure_prompt_embed_raw(shot.prompt_embeds_b64, shot.prompt_embed_id, shot.prompt)
        if isinstance(raw_emb, bytes):
            spec["prompt_embeds_bytes"] = raw_emb
        else:
            spec["prompt_embeds_b64"] = raw_emb
    else:
        spec["prompt_embeds_b64"] = shot.prompt_embeds_b64
        spec["prompt_embed_id"] = shot.prompt_embed_id
        spec["prompt"] = shot.prompt
    if carry_mp4 is not None:
        spec["carry_mp4"] = str(carry_mp4)
    elif carry_video_b64 is not None or not allow_prev_carry:
        spec["carry_mp4"] = None
    if carry_from_prev:
        spec["carry_from_prev"] = True
    if exact_cut_frame_idx is not None:
        spec["exact_cut_frame_idx"] = exact_cut_frame_idx
    return spec, seed, num_frames, bool(start_img), len(ref_guides)


def _load_source_video(
    tmp: Path,
    video_url: str | None = None,
    video_b64: str | None = None,
) -> tuple[Path, Any, float]:
    src_raw = stream.materialize_input(tmp, "source.mp4", video_url, video_b64)
    if not src_raw:
        raise HTTPException(status_code=400, detail="Missing source video")
    meta = mp4.get_videostream_metadata(str(src_raw))
    fps = float(meta.fps or 24.0)
    if round(fps) not in config.ALLOWED_FPS:
        fps = 24.0
    return src_raw, meta, fps


def _execute_generate_local(
    req: GenerateRequest,
    request_id: str,
    cancel_event: threading.Event,
) -> Response:
    eng.engine._ensure_base_loaded()
    t0 = time.monotonic()
    fps = stream.validate_fps(req.fps)
    width, height = _resolve_video_dims(
        req.tier,
        aspect=req.aspect,
        width=req.width,
        height=req.height,
        num_frames=snap_frames_to_grid(req.num_frames),
    )
    eng.engine.ensure_job_weights(needs_hq_dev=req.hq_dev, needs_conv_vae=(req.tier == "draft"))

    with tempfile.TemporaryDirectory(prefix="ltx-gen-") as td:
        tmp = Path(td)
        out_path = tmp / "out.mp4"
        shot_spec, seed, num_frames, has_start, ref_count = _materialize_shot_spec(
            tmp,
            shot=req,
            shot_id=request_id,
            prefix="gen",
            fps=fps,
            out_path=out_path,
            carry_video_b64=req.carry_video_b64,
        )
        neg_override = req.neg_prompt_embeds_b64 or (
            None if eng.engine.has_resident_neg_embeds() else eng.engine.ensure_neg_embeds_b64()
        )
        job_spec = {
            "tier": req.tier,
            "aspect": req.aspect,
            "width": width,
            "height": height,
            "fps": fps,
            "neg_prompt_embeds_b64": neg_override,
            "shots": [shot_spec],
        }
        shot_ev: dict[str, Any] | None = None
        for ev in eng.engine.run_stream_job(
            kind="stanza",
            job=job_spec,
            request_id=request_id,
            job_id=req.job_id,
            song_id=req.song_id,
            cancel_event=cancel_event,
        ):
            if ev.get("type") == "shot":
                shot_ev = ev

        if not out_path.exists():
            raise HTTPException(status_code=500, detail="Render completed without output file")
        mp4 = out_path.read_bytes()
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.info(
            "generate[%s] tier=%s sampler=%s steps=%s %dx%d frames=%d start=%s refs=%d lip=%s elapsed=%dms gpu_ms=%s bytes=%d",
            config.WORKER_ROLE, req.tier, req.sampler or config.DEFAULT_SAMPLER, req.num_steps or "auto",
            width, height, num_frames, has_start, ref_count, req.lip_sync, elapsed_ms,
            shot_ev.get("render_ms") if shot_ev else None, len(mp4),
        )
        return stream.mp4_response(mp4, render_ms=elapsed_ms, seed=seed, frames=num_frames, width=width, height=height)


@router.post("/generate", dependencies=[Depends(stream.require_auth)])
async def generate(
    request: Request,
    req: GenerateRequest,
    authorization: str | None = Header(default=None),
    x_internal_direct: str | None = Header(default=None),
) -> Response:
    def _prepare_burst_payload(req_id: str) -> dict[str, Any]:
        payload = req.model_dump()
        payload["request_id"] = req_id
        if not payload.get("prompt_embeds_b64"):
            eid = payload.get("prompt_embed_id")
            if not (eid and eng.embed_cache.has(eid)):
                prompt_text = payload.get("prompt")
                if not prompt_text or not str(prompt_text).strip():
                    raise HTTPException(status_code=400, detail="Either prompt or prompt_embeds_b64 is required")
                embed_ids, _hits = eng.ensure_prompt_embeds_batch([str(prompt_text)])
                eid = embed_ids[0]
            payload["prompt_embed_id"] = eid
            payload["prompt_embeds_b64"] = None
        return payload

    return await stream.run_dispatched_mp4(
        request=request,
        req=req,
        req_prefix="req",
        burst_path="/generate",
        prefer_burst=True,
        read_timeout=540.0,
        authorization=authorization,
        x_internal_direct=x_internal_direct,
        prepare_burst_payload=_prepare_burst_payload,
        run_local=lambda req_id, cancel_ev: _execute_generate_local(req, req_id, cancel_ev),
    )


def _execute_stanza_local_stream(
    req: StanzaRequest,
    request_id: str,
    cancel_event: threading.Event,
) -> Iterator[bytes]:
    eng.engine._ensure_base_loaded()
    fps = stream.validate_fps(req.fps)
    max_frames = max(snap_frames_to_grid(sh.num_frames) for sh in req.shots)
    width, height = _resolve_video_dims(
        req.tier,
        aspect=req.aspect,
        width=req.width,
        height=req.height,
        num_frames=max_frames,
    )
    eng.engine.ensure_job_weights(needs_hq_dev=any(sh.hq_dev for sh in req.shots), needs_conv_vae=(req.tier == "draft"))

    with tempfile.TemporaryDirectory(prefix="ltx-stanza-") as td:
        tmp = Path(td)
        shared_refs: dict[str, Path] = {}
        for ref_id, b64 in req.ref_images_b64.items():
            safe_name = hashlib.sha256(ref_id.encode("utf-8")).hexdigest()[:12]
            p = stream.materialize_input(tmp, f"shared_{safe_name}.jpg", None, b64)
            if p is not None:
                shared_refs[ref_id] = p

        lazy_embed = eng.engine.mgpu is None
        if lazy_embed and config.WORKER_ROLE != "all":
            eng.prefetch_anchor_embeds(
                [sh.prompt_embed_id for sh in req.shots if sh.prompt_embed_id and not sh.prompt_embeds_b64]
            )

        shot_specs: list[dict[str, Any]] = []
        for idx, sh in enumerate(req.shots):
            if cancel_event.is_set():
                yield (json.dumps({"type": "cancelled"}) + "\n").encode("utf-8")
                return
            spec, *_rest = _materialize_shot_spec(
                tmp,
                shot=sh,
                shot_id=sh.shot_id,
                prefix=f"s{idx}",
                fps=fps,
                out_path=tmp / f"shot_{idx}.mp4",
                shared_refs=shared_refs,
                carry_from_prev=sh.carry_from_prev,
                allow_prev_carry=idx > 0,
                exact_cut_frame_idx=sh.exact_cut_frame_idx,
                resolve_embed=not lazy_embed,
            )
            shot_specs.append(spec)

        neg_override = req.neg_prompt_embeds_b64 or (
            None if eng.engine.has_resident_neg_embeds() else eng.engine.ensure_neg_embeds_b64()
        )
        job_spec = {
            "tier": req.tier,
            "aspect": req.aspect,
            "width": width,
            "height": height,
            "fps": fps,
            "neg_prompt_embeds_b64": neg_override,
            "shared_refs": {k: str(v) for k, v in shared_refs.items()},
            "shots": shot_specs,
        }
        try:
            for ev in eng.engine.run_stream_job(
                kind="stanza",
                job=job_spec,
                request_id=request_id,
                job_id=req.job_id,
                song_id=req.song_id,
                cancel_event=cancel_event,
            ):
                et = ev.get("type")
                if et == "started":
                    yield (json.dumps({"type": "started", "shot_id": ev["shot_id"], "worker": config.WORKER_ROLE}) + "\n").encode("utf-8")
                elif et == "shot":
                    mp4_bytes = Path(ev["out_path"]).read_bytes()
                    logger.info(
                        "stanza[%s] shot=%s %dx%d frames=%d carry=%d elapsed=%dms bytes=%d",
                        config.WORKER_ROLE, ev["shot_id"], width, height, ev["frames"], ev["carry_frames"], ev["render_ms"], len(mp4_bytes),
                    )
                    out_ev = {
                        "type": "shot",
                        "shot_id": ev["shot_id"],
                        "seed": ev["seed"],
                        "frames": ev["frames"],
                        "carry_frames": ev["carry_frames"],
                        "render_ms": ev["render_ms"],
                        "mp4_b64": base64.b64encode(mp4_bytes).decode("ascii"),
                    }
                    yield (json.dumps(out_ev) + "\n").encode("utf-8")
                elif et == "done":
                    yield (json.dumps({"type": "done", "count": ev["count"]}) + "\n").encode("utf-8")
        except HTTPException as exc:
            if exc.status_code == 499:
                yield (json.dumps({"type": "cancelled"}) + "\n").encode("utf-8")
                return
            yield (json.dumps({"type": "error", "message": str(exc.detail)[:300]}) + "\n").encode("utf-8")
        except Exception as exc:
            logger.exception("stanza[%s] failed", config.WORKER_ROLE)
            yield (json.dumps({"type": "error", "message": str(exc)[:300]}) + "\n").encode("utf-8")


@router.post("/generate-stanza", dependencies=[Depends(stream.require_auth)])
async def generate_stanza(
    request: Request,
    req: StanzaRequest,
    authorization: str | None = Header(default=None),
    x_internal_direct: str | None = Header(default=None),
) -> StreamingResponse:
    stream.check_auth(authorization)
    req_id = req.request_id or f"stanza-{uuid.uuid4().hex[:12]}"
    cancel_ev = eng.cancellation_registry.register(req_id, req.job_id, req.song_id)
    assigned_burst_ip: list[str | None] = [None]

    def _producer(enqueue, client_gone_ev: threading.Event) -> None:
        target: Literal["burst", "anchor"] | None = None
        ip: str | None = None
        try:
            if config.WORKER_ROLE == "all" and config.BURST_HEADLESS_HOST and x_internal_direct != "1":
                if not enqueue((json.dumps({"type": "queued", "job_id": req.job_id}) + "\n").encode("utf-8")):
                    return
                target, ip = fleet.fleet_dispatcher.acquire(prefer_burst=True, cancel_event=cancel_ev)
                if target == "burst" and ip:
                    assigned_burst_ip[0] = ip
                    payload = req.model_dump()
                    payload["request_id"] = req_id
                    missing_idx: list[int] = []
                    for i, s in enumerate(payload["shots"]):
                        if s.get("prompt_embeds_b64"):
                            continue
                        eid = s.get("prompt_embed_id")
                        if eid and eng.embed_cache.has(eid):
                            s["prompt_embed_id"] = eid
                            s["prompt_embeds_b64"] = None
                            continue
                        prompt_text = s.get("prompt")
                        if prompt_text:
                            cand_eid = eng.embed_cache.key_for_prompt(prompt_text)
                            if eng.embed_cache.has(cand_eid):
                                s["prompt_embed_id"] = cand_eid
                                s["prompt_embeds_b64"] = None
                            else:
                                missing_idx.append(i)
                    if missing_idx:
                        miss_prompts = [payload["shots"][i]["prompt"] for i in missing_idx]
                        embed_ids, _hits = eng.ensure_prompt_embeds_batch(miss_prompts)
                        for i, eid in zip(missing_idx, embed_ids, strict=True):
                            payload["shots"][i]["prompt_embed_id"] = eid
                            payload["shots"][i]["prompt_embeds_b64"] = None
                    if cancel_ev.is_set() or client_gone_ev.is_set():
                        enqueue((json.dumps({"type": "cancelled"}) + "\n").encode("utf-8"))
                        return
                    with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=540.0, write=120.0, pool=10.0)) as cli:
                        with cli.stream(
                            "POST",
                            f"http://{ip}:{config.BURST_PORT}/generate-stanza",
                            json=payload,
                            headers=fleet.forward_headers(authorization),
                        ) as resp:
                            if resp.status_code >= 400:
                                body = resp.read().decode("utf-8", errors="ignore")[:300]
                                enqueue((json.dumps({"type": "error", "message": body}) + "\n").encode("utf-8"))
                                return
                            for chunk in resp.iter_bytes():
                                if client_gone_ev.is_set() or (chunk and not enqueue(chunk)):
                                    return
                    return

            for chunk in _execute_stanza_local_stream(req, req_id, cancel_ev):
                if client_gone_ev.is_set() or not enqueue(chunk):
                    return
        except HTTPException as exc:
            if exc.status_code == 499:
                enqueue((json.dumps({"type": "cancelled"}) + "\n").encode("utf-8"))
            else:
                enqueue((json.dumps({"type": "error", "message": str(exc.detail)[:300]}) + "\n").encode("utf-8"))
        except Exception as exc:
            logger.exception("stanza producer failed target=%s ip=%s", target, ip)
            enqueue((json.dumps({"type": "error", "message": str(exc)[:300]}) + "\n").encode("utf-8"))
        finally:
            if target is not None:
                fleet.fleet_dispatcher.release(target, ip)

    def _cancel() -> None:
        eng.cancellation_registry.cancel(request_id=req_id)
        if assigned_burst_ip[0]:
            fleet.fanout_burst_cancel({"request_id": req_id}, authorization, target_ip=assigned_burst_ip[0])

    return stream.ndjson_response(
        request=request,
        req_id=req_id,
        cancel_ev=cancel_ev,
        maxsize=32,
        thread_name=None,
        producer=_producer,
        on_cancel=_cancel,
        on_disconnect=lambda: (logger.info("client disconnected -> cancelling req=%s burst_ip=%s", req_id, assigned_burst_ip[0]), _cancel()),
    )


def _execute_edit_local(req: EditRequest, request_id: str, cancel_event: threading.Event) -> Response:
    eng.engine._ensure_base_loaded()
    t0 = time.monotonic()
    seed = req.seed if req.seed is not None else random.randint(1, 2_147_483_647)
    eng.engine.ensure_job_weights(
        needs_conv_vae=(req.tier == "draft"),
        lora_key=None if req.edit_kind == "retake" else req.edit_kind,
    )

    with tempfile.TemporaryDirectory(prefix="ltx-edit-") as td:
        tmp = Path(td)
        src_raw, meta, fps = _load_source_video(tmp, req.video_url, req.video_b64)
        num_frames = snap_frames_to_grid(max(49, min(361, int(meta.frames or 121))))
        width, height = _resolve_video_dims(
            req.tier,
            aspect=req.aspect,
            width=req.width,
            height=req.height,
            num_frames=num_frames,
        )
        clip_sec = num_frames / fps
        out_path = tmp / "edited.mp4"
        prompt_emb = eng.ensure_prompt_embed_b64(req.prompt_embeds_b64, None, req.prompt)

        job_spec: dict[str, Any] = {
            "edit_kind": req.edit_kind,
            "tier": req.tier,
            "aspect": req.aspect,
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "fps": fps,
            "seed": seed,
            "prompt": req.prompt,
            "prompt_embeds_b64": prompt_emb,
            "src_raw": str(src_raw),
            "out_path": str(out_path),
            "regenerate_audio": req.regenerate_audio,
            "conditioning_strength": req.conditioning_strength,
        }

        if req.edit_kind == "retake":
            grid_step = 8.0 / fps
            min_context = min(1.0, max(grid_step * 2, clip_sec * 0.25))
            st = max(0.0, float(req.start_time if req.start_time is not None else min_context))
            et = float(req.end_time if req.end_time is not None else clip_sec)
            if st < min_context and et > clip_sec - min_context:
                st = min_context
            st = round(st / grid_step) * grid_step
            et = round(max(st + grid_step * 2, min(clip_sec, et)) / grid_step) * grid_step
            et = min(clip_sec, max(st + grid_step, et))
            job_spec["start_time"] = st
            job_spec["end_time"] = et
        else:
            norm_src = media.prepare_source_video(src_raw, tmp / "norm.mp4", width, height, num_frames, fps)
            job_spec["norm_src"] = str(norm_src)
            raw_audio = stream.materialize_input(tmp, "audio.bin", req.audio_url, req.audio_b64)
            audio_path: Path | None = None
            if raw_audio is not None:
                audio_path = media.pad_audio_to_duration(raw_audio, tmp / "audio_padded.wav", clip_sec)
            elif media.has_audio_stream(norm_src):
                audio_path = media.pad_audio_to_duration(norm_src, tmp / "src_audio.wav", clip_sec)
            job_spec["audio_path"] = str(audio_path) if audio_path else None

            if req.mask_url or req.mask_b64:
                mask_src = stream.materialize_input(tmp, "mask.png", req.mask_url, req.mask_b64)
                if mask_src:
                    job_spec["mask_mp4"] = str(media.prepare_mask_video(mask_src, tmp / "mask.mp4", width // 2, height // 2, num_frames, fps))

        for _ in eng.engine.run_stream_job(
            kind="edit",
            job=job_spec,
            request_id=request_id,
            job_id=req.job_id,
            song_id=req.song_id,
            cancel_event=cancel_event,
        ):
            pass

        mp4 = out_path.read_bytes()
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.info("edit kind=%s tier=%s elapsed=%dms bytes=%d", req.edit_kind, req.tier, elapsed_ms, len(mp4))
        return stream.mp4_response(mp4, render_ms=elapsed_ms, seed=seed, frames=num_frames, width=width, height=height)


@router.post("/edit", dependencies=[Depends(stream.require_auth)])
async def edit_clip(
    request: Request,
    req: EditRequest,
    authorization: str | None = Header(default=None),
    x_internal_direct: str | None = Header(default=None),
) -> Response:
    def _prepare_burst_payload(req_id: str) -> dict[str, Any]:
        payload = req.model_dump()
        payload["request_id"] = req_id
        payload["prompt_embeds_b64"] = eng.ensure_prompt_embed_b64(req.prompt_embeds_b64, None, req.prompt)
        return payload

    return await stream.run_dispatched_mp4(
        request=request,
        req=req,
        req_prefix="edit",
        burst_path="/edit",
        prefer_burst=True,
        read_timeout=600.0,
        authorization=authorization,
        x_internal_direct=x_internal_direct,
        prepare_burst_payload=_prepare_burst_payload,
        run_local=lambda req_id, cancel_ev: _execute_edit_local(req, req_id, cancel_ev),
    )


def _execute_upscale_local(req: UpscaleRequest, request_id: str, cancel_event: threading.Event) -> Response:
    eng.engine._ensure_base_loaded()
    t0 = time.monotonic()
    seed = req.seed if req.seed is not None else random.randint(1, 2_147_483_647)

    with tempfile.TemporaryDirectory(prefix="ltx-up-") as td:
        tmp = Path(td)
        src_raw, meta, fps = _load_source_video(tmp, req.video_url, req.video_b64)
        width, height = upscale.resolve_target_dimensions(int(meta.width), int(meta.height), req.target)
        out_path = tmp / "upscaled.mp4"
        done_ev: dict[str, Any] = {}

        for ev in eng.engine.run_stream_job(
            kind="upscale",
            job={
                "target": req.target,
                "width": width,
                "height": height,
                "fps": fps,
                "seed": seed,
                "src_path": str(src_raw),
                "out_path": str(out_path),
            },
            request_id=request_id,
            job_id=req.job_id,
            song_id=req.song_id,
            cancel_event=cancel_event,
        ):
            if ev.get("type") == "done":
                done_ev = ev

        mp4 = out_path.read_bytes()
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        total_frames = int(done_ev.get("frames") or meta.frames or 0)
        out_w = int(done_ev.get("width") or width)
        out_h = int(done_ev.get("height") or height)
        logger.info("upscale[sr] target=%s %dx%d frames=%d elapsed=%dms bytes=%d", req.target, out_w, out_h, total_frames, elapsed_ms, len(mp4))
        return stream.mp4_response(mp4, render_ms=elapsed_ms, seed=seed, frames=total_frames, width=out_w, height=out_h)


@router.post("/upscale", dependencies=[Depends(stream.require_auth)])
async def upscale_clip(
    request: Request,
    req: UpscaleRequest,
    authorization: str | None = Header(default=None),
    x_internal_direct: str | None = Header(default=None),
) -> Response:
    return await stream.run_dispatched_mp4(
        request=request,
        req=req,
        req_prefix="up",
        burst_path="/upscale",
        prefer_burst=True,
        read_timeout=900.0,
        authorization=authorization,
        x_internal_direct=x_internal_direct,
        prepare_burst_payload=lambda req_id: {**req.model_dump(), "request_id": req_id},
        run_local=lambda req_id, cancel_ev: _execute_upscale_local(req, req_id, cancel_ev),
    )
