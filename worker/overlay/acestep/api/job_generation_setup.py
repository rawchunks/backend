"""Generation parameter/config assembly helpers for API job execution."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from acestep.inference import GenerationConfig, GenerationParams

_log = logging.getLogger(__name__)

# Sentinel value indicating the LM should auto-calculate duration from
# lyrics length and song structure.  Downstream handlers
# (``Text2MusicParams.__post_init__``, ``_prepare_generate_music_runtime``,
# and the LLM CoT phase) all recognise negative values as "auto".
_AUTO_DURATION_SENTINEL: float = -1.0


@dataclass
class GenerationExtras:
    """Overlay pass-through container preserving fields absent from base GenerationParams."""

    source_repaint_latents: Any = None
    retake_seed: Any = None
    retake_variance: float = 0.0
    flow_edit_morph: bool = False
    flow_edit_source_caption: str = ""
    flow_edit_source_lyrics: str = ""
    flow_edit_n_min: float = 0.0
    flow_edit_n_max: float = 1.0
    flow_edit_n_avg: int = 1
    audio_code_string: str = ""
    sections: Optional[list[dict[str, Any]]] = None
    midi_events: Optional[list[dict[str, Any]]] = None
    lego_context_track_ids: Optional[list[str]] = None
    music_layout: Optional[dict[str, Any]] = None


def _normalize_sections(raw_sections: Any) -> Optional[list[dict[str, Any]]]:
    if not raw_sections or not isinstance(raw_sections, (list, tuple)):
        return None
    normalized: list[dict[str, Any]] = []
    for item in raw_sections:
        if hasattr(item, "model_dump"):
            d = item.model_dump(by_alias=False)
        elif isinstance(item, dict):
            d = dict(item)
        else:
            continue
        label = str(d.get("label") or "section").strip()
        start_bar = int(d.get("start_bar") if d.get("start_bar") is not None else d.get("startBar", 0))
        end_bar = int(d.get("end_bar") if d.get("end_bar") is not None else d.get("endBar", max(1, start_bar + 1)))
        chords_raw = d.get("chords") or []
        chords = [str(c).strip() for c in chords_raw if str(c).strip()] if isinstance(chords_raw, (list, tuple)) else []
        tracks_raw = d.get("active_tracks") if d.get("active_tracks") is not None else (d.get("activeTracks") or [])
        active_tracks = [str(t).strip() for t in tracks_raw if str(t).strip()] if isinstance(tracks_raw, (list, tuple)) else []
        entry: dict[str, Any] = {
            "label": label,
            "start_bar": max(0, start_bar),
            "end_bar": max(start_bar + 1, end_bar),
            "chords": chords,
            "active_tracks": active_tracks,
        }
        start_sec = d.get("start_sec") if d.get("start_sec") is not None else d.get("startSec")
        end_sec = d.get("end_sec") if d.get("end_sec") is not None else d.get("endSec")
        if start_sec is not None:
            entry["start_sec"] = float(start_sec)
        if end_sec is not None:
            entry["end_sec"] = float(end_sec)
        normalized.append(entry)
    return normalized or None


def _normalize_midi_events(raw_events: Any) -> Optional[list[dict[str, Any]]]:
    if not raw_events or not isinstance(raw_events, (list, tuple)):
        return None
    normalized: list[dict[str, Any]] = []
    for item in raw_events:
        if hasattr(item, "model_dump"):
            d = item.model_dump(by_alias=False)
        elif isinstance(item, dict):
            d = dict(item)
        else:
            continue
        pitch_raw = d.get("pitch")
        start_raw = d.get("start_sec") if d.get("start_sec") is not None else d.get("startSec")
        end_raw = d.get("end_sec") if d.get("end_sec") is not None else d.get("endSec")
        if pitch_raw is None or start_raw is None or end_raw is None:
            continue
        start_s = max(0.0, float(start_raw))
        end_s = float(end_raw)
        if end_s <= start_s:
            continue
        pitch = max(0, min(127, int(pitch_raw)))
        velocity = max(0, min(127, int(d.get("velocity", 100))))
        channel = max(0, min(15, int(d.get("channel", 0))))
        role = str(d.get("track_role") or d.get("trackRole") or "melody").strip().lower() or "melody"
        normalized.append(
            {
                "pitch": pitch,
                "start_sec": start_s,
                "end_sec": end_s,
                "velocity": velocity,
                "channel": channel,
                "track_role": role,
            }
        )
    normalized.sort(key=lambda e: (e["start_sec"], e["pitch"]))
    return normalized or None


def build_music_layout_plan(
    sections: Optional[Sequence[dict[str, Any]]],
    *,
    midi_events: Optional[Sequence[dict[str, Any]]] = None,
    lego_context_track_ids: Optional[Sequence[str]] = None,
    audio_code_string: str = "",
    bpm: Any = None,
    key_scale: str = "",
    beats_per_bar: int = 4,
) -> Optional[dict[str, Any]]:
    """Build structured bar-aligned MusicLayout (arXiv:2608.09035) & MIDI-REPA (arXiv:2610.20967) plan.

    Produces structured tokens for the 5Hz-LM (preserving Qwen3-Embedding's 256-token caption budget)
    and exact time-span metadata for musical provenance without injecting untrained tensors into DiT latents.
    """
    sec_list = list(sections) if sections else []
    midi_list = list(midi_events) if midi_events else []
    lego_list = [str(t).strip() for t in (lego_context_track_ids or ()) if str(t).strip()]
    codes = str(audio_code_string or "").strip()
    if not (sec_list or midi_list or lego_list):
        return None

    bpm_val: Optional[float] = None
    if bpm is not None:
        try:
            parsed = float(bpm)
            if parsed > 0.0:
                bpm_val = parsed
        except (TypeError, ValueError):
            bpm_val = None
    sec_per_bar = (60.0 / bpm_val) * float(max(1, beats_per_bar)) if bpm_val else 2.0

    resolved_sections: list[dict[str, Any]] = []
    lm_section_tokens: list[str] = []
    for sec in sec_list:
        s_bar = int(sec.get("start_bar", 0))
        e_bar = max(s_bar + 1, int(sec.get("end_bar", s_bar + 1)))
        s_sec = float(sec["start_sec"]) if sec.get("start_sec") is not None else s_bar * sec_per_bar
        e_sec = float(sec["end_sec"]) if sec.get("end_sec") is not None else e_bar * sec_per_bar
        chords = [str(c).strip() for c in (sec.get("chords") or ()) if str(c).strip()]
        tracks = [str(t).strip() for t in (sec.get("active_tracks") or ()) if str(t).strip()]
        label = str(sec.get("label") or "section").strip()
        resolved_sections.append(
            {
                "label": label,
                "start_bar": s_bar,
                "end_bar": e_bar,
                "start_sec": round(s_sec, 4),
                "end_sec": round(e_sec, 4),
                "chords": chords,
                "active_tracks": tracks,
            }
        )
        token_parts = [f"{label} {s_bar}-{e_bar}"]
        if chords:
            token_parts.append("chords=" + ",".join(chords))
        if tracks:
            token_parts.append("tracks=" + ",".join(tracks))
        lm_section_tokens.append("[" + " | ".join(token_parts) + "]")

    if midi_list:
        unique_pcs = sorted({int(ev["pitch"]) % 12 for ev in midi_list})
        roles = sorted({str(ev.get("track_role") or "melody") for ev in midi_list})
        lm_section_tokens.append(
            f"[MIDI notes={len(midi_list)} pcs={','.join(str(p) for p in unique_pcs)} roles={','.join(roles)}]"
        )
    if lego_list:
        lm_section_tokens.append(f"[LegoContext {','.join(lego_list)}]")

    return {
        "sections": resolved_sections,
        "midi_events": midi_list,
        "lego_context_track_ids": lego_list,
        "audio_code_string": codes,
        "bpm": bpm_val,
        "key_scale": str(key_scale or "").strip(),
        "sec_per_bar": sec_per_bar,
        "lm_control_tokens": lm_section_tokens,
    }


def apply_layout_tokens_to_lyrics(lyrics: str, music_layout: Optional[dict[str, Any]]) -> str:
    """Inject compact MusicLayout structural markers into the 2048-token lyric/5Hz-LM channel without bloating caption."""
    if not music_layout:
        return lyrics
    tokens = music_layout.get("lm_control_tokens") or []
    if not tokens:
        return lyrics
    base = str(lyrics or "")
    missing = [tok for tok in tokens if tok not in base]
    if not missing:
        return base
    header = "\n".join(missing)
    return f"{header}\n{base}" if base.strip() else header


@dataclass
class GenerationSetup:
    """Prepared generation objects for a single API job."""

    params: GenerationParams
    config: GenerationConfig
    extras: GenerationExtras = field(default_factory=GenerationExtras)


def _resolve_instruction(
    *,
    req: Any,
    default_dit_instruction: str,
    task_instructions: dict[str, str],
) -> str:
    """Resolve task-specific instruction text for generation.

    Args:
        req: Request object with task_type and optional track fields.
        default_dit_instruction: Default instruction fallback.
        task_instructions: Task-type instruction templates.

    Returns:
        str: Instruction to pass to generation.
    """

    instruction_to_use = req.instruction
    should_resolve = (
        not instruction_to_use or not instruction_to_use.strip()
        or instruction_to_use == default_dit_instruction
    ) and req.task_type in task_instructions
    if should_resolve:
        raw_instruction = task_instructions[req.task_type]

        if req.task_type == "complete":
            if req.track_classes:
                classes_str = " | ".join([str(track).upper() for track in req.track_classes])
                instruction_to_use = raw_instruction.format(TRACK_CLASSES=classes_str)
            else:
                instruction_to_use = task_instructions.get("complete_default", raw_instruction)
        elif "{TRACK_NAME}" in raw_instruction:
            if req.track_name:
                instruction_to_use = raw_instruction.format(TRACK_NAME=req.track_name.upper())
            else:
                # Fall back to default instruction when track_name is missing
                # to avoid sending literal {TRACK_NAME} placeholder to the model
                default_key = f"{req.task_type}_default"
                instruction_to_use = task_instructions.get(default_key, raw_instruction)
        else:
            instruction_to_use = raw_instruction

    return instruction_to_use


def _resolve_generation_seeds(req: Any) -> Optional[list[int]]:
    """Resolve request seed input into GenerationConfig.seeds format.

    Args:
        req: Request object with use_random_seed and seed values.

    Returns:
        Optional[list[int]]: Seed list when explicit deterministic seeds are usable.
    """

    resolved_seeds = None
    if not req.use_random_seed and req.seed is not None:
        if isinstance(req.seed, int):
            if req.seed >= 0:
                resolved_seeds = [req.seed]
        elif isinstance(req.seed, str):
            resolved_seeds = []
            for value in req.seed.split(","):
                value = value.strip()
                if value and value != "-1":
                    try:
                        resolved_seeds.append(int(float(value)))
                    except (ValueError, TypeError) as exc:
                        _log.warning("[job_generation_setup] Ignoring non-numeric seed value %r: %s", value, exc)
            if not resolved_seeds:
                resolved_seeds = None
    return resolved_seeds


def build_generation_setup(
    *,
    req: Any,
    caption: str,
    global_caption: str = "",
    lyrics: str,
    bpm: Any,
    key_scale: Any,
    time_signature: Any,
    audio_duration: Any,
    thinking: bool,
    sample_mode: bool,
    format_has_duration: bool,
    use_cot_caption: bool,
    use_cot_language: bool,
    lm_top_k: int,
    lm_top_p: float,
    parse_timesteps: Callable[[Optional[str]], Optional[list[float]]],
    is_instrumental: Callable[[str], bool],
    default_dit_instruction: str,
    task_instructions: dict[str, str],
    store: Any = None,
    vocal_language: Optional[str] = None,
) -> GenerationSetup:
    """Build GenerationParams and GenerationConfig from request and prepared LLM inputs."""

    parsed_timesteps = parse_timesteps(req.timesteps)
    dcw_enabled = req.dcw_enabled
    instruction_to_use = _resolve_instruction(
        req=req,
        default_dit_instruction=default_dit_instruction,
        task_instructions=task_instructions,
    )
    enable_normalization = (
        True
        if getattr(req, "enable_normalization", None) is None
        else bool(req.enable_normalization)
    )

    sections_norm = _normalize_sections(getattr(req, "sections", None))
    midi_events_norm = _normalize_midi_events(getattr(req, "midi_events", None))
    raw_lego_ctx = getattr(req, "lego_context_track_ids", None)
    lego_ctx_ids = (
        [str(t).strip() for t in raw_lego_ctx if str(t).strip()]
        if isinstance(raw_lego_ctx, (list, tuple))
        else None
    ) or None
    audio_code_str = str(getattr(req, "audio_code_string", "") or "")
    music_layout = build_music_layout_plan(
        sections_norm,
        midi_events=midi_events_norm,
        lego_context_track_ids=lego_ctx_ids,
        audio_code_string=audio_code_str,
        bpm=bpm,
        key_scale=str(key_scale or ""),
    )
    # Keep Qwen3-Embedding caption strictly within its 256-token timbre/style budget;
    # route compact MusicLayout / MIDI-REPA structural cues via the 2048-token lyric/5Hz-LM channel
    # while keeping midi_events & sections as structured musical provenance.
    effective_lyrics = apply_layout_tokens_to_lyrics(lyrics, music_layout)
    req_instrumental = getattr(req, "instrumental", None)
    instrumental_flag = bool(req_instrumental) if req_instrumental is not None else is_instrumental(lyrics)

    params = GenerationParams(
        task_type=req.task_type,
        instruction=instruction_to_use,
        reference_audio=req.reference_audio_path,
        src_audio=req.src_audio_path,
        audio_codes=audio_code_str,
        caption=caption,
        global_caption=global_caption,
        lyrics=effective_lyrics,
        instrumental=instrumental_flag,
        vocal_language=(vocal_language if vocal_language is not None else req.vocal_language),
        bpm=bpm,
        keyscale=key_scale,
        timesignature=time_signature,
        duration=float(audio_duration) if (audio_duration is not None and float(audio_duration) > 0) else _AUTO_DURATION_SENTINEL,
        enable_normalization=enable_normalization,
        inference_steps=req.inference_steps,
        seed=req.seed,
        guidance_scale=req.guidance_scale,
        use_adg=req.use_adg,
        dcw_enabled=dcw_enabled,
        dcw_mode=req.dcw_mode,
        dcw_scaler=req.dcw_scaler,
        dcw_high_scaler=req.dcw_high_scaler,
        dcw_wavelet=req.dcw_wavelet,
        cfg_interval_start=req.cfg_interval_start,
        cfg_interval_end=req.cfg_interval_end,
        shift=req.shift,
        infer_method=req.infer_method,
        sampler_mode=getattr(req, "sampler_mode", "euler"),
        timesteps=parsed_timesteps,
        repainting_start=req.repainting_start,
        repainting_end=req.repainting_end if req.repainting_end else -1,
        chunk_mask_mode=(
            getattr(req, "chunk_mask_mode", None)
            or ("explicit" if req.task_type == "repaint" else "auto")
        ),
        repaint_latent_crossfade_frames=getattr(
            req, "repaint_latent_crossfade_frames", None,
        ),
        repaint_wav_crossfade_sec=getattr(
            req, "repaint_wav_crossfade_sec", 0.0,
        ),
        repaint_mode=getattr(req, "repaint_mode", "balanced"),
        repaint_strength=getattr(req, "repaint_strength", 0.5),
        audio_cover_strength=req.audio_cover_strength,
        cover_noise_strength=req.cover_noise_strength,
        thinking=thinking,
        lm_temperature=req.lm_temperature,
        lm_cfg_scale=req.lm_cfg_scale,
        lm_top_k=lm_top_k,
        lm_top_p=lm_top_p,
        lm_negative_prompt=req.lm_negative_prompt,
        use_cot_metas=not sample_mode,
        use_cot_caption=use_cot_caption,
        use_cot_language=use_cot_language,
        use_constrained_decoding=bool(getattr(req, "constrained_decoding", True)),
    )

    raw_latents = getattr(req, "source_repaint_latents", None)
    resolved_latents: Any = raw_latents
    if isinstance(raw_latents, str) and raw_latents.strip():
        from acestep.core.generation.handler.io_audio import resolve_latent_source

        loaded_latents = resolve_latent_source(raw_latents, store=store)
        if loaded_latents is not None:
            resolved_latents = loaded_latents

    extras = GenerationExtras(
        source_repaint_latents=resolved_latents,
        retake_seed=getattr(req, "retake_seed", None),
        retake_variance=float(getattr(req, "retake_variance", 0.0) or 0.0),
        flow_edit_morph=bool(getattr(req, "flow_edit_morph", False)),
        flow_edit_source_caption=getattr(req, "flow_edit_source_caption", "") or "",
        flow_edit_source_lyrics=getattr(req, "flow_edit_source_lyrics", "") or "",
        flow_edit_n_min=float(getattr(req, "flow_edit_n_min", 0.0) or 0.0),
        flow_edit_n_max=float(getattr(req, "flow_edit_n_max", 1.0) if getattr(req, "flow_edit_n_max", None) is not None else 1.0),
        flow_edit_n_avg=int(getattr(req, "flow_edit_n_avg", 1) or 1),
        audio_code_string=audio_code_str,
        sections=sections_norm,
        midi_events=midi_events_norm,
        lego_context_track_ids=lego_ctx_ids,
        music_layout=music_layout,
    )
    setattr(params, "extras", extras)
    for field_name, field_value in (
        ("source_repaint_latents", extras.source_repaint_latents),
        ("retake_seed", extras.retake_seed),
        ("retake_variance", extras.retake_variance),
        ("flow_edit_morph", extras.flow_edit_morph),
        ("flow_edit_source_caption", extras.flow_edit_source_caption),
        ("flow_edit_source_lyrics", extras.flow_edit_source_lyrics),
        ("flow_edit_n_min", extras.flow_edit_n_min),
        ("flow_edit_n_max", extras.flow_edit_n_max),
        ("flow_edit_n_avg", extras.flow_edit_n_avg),
        ("audio_code_string", extras.audio_code_string),
        ("sections", extras.sections),
        ("midi_events", extras.midi_events),
        ("lego_context_track_ids", extras.lego_context_track_ids),
        ("music_layout", extras.music_layout),
    ):
        if field_value is not None:
            setattr(params, field_name, field_value)

    raw_batch = req.batch_size if req.batch_size is not None else 2
    batch_size = max(1, min(4, int(raw_batch)))
    config = GenerationConfig(
        batch_size=batch_size,
        allow_lm_batch=req.allow_lm_batch,
        use_random_seed=req.use_random_seed,
        seeds=_resolve_generation_seeds(req),
        audio_format=req.audio_format,
        constrained_decoding_debug=req.constrained_decoding_debug,
    )

    return GenerationSetup(params=params, config=config, extras=extras)
