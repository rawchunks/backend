"""Helpers for building release-task request models from parsed inputs."""

from __future__ import annotations

import json
from typing import Any, Optional


def build_generate_music_request(
    parser: Any,
    request_model_cls: Any,
    default_dit_instruction: str,
    lm_default_temperature: float,
    lm_default_cfg_scale: float,
    lm_default_top_p: float,
    **overrides: Any,
) -> Any:
    """Build request-model payload for ``/release_task``.

    Args:
        parser: Request parser exposing ``str``, ``bool``, ``int``, ``float``, and ``get``.
        request_model_cls: Request model class (for example ``GenerateMusicRequest``).
        default_dit_instruction: Default DiT instruction string.
        lm_default_temperature: Default LM temperature value.
        lm_default_cfg_scale: Default LM CFG scale value.
        lm_default_top_p: Default LM top-p value.
        **overrides: Optional explicit field overrides for parsed values.

    Returns:
        Instantiated request model object.
    """

    reference_audio = overrides.pop("reference_audio_path", None) or parser.str("reference_audio_path") or None
    src_audio = overrides.pop("src_audio_path", None) or parser.str("src_audio_path") or None
    src_audio_local = overrides.pop("src_audio_local_path", None) or parser.str("src_audio_local_path") or None

    track_classes = parser.get("track_classes")
    if track_classes is not None and isinstance(track_classes, str):
        track_classes = [track_classes]

    sections = parser.get("sections")
    if isinstance(sections, str) and sections.strip():
        try:
            sections = json.loads(sections)
        except Exception:
            sections = None
    midi_events = parser.get("midi_events")
    if isinstance(midi_events, str) and midi_events.strip():
        try:
            midi_events = json.loads(midi_events)
        except Exception:
            midi_events = None
    lego_context_track_ids = parser.get("lego_context_track_ids")
    if isinstance(lego_context_track_ids, str) and lego_context_track_ids.strip():
        try:
            parsed_ids = json.loads(lego_context_track_ids)
            lego_context_track_ids = parsed_ids if isinstance(parsed_ids, list) else [lego_context_track_ids]
        except Exception:
            lego_context_track_ids = [s.strip() for s in lego_context_track_ids.split(",") if s.strip()]

    raw_seed = parser.get("seed", -1)
    raw_use_random_seed = parser.get("use_random_seed")
    if raw_use_random_seed is None:
        has_explicit_seed = (
            (isinstance(raw_seed, int) and not isinstance(raw_seed, bool) and raw_seed >= 0)
            or (isinstance(raw_seed, str) and raw_seed.strip() not in ("", "-1"))
        )
        use_random_seed = not has_explicit_seed
    else:
        use_random_seed = parser.bool("use_random_seed", True)

    thinking_flag = parser.bool("thinking")
    default_dcw_scaler = 0.02 if thinking_flag else 0.05
    default_dcw_high_scaler = 0.06 if thinking_flag else 0.02

    payload = dict(
        prompt=parser.str("prompt"),
        global_caption=parser.str("global_caption"),
        lyrics=parser.str("lyrics"),
        instrumental=(None if parser.get("instrumental") is None else parser.bool("instrumental")),
        thinking=thinking_flag,
        analysis_only=parser.bool("analysis_only"),
        full_analysis_only=parser.bool("full_analysis_only"),
        extract_codes_only=parser.bool("extract_codes_only"),
        sample_mode=parser.bool("sample_mode"),
        sample_query=parser.str("sample_query"),
        use_format=parser.bool("use_format"),
        model=parser.str("model") or None,
        lora_path=parser.str("lora_path") or None,
        lora_manifest_url=parser.str("lora_manifest_url") or None,
        lora_manifest_digest=parser.str("lora_manifest_digest") or None,
        lora_alpha=parser.float("lora_alpha", 1.0),
        adapter_type=parser.str("adapter_type") or None,
        bpm=parser.int("bpm"),
        key_scale=parser.str("key_scale"),
        time_signature=parser.str("time_signature"),
        audio_duration=parser.float("audio_duration"),
        vocal_language=parser.str("vocal_language", "unknown"),
        inference_steps=parser.int("inference_steps", 8),
        guidance_scale=parser.float("guidance_scale", 7.0),
        use_random_seed=use_random_seed,
        seed=raw_seed,
        batch_size=parser.int("batch_size"),
        sections=sections,
        midi_events=midi_events,
        lego_context_track_ids=lego_context_track_ids,
        repainting_start=parser.float("repainting_start", 0.0),
        repainting_end=parser.float("repainting_end"),
        instruction=parser.str("instruction", default_dit_instruction),
        audio_cover_strength=parser.float("audio_cover_strength", 1.0),
        cover_noise_strength=parser.float("cover_noise_strength", 0.0),
        audio_code_string=parser.str("audio_code_string"),
        reference_audio_path=reference_audio,
        src_audio_path=src_audio,
        src_audio_local_path=src_audio_local,
        task_type=parser.str("task_type", "text2music"),
        chunk_mask_mode=(parser.str("chunk_mask_mode") or None),
        repaint_latent_crossfade_frames=parser.int(
            "repaint_latent_crossfade_frames",
        ),
        repaint_wav_crossfade_sec=parser.float(
            "repaint_wav_crossfade_sec", 0.0,
        ),
        repaint_mode=parser.str("repaint_mode", "balanced"),
        repaint_strength=parser.float("repaint_strength", 0.5),
        source_repaint_latents=parser.str("source_repaint_latents") or None,
        retake_seed=parser.get("retake_seed"),
        retake_variance=parser.float("retake_variance", 0.0),
        flow_edit_morph=parser.bool("flow_edit_morph"),
        flow_edit_source_caption=parser.str("flow_edit_source_caption"),
        flow_edit_source_lyrics=parser.str("flow_edit_source_lyrics"),
        flow_edit_n_min=parser.float("flow_edit_n_min", 0.0),
        flow_edit_n_max=parser.float("flow_edit_n_max", 1.0),
        flow_edit_n_avg=parser.int("flow_edit_n_avg", 1),
        use_adg=parser.bool("use_adg"),
        cfg_interval_start=parser.float("cfg_interval_start", 0.0),
        cfg_interval_end=parser.float("cfg_interval_end", 1.0),
        infer_method=parser.str("infer_method", "ode"),
        sampler_mode=parser.str("sampler_mode", "euler"),
        enable_normalization=(None if parser.get("enable_normalization") is None else parser.bool("enable_normalization")),
        shift=parser.float("shift", 3.0),
        timesteps=parser.str("timesteps") or None,
        dcw_enabled=(None if parser.get("dcw_enabled") is None else parser.bool("dcw_enabled")),
        dcw_mode=parser.str("dcw_mode", "double"),
        dcw_scaler=parser.float("dcw_scaler", default_dcw_scaler),
        dcw_high_scaler=parser.float("dcw_high_scaler", default_dcw_high_scaler),
        dcw_wavelet=parser.str("dcw_wavelet", "haar"),
        audio_format=parser.str("audio_format", "mp3"),
        watermark_code=parser.int("watermark_code"),
        skip_watermark=parser.bool("skip_watermark", False),
        use_tiled_decode=parser.bool("use_tiled_decode", True),
        lm_model_path=parser.str("lm_model_path") or None,
        lm_backend=parser.str("lm_backend", "vllm"),
        lm_temperature=parser.float("lm_temperature", lm_default_temperature),
        lm_cfg_scale=parser.float("lm_cfg_scale", lm_default_cfg_scale),
        lm_top_k=parser.int("lm_top_k"),
        lm_top_p=parser.float("lm_top_p", lm_default_top_p),
        lm_repetition_penalty=parser.float("lm_repetition_penalty", 1.0),
        lm_negative_prompt=parser.str("lm_negative_prompt", "NO USER INPUT"),
        constrained_decoding=parser.bool("constrained_decoding", True),
        constrained_decoding_debug=parser.bool("constrained_decoding_debug"),
        use_cot_metas=(None if parser.get("use_cot_metas") is None else parser.bool("use_cot_metas")),
        use_cot_caption=parser.bool("use_cot_caption", True),
        use_cot_language=parser.bool("use_cot_language", True),
        is_format_caption=parser.bool("is_format_caption"),
        allow_lm_batch=parser.bool("allow_lm_batch", True),
        track_name=parser.str("track_name"),
        track_classes=track_classes,
    )
    payload.update(overrides)
    return request_model_cls(**payload)
