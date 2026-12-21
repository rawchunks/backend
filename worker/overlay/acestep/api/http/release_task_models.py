"""Pydantic request model definitions used by the `/release_task` flow."""

from __future__ import annotations

from typing import Any, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from acestep.constants import DEFAULT_DIT_INSTRUCTION


class MusicSection(BaseModel):
    """Structured MusicLayout section describing bar bounds, harmony, and active stems."""

    label: str = Field(default="section", min_length=1, max_length=64)
    start_bar: int = Field(default=0, ge=0, alias="startBar")
    end_bar: int = Field(default=1, gt=0, alias="endBar")
    chords: List[str] = Field(default_factory=list)
    active_tracks: List[str] = Field(default_factory=list, alias="activeTracks")
    start_sec: Optional[float] = Field(default=None, ge=0.0, alias="startSec")
    end_sec: Optional[float] = Field(default=None, gt=0.0, alias="endSec")

    model_config = ConfigDict(populate_by_name=True)


class MidiEvent(BaseModel):
    """Structured MIDI note event for MIDI-REPA (arXiv:2610.20967) & MusicLayout conditioning."""

    pitch: int = Field(..., ge=0, le=127)
    start_sec: float = Field(..., ge=0.0, alias="startSec")
    end_sec: float = Field(..., gt=0.0, alias="endSec")
    velocity: int = Field(default=100, ge=0, le=127)
    channel: int = Field(default=0, ge=0, le=15)
    track_role: str = Field(default="melody", min_length=1, max_length=64, alias="trackRole")

    @model_validator(mode="after")
    def _validate_span(self) -> "MidiEvent":
        if float(self.end_sec) <= float(self.start_sec):
            raise ValueError("MidiEvent end_sec must be strictly greater than start_sec")
        return self

    model_config = ConfigDict(populate_by_name=True)


class GenerateMusicRequest(BaseModel):
    """Typed request payload model for generation jobs.

    This schema mirrors the historical `api_server` request contract so legacy
    clients remain compatible while route handling is decomposed.
    """

    prompt: str = Field(default="", description="Text prompt describing the music (local/per-track description for lego SFT)")
    global_caption: str = Field(default="", description="Global song description for SFT-stems lego tasks (full song context)")
    lyrics: str = Field(default="", description="Lyric text")
    instrumental: Optional[bool] = Field(default=None, description="Explicit instrumental override (True=instrumental, False=vocal, None=auto)")

    # New API semantics:
    # - thinking=True: use 5Hz LM to generate audio codes (lm-dit behavior)
    # - thinking=False: do not use LM to generate codes (dit behavior)
    # Regardless of thinking, if some metas are missing, server may use LM to fill them.
    thinking: bool = False
    # Sample-mode requests auto-generate caption/lyrics/metas via LM (no user prompt).
    sample_mode: bool = False
    # Description for sample mode: auto-generate caption/lyrics from description query
    sample_query: str = Field(default="", description="Query/description for sample mode (use create_sample)")
    # Whether to use format_sample() to enhance input caption/lyrics
    use_format: bool = Field(default=False, description="Use format_sample() to enhance input (default: False)")
    # Model name for multi-model support (select which DiT model to use)
    model: Optional[str] = Field(default=None, description="Model name to use (e.g., 'acestep-v15-turbo')")

    lora_path: Optional[str] = Field(default=None, min_length=1)
    lora_manifest_url: Optional[str] = Field(default=None, min_length=1)
    lora_manifest_digest: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    lora_alpha: float = Field(default=1.0, ge=0.0, le=1.0)
    adapter_type: Optional[Literal["lora"]] = None

    bpm: Optional[int] = None
    key_scale: str = ""
    time_signature: str = ""
    vocal_language: str = "unknown"
    inference_steps: int = 8
    guidance_scale: float = 7.0
    use_random_seed: bool = True
    seed: Union[int, str] = -1

    reference_audio_path: Optional[str] = None
    src_audio_path: Optional[str] = None
    src_audio_local_path: Optional[str] = None
    audio_duration: Optional[float] = None
    batch_size: Optional[int] = Field(default=None, ge=1, le=4)
    sections: Optional[List[MusicSection]] = Field(
        default=None,
        description="Optional MusicLayout section array (bar boundaries, chord hints, active tracks) for 5Hz-LM/DiT structural conditioning.",
    )
    midi_events: Optional[List[MidiEvent]] = Field(
        default=None,
        description="Optional structured MIDI note events for bar-aligned MIDI-REPA harmonic/melodic conditioning.",
    )
    lego_context_track_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional track/stem identifiers providing harmonic/rhythmic context for lego layering.",
    )

    repainting_start: float = 0.0
    repainting_end: Optional[float] = None

    instruction: str = DEFAULT_DIT_INSTRUCTION
    audio_cover_strength: float = 1.0
    cover_noise_strength: float = Field(
        default=0.0,
        description="Cover noise blending strength (0.0=pure noise, 1.0=closest to source audio). Used for cover/repaint tasks.",
    )
    audio_code_string: str = Field(
        default="",
        description="User-provided audio semantic codes string for code-control generation. When non-empty, skips LM code generation.",
    )
    task_type: str = "text2music"
    chunk_mask_mode: Optional[Literal["explicit", "auto"]] = None
    repaint_latent_crossfade_frames: Optional[int] = Field(
        default=None,
        ge=0,
        description="Optional explicit latent-level boundary blend width in frames (25Hz); None lets repaint_mode/repaint_strength compute it.",
    )
    repaint_wav_crossfade_sec: float = Field(
        default=0.0,
        description="Waveform-level splice crossfade in seconds (0=hard cut)",
    )
    repaint_mode: Literal["conservative", "balanced", "aggressive"] = Field(
        default="balanced",
        description="Repaint preservation mode: conservative (max src retention), balanced (tunable), aggressive (pure diffusion)",
    )
    repaint_strength: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Balanced-mode repaint intensity: 0.0=conservative (max source preservation), 1.0=aggressive (pure diffusion). Only used in balanced mode.",
    )
    source_repaint_latents: Optional[str] = Field(
        default=None,
        description="Optional cached latent tensor reference for repaint continuity without re-encoding.",
    )
    retake_seed: Optional[Union[int, str]] = Field(
        default=None,
        description="Secondary seed for seed-variance retake exploration.",
    )
    retake_variance: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Seed-variance retake blending weight (0.0=disabled, 1.0=full retake seed).",
    )
    flow_edit_morph: bool = Field(
        default=False,
        description="Enable V_delta flow-edit smooth morphing between source and target captions/lyrics.",
    )
    flow_edit_source_caption: str = Field(
        default="",
        description="Source caption for flow_edit_morph V_delta velocity subtraction.",
    )
    flow_edit_source_lyrics: str = Field(
        default="",
        description="Source lyrics for flow_edit_morph V_delta velocity subtraction.",
    )
    flow_edit_n_min: float = Field(default=0.0, ge=0.0, le=1.0)
    flow_edit_n_max: float = Field(default=1.0, ge=0.0, le=1.0)
    flow_edit_n_avg: int = Field(default=1, ge=1, le=16)
    analysis_only: bool = False
    full_analysis_only: bool = False
    extract_codes_only: bool = False

    use_adg: bool = False
    cfg_interval_start: float = 0.0
    cfg_interval_end: float = 1.0
    infer_method: str = "ode"  # "ode" or "sde" - diffusion inference method
    sampler_mode: Literal["euler", "heun"] = "euler"
    enable_normalization: Optional[bool] = None
    shift: float = Field(
        default=3.0,
        description="Timestep shift factor (range 1.0~5.0, default 3.0). Only effective for base models, not turbo models.",
    )
    timesteps: Optional[str] = Field(
        default=None,
        description="Custom timesteps (comma-separated, e.g., '0.97,0.76,0.615,0.5,0.395,0.28,0.18,0.085,0'). Overrides inference_steps and shift.",
    )

    dcw_enabled: Optional[bool] = Field(
        default=None,
        description=(
            "Enable DCW (Differential Correction in Wavelet domain). If unset, the loaded "
            "model's own config resolves the default -- True for turbo models, False for "
            "non-turbo (sft/base) models -- matching the Gradio UI's behavior. Non-turbo "
            "models with DCW forced on produce distorted audio -- see issue #1259."
        ),
    )
    dcw_mode: Literal["low", "high", "double", "pix"] = "double"
    dcw_scaler: float = Field(default=0.05, description="Low-band DCW scaler (or single scaler for 'high'/'pix' modes).")
    dcw_high_scaler: float = Field(default=0.02, description="High-band DCW scaler (used only in 'double' mode).")
    dcw_wavelet: str = Field(default="haar", description="PyWavelets basis, e.g. 'haar', 'db4', 'sym8'.")

    audio_format: str = Field(
        default="mp3",
        description="Output audio format. Supported formats: 'flac', 'mp3', 'opus', 'aac', 'wav', 'wav32'. Default: 'mp3'",
    )
    watermark_code: Optional[int] = Field(
        default=None,
        ge=0,
        le=0xFFFF,
        description="Optional 12-bit or 16-bit AudioSeal watermark code embedded in generated audio.",
    )
    skip_watermark: bool = Field(
        default=False,
        description="Skip intermediate watermark when a downstream voice swap will watermark the final master.",
    )
    use_tiled_decode: bool = True

    # 5Hz LM (server-side): used for metadata completion and (when thinking=True) codes generation.
    lm_model_path: Optional[str] = None  # e.g. "acestep-5Hz-lm-4B"
    lm_backend: Literal["vllm", "pt", "mlx"] = "vllm"

    constrained_decoding: bool = True
    constrained_decoding_debug: bool = False
    use_cot_metas: Optional[bool] = None
    use_cot_caption: bool = True
    use_cot_language: bool = True
    is_format_caption: bool = False
    allow_lm_batch: bool = True
    track_name: Optional[str] = None
    track_classes: Optional[List[str]] = None

    lm_temperature: float = 0.85
    lm_cfg_scale: float = 2.5
    lm_top_k: Optional[int] = None
    lm_top_p: Optional[float] = 0.9
    lm_repetition_penalty: float = 1.0
    lm_negative_prompt: str = "NO USER INPUT"

    @model_validator(mode="after")
    def validate_adapter_input(self):
        if bool(self.lora_manifest_url) != bool(self.lora_manifest_digest):
            raise ValueError("Adapter manifest URL and digest are required together")
        if self.lora_path and self.lora_manifest_url:
            raise ValueError("Choose a local LoRA path or an immutable manifest")
        if self.reference_audio_path and self.model and self.model.endswith("-turbo"):
            raise ValueError("reference_audio_path is not supported on turbo models; use xl-sft")
        if self.chunk_mask_mode is None:
            has_explicit_bounds = (
                self.repainting_end is not None
                and float(self.repainting_end) > float(self.repainting_start or 0.0)
            )
            if self.task_type == "repaint" or (
                self.task_type in ("lego", "extract") and has_explicit_bounds
            ):
                self.chunk_mask_mode = "explicit"
            else:
                self.chunk_mask_mode = "auto"
        if self.model and not self.model.endswith("-turbo"):
            self.dcw_enabled = False
        return self

    model_config = ConfigDict(populate_by_name=True)
