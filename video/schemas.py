from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

import config

Aspect = Literal["16:9", "9:16", "1:1", "4:5"]
ImageFormat = Literal["jpeg", "png"]


class Job(BaseModel):
    request_id: str | None = Field(default=None, max_length=160)
    job_id: str | None = Field(default=None, max_length=160)
    song_id: str | None = Field(default=None, max_length=160)


class RefGuide(BaseModel):
    ref_id: str | None = Field(default=None, max_length=64)
    image_url: str | None = None
    image_b64: str | None = None
    role: Literal["character", "world", "style", "prop"] | None = None
    strength: float = Field(0.65, ge=0.1, le=1.0)


class Shot(BaseModel):
    prompt: str | None = Field(default=None, max_length=6000)
    prompt_embed_id: str | None = None
    prompt_embeds_b64: str | None = None
    num_frames: int = Field(121, ge=49, le=361)
    seed: int | None = None
    sampler: Literal["euler_ancestral", "ge_euler", "res_2s"] | None = None
    num_steps: int | None = Field(default=None, ge=6, le=32)
    hq_dev: bool = False
    lip_sync: bool = False
    carry_frames: int = Field(17, ge=0, le=33)
    start_image_url: str | None = None
    start_image_b64: str | None = None
    start_strength: float = Field(0.85, ge=0.1, le=1.0)
    end_image_url: str | None = None
    end_image_b64: str | None = None
    end_frame_idx: int | None = None
    end_strength: float = Field(0.75, ge=0.1, le=1.0)
    ref_guides: list[RefGuide] = Field(default_factory=list, max_length=4)
    audio_url: str | None = None
    audio_b64: str | None = None
    audio_start_sec: float = 0.0
    use_generated_keyframes: bool = False


class Picture(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=12000)
    width: int = Field(1360, ge=64, le=4096)
    height: int = Field(768, ge=64, le=4096)
    bboxes: list[dict[str, Any]] | None = None
    mode: Literal["compose", "edit"] = "compose"
    format: ImageFormat = "jpeg"
    steps: int | None = Field(default=None, ge=4, le=16)
    seed: int | None = None


class DemandRequest(BaseModel):
    job_id: str = Field(..., min_length=1, max_length=128)
    desired: int = Field(0, ge=0, le=32)
    ttl_sec: float = Field(240.0, ge=15.0, le=900.0)


class CancelRequest(Job):
    all: bool = False


class EncodeRequest(BaseModel):
    prompts: list[str] = Field(..., min_length=1, max_length=96)
    inline: bool = False


class GenerateRequest(Job, Shot):
    neg_prompt_embeds_b64: str | None = None
    tier: Literal["draft", "standard", "hd", "cinema"] = "standard"
    aspect: Aspect | None = None
    width: int | None = None
    height: int | None = None
    fps: float = Field(24.0, ge=24.0, le=50.0)
    carry_video_b64: str | None = None

    @model_validator(mode="after")
    def _validate_dimensions(self) -> "GenerateRequest":
        if self.width is not None or self.height is not None:
            config.resolve_dimensions(
                self.tier,
                aspect=self.aspect,
                width=self.width,
                height=self.height,
                num_frames=self.num_frames,
            )
        return self


class StanzaShotSpec(Shot):
    shot_id: str = Field(..., min_length=1, max_length=64)
    exact_cut_frame_idx: int | None = None
    carry_from_prev: bool = False


class StanzaRequest(Job):
    tier: Literal["draft", "standard", "hd", "cinema"] = "standard"
    aspect: Aspect | None = None
    width: int | None = None
    height: int | None = None
    fps: float = Field(24.0, ge=24.0, le=50.0)
    neg_prompt_embeds_b64: str | None = None
    ref_images_b64: dict[str, str] = Field(default_factory=dict)
    shots: list[StanzaShotSpec] = Field(..., min_length=1, max_length=24)

    @model_validator(mode="after")
    def _validate_dimensions(self) -> "StanzaRequest":
        if self.width is not None or self.height is not None:
            max_frames = max(sh.num_frames for sh in self.shots)
            config.resolve_dimensions(
                self.tier,
                aspect=self.aspect,
                width=self.width,
                height=self.height,
                num_frames=max_frames,
            )
        return self


def _validate_video_source(video_url: str | None, video_b64: str | None) -> None:
    if (video_url is not None and not video_url.strip()) or (
        video_b64 is not None and not video_b64.strip()
    ):
        raise ValueError("video_url and video_b64 must be non-empty when provided")
    if bool(video_url) == bool(video_b64):
        raise ValueError("Exactly one of video_url or video_b64 must be provided")


class EditRequest(Job):
    edit_kind: Literal[
        "retake",
        "clean_plate",
        "day_to_night",
        "refine",
        "layout",
        "alpha",
        "ingredients",
    ] = "retake"
    video_url: str | None = None
    video_b64: str | None = None
    prompt: str = Field(..., min_length=1, max_length=4000)
    prompt_embeds_b64: str | None = None
    tier: Literal["draft", "standard", "hd"] = "standard"
    aspect: Aspect | None = None
    width: int | None = None
    height: int | None = None
    seed: int | None = None
    start_time: float | None = None
    end_time: float | None = None
    regenerate_audio: bool = False
    mask_url: str | None = None
    mask_b64: str | None = None
    audio_url: str | None = None
    audio_b64: str | None = None
    conditioning_strength: float = Field(1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_source(self) -> "EditRequest":
        _validate_video_source(self.video_url, self.video_b64)
        return self

    @model_validator(mode="after")
    def _validate_dimensions(self) -> "EditRequest":
        if self.width is not None or self.height is not None:
            config.resolve_dimensions(
                self.tier,
                aspect=self.aspect,
                width=self.width,
                height=self.height,
                num_frames=49,
            )
        return self


class ImageRequest(Picture):
    request_id: str | None = Field(default=None, max_length=160)
    job_id: str | None = Field(default=None, max_length=160)
    refs: list[str] = Field(default_factory=list, max_length=10)


class SketchBatchItem(Picture):
    id: str = Field(..., min_length=1, max_length=128)
    ref_ids: list[str] = Field(default_factory=list, max_length=10)


class SketchBatchRequest(BaseModel):
    shared_refs: dict[str, str] = Field(default_factory=dict)
    items: list[SketchBatchItem] = Field(..., min_length=1, max_length=128)


class UpscaleRequest(Job):
    video_url: str | None = None
    video_b64: str | None = None
    prompt: str | None = Field(default=None, max_length=3000)
    prompt_embed_id: str | None = None
    prompt_embeds_b64: str | None = None
    target: Literal["1080p", "4k"] = "1080p"
    seed: int | None = None

    @model_validator(mode="after")
    def _validate_source(self) -> "UpscaleRequest":
        _validate_video_source(self.video_url, self.video_b64)
        return self
