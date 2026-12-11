"""Self-contained two-pass audio-to-tensor preprocessing for ACE-Step adapter training."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from acestep.constants import DEFAULT_DIT_INSTRUCTION, SFT_GEN_PROMPT
from acestep.training.dataset_builder_modules.models import SUPPORTED_AUDIO_FORMATS
from acestep.training.dataset_builder_modules.preprocess_audio import load_audio_stereo
from acestep.training.dataset_builder_modules.preprocess_context import build_context_latents
from acestep.training.dataset_builder_modules.preprocess_text import encode_text
from acestep.training.loader import (
    _resolve_dtype,
    load_encoder_for_preprocessing,
    load_silence_latent,
    load_text_encoder,
    load_vae,
    unload_models,
)

logger = logging.getLogger(__name__)

TARGET_SR = 48000
LYRIC_MAX_LENGTH = 2048
TIMBRE_SILENCE_FRAMES = 750
_VAE_CHUNK_SAMPLES = 48000 * 30
_VAE_OVERLAP_SAMPLES = 48000 * 2


def _resolve_device_precision(device: str, precision: str) -> Tuple[str, str]:
    if device == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = device
    if precision == "auto":
        if dev.startswith("cuda") and torch.cuda.is_available():
            prec = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            prec = "fp32"
    else:
        prec = precision
    return dev, prec


def _read_dataset_json(dataset_json: Optional[str]) -> Optional[Dict[str, Any]]:
    if not dataset_json:
        return None
    return json.loads(Path(dataset_json).read_text(encoding="utf-8"))


def _discover_audio_files(
    audio_dir: Optional[str],
    dataset_data: Optional[Dict[str, Any]],
) -> List[Path]:
    if dataset_data is not None:
        files: List[Path] = []
        for sample in dataset_data.get("samples", []):
            raw = sample.get("audio_path")
            if raw:
                path = Path(raw)
                if path.is_file():
                    files.append(path)
        return files
    if not audio_dir:
        return []
    root = Path(audio_dir)
    if not root.is_dir():
        return []
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_FORMATS
    )


def _load_dataset_metadata(dataset_data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if dataset_data is None:
        return {}
    meta = dataset_data.get("metadata")
    return dict(meta) if isinstance(meta, dict) else {}


def _load_sample_metadata(
    dataset_data: Optional[Dict[str, Any]],
    audio_files: List[Path],
) -> Dict[str, Dict[str, Any]]:
    meta_by_key: Dict[str, Dict[str, Any]] = {}
    if dataset_data is None:
        return meta_by_key
    for sample in dataset_data.get("samples", []):
        if not isinstance(sample, dict):
            continue
        raw = sample.get("audio_path")
        if raw:
            p = Path(raw)
            meta_by_key[str(p.resolve())] = sample
            meta_by_key[p.name] = sample
    out: Dict[str, Dict[str, Any]] = {}
    for af in audio_files:
        found = meta_by_key.get(str(af.resolve())) or meta_by_key.get(af.name) or {}
        out[str(af)] = dict(found)
    return out


def format_training_lyrics(lyrics: str, vocal_language: str = "unknown") -> str:
    """Format lyrics identically to inference (PR#1304: LYRIC_GEN_PROMPT + <|endoftext|>)."""
    lang = (vocal_language or "unknown").strip() or "unknown"
    body = (lyrics or "").strip() or "[Instrumental]"
    return f"# Languages\n{lang}\n\n# Lyric\n{body}<|endoftext|>"


def encode_training_lyrics(
    text_encoder: Any,
    text_tokenizer: Any,
    lyrics: str,
    vocal_language: str,
    device: str | torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode formatted lyrics with 2048-token budget and bool attention mask (inference parity)."""
    formatted = format_training_lyrics(lyrics, vocal_language)
    lyric_inputs = text_tokenizer(
        formatted,
        padding="longest",
        max_length=LYRIC_MAX_LENGTH,
        truncation=True,
        return_tensors="pt",
    )
    text_dev = next(text_encoder.parameters()).device
    input_ids = lyric_inputs.input_ids.to(text_dev)
    attention_mask = lyric_inputs.attention_mask.to(text_dev).to(torch.bool)
    with torch.no_grad():
        lyric_hidden_states = text_encoder.embed_tokens(input_ids).to(device=device, dtype=dtype)
    return lyric_hidden_states, attention_mask.to(device=device)


@torch.no_grad()
def run_condition_encoder(
    enc_model: Any,
    text_hidden_states: torch.Tensor,
    text_attention_mask: torch.Tensor,
    lyric_hidden_states: torch.Tensor,
    lyric_attention_mask: torch.Tensor,
    silence_latent: torch.Tensor,
    device: str | torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run AceStepConditionEncoder with inference-matching 750-frame silence timbre & bool masks."""
    timbre_frames = min(TIMBRE_SILENCE_FRAMES, int(silence_latent.shape[1]))
    refer_packed = silence_latent[:1, :timbre_frames, :].to(device=device, dtype=dtype).contiguous()
    if refer_packed.shape[1] < TIMBRE_SILENCE_FRAMES:
        pad = refer_packed.new_zeros((1, TIMBRE_SILENCE_FRAMES - refer_packed.shape[1], refer_packed.shape[-1]))
        refer_packed = torch.cat([refer_packed, pad], dim=1)
    refer_order_mask = torch.zeros(1, device=device, dtype=torch.long)
    return enc_model.encoder(
        text_hidden_states=text_hidden_states.to(device=device, dtype=dtype),
        text_attention_mask=text_attention_mask.to(device=device, dtype=torch.bool),
        lyric_hidden_states=lyric_hidden_states.to(device=device, dtype=dtype),
        lyric_attention_mask=lyric_attention_mask.to(device=device, dtype=torch.bool),
        refer_audio_acoustic_hidden_states_packed=refer_packed,
        refer_audio_order_mask=refer_order_mask,
    )


@torch.no_grad()
def build_lm_hint_context_latents(
    enc_model: Any,
    target_latents: torch.Tensor,
    attention_mask: torch.Tensor,
    silence_latent: torch.Tensor,
    device: str | torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """Build 5Hz FSQ detokenized lm_hints_25Hz context latents matching Studio thinking=True."""
    if not (hasattr(enc_model, "tokenize") and hasattr(enc_model, "detokenize")):
        return None
    x = target_latents.unsqueeze(0) if target_latents.dim() == 2 else target_latents
    mask = attention_mask.unsqueeze(0) if attention_mask.dim() == 1 else attention_mask
    x = x.to(device=device, dtype=dtype)
    mask = mask.to(device=device, dtype=dtype)
    sl = silence_latent.to(device=device, dtype=dtype)
    seq_len = int(x.shape[1])
    quantized, _indices, _qmask = enc_model.tokenize(x, sl, mask)
    lm_hints_25hz = enc_model.detokenize(quantized)[:, :seq_len, :].to(device=device, dtype=dtype)
    return build_context_latents(sl, seq_len, device, dtype, src_latents=lm_hints_25hz)


def _build_training_prompt(meta: Dict[str, Any], tag_position: str = "prepend") -> str:
    """Build SFT_GEN_PROMPT strictly from caption + trigger tag (genre_ratio locked to 0)."""
    text = str(meta.get("caption") or "").strip()
    tag = str(meta.get("custom_tag") or "").strip()
    if tag:
        if tag_position == "prepend":
            text = f"{tag}, {text}" if text else tag
        elif tag_position == "append":
            text = f"{text}, {tag}" if text else tag
        elif tag_position == "replace":
            text = tag

    bpm = meta.get("bpm") or "N/A"
    ts = meta.get("timesignature") or "N/A"
    ks = meta.get("keyscale") or "N/A"
    dur = int(round(float(meta.get("duration") or 0)))
    metas_str = (
        f"- bpm: {bpm}\n"
        f"- timesignature: {ts}\n"
        f"- keyscale: {ks}\n"
        f"- duration: {dur} seconds\n"
    )
    return SFT_GEN_PROMPT.format(DEFAULT_DIT_INSTRUCTION, text, metas_str)


@torch.no_grad()
def _tiled_vae_encode(
    vae: Any,
    audio: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Encode stereo audio [2, S] into latent tensor [1, T, 64] without OOM."""
    vae_dev = next(vae.parameters()).device
    vae_dtype = next(vae.parameters()).dtype
    wav = audio.unsqueeze(0).to(device=vae_dev, dtype=vae_dtype)  # [1, 2, S]
    total_samples = wav.shape[-1]

    if total_samples <= _VAE_CHUNK_SAMPLES:
        lat = vae.encode(wav).latent_dist.sample()
        return lat.transpose(1, 2).to(dtype=dtype)  # [1, T, 64]

    stride = _VAE_CHUNK_SAMPLES - _VAE_OVERLAP_SAMPLES
    chunks: List[torch.Tensor] = []
    overlap_latents = _VAE_OVERLAP_SAMPLES // 1920

    pos = 0
    while pos < total_samples:
        end = min(total_samples, pos + _VAE_CHUNK_SAMPLES)
        seg = wav[..., pos:end]
        lat = vae.encode(seg).latent_dist.sample().transpose(1, 2)  # [1, t, 64]
        if pos > 0 and overlap_latents > 0 and lat.shape[1] > overlap_latents // 2:
            lat = lat[:, overlap_latents // 2 :, :]
        if end < total_samples and overlap_latents > 0 and lat.shape[1] > overlap_latents // 2:
            lat = lat[:, : lat.shape[1] - (overlap_latents // 2), :]
        chunks.append(lat)
        if end >= total_samples:
            break
        pos += stride

    merged = torch.cat(chunks, dim=1)
    expected_len = int(math.ceil(total_samples / 1920))
    if merged.shape[1] > expected_len:
        merged = merged[:, :expected_len, :]
    return merged.to(dtype=dtype)


def preprocess_audio_files(
    audio_dir: Optional[str],
    output_dir: str,
    checkpoint_dir: str,
    variant: str = "xl_sft",
    max_duration: float = 240.0,
    dataset_json: Optional[str] = None,
    device: str = "auto",
    precision: str = "auto",
    progress_callback: Optional[Callable] = None,
    cancel_check: Optional[Callable] = None,
) -> Dict[str, Any]:
    """Preprocess audio files into .pt tensor files using two sequential low-VRAM passes."""
    dev, prec = _resolve_device_precision(device, precision)
    dtype = _resolve_dtype(prec)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dataset_data = _read_dataset_json(dataset_json)
    audio_files = _discover_audio_files(audio_dir, dataset_data)
    if not audio_files:
        return {"processed": 0, "failed": 0, "total": 0, "output_dir": str(out_path)}

    total = len(audio_files)
    sample_meta = _load_sample_metadata(dataset_data, audio_files)
    ds_meta = _load_dataset_metadata(dataset_data)

    ds_tag = ds_meta.get("custom_tag", "")
    if ds_tag:
        for sm in sample_meta.values():
            if not sm.get("custom_tag"):
                sm["custom_tag"] = ds_tag

    intermediates: List[Path] = []
    pass1_failed = 0
    tag_position = ds_meta.get("tag_position", "prepend")

    vae = load_vae(checkpoint_dir, dev, prec)
    tokenizer, text_enc = load_text_encoder(checkpoint_dir, dev, prec)
    silence_latent = load_silence_latent(checkpoint_dir, dev, prec, variant=variant)
    silence_latent_cpu = silence_latent.detach().cpu()
    try:
        for i, af in enumerate(audio_files):
            if cancel_check and cancel_check():
                break
            if progress_callback:
                progress_callback(i, total, f"[Pass 1] {af.name}")

            final_pt = out_path / f"{af.stem}.pt"
            if final_pt.exists():
                continue

            try:
                audio, _sr = load_audio_stereo(str(af), TARGET_SR, max_duration)
                target_latents = _tiled_vae_encode(vae, audio, dtype)  # [1, T, 64]
                seq_len = target_latents.shape[1]

                context_latents = build_context_latents(
                    silence_latent,
                    seq_len,
                    target_latents.device,
                    dtype,
                )
                attention_mask = torch.ones(1, seq_len, device=target_latents.device, dtype=dtype)

                sm = dict(sample_meta.get(str(af), {}))
                sm.setdefault("duration", round(audio.shape[-1] / TARGET_SR, 2))
                prompt_text = _build_training_prompt(sm, tag_position=tag_position)
                lyrics_text = str(sm.get("raw_lyrics") or sm.get("lyrics") or "[Instrumental]").strip()
                if sm.get("is_instrumental"):
                    lyrics_text = "[Instrumental]"
                vocal_language = str(sm.get("language") or sm.get("vocal_language") or "unknown").strip() or "unknown"

                text_h, text_m = encode_text(text_enc, tokenizer, prompt_text, dev, dtype)
                text_m = text_m.to(torch.bool)
                lyric_h, lyric_m = encode_training_lyrics(
                    text_enc, tokenizer, lyrics_text, vocal_language, dev, dtype
                )

                tmp_pt = out_path / f".{af.stem}.pass1.pt"
                torch.save(
                    {
                        "target_latents": target_latents.squeeze(0).cpu(),
                        "attention_mask": attention_mask.squeeze(0).cpu(),
                        "context_latents": context_latents.squeeze(0).cpu(),
                        "text_hidden_states": text_h.cpu(),
                        "text_attention_mask": text_m.cpu(),
                        "lyric_hidden_states": lyric_h.cpu(),
                        "lyric_attention_mask": lyric_m.cpu(),
                        "metadata": {
                            "filename": af.name,
                            "caption": sm.get("caption", ""),
                            "lyrics": lyrics_text,
                            "language": vocal_language,
                            "duration": sm.get("duration", 0),
                        },
                    },
                    str(tmp_pt),
                )
                intermediates.append(tmp_pt)
            except Exception as exc:
                logger.exception("[Preprocess Pass 1] Failed for %s: %s", af.name, exc)
                pass1_failed += 1
    finally:
        unload_models(vae, text_enc)
        del vae, text_enc, tokenizer, silence_latent

    processed = 0
    pass2_failed = 0
    manifest_samples: List[str] = []
    enc_model = load_encoder_for_preprocessing(checkpoint_dir, variant=variant, device=dev, precision=prec)
    silence_latent_pass2 = silence_latent_cpu.to(device=dev, dtype=dtype)
    try:
        for i, tmp_pt in enumerate(intermediates):
            if cancel_check and cancel_check():
                break
            stem = tmp_pt.name[1:].replace(".pass1.pt", "")
            final_pt = out_path / f"{stem}.pt"
            if progress_callback:
                progress_callback(i + 1, len(intermediates), f"[Pass 2] {stem}")
            try:
                payload = torch.load(str(tmp_pt), map_location="cpu", weights_only=True)
                enc_h, enc_m = run_condition_encoder(
                    enc_model,
                    payload["text_hidden_states"],
                    payload["text_attention_mask"],
                    payload["lyric_hidden_states"],
                    payload["lyric_attention_mask"],
                    silence_latent_pass2,
                    dev,
                    dtype,
                )
                lm_ctx = build_lm_hint_context_latents(
                    enc_model,
                    payload["target_latents"],
                    payload["attention_mask"],
                    silence_latent_pass2,
                    dev,
                    dtype,
                )
                saved = {
                    "target_latents": payload["target_latents"],
                    "attention_mask": payload["attention_mask"],
                    "context_latents": payload["context_latents"],
                    "encoder_hidden_states": enc_h.squeeze(0).cpu(),
                    "encoder_attention_mask": enc_m.squeeze(0).cpu(),
                    "metadata": payload["metadata"],
                }
                if lm_ctx is not None:
                    saved["lm_context_latents"] = lm_ctx.squeeze(0).cpu()
                torch.save(saved, str(final_pt))
                manifest_samples.append(final_pt.name)
                processed += 1
            except Exception as exc:
                logger.exception("[Preprocess Pass 2] Failed for %s: %s", stem, exc)
                pass2_failed += 1
            finally:
                try:
                    tmp_pt.unlink()
                except OSError:
                    pass
    finally:
        for rem_pt in intermediates:
            try:
                rem_pt.unlink(missing_ok=True)
            except OSError:
                pass
        unload_models(enc_model)
        del enc_model, silence_latent_pass2, silence_latent_cpu

    if manifest_samples:
        (out_path / "manifest.json").write_text(
            json.dumps({"metadata": ds_meta, "samples": manifest_samples}, indent=2) + "\n",
            encoding="utf-8",
        )

    return {
        "processed": processed,
        "failed": pass1_failed + pass2_failed,
        "total": total,
        "output_dir": str(out_path),
    }
