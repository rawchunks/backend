"""Source-branch text and lyric tokenization/embedding helpers for DirectAudioEdit / flowEditMorph."""

from __future__ import annotations

import contextlib
from typing import Any, List, Optional, Sequence, Tuple, Union

import torch

from acestep.constants import DEFAULT_DIT_INSTRUCTION

TEXT_MAX_LENGTH = 256
LYRIC_MAX_LENGTH = 2048


def _expand_batch_strings(
    raw: Optional[Union[str, Sequence[Any]]],
    batch_size: int,
    default_value: str,
) -> List[str]:
    if raw is None:
        return [default_value] * batch_size
    if isinstance(raw, str):
        val = raw.strip() or default_value
        return [val] * batch_size
    items = [str(item).strip() or default_value for item in raw]
    if not items:
        return [default_value] * batch_size
    if len(items) < batch_size:
        items.extend([items[-1]] * (batch_size - len(items)))
    return items[:batch_size]


def _format_meta_block(meta: Any) -> str:
    if meta is None:
        return "- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n- duration: N/A\n"
    if isinstance(meta, str):
        return meta
    if isinstance(meta, dict):
        bpm = meta.get("bpm", "N/A")
        ts = meta.get("timesignature", meta.get("time_signature", "N/A"))
        ks = meta.get("keyscale", meta.get("key_scale", "N/A"))
        dur = meta.get("duration", "N/A")
        return f"- bpm: {bpm}\n- timesignature: {ts}\n- keyscale: {ks}\n- duration: {dur}\n"
    return str(meta)


def _format_source_prompt(instruction: str, caption: str, meta_text: str) -> str:
    instr = (instruction or DEFAULT_DIT_INSTRUCTION).strip() or DEFAULT_DIT_INSTRUCTION
    cap = (caption or "").strip()
    meta_str = meta_text.strip() if meta_text else "- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n- duration: N/A"
    return f"# Instruction\n{instr}\n\n# Caption\n{cap}\n\n# Metas\n{meta_str}\n<|endoftext|>"


def _format_source_lyrics(lyrics: str, vocal_language: str) -> str:
    lang = (vocal_language or "unknown").strip() or "unknown"
    body = (lyrics or "").strip() or "[Instrumental]"
    return f"# Languages\n{lang}\n\n# Lyric\n{body}<|endoftext|>"


def tokenize_source(
    host: Any,
    *,
    source_caption: str = "",
    source_lyrics: str = "",
    vocal_languages: Optional[Union[str, Sequence[str]]] = None,
    metas: Optional[Any] = None,
    instructions: Optional[Union[str, Sequence[str]]] = None,
    batch_size: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tokenize source-branch captions and lyrics using ACE-Step's real text tokenizer."""
    bsz = max(1, int(batch_size))
    captions = [str(source_caption or "")] * bsz
    lyrics = [str(source_lyrics or "")] * bsz
    langs = _expand_batch_strings(vocal_languages, bsz, "unknown")
    instrs = _expand_batch_strings(instructions, bsz, DEFAULT_DIT_INSTRUCTION)

    parse_metas_fn = getattr(host, "_parse_metas", None)
    if callable(parse_metas_fn):
        parsed_metas = parse_metas_fn(metas)
        if not isinstance(parsed_metas, list) or not parsed_metas:
            parsed_metas = [_format_meta_block(None)] * bsz
        elif len(parsed_metas) < bsz:
            parsed_metas = list(parsed_metas) + [parsed_metas[-1]] * (bsz - len(parsed_metas))
        else:
            parsed_metas = list(parsed_metas[:bsz])
    elif isinstance(metas, (list, tuple)) and metas:
        parsed_metas = [_format_meta_block(m) for m in metas]
        if len(parsed_metas) < bsz:
            parsed_metas.extend([parsed_metas[-1]] * (bsz - len(parsed_metas)))
        parsed_metas = parsed_metas[:bsz]
    else:
        parsed_metas = [_format_meta_block(metas)] * bsz

    device = getattr(host, "device", "cpu")
    prepare_text_fn = getattr(host, "_prepare_text_conditioning_inputs", None)
    if callable(prepare_text_fn):
        (
            _text_inputs,
            text_ids,
            text_am,
            lyric_ids,
            lyric_am,
            _nc_ids,
            _nc_am,
        ) = prepare_text_fn(
            bsz,
            instrs,
            captions,
            lyrics,
            parsed_metas,
            langs,
            1.0,
        )
        return (
            text_ids.to(device),
            text_am.to(device),
            lyric_ids.to(device),
            lyric_am.to(device),
        )

    tokenizer = getattr(host, "text_tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("ACE-Step text_tokenizer is not initialized for DirectAudioEdit source tokenization")

    formatted_prompts = [
        _format_source_prompt(instrs[i], captions[i], _format_meta_block(parsed_metas[i]))
        for i in range(bsz)
    ]
    formatted_lyrics = [_format_source_lyrics(lyrics[i], langs[i]) for i in range(bsz)]

    text_out = tokenizer(
        formatted_prompts,
        padding="longest",
        truncation=True,
        max_length=TEXT_MAX_LENGTH,
        return_tensors="pt",
    )
    lyric_out = tokenizer(
        formatted_lyrics,
        padding="longest",
        truncation=True,
        max_length=LYRIC_MAX_LENGTH,
        return_tensors="pt",
    )
    text_ids = text_out["input_ids"] if isinstance(text_out, dict) else text_out.input_ids
    text_am = text_out["attention_mask"] if isinstance(text_out, dict) else text_out.attention_mask
    lyric_ids = lyric_out["input_ids"] if isinstance(lyric_out, dict) else lyric_out.input_ids
    lyric_am = lyric_out["attention_mask"] if isinstance(lyric_out, dict) else lyric_out.attention_mask
    return (
        text_ids.to(device),
        text_am.to(device),
        lyric_ids.to(device),
        lyric_am.to(device),
    )


def embed_source(
    host: Any,
    src_text_ids: torch.Tensor,
    src_lyric_ids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode tokenized source-branch prompts and lyrics via ACE-Step's real text encoder."""
    device = getattr(host, "device", src_text_ids.device)
    dtype = getattr(host, "dtype", torch.float32)

    load_ctx_fn = getattr(host, "_load_model_context", None)
    ctx = load_ctx_fn("text_encoder") if callable(load_ctx_fn) else contextlib.nullcontext()

    infer_text = getattr(host, "infer_text_embeddings", None)
    infer_lyric = getattr(host, "infer_lyric_embeddings", None)
    text_encoder = getattr(host, "text_encoder", None)

    with ctx:
        with torch.inference_mode():
            if callable(infer_text) and callable(infer_lyric):
                text_hs = infer_text(src_text_ids)
                lyric_hs = infer_lyric(src_lyric_ids)
            elif text_encoder is not None:
                enc_out = text_encoder(input_ids=src_text_ids, lyric_attention_mask=None)
                text_hs = enc_out.last_hidden_state if hasattr(enc_out, "last_hidden_state") else enc_out[0]
                lyric_hs = text_encoder.embed_tokens(src_lyric_ids)
            else:
                raise RuntimeError("ACE-Step text_encoder is not initialized for DirectAudioEdit source embedding")

    return text_hs.to(device=device, dtype=dtype), lyric_hs.to(device=device, dtype=dtype)
