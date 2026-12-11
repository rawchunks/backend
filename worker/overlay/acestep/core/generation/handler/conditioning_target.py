"""Target-latent preparation helpers for handler batch conditioning."""

from collections import OrderedDict
import hashlib
import os
from typing import List, Optional, Tuple

import torch
from loguru import logger

_MAX_VAE_LATENT_CACHE = 16


def _wav_digest(wav_tensor: torch.Tensor) -> Optional[str]:
    try:
        cpu_t = wav_tensor.detach().cpu().contiguous()
        arr = cpu_t.numpy()
        view = memoryview(arr).cast("B")
        return f"{arr.shape}:{arr.dtype}:{hashlib.blake2b(view, digest_size=16).hexdigest()}"
    except Exception:
        return None


class ConditioningTargetMixin:
    """Mixin containing target-audio to latent preparation helpers.

    Depends on host members:
    - Attributes: ``device``, ``dtype``, ``sample_rate``, ``silence_latent``.
    - Methods: ``_ensure_silence_latent_on_device``, ``_load_model_context``,
      ``is_silence``, ``_encode_audio_to_latents``, ``_decode_audio_codes_to_latents``.
    """

    def _get_silence_latent_slice(self, length: int) -> torch.Tensor:
        """Return a silence-latent slice of exactly ``length`` frames.

        When the pre-computed ``silence_latent`` tensor is shorter than
        ``length``, it is tiled (repeated) along the time axis to cover
        the needed span.  This prevents a silent shape mismatch that
        previously occurred when ``audio_duration`` was null and the
        generated code count exceeded the stored silence latent size.
        """
        available = self.silence_latent.shape[1]
        if length <= available:
            return self.silence_latent[0, :length, :]
        # Tile to cover the needed length
        repeats = (length + available - 1) // available  # ceil division
        tiled = self.silence_latent[0].repeat(repeats, 1)  # (repeats*available, C)
        return tiled[:length, :]

    def _prepare_target_latents_and_wavs(
        self,
        batch_size: int,
        target_wavs: torch.Tensor,
        audio_code_hints: List[Optional[str]],
        source_repaint_latents: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
        """Encode target audio/codes to latents and pad batch tensors."""
        self._ensure_silence_latent_on_device()

        with torch.inference_mode():
            target_latents_list = []
            latent_lengths = []
            target_wavs_list = [target_wavs[i].clone() for i in range(batch_size)]
            source_repaint_batch = self._normalize_source_repaint_latents(
                source_repaint_latents,
                batch_size,
            )
            if target_wavs.device != self.device:
                target_wavs = target_wavs.to(self.device)

            use_persistent_cache = "PYTEST_CURRENT_TEST" not in os.environ
            latent_cache: Optional[OrderedDict[str, torch.Tensor]] = None
            if use_persistent_cache:
                latent_cache = getattr(self, "_vae_latent_cache", None)
                if not isinstance(latent_cache, OrderedDict):
                    latent_cache = OrderedDict()
                    setattr(self, "_vae_latent_cache", latent_cache)

            with self._load_model_context("vae"):
                _cached_wav_ref: Optional[torch.Tensor] = None
                _cached_latent: Optional[torch.Tensor] = None

                for i in range(batch_size):
                    code_hint = audio_code_hints[i]
                    if source_repaint_batch is not None:
                        current_wav = target_wavs_list[i].to(self.device).unsqueeze(0)
                        expected_latent_length = max(1, current_wav.shape[-1] // 1920)
                        target_latent = self._align_source_repaint_latent(
                            source_repaint_batch[i],
                            expected_latent_length,
                        )
                        logger.info(
                            "[generate_music] Using cached repaint source latents for item {}...",
                            i,
                        )
                        target_latents_list.append(target_latent)
                        latent_lengths.append(target_latent.shape[0])
                        continue

                    if code_hint:
                        logger.info(f"[generate_music] Decoding audio codes for item {i}...")
                        decoded_latents = self._decode_audio_codes_to_latents(code_hint)
                        if decoded_latents is not None:
                            decoded_latents = decoded_latents.squeeze(0)
                            target_latents_list.append(decoded_latents)
                            latent_lengths.append(decoded_latents.shape[0])
                            frames_from_codes = max(1, int(decoded_latents.shape[0] * 1920))
                            target_wavs_list[i] = torch.zeros(2, frames_from_codes)
                            continue

                    current_wav = target_wavs_list[i].to(self.device).unsqueeze(0)
                    if self.is_silence(current_wav):
                        expected_latent_length = current_wav.shape[-1] // 1920
                        target_latent = self._get_silence_latent_slice(expected_latent_length)
                    else:
                        if (
                            _cached_wav_ref is not None
                            and _cached_latent is not None
                            and _cached_wav_ref.shape == current_wav.shape
                            and torch.equal(_cached_wav_ref, current_wav)
                        ):
                            logger.info(
                                f"[generate_music] Reusing cached VAE latents for item {i} (same audio as previous item)"
                            )
                            target_latent = _cached_latent.clone()
                        else:
                            digest = _wav_digest(target_wavs_list[i]) if latent_cache is not None else None
                            cached_cpu = latent_cache.get(digest) if (latent_cache is not None and digest) else None
                            if cached_cpu is not None:
                                latent_cache.move_to_end(digest)
                                logger.info(
                                    f"[generate_music] Reusing cross-request cached VAE latents for item {i}"
                                )
                                target_latent = cached_cpu.to(device=self.device, dtype=self.dtype).clone()
                                _cached_wav_ref = current_wav
                                _cached_latent = target_latent
                            else:
                                logger.info(f"[generate_music] Encoding target audio to latents for item {i}...")
                                target_latent = self._encode_audio_to_latents(current_wav.squeeze(0))
                                _cached_wav_ref = current_wav
                                _cached_latent = target_latent
                                if latent_cache is not None and digest:
                                    latent_cache[digest] = target_latent.detach().cpu()
                                    latent_cache.move_to_end(digest)
                                    while len(latent_cache) > _MAX_VAE_LATENT_CACHE:
                                        latent_cache.popitem(last=False)
                    target_latents_list.append(target_latent)
                    latent_lengths.append(target_latent.shape[0])

            max_target_frames = max(wav.shape[-1] for wav in target_wavs_list)
            padded_target_wavs = []
            for wav in target_wavs_list:
                if wav.shape[-1] < max_target_frames:
                    pad_frames = max_target_frames - wav.shape[-1]
                    wav = torch.nn.functional.pad(wav, (0, pad_frames), "constant", 0)
                padded_target_wavs.append(wav)
            target_wavs = torch.stack(padded_target_wavs)

            max_latent_length = max(latent.shape[0] for latent in target_latents_list)
            max_latent_length = max(128, max_latent_length)
            silence_latent_tiled = self._get_silence_latent_slice(max_latent_length)

            padded_latents = []
            for latent in target_latents_list:
                latent_length = latent.shape[0]
                if latent_length < max_latent_length:
                    pad_length = max_latent_length - latent_length
                    latent = torch.cat([latent, self._get_silence_latent_slice(pad_length)], dim=0)
                padded_latents.append(latent)

            target_latents = torch.stack(padded_latents)
            latent_masks = torch.stack(
                [
                    torch.cat(
                        [
                            torch.ones(l, dtype=torch.long, device=self.device),
                            torch.zeros(max_latent_length - l, dtype=torch.long, device=self.device),
                        ]
                    )
                    for l in latent_lengths
                ]
            )
            return target_wavs, target_latents, latent_masks, max_latent_length, silence_latent_tiled

    def _normalize_source_repaint_latents(
        self,
        source_repaint_latents: Optional[object],
        batch_size: int,
    ) -> Optional[torch.Tensor]:
        """Normalize cached repaint source latents (tensor or path/URL) to ``[B, T, C]``."""
        if source_repaint_latents is None:
            return None
        if isinstance(source_repaint_latents, str):
            if not source_repaint_latents.strip():
                return None
            from acestep.core.generation.handler.io_audio import resolve_latent_source

            resolved = resolve_latent_source(source_repaint_latents)
            if resolved is None:
                raise ValueError(f"Failed to resolve source_repaint_latents: {source_repaint_latents}")
            source_repaint_latents = resolved
        latents = torch.as_tensor(
            source_repaint_latents,
            device=self.device,
            dtype=self.dtype,
        )
        if latents.ndim == 2:
            latents = latents.unsqueeze(0)
        if latents.ndim != 3:
            raise ValueError("source_repaint_latents must be shaped [T, C] or [B, T, C]")
        if latents.shape[0] == 1 and batch_size > 1:
            latents = latents.expand(batch_size, -1, -1).clone()
        if latents.shape[0] != batch_size:
            raise ValueError("source_repaint_latents batch size must match generation batch size")
        return latents

    def _align_source_repaint_latent(
        self,
        latent: torch.Tensor,
        target_length: int,
    ) -> torch.Tensor:
        """Trim or silence-pad cached source latents to the source-audio length."""
        latent = latent.to(device=self.device, dtype=self.dtype)
        if latent.shape[0] > target_length:
            return latent[:target_length]
        if latent.shape[0] == target_length:
            return latent
        pad_length = target_length - latent.shape[0]
        return torch.cat([latent, self._get_silence_latent_slice(pad_length)], dim=0)
