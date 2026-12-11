"""Audio IO and normalization helpers for handler decomposition."""

from collections import OrderedDict
import hashlib
import math
import os
from pathlib import Path
import random
from threading import Lock
from typing import Any, Optional, Tuple

import numpy as np
import torch
from loguru import logger
from acestep.audio_utils import read_audio_array, write_audio_array

_SRC_TENSOR_LOCK = Lock()
_SRC_TENSOR_CACHE: "OrderedDict[tuple[str, int, int], torch.Tensor]" = OrderedDict()
_MAX_SRC_TENSOR_CACHE = 8


def resolve_audio_source(
    audio_file: Optional[str],
    store: Any = None,
    *,
    require_audio_mime: bool = True,
) -> Optional[str]:
    """Resolve remote HTTP(S) URLs or peer/Valkey-cached /v1/audio paths into local /dev/shm files."""
    if not audio_file or not isinstance(audio_file, str):
        return audio_file
    src = audio_file.strip()
    if not src:
        return audio_file
    from acestep.api.media import fetch_cached_url, parse_audio_query_path, restore_cached_audio

    src, parsed = parse_audio_query_path(src)
    if parsed.scheme in ("http", "https"):
        return str(fetch_cached_url(src, require_audio_mime=require_audio_mime))

    candidate = Path(src)
    if not candidate.is_file() and store is not None:
        restore_cached_audio(store, candidate)
    return str(candidate) if candidate.is_file() else src


def _allowed_local_audio_roots() -> tuple[Path, ...]:
    """Return resolved worker temp directories eligible for zero-download local audio hints."""
    roots: list[Path] = []
    for raw in (os.getenv("ACESTEP_TMPDIR", "/tmp/acestep"), "/tmp/acestep", "/dev/shm/acestep"):
        cleaned = (raw or "").strip()
        if not cleaned:
            continue
        resolved = Path(cleaned).resolve(strict=False)
        if resolved not in roots:
            roots.append(resolved)
    return tuple(roots)


def _resolve_validated_local_hint(local_hint: Any) -> Optional[Path]:
    """Validate an optional same-container local file path strictly inside allowed worker temp roots."""
    if not local_hint or not isinstance(local_hint, str):
        return None
    raw = local_hint.strip()
    if not raw or "\x00" in raw or "://" in raw:
        return None
    path_obj = Path(raw)
    if not path_obj.is_absolute():
        return None
    try:
        candidate = path_obj.resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return None
    inside_allowed = False
    for root in _allowed_local_audio_roots():
        try:
            candidate.relative_to(root)
            inside_allowed = True
            break
        except ValueError:
            continue
    if not inside_allowed:
        return None
    try:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    except OSError:
        return None
    return None


def resolve_job_audio_inputs(req: Any, store: Any = None) -> None:
    """Pre-stage remote or peer-cached audio inputs to /dev/shm before acquiring GPU execution locks."""
    local_src = _resolve_validated_local_hint(getattr(req, "src_audio_local_path", None))
    if local_src is not None:
        logger.info("[io_audio] Using validated same-container local src_audio_local_path hit: {}", local_src)
        setattr(req, "src_audio_path", str(local_src))
        attrs = ("reference_audio_path",)
    else:
        attrs = ("src_audio_path", "reference_audio_path")
    for attr in attrs:
        val = getattr(req, attr, None)
        if val and isinstance(val, str):
            resolved = resolve_audio_source(val, store=store)
            if resolved:
                setattr(req, attr, resolved)
    latent_val = getattr(req, "source_repaint_latents", None)
    if latent_val and isinstance(latent_val, str) and latent_val.strip():
        resolved_latent = resolve_audio_source(latent_val, store=store, require_audio_mime=False)
        if resolved_latent:
            setattr(req, "source_repaint_latents", resolved_latent)


def resolve_latent_source(latent_ref: Optional[str], store: Any = None) -> Optional[torch.Tensor]:
    """Load an optional cached latent tensor (.pt / .safetensors) for source_repaint_latents."""
    if not latent_ref or not isinstance(latent_ref, str):
        return None
    cleaned = latent_ref.strip()
    if not cleaned:
        return None
    local_hint = _resolve_validated_local_hint(cleaned)
    if local_hint is not None:
        resolved = str(local_hint)
    else:
        resolved = resolve_audio_source(cleaned, store=store, require_audio_mime=False)
    if not resolved or not os.path.isfile(resolved):
        return None
    lower = resolved.lower()
    if lower.endswith(".safetensors"):
        from safetensors.torch import load_file
        tensors = load_file(resolved)
        for key in ("latents", "src_latents", "pred_latents"):
            if key in tensors:
                return tensors[key]
        return next(iter(tensors.values()), None)
    loaded = torch.load(resolved, map_location="cpu", weights_only=True)
    if isinstance(loaded, torch.Tensor):
        return loaded
    if isinstance(loaded, dict):
        for key in ("latents", "src_latents", "pred_latents"):
            if isinstance(loaded.get(key), torch.Tensor):
                return loaded[key]
    return None


def write_audio_output(
    out_path: str,
    audio_np: np.ndarray,
    sample_rate: int = 48000,
    audio_format: str = "wav",
) -> str:
    """Write normalized stereo audio in wav (PCM_16), wav24, wav32 (IEEE float), or flac (24-bit)."""
    clipped = np.clip(audio_np.astype(np.float32, copy=False), -1.0, 1.0)
    return str(write_audio_array(out_path, clipped, sample_rate=sample_rate, audio_format=audio_format))


def _read_audio_file(audio_file: str) -> Tuple[np.ndarray, int]:
    """Read an audio file via native RIFF/WAVE decoder or torchaudio for non-WAV containers.

    Args:
        audio_file: Path to the audio file.

    Returns:
        Tuple of (audio_np in float32 with shape [samples] or [samples, channels],
        sample_rate).

    Raises:
        RuntimeError: If audio decoding fails.
    """
    if isinstance(audio_file, str) and (
        audio_file.startswith(("http://", "https://", "/v1/audio", "/audio"))
        or not os.path.isfile(audio_file)
    ):
        try:
            audio_file = resolve_audio_source(audio_file) or audio_file
        except Exception as resolve_exc:
            logger.warning("[_read_audio_file] Could not pre-resolve '{}': {}", audio_file, resolve_exc)

    try:
        return read_audio_array(audio_file, always_2d=False)
    except Exception as read_err:
        raise RuntimeError(f"Cannot read '{audio_file}': {read_err}") from read_err


class IoAudioMixin:
    """Mixin containing audio file loading and normalization helpers.

    Depends on host members:
    - Method: ``is_silence`` (provided by ``MemoryUtilsMixin`` in this decomposition).
    """

    def _normalize_audio_to_stereo_48k(
        self, audio: torch.Tensor, sr: int
    ) -> torch.Tensor:
        """Normalize audio tensor to stereo at 48kHz.

        Args:
            audio: Tensor in [channels, samples] or [samples] format.
            sr: Source sample rate.

        Returns:
            Tensor in [2, samples] at 48kHz, clamped to [-1.0, 1.0].
        """
        if audio.shape[0] == 1:
            audio = torch.cat([audio, audio], dim=0)

        audio = audio[:2]

        if sr != 48000:
            import torchaudio

            audio = torchaudio.transforms.Resample(sr, 48000)(audio)

        return torch.clamp(audio, -1.0, 1.0)

    @staticmethod
    def _numpy_to_channels_first(audio_np: np.ndarray) -> torch.Tensor:
        """Convert numpy audio array to channels-first torch tensor."""
        if audio_np.ndim == 1:
            return torch.from_numpy(audio_np).unsqueeze(0)
        return torch.from_numpy(audio_np.T)

    def process_target_audio(self, audio_file: Optional[str]) -> Optional[torch.Tensor]:
        """Load and normalize target audio file.

        Args:
            audio_file: Path to target audio file.

        Returns:
            Normalized stereo 48kHz tensor, or ``None`` on error/empty input.
        """
        if audio_file is None:
            return None

        try:
            audio_np, sr = _read_audio_file(audio_file)
            audio = self._numpy_to_channels_first(audio_np)
            return self._normalize_audio_to_stereo_48k(audio, sr)
        except Exception:
            logger.exception("[process_target_audio] Error processing target audio")
            return None

    def process_reference_audio(
        self, audio_file: Optional[str]
    ) -> Optional[torch.Tensor]:
        """Load and normalize reference audio, then sample 3x10s segments.

        Args:
            audio_file: Path to reference audio file.

        Returns:
            30-second stereo tensor from sampled front/middle/back segments,
            or ``None`` for empty/silent/error cases.
        """
        if audio_file is None:
            return None

        try:
            audio_np, sr = _read_audio_file(audio_file)
            audio = self._numpy_to_channels_first(audio_np)

            logger.debug(
                f"[process_reference_audio] Reference audio shape: {audio.shape}"
            )
            logger.debug(f"[process_reference_audio] Reference audio sample rate: {sr}")
            logger.debug(
                f"[process_reference_audio] Reference audio duration: {audio.shape[-1] / sr:.6f} seconds"
            )

            audio = self._normalize_audio_to_stereo_48k(audio, sr)
            if self.is_silence(audio):
                return None

            target_frames = 30 * 48000
            segment_frames = 10 * 48000

            if audio.shape[-1] < target_frames:
                repeat_times = math.ceil(target_frames / audio.shape[-1])
                audio = audio.repeat(1, repeat_times)

            total_frames = audio.shape[-1]
            segment_size = total_frames // 3

            seed_key = hashlib.sha256(
                f"{audio_file}:{total_frames}".encode("utf-8", errors="replace")
            ).digest()
            rng = random.Random(int.from_bytes(seed_key[:8], "big"))

            front_start = rng.randint(0, max(0, segment_size - segment_frames))
            front_audio = audio[:, front_start : front_start + segment_frames]

            middle_start = segment_size + rng.randint(
                0, max(0, segment_size - segment_frames)
            )
            middle_audio = audio[:, middle_start : middle_start + segment_frames]

            back_start = 2 * segment_size + rng.randint(
                0, max(0, (total_frames - 2 * segment_size) - segment_frames)
            )
            back_audio = audio[:, back_start : back_start + segment_frames]

            return torch.cat([front_audio, middle_audio, back_audio], dim=-1)
        except Exception as exc:
            logger.warning(
                f"[process_reference_audio] Invalid or unsupported reference audio: {exc}"
            )
            return None

    def process_src_audio(self, audio_file: Optional[str]) -> Optional[torch.Tensor]:
        """Load and normalize source audio for remix/extract flows.

        Args:
            audio_file: Path to source audio file.

        Returns:
            Normalized stereo 48kHz tensor, or ``None`` on error/empty input.
        """
        if audio_file is None:
            return None

        try:
            resolved = audio_file
            if isinstance(resolved, str) and (
                resolved.startswith(("http://", "https://", "/v1/audio", "/audio"))
                or not os.path.isfile(resolved)
            ):
                resolved = resolve_audio_source(resolved) or resolved

            cache_key = None
            if "PYTEST_CURRENT_TEST" not in os.environ and isinstance(resolved, str) and os.path.isfile(resolved):
                try:
                    st = os.stat(resolved)
                    cache_key = (os.path.abspath(resolved), st.st_mtime_ns, st.st_size)
                    with _SRC_TENSOR_LOCK:
                        cached = _SRC_TENSOR_CACHE.get(cache_key)
                        if cached is not None:
                            _SRC_TENSOR_CACHE.move_to_end(cache_key)
                            return cached.clone()
                except OSError:
                    cache_key = None

            audio_np, sr = _read_audio_file(resolved)
            audio = self._numpy_to_channels_first(audio_np)
            normalized = self._normalize_audio_to_stereo_48k(audio, sr)
            if cache_key is not None:
                with _SRC_TENSOR_LOCK:
                    _SRC_TENSOR_CACHE[cache_key] = normalized.detach().cpu()
                    _SRC_TENSOR_CACHE.move_to_end(cache_key)
                    while len(_SRC_TENSOR_CACHE) > _MAX_SRC_TENSOR_CACHE:
                        _SRC_TENSOR_CACHE.popitem(last=False)
            return normalized
        except Exception:
            logger.exception("[process_src_audio] Error processing source audio")
            return None
