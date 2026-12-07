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
import soundfile as sf
from loguru import logger

_SRC_TENSOR_LOCK = Lock()
_SRC_TENSOR_CACHE: "OrderedDict[tuple[str, int, int], torch.Tensor]" = OrderedDict()
_MAX_SRC_TENSOR_CACHE = 8


def resolve_audio_source(audio_file: Optional[str], store: Any = None) -> Optional[str]:
    """Resolve remote HTTP(S) URLs or peer/Valkey-cached /v1/audio paths into local /dev/shm files."""
    if not audio_file or not isinstance(audio_file, str):
        return audio_file
    src = audio_file.strip()
    if not src:
        return audio_file
    from acestep.api.media import fetch_cached_url, parse_audio_query_path, restore_cached_audio

    src, parsed = parse_audio_query_path(src)
    if parsed.scheme in ("http", "https"):
        return str(fetch_cached_url(src))

    candidate = Path(src)
    if not candidate.is_file() and store is not None:
        restore_cached_audio(store, candidate)
    return str(candidate) if candidate.is_file() else src


def resolve_job_audio_inputs(req: Any, store: Any = None) -> None:
    """Pre-stage remote or peer-cached audio inputs to /dev/shm before acquiring GPU execution locks."""
    for attr in ("src_audio_path", "reference_audio_path"):
        val = getattr(req, attr, None)
        if val and isinstance(val, str):
            resolved = resolve_audio_source(val, store=store)
            if resolved:
                setattr(req, attr, resolved)


def resolve_latent_source(latent_ref: Optional[str], store: Any = None) -> Optional[torch.Tensor]:
    """Load an optional cached latent tensor (.pt / .safetensors) for source_repaint_latents."""
    if not latent_ref or not isinstance(latent_ref, str):
        return None
    resolved = resolve_audio_source(latent_ref, store=store)
    if not resolved or not os.path.isfile(resolved):
        return None
    if resolved.endswith(".safetensors"):
        from safetensors.torch import load_file
        tensors = load_file(resolved)
        return tensors.get("latents") or next(iter(tensors.values()), None)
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
    """Write normalized stereo audio in wav (PCM_16), wav32 (IEEE float), flac (24-bit), mp3, or opus."""
    fmt = (audio_format or "wav").strip().lower()
    target = Path(out_path)
    clipped = np.clip(audio_np.astype(np.float32, copy=False), -1.0, 1.0)
    if fmt == "wav32":
        dest = target.with_suffix(".wav")
        sf.write(str(dest), clipped, sample_rate, subtype="FLOAT")
        return str(dest)
    if fmt == "flac":
        dest = target.with_suffix(".flac")
        sf.write(str(dest), clipped, sample_rate, format="FLAC", subtype="PCM_24")
        return str(dest)
    if fmt in ("mp3", "opus"):
        dest = target.with_suffix(f".{fmt}")
        try:
            sf.write(str(dest), clipped, sample_rate, format=fmt.upper())
            return str(dest)
        except Exception:
            import subprocess
            tmp_wav = target.with_suffix(".enc.wav")
            sf.write(str(tmp_wav), clipped, sample_rate, subtype="PCM_16")
            codec = "libmp3lame" if fmt == "mp3" else "libopus"
            bitrate = "320k" if fmt == "mp3" else "192k"
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(tmp_wav), "-codec:a", codec, "-b:a", bitrate, str(dest)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            finally:
                tmp_wav.unlink(missing_ok=True)
            return str(dest)
    dest = target.with_suffix(".wav")
    sf.write(str(dest), clipped, sample_rate, subtype="PCM_16")
    return str(dest)


def _read_audio_file(audio_file: str) -> Tuple[np.ndarray, int]:
    """Read an audio file, with torchaudio fallback for formats unsupported by soundfile.

    soundfile (libsndfile) supports WAV/FLAC/OGG/MP3 etc. but NOT AAC/M4A/MP4.
    When soundfile fails, we fall back to torchaudio.load() which uses torchcodec
    and can handle virtually any format via FFmpeg.

    Args:
        audio_file: Path to the audio file.

    Returns:
        Tuple of (audio_np in float32 with shape [samples] or [samples, channels],
        sample_rate).

    Raises:
        RuntimeError: If both soundfile and torchaudio fail to read the file.
    """
    if isinstance(audio_file, str) and (
        audio_file.startswith(("http://", "https://", "/v1/audio", "/audio"))
        or not os.path.isfile(audio_file)
    ):
        try:
            audio_file = resolve_audio_source(audio_file) or audio_file
        except Exception as resolve_exc:
            logger.warning("[_read_audio_file] Could not pre-resolve '{}': {}", audio_file, resolve_exc)

    # Fast path: try soundfile directly (no torchcodec/FFmpeg overhead)
    sf_err = None
    try:
        audio_np, sr = sf.read(audio_file, dtype="float32")
        return audio_np, sr
    except Exception as exc:
        sf_err = exc
        logger.debug(
            "[_read_audio_file] soundfile cannot read '{}': {}. Trying torchaudio fallback.",
            audio_file, sf_err,
        )

    # Slow path: torchaudio (uses torchcodec -> FFmpeg under the hood)
    try:
        import torchaudio

        waveform, sr = torchaudio.load(audio_file)
        # torchaudio returns [channels, samples], convert to numpy [samples, channels]
        audio_np = waveform.numpy().T  # -> [samples, channels]
        if audio_np.shape[1] == 1:
            audio_np = audio_np.squeeze(1)  # -> [samples] for mono
        return audio_np.astype(np.float32), sr
    except Exception as ta_err:
        raise RuntimeError(
            f"Cannot read '{audio_file}': soundfile ({sf_err}) "
            f"and torchaudio ({ta_err}) both failed."
        ) from ta_err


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
