"""
Audio saving, reading, resampling, and loudness utility module (zero-LGPL/GPL).

Uses MIT `dsp` (encode_wav, encode_flac, measure_loudness, normalize_loudness)
plus PSF stdlib `wave`/`struct` and BSD-3-Clause `scipy.signal.resample_poly`.
"""
from __future__ import annotations

from array import array
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
from typing import Any, List, Optional, Tuple, Union
import wave

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    import torchaudio
except ImportError:
    torchaudio = None  # type: ignore[assignment]

try:
    from loguru import logger
except ImportError:
    import logging

    logger = logging.getLogger(__name__)  # type: ignore[assignment]


_EXACT_PCM16_STATE = threading.local()


def arm_exact_pcm16_save(count: int, sample_rate: int = 48000) -> None:
    """Disable TPDF re-dithering for the next *count* 16-bit WAV saves on this thread."""
    remaining = max(0, int(count))
    if remaining <= 0:
        clear_exact_pcm16_save()
        return
    _EXACT_PCM16_STATE.remaining = remaining
    _EXACT_PCM16_STATE.sample_rate = int(sample_rate)


def clear_exact_pcm16_save() -> None:
    """Clear any pending thread-local exact-PCM16 WAV save state."""
    _EXACT_PCM16_STATE.remaining = 0
    _EXACT_PCM16_STATE.sample_rate = 0


def _consume_exact_pcm16_save(sample_rate: int) -> bool:
    remaining = int(getattr(_EXACT_PCM16_STATE, "remaining", 0) or 0)
    armed_sr = int(getattr(_EXACT_PCM16_STATE, "sample_rate", 0) or 0)
    if remaining <= 0:
        return False
    if armed_sr > 0 and int(sample_rate) != armed_sr:
        return False
    _EXACT_PCM16_STATE.remaining = remaining - 1
    return True


def _float32_to_pcm16_exact(data: Any) -> Any:
    """Quantize float32 audio in [-1.0, 1.0] to little-endian int16 without dithering.

    Exact inverse of ``_decode_wav_bytes`` (``int16 * (1.0 / 32768.0)``): every 16-bit
    PCM sample in ``[-32768, 32767]`` round-trips with 0-LSB difference.
    """
    if np is not None:
        arr = np.asarray(data)
        if np.issubdtype(arr.dtype, np.integer):
            return np.ascontiguousarray(np.clip(arr, -32768, 32767), dtype="<i2")
        clipped = np.clip(arr.astype(np.float32, copy=False), -1.0, 1.0)
        scaled = np.rint(clipped * 32768.0)
        return np.ascontiguousarray(np.clip(scaled, -32768.0, 32767.0).astype("<i2"))

    def _quant(sample: Any) -> int:
        if isinstance(sample, int) and not isinstance(sample, bool):
            return max(-32768, min(32767, sample))
        val = max(-1.0, min(1.0, float(sample)))
        return max(-32768, min(32767, int(round(val * 32768.0))))

    if len(data) == 0:
        return []
    if isinstance(data[0], (list, tuple, array)):
        return [[_quant(v) for v in row] for row in data]
    return [_quant(v) for v in data]


def _pack_pcm16_payload(data_tc: Any) -> Tuple[bytes, int, int]:
    """Pack time-major audio samples into exact little-endian 16-bit PCM bytes."""
    if np is not None:
        i16_raw = _float32_to_pcm16_exact(data_tc)
        i16 = i16_raw[:, None] if i16_raw.ndim == 1 else i16_raw
        i16 = np.ascontiguousarray(i16, dtype="<i2")
        return memoryview(i16).cast("B").tobytes(), int(i16.shape[0]), int(i16.shape[1])

    q = _float32_to_pcm16_exact(data_tc)
    if not q:
        return b"", 0, 1
    pcm = array("h")
    if isinstance(q[0], list):
        frames = len(q)
        channels = len(q[0])
        for row in q:
            pcm.extend(row)
    else:
        frames = len(q)
        channels = 1
        pcm.extend(q)
    if sys.byteorder != "little":
        pcm.byteswap()
    return pcm.tobytes(), frames, channels


@dataclass(frozen=True)
class WavInfo:
    """Structured RIFF/WAVE header metadata."""

    frames: int
    samplerate: int
    channels: int
    subtype: str
    bits_per_sample: int

    @property
    def duration(self) -> float:
        return self.frames / float(self.samplerate) if self.samplerate > 0 else 0.0


def _try_import_dsp() -> Any:
    try:
        import dsp

        return dsp
    except ImportError:
        return None


def _parse_wav_chunks(buf: bytes) -> tuple[int, int, int, int, bytes]:
    """Parse RIFF/WAVE container bytes -> (format_tag, channels, sample_rate, bits_per_sample, data_bytes)."""
    if len(buf) < 44 or buf[:4] != b"RIFF" or buf[8:12] != b"WAVE":
        raise ValueError("Not a RIFF/WAVE audio buffer")
    pos = 12
    fmt_tag = 0
    channels = 0
    sample_rate = 0
    bits_per_sample = 0
    data_bytes: Optional[bytes] = None
    n = len(buf)
    while pos + 8 <= n:
        chunk_id = buf[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", buf, pos + 4)[0]
        chunk_start = pos + 8
        chunk_end = min(n, chunk_start + chunk_size)
        if chunk_id == b"fmt " and chunk_size >= 16:
            fmt_tag, channels, sample_rate, _byte_rate, _block_align, bits_per_sample = struct.unpack_from(
                "<HHIIHH", buf, chunk_start
            )
            if fmt_tag == 0xFFFE and chunk_size >= 40:
                sub_tag = struct.unpack_from("<H", buf, chunk_start + 24)[0]
                fmt_tag = sub_tag
        elif chunk_id == b"data":
            data_bytes = buf[chunk_start:chunk_end]
        pos = chunk_start + chunk_size + (chunk_size & 1)
    if data_bytes is None or channels <= 0 or sample_rate <= 0 or bits_per_sample <= 0:
        raise ValueError("Incomplete RIFF/WAVE header")
    return fmt_tag, channels, sample_rate, bits_per_sample, data_bytes


def read_wav_info(source: Union[str, Path, bytes]) -> WavInfo:
    """Read RIFF/WAVE frame count, sample rate, channels, and subtype natively."""
    raw = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    fmt_tag, channels, sample_rate, bits, data = _parse_wav_chunks(bytes(raw))
    bytes_per_sample = max(1, bits // 8)
    frames = len(data) // (channels * bytes_per_sample)
    if fmt_tag == 3 and bits == 32:
        subtype = "FLOAT"
    elif fmt_tag == 3 and bits == 64:
        subtype = "DOUBLE"
    elif fmt_tag == 1:
        subtype = f"PCM_{bits}"
    else:
        subtype = f"FMT_{fmt_tag}_{bits}"
    return WavInfo(
        frames=frames,
        samplerate=sample_rate,
        channels=channels,
        subtype=subtype,
        bits_per_sample=bits,
    )


def _decode_wav_bytes(raw: bytes, *, always_2d: bool = False) -> Tuple[Any, int]:
    fmt_tag, channels, sample_rate, bits, data = _parse_wav_chunks(raw)
    bytes_per_frame = channels * (bits // 8)
    usable = (len(data) // bytes_per_frame) * bytes_per_frame
    payload = data[:usable]
    if np is None:
        if fmt_tag != 1 or bits != 16:
            raise RuntimeError("numpy is required to decode non-PCM16 WAV audio")
        pcm = array("h")
        pcm.frombytes(payload)
        if sys.byteorder != "little":
            pcm.byteswap()
        scale = 1.0 / 32768.0
        if channels == 1 and not always_2d:
            return [s * scale for s in pcm], sample_rate
        frames = len(pcm) // channels
        return [[pcm[f * channels + c] * scale for c in range(channels)] for f in range(frames)], sample_rate
    if fmt_tag == 3 and bits == 32:
        arr = np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=True)
    elif fmt_tag == 3 and bits == 64:
        arr = np.frombuffer(payload, dtype="<f8").astype(np.float32)
    elif fmt_tag == 1 and bits == 16:
        arr = np.frombuffer(payload, dtype="<i2").astype(np.float32) * (1.0 / 32768.0)
    elif fmt_tag == 1 and bits == 24:
        u8 = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((u8.shape[0], 4), dtype=np.uint8)
        padded[:, 1:4] = u8
        arr = padded.view("<i4").reshape(-1).astype(np.float32) * (1.0 / 2147483648.0)
    elif fmt_tag == 1 and bits == 32:
        arr = np.frombuffer(payload, dtype="<i4").astype(np.float32) * (1.0 / 2147483648.0)
    elif fmt_tag == 1 and bits == 8:
        arr = (np.frombuffer(payload, dtype=np.uint8).astype(np.float32) - 128.0) * (1.0 / 128.0)
    else:
        raise ValueError(f"Unsupported WAV encoding: tag={fmt_tag}, bits={bits}")
    if channels == 1 and not always_2d:
        return np.ascontiguousarray(arr, dtype=np.float32), sample_rate
    return np.ascontiguousarray(arr.reshape(-1, channels), dtype=np.float32), sample_rate


def _encode_wav_bytes_pure(
    data_tc: Any,
    sample_rate: int,
    bit_depth: int,
) -> bytes:
    """Pure Python/NumPy RIFF/WAVE encoder (PSF stdlib wave/struct, zero LGPL)."""
    arr = np.asarray(data_tc)
    if arr.ndim == 1:
        arr = arr[:, None]
    frames, channels = int(arr.shape[0]), int(arr.shape[1])
    if bit_depth == 32:
        if arr.dtype == np.int16:
            f32 = (arr.astype(np.float32) * (1.0 / 32768.0)).astype("<f4", copy=False)
        else:
            f32 = np.clip(arr.astype(np.float32, copy=False), -1.0, 1.0).astype("<f4", copy=False)
        pcm = np.ascontiguousarray(f32).tobytes()
        block_align = channels * 4
        byte_rate = sample_rate * block_align
        data_size = len(pcm)
        riff_size = 4 + (8 + 16) + (8 + data_size)
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            riff_size,
            b"WAVE",
            b"fmt ",
            16,
            3,  # WAVE_FORMAT_IEEE_FLOAT
            channels,
            sample_rate,
            byte_rate,
            block_align,
            32,
            b"data",
            data_size,
        )
        return header + pcm
    if bit_depth == 24:
        if arr.dtype == np.int16:
            scaled = (arr.astype(np.int32) << 8)
        else:
            clipped = np.clip(arr.astype(np.float32, copy=False), -1.0, 1.0)
            scaled = np.round(clipped * 8388607.0).astype(np.int32)
        raw_i32 = np.ascontiguousarray(scaled, dtype="<i4").view(np.uint8).reshape(-1, 4)
        pcm = raw_i32[:, :3].tobytes()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(3)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm)
        return buf.getvalue()
    # 16-bit PCM
    i16 = _float32_to_pcm16_exact(arr)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(i16.tobytes())
    return buf.getvalue()


def _to_channels_first_f32(data: Any, *, channels_first: bool = False) -> Any:
    arr = np.asarray(data)
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) * (1.0 / 32768.0)
    else:
        arr = arr.astype(np.float32, copy=False)
    arr = np.clip(arr, -1.0, 1.0)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if channels_first:
        return np.ascontiguousarray(arr, dtype=np.float32)
    return np.ascontiguousarray(arr.T, dtype=np.float32)


def resample_audio(audio: Any, src_sr: int, dst_sr: int, *, axis: int = -1) -> Any:
    """Zero-LGPL high-quality polyphase FIR resampling via BSD-3-Clause scipy.signal.resample_poly."""
    src_i = int(src_sr)
    dst_i = int(dst_sr)
    arr = np.ascontiguousarray(audio, dtype=np.float32)
    if src_i == dst_i or arr.size == 0:
        return arr
    from scipy.signal import firwin, resample_poly

    g = math.gcd(src_i, dst_i)
    up = dst_i // g
    down = src_i // g
    max_rate = max(up, down)
    if max_rate <= 256:
        # 64-tap/phase Kaiser (beta=12.0) FIR with 0.95*Nyquist cutoff hits <-100 dB stopband right at Nyquist.
        # Note: scipy.signal.resample_poly scales custom FIR windows by `up` internally — do NOT multiply by `up`!
        half_len = 64 * max_rate
        fir = firwin(2 * half_len + 1, 0.95 / float(max_rate), window=("kaiser", 12.0))
        out = resample_poly(arr, up, down, axis=axis, window=fir)
    else:
        out = resample_poly(arr, up, down, axis=axis, window=("kaiser", 12.0))
    return np.ascontiguousarray(out, dtype=np.float32)


def read_audio_info(source: Union[str, Path]) -> WavInfo:
    """Read WAV or FLAC header metadata natively, falling back to MIT `miniaudio` then torchaudio."""
    path = Path(source)
    with path.open("rb") as fh:
        head = fh.read(42)
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return read_wav_info(path)
    if len(head) >= 42 and head[:4] == b"fLaC":
        block_type = head[4] & 0x7F
        block_len = int.from_bytes(head[5:8], "big")
        if block_type == 0 and block_len >= 34:
            packed = int.from_bytes(head[18:26], "big")
            sr = (packed >> 44) & 0xFFFFF
            ch = ((packed >> 41) & 0x7) + 1
            bps = ((packed >> 36) & 0x1F) + 1
            frames = packed & 0xFFFFFFFFF
            if sr > 0 and ch > 0:
                return WavInfo(frames=frames, samplerate=sr, channels=ch, subtype=f"PCM_{bps}", bits_per_sample=bps)
    try:
        import miniaudio

        finfo = miniaudio.get_file_info(str(path))
        bps = int(getattr(finfo, "bit_width", 16) or 16)
        return WavInfo(
            frames=int(finfo.num_frames),
            samplerate=int(finfo.sample_rate),
            channels=int(finfo.nchannels),
            subtype=f"PCM_{bps}",
            bits_per_sample=bps,
        )
    except ImportError as exc:
        logger.debug(f"miniaudio unavailable while reading audio info for {path}: {exc}")
    if torchaudio is not None:
        if hasattr(torchaudio, "info"):
            info = torchaudio.info(str(path))
            bps = int(getattr(info, "bits_per_sample", 16) or 16)
            return WavInfo(
                frames=int(info.num_frames),
                samplerate=int(info.sample_rate),
                channels=int(info.num_channels),
                subtype=f"PCM_{bps}",
                bits_per_sample=bps,
            )
        wav, sr = torchaudio.load(str(path))
        return WavInfo(frames=int(wav.shape[-1]), samplerate=int(sr), channels=int(wav.shape[0]), subtype="PCM_16", bits_per_sample=16)
    raise RuntimeError(f"Cannot inspect audio metadata: {path}")


def _decode_miniaudio_bytes(raw: bytes, *, always_2d: bool = False) -> Tuple[Any, int]:
    import miniaudio

    nch = 0
    sr = 0
    if len(raw) >= 42 and raw[:4] == b"fLaC":
        block_type = raw[4] & 0x7F
        block_len = int.from_bytes(raw[5:8], "big")
        if block_type == 0 and block_len >= 34:
            packed = int.from_bytes(raw[18:26], "big")
            sr = (packed >> 44) & 0xFFFFF
            nch = ((packed >> 41) & 0x7) + 1
    dec = miniaudio.decode(
        raw,
        output_format=miniaudio.SampleFormat.FLOAT32,
        nchannels=nch,
        sample_rate=sr,
    )
    arr = np.frombuffer(dec.samples, dtype=np.float32).reshape(-1, dec.nchannels).copy()
    if not always_2d and dec.nchannels == 1:
        arr = arr[:, 0]
    return np.ascontiguousarray(arr, dtype=np.float32), int(dec.sample_rate)


def _decode_miniaudio_file(
    path: Path,
    *,
    always_2d: bool = False,
    start: int = 0,
    frames: int = -1,
) -> Tuple[Any, int]:
    import miniaudio

    info = read_audio_info(path)
    if start > 0 or frames >= 0:
        s = max(0, int(start))
        if frames == 0:
            empty = (
                np.zeros((0, info.channels), dtype=np.float32)
                if (always_2d or info.channels > 1)
                else np.zeros((0,), dtype=np.float32)
            )
            return empty, int(info.samplerate)
        chunk_frames = min(int(frames), 16384) if frames > 0 else 16384
        gen = miniaudio.stream_file(
            str(path),
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=info.channels,
            sample_rate=info.samplerate,
            frames_to_read=chunk_frames,
            seek_frame=s,
        )
        parts = []
        collected = 0
        try:
            for buf in gen:
                block = np.frombuffer(buf, dtype=np.float32).reshape(-1, info.channels).copy()
                if block.shape[0] == 0:
                    break
                parts.append(block)
                collected += block.shape[0]
                if frames > 0 and collected >= frames:
                    break
        finally:
            gen.close()
        if parts:
            arr = np.concatenate(parts, axis=0)
            if frames > 0:
                arr = arr[:frames]
        else:
            arr = np.zeros((0, info.channels), dtype=np.float32)
        if not always_2d and info.channels == 1:
            arr = arr[:, 0]
        return np.ascontiguousarray(arr, dtype=np.float32), int(info.samplerate)

    dec = miniaudio.decode_file(
        str(path),
        output_format=miniaudio.SampleFormat.FLOAT32,
        nchannels=info.channels,
        sample_rate=info.samplerate,
    )
    arr = np.frombuffer(dec.samples, dtype=np.float32).reshape(-1, dec.nchannels).copy()
    if not always_2d and dec.nchannels == 1:
        arr = arr[:, 0]
    return np.ascontiguousarray(arr, dtype=np.float32), int(dec.sample_rate)


def read_audio_array(
    source: Union[str, Path, bytes, io.BytesIO],
    *,
    always_2d: bool = False,
    start: int = 0,
    frames: int = -1,
) -> Tuple[Any, int]:
    """Decode WAV natively and FLAC/MP3/etc. via MIT `miniaudio` (zero FFmpeg/libsndfile1)."""
    def _slice(arr: Any) -> Any:
        if start > 0 or frames >= 0:
            s = max(0, int(start))
            e = None if frames < 0 else s + int(frames)
            return np.ascontiguousarray(arr[s:e], dtype=np.float32)
        return arr

    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
            arr, sr = _decode_wav_bytes(raw, always_2d=always_2d)
            return _slice(arr), sr
        try:
            arr, sr = _decode_miniaudio_bytes(raw, always_2d=always_2d)
            return _slice(arr), sr
        except ImportError as exc:
            logger.debug(f"miniaudio unavailable while decoding non-WAV bytes: {exc}")
        if torchaudio is not None:
            wav, sr = torchaudio.load(io.BytesIO(raw))
            arr = wav.float().cpu().numpy().T
            if not always_2d and arr.shape[1] == 1:
                arr = arr[:, 0]
            return _slice(np.ascontiguousarray(arr, dtype=np.float32)), int(sr)
        raise RuntimeError("Cannot decode non-WAV bytes without miniaudio or torchaudio")

    if isinstance(source, io.BytesIO):
        return read_audio_array(source.getvalue(), always_2d=always_2d, start=start, frames=frames)

    path = Path(source)
    with path.open("rb") as fh:
        head = fh.read(12)
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        arr, sr = _decode_wav_bytes(path.read_bytes(), always_2d=always_2d)
        return _slice(arr), sr

    try:
        return _decode_miniaudio_file(path, always_2d=always_2d, start=start, frames=frames)
    except ImportError as exc:
        logger.debug(f"miniaudio unavailable while decoding file {path}: {exc}")

    if torchaudio is not None:
        wav, sr = torchaudio.load(str(path))
        arr = wav.float().cpu().numpy().T
        if not always_2d and arr.shape[1] == 1:
            arr = arr[:, 0]
        return _slice(np.ascontiguousarray(arr, dtype=np.float32)), int(sr)
    raise RuntimeError(f"Cannot read non-WAV audio file without miniaudio or torchaudio: {path}")


def write_audio_array(
    out_path: Union[str, Path],
    data: Any,
    sample_rate: int = 48000,
    audio_format: str = "wav",
    *,
    channels_first: bool = False,
    preserve_mono: bool = False,
    dither: bool = True,
    bit_depth: Optional[int] = None,
) -> Path:
    """Write WAV (16/24/32f) or FLAC via MIT `dsp` (or direct RIFF/PCM16 fast-path)."""
    fmt = (audio_format or "wav").strip().lower()
    target = Path(out_path)
    sr = int(sample_rate)

    if np is not None:
        arr = np.asarray(data)
        data_tc = arr.T if (channels_first and arr.ndim == 2) else arr
        is_mono = (data_tc.ndim == 1) or (data_tc.ndim == 2 and data_tc.shape[1] == 1)
        is_int16 = bool(np.issubdtype(data_tc.dtype, np.integer))
    else:
        if channels_first and len(data) > 0 and isinstance(data[0], (list, tuple, array)):
            ch_count = len(data)
            fr_count = len(data[0])
            data_tc = [[data[c][f] for c in range(ch_count)] for f in range(fr_count)]
            is_mono = ch_count == 1
            first_sample = data[0][0] if fr_count > 0 else 0.0
        else:
            data_tc = data
            is_2d = len(data_tc) > 0 and isinstance(data_tc[0], (list, tuple, array))
            is_mono = (not is_2d) or (len(data_tc[0]) == 1)
            first_sample = data_tc[0][0] if (is_2d and len(data_tc[0]) > 0) else (data_tc[0] if len(data_tc) > 0 else 0.0)
        is_int16 = isinstance(first_sample, int) and not isinstance(first_sample, bool)

    if fmt in ("wav", "wav16") and (is_int16 or not dither):
        dest = target.with_suffix(".wav")
        pcm_bytes, frames, channels = _pack_pcm16_payload(data_tc)
        block_align = channels * 2
        byte_rate = sr * block_align
        data_size = frames * block_align
        riff_size = 36 + data_size
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            riff_size,
            b"WAVE",
            b"fmt ",
            16,
            1,  # WAVE_FORMAT_PCM
            channels,
            sr,
            byte_rate,
            block_align,
            16,
            b"data",
            data_size,
        )
        with dest.open("wb") as fh:
            fh.write(header)
            fh.write(pcm_bytes)
        return dest

    dsp = _try_import_dsp()
    ch_first_f32 = _to_channels_first_f32(data, channels_first=channels_first) if np is not None else data

    if fmt == "flac":
        dest = target.with_suffix(".flac")
        flac_bits = 16 if bit_depth == 16 else 24
        if dsp is not None and callable(getattr(dsp, "encode_flac", None)):
            encoded = dsp.encode_flac(ch_first_f32, sample_rate=sr, bit_depth=flac_bits)
            dest.write_bytes(encoded)
            return dest
        if torchaudio is not None and torch is not None:
            t = torch.from_numpy(ch_first_f32 if ch_first_f32.ndim == 2 else ch_first_f32[None, :])
            torchaudio.save(str(dest), t, sr, format="flac")
            return dest
        raise RuntimeError("MIT `dsp` package is required for zero-LGPL FLAC encoding")

    if fmt in ("wav", "wav16", "wav24", "wav32"):
        dest = target.with_suffix(".wav")
        bit_depth = 32 if fmt == "wav32" else (24 if fmt == "wav24" else 16)
        if not (preserve_mono and is_mono) and dsp is not None and callable(getattr(dsp, "encode_wav", None)):
            encoded = dsp.encode_wav(ch_first_f32, sample_rate=sr, bit_depth=bit_depth)
            dest.write_bytes(encoded)
            return dest
        dest.write_bytes(_encode_wav_bytes_pure(data_tc, sr, bit_depth))
        return dest

    if fmt == "mp3":
        dest = target.with_suffix(".mp3")
        encode_mp3 = getattr(dsp, "encode_mp3", None) if dsp is not None else None
        if callable(encode_mp3):
            dest.write_bytes(encode_mp3(ch_first_f32, sample_rate=sr))
            return dest
        raise RuntimeError("MP3 encoding requires dsp.encode_mp3; use 'wav', 'wav32', or 'flac'.")

    raise RuntimeError(
        f"Unsupported zero-LGPL audio format '{fmt}'. Supported formats: 'wav', 'wav24', 'wav32', 'flac'."
    )


def measure_loudness_array(
    audio: Any,
    sample_rate: int = 48000,
    *,
    channels_first: bool = True,
) -> dict[str, Any]:
    """Measure ITU-R BS.1770-4 loudness via MIT `dsp.measure_loudness`."""
    ch_first = _to_channels_first_f32(audio, channels_first=channels_first)
    dsp = _try_import_dsp()
    if dsp is not None and callable(getattr(dsp, "measure_loudness", None)):
        return dict(dsp.measure_loudness(ch_first, sample_rate=int(sample_rate)))
    rms = float(np.sqrt(np.mean(np.square(ch_first, dtype=np.float64)))) if ch_first.size else 0.0
    peak = float(np.max(np.abs(ch_first))) if ch_first.size else 0.0
    lufs = 20.0 * math.log10(max(rms, 1e-10)) - 0.691
    tp = 20.0 * math.log10(max(peak, 1e-10))
    return {"lufs_i": lufs, "lra": 0.0, "true_peak_dbtp": tp, "phase_corr": 1.0}


def normalize_loudness_array(
    audio: Any,
    sample_rate: int = 48000,
    *,
    target_lufs: float = -14.0,
    ceiling_dbtp: float = -1.0,
    channels_first: bool = True,
) -> Tuple[Any, dict[str, Any]]:
    """Normalize loudness to ITU-R BS.1770-4 target + true-peak ceiling via MIT `dsp.normalize_loudness`."""
    ch_first = _to_channels_first_f32(audio, channels_first=channels_first)
    dsp = _try_import_dsp()
    if dsp is not None and callable(getattr(dsp, "normalize_loudness", None)):
        norm, metrics = dsp.normalize_loudness(
            ch_first,
            target_lufs=float(target_lufs),
            ceiling_dbtp=float(ceiling_dbtp),
            sample_rate=int(sample_rate),
            mode=3,
        )
        out = np.ascontiguousarray(norm, dtype=np.float32)
        return (out if channels_first else np.ascontiguousarray(out.T, dtype=np.float32)), dict(metrics)
    rms = float(np.sqrt(np.mean(np.square(ch_first, dtype=np.float64)))) if ch_first.size else 0.0
    if rms < 1e-6:
        out = ch_first if ch_first.ndim == 2 else np.stack([ch_first, ch_first], axis=0)
        return (out if channels_first else out.T), {"applied_gain_db": 0.0, "lufs_i": -70.0}
    target_rms = 10.0 ** ((float(target_lufs) + 0.691) / 20.0)
    gain = min(8.0, max(0.125, target_rms / rms))
    ceiling_lin = 10.0 ** (float(ceiling_dbtp) / 20.0)
    scaled = ch_first * np.float32(gain)
    peak = float(np.max(np.abs(scaled)))
    if peak > ceiling_lin:
        scaled = scaled * np.float32(ceiling_lin / peak)
    out = np.ascontiguousarray(np.clip(scaled, -1.0, 1.0), dtype=np.float32)
    if out.ndim == 1:
        out = np.stack([out, out], axis=0)
    return (out if channels_first else np.ascontiguousarray(out.T, dtype=np.float32)), {
        "applied_gain_db": 20.0 * math.log10(max(gain, 1e-6)),
        "lufs_i": float(target_lufs),
    }


def apply_fade(
    audio_data: Union[torch.Tensor, np.ndarray],
    fade_in_samples: int = 0,
    fade_out_samples: int = 0,
) -> Union[torch.Tensor, np.ndarray]:
    """Apply linear fade in and/or fade out to audio data.

    Args:
        audio_data: Audio data as torch.Tensor [channels, samples] or numpy.ndarray.
        fade_in_samples: Number of samples for fade in ramp (0 = no fade in).
        fade_out_samples: Number of samples for fade out ramp (0 = no fade out).

    Returns:
        Audio data with fades applied, in the same format as input.
    """
    if fade_in_samples <= 0 and fade_out_samples <= 0:
        return audio_data

    is_tensor = isinstance(audio_data, torch.Tensor)
    if is_tensor:
        audio = audio_data.clone()
        total_samples = audio.shape[-1]
    else:
        audio = audio_data.copy()
        total_samples = audio.shape[-1]

    if fade_in_samples > 0:
        actual_in = min(fade_in_samples, total_samples)
        if is_tensor:
            ramp = torch.linspace(0.0, 1.0, actual_in, dtype=audio.dtype, device=audio.device)
            audio[..., :actual_in] = audio[..., :actual_in] * ramp
        else:
            ramp = np.linspace(0.0, 1.0, actual_in, dtype=np.float32)
            audio[..., :actual_in] = audio[..., :actual_in] * ramp

    if fade_out_samples > 0:
        actual_out = min(fade_out_samples, total_samples)
        if is_tensor:
            ramp = torch.linspace(1.0, 0.0, actual_out, dtype=audio.dtype, device=audio.device)
            audio[..., total_samples - actual_out:] = audio[..., total_samples - actual_out:] * ramp
        else:
            ramp = np.linspace(1.0, 0.0, actual_out, dtype=np.float32)
            audio[..., total_samples - actual_out:] = audio[..., total_samples - actual_out:] * ramp

    return audio


def normalize_audio(audio_data: Union[torch.Tensor, np.ndarray], target_db: float = -1.0) -> Union[torch.Tensor, np.ndarray]:
    """
    Apply peak normalization to audio data.
    
    Args:
        audio_data: Audio data as torch.Tensor or numpy.ndarray
        target_db: Target peak level in dB (default: -1.0)
        
    Returns:
        Normalized audio data in the same format as input
    """
    # Create a copy to avoid modifying original in-place
    if isinstance(audio_data, torch.Tensor):
        audio = audio_data.clone()
        is_tensor = True
    else:
        audio = audio_data.copy()
        is_tensor = False
        
    # Calculate current peak
    if is_tensor:
        peak = torch.max(torch.abs(audio))
    else:
        peak = np.max(np.abs(audio))
        
    # Handle silence/near-silence to avoid division by zero or extreme gain
    if peak < 1e-6:
        return audio_data
        
    # Convert target dB to linear amplitude
    target_amp = 10 ** (target_db / 20.0)
    
    # Calculate needed gain
    gain = target_amp / peak
    
    # Apply gain
    audio = audio * gain
    
    return audio



class AudioSaver:
    """Audio saving and transcoding utility class"""

    MP3_DEFAULT_BITRATE = "128k"
    MP3_ALLOWED_BITRATES = {"128k", "192k", "256k", "320k"}
    MP3_DEFAULT_SAMPLE_RATE = 48000
    MP3_ALLOWED_SAMPLE_RATES = {44100, 48000}
    
    def __init__(self, default_format: str = "flac"):
        """
        Initialize audio saver
        
        Args:
            default_format: Default save format ('flac', 'wav', 'wav24', 'wav32', 'mp3')
        """
        self.default_format = default_format.lower()
        if self.default_format not in ["flac", "wav", "wav24", "wav32", "mp3"]:
            logger.warning(f"Unsupported format {default_format}, using 'flac'")
            self.default_format = "flac"

    def save_audio(
        self,
        audio_data: Union[Any, Any],
        output_path: Union[str, Path],
        sample_rate: int = 48000,
        format: Optional[str] = None,
        channels_first: bool = True,
        mp3_bitrate: Optional[str] = None,
        mp3_sample_rate: Optional[int] = None,
        dither: Optional[bool] = None,
    ) -> str:
        """Save audio data via zero-LGPL MIT `dsp` / stdlib `wave`."""
        _ = mp3_bitrate, mp3_sample_rate
        fmt = (format or self.default_format).lower()
        if fmt not in ["flac", "wav", "wav24", "wav32", "mp3"]:
            logger.warning(f"Unsupported format {fmt}, using {self.default_format}")
            fmt = self.default_format

        out_path = Path(output_path)
        tagged_exact = bool(getattr(audio_data, "_rawchunks_exact_pcm16", False))
        armed_exact = _consume_exact_pcm16_save(int(sample_rate)) if fmt in ("wav", "wav16") else False
        effective_dither = bool(dither) if dither is not None else not (tagged_exact or armed_exact)

        if torch is not None and isinstance(audio_data, torch.Tensor):
            if audio_data.dtype == torch.int16:
                arr = audio_data.detach().cpu().contiguous().numpy()
            else:
                arr = audio_data.detach().cpu().float().contiguous().numpy()
        elif np is not None:
            raw_arr = np.asarray(audio_data)
            arr = raw_arr if np.issubdtype(raw_arr.dtype, np.integer) else np.asarray(raw_arr, dtype=np.float32)
        else:
            arr = audio_data

        if np is not None and not channels_first and arr.ndim == 2 and arr.shape[0] > arr.shape[1]:
            arr = arr.T
            channels_first = True

        saved = write_audio_array(
            out_path,
            arr,
            sample_rate=int(sample_rate),
            audio_format=fmt,
            channels_first=channels_first,
            dither=effective_dither,
        )
        logger.debug(f"[AudioSaver] Saved audio to {saved} ({fmt}, {sample_rate}Hz, dither={effective_dither})")
        return str(saved)

    def convert_audio(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        output_format: str,
        remove_input: bool = False,
        mp3_bitrate: Optional[str] = None,
        mp3_sample_rate: Optional[int] = None,
    ) -> str:
        """Convert audio format using zero-LGPL audio readers/writers."""
        input_path = Path(input_path)
        output_path = Path(output_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        audio_np, sample_rate = read_audio_array(input_path, always_2d=True)
        saved = self.save_audio(
            audio_np.T,
            output_path,
            sample_rate=sample_rate,
            format=output_format,
            channels_first=True,
            mp3_bitrate=mp3_bitrate,
            mp3_sample_rate=mp3_sample_rate,
        )
        if remove_input:
            input_path.unlink()
            logger.debug(f"[AudioSaver] Removed input file: {input_path}")
        return saved
    
    def save_batch(
        self,
        audio_batch: Union[List[torch.Tensor], torch.Tensor],
        output_dir: Union[str, Path],
        file_prefix: str = "audio",
        sample_rate: int = 48000,
        format: Optional[str] = None,
        channels_first: bool = True,
        mp3_bitrate: Optional[str] = None,
        mp3_sample_rate: Optional[int] = None,
    ) -> List[str]:
        """
        Save audio batch
        
        Args:
            audio_batch: Audio batch, List[tensor] or tensor [batch, channels, samples]
            output_dir: Output directory
            file_prefix: File prefix
            sample_rate: Sample rate
            format: Audio format
            channels_first: Tensor format flag
            mp3_bitrate: Optional MP3 bitrate override (128k/192k/256k/320k)
            mp3_sample_rate: Optional MP3 sample rate override (44100/48000)

        Returns:
            List of saved file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Process batch
        if isinstance(audio_batch, torch.Tensor) and audio_batch.dim() == 3:
            # [batch, channels, samples]
            audio_list = [audio_batch[i] for i in range(audio_batch.shape[0])]
        elif isinstance(audio_batch, list):
            audio_list = audio_batch
        else:
            audio_list = [audio_batch]
        
        saved_paths = []
        for i, audio in enumerate(audio_list):
            output_path = output_dir / f"{file_prefix}_{i:04d}"
            saved_path = self.save_audio(
                audio,
                output_path,
                sample_rate=sample_rate,
                format=format,
                channels_first=channels_first,
                mp3_bitrate=mp3_bitrate,
                mp3_sample_rate=mp3_sample_rate,
            )
            saved_paths.append(saved_path)
        
        return saved_paths


def get_lora_weights_hash(dit_handler) -> str:
    """Compute an MD5 hash identifying the currently loaded LoRA adapter weights.

    Iterates over the handler's LoRA service registry to find adapter weight
    file paths, then hashes each file to produce a combined fingerprint.

    Args:
        dit_handler: DiT handler instance with LoRA state attributes.

    Returns:
        Hex digest string uniquely identifying the loaded LoRA weights,
        or empty string if no LoRA is active.
    """
    if not getattr(dit_handler, "lora_loaded", False):
        return ""
    if not getattr(dit_handler, "use_lora", False):
        return ""

    lora_service = getattr(dit_handler, "_lora_service", None)
    if lora_service is None or not lora_service.registry:
        return ""

    hash_obj = hashlib.sha256()
    found_any = False

    for adapter_name in sorted(lora_service.registry.keys()):
        meta = lora_service.registry[adapter_name]
        lora_path = meta.get("path")
        if not lora_path:
            continue

        # Try common weight file names at lora_path
        candidates = []
        if os.path.isfile(lora_path):
            candidates.append(lora_path)
        elif os.path.isdir(lora_path):
            for fname in (
                "adapter_model.safetensors",
                "adapter_model.bin",
            ):
                fpath = os.path.join(lora_path, fname)
                if os.path.isfile(fpath):
                    candidates.append(fpath)

        for fpath in candidates:
            try:
                with open(fpath, "rb") as f:
                    while True:
                        chunk = f.read(1 << 20)  # 1 MB chunks
                        if not chunk:
                            break
                        hash_obj.update(chunk)
                found_any = True
            except OSError:
                continue

    return hash_obj.hexdigest() if found_any else ""


def get_audio_file_hash(audio_file) -> str:
    """
    Get hash identifier for an audio file.
    
    Args:
        audio_file: Path to audio file (str) or file-like object
    
    Returns:
        Hash string or empty string
    """
    if audio_file is None:
        return ""
    
    try:
        if isinstance(audio_file, str):
            if os.path.exists(audio_file):
                with open(audio_file, 'rb') as f:
                    return hashlib.sha256(f.read()).hexdigest()
            return hashlib.sha256(audio_file.encode('utf-8')).hexdigest()
        elif hasattr(audio_file, 'name'):
            return hashlib.sha256(str(audio_file.name).encode('utf-8')).hexdigest()
        return hashlib.sha256(str(audio_file).encode('utf-8')).hexdigest()
    except Exception:
        return hashlib.sha256(str(audio_file).encode('utf-8')).hexdigest()


def generate_uuid_from_params(params_dict) -> str:
    """
    Generate deterministic UUID from generation parameters.
    Same parameters will always generate the same UUID.
    
    Args:
        params_dict: Dictionary of parameters
    
    Returns:
        UUID string
    """
    
    params_json = json.dumps(params_dict, sort_keys=True, ensure_ascii=False)
    hash_obj = hashlib.sha256(params_json.encode('utf-8'))
    hash_hex = hash_obj.hexdigest()
    uuid_str = f"{hash_hex[0:8]}-{hash_hex[8:12]}-{hash_hex[12:16]}-{hash_hex[16:20]}-{hash_hex[20:32]}"
    return uuid_str


def generate_uuid_from_audio_data(
    audio_data: Union[torch.Tensor, np.ndarray],
    seed: Optional[int] = None
) -> str:
    """
    Generate UUID from audio data (for caching/deduplication)
    
    Args:
        audio_data: Audio data
        seed: Optional seed value
    
    Returns:
        UUID string
    """
    if isinstance(audio_data, torch.Tensor):
        # Convert to numpy and calculate hash
        audio_np = audio_data.cpu().numpy()
    else:
        audio_np = audio_data
    
    # Calculate data hash
    data_hash = hashlib.sha256(audio_np.tobytes()).hexdigest()
    
    if seed is not None:
        combined = f"{data_hash}_{seed}"
        return hashlib.sha256(combined.encode()).hexdigest()
    
    return data_hash


# Global default instance
_default_saver = AudioSaver(default_format="flac")


def save_audio(
    audio_data: Union[torch.Tensor, np.ndarray],
    output_path: Union[str, Path],
    sample_rate: int = 48000,
    format: Optional[str] = None,
    channels_first: bool = True,
    mp3_bitrate: Optional[str] = None,
    mp3_sample_rate: Optional[int] = None,
    dither: Optional[bool] = None,
) -> str:
    """
    Convenience function: save audio (using default configuration)
    
    Args:
        audio_data: Audio data
        output_path: Output path
        sample_rate: Sample rate
        format: Format (default flac)
        channels_first: Tensor format flag
        mp3_bitrate: Optional MP3 bitrate override (128k/192k/256k/320k)
        mp3_sample_rate: Optional MP3 sample rate override (44100/48000)
        dither: Optional override for 16-bit WAV dithering (False preserves exact PCM16 samples)

    Returns:
        Saved file path
    """
    return _default_saver.save_audio(
        audio_data,
        output_path,
        sample_rate,
        format,
        channels_first,
        mp3_bitrate,
        mp3_sample_rate,
        dither=dither,
    )
