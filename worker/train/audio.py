"""Zero-LGPL/GPL audio I/O and polyphase resampling helpers for voice training & pretraining.

Uses MIT `dsp` (encode_wav, encode_flac), MIT `miniaudio` (native C FLAC/WAV decoding & O(1) seek),
PSF stdlib `wave`/`struct`, and BSD-3-Clause `scipy.signal.resample_poly`.
Zero `ffmpeg`, zero `libsndfile1`, zero `soundfile`, zero `soxr`, zero `torchcodec`.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
import struct
from typing import Any, Optional, Union
import wave

import numpy as np


@dataclass(frozen=True)
class AudioInfo:
    """Structured audio container header metadata."""

    frames: int
    samplerate: int
    channels: int
    bits_per_sample: int
    format: str = "WAV"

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
            fmt_tag, channels, sample_rate, _br, _ba, bits_per_sample = struct.unpack_from("<HHIIHH", buf, chunk_start)
            if fmt_tag == 0xFFFE and chunk_size >= 40:
                fmt_tag = struct.unpack_from("<H", buf, chunk_start + 24)[0]
        elif chunk_id == b"data":
            data_bytes = buf[chunk_start:chunk_end]
        pos = chunk_start + chunk_size + (chunk_size & 1)
    if data_bytes is None or channels <= 0 or sample_rate <= 0 or bits_per_sample <= 0:
        raise ValueError("Incomplete RIFF/WAVE header")
    return fmt_tag, channels, sample_rate, bits_per_sample, data_bytes


def _parse_flac_streaminfo(buf: bytes) -> AudioInfo:
    """Parse native FLAC STREAMINFO metadata block (bytes 0..42)."""
    if len(buf) < 42 or buf[:4] != b"fLaC":
        raise ValueError("Not a FLAC stream")
    block_type = buf[4] & 0x7F
    block_len = int.from_bytes(buf[5:8], "big")
    if block_type != 0 or block_len < 34:
        raise ValueError("Missing FLAC STREAMINFO block")
    # STREAMINFO starts at offset 8; bytes 10..18 inside STREAMINFO hold sr(20b), ch-1(3b), bps-1(5b), samples(36b)
    packed = int.from_bytes(buf[18:26], "big")
    sample_rate = (packed >> 44) & 0xFFFFF
    channels = ((packed >> 41) & 0x7) + 1
    bits_per_sample = ((packed >> 36) & 0x1F) + 1
    total_samples = packed & 0xFFFFFFFFF
    if sample_rate <= 0 or channels <= 0:
        raise ValueError("Invalid FLAC STREAMINFO metadata")
    return AudioInfo(
        frames=total_samples,
        samplerate=sample_rate,
        channels=channels,
        bits_per_sample=bits_per_sample,
        format="FLAC",
    )


def read_audio_info(source: Union[str, Path, bytes, io.BytesIO]) -> AudioInfo:
    """Inspect WAV or FLAC header metadata natively, falling back to torchaudio."""
    if isinstance(source, io.BytesIO):
        return read_audio_info(source.getvalue())
    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
            _fmt, ch, sr, bits, data = _parse_wav_chunks(raw)
            frames = len(data) // max(1, ch * max(1, bits // 8))
            return AudioInfo(frames=frames, samplerate=sr, channels=ch, bits_per_sample=bits, format="WAV")
        if len(raw) >= 42 and raw[:4] == b"fLaC":
            return _parse_flac_streaminfo(raw[:42])
        raise ValueError("Unsupported non-WAV/FLAC audio bytes")
    path = Path(source)
    with path.open("rb") as fh:
        head = fh.read(42)
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        _fmt, ch, sr, bits, data = _parse_wav_chunks(path.read_bytes())
        frames = len(data) // max(1, ch * max(1, bits // 8))
        return AudioInfo(frames=frames, samplerate=sr, channels=ch, bits_per_sample=bits, format="WAV")
    if len(head) >= 42 and head[:4] == b"fLaC":
        return _parse_flac_streaminfo(head)
    import miniaudio

    fmt = path.suffix.lstrip(".").upper() or "UNKNOWN"
    finfo = miniaudio.get_file_info(str(path))
    return AudioInfo(
        frames=int(finfo.num_frames),
        samplerate=int(finfo.sample_rate),
        channels=int(finfo.nchannels),
        bits_per_sample=int(getattr(finfo, "bit_width", 16) or 16),
        format=fmt,
    )


def _decode_wav_bytes(raw: bytes, *, always_2d: bool = False) -> tuple[np.ndarray, int]:
    fmt_tag, channels, sample_rate, bits, data = _parse_wav_chunks(raw)
    bpf = channels * (bits // 8)
    payload = data[: (len(data) // bpf) * bpf]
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


def _decode_miniaudio_bytes(raw: bytes, *, always_2d: bool = False) -> tuple[np.ndarray, int]:
    """Decode FLAC/WAV/etc. bytes in-process via MIT `miniaudio` preserving native SR & channels."""
    import miniaudio

    info = read_audio_info(raw)
    dec = miniaudio.decode(
        raw,
        output_format=miniaudio.SampleFormat.FLOAT32,
        nchannels=info.channels,
        sample_rate=info.samplerate,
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
) -> tuple[np.ndarray, int]:
    """Decode FLAC/WAV/etc. file via MIT `miniaudio` with O(1) seek_frame slicing when start/frames given."""
    import miniaudio

    info = read_audio_info(path)
    if start > 0 or frames >= 0:
        s = max(0, int(start))
        if frames == 0:
            empty = np.zeros((0, info.channels), dtype=np.float32) if (always_2d or info.channels > 1) else np.zeros((0,), dtype=np.float32)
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
        parts: list[np.ndarray] = []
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


_SINGLE_READ_MAX_BYTES = 4 * 1024 * 1024


def read_audio(
    source: Union[str, Path, bytes],
    *,
    always_2d: bool = False,
    start: int = 0,
    frames: int = -1,
) -> tuple[np.ndarray, int]:
    """Decode WAV natively or FLAC/etc. via MIT `miniaudio` -> ([T] or [T, C] float32, sr)."""
    def _slice(arr: np.ndarray) -> np.ndarray:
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
        arr, sr = _decode_miniaudio_bytes(raw, always_2d=always_2d)
        return _slice(arr), sr

    path = Path(source)
    with path.open("rb") as fh:
        raw = fh.read(_SINGLE_READ_MAX_BYTES + 1)
    if len(raw) <= _SINGLE_READ_MAX_BYTES:
        if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
            arr, sr = _decode_wav_bytes(raw, always_2d=always_2d)
            return _slice(arr), sr
        if len(raw) >= 42 and raw[:4] == b"fLaC":
            arr, sr = _decode_miniaudio_bytes(raw, always_2d=always_2d)
            return _slice(arr), sr
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        arr, sr = _decode_wav_bytes(path.read_bytes(), always_2d=always_2d)
        return _slice(arr), sr
    return _decode_miniaudio_file(path, always_2d=always_2d, start=start, frames=frames)


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int, *, axis: int = -1) -> np.ndarray:
    """High-quality polyphase FIR resampling via BSD-3-Clause scipy.signal.resample_poly."""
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
        half_len = 64 * max_rate
        # scipy.signal.resample_poly multiplies custom FIR windows by `up` internally — keep unity DC gain (sum=1).
        fir = firwin(2 * half_len + 1, 0.95 / float(max_rate), window=("kaiser", 12.0))
        out = resample_poly(arr, up, down, axis=axis, window=fir)
    else:
        out = resample_poly(arr, up, down, axis=axis, window=("kaiser", 12.0))
    return np.ascontiguousarray(out, dtype=np.float32)


def write_wav_float32_mono(path: Union[str, Path], mono: np.ndarray, sample_rate: int = 48000) -> Path:
    """Write a 32-bit IEEE float mono RIFF/WAVE file using PSF stdlib struct."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    f32 = np.clip(np.asarray(mono, dtype=np.float32).reshape(-1), -1.0, 1.0).astype("<f4", copy=False)
    pcm = np.ascontiguousarray(f32).tobytes()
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
        1,  # mono
        int(sample_rate),
        int(sample_rate) * 4,
        4,
        32,
        b"data",
        data_size,
    )
    dest.write_bytes(header + pcm)
    return dest


def write_wav_pcm16(path: Union[str, Path], audio: np.ndarray, sample_rate: int = 48000) -> Path:
    """Write a 16-bit PCM RIFF/WAVE file using MIT `dsp` or PSF stdlib `wave`."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    if arr.ndim == 2 and arr.shape[1] == 2:
        dsp = _try_import_dsp()
        if dsp is not None and callable(getattr(dsp, "encode_wav", None)):
            dest.write_bytes(dsp.encode_wav(np.ascontiguousarray(arr.T, dtype=np.float32), sample_rate=int(sample_rate), bit_depth=16))
            return dest
    channels = 1 if arr.ndim == 1 else int(arr.shape[1])
    i16 = np.ascontiguousarray(np.round(arr * 32767.0).astype("<i2"))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(i16.tobytes())
    dest.write_bytes(buf.getvalue())
    return dest


def write_audio(
    path: Union[str, Path],
    data: np.ndarray,
    sample_rate: int = 48000,
    *,
    subtype: Optional[str] = None,
    format: Optional[str] = None,
) -> Path:
    """Write WAV (16/24/32f) or FLAC using MIT `dsp` / PSF `wave`/`struct`."""
    dest = Path(path)
    fmt = (format or dest.suffix.lstrip(".") or "wav").strip().lower()
    sub = (subtype or "").strip().upper()
    if fmt == "flac":
        bit_depth = 24 if "24" in sub else 16
        return write_flac(dest, data, sample_rate=sample_rate, bit_depth=bit_depth)
    arr = np.clip(np.asarray(data, dtype=np.float32), -1.0, 1.0)
    if sub == "FLOAT":
        if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
            return write_wav_float32_mono(dest, arr, sample_rate=sample_rate)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dsp = _try_import_dsp()
        if dsp is not None and callable(getattr(dsp, "encode_wav", None)):
            dest.write_bytes(dsp.encode_wav(np.ascontiguousarray(arr.T, dtype=np.float32), sample_rate=int(sample_rate), bit_depth=32))
            return dest
        pcm = np.ascontiguousarray(arr.astype("<f4", copy=False)).tobytes()
        ch = int(arr.shape[1])
        data_size = len(pcm)
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            4 + 24 + 8 + data_size,
            b"WAVE",
            b"fmt ",
            16,
            3,
            ch,
            int(sample_rate),
            int(sample_rate) * ch * 4,
            ch * 4,
            32,
            b"data",
            data_size,
        )
        dest.write_bytes(header + pcm)
        return dest
    return write_wav_pcm16(dest, arr, sample_rate=sample_rate)


def write_flac(path: Union[str, Path], audio: np.ndarray, sample_rate: int = 48000, bit_depth: int = 16) -> Path:
    """Write a lossless FLAC file using pure-Rust MIT `dsp.encode_flac` (zero LGPL/GPL/FFmpeg)."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    dsp = _try_import_dsp()
    if dsp is None or not callable(getattr(dsp, "encode_flac", None)):
        raise RuntimeError("MIT `dsp.encode_flac` wheel is required for zero-LGPL FLAC encoding")
    ch_first = arr if arr.ndim == 1 else np.ascontiguousarray(arr.T, dtype=np.float32)
    dest.write_bytes(dsp.encode_flac(ch_first, sample_rate=int(sample_rate), bit_depth=int(bit_depth)))
    return dest
