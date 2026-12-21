from __future__ import annotations

import base64
import gc
import wave
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load as safetensors_load
from safetensors.torch import save as safetensors_save

from ltx_core.color.yuv import yuv420p_bt709_converter_
from ltx_core.types import Audio
from ltx_pipelines.chunks import PlaybackSegment

import mp4


def release_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def encode_embeds_bytes(video_encoding: torch.Tensor, audio_encoding: torch.Tensor) -> bytes:
    raw = safetensors_save(
        {
            "video_encoding": video_encoding.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "audio_encoding": audio_encoding.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
        }
    )
    return zlib.compress(raw, level=1)


def decode_embeds_bytes(
    raw_zbytes: bytes, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    raw = zlib.decompress(raw_zbytes)
    tensors = safetensors_load(raw)
    return (
        tensors["video_encoding"].to(device=device, dtype=dtype),
        tensors["audio_encoding"].to(device=device, dtype=dtype),
    )


def encode_embeds_b64(video_encoding: torch.Tensor, audio_encoding: torch.Tensor) -> str:
    return base64.b64encode(encode_embeds_bytes(video_encoding, audio_encoding)).decode("ascii")


def decode_embeds_b64(
    payload_b64: str, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    return decode_embeds_bytes(base64.b64decode(payload_b64), device, dtype)


def has_audio_stream(src_path: Path) -> bool:
    return mp4.has_audio_stream(src_path)


def write_audio_wav(audio: Audio, wav_path: Path) -> None:
    wf = audio.waveform.detach().to(device="cpu", dtype=torch.float32)
    if wf.ndim == 1:
        wf = wf.unsqueeze(0)
    elif wf.ndim == 3:
        wf = wf.squeeze(0)
    channels = int(wf.shape[0])
    pcm = (wf.clamp(-1.0, 1.0).transpose(0, 1).contiguous().numpy() * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(int(audio.sampling_rate))
        w.writeframes(pcm.tobytes())


def encode_segments(
    segments: Iterator[PlaybackSegment],
    *,
    fps: float,
    out_path: Path,
    source_audio: Audio | None = None,
    collect_carry_frames: bool = False,
    qp: int = 19,
) -> torch.Tensor | None:
    """Zero-GPL streaming Cisco OpenH264 BT.709 H.264 + MIT `dsp` MP3-in-MP4 (`0x6B`) `+faststart` writer.
    Converts float RGB `[0, 1]` `(F, H, W, 3)` directly to ITU-R BT.709 `yuv420p` on GPU via
    `ltx_core.color.yuv.yuv420p_bt709_converter_`."""
    collected_frames: list[torch.Tensor] = []
    collected_audio: list[torch.Tensor] = []
    audio_sr: int | None = None
    writer: mp4.Mp4Writer | None = None

    try:
        for seg in segments:
            raw_vid = seg.video.detach()
            if raw_vid.shape[0] == 0:
                continue

            height = int(raw_vid.shape[1])
            width = int(raw_vid.shape[2])

            if collect_carry_frames:
                if raw_vid.dtype == torch.uint8:
                    rgb_u8 = raw_vid.to("cpu", non_blocking=False).contiguous()
                else:
                    rgb_u8 = (
                        raw_vid.float().clamp(0.0, 1.0).mul_(255.0).round_()
                        .to(torch.uint8).to("cpu", non_blocking=False).contiguous()
                    )
                collected_frames.append(rgb_u8)

            if raw_vid.dtype == torch.uint8:
                vid_chw = raw_vid.movedim(-1, -3).to(dtype=torch.float32).div_(255.0).contiguous()
            else:
                vid_chw = raw_vid.movedim(-1, -3).clamp(0.0, 1.0).contiguous()
            i420 = yuv420p_bt709_converter_(vid_chw).to("cpu", non_blocking=False).contiguous()

            if source_audio is None and seg.audio is not None:
                aw = seg.audio.waveform.detach().to("cpu", dtype=torch.float32)
                if aw.ndim == 1:
                    aw = aw.unsqueeze(0)
                elif aw.ndim == 3:
                    aw = aw.squeeze(0)
                collected_audio.append(aw)
                audio_sr = int(seg.audio.sampling_rate)

            if writer is None:
                writer = mp4.Mp4Writer(
                    out_path,
                    width=width,
                    height=height,
                    fps=fps,
                    qp=qp,
                    audio_waveform=source_audio.waveform if source_audio is not None else None,
                    audio_sample_rate=int(source_audio.sampling_rate) if source_audio is not None else None,
                )

            arr_i420 = i420.numpy()
            i420_buf: bytes | bytearray | memoryview = (
                memoryview(arr_i420).cast("B")
                if isinstance(arr_i420, (bytes, bytearray, memoryview)) or hasattr(arr_i420, "__array_interface__")
                else arr_i420.tobytes()
            )
            writer.write_i420_batch(i420_buf, int(raw_vid.shape[0]))

        if writer is None:
            raise RuntimeError("Video decode yielded zero frames")

        if source_audio is None and collected_audio and audio_sr:
            writer.set_audio(audio_waveform=torch.cat(collected_audio, dim=-1), audio_sample_rate=audio_sr)

        writer.close()
        writer = None
        return torch.cat(collected_frames, dim=0) if collected_frames else None
    finally:
        if writer is not None:
            writer.__exit__(RuntimeError, None, None)


def pad_carry_frames(vid: torch.Tensor, expected_frames: int) -> torch.Tensor:
    target = 25 if expected_frames >= 25 else 17
    if vid.shape[0] >= target:
        return vid[-target:].contiguous()
    pad = vid[:1].repeat(target - int(vid.shape[0]), 1, 1, 1)
    return torch.cat([pad, vid], dim=0).contiguous()


def decode_carry_mp4(path: Path, expected_frames: int) -> torch.Tensor:
    frames = list(mp4.decode_video_frames(path, device=torch.device("cpu")))
    if not frames:
        raise ValueError("carry_video contains no decodable frames")
    return pad_carry_frames(torch.cat(frames, dim=0), expected_frames)


def trim_decoded_segments(
    segments: Iterator[PlaybackSegment],
    drop_frames: int,
    fps: float,
) -> Iterator[PlaybackSegment]:
    remaining_video = max(0, drop_frames)
    remaining_audio_sec = remaining_video / fps if remaining_video > 0 else 0.0
    for seg in segments:
        vid, aud = seg.video, seg.audio
        if remaining_video > 0:
            n = int(vid.shape[0])
            if n <= remaining_video:
                remaining_video -= n
                continue
            vid = vid[remaining_video:]
            if aud is not None and remaining_audio_sec > 0.0:
                drop_samples = int(round(remaining_audio_sec * aud.sampling_rate))
                if drop_samples < aud.waveform.shape[-1]:
                    aud = Audio(waveform=aud.waveform[..., drop_samples:], sampling_rate=aud.sampling_rate)
            remaining_video = 0
            remaining_audio_sec = 0.0
        yield PlaybackSegment(video=vid, audio=aud)


def trim_audio_prefix(source: Audio, drop_frames: int, fps: float) -> Audio:
    if drop_frames <= 0:
        return source
    drop_samples = int(round((drop_frames / fps) * source.sampling_rate))
    if drop_samples <= 0 or drop_samples >= source.waveform.shape[-1]:
        return source
    return Audio(waveform=source.waveform[..., drop_samples:], sampling_rate=source.sampling_rate)


def pad_audio_to_duration(src: Path, dest: Path, target_sec: float) -> Path:
    """Decode any audio/MP4 file, resample to 48 kHz stereo, zero-pad/trim to `target_sec + 0.25s`, and write PCM16 WAV."""
    decoded = mp4.decode_audio_raw(src)
    if decoded is None:
        raise RuntimeError(f"Audio source contains no decodable audio stream: {src}")
    audio_cf, src_sr = decoded
    target_sr = 48000
    resampled = mp4.resample_audio_array(audio_cf, src_sr, target_sr)
    target_samples = max(1, int(round((float(target_sec) + 0.25) * target_sr)))

    if mp4._has_real_numpy() and not isinstance(resampled, list):
        arr = np.asarray(resampled, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[0] == 1:
            stereo = np.repeat(arr, 2, axis=0)
        else:
            stereo = np.ascontiguousarray(arr[:2], dtype=np.float32)
        n_cur = int(stereo.shape[1])
        if n_cur < target_samples:
            padded = np.zeros((2, target_samples), dtype=np.float32)
            padded[:, :n_cur] = stereo
            stereo = padded
        else:
            stereo = np.ascontiguousarray(stereo[:, :target_samples], dtype=np.float32)
        return mp4.write_wav_pcm(dest, stereo, target_sr)

    ch_lists: list[list[float]] = [list(c) for c in resampled]
    if len(ch_lists) == 1:
        ch_lists = [ch_lists[0], list(ch_lists[0])]
    else:
        ch_lists = ch_lists[:2]
    out_lists: list[list[float]] = []
    for ch in ch_lists:
        if len(ch) < target_samples:
            out_lists.append(ch + [0.0] * (target_samples - len(ch)))
        else:
            out_lists.append(ch[:target_samples])
    return mp4.write_wav_pcm(dest, out_lists, target_sr)


def _gray_i420_from_pil(img: Any, width: int, height: int) -> bytes:
    gray = img.convert("L").resize((width, height), Image.Resampling.BILINEAR)
    y_bytes = gray.tobytes()
    uv_size = (width // 2) * (height // 2)
    neutral = b"\x80" * uv_size
    return y_bytes + neutral + neutral


def _scale_cover_crop_pil(img: Any, width: int, height: int) -> Any:
    rgb = img.convert("RGB")
    sw, sh = rgb.size
    if sw == width and sh == height:
        return rgb
    scale = max(width / float(sw), height / float(sh))
    nw = max(width, int(round(sw * scale)))
    nh = max(height, int(round(sh * scale)))
    resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
    left = (nw - width) // 2
    top = (nh - height) // 2
    return resized.crop((left, top, left + width, top + height))


def _rgb_frame_to_pil(frame: Any, width: int, height: int) -> Any:
    if isinstance(frame, (bytes, bytearray)):
        return Image.frombytes("RGB", (width, height), bytes(frame))
    return Image.fromarray(frame, mode="RGB")


def prepare_mask_video(src: Path, dest: Path, width: int, height: int, num_frames: int, fps: float) -> Path:
    """Convert a mask image or video into a `width x height` grayscale BT.709 H.264 MP4 of exact `num_frames`."""
    is_image = src.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    if is_image:
        with Image.open(src) as img:
            frame_i420 = _gray_i420_from_pil(img, width, height)
        with mp4.Mp4Writer(dest, width=width, height=height, fps=fps, qp=12) as writer:
            for _ in range(int(num_frames)):
                writer.write_i420(frame_i420)
        return dest

    meta = mp4.probe_video(src)
    src_fps = float(meta["fps"] or fps)
    src_w, src_h = int(meta["width"]), int(meta["height"])
    src_frames: list[Any] = []
    for chunk in mp4.decode_video_frames(src, device=None, chunk_size=16):
        if isinstance(chunk, list):
            src_frames.extend(chunk)
        else:
            for i in range(int(chunk.shape[0])):
                src_frames.append(chunk[i])
    if not src_frames:
        raise RuntimeError(f"Mask video contains no decodable frames: {src}")

    n_src = len(src_frames)
    with mp4.Mp4Writer(dest, width=width, height=height, fps=fps, qp=12) as writer:
        for out_i in range(int(num_frames)):
            src_i = min(n_src - 1, int(round(out_i * src_fps / float(fps))))
            pil_img = _rgb_frame_to_pil(src_frames[src_i], src_w, src_h)
            writer.write_i420(_gray_i420_from_pil(pil_img, width, height))
    return dest


def prepare_source_video(src: Path, dest: Path, width: int, height: int, num_frames: int, fps: float) -> Path:
    """Aspect-fill scale+crop, resample to `fps`, truncate/pad to `num_frames`, and write H.264 `+faststart` MP4."""
    meta = mp4.probe_video(src)
    src_fps = float(meta["fps"] or fps)
    src_w, src_h = int(meta["width"]), int(meta["height"])
    src_frames: list[Any] = []
    for chunk in mp4.decode_video_frames(src, device=None, chunk_size=16):
        if isinstance(chunk, list):
            src_frames.extend(chunk)
        else:
            for i in range(int(chunk.shape[0])):
                src_frames.append(chunk[i])
    if not src_frames:
        raise RuntimeError(f"Source video contains no decodable frames: {src}")

    n_src = len(src_frames)
    copy_audio = src if meta["has_audio"] else None
    with mp4.Mp4Writer(dest, width=width, height=height, fps=fps, qp=14, copy_audio_from=copy_audio) as writer:
        for out_i in range(int(num_frames)):
            src_i = min(n_src - 1, int(round(out_i * src_fps / float(fps))))
            cropped = _scale_cover_crop_pil(_rgb_frame_to_pil(src_frames[src_i], src_w, src_h), width, height)
            writer.write_rgb(cropped.tobytes())
    return dest
