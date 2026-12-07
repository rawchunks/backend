from __future__ import annotations

import base64
import gc
import os
import subprocess
import wave
import zlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load as safetensors_load
from safetensors.torch import save as safetensors_save

from ltx_core.color.yuv import yuv420p_bt709_converter_
from ltx_core.types import Audio
from ltx_pipelines.chunks import PlaybackSegment
from ltx_pipelines.utils.media_io import decode_video_from_file

_FFMPEG_BASE = ("ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y")
_NVENC_BT709 = (
    "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", "19",
    "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
    "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart",
)


def release_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def encode_embeds_b64(video_encoding: torch.Tensor, audio_encoding: torch.Tensor) -> str:
    raw = safetensors_save(
        {
            "video_encoding": video_encoding.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "audio_encoding": audio_encoding.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
        }
    )
    return base64.b64encode(zlib.compress(raw, level=1)).decode("ascii")


def decode_embeds_b64(
    payload_b64: str, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    raw = zlib.decompress(base64.b64decode(payload_b64))
    tensors = safetensors_load(raw)
    return (
        tensors["video_encoding"].to(device=device, dtype=dtype),
        tensors["audio_encoding"].to(device=device, dtype=dtype),
    )


def has_audio_stream(src_path: Path) -> bool:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(src_path)],
        capture_output=True,
        text=True,
    )
    return "audio" in probe.stdout


def nvenc_pipe_cmd(
    *,
    width: int,
    height: int,
    fps: float,
    out_path: Path,
    audio_path: Path | None = None,
    copy_audio: bool = False,
) -> list[str]:
    cmd = [*_FFMPEG_BASE, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "pipe:0"]
    if audio_path is not None:
        cmd += ["-i", str(audio_path)]
        if copy_audio:
            cmd += ["-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest"]
    elif copy_audio:
        cmd += ["-map", "0:v:0", "-an"]
    cmd += [*_NVENC_BT709]
    if not copy_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"] if audio_path is not None else ["-an"]
    cmd.append(str(out_path))
    return cmd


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


def encode_segments_nvenc(
    segments: Iterator[PlaybackSegment],
    *,
    fps: float,
    out_path: Path,
    source_audio: Audio | None = None,
    collect_carry_frames: bool = False,
) -> torch.Tensor | None:
    """Hardware-accelerated Blackwell `h264_nvenc` MP4 writer (~0.10s for 97-145f 1080p vs ~3s CPU libx264).
    Converts float RGB `[0, 1]` `(F, H, W, 3)` directly to ITU-R BT.709 `yuv420p` on GPU via
    `ltx_core.color.yuv.yuv420p_bt709_converter_`."""
    collected_frames: list[torch.Tensor] = []
    collected_audio: list[torch.Tensor] = []
    audio_sr: int | None = None

    proc: subprocess.Popen[bytes] | None = None
    audio_wav_path: Path | None = None
    video_only_path = out_path.with_name(out_path.stem + ".nvenc_v.mp4")

    if source_audio is not None:
        audio_wav_path = out_path.with_name(out_path.stem + ".aud.wav")
        write_audio_wav(source_audio, audio_wav_path)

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

            if proc is None:
                target_out = out_path if audio_wav_path is not None else video_only_path
                cmd = nvenc_pipe_cmd(width=width, height=height, fps=fps, out_path=target_out, audio_path=audio_wav_path)
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

            assert proc.stdin is not None
            proc.stdin.write(i420.numpy().tobytes())

        if proc is None:
            raise RuntimeError("Video decode yielded zero frames")

        assert proc.stdin is not None
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait(timeout=60)
        if rc != 0:
            raise RuntimeError(f"h264_nvenc encode failed (rc={rc}): {stderr[-300:]}")

        if audio_wav_path is None:
            if collected_audio and audio_sr:
                gen_wav = out_path.with_name(out_path.stem + ".gen_aud.wav")
                write_audio_wav(Audio(waveform=torch.cat(collected_audio, dim=-1), sampling_rate=audio_sr), gen_wav)
                mux = subprocess.run(
                    [
                        *_FFMPEG_BASE, "-i", str(video_only_path), "-i", str(gen_wav),
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                        str(out_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                gen_wav.unlink(missing_ok=True)
                video_only_path.unlink(missing_ok=True)
                if mux.returncode != 0:
                    raise RuntimeError(f"audio mux failed: {mux.stderr[-300:]}")
            else:
                os.replace(video_only_path, out_path)

        return torch.cat(collected_frames, dim=0) if collected_frames else None
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        if audio_wav_path is not None:
            audio_wav_path.unlink(missing_ok=True)
        video_only_path.unlink(missing_ok=True)


def pad_carry_frames(vid: torch.Tensor, expected_frames: int) -> torch.Tensor:
    target = 25 if expected_frames >= 25 else 17
    if vid.shape[0] >= target:
        return vid[-target:].contiguous()
    pad = vid[:1].repeat(target - int(vid.shape[0]), 1, 1, 1)
    return torch.cat([pad, vid], dim=0).contiguous()


def decode_carry_mp4(path: Path, expected_frames: int) -> torch.Tensor:
    frames = list(decode_video_from_file(str(path), device=torch.device("cpu")))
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
    pad_dur = f"{target_sec + 0.25:.3f}"
    subprocess.run(
        [*_FFMPEG_BASE, "-i", str(src), "-af", f"apad=whole_dur={pad_dur}", "-t", pad_dur, "-ar", "48000", "-ac", "2", str(dest)],
        check=True,
        timeout=30,
    )
    return dest


def prepare_mask_video(src: Path, dest: Path, width: int, height: int, num_frames: int, fps: float) -> Path:
    is_image = src.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    inp = ["-loop", "1", "-framerate", str(fps), "-i", str(src)] if is_image else ["-i", str(src)]
    subprocess.run(
        [
            *_FFMPEG_BASE, *inp,
            "-vf", f"scale={width}:{height}:flags=bilinear,format=gray,format=yuv420p",
            "-frames:v", str(num_frames), "-r", str(fps),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-an", str(dest),
        ],
        check=True,
        timeout=30,
    )
    return dest


def prepare_source_video(src: Path, dest: Path, width: int, height: int, num_frames: int, fps: float) -> Path:
    subprocess.run(
        [
            *_FFMPEG_BASE, "-i", str(src),
            "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps={fps},format=yuv420p",
            "-frames:v", str(num_frames),
            "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "14",
            "-c:a", "aac", "-b:a", "192k", str(dest),
        ],
        check=True,
        timeout=60,
    )
    return dest
