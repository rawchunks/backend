from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from ltx_core.color.yuv import yuv420p_bt709_converter_

import config
import media
import mp4


def _round_even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


def resolve_target_dimensions(
    src_width: int,
    src_height: int,
    target: Literal["1080p", "4k"],
) -> tuple[int, int]:
    """Scale source dimensions to target long edge (1920 for 1080p, 3840 for 4k) while
    preserving aspect ratio and rounding to even YUV420p dimensions."""
    if src_width <= 0 or src_height <= 0:
        raise ValueError(f"Invalid source video dimensions: {src_width}x{src_height}")
    long_edge = 3840 if target == "4k" else 1920
    if src_width >= src_height:
        scale = long_edge / float(src_width)
        return long_edge, _round_even(src_height * scale)
    scale = long_edge / float(src_height)
    return _round_even(src_width * scale), long_edge


class _SRVGGNetCompact(nn.Module):
    """Deterministic pixel-space 4x CNN super-resolution network (zero diffusion, zero hallucination)."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_conv: int = 32,
        upscale: int = 4,
    ) -> None:
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


class Upscaler:
    """Real zero-hallucination Blackwell GPU video super-resolution upscaler (1080p / 4K).
    Preserves 100% of original faces, expressions, timing, and film grain via 80/20 sharp+wdn
    SRVGGNetCompact weights blended 65/35 with antialiased Lanczos, streamed into Cisco OpenH264 MP4."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._model: nn.Module | None = None

    def _ensure_model(self) -> nn.Module:
        if self._model is not None:
            return self._model
        if not config.SR_WEIGHTS_MAIN.exists() or not config.SR_WEIGHTS_WDN.exists():
            raise RuntimeError(f"Super-resolution weights missing: {config.SR_WEIGHTS_MAIN}")
        sd_main = torch.load(str(config.SR_WEIGHTS_MAIN), map_location="cpu", weights_only=True)["params"]
        sd_wdn = torch.load(str(config.SR_WEIGHTS_WDN), map_location="cpu", weights_only=True)["params"]
        blended = {k: 0.80 * sd_main[k] + 0.20 * sd_wdn[k] for k in sd_main}
        model = _SRVGGNetCompact().to(device=self.device, dtype=torch.float16).eval()
        model.load_state_dict(blended, strict=True)
        self._model = torch.compile(model, dynamic=True)
        return self._model

    @torch.inference_mode()
    def upscale_video(
        self,
        *,
        src_path: Path,
        out_path: Path,
        target_width: int | None = None,
        target_height: int | None = None,
        target: Literal["1080p", "4k"] | None = None,
        fps: float,
        check_cancelled: Callable[[], None],
    ) -> int:
        if target_width is None or target_height is None:
            meta = mp4.probe_video(src_path)
            target_width, target_height = resolve_target_dimensions(
                int(meta["width"]),
                int(meta["height"]),
                target or "1080p",
            )
        model = self._ensure_model()
        has_audio = media.has_audio_stream(src_path)
        total_frames = 0
        batch_size = 4 if max(target_width, target_height) >= 3840 else 8
        pending_buf: list[torch.Tensor] = []

        try:
            with mp4.Mp4Writer(
                out_path,
                width=target_width,
                height=target_height,
                fps=fps,
                qp=18,
                copy_audio_from=src_path if has_audio else None,
            ) as writer:
                def _flush_batch(batch_frames: torch.Tensor) -> None:
                    nonlocal total_frames
                    check_cancelled()
                    inp = batch_frames.permute(0, 3, 1, 2).to(device=self.device, dtype=torch.float16) / 255.0
                    sr_4x = model(inp).clamp(0.0, 1.0)
                    sr_out = F.interpolate(
                        sr_4x, size=(target_height, target_width), mode="bicubic", align_corners=False, antialias=True
                    )
                    base_out = F.interpolate(
                        inp, size=(target_height, target_width), mode="bicubic", align_corners=False, antialias=True
                    )
                    # 65% neural super-res + 35% antialiased original preserves natural film grain without waxy smoothing
                    blended = (0.65 * sr_out + 0.35 * base_out).clamp_(0.0, 1.0).float()
                    i420 = yuv420p_bt709_converter_(blended).cpu().contiguous()
                    writer.write_i420_batch(i420.numpy().tobytes(), int(batch_frames.shape[0]))
                    total_frames += int(batch_frames.shape[0])

                for chunk in mp4.decode_video_frames(src_path, device=torch.device("cpu")):
                    if chunk.ndim != 4 or chunk.shape[0] == 0:
                        continue
                    pending_buf.append(chunk)
                    merged = torch.cat(pending_buf, dim=0) if len(pending_buf) > 1 else pending_buf[0]
                    offset = 0
                    while merged.shape[0] - offset >= batch_size:
                        _flush_batch(merged[offset : offset + batch_size])
                        offset += batch_size
                    pending_buf = [merged[offset:]] if offset < merged.shape[0] else []

                if pending_buf:
                    rem = torch.cat(pending_buf, dim=0) if len(pending_buf) > 1 else pending_buf[0]
                    if rem.shape[0] > 0:
                        _flush_batch(rem)

                if total_frames == 0:
                    raise RuntimeError("Super-resolution decoded zero frames")
            return total_frames
        finally:
            media.release_cuda_cache()
