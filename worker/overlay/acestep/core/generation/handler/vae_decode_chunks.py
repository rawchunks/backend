"""Chunk-level VAE decode helpers used by tiled decode orchestration."""

import math

import torch
from loguru import logger
from tqdm import tqdm


def _check_cancel() -> None:
    try:
        from acestep.api.http.cancel import check_active_job_cancelled
    except ImportError:
        return
    check_active_job_cancelled()


def _has_headroom_for_batched_decode(latents: torch.Tensor, min_free_gb: float = 16.0) -> bool:
    """Return True when CUDA has ample free VRAM to decode a multi-sample batch in one pass."""
    if latents.device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        free_bytes, _total_bytes = torch.cuda.mem_get_info(latents.device)
        return (free_bytes / (1024 ** 3)) >= min_free_gb
    except Exception:
        return False


def _get_active_chunk_wm_pipeline(latents: torch.Tensor):
    """Return active chunk watermark pipeline state when CUDA chunk pipelining applies."""
    if latents.device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        from acestep.api.http.watermark import get_active_chunk_watermark_pipeline
    except ImportError:
        return None
    return get_active_chunk_watermark_pipeline()


class VaeDecodeChunksMixin:
    """Implement chunked decode strategies for GPU and CPU-offload modes."""

    def _decode_chunk_fixed_length(self, latent_chunk: torch.Tensor, target_chunk_size: int) -> torch.Tensor:
        """Decode one latent chunk padded to exact ``target_chunk_size`` to prevent Triton recompiles."""
        orig_len = int(latent_chunk.shape[-1])
        if target_chunk_size > 0 and 0 < orig_len < target_chunk_size:
            pad_len = target_chunk_size - orig_len
            padded = torch.nn.functional.pad(latent_chunk, (0, pad_len), mode="replicate")
            decoder_output = self.vae.decode(padded)
            audio_full = decoder_output.sample
            del decoder_output, padded
            upsample_factor = audio_full.shape[-1] / target_chunk_size
            orig_audio_len = int(round(orig_len * upsample_factor))
            return audio_full[:, :, :orig_audio_len]
        decoder_output = self.vae.decode(latent_chunk)
        audio_chunk = decoder_output.sample
        del decoder_output
        return audio_chunk

    def _tiled_decode_inner(self, latents, chunk_size, overlap, offload_wav_to_cpu):
        """Run tiled decode with adaptive overlap and OOM fallbacks."""
        bsz, _channels, latent_frames = latents.shape

        # Batch-sequential decode saves peak VRAM on constrained GPUs; on 96 GB GPUs
        # with >=16 GB free VRAM, decode the batch directly in one GPU pass.
        if bsz > 1 and (offload_wav_to_cpu or not _has_headroom_for_batched_decode(latents)):
            logger.info(f"[tiled_decode] Batch size {bsz} > 1; decoding samples sequentially to save VRAM")
            per_sample_results = []
            for b_idx in range(bsz):
                single = latents[b_idx : b_idx + 1]
                decoded = self._tiled_decode_inner(single, chunk_size, overlap, offload_wav_to_cpu)
                per_sample_results.append(decoded.cpu() if decoded.device.type != "cpu" else decoded)
                self._empty_cache()
            result = torch.cat(per_sample_results, dim=0)
            if latents.device.type != "cpu" and not offload_wav_to_cpu:
                result = result.to(latents.device)
            return result

        min_overlap = 4  # Minimum floor to prevent audio artifacts at chunk boundaries
        effective_overlap = overlap
        while chunk_size - 2 * effective_overlap <= 0 and effective_overlap > min_overlap:
            effective_overlap = effective_overlap // 2
        # Enforce minimum overlap floor to avoid near-zero values that cause corruption
        if effective_overlap < min_overlap and overlap >= min_overlap:
            effective_overlap = min_overlap
        if effective_overlap != overlap:
            logger.warning(
                f"[tiled_decode] Reduced overlap from {overlap} to {effective_overlap} for chunk_size={chunk_size}"
            )
        overlap = effective_overlap

        if latent_frames <= chunk_size:
            _check_cancel()
            try:
                audio = self._decode_chunk_fixed_length(latents, chunk_size)
                wm_pipeline = None if offload_wav_to_cpu else _get_active_chunk_wm_pipeline(latents)
                if wm_pipeline is not None:
                    from acestep.api.http.watermark import (
                        finish_chunk_watermark_async,
                        launch_chunk_watermark_async,
                    )

                    pending = launch_chunk_watermark_async(
                        audio,
                        sample_rate=wm_pipeline.sample_rate,
                        code=wm_pipeline.code,
                        alpha=wm_pipeline.alpha,
                        clamp=False,
                    )
                    audio = finish_chunk_watermark_async([pending])
                    wm_pipeline.applied = True
                return audio
            except torch.cuda.OutOfMemoryError:
                logger.warning("[tiled_decode] OOM on direct decode, falling back to CPU VAE decode")
                self._empty_cache()
                return self._decode_on_cpu(latents)

        stride = chunk_size - 2 * overlap
        if stride <= 0:
            raise ValueError(f"chunk_size {chunk_size} must be > 2 * overlap {overlap}")

        num_steps = math.ceil(latent_frames / stride)

        if offload_wav_to_cpu:
            try:
                return self._tiled_decode_offload_cpu(
                    latents, bsz, latent_frames, stride, overlap, num_steps, chunk_size=chunk_size
                )
            except torch.cuda.OutOfMemoryError:
                logger.warning(
                    f"[tiled_decode] OOM during offload_cpu decode with chunk_size={chunk_size}, "
                    "falling back to CPU VAE decode"
                )
                self._empty_cache()
                return self._decode_on_cpu(latents)

        try:
            return self._tiled_decode_gpu(latents, stride, overlap, num_steps, chunk_size=chunk_size)
        except torch.cuda.OutOfMemoryError:
            logger.warning(
                f"[tiled_decode] OOM during GPU decode with chunk_size={chunk_size}, "
                "falling back to CPU offload path"
            )
            self._empty_cache()
            try:
                return self._tiled_decode_offload_cpu(
                    latents, bsz, latent_frames, stride, overlap, num_steps, chunk_size=chunk_size
                )
            except torch.cuda.OutOfMemoryError:
                logger.warning("[tiled_decode] OOM even with offload path, falling back to full CPU VAE decode")
                self._empty_cache()
                return self._decode_on_cpu(latents)

    def _tiled_decode_gpu(self, latents, stride, overlap, num_steps, chunk_size: int = 0):
        """Decode chunks on GPU, overlapping AudioSeal watermarking per chunk on ``_WATERMARK_STREAM``."""
        decoded_audio_list = []
        pending_wm_chunks = []
        wm_pipeline = _get_active_chunk_wm_pipeline(latents)
        launch_wm_fn = None
        finish_wm_fn = None
        if wm_pipeline is not None:
            from acestep.api.http.watermark import (
                finish_chunk_watermark_async,
                launch_chunk_watermark_async,
            )

            launch_wm_fn = launch_chunk_watermark_async
            finish_wm_fn = finish_chunk_watermark_async

        upsample_factor = None
        target_chunk_size = chunk_size if chunk_size > 0 else (stride + 2 * overlap)

        for i in tqdm(range(num_steps), desc="Decoding audio chunks", disable=self.disable_tqdm):
            _check_cancel()
            core_start = i * stride
            core_end = min(core_start + stride, latents.shape[-1])
            win_start = max(0, core_start - overlap)
            win_end = min(latents.shape[-1], core_end + overlap)

            latent_chunk = latents[:, :, win_start:win_end]
            audio_chunk = self._decode_chunk_fixed_length(latent_chunk, target_chunk_size)

            if upsample_factor is None:
                upsample_factor = audio_chunk.shape[-1] / latent_chunk.shape[-1]

            added_start = core_start - win_start
            trim_start = int(round(added_start * upsample_factor))
            added_end = win_end - core_end
            trim_end = int(round(added_end * upsample_factor))

            audio_len = audio_chunk.shape[-1]
            end_idx = audio_len - trim_end if trim_end > 0 else audio_len

            if wm_pipeline is not None and launch_wm_fn is not None:
                # Overlap AudioSeal watermarking of chunk i on _WATERMARK_STREAM with
                # VAE decoding of chunk i+1 on the default stream (keeping VAE's 2.56s
                # overlap margin so chunk boundaries are free of AudioSeal edge artifacts).
                pending_wm_chunks.append(
                    launch_wm_fn(
                        audio_chunk,
                        sample_rate=wm_pipeline.sample_rate,
                        trim_start=trim_start,
                        trim_end=end_idx,
                        code=wm_pipeline.code,
                        alpha=wm_pipeline.alpha,
                        clamp=False,
                    )
                )
            else:
                audio_core = audio_chunk[:, :, trim_start:end_idx]
                decoded_audio_list.append(audio_core)

        if wm_pipeline is not None and finish_wm_fn is not None and pending_wm_chunks:
            result = finish_wm_fn(pending_wm_chunks)
            wm_pipeline.applied = True
            return result

        return torch.cat(decoded_audio_list, dim=-1)

    def _tiled_decode_offload_cpu(self, latents, bsz, latent_frames, stride, overlap, num_steps, chunk_size: int = 0):
        """Decode chunks on GPU and copy trimmed audio cores to a CPU buffer."""
        _check_cancel()
        target_chunk_size = chunk_size if chunk_size > 0 else (stride + 2 * overlap)
        first_core_end = min(stride, latent_frames)
        first_win_end = min(latent_frames, first_core_end + overlap)
        first_latent_chunk = latents[:, :, 0:first_win_end]
        first_audio_chunk = self._decode_chunk_fixed_length(first_latent_chunk, target_chunk_size)

        upsample_factor = first_audio_chunk.shape[-1] / first_latent_chunk.shape[-1]
        audio_channels = first_audio_chunk.shape[1]

        total_audio_length = int(round(latent_frames * upsample_factor))
        final_audio = torch.zeros(bsz, audio_channels, total_audio_length, dtype=first_audio_chunk.dtype, device="cpu")

        first_added_end = first_win_end - first_core_end
        first_trim_end = int(round(first_added_end * upsample_factor))
        first_audio_len = first_audio_chunk.shape[-1]
        first_end_idx = first_audio_len - first_trim_end if first_trim_end > 0 else first_audio_len

        first_audio_core = first_audio_chunk[:, :, :first_end_idx]
        audio_write_pos = first_audio_core.shape[-1]
        final_audio[:, :, :audio_write_pos] = first_audio_core.cpu()

        del first_audio_chunk, first_audio_core, first_latent_chunk

        for i in tqdm(range(1, num_steps), desc="Decoding audio chunks", disable=self.disable_tqdm):
            _check_cancel()
            core_start = i * stride
            core_end = min(core_start + stride, latent_frames)
            win_start = max(0, core_start - overlap)
            win_end = min(latents.shape[-1], core_end + overlap)

            latent_chunk = latents[:, :, win_start:win_end]
            audio_chunk = self._decode_chunk_fixed_length(latent_chunk, target_chunk_size)

            added_start = core_start - win_start
            trim_start = int(round(added_start * upsample_factor))
            added_end = win_end - core_end
            trim_end = int(round(added_end * upsample_factor))

            audio_len = audio_chunk.shape[-1]
            end_idx = audio_len - trim_end if trim_end > 0 else audio_len
            audio_core = audio_chunk[:, :, trim_start:end_idx]

            core_len = audio_core.shape[-1]
            final_audio[:, :, audio_write_pos : audio_write_pos + core_len] = audio_core.cpu()
            audio_write_pos += core_len

            del audio_chunk, audio_core, latent_chunk

        return final_audio[:, :, :audio_write_pos]
