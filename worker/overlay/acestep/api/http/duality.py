"""MIT Mel-Band RoFormer Duality + KARA 2 student (3-stem lead/backing/instrumental).

Clean self-contained PyTorch port of musetric/lab LeadBackingRoformer (MIT) with
GPU-batched BF16 inference, exact Slaney mel filterbank, and exact algebraic
3-stem reconstruction (lead + backing + instrumental == mix, zero normalize_peak).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
import logging
import math
import os
from pathlib import Path
from threading import RLock
from typing import Any, Optional
import warnings

from einops import pack, rearrange, reduce, repeat, unpack
import numpy as np
from rotary_embedding_torch import RotaryEmbedding, apply_rotary_emb
import torch
from acestep.api.gpu import _cancellable_lock
from acestep.audio_utils import resample_audio
from torch import nn
from torch.nn import Module, ModuleList
import torch.nn.functional as F
from torch.nn.attention import SDPBackend

SAMPLE_RATE = 44100
CHANNELS = 2
N_FFT = 2048
HOP = 441
FRAMES = 1100
CHUNK_SAMPLES = HOP * (FRAMES - 1)  # 484,659 samples (~10.99 s)
VOCALS_STEP_SECONDS = 8
COUNTER_FLOOR = 1e-10
VOCALS, BACKING = 0, 1

_DUALITY_LOCK = RLock()
_DUALITY_MODEL: Optional["LeadBackingRoformer"] = None
_DUALITY_MODEL_KEY: Optional[tuple[str, str]] = None
_DUALITY_STREAM: Any = None
_backends_logged = {"value": False}


def _exists(val: Any) -> bool:
    return val is not None


def _default(val: Any, default_val: Any) -> Any:
    return val if _exists(val) else default_val


def _pack_one(t: torch.Tensor, pattern: str):
    return pack([t], pattern)


def _unpack_one(t: torch.Tensor, ps: Any, pattern: str) -> torch.Tensor:
    return unpack(t, ps, pattern)[0]


def _slaney_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
) -> np.ndarray:
    """Exact Slaney-normalized mel filterbank (0.0 max diff vs librosa.filters.mel)."""
    fmax = sr / 2.0 if fmax is None else fmax
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def _hz_to_mel(f: Any) -> np.ndarray:
        arr = np.asanyarray(f, dtype=np.float64)
        return np.where(
            arr >= min_log_hz,
            min_log_mel + np.log(np.maximum(arr, 1e-12) / min_log_hz) / logstep,
            arr / f_sp,
        )

    def _mel_to_hz(m: Any) -> np.ndarray:
        arr = np.asanyarray(m, dtype=np.float64)
        return np.where(
            arr >= min_log_mel,
            min_log_hz * np.exp(logstep * (arr - min_log_mel)),
            f_sp * arr,
        )

    fftfreqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    weights = np.zeros((n_mels, len(fftfreqs)), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights


def _row_chunks(batch: int, rows_per_batch: int, row_limit: int) -> int:
    if rows_per_batch > row_limit:
        raise ValueError(f"one batch row already spans {rows_per_batch} rows, past {row_limit}")
    parts = math.ceil(batch * rows_per_batch / row_limit)
    while math.ceil(batch / parts) * rows_per_batch > row_limit:
        parts += 1
    return parts


def _log_selected_backend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, backends: list[SDPBackend]) -> None:
    if not _backends_logged["value"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for backend in backends:
                try:
                    with torch.nn.attention.sdpa_kernel([backend]):
                        F.scaled_dot_product_attention(q[:1], k[:1], v[:1], dropout_p=0.0)
                    logging.debug("Duality SDPA backend: %s", backend.name)
                    break
                except Exception:
                    continue
        _backends_logged["value"] = True


class Attend(nn.Module):
    def __init__(self, dropout: float, flash: bool):
        super().__init__()
        self.dropout = dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.flash = flash
        self.q_block = 0
        self.softmax_rows = 0

    def flash_attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        backends = [
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ]
        _log_selected_backend(q, k, v, backends)
        with torch.nn.attention.sdpa_kernel(backends):
            return F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0
            )

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if self.flash:
            return self.flash_attn(q, k, v)
        scale = q.shape[-1] ** -0.5
        if self.q_block and q.shape[-2] > self.q_block:
            outputs = []
            for start in range(0, q.shape[-2], self.q_block):
                q_part = q[..., start : start + self.q_block, :]
                sim = torch.matmul(q_part, k.transpose(-1, -2)) * scale
                attn = self.attn_dropout(self.softmax(sim))
                outputs.append(torch.matmul(attn, v))
            return torch.cat(outputs, dim=-2)
        sim = torch.matmul(q, k.transpose(-1, -2)) * scale
        attn = self.attn_dropout(self.softmax(sim))
        return torch.matmul(attn, v)

    def softmax(self, sim: torch.Tensor) -> torch.Tensor:
        if self.softmax_rows:
            rows_per_batch = math.prod(sim.shape[1:-1])
            parts = _row_chunks(sim.shape[0], rows_per_batch, self.softmax_rows)
            if parts > 1:
                return torch.cat([c.softmax(dim=-1) for c in sim.chunk(parts)])
        return sim.softmax(dim=-1)


class RMSNorm(Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class FeedForward(Module):
    def __init__(self, dim: int, mult: float = 4, dropout: float = 0.0):
        super().__init__()
        dim_inner = int(dim * mult)
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, dim_inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_inner, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Attention(Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        rotary_embed: Any = None,
        flash: bool = True,
    ):
        super().__init__()
        self.heads = heads
        self.scale = dim_head**-0.5
        dim_inner = heads * dim_head
        self.rotary_embed = rotary_embed
        self.attend = Attend(flash=flash, dropout=dropout)
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(dim_inner, dim, bias=False), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
        if _exists(self.rotary_embed):
            q = self.rotary_embed.rotate_queries_or_keys(q)
            k = self.rotary_embed.rotate_queries_or_keys(k)
        out = self.attend(q, k, v)
        gates = self.to_gates(x)
        out = out * rearrange(gates, "b n h -> b h n 1").sigmoid()
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(Module):
    def __init__(
        self,
        *,
        dim: int,
        depth: int,
        dim_head: int = 64,
        heads: int = 8,
        attn_dropout: float = 0.0,
        ff_dropout: float = 0.0,
        ff_mult: float = 4,
        norm_output: bool = True,
        rotary_embed: Any = None,
        flash_attn: bool = True,
    ):
        super().__init__()
        self.layers = ModuleList([])
        for _ in range(depth):
            self.layers.append(
                ModuleList(
                    [
                        Attention(
                            dim=dim,
                            dim_head=dim_head,
                            heads=heads,
                            dropout=attn_dropout,
                            rotary_embed=rotary_embed,
                            flash=flash_attn,
                        ),
                        FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout),
                    ]
                )
            )
        self.norm = RMSNorm(dim) if norm_output else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class BandSplit(Module):
    def __init__(self, dim: int, dim_inputs: tuple[int, ...]):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_features = ModuleList(
            [nn.Sequential(RMSNorm(dim_in), nn.Linear(dim_in, dim)) for dim_in in dim_inputs]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        splits = x.split(self.dim_inputs, dim=-1)
        outs = [to_feature(split_input) for split_input, to_feature in zip(splits, self.to_features)]
        return torch.stack(outs, dim=-2)


def _mlp(
    dim_in: int,
    dim_out: int,
    dim_hidden: Optional[int] = None,
    depth: int = 1,
    activation: type[nn.Module] = nn.Tanh,
) -> nn.Sequential:
    dim_hidden = _default(dim_hidden, dim_in)
    net: list[nn.Module] = []
    dims = (dim_in, *((dim_hidden,) * depth), dim_out)
    for ind, (layer_dim_in, layer_dim_out) in enumerate(zip(dims[:-1], dims[1:])):
        net.append(nn.Linear(layer_dim_in, layer_dim_out))
        if ind < len(dims) - 2:
            net.append(activation())
    return nn.Sequential(*net)


class MaskEstimator(Module):
    def __init__(self, dim: int, dim_inputs: tuple[int, ...], depth: int, mlp_expansion_factor: int = 4):
        super().__init__()
        self.dim_inputs = dim_inputs
        dim_hidden = dim * mlp_expansion_factor
        self.to_freqs = ModuleList(
            [
                nn.Sequential(_mlp(dim, dim_in * 2, dim_hidden=dim_hidden, depth=depth), nn.GLU(dim=-1))
                for dim_in in dim_inputs
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bands = x.unbind(dim=-2)
        return torch.cat([mlp(band_features) for band_features, mlp in zip(bands, self.to_freqs)], dim=-1)


class MelBandRoformer(Module):
    def __init__(
        self,
        dim: int,
        *,
        depth: int,
        stereo: bool = False,
        num_stems: int = 1,
        time_transformer_depth: int = 2,
        freq_transformer_depth: int = 2,
        num_bands: int = 60,
        dim_head: int = 64,
        heads: int = 8,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        flash_attn: bool = True,
        mlp_expansion_factor: int = 4,
        sage_attention: bool = False,
        zero_dc: bool = True,
        use_torch_checkpoint: bool = False,
        skip_connection: bool = False,
        dim_freqs_in: int = 1025,
        sample_rate: int = 44100,
        stft_n_fft: int = 2048,
        stft_hop_length: int = 512,
        stft_win_length: int = 2048,
        stft_normalized: bool = False,
        stft_window_fn: Optional[Callable[..., torch.Tensor]] = None,
        mask_estimator_depth: int = 1,
        multi_stft_resolution_loss_weight: float = 1.0,
        multi_stft_resolutions_window_sizes: tuple[int, ...] = (4096, 2048, 1024, 512, 256),
        multi_stft_hop_size: int = 147,
        multi_stft_normalized: bool = False,
        multi_stft_window_fn: Callable[..., torch.Tensor] = torch.hann_window,
        match_input_audio_length: bool = False,
    ):
        super().__init__()
        self.stereo = stereo
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.mlp_expansion_factor = mlp_expansion_factor
        self.sage_attention = sage_attention
        self.zero_dc = zero_dc
        self.use_torch_checkpoint = use_torch_checkpoint
        self.skip_connection = skip_connection

        self.layers = ModuleList([])
        transformer_kwargs = dict(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            flash_attn=flash_attn,
        )
        time_rotary_embed = RotaryEmbedding(dim=dim_head)
        freq_rotary_embed = RotaryEmbedding(dim=dim_head)
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        Transformer(depth=time_transformer_depth, rotary_embed=time_rotary_embed, **transformer_kwargs),
                        Transformer(depth=freq_transformer_depth, rotary_embed=freq_rotary_embed, **transformer_kwargs),
                    ]
                )
            )

        self.stft_window_fn = partial(_default(stft_window_fn, torch.hann_window), stft_win_length)
        self.stft_kwargs = dict(
            n_fft=stft_n_fft,
            hop_length=stft_hop_length,
            win_length=stft_win_length,
            normalized=stft_normalized,
        )
        freqs = stft_n_fft // 2 + 1
        mel_fb = torch.from_numpy(_slaney_mel_filterbank(sr=sample_rate, n_fft=stft_n_fft, n_mels=num_bands))
        mel_fb[0][0] = 1.0
        mel_fb[-1, -1] = 1.0
        freqs_per_band = mel_fb > 0
        if not freqs_per_band.any(dim=0).all():
            raise ValueError("All frequency bins must be covered by mel bands")

        repeated_freq_indices = repeat(torch.arange(freqs), "f -> b f", b=num_bands)
        freq_indices = repeated_freq_indices[freqs_per_band]
        if stereo:
            freq_indices = repeat(freq_indices, "f -> f s", s=2)
            freq_indices = freq_indices * 2 + torch.arange(2)
            freq_indices = rearrange(freq_indices, "f s -> (f s)")

        self.register_buffer("freq_indices", freq_indices, persistent=False)
        self.register_buffer("freqs_per_band", freqs_per_band, persistent=False)
        num_freqs_per_band = reduce(freqs_per_band, "b f -> b", "sum")
        num_bands_per_freq = reduce(freqs_per_band, "b f -> f", "sum")
        self.register_buffer("num_freqs_per_band", num_freqs_per_band, persistent=False)
        self.register_buffer("num_bands_per_freq", num_bands_per_freq, persistent=False)

        freqs_per_bands_with_complex = tuple(2 * f * self.audio_channels for f in num_freqs_per_band.tolist())
        self.band_split = BandSplit(dim=dim, dim_inputs=freqs_per_bands_with_complex)
        self.mask_estimators = nn.ModuleList(
            [
                MaskEstimator(
                    dim=dim,
                    dim_inputs=freqs_per_bands_with_complex,
                    depth=mask_estimator_depth,
                    mlp_expansion_factor=mlp_expansion_factor,
                )
                for _ in range(num_stems)
            ]
        )
        self.multi_stft_resolution_loss_weight = multi_stft_resolution_loss_weight
        self.multi_stft_resolutions_window_sizes = multi_stft_resolutions_window_sizes
        self.multi_stft_n_fft = stft_n_fft
        self.multi_stft_window_fn = multi_stft_window_fn
        self.multi_stft_kwargs = dict(hop_length=multi_stft_hop_size, normalized=multi_stft_normalized)
        self.match_input_audio_length = match_input_audio_length

    def encode_stft(self, raw_audio: torch.Tensor) -> torch.Tensor:
        raw_audio, ps = _pack_one(raw_audio, "* t")
        stft_window = self.stft_window_fn().to(raw_audio.device)
        stft_repr = torch.stft(raw_audio, **self.stft_kwargs, window=stft_window, return_complex=True)
        stft_repr = torch.view_as_real(stft_repr)
        stft_repr = _unpack_one(stft_repr, ps, "* f t c")
        return rearrange(stft_repr, "b s f t c -> b (f s) t c")

    def average_masks(self, masks: torch.Tensor, stft_repr: torch.Tensor) -> torch.Tensor:
        device = stft_repr.device
        batch, stems = masks.shape[:2]
        masks_c = torch.view_as_complex(masks.contiguous()).type(stft_repr.dtype)
        scatter_indices = repeat(
            self.freq_indices.to(device),
            "f -> b n f t",
            b=batch,
            n=stems,
            t=stft_repr.shape[-1],
        )
        stft_repr_expanded = repeat(stft_repr, "b 1 ... -> b n ...", n=stems)
        masks_summed = torch.zeros_like(stft_repr_expanded).scatter_add_(2, scatter_indices, masks_c)
        denom = repeat(self.num_bands_per_freq.to(device), "f -> (f r) 1", r=self.audio_channels)
        return masks_summed / denom.clamp(min=1e-8)

    def istft_stems(self, stft_repr: torch.Tensor, length: Optional[int] = None) -> torch.Tensor:
        batch, stems = stft_repr.shape[:2]
        channels = self.audio_channels
        stft_window = self.stft_window_fn().to(stft_repr.device)
        packed = rearrange(stft_repr, "b n (f s) t -> (b n s) f t", s=channels)
        recon_audio = torch.istft(
            packed,
            **self.stft_kwargs,
            window=stft_window,
            return_complex=False,
            length=length,
        )
        return rearrange(recon_audio, "(b n s) t -> b n s t", b=batch, s=channels, n=stems)


def _down(x: torch.Tensor, p: int, axis: int) -> torch.Tensor:
    if p == 1:
        return x
    n = x.shape[axis]
    pad = (-n) % p
    if pad:
        tail = x.narrow(axis, n - 1, 1)
        x = torch.cat([x] + [tail] * pad, axis)
    shape = list(x.shape)
    shape[axis : axis + 1] = [shape[axis] // p, p]
    return x.reshape(shape).mean(axis + 1)


def _up(y: torch.Tensor, p: int, axis: int, n: int) -> torch.Tensor:
    return y if p == 1 else y.repeat_interleave(p, dim=axis).narrow(axis, 0, n)


def _merge_bands(x: torch.Tensor, first: int) -> torch.Tensor:
    high = x[:, :, first:]
    high = high.reshape(*high.shape[:2], high.shape[2] // 2, 2, high.shape[3]).mean(3)
    return torch.cat([x[:, :, :first], high], 2)


def _unmerge_bands(y: torch.Tensor, first: int) -> torch.Tensor:
    return torch.cat([y[:, :, :first], y[:, :, first:].repeat_interleave(2, dim=2)], 2)


class Rotary(nn.Module):
    def __init__(
        self,
        dim_head: int,
        scale: int = 1,
        positions: Optional[list[float]] = None,
        theta: float = 10000,
    ):
        super().__init__()
        self.scale = scale
        freqs = 1.0 / (theta ** (torch.arange(0, dim_head, 2)[: dim_head // 2].float() / dim_head))
        self.register_buffer("freqs", freqs)
        placed = None if positions is None else torch.tensor(positions, dtype=torch.float32)
        self.register_buffer("positions", placed, persistent=False)

    def rotate_queries_or_keys(self, t: torch.Tensor) -> torch.Tensor:
        with torch.autocast(t.device.type, enabled=False):
            if self.positions is None:
                pos = torch.arange(t.shape[-2], device=t.device, dtype=torch.float32) * self.scale
            else:
                pos = self.positions.to(t.device)
            freqs = torch.einsum("n,f->nf", pos, self.freqs.to(t.device)).repeat_interleave(2, dim=-1)
        return apply_rotary_emb(freqs, t, seq_dim=-2)


class LocalAttend(nn.Module):
    def __init__(self, window: int):
        super().__init__()
        self.window = window
        self._mask_cache: dict[tuple[int, str], torch.Tensor] = {}

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        seq_len = int(q.shape[-2])
        key = (seq_len, str(q.device))
        band = self._mask_cache.get(key)
        if band is None:
            i = torch.arange(seq_len, device=q.device)
            band = (i[:, None] - i[None, :]).abs() <= self.window
            if len(self._mask_cache) > 8:
                self._mask_cache.clear()
            self._mask_cache[key] = band
        return F.scaled_dot_product_attention(q, k, v, attn_mask=band)


class BandMap(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.linear(x)


class PooledMelBandRoformer(MelBandRoformer):
    def __init__(
        self,
        dim: int,
        *,
        pool: list[int],
        merged_bands_from: list[Optional[int]],
        time_window: list[Optional[int]],
        time_heads: list[int],
        band_map: list[bool],
        detail: list[Optional[list[str]]],
        mask_rank: int,
        mask_pool: int,
        ff_mult: Optional[list[float]] = None,
        ff_hidden: Optional[list[int]] = None,
        mask_hidden: Optional[int] = None,
        **kwargs: Any,
    ):
        kwargs.pop("mask_estimator_depth", None)
        super().__init__(dim, mask_estimator_depth=1, **kwargs)
        self.pool = pool
        self.merged_bands_from = merged_bands_from
        self.mask_pool = mask_pool
        self.detail_kinds = detail
        self.mask_hidden = mask_hidden or dim * 4
        heads = kwargs.get("heads", 8)
        dim_head = kwargs.get("dim_head", 64)
        flash = kwargs.get("flash_attn", True)
        ff_hidden = ff_hidden or [int(dim * mult) for mult in (ff_mult or [4] * len(pool))]

        for i, (time_t, band_t) in enumerate(self.layers):
            for layer in time_t.layers:
                if time_heads[i] != heads:
                    layer[0] = Attention(dim, heads=time_heads[i], dim_head=dim_head, flash=flash)
                    layer[0].to_out[0] = nn.Linear(time_heads[i] * dim_head, dim)
                layer[0].rotary_embed = Rotary(dim_head, scale=pool[i])
                if time_window[i]:
                    layer[0].attend = LocalAttend(max(1, time_window[i] // pool[i]))
                self._narrow(layer[1], dim, ff_hidden[i])
            if band_map[i]:
                self.layers[i][1] = BandMap(dim)
            else:
                positions = self._band_positions(merged_bands_from[i], kwargs.get("num_bands", 60))
                for layer in band_t.layers:
                    layer[0].rotary_embed = Rotary(dim_head, positions=positions)
                    self._narrow(layer[1], dim, ff_hidden[i])

        self.detail_paths = nn.ParameterDict()
        for i, kinds in enumerate(detail):
            if kinds:
                width = len(kinds) * dim
                self.detail_paths[f"w{i}"] = nn.Parameter(torch.zeros(width, dim))
                self.detail_paths[f"b{i}"] = nn.Parameter(torch.zeros(dim))

        self._low_rank_middle(dim, self.mask_hidden, mask_rank)

    def _low_rank_middle(self, dim: int, hidden: int, rank: int) -> None:
        for estimator in self.mask_estimators:
            for band in estimator.to_freqs:
                first_layer, tanh, last_layer = band[0]
                if hidden != first_layer.out_features:
                    first_layer = nn.Linear(dim, hidden)
                    last_layer = nn.Linear(hidden, last_layer.out_features)
                middle = nn.Sequential(nn.Linear(hidden, rank), nn.Linear(rank, hidden, bias=False))
                band[0] = nn.Sequential(first_layer, tanh, middle, nn.Tanh(), last_layer)

    @staticmethod
    def _band_positions(first: Optional[int], num_bands: int) -> Optional[list[float]]:
        if first is None:
            return None
        merged = [first + 2 * j + 0.5 for j in range((num_bands - first) // 2)]
        return list(range(first)) + merged

    @staticmethod
    def _narrow(ff: nn.Module, dim: int, inner: int) -> None:
        if inner != ff.net[1].out_features:
            ff.net[1], ff.net[4] = nn.Linear(dim, inner), nn.Linear(inner, dim)

    def _pair(self, i: int, x: torch.Tensor) -> torch.Tensor:
        time_t, band_t = self.layers[i]
        x = rearrange(x, "b t f d -> b f t d")
        x, ps = pack([x], "* t d")
        x = time_t(x)
        (x,) = unpack(x, ps, "* t d")
        x = rearrange(x, "b f t d -> b t f d")
        x, ps = pack([x], "* f d")
        x = band_t(x)
        (x,) = unpack(x, ps, "* f d")
        return x

    def _detail(self, i: int, x: torch.Tensor, coarse: Optional[torch.Tensor]) -> torch.Tensor:
        parts = {"x": x, "c": coarse, "d": None if coarse is None else x - coarse}
        features = torch.cat([parts[kind] for kind in (self.detail_kinds[i] or ())], -1)
        w, b = self.detail_paths[f"w{i}"], self.detail_paths[f"b{i}"]
        return features @ w.to(features.dtype) + b.to(features.dtype)

    def trunk(self, stft_repr: torch.Tensor) -> torch.Tensor:
        batch = stft_repr.shape[0]
        batch_arange = torch.arange(batch, device=stft_repr.device)[..., None]
        x = stft_repr[batch_arange, self.freq_indices.to(stft_repr.device)]
        x = self.band_split(rearrange(x, "b f t c -> b t (f c)"))

        for i, (k, first) in enumerate(zip(self.pool, self.merged_bands_from, strict=True)):
            with_detail = bool(self.detail_kinds[i])
            if k == 1 and first is None:
                y = self._pair(i, x)
                x = y + self._detail(i, x, None) if with_detail else y
                continue
            frames = x.shape[1]
            lo = _down(x, k, 1)
            if first is not None:
                lo = _merge_bands(lo, first)
            change = self._pair(i, lo) - lo
            coarse = None
            if with_detail:
                coarse = _up(_unmerge_bands(lo, first) if first is not None else lo, k, 1, frames)
            if first is not None:
                change = _unmerge_bands(change, first)
            y = x + _up(change, k, 1, frames)
            x = y + self._detail(i, x, coarse) if with_detail else y
        return x


class LeadBackingRoformer(PooledMelBandRoformer):
    def __init__(self, dim: int, *, split_hidden: int = 0, **kwargs: Any):
        super().__init__(dim, **kwargs)
        self.split_hidden = split_hidden
        self.split_estimator = nn.ModuleList(
            self._split_band(dim, dim_in) for dim_in in self.mask_estimators[0].dim_inputs
        )

    def _split_band(self, dim: int, dim_in: int) -> nn.Module:
        out = nn.Linear(self.split_hidden or self.mask_hidden, dim_in * 2)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
        if not self.split_hidden:
            return out
        return nn.Sequential(nn.Linear(dim, self.split_hidden), nn.Tanh(), out)

    def heads(self, x: torch.Tensor) -> torch.Tensor:
        frames = x.shape[1]
        bands = _down(x, self.mask_pool, 1).unbind(dim=-2)
        estimator = self.mask_estimators[0]
        vocals, backing = [], []
        for band, mlp, split in zip(bands, estimator.to_freqs, self.split_estimator, strict=True):
            body, glu = mlp[0], mlp[1]
            hidden = body[:-1](band)
            vocals.append(glu(body[-1](hidden)))
            backing.append(glu(split(band if self.split_hidden else hidden)))
        masks = torch.stack([torch.cat(vocals, -1), torch.cat(backing, -1)], dim=1)
        masks = _up(masks, self.mask_pool, 2, frames)
        return rearrange(masks, "b n t (f c) -> b n f t c", c=2)

    def net_forward(self, stft_repr: torch.Tensor) -> torch.Tensor:
        return self.heads(self.trunk(stft_repr))

    def stem_spectra(self, stft_repr: torch.Tensor, masks: torch.Tensor):
        mix = torch.view_as_complex(rearrange(stft_repr, "b f t c -> b 1 f t c").contiguous())
        averaged = self.average_masks(masks.float(), mix)
        vocals = mix * averaged[:, VOCALS : VOCALS + 1]
        backing = vocals * averaged[:, BACKING : BACKING + 1]
        return vocals, backing

    def separate(self, raw_audio: torch.Tensor, masks_dtype: Optional[torch.dtype] = None) -> dict[str, torch.Tensor]:
        stft_repr = self.encode_stft(raw_audio)
        if masks_dtype is None or raw_audio.device.type != "cuda":
            masks = self.net_forward(stft_repr)
        else:
            with torch.autocast("cuda", dtype=masks_dtype):
                masks = self.net_forward(stft_repr)
        vocals, backing = self.stem_spectra(stft_repr, masks)
        waves = self.istft_stems(torch.cat([vocals, backing], dim=1), raw_audio.shape[-1])
        vocals_wave, backing_wave = waves[:, VOCALS], waves[:, BACKING]
        return dict(
            vocals=vocals_wave,
            backing=backing_wave,
            lead=vocals_wave - backing_wave,
            instrumental=raw_audio - vocals_wave,
        )


@dataclass(frozen=True)
class PlanUnit:
    start: int
    length: int


@dataclass(frozen=True)
class UnitPlan:
    units: list[PlanUnit]
    chunk_samples: int
    weights: dict[int, np.ndarray]


def vocals_plan(sample_rate: int, samples: int, chunk_samples: int = CHUNK_SAMPLES) -> UnitPlan:
    step = min(VOCALS_STEP_SECONDS * sample_rate, chunk_samples)
    units: list[PlanUnit] = []
    offset = 0
    while offset < samples:
        if offset + chunk_samples <= samples:
            units.append(PlanUnit(offset, chunk_samples))
        elif samples >= chunk_samples:
            tail = PlanUnit(samples - chunk_samples, chunk_samples)
            if not units or units[-1].start != tail.start:
                units.append(tail)
            break
        else:
            units.append(PlanUnit(0, samples))
            break
        offset += step
    position = np.arange(chunk_samples, dtype=np.float32)
    table = (0.54 - 0.46 * np.cos(2.0 * np.pi * position / chunk_samples)).astype(np.float32)
    weights = {unit.length: table[: unit.length] for unit in units}
    return UnitPlan(units, chunk_samples, weights)


def default_duality_dir() -> Path:
    explicit = os.getenv("ACESTEP_DUALITY_DIR", "").strip()
    if explicit:
        return Path(explicit)
    for env_key in ("ACESTEP_CHECKPOINTS_DIR", "CHECKPOINTS_DIR"):
        root = os.getenv(env_key, "").strip()
        if root:
            return Path(root) / "voice" / "duality-kara2"
    return Path("/checkpoints/voice/duality-kara2")


def _get_duality_stream() -> Any:
    global _DUALITY_STREAM
    if torch.cuda.is_available():
        if _DUALITY_STREAM is None:
            _DUALITY_STREAM = torch.cuda.Stream()
        return _DUALITY_STREAM
    return None


def get_duality_model(
    model_dir: Optional[Path] = None,
    device: Optional[str] = None,
) -> LeadBackingRoformer:
    """Load GPU-resident Duality Kara2 student singleton strictly from local GCS-staged weights."""
    global _DUALITY_MODEL, _DUALITY_MODEL_KEY
    resolved_dir = Path(model_dir) if model_dir is not None else default_duality_dir()
    resolved_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (str(resolved_dir.resolve()), resolved_dev)
    with _cancellable_lock(_DUALITY_LOCK, poll_sec=0.25):
        if _DUALITY_MODEL is not None and _DUALITY_MODEL_KEY == key:
            return _DUALITY_MODEL
        import yaml
        from safetensors.torch import load_file

        config_path = resolved_dir / "config.yaml"
        weights_path = resolved_dir / "model.safetensors"
        if not config_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(
                f"Duality Kara2 weights missing in {resolved_dir} "
                f"(expected config.yaml and model.safetensors staged from GCS)"
            )
        with config_path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        model = LeadBackingRoformer(**cfg["model"])
        state = load_file(str(weights_path), device="cpu")
        model.load_state_dict(state, strict=True)
        model = model.to(resolved_dev).eval()
        _DUALITY_MODEL = model
        _DUALITY_MODEL_KEY = key
        return model


def warmup_duality_model(model: Optional[LeadBackingRoformer] = None) -> None:
    """Warm up cuFFT + FlashAttention kernels for Duality Kara2 on its isolated CUDA stream."""
    m = model if model is not None else get_duality_model()
    dev = next(m.parameters()).device
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else None
    stream = _get_duality_stream() if dev.type == "cuda" else None
    with _cancellable_lock(_DUALITY_LOCK, poll_sec=0.25), torch.inference_mode():
        if stream is not None:
            with torch.cuda.stream(stream):
                dummy = torch.zeros((1, CHANNELS, CHUNK_SAMPLES), dtype=torch.float32, device=dev)
                _ = m.separate(dummy, masks_dtype=dtype)
                del dummy
            stream.synchronize()
        else:
            dummy = torch.zeros((1, CHANNELS, 44100), dtype=torch.float32, device=dev)
            _ = m.separate(dummy, masks_dtype=None)
            del dummy


def _to_stereo_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    if arr.ndim == 2:
        if arr.shape[0] == 2:
            return np.ascontiguousarray(arr, dtype=np.float32)
        if arr.shape[1] == 2:
            return np.ascontiguousarray(arr.T, dtype=np.float32)
        if arr.shape[0] == 1:
            return np.repeat(arr, 2, axis=0)
        if arr.shape[1] == 1:
            return np.repeat(arr.T, 2, axis=0)
        return np.ascontiguousarray(arr[:2], dtype=np.float32)
    raise ValueError(f"Expected 1D or 2D audio, got shape {arr.shape}")


def _resample_stereo_hq(stereo: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return np.ascontiguousarray(stereo, dtype=np.float32)
    return resample_audio(stereo, src_sr, dst_sr, axis=-1)


def separate_stems(
    audio: np.ndarray,
    sample_rate: int,
    *,
    target_sr: int = 48000,
    model: Optional[LeadBackingRoformer] = None,
    model_dir: Optional[Path] = None,
    batch_size: Optional[int] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> dict[str, np.ndarray]:
    """Separate stereo mixture into exact algebraic 3-stem mix (lead, backing, instrumental, vocals).

    Never invokes normalize_peak(); at 44.1 kHz, ``lead + backing + instrumental == mix``
    identically to floating-point precision.
    """
    stereo_in = _to_stereo_float32(audio)
    orig_samples = int(stereo_in.shape[-1])
    if orig_samples == 0:
        empty = np.zeros((2, 0), dtype=np.float32)
        return {"lead": empty, "backing": empty.copy(), "vocals": empty.copy(), "instrumental": empty.copy()}

    mix_44k = _resample_stereo_hq(stereo_in, sample_rate, SAMPLE_RATE)
    n_44k = int(mix_44k.shape[-1])
    plan = vocals_plan(SAMPLE_RATE, n_44k, CHUNK_SAMPLES)

    m = model if model is not None else get_duality_model(model_dir=model_dir)
    dev = next(m.parameters()).device
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    masks_dtype = torch.bfloat16 if use_bf16 else None
    resolved_bs = batch_size or max(
        1,
        int(os.getenv("ACESTEP_DUALITY_BATCH_SIZE", "8" if dev.type == "cuda" else "2")),
    )
    stream = _get_duality_stream() if dev.type == "cuda" else None

    def _run_gpu_ola() -> tuple[np.ndarray, np.ndarray]:
        mix_t = torch.from_numpy(mix_44k).to(device=dev, dtype=torch.float32, non_blocking=True)
        vocals_acc = torch.zeros((CHANNELS, n_44k), dtype=torch.float32, device=dev)
        backing_acc = torch.zeros((CHANNELS, n_44k), dtype=torch.float32, device=dev)
        counter = torch.zeros((1, n_44k), dtype=torch.float32, device=dev)
        weight_tensors = {
            length: torch.from_numpy(w).to(device=dev, dtype=torch.float32)
            for length, w in plan.weights.items()
        }

        units = plan.units
        for b_start in range(0, len(units), resolved_bs):
            if cancel_check is not None:
                cancel_check()
            batch_units = units[b_start : b_start + resolved_bs]
            batch = torch.zeros((len(batch_units), CHANNELS, CHUNK_SAMPLES), dtype=torch.float32, device=dev)
            for idx, u in enumerate(batch_units):
                batch[idx, :, : u.length] = mix_t[:, u.start : u.start + u.length]
            stems = m.separate(batch, masks_dtype=masks_dtype)
            voc_out = stems["vocals"].float()
            bak_out = stems["backing"].float()
            for idx, u in enumerate(batch_units):
                w = weight_tensors[u.length]
                vocals_acc[:, u.start : u.start + u.length] += voc_out[idx, :, : u.length] * w
                backing_acc[:, u.start : u.start + u.length] += bak_out[idx, :, : u.length] * w
                counter[:, u.start : u.start + u.length] += w
            del batch, stems, voc_out, bak_out

        denom = counter.clamp(min=COUNTER_FLOOR)
        vocals_44k = (vocals_acc / denom).cpu().numpy()
        backing_44k = (backing_acc / denom).cpu().numpy()
        del mix_t, vocals_acc, backing_acc, counter, denom
        return vocals_44k, backing_44k

    with _cancellable_lock(_DUALITY_LOCK, poll_sec=0.25, cancel_check=cancel_check), torch.inference_mode():
        if stream is not None:
            with torch.cuda.stream(stream):
                vocals_44k, backing_44k = _run_gpu_ola()
            stream.synchronize()
        else:
            vocals_44k, backing_44k = _run_gpu_ola()

    # Exact algebraic complements at 44.1 kHz (zero normalize_peak):
    # lead + backing + instrumental == (vocals - backing) + backing + (mix - vocals) == mix
    lead_44k = vocals_44k - backing_44k
    inst_44k = mix_44k - vocals_44k

    expected_out_len = (
        orig_samples
        if target_sr == sample_rate
        else max(1, int(round(orig_samples * float(target_sr) / float(sample_rate))))
    )

    def _finalize(stem_44k: np.ndarray) -> np.ndarray:
        out = _resample_stereo_hq(stem_44k, SAMPLE_RATE, target_sr)
        if out.shape[-1] > expected_out_len:
            out = out[:, :expected_out_len]
        elif out.shape[-1] < expected_out_len:
            out = np.pad(out, ((0, 0), (0, expected_out_len - out.shape[-1])), mode="constant")
        return np.ascontiguousarray(out, dtype=np.float32)

    return {
        "lead": _finalize(lead_44k),
        "backing": _finalize(backing_44k),
        "vocals": _finalize(vocals_44k),
        "instrumental": _finalize(inst_44k),
    }
