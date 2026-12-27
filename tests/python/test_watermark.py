"""Unit tests for AudioSeal 0.2.1 48 kHz stereo residual watermarking and worker hooks."""

from __future__ import annotations

import ast
from contextlib import nullcontext
import importlib.util
import json
import math
from pathlib import Path
import sys
import types
from unittest.mock import Mock

import pytest

WORKER_DIR = Path(__file__).resolve().parents[2] / "worker"
OVERLAY = WORKER_DIR / "overlay"
WATERMARK_PATH = OVERLAY / "acestep/api/http/watermark.py"


def _load_watermark_module(name: str = "acestep.api.http.watermark"):
    spec = importlib.util.spec_from_file_location(name, WATERMARK_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _FakeTensor:
    """Minimal pure-Python N-D float/int tensor double for offline PyTorch-free CI."""

    def __init__(self, data, *, dtype: str = "float32", device: str = "cuda:0"):
        self._data = data
        self.dtype = dtype
        self.device = device
        self.shape = self._infer_shape(data)

    @staticmethod
    def _infer_shape(data) -> tuple[int, ...]:
        if isinstance(data, list):
            if not data:
                return (0,)
            return (len(data),) + _FakeTensor._infer_shape(data[0])
        return ()

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def _deep_copy(self, obj):
        if isinstance(obj, list):
            return [self._deep_copy(x) for x in obj]
        return obj

    def _map(self, obj, fn):
        if isinstance(obj, list):
            return [self._map(x, fn) for x in obj]
        return fn(obj)

    def _zip_map(self, a, b, fn):
        if isinstance(a, list) and isinstance(b, list):
            if a and isinstance(a[0], list) and (not b or not isinstance(b[0], list)):
                return [self._zip_map(row, b, fn) for row in a]
            if b and isinstance(b[0], list) and (not a or not isinstance(a[0], list)):
                return [self._zip_map(a, row, fn) for row in b]
            if len(a) == len(b):
                return [self._zip_map(x, y, fn) for x, y in zip(a, b)]
            if len(a) == 1:
                return [self._zip_map(a[0], y, fn) for y in b]
            if len(b) == 1:
                return [self._zip_map(x, b[0], fn) for x in a]
            raise ValueError(f"Broadcast mismatch: {len(a)} vs {len(b)}")
        if isinstance(a, list):
            return [self._zip_map(x, b, fn) for x in a]
        if isinstance(b, list):
            return [self._zip_map(a, y, fn) for y in b]
        return fn(a, b)

    def clone(self) -> "_FakeTensor":
        return _FakeTensor(self._deep_copy(self._data), dtype=self.dtype, device=self.device)

    def float(self) -> "_FakeTensor":
        return _FakeTensor(self._map(self._data, float), dtype="float32", device=self.device)

    def to(self, *args, device=None, dtype=None) -> "_FakeTensor":
        if args:
            first = args[0]
            if first in ("float32", "float16", "bfloat16", "int64"):
                dtype = first
            else:
                device = first
        new_dtype = dtype or self.dtype
        new_device = device or self.device
        conv = int if new_dtype == "int64" else float
        return _FakeTensor(self._map(self._data, conv), dtype=new_dtype, device=new_device)

    def contiguous(self) -> "_FakeTensor":
        return self

    def unsqueeze(self, dim: int) -> "_FakeTensor":
        d = dim if dim >= 0 else self.ndim + 1 + dim
        if d == 0:
            return _FakeTensor([self._deep_copy(self._data)], dtype=self.dtype, device=self.device)
        if d == 1 and self.ndim == 2:
            return _FakeTensor([[row[:]] for row in self._data], dtype=self.dtype, device=self.device)
        raise NotImplementedError(f"unsqueeze dim={dim} on shape={self.shape}")

    def squeeze(self, dim: int) -> "_FakeTensor":
        d = dim if dim >= 0 else self.ndim + dim
        if d == 0:
            assert self.shape[0] == 1
            return _FakeTensor(self._deep_copy(self._data[0]), dtype=self.dtype, device=self.device)
        if d == 1 and self.ndim == 3:
            assert self.shape[1] == 1
            return _FakeTensor([row[0][:] for row in self._data], dtype=self.dtype, device=self.device)
        raise NotImplementedError(f"squeeze dim={dim} on shape={self.shape}")

    def expand(self, *sizes: int) -> "_FakeTensor":
        assert self.ndim == 2 and self.shape[0] == 1 and len(sizes) == 2
        rows, cols = sizes
        assert cols == self.shape[1]
        return _FakeTensor([self._data[0][:] for _ in range(rows)], dtype=self.dtype, device=self.device)

    def clamp(self, lo: float, hi: float) -> "_FakeTensor":
        return _FakeTensor(
            self._map(self._data, lambda x: max(lo, min(hi, x))),
            dtype=self.dtype,
            device=self.device,
        )

    def mean(self, dim: int = 0, keepdim: bool = False) -> "_FakeTensor":
        assert dim == 0 and self.ndim == 2
        channels = len(self._data)
        length = len(self._data[0]) if channels else 0
        avg = [sum(self._data[c][i] for c in range(channels)) / channels for i in range(length)] if channels else []
        out = [avg] if keepdim else avg
        return _FakeTensor(out, dtype="float32", device=self.device)

    def _flatten(self, obj=None) -> list:
        cur = self._data if obj is None else obj
        if isinstance(cur, list):
            out = []
            for item in cur:
                out.extend(self._flatten(item))
            return out
        return [cur]

    def reshape(self, *shape: int) -> "_FakeTensor":
        assert shape == (-1,)
        return _FakeTensor(self._flatten(), dtype=self.dtype, device=self.device)

    def item(self):
        flat = self._flatten()
        assert len(flat) == 1
        return flat[0]

    def tolist(self):
        return self._deep_copy(self._data)

    def __getitem__(self, key):
        if isinstance(key, int):
            sub = self._data[key]
            if isinstance(sub, list):
                return _FakeTensor(self._deep_copy(sub), dtype=self.dtype, device=self.device)
            return _FakeTensor(sub, dtype=self.dtype, device=self.device)
        if isinstance(key, slice):
            return _FakeTensor(self._deep_copy(self._data[key]), dtype=self.dtype, device=self.device)
        if isinstance(key, tuple):
            if key[0] is Ellipsis:
                assert len(key) == 2 and isinstance(key[1], slice)
                sl = key[1]
                if self.ndim == 2:
                    return _FakeTensor([row[sl] for row in self._data], dtype=self.dtype, device=self.device)
                if self.ndim == 3:
                    return _FakeTensor([[ch[sl] for ch in b] for b in self._data], dtype=self.dtype, device=self.device)
                return _FakeTensor(self._data[sl], dtype=self.dtype, device=self.device)
            assert len(key) == 2 and self.ndim == 2
            r, c = key
            rows = self._data[r] if isinstance(r, slice) else [self._data[r]]
            sliced = [row[c] for row in rows]
            if not isinstance(r, slice):
                sliced = sliced[0]
            return _FakeTensor(sliced, dtype=self.dtype, device=self.device)
        raise NotImplementedError(f"Unsupported key: {key!r}")

    def __setitem__(self, key, value):
        val_data = value._data if isinstance(value, _FakeTensor) else value
        assert isinstance(key, tuple) and len(key) == 2 and self.ndim == 2
        r, c = key
        row_indices = range(*r.indices(len(self._data))) if isinstance(r, slice) else [r]
        for out_idx, src_row in zip(row_indices, val_data):
            self._data[out_idx][c] = src_row[:]

    def __add__(self, other):
        b = other._data if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._zip_map(self._data, b, lambda x, y: x + y), dtype=self.dtype, device=self.device)

    def __sub__(self, other):
        b = other._data if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._zip_map(self._data, b, lambda x, y: x - y), dtype=self.dtype, device=self.device)

    def __rsub__(self, other):
        return _FakeTensor(self._map(self._data, lambda x: other - x), dtype=self.dtype, device=self.device)

    def __mul__(self, other):
        b = other._data if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._zip_map(self._data, b, lambda x, y: x * y), dtype=self.dtype, device=self.device)

    def __rmul__(self, other):
        return self.__mul__(other)


def _make_fake_torch():
    def _zeros(shape, *, dtype="float32", device="cuda:0"):
        def build(dims):
            if len(dims) == 1:
                return [0.0] * dims[0]
            return [build(dims[1:]) for _ in range(dims[0])]

        return _FakeTensor(build(tuple(shape)), dtype=dtype, device=device)

    def _zeros_like(t: _FakeTensor):
        return _zeros(t.shape, dtype=t.dtype, device=t.device)

    def _tensor(data, *, dtype="float32", device="cuda:0"):
        conv = int if dtype == "int64" else float

        def convert(obj):
            if isinstance(obj, list):
                return [convert(x) for x in obj]
            return conv(obj)

        return _FakeTensor(convert(data), dtype=dtype, device=device)

    def _linspace(start: float, end: float, steps: int, *, device="cuda:0", dtype="float32"):
        if steps <= 1:
            vals = [float(start)] * max(0, steps)
        else:
            vals = [start + (end - start) * i / (steps - 1) for i in range(steps)]
        return _FakeTensor(vals, dtype=dtype, device=device)

    def _cos(t: _FakeTensor):
        return _FakeTensor(t._map(t._data, math.cos), dtype=t.dtype, device=t.device)

    def _cat(tensors, dim: int = -1):
        assert dim in (-1, 1) and tensors[0].ndim == 2
        channels = tensors[0].shape[0]
        merged = []
        for c in range(channels):
            row = []
            for ten in tensors:
                row.extend(ten._data[c])
            merged.append(row)
        return _FakeTensor(merged, dtype=tensors[0].dtype, device=tensors[0].device)

    def _stack(tensors, dim: int = 0):
        assert dim == 0
        return _FakeTensor(
            [ten._deep_copy(ten._data) for ten in tensors],
            dtype=tensors[0].dtype,
            device=tensors[0].device,
        )

    def _pad(t: _FakeTensor, pad: tuple[int, int]):
        left, right = pad
        assert left == 0 and t.ndim == 2
        return _FakeTensor(
            [row[:] + [0.0] * right for row in t._data],
            dtype=t.dtype,
            device=t.device,
        )

    fake = types.ModuleType("torch")
    fake.float32 = "float32"
    fake.float16 = "float16"
    fake.int64 = "int64"
    fake.cuda = types.SimpleNamespace(is_available=lambda: True)
    fake.inference_mode = lambda: nullcontext()
    fake.tensor = _tensor
    fake.zeros = _zeros
    fake.zeros_like = _zeros_like
    fake.linspace = _linspace
    fake.cos = _cos
    fake.cat = _cat
    fake.stack = _stack
    fake.nn = types.SimpleNamespace(functional=types.SimpleNamespace(pad=_pad))
    return fake


def _make_fake_torchaudio():
    def _resample(wav: _FakeTensor, orig_sr: int, new_sr: int) -> _FakeTensor:
        """Linear resampler matching torchaudio's ceil(T * new_sr / orig_sr) length rule."""
        assert wav.ndim == 2
        orig_len = wav.shape[1]
        out_len = math.ceil(orig_len * new_sr / orig_sr)
        ratio = orig_sr / new_sr
        rows = []
        for ch in wav._data:
            out = []
            for i in range(out_len):
                pos = i * ratio
                lo = int(math.floor(pos))
                hi = min(orig_len - 1, lo + 1)
                frac = pos - lo
                lo = min(orig_len - 1, max(0, lo))
                out.append(ch[lo] * (1.0 - frac) + ch[hi] * frac)
            rows.append(out)
        return _FakeTensor(rows, dtype=wav.dtype, device=wav.device)

    mod = types.ModuleType("torchaudio")
    mod.functional = types.SimpleNamespace(resample=_resample)
    return mod


class _StubGenerator:
    """Deterministic bounded 16 kHz mono residual generator double."""

    def __init__(self, *, device: str = "cuda:0", amplitude: float = 0.008):
        self.device = device
        self.amplitude = amplitude
        self.calls: list[dict] = []

    def parameters(self):
        yield types.SimpleNamespace(device=self.device, requires_grad_=lambda _: None)

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def get_watermark(self, x, *, message=None):
        assert x.ndim == 3 and x.shape[1] == 1, f"AudioSeal expects [C, 1, T_16k], got {x.shape}"
        assert message is not None and message.ndim == 2 and message.shape == (x.shape[0], 16)
        assert message.dtype == "int64"
        self.calls.append(
            {
                "x_shape": x.shape,
                "x_device": x.device,
                "msg_shape": message.shape,
                "msg_dtype": message.dtype,
                "msg_bits": message.tolist(),
            }
        )
        # Produce an imperceptible low-amplitude 16 kHz residual (~-35 dB).
        out = []
        for ch_idx in range(x.shape[0]):
            bits = message.tolist()[ch_idx]
            length = x.shape[2]
            phase_shift = sum((b << i) for i, b in enumerate(bits)) * 1e-4
            res = [
                self.amplitude * math.sin(2.0 * math.pi * 1000.0 * n / 16000.0 + phase_shift)
                for n in range(length)
            ]
            out.append([res])
        return _FakeTensor(out, dtype="float32", device=x.device)


def _snr_and_max_diff(original: _FakeTensor, watermarked: _FakeTensor) -> tuple[float, float]:
    orig_flat = original._flatten()
    wm_flat = watermarked._flatten()
    assert len(orig_flat) == len(wm_flat)
    diffs = [abs(a - b) for a, b in zip(orig_flat, wm_flat)]
    max_diff = max(diffs) if diffs else 0.0
    sig_pow = sum(x * x for x in orig_flat) / max(1, len(orig_flat))
    noise_pow = sum((a - b) ** 2 for a, b in zip(orig_flat, wm_flat)) / max(1, len(orig_flat))
    snr_db = float("inf") if noise_pow == 0.0 else 10.0 * math.log10(sig_pow / noise_pow)
    return snr_db, max_diff


def _make_48k_stereo_signal(length: int, *, sr: int = 48_000, include_highs: bool = False) -> _FakeTensor:
    left = []
    right = []
    for n in range(length):
        t = n / sr
        lo_l = 0.45 * math.sin(2.0 * math.pi * 440.0 * t)
        lo_r = 0.45 * math.cos(2.0 * math.pi * 330.0 * t)
        if include_highs:
            hi = 0.25 * math.sin(2.0 * math.pi * 14_000.0 * t)
            left.append(lo_l + hi)
            right.append(lo_r + hi)
        else:
            left.append(lo_l)
            right.append(lo_r)
    return _FakeTensor([left, right], dtype="float32", device="cuda:0")


@pytest.fixture
def wm(monkeypatch):
    module = _load_watermark_module()
    fake_torch = _make_fake_torch()
    fake_ta = _make_fake_torchaudio()
    monkeypatch.setattr(module, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)
    module.reset_singletons()
    yield module
    module.reset_singletons()


# ---------------------------------------------------------------------------
# 1. 16-bit bit packing & unpacking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_code,expected_packed,expected_prefix,expected_payload",
    [
        (None, 0xA000, 0b1010, 0),
        (0, 0xA000, 0b1010, 0),
        (1, 0xA001, 0b1010, 1),
        (42, 0xA02A, 0b1010, 42),
        (0x0FFF, 0xAFFF, 0b1010, 0x0FFF),
        (0xA02A, 0xA02A, 0b1010, 42),
        (0x1234, 0x1234, 0b0001, 0x234),
        (0xFFFF, 0xFFFF, 0b1111, 0x0FFF),
    ],
)
def test_pack_unpack_code_prefix_and_idempotence(
    wm, raw_code, expected_packed, expected_prefix, expected_payload
):
    packed = wm.pack_code(raw_code)
    assert packed == expected_packed
    assert wm.pack_code(packed) == packed
    assert wm.unpack_code(packed) == (expected_prefix, expected_payload)


def test_code_bits_msb_first_roundtrip_and_validation(wm):
    assert wm.code_to_bits(0xA02A) == [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0]
    for code in (0, 1, 42, 0x0FFF, 0x1000, 0xA000, 0xA55A, 0xBEEF, 0xFFFF):
        bits = wm.code_to_bits(code)
        assert len(bits) == 16
        assert set(bits).issubset({0, 1})
        assert wm.bits_to_code(bits) == code

    for bad in (-1, 0x10000, True, False, 1.5, "42"):
        with pytest.raises(ValueError):
            wm.pack_code(bad)
        with pytest.raises(ValueError):
            wm.code_to_bits(bad)

    for bad_bits in ([0] * 15, [0] * 17, [0] * 15 + [2], [0] * 15 + [-1], [True] * 16):
        with pytest.raises(ValueError):
            wm.bits_to_code(bad_bits)


# ---------------------------------------------------------------------------
# 2. 48 kHz stereo residual watermarking: exact length, mono/stereo, SNR
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sample_rate,length",
    [
        (48_000, 48_001),
        (48_000, 48_002),
        (48_000, 16_003),
        (48_000, 2_405),
        (48_000, 17),
        (48_000, 1),
        (44_100, 4_411),
        (16_000, 1_601),
    ],
)
def test_exact_length_preservation_on_odd_length_stereo_tensors(wm, sample_rate, length):
    gen = _StubGenerator(amplitude=0.008)
    wav = _make_48k_stereo_signal(length, sr=sample_rate)
    out = wm.watermark_waveform(wav, sample_rate=sample_rate, code=42, generator=gen)

    assert out.shape == (2, length)
    assert out.dtype == "float32"
    assert out.device == "cuda:0"
    assert len(gen.calls) == 1
    call = gen.calls[0]
    assert call["x_shape"][0] == 2 and call["x_shape"][1] == 1
    assert call["x_shape"][2] == math.ceil(length * 16_000 / sample_rate)
    expected_bits = wm.code_to_bits(0xA02A)
    assert call["msg_shape"] == (2, 16)
    assert call["msg_dtype"] == "int64"
    assert call["msg_bits"] == [expected_bits, expected_bits]


def test_mono_1d_mono_2d_stereo_2d_and_batch_3d_handling(wm):
    gen = _StubGenerator(amplitude=0.008)
    stereo = _make_48k_stereo_signal(3_203)
    mono_1d = _FakeTensor(stereo._data[0][:], dtype="float32", device="cuda:0")
    mono_2d = _FakeTensor([stereo._data[0][:]], dtype="float32", device="cuda:0")
    batch_3d = _FakeTensor([stereo._data, stereo._data], dtype="float32", device="cuda:0")

    out_1d = wm.watermark_waveform(mono_1d, sample_rate=48_000, code=7, generator=gen)
    out_2d = wm.watermark_waveform(mono_2d, sample_rate=48_000, code=7, generator=gen)
    out_st = wm.watermark_waveform(stereo, sample_rate=48_000, code=7, generator=gen)
    out_b3 = wm.watermark_batch(batch_3d, sample_rate=48_000, code=7, generator=gen)

    assert out_1d.shape == (3_203,)
    assert out_2d.shape == (1, 3_203)
    assert out_st.shape == (2, 3_203)
    assert out_b3.shape == (2, 2, 3_203)

    # Empty tensors return exact empty shapes without invoking the model.
    before = len(gen.calls)
    assert wm.watermark_waveform(_FakeTensor([[], []]), sample_rate=48_000, generator=gen).shape == (2, 0)
    assert wm.watermark_batch(_FakeTensor([]), sample_rate=48_000, generator=gen).shape == (0,)
    assert len(gen.calls) == before


def test_non_destructive_residual_addition_snr_and_high_frequency_preservation(wm):
    gen = _StubGenerator(amplitude=0.008)
    wav = _make_48k_stereo_signal(6_001, sr=48_000, include_highs=True)
    out = wm.watermark_waveform(wav, sample_rate=48_000, code=0xA123, generator=gen)

    snr_db, max_diff = _snr_and_max_diff(wav, out)
    assert max_diff > 0.0, "Watermark residual must modify audio"
    assert max_diff < 0.05, f"max |diff| too large: {max_diff}"
    assert snr_db > 25.0, f"SNR too low: {snr_db:.2f} dB"
    assert all(-1.0 <= s <= 1.0 for s in out._flatten())

    # Verify 14 kHz component (above 16 kHz Nyquist = 8 kHz) survives untouched
    # because ONLY the 16 kHz residual is resampled, never the original 48 kHz audio.
    n_samples = wav.shape[1]
    proj_orig = sum(wav._data[0][n] * math.sin(2.0 * math.pi * 14_000.0 * n / 48_000.0) for n in range(n_samples))
    proj_out = sum(out._data[0][n] * math.sin(2.0 * math.pi * 14_000.0 * n / 48_000.0) for n in range(n_samples))
    rel_err = abs(proj_out - proj_orig) / abs(proj_orig)
    assert rel_err < 0.02, f"High-frequency 14 kHz energy degraded: rel_err={rel_err:.4f}"


def test_chunked_long_audio_overlap_add_preserves_length_and_snr(wm):
    gen = _StubGenerator(amplitude=0.006)
    # 9,005 samples at 48 kHz -> 3,002 samples at 16 kHz; force 1,000-sample chunks w/ 120-sample overlap.
    wav = _make_48k_stereo_signal(9_005, sr=48_000)
    out = wm.watermark_waveform(
        wav,
        sample_rate=48_000,
        code=99,
        generator=gen,
        max_chunk_samples=1_000,
        overlap_samples=120,
    )
    assert out.shape == (2, 9_005)
    assert len(gen.calls) >= 3
    assert all(c["x_shape"][2] <= 1_000 for c in gen.calls)
    snr_db, max_diff = _snr_and_max_diff(wav, out)
    assert 0.0 < max_diff < 0.05
    assert snr_db > 25.0


def test_lazy_singletons_and_local_checkpoint_resolution(wm, monkeypatch, tmp_path):
    ckpt_dir = tmp_path / "audioseal"
    ckpt_dir.mkdir()
    ckpt_file = ckpt_dir / "generator_base.pth"
    ckpt_file.write_bytes(b"stub-weights")
    monkeypatch.setenv("ACESTEP_CHECKPOINTS_DIR", str(tmp_path))

    loaded_gen = _StubGenerator(device="cpu")
    load_calls = []

    class _FakeAudioSeal:
        @staticmethod
        def load_generator(source, *, nbits=None):
            assert nbits == 16
            load_calls.append(("gen", source))
            return loaded_gen

        @staticmethod
        def load_detector(source, *, nbits=None):
            assert nbits == 16
            load_calls.append(("det", source))
            return _StubGenerator(device="cpu")

    fake_pkg = types.ModuleType("audioseal")
    fake_pkg.AudioSeal = _FakeAudioSeal
    monkeypatch.setitem(sys.modules, "audioseal", fake_pkg)

    g1 = wm.get_generator()
    g2 = wm.get_generator()
    assert g1 is g2
    assert g1.device == "cuda"
    assert load_calls == [("gen", str(ckpt_file))]

    d1 = wm.get_detector()
    d2 = wm.get_detector()
    assert d1 is d2
    assert load_calls[-1] == ("det", "audioseal_detector_16bits")

    # Cloud Run sets ACESTEP_CHECKPOINTS_DIR=/tmp/checkpoints (empty) and inherits AUDIOSEAL_CACHE_DIR.
    empty_dir = tmp_path / "empty_checkpoints"
    empty_dir.mkdir()
    cache_root = tmp_path / "baked_cache"
    (cache_root / "audioseal").mkdir(parents=True)
    baked_ckpt = cache_root / "audioseal" / "generator_base.pth"
    baked_ckpt.write_bytes(b"baked-weights")
    monkeypatch.setenv("ACESTEP_CHECKPOINTS_DIR", str(empty_dir))
    monkeypatch.setenv("CHECKPOINTS_DIR", str(empty_dir))
    monkeypatch.setenv("AUDIOSEAL_CACHE_DIR", str(cache_root))
    assert wm._resolve_checkpoint(wm.GENERATOR_CHECKPOINT, wm.GENERATOR_CARD) == str(baked_ckpt)


def test_detect_watermark_helper_decodes_16bit_code(wm):
    expected_code = wm.pack_code(321)
    expected_bits = wm.code_to_bits(expected_code)
    seen = {}

    class _StubDetector:
        def parameters(self):
            yield types.SimpleNamespace(device="cuda:0")

        def detect_watermark(self, x, *, message_threshold=0.5, detection_threshold=0.5):
            seen["shape"] = x.shape
            return (
                _FakeTensor([0.97], dtype="float32", device=x.device),
                _FakeTensor([expected_bits], dtype="int64", device=x.device),
            )

    stereo = _make_48k_stereo_signal(4_800)
    res = wm.detect_watermark(stereo, sample_rate=48_000, detector=_StubDetector(), sample_sec=0.05)
    assert seen["shape"] == (1, 1, 800)
    assert res["detected"] is True
    assert res["probability"] == pytest.approx(0.97)
    assert res["bits"] == expected_bits
    assert res["code"] == expected_code

    empty_res = wm.detect_watermark(_FakeTensor([[], []]), sample_rate=48_000, detector=_StubDetector())
    assert empty_res == {"detected": False, "probability": 0.0, "bits": [], "code": None}


# ---------------------------------------------------------------------------
# 3. Context propagation, request schema, overlay wiring, Dockerfile & manifest
# ---------------------------------------------------------------------------


def test_watermark_context_and_env_toggle(wm, monkeypatch):
    gen = _StubGenerator(amplitude=0.008)
    monkeypatch.setattr(wm, "get_generator", lambda device=None: gen)
    wav = _make_48k_stereo_signal(1_603)

    with wm.watermark_context(512):
        out = wm.apply_active_watermark(wav, sample_rate=48_000)
    assert out.shape == (2, 1_603)
    assert gen.calls[-1]["msg_bits"][0] == wm.code_to_bits(0xA200)

    # Context resets cleanly after exit (defaults back to 0xA000) and after exceptions.
    with pytest.raises(RuntimeError):
        with wm.watermark_context(777):
            raise RuntimeError("boom")
    wm.apply_active_watermark(wav, sample_rate=48_000)
    assert gen.calls[-1]["msg_bits"][0] == wm.code_to_bits(0xA000)

    # Disabled via context or env skips watermarking without calling generator.
    before = len(gen.calls)
    with wm.watermark_context(42, enabled=False):
        assert wm.apply_active_watermark(wav, sample_rate=48_000) is wav
    monkeypatch.setenv("ACESTEP_WATERMARK_ENABLED", "false")
    assert wm.apply_active_watermark(wav, sample_rate=48_000) is wav
    assert len(gen.calls) == before


def test_release_task_request_accepts_and_validates_watermark_code(monkeypatch):
    constants = types.ModuleType("acestep.constants")
    constants.DEFAULT_DIT_INSTRUCTION = "Generate music"
    monkeypatch.setitem(sys.modules, "acestep.constants", constants)

    models_spec = importlib.util.spec_from_file_location(
        "tested_wm_release_models", OVERLAY / "acestep/api/http/release_task_models.py"
    )
    models_mod = importlib.util.module_from_spec(models_spec)
    monkeypatch.setitem(sys.modules, "tested_wm_release_models", models_mod)
    models_spec.loader.exec_module(models_mod)

    builder_spec = importlib.util.spec_from_file_location(
        "tested_wm_release_builder", OVERLAY / "acestep/api/http/release_task_request_builder.py"
    )
    builder_mod = importlib.util.module_from_spec(builder_spec)
    monkeypatch.setitem(sys.modules, "tested_wm_release_builder", builder_mod)
    builder_spec.loader.exec_module(builder_mod)

    assert models_mod.GenerateMusicRequest().watermark_code is None
    assert models_mod.GenerateMusicRequest(watermark_code=42).watermark_code == 42
    assert models_mod.GenerateMusicRequest(watermark_code=0xFFFF).watermark_code == 0xFFFF

    with pytest.raises(Exception):
        models_mod.GenerateMusicRequest(watermark_code=-1)
    with pytest.raises(Exception):
        models_mod.GenerateMusicRequest(watermark_code=0x10000)

    raw = {"watermark_code": 1234}

    class _Parser:
        def str(self, k, default=""):
            return str(raw.get(k, default))

        def bool(self, k, default=False):
            return bool(raw.get(k, default))

        def int(self, k, default=None):
            return raw.get(k, default)

        def float(self, k, default=None):
            return raw.get(k, default)

        def get(self, k, default=None):
            return raw.get(k, default)

    built = builder_mod.build_generate_music_request(
        parser=_Parser(),
        request_model_cls=models_mod.GenerateMusicRequest,
        default_dit_instruction="Generate music",
        lm_default_temperature=0.85,
        lm_default_cfg_scale=2.5,
        lm_default_top_p=0.9,
    )
    assert built.watermark_code == 1234


def test_generation_hook_skips_extract_and_isolate_never_watermarks():
    gm_source = (OVERLAY / "acestep/core/generation/handler/generate_music.py").read_text()
    api_source = (OVERLAY / "acestep/api_server.py").read_text()
    separate_source = (OVERLAY / "acestep/api/http/separate.py").read_text()

    assert 'if task_type != "extract":' in gm_source
    assert "apply_active_watermark(pred_wavs, sample_rate=self.sample_rate)" in gm_source
    assert 'watermark_context(getattr(req, "watermark_code", None))' in api_source
    assert "watermark" not in separate_source

    # Execute generate_music.py's actual function end-to-end with stubbed handler
    # to confirm text2music invokes apply_active_watermark and extract skips it.
    gm_path = OVERLAY / "acestep/core/generation/handler/generate_music.py"
    tree = ast.parse(gm_path.read_text())
    fn_node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "generate_music")
    fn_node.decorator_list = []

    wm_calls = []
    fake_wm_mod = types.ModuleType("acestep.api.http.watermark")

    def _spy_apply(wavs, sample_rate=48_000):
        wm_calls.append((wavs, sample_rate))
        return wavs

    fake_wm_mod.apply_active_watermark = _spy_apply
    old_wm = sys.modules.get("acestep.api.http.watermark")
    sys.modules["acestep.api.http.watermark"] = fake_wm_mod
    try:
        import typing

        ns = {k: getattr(typing, k) for k in ("Optional", "Tuple", "List", "Dict", "Any", "Union")}
        ns.update(
            {
                "gc": __import__("gc"),
                "os": __import__("os"),
                "time": __import__("time"),
                "traceback": __import__("traceback"),
                "torch": types.SimpleNamespace(
                    Tensor=object,
                    cuda=types.SimpleNamespace(is_available=lambda: False),
                ),
                "logger": Mock(),
                "DEFAULT_DIT_INSTRUCTION": "Generate music",
                "apply_repaint_waveform_splice": lambda **kw: kw["pred_wavs"],
                "_resolve_repaint_config": lambda *a, **k: (0.0, 0, 0.0),
            }
        )
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(gm_path), "exec"), ns)
        gen_fn = ns["generate_music"]

        for task in ("text2music", "extract"):
            dummy_wavs = _make_48k_stereo_signal(160)
            host = types.SimpleNamespace(
                model=object(),
                vae=object(),
                text_tokenizer=object(),
                text_encoder=object(),
                sample_rate=48_000,
                offload_to_cpu=False,
                _resolve_generate_music_progress=lambda p: p,
                _resolve_generate_music_task=lambda **kw: (kw["task_type"], kw["instruction"]),
                _neutralize_cover_only_params=lambda **kw: (kw["audio_cover_strength"], kw["cover_noise_strength"]),
                is_turbo_model=lambda: True,
                _resolve_dcw_enabled=lambda v: bool(v),
                _prepare_generate_music_runtime=lambda **kw: {
                    "actual_batch_size": 1,
                    "actual_seed_list": [1],
                    "seed_value_for_ui": "1",
                    "actual_retake_seed_list": None,
                    "retake_seed_value_for_ui": "",
                    "audio_duration": 1.0,
                    "repainting_end": None,
                },
                _prepare_reference_and_source_audio=lambda **kw: ([], None, None),
                _prepare_generate_music_service_inputs=lambda **kw: {},
                _run_generate_music_service_with_progress=lambda **kw: {
                    "outputs": {},
                    "infer_steps_for_progress": 8,
                },
                _prepare_generate_music_decode_state=lambda **kw: (object(), {"total_time_cost": 1.0}),
                _decode_generate_music_pred_latents=lambda **kw: (dummy_wavs, None, kw["time_costs"]),
                _build_generate_music_success_payload=lambda **kw: {
                    "audios": [kw["pred_wavs"]],
                    "time_costs": kw["time_costs"],
                    "success": True,
                },
            )
            before = len(wm_calls)
            res = gen_fn(host, captions="Test song", task_type=task)
            assert res["success"] is True
            if task == "text2music":
                assert len(wm_calls) == before + 1
                assert wm_calls[-1] == (dummy_wavs, 48_000)
                assert "watermark_time_cost" in res["time_costs"]
            else:
                assert len(wm_calls) == before
    finally:
        if old_wm is None:
            sys.modules.pop("acestep.api.http.watermark", None)
        else:
            sys.modules["acestep.api.http.watermark"] = old_wm


def test_dockerfile_and_manifest_contracts():
    dockerfile = (WORKER_DIR / "Dockerfile").read_text()
    manifest = json.loads((WORKER_DIR / "source.json").read_text())

    assert "facebookresearch/audioseal/archive/1681661c2cad0c1bc2fa1ea7b96aff2b4465a6f4.tar.gz" in dockerfile
    assert "omegaconf==2.4.0" in dockerfile
    assert "einops==0.8.2" in dockerfile
    assert "ARG DSP_VERSION" in dockerfile
    assert '"dsp==${DSP_VERSION}"' in dockerfile
    assert "dsp==0." not in dockerfile
    assert "assert torch.__version__.startswith('2.10.0+cu128')" in dockerfile
    assert "audioseal" in dockerfile and "from audioseal import AudioSeal" in dockerfile
    assert "importlib.util.find_spec('soundfile') is None" in dockerfile
    assert manifest["files"]["acestep/api/http/watermark.py"] is None


def test_real_torch_odd_length_stereo_residual_if_installed():
    torch = pytest.importorskip("torch", reason="Real torch tensor check executes on worker runtime")
    module = _load_watermark_module("tested_real_torch_watermark")
    sr = 48_000
    length = 48_001
    t = torch.arange(length, dtype=torch.float32) / sr
    wav = torch.stack([0.4 * torch.sin(2 * math.pi * 440.0 * t), 0.4 * torch.cos(2 * math.pi * 330.0 * t)], dim=0)

    class _RealStubGen:
        def parameters(self):
            yield torch.zeros(1)

        def get_watermark(self, x, *, message=None):
            assert x.ndim == 3 and x.shape[1] == 1
            assert message.shape == (x.shape[0], 16) and message.dtype == torch.int64
            tt = torch.arange(x.shape[-1], dtype=torch.float32, device=x.device) / 16_000.0
            res = 0.008 * torch.sin(2 * math.pi * 1000.0 * tt)
            return res.view(1, 1, -1).expand(x.shape[0], 1, -1).clone()

    out = module.watermark_waveform(wav, sample_rate=sr, code=42, generator=_RealStubGen())
    assert out.shape == (2, length)
    diff = (out - wav).abs()
    assert float(diff.max().item()) < 0.05
    snr = 10.0 * math.log10(float((wav * wav).mean().item()) / float(((out - wav) ** 2).mean().item()))
    assert snr > 25.0
