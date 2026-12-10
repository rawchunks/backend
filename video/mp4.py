"""Zero-GPL/LGPL video & audio container module backed by Cisco OpenH264 2.6.0 (`ctypes`) and MIT `dsp`."""
from __future__ import annotations

import ast
import ctypes
import io
import math
import os
import py_compile
import struct
import sysconfig
import tempfile
import threading
import wave
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Runtime capability checks (supports real NumPy/PyTorch and minimal CPU test stubs)
# ---------------------------------------------------------------------------


def _has_real_numpy() -> bool:
    return np is not None and callable(getattr(np, "frombuffer", None)) and callable(getattr(np, "zeros", None))


def _has_real_torch() -> bool:
    return torch is not None and callable(getattr(torch, "from_numpy", None))


def _try_import_dsp() -> Any:
    try:
        import dsp

        return dsp
    except ImportError:
        return None


def _try_import_miniaudio() -> Any:
    try:
        import miniaudio

        return miniaudio
    except ImportError:
        return None


@dataclass(frozen=True, slots=True)
class AudioInput:
    """Audio file or video-with-audio source read from `start_time` seconds."""

    path: Path
    start_time: float = 0.0


# ---------------------------------------------------------------------------
# Cisco OpenH264 2.6.0 C/C++ ABI (verified byte-exact against v2.6.0 headers)
# ---------------------------------------------------------------------------

MAX_SPATIAL_LAYER_NUM = 4
MAX_LAYER_NUM_OF_FRAME = 128
MAX_SLICES_NUM_TMP = 35

VIDEO_FORMAT_I420 = 23
CAMERA_VIDEO_REAL_TIME = 0
RC_OFF_MODE = -1
RC_QUALITY_MODE = 0
RC_BITRATE_MODE = 1
LOW_COMPLEXITY = 0
MEDIUM_COMPLEXITY = 1
HIGH_COMPLEXITY = 2
CONSTANT_ID = 0
PRO_UNKNOWN = 0
PRO_BASELINE = 66
PRO_MAIN = 77
PRO_HIGH = 100
LEVEL_UNKNOWN = 0
SM_SINGLE_SLICE = 0
SM_FIXEDSLCNUM_SLICE = 1
VF_UNDEF = 5
CP_BT709 = 1
TRC_BT709 = 1
CM_BT709 = 1
ASP_1X1 = 1
VIDEO_BITSTREAM_AVC = 0
ERROR_CON_SLICE_COPY = 2
WELS_LOG_QUIET = 0
WELS_LOG_ERROR = 1

ENCODER_OPTION_DATAFORMAT = 0
ENCODER_OPTION_TRACE_LEVEL = 25

DECODER_OPTION_END_OF_STREAM = 1
DECODER_OPTION_TRACE_LEVEL = 9
DECODER_OPTION_NUM_OF_FRAMES_REMAINING_IN_BUFFER = 18
DECODER_OPTION_NUM_OF_THREADS = 19

VIDEO_FRAME_TYPE_IDR = 1
VIDEO_FRAME_TYPE_I = 2
VIDEO_FRAME_TYPE_SKIP = 4


class OpenH264Version(ctypes.Structure):
    _fields_ = [
        ("uMajor", ctypes.c_uint),
        ("uMinor", ctypes.c_uint),
        ("uRevision", ctypes.c_uint),
        ("uReserved", ctypes.c_uint),
    ]


class SSliceArgument(ctypes.Structure):
    _fields_ = [
        ("uiSliceMode", ctypes.c_int),
        ("uiSliceNum", ctypes.c_uint),
        ("uiSliceMbNum", ctypes.c_uint * MAX_SLICES_NUM_TMP),
        ("uiSliceSizeConstraint", ctypes.c_uint),
    ]


class SSpatialLayerConfig(ctypes.Structure):
    _fields_ = [
        ("iVideoWidth", ctypes.c_int),
        ("iVideoHeight", ctypes.c_int),
        ("fFrameRate", ctypes.c_float),
        ("iSpatialBitrate", ctypes.c_int),
        ("iMaxSpatialBitrate", ctypes.c_int),
        ("uiProfileIdc", ctypes.c_int),
        ("uiLevelIdc", ctypes.c_int),
        ("iDLayerQp", ctypes.c_int),
        ("sSliceArgument", SSliceArgument),
        ("bVideoSignalTypePresent", ctypes.c_bool),
        ("uiVideoFormat", ctypes.c_ubyte),
        ("bFullRange", ctypes.c_bool),
        ("bColorDescriptionPresent", ctypes.c_bool),
        ("uiColorPrimaries", ctypes.c_ubyte),
        ("uiTransferCharacteristics", ctypes.c_ubyte),
        ("uiColorMatrix", ctypes.c_ubyte),
        ("bAspectRatioPresent", ctypes.c_bool),
        ("eAspectRatio", ctypes.c_int),
        ("sAspectRatioExtWidth", ctypes.c_ushort),
        ("sAspectRatioExtHeight", ctypes.c_ushort),
    ]


class SEncParamExt(ctypes.Structure):
    _fields_ = [
        ("iUsageType", ctypes.c_int),
        ("iPicWidth", ctypes.c_int),
        ("iPicHeight", ctypes.c_int),
        ("iTargetBitrate", ctypes.c_int),
        ("iRCMode", ctypes.c_int),
        ("fMaxFrameRate", ctypes.c_float),
        ("iTemporalLayerNum", ctypes.c_int),
        ("iSpatialLayerNum", ctypes.c_int),
        ("sSpatialLayers", SSpatialLayerConfig * MAX_SPATIAL_LAYER_NUM),
        ("iComplexityMode", ctypes.c_int),
        ("uiIntraPeriod", ctypes.c_uint),
        ("iNumRefFrame", ctypes.c_int),
        ("eSpsPpsIdStrategy", ctypes.c_int),
        ("bPrefixNalAddingCtrl", ctypes.c_bool),
        ("bEnableSSEI", ctypes.c_bool),
        ("bSimulcastAVC", ctypes.c_bool),
        ("iPaddingFlag", ctypes.c_int),
        ("iEntropyCodingModeFlag", ctypes.c_int),
        ("bEnableFrameSkip", ctypes.c_bool),
        ("iMaxBitrate", ctypes.c_int),
        ("iMaxQp", ctypes.c_int),
        ("iMinQp", ctypes.c_int),
        ("uiMaxNalSize", ctypes.c_uint),
        ("bEnableLongTermReference", ctypes.c_bool),
        ("iLTRRefNum", ctypes.c_int),
        ("iLtrMarkPeriod", ctypes.c_uint),
        ("iMultipleThreadIdc", ctypes.c_ushort),
        ("bUseLoadBalancing", ctypes.c_bool),
        ("iLoopFilterDisableIdc", ctypes.c_int),
        ("iLoopFilterAlphaC0Offset", ctypes.c_int),
        ("iLoopFilterBetaOffset", ctypes.c_int),
        ("bEnableDenoise", ctypes.c_bool),
        ("bEnableBackgroundDetection", ctypes.c_bool),
        ("bEnableAdaptiveQuant", ctypes.c_bool),
        ("bEnableFrameCroppingFlag", ctypes.c_bool),
        ("bEnableSceneChangeDetect", ctypes.c_bool),
        ("bIsLosslessLink", ctypes.c_bool),
        ("bFixRCOverShoot", ctypes.c_bool),
        ("iIdrBitrateRatio", ctypes.c_int),
        ("bPsnrY", ctypes.c_bool),
        ("bPsnrU", ctypes.c_bool),
        ("bPsnrV", ctypes.c_bool),
    ]


class SLayerBSInfo(ctypes.Structure):
    _fields_ = [
        ("uiTemporalId", ctypes.c_ubyte),
        ("uiSpatialId", ctypes.c_ubyte),
        ("uiQualityId", ctypes.c_ubyte),
        ("eFrameType", ctypes.c_int),
        ("uiLayerType", ctypes.c_ubyte),
        ("iSubSeqId", ctypes.c_int),
        ("iNalCount", ctypes.c_int),
        ("pNalLengthInByte", ctypes.POINTER(ctypes.c_int)),
        ("pBsBuf", ctypes.POINTER(ctypes.c_ubyte)),
        ("rPsnr", ctypes.c_float * 3),
    ]


class SFrameBSInfo(ctypes.Structure):
    _fields_ = [
        ("iLayerNum", ctypes.c_int),
        ("sLayerInfo", SLayerBSInfo * MAX_LAYER_NUM_OF_FRAME),
        ("eFrameType", ctypes.c_int),
        ("iFrameSizeInBytes", ctypes.c_int),
        ("uiTimeStamp", ctypes.c_longlong),
    ]


class SSourcePicture(ctypes.Structure):
    _fields_ = [
        ("iColorFormat", ctypes.c_int),
        ("iStride", ctypes.c_int * 4),
        ("pData", ctypes.POINTER(ctypes.c_ubyte) * 4),
        ("iPicWidth", ctypes.c_int),
        ("iPicHeight", ctypes.c_int),
        ("uiTimeStamp", ctypes.c_longlong),
        ("bPsnrY", ctypes.c_bool),
        ("bPsnrU", ctypes.c_bool),
        ("bPsnrV", ctypes.c_bool),
    ]


class SVideoProperty(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint),
        ("eVideoBsType", ctypes.c_int),
    ]


class SDecodingParam(ctypes.Structure):
    _fields_ = [
        ("pFileNameRestructed", ctypes.c_char_p),
        ("uiCpuLoad", ctypes.c_uint),
        ("uiTargetDqLayer", ctypes.c_ubyte),
        ("eEcActiveIdc", ctypes.c_int),
        ("bParseOnly", ctypes.c_bool),
        ("sVideoProperty", SVideoProperty),
    ]


class SSysMEMBuffer(ctypes.Structure):
    _fields_ = [
        ("iWidth", ctypes.c_int),
        ("iHeight", ctypes.c_int),
        ("iFormat", ctypes.c_int),
        ("iStride", ctypes.c_int * 2),
    ]


class _BufferUsrData(ctypes.Union):
    _fields_ = [("sSystemBuffer", SSysMEMBuffer)]


class SBufferInfo(ctypes.Structure):
    _fields_ = [
        ("iBufferStatus", ctypes.c_int),
        ("uiInBsTimeStamp", ctypes.c_ulonglong),
        ("uiOutYuvTimeStamp", ctypes.c_ulonglong),
        ("UsrData", _BufferUsrData),
        ("pDst", ctypes.POINTER(ctypes.c_ubyte) * 3),
    ]


class ISVCEncoderVtbl(ctypes.Structure):
    _fields_ = [
        ("Initialize", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)),
        ("InitializeExt", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(SEncParamExt))),
        ("GetDefaultParams", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(SEncParamExt))),
        ("Uninitialize", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)),
        (
            "EncodeFrame",
            ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(SSourcePicture), ctypes.POINTER(SFrameBSInfo)),
        ),
        ("EncodeParameterSets", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(SFrameBSInfo))),
        ("ForceIntraFrame", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_bool, ctypes.c_int)),
        ("SetOption", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p)),
        ("GetOption", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p)),
    ]


class ISVCDecoderVtbl(ctypes.Structure):
    _fields_ = [
        ("Initialize", ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(SDecodingParam))),
        ("Uninitialize", ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p)),
        (
            "DecodeFrame",
            ctypes.CFUNCTYPE(
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ),
        ),
        (
            "DecodeFrameNoDelay",
            ctypes.CFUNCTYPE(
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_ubyte),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_ubyte) * 3,
                ctypes.POINTER(SBufferInfo),
            ),
        ),
        (
            "DecodeFrame2",
            ctypes.CFUNCTYPE(
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_ubyte),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_ubyte) * 3,
                ctypes.POINTER(SBufferInfo),
            ),
        ),
        (
            "FlushFrame",
            ctypes.CFUNCTYPE(
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_ubyte) * 3,
                ctypes.POINTER(SBufferInfo),
            ),
        ),
        ("DecodeParser", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p)),
        (
            "DecodeFrameEx",
            ctypes.CFUNCTYPE(
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ),
        ),
        ("SetOption", ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p)),
        ("GetOption", ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p)),
    ]


_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_DEFAULT_LIB_CANDIDATES = (
    "/usr/local/lib/libopenh264.so.8",
    "/usr/local/lib/libopenh264.so",
    "libopenh264.so.8",
    "libopenh264.so",
    "/usr/local/lib/libopenh264.dylib",
    "/opt/homebrew/lib/libopenh264.dylib",
    "libopenh264.dylib",
)


def _configure_cdll(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.WelsCreateSVCEncoder.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.WelsCreateSVCEncoder.restype = ctypes.c_int
    lib.WelsDestroySVCEncoder.argtypes = [ctypes.c_void_p]
    lib.WelsDestroySVCEncoder.restype = None
    lib.WelsCreateDecoder.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.WelsCreateDecoder.restype = ctypes.c_long
    lib.WelsDestroyDecoder.argtypes = [ctypes.c_void_p]
    lib.WelsDestroyDecoder.restype = None
    lib.WelsGetCodecVersionEx.argtypes = [ctypes.POINTER(OpenH264Version)]
    lib.WelsGetCodecVersionEx.restype = None
    return lib


def load_openh264(lib_path: str | Path | None = None) -> ctypes.CDLL:
    """Dynamically load the unmodified official Cisco OpenH264 shared library via `ctypes.CDLL`."""
    candidates: list[str] = []
    if lib_path is not None:
        candidates.append(str(lib_path))
    else:
        env_path = os.environ.get("OPENH264_LIB_PATH", "").strip()
        if env_path:
            candidates.append(env_path)
        candidates.extend(_DEFAULT_LIB_CANDIDATES)

    cache_key = candidates[0] if lib_path is not None else (os.environ.get("OPENH264_LIB_PATH", "").strip() or "__default__")
    with _LIB_LOCK:
        cached = _LIB_CACHE.get(cache_key)
        if cached is not None:
            return cached
        last_err: OSError | None = None
        for cand in candidates:
            try:
                lib = _configure_cdll(ctypes.CDLL(cand))
                _LIB_CACHE[cache_key] = lib
                return lib
            except OSError as exc:
                last_err = exc
        raise RuntimeError(
            f"Unable to load official Cisco libopenh264 dynamic library (tried {candidates}): {last_err}"
        )


def openh264_version(lib_path: str | Path | None = None) -> tuple[int, int, int, int]:
    lib = load_openh264(lib_path)
    ver = OpenH264Version()
    lib.WelsGetCodecVersionEx(ctypes.byref(ver))
    return (int(ver.uMajor), int(ver.uMinor), int(ver.uRevision), int(ver.uReserved))


def _strip_annexb_start_code(nal: bytes) -> bytes:
    if nal.startswith(b"\x00\x00\x00\x01"):
        return nal[4:]
    if nal.startswith(b"\x00\x00\x01"):
        return nal[3:]
    return nal


class OpenH264Encoder:
    """Streaming Cisco OpenH264 2.6.0 I420 -> H.264 NALU encoder (BT.709 VUI, zero frame-skip)."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: float,
        *,
        qp: int = 19,
        bitrate: int | None = None,
        gop: int | None = None,
        profile: int = PRO_HIGH,
        full_range: bool = False,
        lib_path: str | Path | None = None,
    ) -> None:
        if width <= 0 or height <= 0 or (width & 1) or (height & 1):
            raise ValueError(f"H.264 I420 requires positive even dimensions, got {width}x{height}")
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.sps: bytes | None = None
        self.pps: bytes | None = None
        self._lib = load_openh264(lib_path)
        self._enc = ctypes.c_void_p()
        if self._lib.WelsCreateSVCEncoder(ctypes.byref(self._enc)) != 0 or not self._enc.value:
            raise RuntimeError("WelsCreateSVCEncoder failed")
        self._vtbl = ctypes.cast(self._enc, ctypes.POINTER(ctypes.POINTER(ISVCEncoderVtbl))).contents.contents

        trace_lvl = ctypes.c_int(WELS_LOG_ERROR)
        self._vtbl.SetOption(self._enc, ENCODER_OPTION_TRACE_LEVEL, ctypes.byref(trace_lvl))

        param = SEncParamExt()
        if self._vtbl.GetDefaultParams(self._enc, ctypes.byref(param)) != 0:
            self.close()
            raise RuntimeError("ISVCEncoder::GetDefaultParams failed")

        target_br = (
            int(bitrate)
            if bitrate is not None and bitrate > 0
            else min(max(int(self.width * self.height * self.fps * 0.20), 1_000_000), 50_000_000)
        )
        max_br = min(int(target_br * 1.5), 60_000_000)
        clamped_qp = max(1, min(51, int(round(qp))))
        slice_threads = min(4, max(1, self.height // 64)) if self.height >= 320 else 1

        param.iUsageType = CAMERA_VIDEO_REAL_TIME
        param.iPicWidth = self.width
        param.iPicHeight = self.height
        param.iTargetBitrate = target_br
        param.iMaxBitrate = max_br
        param.iRCMode = RC_QUALITY_MODE if (bitrate is not None and bitrate > 0) else RC_OFF_MODE
        param.fMaxFrameRate = max(1.0, min(120.0, self.fps))
        param.iTemporalLayerNum = 1
        param.iSpatialLayerNum = 1
        param.iComplexityMode = MEDIUM_COMPLEXITY
        param.uiIntraPeriod = int(gop) if gop is not None else max(1, min(60, int(round(self.fps))))
        param.iNumRefFrame = 1
        param.eSpsPpsIdStrategy = CONSTANT_ID
        param.bPrefixNalAddingCtrl = False
        param.bEnableSSEI = False
        param.bSimulcastAVC = False
        param.iEntropyCodingModeFlag = 1 if profile != PRO_BASELINE else 0
        param.bEnableFrameSkip = False
        param.iMinQp = max(1, min(clamped_qp, 16))
        param.iMaxQp = max(clamped_qp, 38)
        param.iMultipleThreadIdc = slice_threads
        param.bEnableDenoise = False
        param.bEnableAdaptiveQuant = True
        param.bEnableFrameCroppingFlag = True
        param.bEnableSceneChangeDetect = True

        layer = param.sSpatialLayers[0]
        layer.iVideoWidth = self.width
        layer.iVideoHeight = self.height
        layer.fFrameRate = param.fMaxFrameRate
        layer.iSpatialBitrate = target_br
        layer.iMaxSpatialBitrate = max_br
        layer.uiProfileIdc = int(profile)
        layer.uiLevelIdc = LEVEL_UNKNOWN
        layer.iDLayerQp = clamped_qp
        layer.sSliceArgument.uiSliceMode = SM_FIXEDSLCNUM_SLICE if slice_threads > 1 else SM_SINGLE_SLICE
        layer.sSliceArgument.uiSliceNum = slice_threads if slice_threads > 1 else 1
        layer.bVideoSignalTypePresent = True
        layer.uiVideoFormat = VF_UNDEF
        layer.bFullRange = bool(full_range)
        layer.bColorDescriptionPresent = True
        layer.uiColorPrimaries = CP_BT709
        layer.uiTransferCharacteristics = TRC_BT709
        layer.uiColorMatrix = CM_BT709
        layer.bAspectRatioPresent = True
        layer.eAspectRatio = ASP_1X1

        rv = self._vtbl.InitializeExt(self._enc, ctypes.byref(param))
        if rv != 0:
            self.close()
            raise RuntimeError(f"ISVCEncoder::InitializeExt failed (rc={rv}, {self.width}x{self.height}@{self.fps})")

        fmt = ctypes.c_int(VIDEO_FORMAT_I420)
        self._vtbl.SetOption(self._enc, ENCODER_OPTION_DATAFORMAT, ctypes.byref(fmt))
        self._closed = False

    def encode_i420(self, yuv_frame: bytes | bytearray | memoryview, timestamp_ms: int = 0) -> tuple[list[bytes], bool]:
        if self._closed:
            raise RuntimeError("OpenH264Encoder is closed")
        y_size = self.width * self.height
        uv_size = (self.width // 2) * (self.height // 2)
        expected = y_size + 2 * uv_size
        raw = bytes(yuv_frame)
        if len(raw) != expected:
            raise ValueError(f"Expected {expected} I420 bytes for {self.width}x{self.height}, got {len(raw)}")

        buf = (ctypes.c_ubyte * expected).from_buffer_copy(raw)
        base = ctypes.addressof(buf)
        pic = SSourcePicture()
        pic.iColorFormat = VIDEO_FORMAT_I420
        pic.iPicWidth = self.width
        pic.iPicHeight = self.height
        pic.iStride[0] = self.width
        pic.iStride[1] = self.width // 2
        pic.iStride[2] = self.width // 2
        pic.pData[0] = ctypes.cast(base, ctypes.POINTER(ctypes.c_ubyte))
        pic.pData[1] = ctypes.cast(base + y_size, ctypes.POINTER(ctypes.c_ubyte))
        pic.pData[2] = ctypes.cast(base + y_size + uv_size, ctypes.POINTER(ctypes.c_ubyte))
        pic.uiTimeStamp = int(timestamp_ms)

        info = SFrameBSInfo()
        rv = self._vtbl.EncodeFrame(self._enc, ctypes.byref(pic), ctypes.byref(info))
        if rv != 0:
            raise RuntimeError(f"ISVCEncoder::EncodeFrame failed (rc={rv})")

        is_idr = info.eFrameType == VIDEO_FRAME_TYPE_IDR
        vcl_nals: list[bytes] = []
        for li in range(int(info.iLayerNum)):
            layer = info.sLayerInfo[li]
            nal_count = int(layer.iNalCount)
            if nal_count <= 0:
                continue
            lengths = [int(layer.pNalLengthInByte[k]) for k in range(nal_count)]
            total_len = sum(lengths)
            blob = ctypes.string_at(layer.pBsBuf, total_len)
            off = 0
            for nl in lengths:
                body = _strip_annexb_start_code(blob[off : off + nl])
                off += nl
                if not body:
                    continue
                nal_type = body[0] & 0x1F
                if nal_type == 7:
                    self.sps = body
                elif nal_type == 8:
                    self.pps = body
                else:
                    if nal_type == 5:
                        is_idr = True
                    vcl_nals.append(body)
        return vcl_nals, is_idr

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        if self._enc.value:
            try:
                self._vtbl.Uninitialize(self._enc)
            finally:
                self._lib.WelsDestroySVCEncoder(self._enc)
                self._enc = ctypes.c_void_p()

    def __enter__(self) -> OpenH264Encoder:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class OpenH264Decoder:
    """Streaming Cisco OpenH264 2.6.0 Annex-B H.264 -> tightly-packed I420 decoder."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        self._lib = load_openh264(lib_path)
        self._dec = ctypes.c_void_p()
        if self._lib.WelsCreateDecoder(ctypes.byref(self._dec)) != 0 or not self._dec.value:
            raise RuntimeError("WelsCreateDecoder failed")
        self._vtbl = ctypes.cast(self._dec, ctypes.POINTER(ctypes.POINTER(ISVCDecoderVtbl))).contents.contents

        trace_lvl = ctypes.c_int(WELS_LOG_ERROR)
        self._vtbl.SetOption(self._dec, DECODER_OPTION_TRACE_LEVEL, ctypes.byref(trace_lvl))

        param = SDecodingParam()
        param.eEcActiveIdc = ERROR_CON_SLICE_COPY
        param.bParseOnly = False
        param.sVideoProperty.size = ctypes.sizeof(SVideoProperty)
        param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_AVC
        rv = self._vtbl.Initialize(self._dec, ctypes.byref(param))
        if rv != 0:
            self.close()
            raise RuntimeError(f"ISVCDecoder::Initialize failed (rc={rv})")
        self._closed = False

    @staticmethod
    def _extract_i420(
        pp_dst: Any,
        binfo: SBufferInfo,
    ) -> tuple[bytes, int, int, int]:
        sb = binfo.UsrData.sSystemBuffer
        w = int(sb.iWidth)
        h = int(sb.iHeight)
        y_stride = int(sb.iStride[0])
        uv_stride = int(sb.iStride[1])
        uv_w = w // 2
        uv_h = h // 2
        p0 = pp_dst[0] or binfo.pDst[0]
        p1 = pp_dst[1] or binfo.pDst[1]
        p2 = pp_dst[2] or binfo.pDst[2]
        if not (p0 and p1 and p2) or w <= 0 or h <= 0 or y_stride < w or uv_stride < uv_w:
            raise RuntimeError(f"Invalid decoded YUV buffer ({w}x{h}, strides={y_stride},{uv_stride})")

        if _has_real_numpy():
            y_raw = ctypes.string_at(p0, y_stride * h)
            u_raw = ctypes.string_at(p1, uv_stride * uv_h)
            v_raw = ctypes.string_at(p2, uv_stride * uv_h)
            y_arr = np.frombuffer(y_raw, dtype=np.uint8).reshape(h, y_stride)[:, :w]
            u_arr = np.frombuffer(u_raw, dtype=np.uint8).reshape(uv_h, uv_stride)[:, :uv_w]
            v_arr = np.frombuffer(v_raw, dtype=np.uint8).reshape(uv_h, uv_stride)[:, :uv_w]
            packed = (
                np.ascontiguousarray(y_arr).tobytes()
                + np.ascontiguousarray(u_arr).tobytes()
                + np.ascontiguousarray(v_arr).tobytes()
            )
        else:
            out = bytearray(w * h + 2 * uv_w * uv_h)
            pos = 0
            y_raw = ctypes.string_at(p0, y_stride * h)
            for row in range(h):
                r0 = row * y_stride
                out[pos : pos + w] = y_raw[r0 : r0 + w]
                pos += w
            for ptr in (p1, p2):
                p_raw = ctypes.string_at(ptr, uv_stride * uv_h)
                for row in range(uv_h):
                    r0 = row * uv_stride
                    out[pos : pos + uv_w] = p_raw[r0 : r0 + uv_w]
                    pos += uv_w
            packed = bytes(out)
        return packed, w, h, int(binfo.uiOutYuvTimeStamp)

    def feed_annexb(self, annexb: bytes, timestamp: int = 0) -> list[tuple[bytes, int, int, int]]:
        if self._closed:
            raise RuntimeError("OpenH264Decoder is closed")
        if not annexb:
            return []
        cbuf = (ctypes.c_ubyte * len(annexb)).from_buffer_copy(annexb)
        pp_dst = (ctypes.POINTER(ctypes.c_ubyte) * 3)()
        binfo = SBufferInfo()
        binfo.uiInBsTimeStamp = int(timestamp)
        self._vtbl.DecodeFrameNoDelay(self._dec, cbuf, len(annexb), pp_dst, ctypes.byref(binfo))
        if binfo.iBufferStatus == 1 and (pp_dst[0] or binfo.pDst[0]):
            return [self._extract_i420(pp_dst, binfo)]
        return []

    def flush(self) -> list[tuple[bytes, int, int, int]]:
        if self._closed:
            return []
        eos = ctypes.c_int(1)
        self._vtbl.SetOption(self._dec, DECODER_OPTION_END_OF_STREAM, ctypes.byref(eos))
        rem = ctypes.c_int(0)
        self._vtbl.GetOption(self._dec, DECODER_OPTION_NUM_OF_FRAMES_REMAINING_IN_BUFFER, ctypes.byref(rem))
        frames: list[tuple[bytes, int, int, int]] = []
        for _ in range(max(int(rem.value), 32)):
            pp_dst = (ctypes.POINTER(ctypes.c_ubyte) * 3)()
            binfo = SBufferInfo()
            self._vtbl.FlushFrame(self._dec, pp_dst, ctypes.byref(binfo))
            if binfo.iBufferStatus == 1 and (pp_dst[0] or binfo.pDst[0]):
                frames.append(self._extract_i420(pp_dst, binfo))
            else:
                break
        return frames

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        if self._dec.value:
            try:
                self._vtbl.Uninitialize(self._dec)
            finally:
                self._lib.WelsDestroyDecoder(self._dec)
                self._dec = ctypes.c_void_p()

    def __enter__(self) -> OpenH264Decoder:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
