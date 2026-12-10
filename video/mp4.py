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


# ---------------------------------------------------------------------------
# Color conversion: BT.709 / BT.601 YUV420p <-> RGB24 (NumPy vectorized + pure fallback)
# ---------------------------------------------------------------------------


def i420_to_rgb24(
    i420: bytes | bytearray,
    width: int,
    height: int,
    *,
    matrix: int = 1,
    full_range: bool = False,
) -> Any:
    """Convert tightly-packed I420 bytes into `(H, W, 3)` `uint8` RGB ndarray (or flat `bytes` without NumPy)."""
    y_size = width * height
    uv_w = width // 2
    uv_h = height // 2
    uv_size = uv_w * uv_h

    # Matrix coefficients (Kr, Kb): BT.709 (1) vs BT.601 (5/6)
    if matrix in (5, 6):
        kr, kb = 0.299, 0.114
    else:
        kr, kb = 0.2126, 0.0722
    kg = 1.0 - kr - kb
    c_rv = 2.0 * (1.0 - kr)
    c_bu = 2.0 * (1.0 - kb)
    c_gu = -2.0 * kb * (1.0 - kb) / kg
    c_gv = -2.0 * kr * (1.0 - kr) / kg

    if _has_real_numpy():
        buf = np.frombuffer(i420, dtype=np.uint8)
        y = buf[:y_size].reshape(height, width).astype(np.float32)
        u = buf[y_size : y_size + uv_size].reshape(uv_h, uv_w).repeat(2, axis=0).repeat(2, axis=1).astype(np.float32)
        v = buf[y_size + uv_size : y_size + 2 * uv_size].reshape(uv_h, uv_w).repeat(2, axis=0).repeat(2, axis=1).astype(np.float32)
        if full_range:
            yf = y
            uf = u - 128.0
            vf = v - 128.0
        else:
            yf = (y - 16.0) * (255.0 / 219.0)
            uf = (u - 128.0) * (255.0 / 224.0)
            vf = (v - 128.0) * (255.0 / 224.0)
        r = np.clip(np.rint(yf + c_rv * vf), 0.0, 255.0).astype(np.uint8)
        g = np.clip(np.rint(yf + c_gu * uf + c_gv * vf), 0.0, 255.0).astype(np.uint8)
        b = np.clip(np.rint(yf + c_bu * uf), 0.0, 255.0).astype(np.uint8)
        return np.stack((r, g, b), axis=-1)

    # Pure-Python fallback when NumPy is absent/stubbed
    out = bytearray(width * height * 3)
    y_scale = 1.0 if full_range else (255.0 / 219.0)
    y_off = 0.0 if full_range else 16.0
    c_scale = 1.0 if full_range else (255.0 / 224.0)
    u_base = y_size
    v_base = y_size + uv_size
    dst = 0
    for row in range(height):
        uv_row = (row >> 1) * uv_w
        y_row = row * width
        for col in range(width):
            yv = (i420[y_row + col] - y_off) * y_scale
            uv_idx = uv_row + (col >> 1)
            uv = (i420[u_base + uv_idx] - 128.0) * c_scale
            vv = (i420[v_base + uv_idx] - 128.0) * c_scale
            r = int(round(yv + c_rv * vv))
            g = int(round(yv + c_gu * uv + c_gv * vv))
            b = int(round(yv + c_bu * uv))
            out[dst] = 0 if r < 0 else (255 if r > 255 else r)
            out[dst + 1] = 0 if g < 0 else (255 if g > 255 else g)
            out[dst + 2] = 0 if b < 0 else (255 if b > 255 else b)
            dst += 3
    return bytes(out)


def rgb24_to_i420(rgb: Any, width: int, height: int, *, full_range: bool = False) -> bytes:
    """Convert `(H, W, 3)` `uint8` RGB (ndarray or flat RGB bytes) into tightly-packed BT.709 I420 bytes."""
    if width <= 0 or height <= 0 or (width & 1) or (height & 1):
        raise ValueError(f"I420 requires positive even dimensions, got {width}x{height}")
    kr, kb = 0.2126, 0.0722
    kg = 1.0 - kr - kb

    if _has_real_numpy():
        if isinstance(rgb, (bytes, bytearray, memoryview)):
            arr = np.frombuffer(rgb, dtype=np.uint8).reshape(height, width, 3).astype(np.float32)
        else:
            arr = np.asarray(rgb, dtype=np.float32).reshape(height, width, 3)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        y_norm = (kr * r + kg * g + kb * b) / 255.0
        u_norm = ((b / 255.0) - y_norm) / (2.0 * (1.0 - kb))
        v_norm = ((r / 255.0) - y_norm) / (2.0 * (1.0 - kr))
        if full_range:
            y_u8 = np.clip(np.rint(y_norm * 255.0), 0.0, 255.0).astype(np.uint8)
            u_full = u_norm * 255.0 + 128.0
            v_full = v_norm * 255.0 + 128.0
        else:
            y_u8 = np.clip(np.rint(y_norm * 219.0 + 16.0), 16.0, 235.0).astype(np.uint8)
            u_full = u_norm * 224.0 + 128.0
            v_full = v_norm * 224.0 + 128.0
        u_sub = u_full.reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3))
        v_sub = v_full.reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3))
        lo, hi = (0.0, 255.0) if full_range else (16.0, 240.0)
        u_u8 = np.clip(np.rint(u_sub), lo, hi).astype(np.uint8)
        v_u8 = np.clip(np.rint(v_sub), lo, hi).astype(np.uint8)
        return y_u8.tobytes() + u_u8.tobytes() + v_u8.tobytes()

    raw = bytes(rgb)
    y_size = width * height
    uv_w = width // 2
    uv_h = height // 2
    y_out = bytearray(y_size)
    u_acc = [0.0] * (uv_w * uv_h)
    v_acc = [0.0] * (uv_w * uv_h)
    y_mul = 255.0 if full_range else 219.0
    y_add = 0.0 if full_range else 16.0
    c_mul = 255.0 if full_range else 224.0
    inv_u = 1.0 / (2.0 * (1.0 - kb))
    inv_v = 1.0 / (2.0 * (1.0 - kr))
    for row in range(height):
        uv_row = (row >> 1) * uv_w
        for col in range(width):
            p = (row * width + col) * 3
            r = raw[p] / 255.0
            g = raw[p + 1] / 255.0
            b = raw[p + 2] / 255.0
            yn = kr * r + kg * g + kb * b
            yv = int(round(yn * y_mul + y_add))
            y_out[row * width + col] = 0 if yv < 0 else (255 if yv > 255 else yv)
            ui = uv_row + (col >> 1)
            u_acc[ui] += ((b - yn) * inv_u) * c_mul + 128.0
            v_acc[ui] += ((r - yn) * inv_v) * c_mul + 128.0
    u_out = bytearray(uv_w * uv_h)
    v_out = bytearray(uv_w * uv_h)
    lo_i, hi_i = (0, 255) if full_range else (16, 240)
    for i in range(uv_w * uv_h):
        uv = int(round(u_acc[i] * 0.25))
        vv = int(round(v_acc[i] * 0.25))
        u_out[i] = lo_i if uv < lo_i else (hi_i if uv > hi_i else uv)
        v_out[i] = lo_i if vv < lo_i else (hi_i if vv > hi_i else vv)
    return bytes(y_out) + bytes(u_out) + bytes(v_out)


# ---------------------------------------------------------------------------
# Pure-Python WAV + MP3 Frame Parsing & Zero-GPL Audio Codec Helpers
# ---------------------------------------------------------------------------

_MP3_BITRATES_V1_L3 = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0)
_MP3_BITRATES_V2_L3 = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0)
_MP3_SAMPLE_RATES = {
    3: (44100, 48000, 32000, 0),  # MPEG-1
    2: (22050, 24000, 16000, 0),  # MPEG-2
    0: (11025, 12000, 8000, 0),   # MPEG-2.5
}


def parse_mp3_frames(raw: bytes) -> tuple[list[bytes], int, int, int, int, int]:
    """Parse raw MPEG Layer III frames, stripping ID3v2/ID3v1 and Xing/Info/VBRI header frames.

    Returns `(frames, sample_rate, samples_per_frame, channels, avg_bitrate_bps, mpeg_version_id)`.
    """
    data = memoryview(raw)
    n = len(data)
    pos = 0
    if n >= 10 and bytes(data[:3]) == b"ID3":
        tag_size = (
            ((data[6] & 0x7F) << 21)
            | ((data[7] & 0x7F) << 14)
            | ((data[8] & 0x7F) << 7)
            | (data[9] & 0x7F)
        )
        has_footer = bool(data[5] & 0x10)
        pos = min(n, 10 + tag_size + (10 if has_footer else 0))

    end = n - 128 if (n - pos >= 128 and bytes(data[n - 128 : n - 125]) == b"TAG") else n

    frames: list[bytes] = []
    sample_rate = 0
    samples_per_frame = 1152
    channels = 2
    mpeg_ver = 3
    total_bitrate = 0

    while pos + 4 <= end:
        if data[pos] != 0xFF or (data[pos + 1] & 0xE0) != 0xE0:
            pos += 1
            continue
        ver = (data[pos + 1] >> 3) & 0x03
        layer = (data[pos + 1] >> 1) & 0x03
        br_idx = (data[pos + 2] >> 4) & 0x0F
        sr_idx = (data[pos + 2] >> 2) & 0x03
        pad = (data[pos + 2] >> 1) & 0x01
        ch_mode = (data[pos + 3] >> 6) & 0x03
        if ver == 1 or layer != 1 or br_idx in (0, 15) or sr_idx == 3:
            pos += 1
            continue
        sr = _MP3_SAMPLE_RATES[ver][sr_idx]
        br_kbps = _MP3_BITRATES_V1_L3[br_idx] if ver == 3 else _MP3_BITRATES_V2_L3[br_idx]
        if sr <= 0 or br_kbps <= 0:
            pos += 1
            continue
        br_bps = br_kbps * 1000
        spf = 1152 if ver == 3 else 576
        flen = (144 * br_bps // sr + pad) if ver == 3 else (72 * br_bps // sr + pad)
        if flen < 4 or pos + flen > end:
            break
        frame_bytes = bytes(data[pos : pos + flen])
        pos += flen

        # Skip Xing / Info / VBRI metadata header frame (never audio payload in MP4 mdat)
        if not frames and (b"Xing" in frame_bytes[:64] or b"Info" in frame_bytes[:64] or b"VBRI" in frame_bytes[:64]):
            continue

        if sample_rate == 0:
            sample_rate = sr
            samples_per_frame = spf
            channels = 1 if ch_mode == 3 else 2
            mpeg_ver = ver
        total_bitrate += br_bps
        frames.append(frame_bytes)

    if not frames or sample_rate <= 0:
        raise ValueError("No valid MPEG Layer III audio frames found")
    avg_br = total_bitrate // len(frames)
    return frames, sample_rate, samples_per_frame, channels, avg_br, mpeg_ver


def _parse_wav_bytes(buf: bytes) -> tuple[int, int, int, int, bytes]:
    if len(buf) < 44 or buf[:4] != b"RIFF" or buf[8:12] != b"WAVE":
        raise ValueError("Not a RIFF/WAVE audio file")
    pos = 12
    fmt_tag = 0
    channels = 0
    sample_rate = 0
    bits = 0
    data_bytes: bytes | None = None
    n = len(buf)
    while pos + 8 <= n:
        cid = buf[pos : pos + 4]
        csz = struct.unpack_from("<I", buf, pos + 4)[0]
        cstart = pos + 8
        cend = min(n, cstart + csz)
        if cid == b"fmt " and csz >= 16:
            fmt_tag, channels, sample_rate, _br, _ba, bits = struct.unpack_from("<HHIIHH", buf, cstart)
            if fmt_tag == 0xFFFE and csz >= 40:
                fmt_tag = struct.unpack_from("<H", buf, cstart + 24)[0]
        elif cid == b"data":
            data_bytes = buf[cstart:cend]
        pos = cstart + csz + (csz & 1)
    if data_bytes is None or channels <= 0 or sample_rate <= 0 or bits <= 0:
        raise ValueError("Incomplete RIFF/WAVE header")
    return fmt_tag, channels, sample_rate, bits, data_bytes


def read_wav_pcm(path: str | Path) -> tuple[Any, int, int]:
    """Decode RIFF/WAVE file into channels-first float32 `(C, N)` (or list-of-lists if NumPy stubbed), `sample_rate`, `channels`."""
    raw = Path(path).read_bytes()
    fmt_tag, channels, sample_rate, bits, data = _parse_wav_bytes(raw)
    bpf = channels * (bits // 8)
    usable = (len(data) // bpf) * bpf
    payload = data[:usable]
    n_samples = usable // bpf

    if _has_real_numpy():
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
        return np.ascontiguousarray(arr.reshape(n_samples, channels).T, dtype=np.float32), sample_rate, channels

    # Pure-Python fallback (16-bit PCM / 32-bit float)
    ch_lists: list[list[float]] = [[] for _ in range(channels)]
    if fmt_tag == 1 and bits == 16:
        vals = struct.unpack(f"<{n_samples * channels}h", payload)
        inv = 1.0 / 32768.0
        for i in range(n_samples):
            base = i * channels
            for c in range(channels):
                ch_lists[c].append(vals[base + c] * inv)
    elif fmt_tag == 3 and bits == 32:
        vals = struct.unpack(f"<{n_samples * channels}f", payload)
        for i in range(n_samples):
            base = i * channels
            for c in range(channels):
                ch_lists[c].append(float(vals[base + c]))
    else:
        raise ValueError(f"Unsupported WAV encoding without NumPy: tag={fmt_tag}, bits={bits}")
    return ch_lists, sample_rate, channels


def write_wav_pcm(path: str | Path, audio_cf: Any, sample_rate: int) -> Path:
    """Write channels-first float32 `(C, N)` audio as 16-bit signed PCM RIFF/WAVE."""
    dest = Path(path)
    sr = int(sample_rate)
    if _has_real_numpy() and not isinstance(audio_cf, list):
        arr = np.asarray(audio_cf, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        channels = int(arr.shape[0])
        pcm = np.clip(np.rint(arr.T * 32767.0), -32768.0, 32767.0).astype("<i2")
        pcm_bytes = np.ascontiguousarray(pcm).tobytes()
    else:
        if audio_cf and not isinstance(audio_cf[0], (list, tuple)):
            ch_lists = [list(audio_cf)]
        else:
            ch_lists = [list(c) for c in audio_cf]
        channels = len(ch_lists)
        n = len(ch_lists[0]) if channels else 0
        interleaved: list[int] = []
        for i in range(n):
            for c in range(channels):
                v = int(round(max(-1.0, min(1.0, float(ch_lists[c][i]))) * 32767.0))
                interleaved.append(max(-32768, min(32767, v)))
        pcm_bytes = struct.pack(f"<{len(interleaved)}h", *interleaved)

    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_bytes)
    return dest


def resample_audio_array(audio_cf: Any, src_sr: int, dst_sr: int) -> Any:
    """Zero-LGPL polyphase FIR audio resampling via BSD-3 `scipy.signal.resample_poly`."""
    src_i = int(src_sr)
    dst_i = int(dst_sr)
    if src_i == dst_i:
        return audio_cf
    if _has_real_numpy() and not isinstance(audio_cf, list):
        arr = np.ascontiguousarray(audio_cf, dtype=np.float32)
        if arr.size == 0:
            return arr
        try:
            from scipy.signal import firwin, resample_poly

            g = math.gcd(src_i, dst_i)
            up = dst_i // g
            down = src_i // g
            max_rate = max(up, down)
            if max_rate <= 256:
                half_len = 64 * max_rate
                fir = firwin(2 * half_len + 1, 0.95 / float(max_rate), window=("kaiser", 12.0))
                out = resample_poly(arr, up, down, axis=-1, window=fir)
            else:
                out = resample_poly(arr, up, down, axis=-1, window=("kaiser", 12.0))
            return np.ascontiguousarray(out, dtype=np.float32)
        except ImportError:
            n_in = arr.shape[-1]
            n_out = max(1, int(round(n_in * dst_i / float(src_i))))
            x_old = np.linspace(0.0, 1.0, n_in, endpoint=False)
            x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
            if arr.ndim == 1:
                return np.interp(x_new, x_old, arr).astype(np.float32)
            return np.stack([np.interp(x_new, x_old, arr[c]).astype(np.float32) for c in range(arr.shape[0])], axis=0)

    # Pure-Python linear resampling fallback for stubbed test environments
    ch_lists = [list(c) for c in audio_cf]
    n_in = len(ch_lists[0]) if ch_lists else 0
    if n_in == 0:
        return ch_lists
    n_out = max(1, int(round(n_in * dst_i / float(src_i))))
    ratio = src_i / float(dst_i)
    res: list[list[float]] = []
    for ch in ch_lists:
        out_c: list[float] = []
        for i in range(n_out):
            pos = i * ratio
            idx = int(pos)
            frac = pos - idx
            if idx + 1 < n_in:
                out_c.append(ch[idx] * (1.0 - frac) + ch[idx + 1] * frac)
            else:
                out_c.append(ch[min(idx, n_in - 1)])
        res.append(out_c)
    return res


def _waveform_to_channels_first(waveform: Any) -> Any:
    if _has_real_torch() and isinstance(waveform, torch.Tensor):
        wf = waveform.detach().to(device="cpu", dtype=torch.float32)
        if wf.ndim == 3:
            wf = wf.squeeze(0)
        elif wf.ndim == 1:
            wf = wf.unsqueeze(0)
        return np.ascontiguousarray(wf.contiguous().numpy(), dtype=np.float32)
    if _has_real_numpy() and not isinstance(waveform, list):
        arr = np.asarray(waveform, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        elif arr.ndim == 1:
            arr = arr[None, :]
        return np.ascontiguousarray(arr, dtype=np.float32)
    return waveform


def encode_pcm_to_mp3(waveform: Any, sample_rate: int, kbps: int = 192) -> bytes | None:
    """Encode float32 PCM audio to patent-free MPEG-1 Layer III MP3 via MIT `dsp==0.3.5`."""
    dsp = _try_import_dsp()
    if dsp is None or not callable(getattr(dsp, "encode_mp3", None)):
        return None
    cf = _waveform_to_channels_first(waveform)
    if _has_real_numpy():
        arr = np.ascontiguousarray(np.clip(cf, -1.0, 1.0), dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] > 2:
            arr = np.ascontiguousarray(arr[:2])
        if arr.shape[-1] == 0:
            return None
        return bytes(dsp.encode_mp3(arr, sample_rate=int(sample_rate), kbps=int(kbps)))
    return None


# ---------------------------------------------------------------------------
# Pure-Python ISO-BMFF MP4 Parser / Demuxer (streaming seeks, zero full-file load)
# ---------------------------------------------------------------------------


@dataclass
class Mp4Sample:
    offset: int
    size: int
    dts: int
    pts: int
    duration: int
    is_sync: bool


@dataclass
class Mp4Track:
    track_id: int
    handler: str  # "vide" | "soun" | other
    timescale: int
    duration: int
    width: int = 0
    height: int = 0
    codec: str = ""
    raw_stsd_entry: bytes = b""
    # H.264 video specifics
    sps_list: list[bytes] | None = None
    pps_list: list[bytes] | None = None
    nal_length_size: int = 4
    color_primaries: int = 1
    color_trc: int = 1
    color_matrix: int = 1
    color_full_range: bool = False
    # Audio specifics
    channels: int = 0
    sample_rate: int = 0
    sample_size_bits: int = 16
    object_type_indication: int | None = None
    # Sample table
    samples: list[Mp4Sample] | None = None


@dataclass
class Mp4Info:
    movie_timescale: int
    movie_duration: int
    tracks: list[Mp4Track]
    moov_offset: int
    mdat_offset: int

    @property
    def is_faststart(self) -> bool:
        return self.moov_offset >= 0 and self.mdat_offset >= 0 and self.moov_offset < self.mdat_offset

    @property
    def video(self) -> Mp4Track | None:
        return next((t for t in self.tracks if t.handler == "vide"), None)

    @property
    def audio(self) -> Mp4Track | None:
        return next((t for t in self.tracks if t.handler == "soun"), None)


def _iter_mem_boxes(buf: bytes | memoryview, start: int = 0, end: int | None = None) -> Iterator[tuple[bytes, int, int]]:
    view = memoryview(buf)
    limit = len(view) if end is None else min(len(view), end)
    pos = start
    while pos + 8 <= limit:
        size, btype = struct.unpack_from(">I4s", view, pos)
        hdr = 8
        if size == 1:
            if pos + 16 > limit:
                break
            size = struct.unpack_from(">Q", view, pos + 8)[0]
            hdr = 16
        elif size == 0:
            size = limit - pos
        if size < hdr or pos + size > limit:
            break
        yield btype, pos + hdr, pos + size
        pos += size


def _parse_avcc(payload: bytes) -> tuple[list[bytes], list[bytes], int]:
    if len(payload) < 7 or payload[0] != 1:
        raise ValueError("Invalid avcC box")
    nal_len_size = (payload[4] & 0x03) + 1
    num_sps = payload[5] & 0x1F
    pos = 6
    sps_list: list[bytes] = []
    for _ in range(num_sps):
        if pos + 2 > len(payload):
            break
        slen = struct.unpack_from(">H", payload, pos)[0]
        pos += 2
        sps_list.append(bytes(payload[pos : pos + slen]))
        pos += slen
    pps_list: list[bytes] = []
    if pos < len(payload):
        num_pps = payload[pos]
        pos += 1
        for _ in range(num_pps):
            if pos + 2 > len(payload):
                break
            plen = struct.unpack_from(">H", payload, pos)[0]
            pos += 2
            pps_list.append(bytes(payload[pos : pos + plen]))
            pos += plen
    return sps_list, pps_list, nal_len_size


def _parse_esds_oti(payload: bytes) -> int | None:
    """Extract DecoderConfigDescriptor `objectTypeIndication` from an ISO-14496 `esds` FullBox."""
    if len(payload) < 8:
        return None
    pos = 4  # skip version(1) + flags(3)
    n = len(payload)

    def _read_len(idx: int) -> tuple[int, int]:
        val = 0
        for _ in range(4):
            if idx >= n:
                return val, idx
            b = payload[idx]
            idx += 1
            val = (val << 7) | (b & 0x7F)
            if not (b & 0x80):
                break
        return val, idx

    while pos < n:
        tag = payload[pos]
        pos += 1
        dlen, pos = _read_len(pos)
        if tag == 0x03:  # ES_Descriptor
            if pos + 3 > n:
                break
            flags = payload[pos + 2]
            pos += 3
            if flags & 0x80:
                pos += 2
            if flags & 0x40 and pos < n:
                pos += 1 + payload[pos]
            if flags & 0x20:
                pos += 2
        elif tag == 0x04:  # DecoderConfigDescriptor
            if pos < n:
                return int(payload[pos])
            break
        else:
            pos += dlen
    return None


def _parse_trak(moov: bytes, start: int, end: int) -> Mp4Track | None:
    track_id = 0
    tk_width = 0
    tk_height = 0
    handler = ""
    timescale = 0
    duration = 0
    codec = ""
    raw_stsd_entry = b""
    sps_list: list[bytes] = []
    pps_list: list[bytes] = []
    nal_length_size = 4
    color_primaries = 1
    color_trc = 1
    color_matrix = 1
    color_full_range = False
    channels = 0
    sample_rate = 0
    sample_size_bits = 16
    oti: int | None = None

    stts_entries: list[tuple[int, int]] = []
    ctts_entries: list[tuple[int, int]] = []
    stsc_entries: list[tuple[int, int, int]] = []
    stsz_uniform = 0
    stsz_count = 0
    stsz_sizes: list[int] = []
    chunk_offsets: list[int] = []
    sync_samples: set[int] | None = None

    for btype, s, e in _iter_mem_boxes(moov, start, end):
        if btype == b"tkhd" and e - s >= 80:
            ver = moov[s]
            if ver == 1 and e - s >= 96:
                track_id = struct.unpack_from(">I", moov, s + 20)[0]
                tk_width = struct.unpack_from(">I", moov, s + 88)[0] >> 16
                tk_height = struct.unpack_from(">I", moov, s + 92)[0] >> 16
            else:
                track_id = struct.unpack_from(">I", moov, s + 12)[0]
                tk_width = struct.unpack_from(">I", moov, s + 76)[0] >> 16
                tk_height = struct.unpack_from(">I", moov, s + 80)[0] >> 16
        elif btype == b"mdia":
            for mtype, ms, me in _iter_mem_boxes(moov, s, e):
                if mtype == b"mdhd" and me - ms >= 24:
                    ver = moov[ms]
                    if ver == 1 and me - ms >= 36:
                        timescale = struct.unpack_from(">I", moov, ms + 20)[0]
                        duration = struct.unpack_from(">Q", moov, ms + 24)[0]
                    else:
                        timescale = struct.unpack_from(">I", moov, ms + 12)[0]
                        duration = struct.unpack_from(">I", moov, ms + 16)[0]
                elif mtype == b"hdlr" and me - ms >= 12:
                    handler = moov[ms + 8 : ms + 12].decode("ascii", errors="ignore")
                elif mtype == b"minf":
                    for itype, is_, ie in _iter_mem_boxes(moov, ms, me):
                        if itype != b"stbl":
                            continue
                        for stype, ss, se in _iter_mem_boxes(moov, is_, ie):
                            if stype == b"stsd" and se - ss >= 16:
                                entry_start = ss + 8
                                esize, ecodec = struct.unpack_from(">I4s", moov, entry_start)
                                if esize >= 8 and entry_start + esize <= se:
                                    raw_stsd_entry = moov[entry_start : entry_start + esize]
                                    codec = ecodec.decode("ascii", errors="ignore")
                                    if codec in ("avc1", "avc3", "hvc1", "hev1") and esize >= 86:
                                        w_sd, h_sd = struct.unpack_from(">HH", moov, entry_start + 32)
                                        if w_sd > 0 and h_sd > 0:
                                            tk_width, tk_height = w_sd, h_sd
                                        for ctype, cs, ce in _iter_mem_boxes(moov, entry_start + 86, entry_start + esize):
                                            if ctype == b"avcC":
                                                sps_list, pps_list, nal_length_size = _parse_avcc(moov[cs:ce])
                                            elif ctype == b"colr" and ce - cs >= 11 and moov[cs : cs + 4] == b"nclx":
                                                color_primaries, color_trc, color_matrix, rbyte = struct.unpack_from(
                                                    ">HHHB", moov, cs + 4
                                                )
                                                color_full_range = bool(rbyte & 0x80)
                                    elif esize >= 36:
                                        channels, sample_size_bits = struct.unpack_from(">HH", moov, entry_start + 24)
                                        sample_rate = struct.unpack_from(">I", moov, entry_start + 32)[0] >> 16
                                        for ctype, cs, ce in _iter_mem_boxes(moov, entry_start + 36, entry_start + esize):
                                            if ctype == b"esds":
                                                oti = _parse_esds_oti(moov[cs:ce])
                            elif stype == b"stts" and se - ss >= 8:
                                cnt = struct.unpack_from(">I", moov, ss + 4)[0]
                                pos = ss + 8
                                for _ in range(cnt):
                                    if pos + 8 > se:
                                        break
                                    sc, sd = struct.unpack_from(">II", moov, pos)
                                    stts_entries.append((sc, sd))
                                    pos += 8
                            elif stype == b"ctts" and se - ss >= 8:
                                ver = moov[ss]
                                cnt = struct.unpack_from(">I", moov, ss + 4)[0]
                                pos = ss + 8
                                fmt = ">Ii" if ver == 1 else ">II"
                                for _ in range(cnt):
                                    if pos + 8 > se:
                                        break
                                    sc, co = struct.unpack_from(fmt, moov, pos)
                                    ctts_entries.append((sc, co))
                                    pos += 8
                            elif stype == b"stsc" and se - ss >= 8:
                                cnt = struct.unpack_from(">I", moov, ss + 4)[0]
                                pos = ss + 8
                                for _ in range(cnt):
                                    if pos + 12 > se:
                                        break
                                    fc, spc, sdi = struct.unpack_from(">III", moov, pos)
                                    stsc_entries.append((fc, spc, sdi))
                                    pos += 12
                            elif stype == b"stsz" and se - ss >= 12:
                                stsz_uniform, stsz_count = struct.unpack_from(">II", moov, ss + 4)
                                if stsz_uniform == 0:
                                    pos = ss + 12
                                    for _ in range(stsz_count):
                                        if pos + 4 > se:
                                            break
                                        stsz_sizes.append(struct.unpack_from(">I", moov, pos)[0])
                                        pos += 4
                            elif stype == b"stco" and se - ss >= 8:
                                cnt = struct.unpack_from(">I", moov, ss + 4)[0]
                                pos = ss + 8
                                for _ in range(cnt):
                                    if pos + 4 > se:
                                        break
                                    chunk_offsets.append(struct.unpack_from(">I", moov, pos)[0])
                                    pos += 4
                            elif stype == b"co64" and se - ss >= 8:
                                cnt = struct.unpack_from(">I", moov, ss + 4)[0]
                                pos = ss + 8
                                for _ in range(cnt):
                                    if pos + 8 > se:
                                        break
                                    chunk_offsets.append(struct.unpack_from(">Q", moov, pos)[0])
                                    pos += 8
                            elif stype == b"stss" and se - ss >= 8:
                                cnt = struct.unpack_from(">I", moov, ss + 4)[0]
                                sync_samples = set()
                                pos = ss + 8
                                for _ in range(cnt):
                                    if pos + 4 > se:
                                        break
                                    sync_samples.add(struct.unpack_from(">I", moov, pos)[0])
                                    pos += 4

    if not handler:
        return None

    # Expand per-sample sizes, durations, composition offsets, and byte offsets
    total_samples = stsz_count if stsz_uniform > 0 else len(stsz_sizes)
    sizes = [stsz_uniform] * total_samples if stsz_uniform > 0 else stsz_sizes

    durations: list[int] = []
    for sc, sd in stts_entries:
        durations.extend([sd] * sc)
    if len(durations) < total_samples:
        last_d = durations[-1] if durations else 1
        durations.extend([last_d] * (total_samples - len(durations)))

    ct_offsets: list[int] = []
    if ctts_entries:
        for sc, co in ctts_entries:
            ct_offsets.extend([co] * sc)
    if len(ct_offsets) < total_samples:
        ct_offsets.extend([0] * (total_samples - len(ct_offsets)))

    samples: list[Mp4Sample] = []
    if chunk_offsets and stsc_entries and total_samples > 0:
        n_chunks = len(chunk_offsets)
        sample_idx = 0
        dts = 0
        for stsc_i, (first_chunk, spc, _sdi) in enumerate(stsc_entries):
            next_first = stsc_entries[stsc_i + 1][0] if stsc_i + 1 < len(stsc_entries) else (n_chunks + 1)
            for chunk_1based in range(first_chunk, min(next_first, n_chunks + 1)):
                cur_off = chunk_offsets[chunk_1based - 1]
                for _ in range(spc):
                    if sample_idx >= total_samples:
                        break
                    sz = sizes[sample_idx]
                    dur = durations[sample_idx]
                    pts = dts + ct_offsets[sample_idx]
                    is_sync = True if sync_samples is None else ((sample_idx + 1) in sync_samples)
                    samples.append(Mp4Sample(offset=cur_off, size=sz, dts=dts, pts=pts, duration=dur, is_sync=is_sync))
                    cur_off += sz
                    dts += dur
                    sample_idx += 1
                if sample_idx >= total_samples:
                    break
            if sample_idx >= total_samples:
                break

    return Mp4Track(
        track_id=track_id,
        handler=handler,
        timescale=timescale,
        duration=duration,
        width=tk_width,
        height=tk_height,
        codec=codec,
        raw_stsd_entry=raw_stsd_entry,
        sps_list=sps_list,
        pps_list=pps_list,
        nal_length_size=nal_length_size,
        color_primaries=color_primaries,
        color_trc=color_trc,
        color_matrix=color_matrix,
        color_full_range=color_full_range,
        channels=channels,
        sample_rate=sample_rate,
        sample_size_bits=sample_size_bits,
        object_type_indication=oti,
        samples=samples,
    )


def parse_mp4(path: str | Path) -> Mp4Info:
    """Parse ISO-BMFF MP4 metadata (`moov` before or after `mdat`) using streaming file seeks."""
    p = Path(path)
    file_size = p.stat().st_size
    moov_bytes: bytes | None = None
    moov_offset = -1
    mdat_offset = -1

    with p.open("rb") as fh:
        pos = 0
        while pos + 8 <= file_size:
            fh.seek(pos)
            hdr = fh.read(8)
            if len(hdr) < 8:
                break
            size, btype = struct.unpack(">I4s", hdr)
            hdr_len = 8
            if size == 1:
                ext = fh.read(8)
                if len(ext) < 8:
                    break
                size = struct.unpack(">Q", ext)[0]
                hdr_len = 16
            elif size == 0:
                size = file_size - pos
            if size < hdr_len:
                break
            if btype == b"moov":
                moov_offset = pos
                moov_bytes = fh.read(size - hdr_len)
            elif btype == b"mdat" and mdat_offset < 0:
                mdat_offset = pos
            pos += size

    if moov_bytes is None:
        raise ValueError(f"Not a valid MP4 container (missing moov box): {p}")

    movie_timescale = 1000
    movie_duration = 0
    tracks: list[Mp4Track] = []
    for btype, s, e in _iter_mem_boxes(moov_bytes):
        if btype == b"mvhd" and e - s >= 24:
            ver = moov_bytes[s]
            if ver == 1 and e - s >= 36:
                movie_timescale = struct.unpack_from(">I", moov_bytes, s + 20)[0]
                movie_duration = struct.unpack_from(">Q", moov_bytes, s + 24)[0]
            else:
                movie_timescale = struct.unpack_from(">I", moov_bytes, s + 12)[0]
                movie_duration = struct.unpack_from(">I", moov_bytes, s + 16)[0]
        elif btype == b"trak":
            tr = _parse_trak(moov_bytes, s, e)
            if tr is not None:
                tracks.append(tr)

    return Mp4Info(
        movie_timescale=movie_timescale,
        movie_duration=movie_duration,
        tracks=tracks,
        moov_offset=moov_offset,
        mdat_offset=mdat_offset,
    )


def _is_mp4_file(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            head = fh.read(12)
        return len(head) >= 8 and head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free")
    except OSError:
        return False


def has_audio_stream(path: str | Path) -> bool:
    """Return True iff `path` is an audio file or an MP4 container carrying an audio (`soun`) track."""
    p = Path(path)
    if not p.is_file():
        return False
    try:
        with p.open("rb") as fh:
            head = fh.read(12)
    except OSError:
        return False
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return True
    if len(head) >= 4 and (head[:4] in (b"fLaC", b"OggS") or head[:3] == b"ID3" or (head[0] == 0xFF and (head[1] & 0xE0) == 0xE0)):
        return True
    if _is_mp4_file(p):
        try:
            return parse_mp4(p).audio is not None
        except Exception:
            return False
    return False


def probe_video(path: str | Path) -> dict[str, Any]:
    """Probe MP4 metadata without external subprocesses: `{width, height, fps, num_frames, duration, has_audio}`."""
    info = parse_mp4(path)
    vid = info.video
    if vid is None:
        raise ValueError(f"MP4 contains no video track: {path}")
    samples = vid.samples or []
    num_frames = len(samples)
    total_ticks = sum(s.duration for s in samples) or vid.duration
    duration = (total_ticks / float(vid.timescale)) if (vid.timescale > 0 and total_ticks > 0) else 0.0
    if duration > 0.0 and num_frames > 0:
        fps = num_frames / duration
    elif samples and samples[0].duration > 0 and vid.timescale > 0:
        fps = vid.timescale / float(samples[0].duration)
    else:
        fps = 24.0
    # Snap near-integer rates (e.g. 24.0000001 -> 24.0) while preserving 23.976 / 29.97
    if abs(fps - round(fps)) < 1e-3:
        fps = float(round(fps))
    return {
        "width": int(vid.width),
        "height": int(vid.height),
        "fps": float(fps),
        "num_frames": int(num_frames),
        "duration": float(duration),
        "has_audio": info.audio is not None,
    }


def get_videostream_fps(path: str | Path) -> float:
    return float(probe_video(path)["fps"])


@dataclass(frozen=True)
class _FallbackPixelShape:
    batch: int
    frames: int
    height: int
    width: int
    fps: float


def get_videostream_metadata(path: str | Path, fps: float | None = None) -> Any:
    """Drop-in replacement for LTX-2 `get_videostream_metadata` returning `VideoPixelShape(batch=1, ...)`."""
    p = Path(path)
    meta = probe_video(p)
    stream_fps = float(meta["fps"]) if meta["fps"] > 0 else float(fps or 24.0)
    try:
        from ltx_core.types import VideoPixelShape

        return VideoPixelShape(
            batch=1,
            frames=int(meta["num_frames"]),
            height=int(meta["height"]),
            width=int(meta["width"]),
            fps=stream_fps,
        )
    except Exception:
        return _FallbackPixelShape(
            batch=1,
            frames=int(meta["num_frames"]),
            height=int(meta["height"]),
            width=int(meta["width"]),
            fps=stream_fps,
        )


# ---------------------------------------------------------------------------
# Streaming Video & Audio Decoders (Cisco OpenH264 + MIT miniaudio / pure WAV)
# ---------------------------------------------------------------------------


def _avcc_sample_to_annexb(sample_bytes: bytes, nal_length_size: int) -> bytes:
    n = len(sample_bytes)
    pos = 0
    out = bytearray()
    while pos + nal_length_size <= n:
        if nal_length_size == 4:
            nlen = struct.unpack_from(">I", sample_bytes, pos)[0]
        elif nal_length_size == 2:
            nlen = struct.unpack_from(">H", sample_bytes, pos)[0]
        elif nal_length_size == 1:
            nlen = sample_bytes[pos]
        else:
            nlen = int.from_bytes(sample_bytes[pos : pos + nal_length_size], "big")
        pos += nal_length_size
        if nlen <= 0 or pos + nlen > n:
            break
        out.extend(b"\x00\x00\x00\x01")
        out.extend(sample_bytes[pos : pos + nlen])
        pos += nlen
    return bytes(out)


def _iter_decoded_rgb_frames(
    path: str | Path,
    *,
    start_time: float = 0.0,
    max_duration: float | None = None,
    starting_frame: int = 0,
    frame_cap: int | None = None,
    lib_path: str | Path | None = None,
) -> Iterator[Any]:
    info = parse_mp4(path)
    vid = info.video
    if vid is None or not vid.samples:
        return
    if vid.codec not in ("avc1", "avc3"):
        raise ValueError(f"Unsupported video codec {vid.codec!r}; expected H.264 (avc1/avc3)")

    sps_pps_annexb = b"".join(b"\x00\x00\x00\x01" + n for n in (vid.sps_list or []) + (vid.pps_list or []))
    timescale = float(vid.timescale or 24000)
    samples = vid.samples
    use_time_window = start_time > 0.0 or max_duration is not None
    end_time = (start_time + max_duration) if max_duration is not None else None

    # Find nearest preceding sync sample for efficient seek when start_time > 0
    decode_start_idx = 0
    if use_time_window and start_time > 0.0:
        target_pts = start_time * timescale
        for idx, smp in enumerate(samples):
            if smp.pts <= target_pts and smp.is_sync:
                decode_start_idx = idx
            elif smp.pts > target_pts:
                break
    elif starting_frame > 0:
        for idx in range(min(starting_frame, len(samples) - 1), -1, -1):
            if samples[idx].is_sync:
                decode_start_idx = idx
                break

    yielded = 0
    decoded_index = decode_start_idx
    sent_sps_pps = False

    with OpenH264Decoder(lib_path=lib_path) as dec, Path(path).open("rb") as fh:
        def _convert_and_filter(decoded_batch: list[tuple[bytes, int, int, int]]) -> Iterator[Any]:
            nonlocal yielded, decoded_index
            for i420, fw, fh_px, ts in decoded_batch:
                cur_idx = decoded_index
                decoded_index += 1
                if use_time_window:
                    t_sec = ts / timescale
                    if t_sec + 1e-6 < start_time:
                        continue
                    if end_time is not None and t_sec >= end_time - 1e-6:
                        return
                else:
                    if cur_idx < starting_frame:
                        continue
                rgb = i420_to_rgb24(i420, fw, fh_px, matrix=vid.color_matrix, full_range=vid.color_full_range)
                yield rgb
                yielded += 1
                if frame_cap is not None and yielded >= frame_cap:
                    return

        for idx in range(decode_start_idx, len(samples)):
            if frame_cap is not None and yielded >= frame_cap:
                break
            smp = samples[idx]
            fh.seek(smp.offset)
            raw_sample = fh.read(smp.size)
            annexb = _avcc_sample_to_annexb(raw_sample, vid.nal_length_size)
            if not sent_sps_pps and sps_pps_annexb:
                annexb = sps_pps_annexb + annexb
                sent_sps_pps = True
            out_frames = dec.feed_annexb(annexb, timestamp=smp.pts)
            for rgb in _convert_and_filter(out_frames):
                yield rgb
                if frame_cap is not None and yielded >= frame_cap:
                    break
            if use_time_window and end_time is not None and (smp.dts / timescale) > end_time + 1.0:
                break

        if frame_cap is None or yielded < frame_cap:
            for rgb in _convert_and_filter(dec.flush()):
                yield rgb
                if frame_cap is not None and yielded >= frame_cap:
                    break


def decode_video_frames(
    path: str | Path,
    device: Any = None,
    *,
    start_time: float = 0.0,
    max_duration: float | None = None,
    chunk_size: int = 16,
    lib_path: str | Path | None = None,
) -> Iterator[Any]:
    """Yield `(chunk_frames, H, W, 3)` `uint8` RGB `torch.Tensor` (or NumPy ndarray when `device is None`)."""
    buf: list[Any] = []
    limit = max(1, int(chunk_size))

    def _pack(frames_list: list[Any]) -> Any:
        if _has_real_numpy():
            arr = np.stack(frames_list, axis=0)
            if device is not None and _has_real_torch():
                return torch.from_numpy(arr).to(device=device, dtype=torch.uint8)
            return arr
        return frames_list

    for rgb in _iter_decoded_rgb_frames(
        path,
        start_time=start_time,
        max_duration=max_duration,
        lib_path=lib_path,
    ):
        buf.append(rgb)
        if len(buf) >= limit:
            yield _pack(buf)
            buf = []
    if buf:
        yield _pack(buf)


def decode_video_by_frame(
    path: str | Path,
    device: Any = None,
    *,
    starting_frame: int = 0,
    frame_cap: int | None = None,
    lib_path: str | Path | None = None,
) -> Iterator[Any]:
    """Yield `(1, H, W, 3)` `uint8` RGB frames matching LTX-2's `decode_video_by_frame` contract."""
    for rgb in _iter_decoded_rgb_frames(
        path,
        starting_frame=starting_frame,
        frame_cap=frame_cap,
        lib_path=lib_path,
    ):
        if _has_real_numpy() and device is not None and _has_real_torch():
            yield torch.from_numpy(rgb).to(device=device, dtype=torch.uint8).unsqueeze(0)
        elif _has_real_numpy():
            yield rgb[None, ...]
        else:
            yield rgb


def decode_audio_raw(
    path: str | Path,
    *,
    start_time: float = 0.0,
    max_duration: float | None = None,
) -> tuple[Any, int] | None:
    """Decode audio from WAV, MP3/FLAC, or MP4 (`mp4a` MP3 `0x6B`/`0x69` or PCM `sowt`/`twos`/`fl32`) -> `(C, N)` float32 + `sample_rate`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")
    with p.open("rb") as fh:
        head = fh.read(12)

    audio_cf: Any = None
    sample_rate = 0

    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        audio_cf, sample_rate, _ch = read_wav_pcm(p)
    elif _is_mp4_file(p):
        info = parse_mp4(p)
        aud = info.audio
        if aud is None or not aud.samples:
            return None
        payload = bytearray()
        with p.open("rb") as fh:
            for smp in aud.samples:
                fh.seek(smp.offset)
                payload.extend(fh.read(smp.size))
        raw_bytes = bytes(payload)
        if aud.codec in ("sowt", "twos", "lpcm", "fl32", "raw "):
            ch = max(1, aud.channels)
            sample_rate = aud.sample_rate or aud.timescale
            if aud.codec == "fl32":
                if _has_real_numpy():
                    arr = np.frombuffer(raw_bytes, dtype=">f4").astype(np.float32)
                    audio_cf = np.ascontiguousarray(arr.reshape(-1, ch).T, dtype=np.float32)
                else:
                    n = len(raw_bytes) // (4 * ch)
                    vals = struct.unpack(f">{n * ch}f", raw_bytes[: n * ch * 4])
                    audio_cf = [[float(vals[i * ch + c]) for i in range(n)] for c in range(ch)]
            else:
                endian = "<" if aud.codec in ("sowt", "lpcm") else ">"
                if _has_real_numpy():
                    arr = np.frombuffer(raw_bytes, dtype=f"{endian}i2").astype(np.float32) * (1.0 / 32768.0)
                    audio_cf = np.ascontiguousarray(arr.reshape(-1, ch).T, dtype=np.float32)
                else:
                    n = len(raw_bytes) // (2 * ch)
                    vals = struct.unpack(f"{endian}{n * ch}h", raw_bytes[: n * ch * 2])
                    audio_cf = [[vals[i * ch + c] / 32768.0 for i in range(n)] for c in range(ch)]
        elif (aud.codec == "mp4a" and aud.object_type_indication in (0x6B, 0x69, None)) or aud.codec == ".mp3":
            ma = _try_import_miniaudio()
            if ma is None:
                raise RuntimeError("MIT `miniaudio` package is required to decode MP3-in-MP4 audio tracks")
            dec = ma.decode(raw_bytes, output_format=ma.SampleFormat.FLOAT32)
            sample_rate = int(dec.sample_rate)
            ch = int(dec.nchannels)
            if _has_real_numpy():
                arr = np.frombuffer(dec.samples, dtype=np.float32).reshape(-1, ch).T.copy()
                audio_cf = np.ascontiguousarray(arr, dtype=np.float32)
            else:
                vals = list(dec.samples)
                n = len(vals) // ch
                audio_cf = [[float(vals[i * ch + c]) for i in range(n)] for c in range(ch)]
        else:
            ma = _try_import_miniaudio()
            if ma is not None:
                dec = ma.decode(raw_bytes, output_format=ma.SampleFormat.FLOAT32)
                sample_rate = int(dec.sample_rate)
                ch = int(dec.nchannels)
                arr = np.frombuffer(dec.samples, dtype=np.float32).reshape(-1, ch).T.copy()
                audio_cf = np.ascontiguousarray(arr, dtype=np.float32)
            else:
                raise RuntimeError(f"Unsupported MP4 audio track codec={aud.codec!r} oti={aud.object_type_indication}")
    else:
        ma = _try_import_miniaudio()
        if ma is None:
            raise RuntimeError(f"MIT `miniaudio` package is required to decode non-WAV audio: {p}")
        dec = ma.decode_file(str(p), output_format=ma.SampleFormat.FLOAT32)
        sample_rate = int(dec.sample_rate)
        ch = int(dec.nchannels)
        if _has_real_numpy():
            arr = np.frombuffer(dec.samples, dtype=np.float32).reshape(-1, ch).T.copy()
            audio_cf = np.ascontiguousarray(arr, dtype=np.float32)
        else:
            vals = list(dec.samples)
            n = len(vals) // ch
            audio_cf = [[float(vals[i * ch + c]) for i in range(n)] for c in range(ch)]

    if audio_cf is None or sample_rate <= 0:
        return None

    # Exact [start_time, start_time + max_duration] slicing
    start_idx = max(0, int(round(start_time * sample_rate)))
    end_idx = (start_idx + int(round(max_duration * sample_rate))) if max_duration is not None else None
    if _has_real_numpy() and not isinstance(audio_cf, list):
        sliced = np.ascontiguousarray(audio_cf[:, start_idx:end_idx], dtype=np.float32)
        if sliced.shape[-1] == 0:
            return None
        return sliced, sample_rate
    sliced_list = [ch[start_idx:end_idx] for ch in audio_cf]
    if not sliced_list or not sliced_list[0]:
        return None
    return sliced_list, sample_rate


def decode_audio_file(
    path: str | Path,
    device: Any = None,
    start_time: float = 0.0,
    max_duration: float | None = None,
) -> Any | None:
    """Drop-in replacement for LTX-2 `decode_audio_from_file` returning `Audio(waveform=(1, C, N), sampling_rate=sr)`."""
    res = decode_audio_raw(path, start_time=start_time, max_duration=max_duration)
    if res is None:
        return None
    audio_cf, sample_rate = res
    if _has_real_torch() and _has_real_numpy():
        wf = torch.from_numpy(audio_cf).unsqueeze(0)
        if device is not None:
            wf = wf.to(device=device)
    else:
        wf = audio_cf
    try:
        from ltx_core.types import Audio

        return Audio(waveform=wf, sampling_rate=int(sample_rate))
    except Exception:
        return type("Audio", (), {"waveform": wf, "sampling_rate": int(sample_rate)})()


# ---------------------------------------------------------------------------
# Pure-Python ISO-BMFF `+faststart` MP4 Writer (`ftyp` + `moov` + `mdat`)
# ---------------------------------------------------------------------------


def _box(btype: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), btype) + payload


def _full_box(btype: bytes, version: int, flags: int, payload: bytes) -> bytes:
    header = struct.pack(">B3s", version & 0xFF, struct.pack(">I", flags & 0xFFFFFF)[1:])
    return _box(btype, header + payload)


def _esds_descriptor(tag: int, body: bytes) -> bytes:
    n = len(body)
    return bytes(
        [
            tag,
            0x80 | ((n >> 21) & 0x7F),
            0x80 | ((n >> 14) & 0x7F),
            0x80 | ((n >> 7) & 0x7F),
            n & 0x7F,
        ]
    ) + body


def _build_avcc_box(sps: bytes, pps: bytes) -> bytes:
    if len(sps) < 4:
        raise ValueError("Invalid H.264 SPS (too short)")
    body = bytearray(
        [
            1,          # configurationVersion
            sps[1],     # AVCProfileIndication
            sps[2],     # profile_compatibility
            sps[3],     # AVCLevelIndication
            0xFF,       # reserved(6)=111111 + lengthSizeMinusOne=3 (4-byte NAL lengths)
            0xE1,       # reserved(3)=111 + numOfSequenceParameterSets=1
        ]
    )
    body.extend(struct.pack(">H", len(sps)))
    body.extend(sps)
    body.append(1)  # numOfPictureParameterSets=1
    body.extend(struct.pack(">H", len(pps)))
    body.extend(pps)
    if sps[1] in (100, 110, 122, 144):
        body.extend(bytes([0xFD, 0xF8, 0xF8, 0x00]))
    return _box(b"avcC", bytes(body))


def _build_colr_box(*, full_range: bool = False) -> bytes:
    return _box(b"colr", b"nclx" + struct.pack(">HHHB", 1, 1, 1, 0x80 if full_range else 0x00))


def _build_mp4a_mp3_stsd_entry(
    *,
    channels: int,
    sample_rate: int,
    avg_bitrate: int,
    mpeg_version: int = 3,
) -> bytes:
    """Build `mp4a` AudioSampleEntry with ISO-14496-14 `esds` `objectTypeIndication = 0x6B` (MPEG-1 MP3) or `0x69` (MPEG-2 MP3)."""
    oti = 0x6B if mpeg_version == 3 else 0x69
    dcd_body = (
        bytes([oti, 0x15, 0x00, 0x18, 0x00])
        + struct.pack(">II", max(avg_bitrate, 32000), max(avg_bitrate, 32000))
    )
    dcd = _esds_descriptor(0x04, dcd_body)
    slc = _esds_descriptor(0x06, b"\x02")
    esd = _esds_descriptor(0x03, struct.pack(">HB", 0, 0) + dcd + slc)
    esds = _full_box(b"esds", 0, 0, esd)

    entry = (
        b"\x00" * 6
        + struct.pack(">H", 1)  # data_reference_index
        + b"\x00" * 8
        + struct.pack(">HHHH", channels, 16, 0, 0)
        + struct.pack(">I", (sample_rate & 0xFFFF) << 16)
        + esds
    )
    return _box(b"mp4a", entry)


def _build_pcm_stsd_entry(*, channels: int, sample_rate: int) -> bytes:
    entry = (
        b"\x00" * 6
        + struct.pack(">H", 1)
        + b"\x00" * 8
        + struct.pack(">HHHH", channels, 16, 0, 0)
        + struct.pack(">I", (sample_rate & 0xFFFF) << 16)
    )
    return _box(b"sowt", entry)


def _encode_stts(durations: list[int]) -> bytes:
    runs: list[tuple[int, int]] = []
    for d in durations:
        if runs and runs[-1][1] == d:
            runs[-1] = (runs[-1][0] + 1, d)
        else:
            runs.append((1, d))
    body = bytearray(struct.pack(">I", len(runs)))
    for cnt, delta in runs:
        body.extend(struct.pack(">II", cnt, delta))
    return _full_box(b"stts", 0, 0, bytes(body))


def _encode_stsc(chunk_sample_counts: list[int]) -> bytes:
    entries: list[tuple[int, int]] = []
    prev_spc = -1
    for idx, spc in enumerate(chunk_sample_counts, start=1):
        if spc != prev_spc:
            entries.append((idx, spc))
            prev_spc = spc
    body = bytearray(struct.pack(">I", len(entries)))
    for first_chunk, spc in entries:
        body.extend(struct.pack(">III", first_chunk, spc, 1))
    return _full_box(b"stsc", 0, 0, bytes(body))


def _encode_stsz(sizes: list[int]) -> bytes:
    body = bytearray(struct.pack(">II", 0, len(sizes)))
    for sz in sizes:
        body.extend(struct.pack(">I", sz))
    return _full_box(b"stsz", 0, 0, bytes(body))


def _encode_stco_or_co64(offsets: list[int], *, use_64: bool) -> bytes:
    if use_64:
        body = bytearray(struct.pack(">I", len(offsets)))
        for off in offsets:
            body.extend(struct.pack(">Q", off))
        return _full_box(b"co64", 0, 0, bytes(body))
    body = bytearray(struct.pack(">I", len(offsets)))
    for off in offsets:
        body.extend(struct.pack(">I", off))
    return _full_box(b"stco", 0, 0, bytes(body))


def _encode_stss(sync_indices_1based: list[int]) -> bytes:
    body = bytearray(struct.pack(">I", len(sync_indices_1based)))
    for idx in sync_indices_1based:
        body.extend(struct.pack(">I", idx))
    return _full_box(b"stss", 0, 0, bytes(body))


def _build_mvhd(movie_timescale: int, movie_duration: int, next_track_id: int) -> bytes:
    matrix = struct.pack(">9I", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
    if movie_duration > 0xFFFFFFFF:
        body = (
            struct.pack(">QQIQ", 0, 0, movie_timescale, movie_duration)
            + struct.pack(">IH", 0x00010000, 0x0100)
            + b"\x00" * 10
            + matrix
            + b"\x00" * 24
            + struct.pack(">I", next_track_id)
        )
        return _full_box(b"mvhd", 1, 0, body)
    body = (
        struct.pack(">IIII", 0, 0, movie_timescale, movie_duration)
        + struct.pack(">IH", 0x00010000, 0x0100)
        + b"\x00" * 10
        + matrix
        + b"\x00" * 24
        + struct.pack(">I", next_track_id)
    )
    return _full_box(b"mvhd", 0, 0, body)


def _build_tkhd(track_id: int, duration_movie: int, width: int, height: int, *, is_audio: bool) -> bytes:
    matrix = struct.pack(">9I", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
    volume = 0x0100 if is_audio else 0
    alt_group = 1 if is_audio else 0
    if duration_movie > 0xFFFFFFFF:
        body = (
            struct.pack(">QQIIQ", 0, 0, track_id, 0, duration_movie)
            + b"\x00" * 8
            + struct.pack(">HHHH", 0, alt_group, volume, 0)
            + matrix
            + struct.pack(">II", (width & 0xFFFF) << 16, (height & 0xFFFF) << 16)
        )
        return _full_box(b"tkhd", 1, 3, body)
    body = (
        struct.pack(">IIIII", 0, 0, track_id, 0, duration_movie)
        + b"\x00" * 8
        + struct.pack(">HHHH", 0, alt_group, volume, 0)
        + matrix
        + struct.pack(">II", (width & 0xFFFF) << 16, (height & 0xFFFF) << 16)
    )
    return _full_box(b"tkhd", 0, 3, body)


def _build_mdhd(timescale: int, duration: int) -> bytes:
    lang = 0x55C4  # 'und'
    if duration > 0xFFFFFFFF:
        return _full_box(b"mdhd", 1, 0, struct.pack(">QQIQHH", 0, 0, timescale, duration, lang, 0))
    return _full_box(b"mdhd", 0, 0, struct.pack(">IIIIHH", 0, 0, timescale, duration, lang, 0))


def _build_dinf() -> bytes:
    url = _full_box(b"url ", 0, 1, b"")
    dref = _full_box(b"dref", 0, 0, struct.pack(">I", 1) + url)
    return _box(b"dinf", dref)


def _build_video_trak(
    *,
    track_id: int,
    width: int,
    height: int,
    timescale: int,
    duration_media: int,
    duration_movie: int,
    sps: bytes,
    pps: bytes,
    full_range: bool,
    sample_sizes: list[int],
    sample_durations: list[int],
    sync_samples_1based: list[int],
    chunk_sample_counts: list[int],
    chunk_offsets: list[int],
    use_64: bool,
) -> bytes:
    avcc = _build_avcc_box(sps, pps)
    colr = _build_colr_box(full_range=full_range)
    pasp = _box(b"pasp", struct.pack(">II", 1, 1))
    avc1_body = (
        b"\x00" * 6
        + struct.pack(">H", 1)
        + b"\x00" * 16
        + struct.pack(">HH", width, height)
        + struct.pack(">II", 0x00480000, 0x00480000)
        + struct.pack(">I", 0)
        + struct.pack(">H", 1)
        + b"\x00" * 32
        + struct.pack(">Hh", 0x0018, -1)
        + avcc
        + colr
        + pasp
    )
    stsd = _full_box(b"stsd", 0, 0, struct.pack(">I", 1) + _box(b"avc1", avc1_body))
    stbl_parts = [
        stsd,
        _encode_stts(sample_durations),
        _encode_stss(sync_samples_1based),
        _encode_stsc(chunk_sample_counts),
        _encode_stsz(sample_sizes),
        _encode_stco_or_co64(chunk_offsets, use_64=use_64),
    ]
    minf = _box(
        b"minf",
        _full_box(b"vmhd", 0, 1, b"\x00" * 8) + _build_dinf() + _box(b"stbl", b"".join(stbl_parts)),
    )
    hdlr = _full_box(b"hdlr", 0, 0, struct.pack(">I4sIII", 0, b"vide", 0, 0, 0) + b"VideoHandler\x00")
    mdia = _box(b"mdia", _build_mdhd(timescale, duration_media) + hdlr + minf)
    return _box(b"trak", _build_tkhd(track_id, duration_movie, width, height, is_audio=False) + mdia)


def _build_audio_trak(
    *,
    track_id: int,
    timescale: int,
    duration_media: int,
    duration_movie: int,
    raw_stsd_entry: bytes,
    sample_sizes: list[int],
    sample_durations: list[int],
    chunk_sample_counts: list[int],
    chunk_offsets: list[int],
    use_64: bool,
) -> bytes:
    stsd = _full_box(b"stsd", 0, 0, struct.pack(">I", 1) + raw_stsd_entry)
    stbl_parts = [
        stsd,
        _encode_stts(sample_durations),
        _encode_stsc(chunk_sample_counts),
        _encode_stsz(sample_sizes),
        _encode_stco_or_co64(chunk_offsets, use_64=use_64),
    ]
    minf = _box(
        b"minf",
        _full_box(b"smhd", 0, 0, b"\x00" * 4) + _build_dinf() + _box(b"stbl", b"".join(stbl_parts)),
    )
    hdlr = _full_box(b"hdlr", 0, 0, struct.pack(">I4sIII", 0, b"soun", 0, 0, 0) + b"SoundHandler\x00")
    mdia = _box(b"mdia", _build_mdhd(timescale, duration_media) + hdlr + minf)
    return _box(b"trak", _build_tkhd(track_id, duration_movie, 0, 0, is_audio=True) + mdia)


@dataclass
class _PreparedAudioTrack:
    timescale: int
    raw_stsd_entry: bytes
    samples: list[bytes]
    durations: list[int]


class Mp4Writer:
    """Streaming Cisco OpenH264 H.264 + MIT `dsp` MP3-in-MP4 (`0x6B`) `+faststart` MP4 writer."""

    def __init__(
        self,
        out_path: str | Path,
        width: int,
        height: int,
        fps: float,
        *,
        qp: int = 19,
        bitrate: int | None = None,
        audio_wav_path: str | Path | None = None,
        audio_mp3_bytes: bytes | None = None,
        audio_waveform: Any | None = None,
        audio_sample_rate: int | None = None,
        copy_audio_from: str | Path | None = None,
        audio_kbps: int = 192,
        full_range: bool = False,
        lib_path: str | Path | None = None,
    ) -> None:
        self.out_path = Path(out_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self._qp = int(qp)
        self._bitrate = bitrate
        self._full_range = bool(full_range)
        self._lib_path = lib_path
        self._audio_kbps = int(audio_kbps)

        frac = Fraction(self.fps).limit_denominator(1001)
        self._v_timescale = max(1000, frac.numerator * 1000)
        self._v_delta = max(1, frac.denominator * 1000)

        self._audio_wav_path = Path(audio_wav_path) if audio_wav_path is not None else None
        self._audio_mp3_bytes = audio_mp3_bytes
        self._audio_waveform = audio_waveform
        self._audio_sample_rate = audio_sample_rate
        self._copy_audio_from = Path(copy_audio_from) if copy_audio_from is not None else None

        self._encoder: OpenH264Encoder | None = None
        self._sps: bytes | None = None
        self._pps: bytes | None = None
        self._v_sizes: list[int] = []
        self._v_sync: list[int] = []
        self._frame_count = 0
        self._closed = False

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".vdat-", suffix=".tmp", dir=str(self.out_path.parent))
        self._vdat_path = Path(tmp_name)
        self._vdat_fh = os.fdopen(fd, "wb")

    def _ensure_encoder(self) -> OpenH264Encoder:
        if self._encoder is None:
            self._encoder = OpenH264Encoder(
                self.width,
                self.height,
                self.fps,
                qp=self._qp,
                bitrate=self._bitrate,
                full_range=self._full_range,
                lib_path=self._lib_path,
            )
        return self._encoder

    def set_audio(
        self,
        *,
        audio_wav_path: str | Path | None = None,
        audio_mp3_bytes: bytes | None = None,
        audio_waveform: Any | None = None,
        audio_sample_rate: int | None = None,
        copy_audio_from: str | Path | None = None,
    ) -> None:
        if audio_wav_path is not None:
            self._audio_wav_path = Path(audio_wav_path)
        if audio_mp3_bytes is not None:
            self._audio_mp3_bytes = audio_mp3_bytes
        if audio_waveform is not None:
            self._audio_waveform = audio_waveform
            self._audio_sample_rate = audio_sample_rate
        if copy_audio_from is not None:
            self._copy_audio_from = Path(copy_audio_from)

    def write_h264_sample(
        self,
        nals: Sequence[bytes],
        *,
        is_idr: bool,
        sps: bytes | None = None,
        pps: bytes | None = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("Mp4Writer is already closed")
        if sps:
            self._sps = sps
        if pps:
            self._pps = pps
        sample_buf = bytearray()
        for nal in nals:
            body = _strip_annexb_start_code(nal)
            if not body:
                continue
            nt = body[0] & 0x1F
            if nt == 7:
                self._sps = body
                continue
            if nt == 8:
                self._pps = body
                continue
            sample_buf.extend(struct.pack(">I", len(body)))
            sample_buf.extend(body)
        if not sample_buf:
            return
        self._vdat_fh.write(sample_buf)
        self._v_sizes.append(len(sample_buf))
        self._frame_count += 1
        if is_idr or self._frame_count == 1:
            self._v_sync.append(self._frame_count)

    def write_i420(self, yuv_frame: bytes | bytearray | memoryview) -> None:
        enc = self._ensure_encoder()
        ts_ms = int(round(self._frame_count * 1000.0 / self.fps))
        nals, is_idr = enc.encode_i420(yuv_frame, timestamp_ms=ts_ms)
        self.write_h264_sample(nals, is_idr=is_idr, sps=enc.sps, pps=enc.pps)

    def write_i420_batch(self, yuv_batch: bytes | bytearray | memoryview, num_frames: int) -> None:
        frame_bytes = self.width * self.height * 3 // 2
        mv = memoryview(yuv_batch)
        if len(mv) < frame_bytes * num_frames:
            raise ValueError(f"Expected at least {frame_bytes * num_frames} I420 bytes, got {len(mv)}")
        for i in range(num_frames):
            self.write_i420(mv[i * frame_bytes : (i + 1) * frame_bytes])

    def write_rgb(self, rgb_frame: Any) -> None:
        i420 = rgb24_to_i420(rgb_frame, self.width, self.height, full_range=self._full_range)
        self.write_i420(i420)

    def _prepare_audio(self, video_duration_sec: float) -> _PreparedAudioTrack | None:
        if self._copy_audio_from is not None:
            info = parse_mp4(self._copy_audio_from)
            aud = info.audio
            if aud is None or not aud.samples or not aud.raw_stsd_entry:
                return None
            max_ticks = int(math.ceil(video_duration_sec * aud.timescale)) if video_duration_sec > 0 else None
            kept_samples: list[bytes] = []
            kept_durs: list[int] = []
            acc = 0
            with self._copy_audio_from.open("rb") as fh:
                for smp in aud.samples:
                    if max_ticks is not None and acc >= max_ticks:
                        break
                    fh.seek(smp.offset)
                    kept_samples.append(fh.read(smp.size))
                    kept_durs.append(smp.duration)
                    acc += smp.duration
            if not kept_samples:
                return None
            return _PreparedAudioTrack(
                timescale=aud.timescale,
                raw_stsd_entry=aud.raw_stsd_entry,
                samples=kept_samples,
                durations=kept_durs,
            )

        mp3_raw = self._audio_mp3_bytes
        pcm_cf: Any = None
        pcm_sr = 0

        if mp3_raw is None:
            if self._audio_waveform is not None and self._audio_sample_rate:
                pcm_cf = _waveform_to_channels_first(self._audio_waveform)
                pcm_sr = int(self._audio_sample_rate)
            elif self._audio_wav_path is not None:
                decoded = decode_audio_raw(self._audio_wav_path)
                if decoded is not None:
                    pcm_cf, pcm_sr = decoded

            if pcm_cf is not None and pcm_sr > 0:
                mp3_raw = encode_pcm_to_mp3(pcm_cf, pcm_sr, kbps=self._audio_kbps)

        if mp3_raw is not None:
            frames, sr, spf, ch, avg_br, mpeg_ver = parse_mp3_frames(mp3_raw)
            if video_duration_sec > 0.0:
                max_frames = max(1, int(math.ceil(video_duration_sec * sr / float(spf))))
                frames = frames[:max_frames]
            stsd_entry = _build_mp4a_mp3_stsd_entry(
                channels=ch,
                sample_rate=sr,
                avg_bitrate=avg_br,
                mpeg_version=mpeg_ver,
            )
            return _PreparedAudioTrack(
                timescale=sr,
                raw_stsd_entry=stsd_entry,
                samples=frames,
                durations=[spf] * len(frames),
            )

        # Pure-WAV/PCM fallback when audio-only WAV/waveform is passed without `dsp`
        if pcm_cf is not None and pcm_sr > 0:
            if _has_real_numpy() and not isinstance(pcm_cf, list):
                arr = np.asarray(pcm_cf, dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr[None, :]
                ch = min(2, int(arr.shape[0]))
                arr = arr[:ch]
                if video_duration_sec > 0.0:
                    arr = arr[:, : max(1, int(round(video_duration_sec * pcm_sr)))]
                i16 = np.clip(np.rint(arr.T * 32767.0), -32768.0, 32767.0).astype("<i2")
                n_s = int(i16.shape[0])
                raw_pcm = np.ascontiguousarray(i16).tobytes()
            else:
                ch_lists = pcm_cf[:2]
                ch = len(ch_lists)
                n_s = len(ch_lists[0]) if ch else 0
                if video_duration_sec > 0.0:
                    n_s = min(n_s, max(1, int(round(video_duration_sec * pcm_sr))))
                vals: list[int] = []
                for i in range(n_s):
                    for c in range(ch):
                        vals.append(max(-32768, min(32767, int(round(max(-1.0, min(1.0, float(ch_lists[c][i]))) * 32767.0)))))
                raw_pcm = struct.pack(f"<{len(vals)}h", *vals)
            frame_sz = 1024
            bpf = ch * 2
            chunks: list[bytes] = []
            durs: list[int] = []
            for off in range(0, n_s, frame_sz):
                cnt = min(frame_sz, n_s - off)
                chunks.append(raw_pcm[off * bpf : (off + cnt) * bpf])
                durs.append(cnt)
            return _PreparedAudioTrack(
                timescale=pcm_sr,
                raw_stsd_entry=_build_pcm_stsd_entry(channels=ch, sample_rate=pcm_sr),
                samples=chunks,
                durations=durs,
            )

        return None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._encoder is not None:
                self._encoder.close()
                self._encoder = None
            self._vdat_fh.close()

            if self._frame_count == 0 or not self._sps or not self._pps:
                raise RuntimeError("Mp4Writer finalized with zero video frames or missing H.264 SPS/PPS")

            v_durations = [self._v_delta] * self._frame_count
            v_media_dur = self._v_delta * self._frame_count
            video_dur_sec = v_media_dur / float(self._v_timescale)
            movie_timescale = 1000
            v_movie_dur = max(1, int(round(video_dur_sec * movie_timescale)))

            audio_track = self._prepare_audio(video_dur_sec)
            a_media_dur = sum(audio_track.durations) if audio_track is not None else 0
            a_movie_dur = (
                max(1, int(round((a_media_dur / float(audio_track.timescale)) * movie_timescale)))
                if audio_track is not None and audio_track.timescale > 0
                else 0
            )
            movie_dur = max(v_movie_dur, a_movie_dur)

            # Plan ~1-second interleaved video + audio chunks inside mdat
            v_per_chunk = max(1, int(round(self.fps)))
            v_chunk_counts: list[int] = []
            v_chunk_byte_spans: list[tuple[int, int]] = []  # (offset in vdat, length)
            v_byte_pos = 0
            idx = 0
            while idx < self._frame_count:
                cnt = min(v_per_chunk, self._frame_count - idx)
                c_len = sum(self._v_sizes[idx : idx + cnt])
                v_chunk_counts.append(cnt)
                v_chunk_byte_spans.append((v_byte_pos, c_len))
                v_byte_pos += c_len
                idx += cnt

            a_chunk_counts: list[int] = []
            a_chunk_payloads: list[bytes] = []
            if audio_track is not None:
                n_a = len(audio_track.samples)
                a_per_chunk = max(1, math.ceil(n_a / max(1, len(v_chunk_counts))))
                a_idx = 0
                while a_idx < n_a:
                    cnt = min(a_per_chunk, n_a - a_idx)
                    a_chunk_counts.append(cnt)
                    a_chunk_payloads.append(b"".join(audio_track.samples[a_idx : a_idx + cnt]))
                    a_idx += cnt

            # Compute interleaved mdat relative offsets
            interleave_plan: list[tuple[str, int]] = []  # ("v"|"a", chunk_index)
            v_rel_offsets: list[int] = []
            a_rel_offsets: list[int] = []
            mdat_payload_size = 0
            max_chunks = max(len(v_chunk_counts), len(a_chunk_counts))
            for ci in range(max_chunks):
                if ci < len(v_chunk_counts):
                    v_rel_offsets.append(mdat_payload_size)
                    interleave_plan.append(("v", ci))
                    mdat_payload_size += v_chunk_byte_spans[ci][1]
                if ci < len(a_chunk_counts):
                    a_rel_offsets.append(mdat_payload_size)
                    interleave_plan.append(("a", ci))
                    mdat_payload_size += len(a_chunk_payloads[ci])

            ftyp = _box(b"ftyp", b"isom" + struct.pack(">I", 0x00000200) + b"isomiso2avc1mp41")
            mdat_header_len = 16 if (8 + mdat_payload_size) > 0xFFFFFFFF else 8

            def _build_moov(base_offset: int, *, use_64: bool) -> bytes:
                next_tid = 3 if audio_track is not None else 2
                parts = [
                    _build_mvhd(movie_timescale, movie_dur, next_tid),
                    _build_video_trak(
                        track_id=1,
                        width=self.width,
                        height=self.height,
                        timescale=self._v_timescale,
                        duration_media=v_media_dur,
                        duration_movie=v_movie_dur,
                        sps=self._sps or b"",
                        pps=self._pps or b"",
                        full_range=self._full_range,
                        sample_sizes=self._v_sizes,
                        sample_durations=v_durations,
                        sync_samples_1based=self._v_sync or [1],
                        chunk_sample_counts=v_chunk_counts,
                        chunk_offsets=[base_offset + o for o in v_rel_offsets],
                        use_64=use_64,
                    ),
                ]
                if audio_track is not None:
                    parts.append(
                        _build_audio_trak(
                            track_id=2,
                            timescale=audio_track.timescale,
                            duration_media=a_media_dur,
                            duration_movie=a_movie_dur,
                            raw_stsd_entry=audio_track.raw_stsd_entry,
                            sample_sizes=[len(s) for s in audio_track.samples],
                            sample_durations=audio_track.durations,
                            chunk_sample_counts=a_chunk_counts,
                            chunk_offsets=[base_offset + o for o in a_rel_offsets],
                            use_64=use_64,
                        )
                    )
                return _box(b"moov", b"".join(parts))

            # Two-pass `+faststart` offset resolution (`ftyp` + `moov` + `mdat`)
            use_64 = False
            probe_moov = _build_moov(0, use_64=False)
            mdat_data_offset = len(ftyp) + len(probe_moov) + mdat_header_len
            if mdat_data_offset + mdat_payload_size > 0xFFFFFFFF:
                use_64 = True
                probe_moov = _build_moov(0, use_64=True)
                mdat_data_offset = len(ftyp) + len(probe_moov) + mdat_header_len
            moov = _build_moov(mdat_data_offset, use_64=use_64)
            assert len(moov) == len(probe_moov), "moov size drift during +faststart pass"

            mdat_hdr = (
                struct.pack(">I4sQ", 1, b"mdat", 16 + mdat_payload_size)
                if mdat_header_len == 16
                else struct.pack(">I4s", 8 + mdat_payload_size, b"mdat")
            )

            tmp_out = self.out_path.with_name(self.out_path.name + ".part")
            with tmp_out.open("wb") as out_fh, self._vdat_path.open("rb") as v_fh:
                out_fh.write(ftyp)
                out_fh.write(moov)
                out_fh.write(mdat_hdr)
                for kind, ci in interleave_plan:
                    if kind == "v":
                        v_off, v_len = v_chunk_byte_spans[ci]
                        v_fh.seek(v_off)
                        rem = v_len
                        while rem > 0:
                            blk = v_fh.read(min(1024 * 1024, rem))
                            if not blk:
                                break
                            out_fh.write(blk)
                            rem -= len(blk)
                    else:
                        out_fh.write(a_chunk_payloads[ci])
            os.replace(tmp_out, self.out_path)
        finally:
            try:
                if not self._vdat_fh.closed:
                    self._vdat_fh.close()
            except Exception:
                pass
            self._vdat_path.unlink(missing_ok=True)

    def __enter__(self) -> Mp4Writer:
        return self

    def __exit__(self, exc_type: Any, *_exc: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            self._closed = True
            if self._encoder is not None:
                self._encoder.close()
                self._encoder = None
            try:
                if not self._vdat_fh.closed:
                    self._vdat_fh.close()
            except Exception:
                pass
            self._vdat_path.unlink(missing_ok=True)


def recompress_frame_h264(image_rgb: Any, crf: int = 29, *, lib_path: str | Path | None = None) -> Any:
    """Single-frame Cisco OpenH264 H.264 round-trip for LTX-2 conditioning image preprocessing."""
    if not _has_real_numpy():
        return image_rgb
    arr = np.asarray(image_rgb, dtype=np.uint8)
    h = (int(arr.shape[0]) // 2) * 2
    w = (int(arr.shape[1]) // 2) * 2
    if h < 2 or w < 2:
        return arr
    cropped = np.ascontiguousarray(arr[:h, :w, :3])
    i420 = rgb24_to_i420(cropped, w, h, full_range=False)
    qp = max(1, min(51, int(round(crf))))
    with OpenH264Encoder(w, h, 1.0, qp=qp, gop=1, lib_path=lib_path) as enc:
        nals, _is_idr = enc.encode_i420(i420, timestamp_ms=0)
        sps = enc.sps or b""
        pps = enc.pps or b""
    annexb = b"".join(b"\x00\x00\x00\x01" + n for n in ([sps, pps] + nals) if n)
    with OpenH264Decoder(lib_path=lib_path) as dec:
        frames = dec.feed_annexb(annexb) + dec.flush()
    if not frames:
        return cropped
    dec_i420, dw, dh, _ts = frames[0]
    return i420_to_rgb24(dec_i420, dw, dh, matrix=1, full_range=False)


# ---------------------------------------------------------------------------
# Build-time Zero-PyAV Sanitizer for installed `ltx_pipelines` site-packages
# ---------------------------------------------------------------------------

_LTX_DECODE_OVERRIDE = '''
import sys as _sys
if "/app" not in _sys.path:
    _sys.path.insert(0, "/app")
import mp4 as _mp4

def get_videostream_fps(path: str) -> float:
    if is_exr_dir(path):
        raise ValueError(f"Path '{path}' is an EXR-frame folder and has no embedded FPS; pass fps explicitly.")
    return _mp4.get_videostream_fps(path)

def get_videostream_metadata(path: str, fps: float | None = None) -> VideoPixelShape:
    if is_exr_dir(path):
        if fps is None:
            raise ValueError(f"Path '{path}' is an EXR-frame folder; fps must be provided.")
        exr_files = sorted(Path(path).glob("*.exr"))
        spec = OpenImageIO.ImageBuf(str(exr_files[0])).spec()
        return VideoPixelShape(batch=1, frames=len(exr_files), height=int(spec.height), width=int(spec.width), fps=float(fps))
    return _mp4.get_videostream_metadata(path, fps=fps)

def decode_audio_from_file(path: str, device: torch.device, start_time: float = 0.0, max_duration: float | None = None) -> Audio | None:
    return _mp4.decode_audio_file(path, device=device, start_time=start_time, max_duration=max_duration)

def decode_video_by_frame(path: str, device: DeviceLikeType, starting_frame: int = 0, frame_cap: int | None = None) -> Generator[torch.Tensor]:
    yield from _mp4.decode_video_by_frame(path, device=device, starting_frame=starting_frame, frame_cap=frame_cap)

def decode_video_from_file(path: str, device: DeviceLikeType, start_time: float = 0.0, max_duration: float | None = None) -> Generator[torch.Tensor]:
    for chunk in _mp4.decode_video_frames(path, device=device, start_time=start_time, max_duration=max_duration, chunk_size=1):
        yield chunk

def encode_single_frame(output_file, image_array: np.ndarray, crf: float) -> None:
    arr = _mp4.recompress_frame_h264(image_array, crf=int(round(crf)))
    if hasattr(output_file, "write"):
        np.save(output_file, arr)

def decode_single_frame(video_file) -> np.ndarray:
    if hasattr(video_file, "read"):
        return np.load(video_file)
    for chunk in _mp4.decode_video_frames(str(video_file), device=None, chunk_size=1):
        return chunk[0]
    raise ValueError(f"No video frame decoded from {video_file}")
'''


def _imports_pyav(source: str) -> bool:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "av" or alias.name.startswith("av."):
                    return True
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "av" or node.module.startswith("av."):
                return True
    return False


def _strip_pyav_imports(source: str) -> str:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=False)
    drop_lines: set[int] = set()
    for node in tree.body:
        if isinstance(node, ast.Import) and any(a.name == "av" or a.name.startswith("av.") for a in node.names):
            for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                drop_lines.add(ln)
        elif isinstance(node, ast.ImportFrom) and node.module and (node.module == "av" or node.module.startswith("av.")):
            for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                drop_lines.add(ln)
    kept = [line for idx, line in enumerate(lines, start=1) if idx not in drop_lines]
    return "\n".join(kept) + ("\n" if source.endswith("\n") else "")


def sanitize_ltx_package(pkg_roots: Sequence[Path] | None = None) -> dict[str, int]:
    """Rewrite any PyAV imports inside installed `ltx_pipelines` site-packages to use `mp4.py`."""
    if pkg_roots is None:
        roots = sorted(
            {
                (Path(p).resolve() / "ltx_pipelines")
                for key in ("purelib", "platlib")
                if (p := sysconfig.get_paths().get(key)) and (Path(p).resolve() / "ltx_pipelines").is_dir()
            }
        )
    else:
        roots = [Path(r).resolve() for r in pkg_roots if Path(r).is_dir()]

    patched: dict[str, int] = {}
    for root in roots:
        for py_file in sorted(root.rglob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            if not _imports_pyav(src):
                continue
            cleaned = _strip_pyav_imports(src)
            if py_file.name == "decode.py":
                cleaned = cleaned.rstrip() + "\n" + _LTX_DECODE_OVERRIDE
            py_file.write_text(cleaned, encoding="utf-8")
            py_compile.compile(str(py_file), doraise=True)
            patched[py_file.name] = patched.get(py_file.name, 0) + 1
    return patched
