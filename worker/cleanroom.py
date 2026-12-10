"""Build-time zero-LGPL/GPL sanitizer across installed site-packages."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import py_compile
import sysconfig

_CLEANROOM_IO_MODULE = '''"""Zero-LGPL audio I/O & resampling adapter backed by MIT dsp, PSF wave/struct, and BSD-3 scipy."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

if "/app/ACE-Step-1.5" not in sys.path:
    sys.path.insert(0, "/app/ACE-Step-1.5")

from acestep.audio_utils import (
    read_audio_array,
    read_audio_info,
    resample_audio,
    write_audio_array,
)


def info(path: Any) -> Any:
    return read_audio_info(path)


def read(
    file: Any,
    frames: int = -1,
    start: int = 0,
    dtype: str = "float32",
    always_2d: bool = False,
    **_kwargs: Any,
) -> tuple[Any, int]:
    return read_audio_array(file, always_2d=always_2d, start=start, frames=frames)


def write(
    file: Any,
    data: Any,
    samplerate: int,
    subtype: Optional[str] = None,
    format: Optional[str] = None,
    **_kwargs: Any,
) -> None:
    fmt = (format or Path(str(file)).suffix.lstrip(".") or "wav").strip().lower()
    sub = (subtype or "").strip().upper()
    if fmt == "flac":
        target_fmt = "flac"
    elif sub == "FLOAT":
        target_fmt = "wav32"
    elif sub == "PCM_24":
        target_fmt = "wav24"
    else:
        target_fmt = "wav"
    write_audio_array(file, data, sample_rate=int(samplerate), audio_format=target_fmt, preserve_mono=True)


def resample(x: Any, in_rate: float, out_rate: float, quality: Any = None) -> Any:
    return resample_audio(x, int(round(in_rate)), int(round(out_rate)), axis=0)


class SoundFileError(RuntimeError):
    pass


LibsndfileError = SoundFileError


class ResampleStream:
    def __init__(self, in_rate: float, out_rate: float, num_channels: int = 1, dtype: str = "float32") -> None:
        self._in_rate = int(round(in_rate))
        self._out_rate = int(round(out_rate))
        self._num_channels = int(num_channels)

    def resample_chunk(self, x: Any, last: bool = False) -> Any:
        if x is None or len(x) == 0:
            return x
        return resample_audio(x, self._in_rate, self._out_rate, axis=0)
'''


def _rewrite_import_line(line: str) -> str:
    stripped = line.lstrip()
    indent = line[: len(line) - len(stripped)]
    # Preserve inline comments by splitting only on code portion
    code, sep, comment = stripped.partition("#")
    code_s = code.rstrip()
    suffix = f"  {sep}{comment}" if sep else ""

    if code_s == "import soundfile":
        return f"{indent}import _rawchunks_audio_io as soundfile{suffix}"
    if code_s.startswith("import soundfile as "):
        alias = code_s[len("import soundfile as ") :].strip()
        return f"{indent}import _rawchunks_audio_io as {alias}{suffix}"
    if code_s.startswith("from soundfile import "):
        names = code_s[len("from soundfile import ") :].strip()
        return f"{indent}from _rawchunks_audio_io import {names}{suffix}"
    if code_s == "import soxr":
        return f"{indent}import _rawchunks_audio_io as soxr{suffix}"
    if code_s.startswith("import soxr as "):
        alias = code_s[len("import soxr as ") :].strip()
        return f"{indent}import _rawchunks_audio_io as {alias}{suffix}"
    if code_s.startswith("from soxr import "):
        names = code_s[len("from soxr import ") :].strip()
        return f"{indent}from _rawchunks_audio_io import {names}{suffix}"
    return line


def _patch_site_packages(site_dir: Path) -> dict[str, int]:
    adapter_path = site_dir / "_rawchunks_audio_io.py"
    adapter_path.write_text(_CLEANROOM_IO_MODULE, encoding="utf-8")
    py_compile.compile(str(adapter_path), doraise=True)

    counts: dict[str, int] = {}
    for py_file in sorted(site_dir.rglob("*.py")):
        if py_file == adapter_path:
            continue
        try:
            src = py_file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if "soundfile" not in src and "soxr" not in src and "check_ffmpeg_installed" not in src:
            continue

        lines = src.splitlines(keepends=False)
        changed = False
        new_lines: list[str] = []
        rel_parts = py_file.relative_to(site_dir).parts
        top_pkg = rel_parts[0] if rel_parts else "root"

        for line in lines:
            updated = _rewrite_import_line(line)
            if (
                top_pkg == "audio_separator"
                and py_file.name == "separator.py"
                and updated == "        self.check_ffmpeg_installed()"
            ):
                updated = "        pass  # Zero-GPL: audio I/O handled by MIT dsp"
            if updated != line:
                changed = True
            new_lines.append(updated)

        if changed:
            ending = "\n" if src.endswith("\n") else ""
            py_file.write_text("\n".join(new_lines) + ending, encoding="utf-8")
            py_compile.compile(str(py_file), doraise=True)
            counts[top_pkg] = counts.get(top_pkg, 0) + 1
    return counts


def main() -> None:
    site_dirs = sorted(
        {
            Path(p).resolve()
            for key in ("purelib", "platlib")
            if (p := sysconfig.get_paths().get(key)) and Path(p).is_dir()
        }
    )
    total_counts: dict[str, int] = {}
    for site_dir in site_dirs:
        for pkg, n in _patch_site_packages(site_dir).items():
            total_counts[pkg] = total_counts.get(pkg, 0) + n
    for banned in ("soundfile", "soxr"):
        if importlib.util.find_spec(banned) is not None:
            raise SystemExit(f"LGPL package '{banned}' is still installed")
    print(f"[cleanroom] Patched site-packages cleanly: {total_counts}", flush=True)


if __name__ == "__main__":
    main()
