"""Build-time zero-LGPL/GPL sanitizer for installed MIT hsvc package in voice-train image."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import py_compile

_HSVC_IO_MODULE = '''"""Zero-LGPL audio I/O & resampling adapter backed by MIT dsp, PSF wave/struct, and BSD-3 scipy."""
from __future__ import annotations

import sys
from typing import Any, Optional

if "/app" not in sys.path:
    sys.path.insert(0, "/app")

from audio import read_audio, read_audio_info, resample_audio, write_audio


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
    return read_audio(file, always_2d=always_2d, start=start, frames=frames)


def write(
    file: Any,
    data: Any,
    samplerate: int,
    subtype: Optional[str] = None,
    format: Optional[str] = None,
    **_kwargs: Any,
) -> None:
    write_audio(file, data, sample_rate=int(samplerate), subtype=subtype, format=format)


def resample(x: Any, in_rate: float, out_rate: float, quality: Any = None) -> Any:
    return resample_audio(x, int(round(in_rate)), int(round(out_rate)), axis=0)
'''


def _patch_package_soundfile(pkg_name: str, *, skip_file: Path | None = None) -> int:
    spec = importlib.util.find_spec(pkg_name)
    if spec is None or not spec.submodule_search_locations:
        return 0
    pkg_dir = Path(next(iter(spec.submodule_search_locations)))
    patched = 0
    for py_file in sorted(pkg_dir.rglob("*.py")):
        if skip_file is not None and py_file == skip_file:
            continue
        src = py_file.read_text(encoding="utf-8")
        updated = src
        updated = updated.replace("import soundfile as sf", "from hsvc import _audio_io as sf")
        updated = updated.replace("import soundfile", "from hsvc import _audio_io as soundfile")
        updated = updated.replace("import soxr", "from hsvc import _audio_io as soxr")
        if updated != src:
            py_file.write_text(updated, encoding="utf-8")
            py_compile.compile(str(py_file), doraise=True)
            patched += 1
    return patched


_PRETRAIN_DATASET_STAT_OLD = """        for it in items:
            if it.get("quarantine_reason"):
                continue
            cid = it["id"]
            b = hashlib.md5(cid.encode("utf-8")).hexdigest()[:2]
            fp = os.path.join(feat_dir, b, f"{cid}.npz")
            if not os.path.exists(fp):
                fp = os.path.join(feat_dir, f"{cid}.npz")
            if not os.path.exists(fp) and fallback_feat_dir:
                fp = os.path.join(fallback_feat_dir, b, f"{cid}.npz")
                if not os.path.exists(fp):
                    fp = os.path.join(fallback_feat_dir, f"{cid}.npz")
            if os.path.exists(fp):
                self.items.append((it, fp))"""

_PRETRAIN_DATASET_STAT_NEW = """        for it in items:
            if it.get("quarantine_reason"):
                continue
            cid = it["id"]
            b = hashlib.md5(cid.encode("utf-8")).hexdigest()[:2]
            fp = os.path.join(feat_dir, b, f"{cid}.npz")
            if not fallback_feat_dir:
                self.items.append((it, fp))
                continue
            if not os.path.exists(fp):
                fp = os.path.join(feat_dir, f"{cid}.npz")
            if not os.path.exists(fp):
                fp = os.path.join(fallback_feat_dir, b, f"{cid}.npz")
                if not os.path.exists(fp):
                    fp = os.path.join(fallback_feat_dir, f"{cid}.npz")
            if os.path.exists(fp):
                self.items.append((it, fp))"""

_PRETRAIN_READ_CROP_OLD = """    def _read_crop_audio(
        self, path: str, start_frame: int, num_frames: int, gain_db: float = 0.0
    ) -> np.ndarray:
        info = sf.info(path)
        target_samples = num_frames * self.hop_in
        margin_frames = 5 if self._hp_sos is not None else 0
        read_start_f = max(0, start_frame - margin_frames)
        left_lead_f = start_frame - read_start_f
        read_frames = left_lead_f + num_frames + margin_frames
        read_samples = read_frames * self.hop_in

        if info.samplerate == self.sample_rate:
            wav, _ = sf.read(path, start=read_start_f * self.hop_in, frames=read_samples, dtype="float32")
        else:
            src_hop = info.samplerate / 100.0
            s0 = int(round(read_start_f * src_hop))
            n_src = int(round(read_frames * src_hop)) + 16
            wav, sr = sf.read(path, start=s0, frames=n_src, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = soxr.resample(wav, sr, self.sample_rate, quality="HQ").astype(np.float32)"""

_PRETRAIN_READ_CROP_NEW = """    def _read_crop_audio(
        self, path: str, start_frame: int, num_frames: int, gain_db: float = 0.0
    ) -> np.ndarray:
        target_samples = num_frames * self.hop_in
        margin_frames = 5 if self._hp_sos is not None else 0
        read_start_f = max(0, start_frame - margin_frames)
        left_lead_f = start_frame - read_start_f
        read_frames = left_lead_f + num_frames + margin_frames
        read_samples = read_frames * self.hop_in

        wav, sr = sf.read(path, start=read_start_f * self.hop_in, frames=read_samples, dtype="float32")
        if sr != self.sample_rate:
            src_hop = sr / 100.0
            s0 = int(round(read_start_f * src_hop))
            n_src = int(round(read_frames * src_hop)) + 16
            wav, sr = sf.read(path, start=s0, frames=n_src, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = soxr.resample(wav, sr, self.sample_rate, quality="HQ").astype(np.float32)"""

_PRETRAIN_SPK_F0_OLD = """    spk_f0_lists: Dict[int, List[float]] = {}
    seen_per_spk: Dict[int, int] = {}
    for it, fp in ds.items:
        s = int(it["sid"])
        if seen_per_spk.get(s, 0) >= 12:
            continue
        seen_per_spk[s] = seen_per_spk.get(s, 0) + 1
        with np.load(fp) as npz:
            f0_v = npz["f0_100hz"]
        v = f0_v[f0_v > 50.0]
        if len(v) > 5:
            spk_f0_lists.setdefault(s, []).append(float(np.median(v)))
    spk_med_f0 = torch.full((mcfg.num_speakers,), 180.0, device=device)
    for k, vals in spk_f0_lists.items():
        spk_med_f0[k] = float(np.median(vals))
    valid_sids_t = torch.tensor(sorted(spk_f0_lists.keys()) or [0], dtype=torch.long, device=device)"""

_PRETRAIN_SPK_F0_NEW = """    from concurrent.futures import ThreadPoolExecutor as _F0Pool
    _f0_cache_path = os.path.join(os.path.dirname(os.path.abspath(args.manifest)), "spk_med_f0.json")
    spk_med_map: Dict[int, float] = {}
    if os.path.isfile(_f0_cache_path):
        try:
            with open(_f0_cache_path, "r", encoding="utf-8") as _fh:
                _cached_f0 = json.load(_fh)
            if isinstance(_cached_f0, dict) and int(_cached_f0.get("num_speakers", -1)) == int(mcfg.num_speakers):
                spk_med_map = {int(k): float(v) for k, v in (_cached_f0.get("spk_med_f0") or {}).items()}
                print(f"[HSVC-Pretrain] Loaded cached speaker F0 medians ({len(spk_med_map)} speakers) from {_f0_cache_path}", flush=True)
        except Exception as _exc:
            print(f"[HSVC-Pretrain] Warning reading F0 cache {_f0_cache_path}: {_exc}", flush=True)
    if not spk_med_map:
        _f0_tasks: List[Tuple[int, str]] = []
        seen_per_spk: Dict[int, int] = {}
        for it, fp in ds.items:
            s = int(it["sid"])
            if seen_per_spk.get(s, 0) >= 12:
                continue
            seen_per_spk[s] = seen_per_spk.get(s, 0) + 1
            _f0_tasks.append((s, fp))

        def _read_f0_med(pair: Tuple[int, str]) -> Optional[Tuple[int, float]]:
            sid_i, fp_i = pair
            try:
                with np.load(fp_i) as npz:
                    f0_v = npz["f0_100hz"]
                v = f0_v[f0_v > 50.0]
                if len(v) > 5:
                    return sid_i, float(np.median(v))
            except Exception:
                return None
            return None

        spk_f0_lists: Dict[int, List[float]] = {}
        with _F0Pool(max_workers=32) as _pool:
            for _res in _pool.map(_read_f0_med, _f0_tasks):
                if _res is not None:
                    spk_f0_lists.setdefault(_res[0], []).append(_res[1])
        spk_med_map = {k: float(np.median(vals)) for k, vals in spk_f0_lists.items()}
        try:
            _tmp_f0 = _f0_cache_path + ".tmp"
            with open(_tmp_f0, "w", encoding="utf-8") as _fh:
                json.dump({"num_speakers": int(mcfg.num_speakers), "spk_med_f0": {str(k): round(v, 3) for k, v in sorted(spk_med_map.items())}}, _fh)
            os.replace(_tmp_f0, _f0_cache_path)
            print(f"[HSVC-Pretrain] Cached speaker F0 medians ({len(spk_med_map)} speakers) -> {_f0_cache_path}", flush=True)
        except Exception as _exc:
            print(f"[HSVC-Pretrain] Warning saving F0 cache {_f0_cache_path}: {_exc}", flush=True)
    spk_med_f0 = torch.full((mcfg.num_speakers,), 180.0, device=device)
    for k, val in spk_med_map.items():
        if 0 <= k < mcfg.num_speakers:
            spk_med_f0[k] = val
    valid_sids_t = torch.tensor(sorted(spk_med_map.keys()) or [0], dtype=torch.long, device=device)"""


def patch_hsvc_pretrain_gcs_fuse(pretrain_py: Path) -> bool:
    """Eliminate 872k sequential FUSE stat() calls, redundant sf.info() opens, and single-thread F0 scan in hsvc.vc.pretrain."""
    if not pretrain_py.is_file():
        return False
    src = pretrain_py.read_text(encoding="utf-8")
    updated = src
    for label, old, new in (
        ("dataset_stat", _PRETRAIN_DATASET_STAT_OLD, _PRETRAIN_DATASET_STAT_NEW),
        ("read_crop_single_open", _PRETRAIN_READ_CROP_OLD, _PRETRAIN_READ_CROP_NEW),
        ("parallel_cached_spk_f0", _PRETRAIN_SPK_F0_OLD, _PRETRAIN_SPK_F0_NEW),
    ):
        if old not in updated:
            if new in updated:
                continue
            raise RuntimeError(f"[cleanroom] Expected block '{label}' not found in {pretrain_py}")
        updated = updated.replace(old, new, 1)
    if updated != src:
        pretrain_py.write_text(updated, encoding="utf-8")
        py_compile.compile(str(pretrain_py), doraise=True)
        return True
    return False


def _patch_hsvc() -> int:
    spec = importlib.util.find_spec("hsvc")
    if spec is None or not spec.submodule_search_locations:
        return 0
    pkg_dir = Path(next(iter(spec.submodule_search_locations)))
    adapter_path = pkg_dir / "_audio_io.py"
    adapter_path.write_text(_HSVC_IO_MODULE, encoding="utf-8")
    py_compile.compile(str(adapter_path), doraise=True)
    patched = _patch_package_soundfile("hsvc", skip_file=adapter_path)
    patched += _patch_package_soundfile("inworld.voice_isolation")
    if patch_hsvc_pretrain_gcs_fuse(pkg_dir / "vc" / "pretrain.py"):
        patched += 1
    return patched


def main() -> None:
    patched = _patch_hsvc()
    for banned in ("soundfile", "soxr"):
        if importlib.util.find_spec(banned) is not None:
            raise SystemExit(f"LGPL package '{banned}' is still installed")
    print(f"[cleanroom] Patched hsvc cleanly ({patched} files)", flush=True)


if __name__ == "__main__":
    main()
