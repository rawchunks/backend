"""Build-time model downloader and ONNX exporter for the verification service.

Downloads and exports ONLY commercial-safe MIT / Apache-2.0 / CC-BY-4.0 / Clean-Room models:
  1. Silero VAD v6.3 ONNX (MIT)
  2. Speaker encoder:
     - PalabraAI/redimnet2 pure VoxCeleb2 b6-vox2-lm -> ONNX (MIT + CC-BY-4.0; NEVER VoxBlink2), OR
     - Clean-room redimnet2_clean.onnx + tidyvoice_nap_192.npy verified against sha256.json (`--variant clean`)
  3. lab260/Spectra-AASIST3 spectra-aasist3.onnx (Apache-2.0)
  4. Meta audioseal 0.2.1 detector_base.pth (MIT)
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import importlib.resources
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ENCODER_DIM = 192
SPECTRA_WINDOW_SAMPLES = 64600
AUDIOSEAL_BITS = 16

REDIMNET2_REPO_URL = "https://github.com/PalabraAI/redimnet2.git"
REDIMNET2_COMMIT = "c5bbe0b76e37df698c403f8844e41304ceab6307"
ALLOWED_REDIMNET2_VARIANTS: dict[str, dict[str, Any]] = {
    "b6-vox2-lm": {
        "encoder": "redimnet2-b6-vox2-lm",
        "url": "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b6-vox2-lm.pt",
        "sha256": "bc45f032099f3c9f0fb6ad756bca23daeeba456d00c515056e388824ef36f41b",
        "license": "MIT (code/weights) + CC-BY-4.0 (VoxCeleb2)",
        "dim": ENCODER_DIM,
    },
    "b3-vox2-lm": {
        "encoder": "redimnet2-b3-vox2-lm",
        "url": "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b3-vox2-lm.pt",
        "sha256": "02d14efdc184573873b5c3f62bea847fcdb6919fbba19a8da7af7c1ba36b76a2",
        "license": "MIT (code/weights) + CC-BY-4.0 (VoxCeleb2)",
        "dim": ENCODER_DIM,
    },
}

SPECTRA_COMMIT = "e72161fde31222932934743ae2e6abc111e6c648"
SPECTRA_ONNX_URL = (
    f"https://huggingface.co/lab260/Spectra-AASIST3/resolve/{SPECTRA_COMMIT}/spectra-aasist3.onnx"
)
SPECTRA_ONNX_SHA256 = "5f05c29a01ad80c702b32654db87c2aa6e467c11c67b6d47f2fac873f846cae9"
SPECTRA_LICENSE = "Apache-2.0"

AUDIOSEAL_COMMIT = "3c19eba53390776cf2cc9ed5f6c9ac67ce72ecba"
AUDIOSEAL_DETECTOR_URL = (
    f"https://huggingface.co/facebook/audioseal/resolve/{AUDIOSEAL_COMMIT}/detector_base.pth"
)
AUDIOSEAL_DETECTOR_SHA256 = "8a78e8a83584113523e161fc599fcab10fd0e94c04d2eb9d2fa1e9ec91ab69d9"
AUDIOSEAL_LICENSE = "MIT"

SILERO_VAD_PACKAGE = "silero_vad.data"
SILERO_VAD_RESOURCE = "silero_vad.onnx"
SILERO_VAD_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
SILERO_VAD_LICENSE = "MIT"

CLEAN_VARIANT = "clean"
CLEAN_ENCODER_NAME = "redimnet2-clean"
CLEAN_ENCODER_FILE = "redimnet2_clean.onnx"
CLEAN_NAP_FILE = "tidyvoice_nap_192.npy"
CLEAN_LICENSE = "RawChunks-CleanRoom-Commercial"
ALLOWED_EXPORT_VARIANTS: tuple[str, ...] = tuple(sorted([*ALLOWED_REDIMNET2_VARIANTS, CLEAN_VARIANT]))
PINNED_MODEL_SHA256: dict[str, str] = {
    "vad": SILERO_VAD_SHA256,
    "spoof": SPECTRA_ONNX_SHA256,
    "watermark": AUDIOSEAL_DETECTOR_SHA256,
}

# Tokens belonging to non-commercial / unlicensed datasets or models strictly banned from export.
FORBIDDEN_URL_TOKENS = (
    "vb2",
    "voxblink",
    "cnc2",
    "redimnet2-plus",
    "redimnet2-b6-multi",
    "wedefense",
    "jyp2024",
    "lab260/aasist3",
)
FORBIDDEN_CLEAN_AUDIT_TOKENS = (
    *FORBIDDEN_URL_TOKENS,
    "voxceleb",
    "tidyvoicex",
)


def assert_commercial_safe_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Model URL must use HTTPS: {url}")
    lowered = url.lower()
    if parsed.netloc.lower() == "huggingface.co" and (
        "/resolve/main/" in lowered or "/resolve/master/" in lowered
    ):
        raise ValueError(f"HuggingFace model URL must pin an immutable commit SHA: {url}")
    for token in FORBIDDEN_URL_TOKENS:
        if token in lowered:
            raise ValueError(f"Non-commercial or disallowed artifact blocked ({token}): {url}")


def _validate_sha256_hex(expected_sha256: str) -> str:
    want = str(expected_sha256).strip().lower()
    if len(want) != 64 or any(ch not in "0123456789abcdef" for ch in want):
        raise ValueError(f"expected_sha256 must be a 64-character hex digest, got: {expected_sha256!r}")
    return want


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_file(
    url: str,
    dest: Path,
    *,
    expected_sha256: str,
    use_hf_token: bool = False,
) -> Path:
    assert_commercial_safe_url(url)
    want_sha256 = _validate_sha256_hex(expected_sha256)
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "rawchunks-verify-export/1.0"}
    if use_hf_token:
        hf_token = (os.getenv("HF_TOKEN") or "").strip()
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"

    request = urllib.request.Request(url, headers=headers)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        digest = hashlib.sha256()
        total_bytes = 0
        with urllib.request.urlopen(request, timeout=300) as response, tmp_path.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                out.write(chunk)
                total_bytes += len(chunk)
        if total_bytes == 0:
            raise RuntimeError(f"Downloaded empty artifact from {url}")
        actual_sha256 = digest.hexdigest()
        if not hmac.compare_digest(actual_sha256, want_sha256):
            raise ValueError(
                f"SHA-256 mismatch for {url}: expected {want_sha256}, got {actual_sha256}"
            )
        tmp_path.replace(dest)
        return dest
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _ort_session(path: Path, threads: int = 2):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def export_silero_vad(models_dir: Path) -> dict[str, Any]:
    import numpy as np

    dest = models_dir / "silero_vad.onnx"
    resource = importlib.resources.files(SILERO_VAD_PACKAGE).joinpath(SILERO_VAD_RESOURCE)
    with importlib.resources.as_file(resource) as src_path:
        shutil.copyfile(src_path, dest)
    actual_sha256 = sha256_file(dest)
    want_sha256 = _validate_sha256_hex(SILERO_VAD_SHA256)
    if not hmac.compare_digest(actual_sha256, want_sha256):
        dest.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {SILERO_VAD_PACKAGE}/{SILERO_VAD_RESOURCE}: "
            f"expected {want_sha256}, got {actual_sha256}"
        )

    session = _ort_session(dest, threads=1)
    dummy_in = np.zeros((1, 576), dtype=np.float32)
    dummy_state = np.zeros((2, 1, 128), dtype=np.float32)
    dummy_sr = np.array(16000, dtype=np.int64)
    out, next_state = session.run(None, {"input": dummy_in, "state": dummy_state, "sr": dummy_sr})
    if not np.all(np.isfinite(out)) or tuple(next_state.shape) != (2, 1, 128):
        raise RuntimeError(f"Silero VAD ONNX validation failed: out={out.shape}, state={next_state.shape}")

    return {
        "file": dest.name,
        "source": f"{SILERO_VAD_PACKAGE}/{SILERO_VAD_RESOURCE}",
        "license": SILERO_VAD_LICENSE,
        "bytes": dest.stat().st_size,
        "sha256": actual_sha256,
    }


def export_redimnet2(
    models_dir: Path,
    *,
    variant: str = "b6-vox2-lm",
    repo_dir: Path | None = None,
) -> dict[str, Any]:
    import numpy as np
    import torch

    if variant not in ALLOWED_REDIMNET2_VARIANTS:
        allowed = ", ".join(sorted(ALLOWED_REDIMNET2_VARIANTS))
        raise ValueError(f"Unsupported ReDimNet2 variant '{variant}'. Allowed pure-vox2 variants: {allowed}")

    spec = ALLOWED_REDIMNET2_VARIANTS[variant]
    url = str(spec["url"])
    assert_commercial_safe_url(url)
    dest = models_dir / "redimnet2.onnx"

    with tempfile.TemporaryDirectory(prefix="redimnet2-export-") as tmp_root:
        root_path = Path(tmp_root)
        pt_path = download_file(
            url,
            root_path / f"{variant}.pt",
            expected_sha256=str(spec["sha256"]),
        )

        if repo_dir is None:
            cloned = root_path / "redimnet2_repo"
            subprocess.run(["git", "init", str(cloned)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            subprocess.run(
                ["git", "-C", str(cloned), "remote", "add", "origin", REDIMNET2_REPO_URL],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            subprocess.run(
                ["git", "-C", str(cloned), "fetch", "--depth", "1", "origin", REDIMNET2_COMMIT],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            subprocess.run(
                ["git", "-C", str(cloned), "checkout", "--detach", "FETCH_HEAD"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            code_dir = cloned
        else:
            code_dir = repo_dir

        code_dir_str = str(code_dir)
        inserted = code_dir_str not in sys.path
        if inserted:
            sys.path.insert(0, code_dir_str)
        try:
            from redimnet2.redimnet2 import ReDimNet2Wrap

            allowed_globals: list[Any] = []
            try:
                from omegaconf import DictConfig, ListConfig
                from omegaconf.base import ContainerMetadata, Metadata
                from omegaconf.nodes import AnyNode

                allowed_globals.extend([DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode])
            except Exception:
                pass
            safe_ctx = (
                torch.serialization.safe_globals(allowed_globals)
                if (
                    allowed_globals
                    and hasattr(torch, "serialization")
                    and hasattr(torch.serialization, "safe_globals")
                )
                else contextlib.nullcontext()
            )
            with safe_ctx:
                checkpoint = torch.load(pt_path, map_location="cpu", weights_only=True)
            model_config = checkpoint["model_config"]
            embed_dim = int(model_config.get("embed_dim", ENCODER_DIM))
            if embed_dim != ENCODER_DIM:
                raise RuntimeError(f"Expected embed_dim={ENCODER_DIM}, got {embed_dim}")

            model = ReDimNet2Wrap(**model_config)
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.eval()

            dummy = torch.randn(1, 32000, dtype=torch.float32)
            with torch.no_grad():
                torch.onnx.export(
                    model,
                    (dummy,),
                    str(dest),
                    opset_version=17,
                    input_names=["waveform"],
                    output_names=["embedding"],
                    dynamic_axes={
                        "waveform": {0: "batch", 1: "samples"},
                        "embedding": {0: "batch"},
                    },
                    do_constant_folding=True,
                    dynamo=False,
                )

            session = _ort_session(dest, threads=2)
            input_name = session.get_inputs()[0].name
            rng = np.random.default_rng(42)
            for batch_size, samples in ((2, 32000), (1, 64000)):
                test_wave = rng.standard_normal((batch_size, samples)).astype(np.float32) * 0.1
                with torch.no_grad():
                    pt_out = model(torch.from_numpy(test_wave)).cpu().numpy().astype(np.float32)
                ort_out = np.asarray(session.run(None, {input_name: test_wave})[0], dtype=np.float32)
                if ort_out.shape != (batch_size, ENCODER_DIM) or not np.all(np.isfinite(ort_out)):
                    raise RuntimeError(f"Invalid ReDimNet2 ONNX output shape: {ort_out.shape}")
                pt_norm = pt_out / np.maximum(np.linalg.norm(pt_out, axis=-1, keepdims=True), 1e-12)
                ort_norm = ort_out / np.maximum(np.linalg.norm(ort_out, axis=-1, keepdims=True), 1e-12)
                min_cos = float(np.min(np.sum(pt_norm * ort_norm, axis=-1)))
                if min_cos < 0.9999:
                    raise RuntimeError(f"ReDimNet2 ONNX parity drift detected: min cosine={min_cos:.6f}")
        finally:
            if inserted and code_dir_str in sys.path:
                sys.path.remove(code_dir_str)

    return {
        "file": dest.name,
        "encoder": spec["encoder"],
        "variant": variant,
        "commercial_clean": False,
        "dim": ENCODER_DIM,
        "source": url,
        "license": spec["license"],
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
    }


def _extract_sha256_entry(sha_doc: dict[str, Any], filename: str) -> tuple[str, int | None]:
    files_map = sha_doc.get("files")
    if isinstance(files_map, dict) and filename in files_map:
        entry = files_map[filename]
    else:
        entry = sha_doc.get(filename)

    if isinstance(entry, dict):
        raw_sha = entry.get("sha256")
        if not isinstance(raw_sha, str):
            raise ValueError(f"sha256.json missing valid sha256 string for {filename}")
        want_sha = _validate_sha256_hex(raw_sha)
        expected_bytes: int | None = None
        if "bytes" in entry and entry["bytes"] is not None:
            raw_bytes = entry["bytes"]
            if isinstance(raw_bytes, bool) or not isinstance(raw_bytes, int) or raw_bytes <= 0:
                raise ValueError(f"sha256.json has invalid byte count for {filename}: {raw_bytes!r}")
            expected_bytes = raw_bytes
        return want_sha, expected_bytes

    if isinstance(entry, str):
        return _validate_sha256_hex(entry), None

    raise ValueError(f"sha256.json missing digest entry for {filename}")


def _assert_clean_audit_tag(audit_tag: str) -> None:
    lowered = audit_tag.strip().lower()
    if not lowered:
        return
    for seg in (part.strip() for part in lowered.split("+") if part.strip()):
        subject = seg.split("-zero-", 1)[0]
        for token in FORBIDDEN_CLEAN_AUDIT_TOKENS:
            if token in subject:
                raise ValueError(f"Clean speaker audit tag contains disallowed token '{token}': {audit_tag}")


def _stage_verified_clean_file(
    src: Path,
    dest: Path,
    *,
    expected_sha256: str,
    expected_bytes: int | None = None,
) -> tuple[str, int]:
    want_sha = _validate_sha256_hex(expected_sha256)
    if not src.is_file():
        raise FileNotFoundError(f"Missing clean speaker artifact: {src}")
    src_size = src.stat().st_size
    if src_size <= 0:
        raise ValueError(f"Empty clean speaker artifact: {src.name}")
    if expected_bytes is not None and src_size != expected_bytes:
        raise ValueError(
            f"Byte size mismatch for {src.name}: expected {expected_bytes}, got {src_size}"
        )
    src_sha = sha256_file(src)
    if not hmac.compare_digest(src_sha, want_sha):
        raise ValueError(
            f"SHA-256 mismatch for {src.name}: expected {want_sha}, got {src_sha}"
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        shutil.copyfile(src, tmp_path)
        actual_sha = sha256_file(tmp_path)
        if not hmac.compare_digest(actual_sha, want_sha):
            raise ValueError(
                f"SHA-256 mismatch after staging {dest.name}: expected {want_sha}, got {actual_sha}"
            )
        tmp_path.replace(dest)
        return actual_sha, dest.stat().st_size
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def export_clean_speaker(
    models_dir: Path,
    clean_speaker_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stage and fail-closed SHA-256 verify clean-room redimnet2_clean.onnx + tidyvoice_nap_192.npy."""
    import numpy as np

    if not clean_speaker_dir.is_dir():
        raise FileNotFoundError(f"Clean speaker directory does not exist: {clean_speaker_dir}")

    sha_path = clean_speaker_dir / "sha256.json"
    if not sha_path.is_file():
        raise FileNotFoundError(f"Missing clean speaker digest manifest: {sha_path}")

    try:
        sha_doc = json.loads(sha_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed clean speaker sha256.json: {exc}") from exc
    if not isinstance(sha_doc, dict):
        raise ValueError("Clean speaker sha256.json must be a JSON object")
    if sha_doc.get("commercial_clean") is not True:
        raise ValueError("Clean speaker sha256.json must declare commercial_clean: true")

    training_data_audit = str(sha_doc.get("training_data_audit") or "").strip()
    _assert_clean_audit_tag(training_data_audit)

    onnx_expected_sha, onnx_expected_bytes = _extract_sha256_entry(sha_doc, CLEAN_ENCODER_FILE)
    nap_expected_sha, nap_expected_bytes = _extract_sha256_entry(sha_doc, CLEAN_NAP_FILE)

    onnx_src = clean_speaker_dir / CLEAN_ENCODER_FILE
    nap_src = clean_speaker_dir / CLEAN_NAP_FILE
    onnx_dest = models_dir / CLEAN_ENCODER_FILE
    nap_dest = models_dir / CLEAN_NAP_FILE

    onnx_sha, onnx_bytes = _stage_verified_clean_file(
        onnx_src,
        onnx_dest,
        expected_sha256=onnx_expected_sha,
        expected_bytes=onnx_expected_bytes,
    )
    try:
        nap_sha, nap_bytes = _stage_verified_clean_file(
            nap_src,
            nap_dest,
            expected_sha256=nap_expected_sha,
            expected_bytes=nap_expected_bytes,
        )

        nap_matrix = np.load(str(nap_dest), allow_pickle=False)
        if (
            not isinstance(nap_matrix, np.ndarray)
            or nap_matrix.dtype != np.float32
            or nap_matrix.shape != (ENCODER_DIM, ENCODER_DIM)
            or not np.all(np.isfinite(nap_matrix))
        ):
            raise ValueError(
                f"Invalid clean NAP matrix {nap_dest.name}: expected finite float32 ({ENCODER_DIM}, {ENCODER_DIM}), "
                f"got dtype={getattr(nap_matrix, 'dtype', None)} shape={getattr(nap_matrix, 'shape', None)}"
            )

        session = _ort_session(onnx_dest, threads=2)
        input_meta = session.get_inputs()[0]
        input_name = input_meta.name
        input_shape = getattr(input_meta, "shape", None)
        if input_shape is not None and len(input_shape) != 2:
            raise ValueError(
                f"Clean speaker ONNX '{onnx_dest.name}' input '{input_name}' must accept 2D raw 16 kHz PCM "
                f"[batch, samples], got rank {len(input_shape)} ({input_shape})"
            )

        rng = np.random.default_rng(42)
        for batch_size, samples in ((1, 32000), (2, 32000)):
            test_wave = rng.standard_normal((batch_size, samples)).astype(np.float32) * 0.1
            ort_out = np.asarray(session.run(None, {input_name: test_wave})[0], dtype=np.float32)
            if ort_out.shape != (batch_size, ENCODER_DIM) or not np.all(np.isfinite(ort_out)):
                raise RuntimeError(
                    f"Invalid clean speaker ONNX output shape: expected {(batch_size, ENCODER_DIM)}, got {ort_out.shape}"
                )
            norms = np.linalg.norm(ort_out, axis=-1)
            if not np.all(norms > 1e-6):
                raise RuntimeError("Clean speaker ONNX returned near-zero embedding norm")
            projected = ort_out @ nap_matrix.T
            if not np.all(np.isfinite(projected)) or not np.all(np.linalg.norm(projected, axis=-1) > 1e-6):
                raise RuntimeError("Clean NAP projection collapsed speaker embedding")
    except Exception:
        onnx_dest.unlink(missing_ok=True)
        nap_dest.unlink(missing_ok=True)
        raise

    manifest_entry = sha_doc.get("weights_manifest_entry")
    entry_map = manifest_entry if isinstance(manifest_entry, dict) else {}
    source_ref = str(entry_map.get("gcs_prefix") or f"cleanroom:{CLEAN_ENCODER_NAME}")
    model_license = str(entry_map.get("weight_license") or CLEAN_LICENSE)

    encoder_info: dict[str, Any] = {
        "file": onnx_dest.name,
        "encoder": CLEAN_ENCODER_NAME,
        "variant": CLEAN_VARIANT,
        "commercial_clean": True,
        "dim": ENCODER_DIM,
        "source": source_ref,
        "license": model_license,
        "bytes": onnx_bytes,
        "sha256": onnx_sha,
    }
    if training_data_audit:
        encoder_info["training_data_audit"] = training_data_audit

    nap_info: dict[str, Any] = {
        "file": nap_dest.name,
        "dim": ENCODER_DIM,
        "commercial_clean": True,
        "source": source_ref,
        "license": model_license,
        "bytes": nap_bytes,
        "sha256": nap_sha,
    }
    return encoder_info, nap_info


def export_spectra_aasist3(models_dir: Path) -> dict[str, Any]:
    import numpy as np

    dest = models_dir / "spectra-aasist3.onnx"
    download_file(
        SPECTRA_ONNX_URL,
        dest,
        expected_sha256=SPECTRA_ONNX_SHA256,
        use_hf_token=True,
    )

    session = _ort_session(dest, threads=2)
    input_name = session.get_inputs()[0].name
    dummy = np.zeros((1, SPECTRA_WINDOW_SAMPLES), dtype=np.float32)
    logits = np.asarray(session.run(None, {input_name: dummy})[0], dtype=np.float32)
    if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != 2 or not np.all(np.isfinite(logits)):
        raise RuntimeError(f"Unexpected Spectra-AASIST3 ONNX output shape: {logits.shape}")

    return {
        "file": dest.name,
        "source": SPECTRA_ONNX_URL,
        "license": SPECTRA_LICENSE,
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
    }


def load_audioseal_detector_offline(detector_path: Path):
    """Load AudioSeal 0.2.1 16-bit detector strictly from a baked local file (zero network)."""
    from audioseal.builder import AudioSealDetectorConfig, create_detector
    from audioseal.loader import (
        AudioSeal,
        _safe_load_checkpoint,
        convert_state_dict_for_scriptable_model,
        load_local_model_config,
        load_state_dict,
    )
    from omegaconf import OmegaConf

    card = load_local_model_config("audioseal_detector_16bits")
    if card is None:
        raise RuntimeError("audioseal_detector_16bits model card not found in installed audioseal package")
    config_dict = OmegaConf.to_container(card)
    if not isinstance(config_dict, dict):
        raise RuntimeError("Invalid audioseal_detector_16bits configuration")
    config_dict.pop("checkpoint", None)

    ckpt = _safe_load_checkpoint(detector_path, device="cpu")
    if isinstance(ckpt, dict) and "xp.cfg" in ckpt:
        config_dict = {**ckpt["xp.cfg"], **config_dict}

    model_config = AudioSeal.parse_config(
        config_dict,
        config_type=AudioSealDetectorConfig,
        nbits=AUDIOSEAL_BITS,
    )
    model = create_detector(model_config, device="cpu")
    if isinstance(ckpt, dict) and "best_state" in ckpt:
        state = ckpt["best_state"]["model"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    else:
        state = ckpt

    state = convert_state_dict_for_scriptable_model(state)
    load_state_dict(model, state_dict=state)
    model.eval()
    return model


def export_audioseal_detector(models_dir: Path) -> dict[str, Any]:
    import torch

    dest = models_dir / "audioseal_detector.pth"
    download_file(
        AUDIOSEAL_DETECTOR_URL,
        dest,
        expected_sha256=AUDIOSEAL_DETECTOR_SHA256,
        use_hf_token=True,
    )

    detector = load_audioseal_detector_offline(dest)
    with torch.inference_mode():
        dummy = torch.zeros((1, 1, 16000), dtype=torch.float32)
        prob, msg = detector.detect_watermark(dummy, sample_rate=16000)
        if not torch.isfinite(prob).all() or msg.reshape(-1).numel() != AUDIOSEAL_BITS:
            raise RuntimeError(f"AudioSeal detector validation failed: prob={prob}, msg={msg.shape}")

    return {
        "file": dest.name,
        "source": AUDIOSEAL_DETECTOR_URL,
        "license": AUDIOSEAL_LICENSE,
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
    }


def verify_models_manifest(models_dir: Path) -> dict[str, Any]:
    """Fail-closed SHA-256 verification of every artifact declared in manifest.json."""
    manifest_path = models_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing verification models manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed manifest.json: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("manifest.json must be a JSON object")

    models_map = manifest.get("models")
    if not isinstance(models_map, dict) or not models_map:
        raise ValueError("manifest.json missing non-empty models map")

    variant = manifest.get("variant")
    if variant == CLEAN_VARIANT:
        expected_keys = {"vad", "encoder", "spoof", "watermark", "nap"}
    else:
        expected_keys = {"vad", "encoder", "spoof", "watermark"}

    if set(models_map.keys()) != expected_keys:
        raise ValueError(
            f"Unexpected manifest.json model keys for variant={variant!r}: "
            f"expected {sorted(expected_keys)}, got {sorted(models_map.keys())}"
        )

    for key, entry in models_map.items():
        if not isinstance(entry, dict):
            raise ValueError(f"manifest.json entry '{key}' must be an object")
        fname = entry.get("file")
        if not isinstance(fname, str) or not fname or Path(fname).name != fname or fname in (".", ".."):
            raise ValueError(f"manifest.json entry '{key}' has invalid filename: {fname!r}")
        expected_sha = _validate_sha256_hex(str(entry.get("sha256") or ""))
        artifact_path = models_dir / fname
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Missing manifest artifact '{key}': {artifact_path}")
        actual_sha = sha256_file(artifact_path)
        if not hmac.compare_digest(actual_sha, expected_sha):
            raise ValueError(
                f"SHA-256 mismatch for manifest entry '{key}' ({fname}): "
                f"expected {expected_sha}, got {actual_sha}"
            )
        pinned = PINNED_MODEL_SHA256.get(key)
        if pinned is not None and not hmac.compare_digest(expected_sha, pinned):
            raise ValueError(
                f"Pinned SHA-256 mismatch for '{key}': expected {pinned}, got {expected_sha}"
            )

    if variant == CLEAN_VARIANT:
        if manifest.get("commercial_clean") is not True:
            raise ValueError("Clean manifest.json must declare commercial_clean: true")
        if models_map["encoder"].get("commercial_clean") is not True:
            raise ValueError("Clean manifest encoder entry must declare commercial_clean: true")
        if models_map["encoder"]["file"] != CLEAN_ENCODER_FILE:
            raise ValueError(f"Clean manifest encoder file must be {CLEAN_ENCODER_FILE}")
        if models_map["nap"]["file"] != CLEAN_NAP_FILE:
            raise ValueError(f"Clean manifest nap file must be {CLEAN_NAP_FILE}")

    return manifest


def export_all(
    models_dir: Path,
    *,
    variant: str = "b6-vox2-lm",
    clean_speaker_dir: Path | None = None,
) -> dict[str, Any]:
    if variant not in ALLOWED_EXPORT_VARIANTS:
        allowed = ", ".join(ALLOWED_EXPORT_VARIANTS)
        raise ValueError(f"Unsupported export variant '{variant}'. Allowed: {allowed}")

    models_dir.mkdir(parents=True, exist_ok=True)
    vad_info = export_silero_vad(models_dir)
    nap_info: dict[str, Any] | None = None
    if variant == CLEAN_VARIANT:
        if clean_speaker_dir is None:
            raise ValueError("--clean-speaker-dir is required when --variant clean is selected")
        encoder_info, nap_info = export_clean_speaker(models_dir, clean_speaker_dir)
        commercial_clean = True
    else:
        encoder_info = export_redimnet2(models_dir, variant=variant)
        commercial_clean = False
    spoof_info = export_spectra_aasist3(models_dir)
    watermark_info = export_audioseal_detector(models_dir)

    models_map: dict[str, Any] = {
        "vad": vad_info,
        "encoder": encoder_info,
        "spoof": spoof_info,
        "watermark": watermark_info,
    }
    if nap_info is not None:
        models_map["nap"] = nap_info

    manifest = {
        "encoder": encoder_info["encoder"],
        "variant": variant,
        "commercial_clean": commercial_clean,
        "dim": ENCODER_DIM,
        "models": models_map,
    }
    manifest_path = models_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return verify_models_manifest(models_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and export commercial-safe verification models.")
    parser.add_argument("models_dir", type=Path, nargs="?", default=Path("/app/models"))
    parser.add_argument(
        "--variant",
        default=os.getenv("REDIMNET2_VARIANT", "b6-vox2-lm"),
        choices=list(ALLOWED_EXPORT_VARIANTS),
    )
    parser.add_argument(
        "--clean-speaker-dir",
        type=Path,
        default=None,
        help="Directory containing staged redimnet2_clean.onnx, tidyvoice_nap_192.npy, and sha256.json (for --variant clean).",
    )
    args = parser.parse_args()
    manifest = export_all(
        args.models_dir,
        variant=args.variant,
        clean_speaker_dir=args.clean_speaker_dir,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
