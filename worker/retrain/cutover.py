#!/usr/bin/env python3
"""Automated fail-closed 12-model clean-room weight cutover CLI.

Reads `worker/weights.json`, inspects GCS (`cleanroom/**`, `msst/**`,
and `hsvc-clean/**`) for all 12 Gate 4 clean-room models, verifies every model's
promotion gates and exact artifact SHA-256 digests, and atomically updates
`worker/weights.json` only when 100% of requested targets pass.

Usage:
  python3 worker/retrain/cutover.py --check
  python3 worker/retrain/cutover.py --check --model livesynth-clean
  python3 worker/retrain/cutover.py --apply
  python3 worker/retrain/cutover.py --apply --model msst-debleed-clean --model msst-dereverb-clean
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import ssl
import subprocess
import sys
from typing import Any, Mapping, Protocol, Sequence
import urllib.error
import urllib.parse
import urllib.request

_RETRAIN_DIR = Path(__file__).resolve().parent
if str(_RETRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_RETRAIN_DIR))

from common import (  # noqa: E402
    DEFAULT_BUCKET,
    FORBIDDEN_PROVENANCE_TOKENS,
    resolve_gcs_bucket,
    sha256_file,
)

DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[1] / "weights.json"
HSVC_MAX_BAND_L1 = 2.0
HSVC_BANDS: tuple[str, ...] = ("0-4k", "4-12k", "12-24k")


def _load_gate_dict_from_module(filename: str, symbol: str) -> dict[str, tuple[str, float]]:
    """Read a module-level quality-gate dict via Python AST so cutover stays stdlib-only with zero drift."""
    src_path = _RETRAIN_DIR / filename
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in tree.body:
        value_node: ast.AST | None = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == symbol:
            value_node = node.value
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == symbol:
                    value_node = node.value
                    break
        if value_node is not None:
            raw = ast.literal_eval(value_node)
            if not isinstance(raw, dict) or not raw:
                raise ValueError(f"{filename}:{symbol} must be a non-empty dict")
            gates: dict[str, tuple[str, float]] = {}
            for k, pair in raw.items():
                if not isinstance(k, str) or not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError(f"Malformed gate entry {k!r}: {pair!r} in {filename}:{symbol}")
                op, thresh = pair
                if op not in ("ge", "le") or not isinstance(thresh, (int, float)) or isinstance(thresh, bool):
                    raise ValueError(f"Malformed gate comparator {k!r}: {pair!r} in {filename}:{symbol}")
                gates[k] = (op, float(thresh))
            return gates
    raise RuntimeError(f"Missing required gate constant '{symbol}' in {src_path}")


def is_hex64(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value.lower())
    )


def _check_provenance(audit_tag: str, *, allow_zero_exclusions: bool = False) -> str | None:
    lowered = (audit_tag or "").strip().lower()
    if not lowered:
        return "missing training_data_audit"
    segments = [seg.strip() for seg in lowered.split("+") if seg.strip()]
    for seg in segments:
        subject = seg.split("-zero-", 1)[0] if allow_zero_exclusions else seg
        for bad in FORBIDDEN_PROVENANCE_TOKENS:
            if bad in subject:
                return f"forbidden provenance token '{bad}'"
    return None


@dataclass(frozen=True)
class Target:
    model_id: str
    alias: str
    eval_history: str
    latest_prefixes: tuple[str, ...]
    filenames: tuple[str, ...]
    companions: tuple[str, ...] = ()
    gates: Mapping[str, tuple[str, float]] = field(default_factory=dict)
    kind: str = "standard"
    post_wire: str = ""


TARGETS: tuple[Target, ...] = (
    Target(
        model_id="hsvc-base-48k",
        alias="hsvc-base",
        eval_history="hsvc-clean/checkpoints/eval_history.jsonl",
        latest_prefixes=("hsvc-clean/checkpoints/latest",),
        filenames=("HSVC-Base-48k.pth",),
        companions=("HSVC-Base-48k_fp16.pth", "HSVC-Base-48k_d.pth"),
        kind="hsvc_base",
        post_wire="deploy.mjs / deploy/gpu.yaml (HSVC_BASE_GCS)",
    ),
    Target(
        model_id="hsvc-ref-enc",
        alias="hsvc-ref-enc",
        eval_history="hsvc-clean/checkpoints/eval_history.jsonl",
        latest_prefixes=("hsvc-clean/ref_enc/latest",),
        filenames=("ref_enc.pth",),
        companions=("ref_enc_fp16.pth",),
        kind="hsvc_ref_enc",
        post_wire="deploy.mjs / deploy/gpu.yaml (HSVC_REF_ENC_GCS)",
    ),
    Target(
        model_id="msst-6stem-clean",
        alias="msst-6stem-clean",
        eval_history="cleanroom/msst/6stem/eval_history.jsonl",
        latest_prefixes=("msst/6stem/latest", "cleanroom/msst/6stem/latest"),
        filenames=("msst_6stem_clean.safetensors",),
        companions=("msst_6stem_clean.json",),
        gates={
            "vocals_sdr_db": ("ge", 11.5),
            "mean_sdr_db": ("ge", 9.0),
            "mimo_null_db": ("le", -24.0),
        },
        post_wire="editing/dispatch.ts + voice/{verify,service}.ts + clean.py/swap.py",
    ),
    Target(
        model_id="msst-drumkit-5piece-clean",
        alias="msst-drumkit-5piece-clean",
        eval_history="cleanroom/msst/drum_kit/eval_history.jsonl",
        latest_prefixes=("msst/drum_kit/latest", "cleanroom/msst/drum_kit/latest"),
        filenames=("msst_drumkit_5piece_clean.safetensors",),
        companions=("msst_drumkit_5piece_clean.json",),
        gates={
            "mean_sdr_db": ("ge", 10.5),
            "pcentre_shift_ms": ("le", 2.0),
            "drum_onset_f1": ("ge", 0.92),
        },
        post_wire="editing/dispatch.ts (drum_kit)",
    ),
    Target(
        model_id="msst-dereverb-clean",
        alias="msst-dereverb-clean",
        eval_history="cleanroom/msst/dereverb/eval_history.jsonl",
        latest_prefixes=("msst/dereverb/latest", "cleanroom/msst/dereverb/latest"),
        filenames=("msst_dereverb_clean.safetensors",),
        companions=("msst_dereverb_clean.json",),
        gates={
            "dry_sisdr_db": ("ge", 14.0),
            "sisdr_gain_db": ("ge", 10.0),
        },
        post_wire="editing/dispatch.ts (dereverb)",
    ),
    Target(
        model_id="msst-debleed-clean",
        alias="msst-debleed-clean",
        eval_history="cleanroom/msst/debleed/eval_history.jsonl",
        latest_prefixes=("msst/debleed/latest", "cleanroom/msst/debleed/latest"),
        filenames=("msst_debleed_clean.safetensors",),
        companions=("msst_debleed_clean.json",),
        gates={
            "clean_sdr_db": ("ge", 16.0),
            "sdr_gain_db": ("ge", 11.0),
        },
        post_wire="editing/dispatch.ts (debleed)",
    ),
    Target(
        model_id="redimnet2-clean",
        alias="redimnet2-clean",
        eval_history="cleanroom/speaker/eval_history.jsonl",
        latest_prefixes=("cleanroom/speaker/latest",),
        filenames=("redimnet2_clean.safetensors",),
        companions=("redimnet2_clean.onnx",),
        gates={
            "clean_eer": ("le", 0.006),
            "noisy_eer": ("le", 0.012),
            "cross_eer_nap": ("le", 0.025),
            "onnx_min_cos": ("ge", 0.9999),
        },
        post_wire="verify/Dockerfile + verify/app.py (redimnet2_clean.onnx)",
    ),
    Target(
        model_id="tidyvoice-nap-clean",
        alias="tidyvoice-nap-clean",
        eval_history="cleanroom/speaker/eval_history.jsonl",
        latest_prefixes=("cleanroom/speaker/latest",),
        filenames=("tidyvoice_nap_192.npy",),
        gates={
            "clean_eer": ("le", 0.006),
            "noisy_eer": ("le", 0.012),
            "cross_eer_nap": ("le", 0.025),
            "onnx_min_cos": ("ge", 0.9999),
        },
        post_wire="verify/Dockerfile + k8s/verify.yaml (NAP_MATRIX_PATH)",
    ),
    Target(
        model_id="beat-this-live-clean",
        alias="beat-this-live-clean",
        eval_history="cleanroom/beat-this-live/eval_history.jsonl",
        latest_prefixes=("cleanroom/beat-this-live/latest",),
        filenames=("beat-live.onnx",),
        gates={
            "beat_f1": ("ge", 0.88),
            "downbeat_f1": ("ge", 0.78),
            "fp16_f1_drop": ("le", 0.005),
        },
        post_wire="editing/analyze.py (beat-live.onnx)",
    ),
    Target(
        model_id="skey-clean",
        alias="skey-clean",
        eval_history="cleanroom/skey/eval_history.jsonl",
        latest_prefixes=("cleanroom/skey/latest",),
        filenames=("skey-clean.onnx",),
        gates={
            "mirex_weighted": ("ge", 0.85),
            "equivariance_max_err": ("le", 1e-3),
            "onnx_max_diff": ("le", 1e-4),
        },
        post_wire="editing/analyze.py (skey-clean.onnx)",
    ),
    Target(
        model_id="muscriptor-clean",
        alias="muscriptor-clean",
        eval_history="cleanroom/muscriptor/eval_history.jsonl",
        latest_prefixes=("cleanroom/muscriptor/latest",),
        filenames=("muscriptor-clean.onnx",),
        gates={
            "onset_f1": ("ge", 0.88),
            "onset_offset_f1": ("ge", 0.76),
            "onset_vel_f1": ("ge", 0.82),
            "onnx_max_diff": ("le", 1e-4),
        },
        post_wire="editing/transcribe.ts (muscriptor-clean.onnx)",
    ),
    Target(
        model_id="livesynth-clean",
        alias="livesynth-clean",
        eval_history="cleanroom/livesynth/eval_history.jsonl",
        latest_prefixes=("cleanroom/livesynth/latest",),
        filenames=("livesynth_clean.safetensors",),
        companions=("livesynth_clean.json",),
        gates=_load_gate_dict_from_module("livesynth.py", "LIVESYNTH_QUALITY_GATES"),
        post_wire="worker/overlay + editing/synth route (livesynth_clean.safetensors)",
    ),
)

# Legacy non-clean manifest entries retired automatically on `--apply` once all clean replacements graduate
RETIRED_BY_CLEAN_REPLACEMENTS: dict[str, tuple[str, ...]] = {
    "duality-kara2": ("msst-6stem-clean", "msst-dereverb-clean", "msst-debleed-clean"),
    "bs-roformer-ep317": ("msst-6stem-clean",),
    "htdemucs": ("msst-6stem-clean", "msst-drumkit-5piece-clean"),
    "redimnet2-b6-vox2-lm": ("redimnet2-clean", "tidyvoice-nap-clean"),
}

TARGET_BY_KEY: dict[str, Target] = {}
for _target in TARGETS:
    TARGET_BY_KEY[_target.model_id] = _target
    TARGET_BY_KEY[_target.alias] = _target


class Store(Protocol):
    bucket_name: str

    def stat(self, object_name: str) -> int | None: ...

    def read_text(self, object_name: str) -> str | None: ...

    def sha256_object(self, object_name: str) -> tuple[str, int]: ...


class LocalStore:
    """Filesystem-backed GCS mirror for offline verification and deterministic tests."""

    def __init__(self, root: Path, bucket_name: str = DEFAULT_BUCKET) -> None:
        self._root = Path(root)
        self.bucket_name = bucket_name

    def _resolve(self, object_name: str) -> Path:
        clean = object_name.lstrip("/")
        return self._root / clean

    def stat(self, object_name: str) -> int | None:
        path = self._resolve(object_name)
        if not path.is_file():
            return None
        return int(path.stat().st_size)

    def read_text(self, object_name: str) -> str | None:
        path = self._resolve(object_name)
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8")

    def sha256_object(self, object_name: str) -> tuple[str, int]:
        path = self._resolve(object_name)
        if not path.is_file():
            raise FileNotFoundError(f"Artifact missing in local store: {object_name}")
        return sha256_file(path), int(path.stat().st_size)


def _create_ssl_context() -> ssl.SSLContext:
    verify_paths = ssl.get_default_verify_paths()
    if verify_paths.cafile or verify_paths.capath:
        return ssl.create_default_context()
    for candidate in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt"):
        if os.path.isfile(candidate):
            return ssl.create_default_context(cafile=candidate)
    return ssl.create_default_context()


class GcsStore:
    """Pure-stdlib GCS JSON API client (gcloud ADC or GCE metadata token; zero third-party deps)."""

    def __init__(self, bucket_name: str = DEFAULT_BUCKET, *, timeout_sec: float = 30.0) -> None:
        self.bucket_name = bucket_name.strip()
        if not self.bucket_name:
            raise ValueError("GCS bucket name is required")
        self._timeout_sec = max(5.0, float(timeout_sec))
        self._ssl_ctx = _create_ssl_context()
        self._token: str = ""

    def _get_token(self) -> str:
        if self._token:
            return self._token
        try:
            proc = subprocess.run(
                ["gcloud", "auth", "print-access-token"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            tok = (proc.stdout or "").strip()
            if proc.returncode == 0 and tok:
                self._token = tok
                return tok
        except OSError as err:
            sys.stderr.write(f"[cutover] gcloud CLI unavailable, trying GCE metadata server: {err}\n")

        req = urllib.request.Request(
            "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
            headers={"Metadata-Flavor": "Google"},
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                tok = str(data.get("access_token") or "").strip()
                if tok:
                    self._token = tok
                    return tok
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as err:
            raise RuntimeError(
                f"Failed to obtain GCS OAuth2 token via gcloud or GCE metadata server: {err}"
            ) from err
        raise RuntimeError("Failed to obtain non-empty GCS OAuth2 token")

    def _object_url(self, object_name: str, *, query: str = "") -> str:
        encoded = urllib.parse.quote(object_name.lstrip("/"), safe="")
        base = f"https://storage.googleapis.com/storage/v1/b/{self.bucket_name}/o/{encoded}"
        return f"{base}?{query}" if query else base

    def stat(self, object_name: str) -> int | None:
        url = self._object_url(object_name, query="fields=name,size")
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self._get_token()}"})
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_sec, context=self._ssl_ctx) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                return int(payload.get("size") or 0)
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            raise RuntimeError(f"GCS stat failed for gs://{self.bucket_name}/{object_name}: HTTP {err.code}") from err

    def read_text(self, object_name: str) -> str | None:
        url = self._object_url(object_name, query="alt=media")
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self._get_token()}"})
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_sec, context=self._ssl_ctx) as resp:
                return resp.read().decode("utf-8")
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            raise RuntimeError(f"GCS read failed for gs://{self.bucket_name}/{object_name}: HTTP {err.code}") from err

    def sha256_object(self, object_name: str) -> tuple[str, int]:
        url = self._object_url(object_name, query="alt=media")
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self._get_token()}"})
        digest = hashlib.sha256()
        total = 0
        try:
            with urllib.request.urlopen(req, timeout=max(120.0, self._timeout_sec), context=self._ssl_ctx) as resp:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    total += len(chunk)
        except urllib.error.HTTPError as err:
            raise RuntimeError(
                f"GCS stream hash failed for gs://{self.bucket_name}/{object_name}: HTTP {err.code}"
            ) from err
        return digest.hexdigest(), total


@dataclass
class Report:
    model_id: str
    alias: str
    manifest_status: str
    stage: str
    step: int | None
    gcs_uri: str | None
    artifact_bytes: int
    sha256: str | None
    sha256_verified: bool
    gates_passed: bool
    gate_details: dict[str, dict[str, Any]]
    eval_metrics: dict[str, float]
    training_data_audit: str
    reasons: list[str]
    ready_for_apply: bool
    post_wire: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "alias": self.alias,
            "manifest_status": self.manifest_status,
            "stage": self.stage,
            "step": self.step,
            "gcs_uri": self.gcs_uri,
            "artifact_bytes": self.artifact_bytes,
            "sha256": self.sha256,
            "sha256_verified": self.sha256_verified,
            "gates_passed": self.gates_passed,
            "gate_details": self.gate_details,
            "eval_metrics": self.eval_metrics,
            "training_data_audit": self.training_data_audit,
            "reasons": self.reasons,
            "ready_for_apply": self.ready_for_apply,
            "post_wire": self.post_wire,
        }


def _parse_eval_history(raw: str | None) -> list[dict[str, Any]]:
    if not raw:
        return []
    rows: list[dict[str, Any]] = []
    for line in raw.splitlines():
        trimmed = line.strip()
        if not trimmed:
            continue
        parsed = json.loads(trimmed)
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


def _extract_sha256_entry(sha_doc: Mapping[str, Any], filename: str) -> str | None:
    files_map = sha_doc.get("files")
    if isinstance(files_map, dict) and filename in files_map:
        entry = files_map[filename]
    else:
        entry = sha_doc.get(filename)
    if isinstance(entry, dict):
        cand = entry.get("sha256")
        return str(cand).strip().lower() if isinstance(cand, str) else None
    if isinstance(entry, str):
        return entry.strip().lower()
    return None


def _resolve_metric(
    metric_name: str,
    sha_metrics: Mapping[str, Any],
    latest_eval: Mapping[str, Any],
) -> float | None:
    for source in (sha_metrics, latest_eval):
        for candidate_key in (f"val_{metric_name}", metric_name):
            raw = source.get(candidate_key)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                val = float(raw)
                if math.isfinite(val):
                    return val
    return None


def _evaluate_standard_gates(
    target: Target,
    sha_metrics: Mapping[str, Any],
    latest_eval: Mapping[str, Any],
) -> tuple[bool, dict[str, dict[str, Any]], dict[str, float], list[str]]:
    details: dict[str, dict[str, Any]] = {}
    resolved_metrics: dict[str, float] = {}
    failures: list[str] = []
    for metric_name, (op, threshold) in target.gates.items():
        val = _resolve_metric(metric_name, sha_metrics, latest_eval)
        if val is None:
            details[metric_name] = {
                "value": None,
                "op": op,
                "threshold": float(threshold),
                "passed": False,
            }
            failures.append(f"{metric_name}=MISSING ({op} {threshold})")
            continue
        resolved_metrics[metric_name] = round(val, 6)
        ok = (val >= threshold) if op == "ge" else (val <= threshold)
        details[metric_name] = {
            "value": round(val, 6),
            "op": op,
            "threshold": float(threshold),
            "passed": ok,
        }
        if not ok:
            cmp_sym = ">=" if op == "ge" else "<="
            failures.append(f"{metric_name}={val:.4f} (need {cmp_sym} {threshold:g})")
    return len(failures) == 0, details, resolved_metrics, failures


def _evaluate_hsvc_base_gates(
    sha_doc: Mapping[str, Any] | None,
    latest_eval: Mapping[str, Any],
) -> tuple[bool, dict[str, dict[str, Any]], dict[str, float], list[str]]:
    details: dict[str, dict[str, Any]] = {}
    metrics: dict[str, float] = {}
    failures: list[str] = []
    if sha_doc is None:
        failures.append("missing latest sha256.json")
    else:
        if sha_doc.get("commercial_clean") is not True:
            failures.append("sha256.json commercial_clean != true")
        if sha_doc.get("full_bandwidth_48k") is not True:
            failures.append("sha256.json full_bandwidth_48k != true")
        stage_val = str(sha_doc.get("stage") or "")
        if stage_val != "stage2_final":
            failures.append(f"stage={stage_val or 'MISSING'} (need stage2_final)")
    for domain in ("singing_l1", "speech_l1"):
        band_map = latest_eval.get(domain)
        if not isinstance(band_map, dict):
            failures.append(f"{domain}=MISSING")
            continue
        for band in HSVC_BANDS:
            key = f"{domain}_{band}"
            raw = band_map.get(band)
            if not isinstance(raw, (int, float)) or isinstance(raw, bool) or not math.isfinite(float(raw)):
                details[key] = {"value": None, "op": "le", "threshold": HSVC_MAX_BAND_L1, "passed": False}
                failures.append(f"{key}=MISSING")
                continue
            fval = float(raw)
            ok = 0.0 < fval <= HSVC_MAX_BAND_L1
            metrics[key] = round(fval, 6)
            details[key] = {"value": round(fval, 6), "op": "le", "threshold": HSVC_MAX_BAND_L1, "passed": ok}
            if not ok:
                failures.append(f"{key}={fval:.4f} (need <= {HSVC_MAX_BAND_L1:g})")
    return len(failures) == 0, details, metrics, failures


def _evaluate_hsvc_ref_enc_gates(
    sha_doc: Mapping[str, Any] | None,
    expected_base_sha256: str | None,
) -> tuple[bool, dict[str, dict[str, Any]], dict[str, float], list[str]]:
    details: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    if sha_doc is None:
        failures.append("missing latest sha256.json")
        return False, details, {}, failures
    if sha_doc.get("commercial_clean") is not True:
        failures.append("sha256.json commercial_clean != true")
    if sha_doc.get("full_bandwidth_48k") is not True:
        failures.append("sha256.json full_bandwidth_48k != true")
    base_sha = str(sha_doc.get("base_sha256") or "").strip().lower()
    if not is_hex64(base_sha):
        failures.append("sha256.json base_sha256 missing/invalid")
        details["base_sha256_valid"] = {"value": base_sha or None, "passed": False}
    elif expected_base_sha256 and base_sha != expected_base_sha256.lower():
        failures.append("base_sha256 does not match HSVC-Base-48k.pth")
        details["base_sha256_match"] = {"value": base_sha, "expected": expected_base_sha256, "passed": False}
    else:
        details["base_sha256_match"] = {"value": base_sha, "passed": True}
    return len(failures) == 0, details, {}, failures


def load_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), list):
        raise ValueError(f"Malformed weights manifest at {manifest_path}")
    return raw


def resolve_targets(requested: Sequence[str] | None) -> list[Target]:
    if not requested:
        return list(TARGETS)
    out: list[Target] = []
    seen: set[str] = set()
    for raw in requested:
        for token in raw.split(","):
            key = token.strip()
            if not key:
                continue
            target = TARGET_BY_KEY.get(key)
            if target is None:
                valid = ", ".join(t.model_id for t in TARGETS)
                raise ValueError(f"Unknown clean-room model '{key}'. Valid models: {valid}")
            if target.model_id not in seen:
                seen.add(target.model_id)
                out.append(target)
    if not out:
        return list(TARGETS)
    return out


def evaluate_target(
    target: Target,
    store: Store,
    manifest_entry: Mapping[str, Any],
    *,
    expected_hsvc_base_sha: str | None = None,
    eval_cache: dict[str, list[dict[str, Any]]] | None = None,
    sha_doc_cache: dict[str, dict[str, Any] | None] | None = None,
) -> Report:
    manifest_status = str(manifest_entry.get("status") or "unknown")
    manifest_audit = str(manifest_entry.get("training_data_audit") or "")

    # 1. Read eval_history.jsonl (cached across paired models such as speaker / hsvc).
    latest_eval: dict[str, Any] = {}
    latest_step: int | None = None
    if target.kind == "hsvc_ref_enc":
        stage_raw = store.read_text("hsvc-clean/checkpoints/resume/stage.json")
        if stage_raw:
            stage_doc = json.loads(stage_raw)
            if isinstance(stage_doc, dict) and (
                stage_doc.get("stage") == 3 or stage_doc.get("stage3_done") or "refenc_step" in stage_doc
            ):
                raw_ref_step = stage_doc.get("refenc_step")
                if isinstance(raw_ref_step, (int, float)) and not isinstance(raw_ref_step, bool):
                    latest_step = int(raw_ref_step)
    else:
        if eval_cache is not None and target.eval_history in eval_cache:
            eval_rows = eval_cache[target.eval_history]
        else:
            eval_rows = _parse_eval_history(store.read_text(target.eval_history))
            if eval_cache is not None:
                eval_cache[target.eval_history] = eval_rows
        latest_eval = eval_rows[-1] if eval_rows else {}
        latest_step_raw = latest_eval.get("step")
        latest_step = int(latest_step_raw) if isinstance(latest_step_raw, (int, float)) else None

    # 2. Locate published primary artifact and companion sha256.json in /latest/.
    found_prefix: str | None = None
    found_filename: str | None = None
    found_size = 0
    for prefix in target.latest_prefixes:
        clean_prefix = prefix.strip("/")
        for fname in target.filenames:
            obj = f"{clean_prefix}/{fname}"
            sz = store.stat(obj)
            if sz is not None and sz > 0:
                found_prefix = clean_prefix
                found_filename = fname
                found_size = sz
                break
        if found_prefix is not None:
            break

    sha_doc: dict[str, Any] | None = None
    if found_prefix is not None:
        sha_obj = f"{found_prefix}/sha256.json"
        if sha_doc_cache is not None and sha_obj in sha_doc_cache:
            sha_doc = sha_doc_cache[sha_obj]
        else:
            raw_sha = store.read_text(sha_obj)
            if raw_sha is not None:
                parsed_sha = json.loads(raw_sha)
                if isinstance(parsed_sha, dict):
                    sha_doc = parsed_sha
            if sha_doc_cache is not None:
                sha_doc_cache[sha_obj] = sha_doc

    reasons: list[str] = []
    computed_sha: str | None = None
    sha_verified = False
    gcs_uri: str | None = None

    if found_prefix is None or found_filename is None:
        reasons.append(f"artifact not published in {target.latest_prefixes[0]}/")
    else:
        primary_obj = f"{found_prefix}/{found_filename}"
        gcs_uri = f"gs://{store.bucket_name}/{primary_obj}"
        computed_sha, streamed_bytes = store.sha256_object(primary_obj)
        found_size = streamed_bytes
        if not is_hex64(computed_sha) or streamed_bytes <= 0:
            reasons.append("empty or invalid artifact digest")
        elif sha_doc is None:
            reasons.append(f"missing sibling {found_prefix}/sha256.json")
        else:
            if sha_doc.get("commercial_clean") is not True:
                reasons.append("sha256.json commercial_clean != true")
            recorded = _extract_sha256_entry(sha_doc, found_filename)
            if recorded is None or not is_hex64(recorded):
                reasons.append(f"sha256.json missing digest for {found_filename}")
            elif recorded != computed_sha:
                reasons.append(f"SHA-256 mismatch for {found_filename} (manifest={recorded[:12]} actual={computed_sha[:12]})")
            else:
                sha_verified = True
            for comp_name in target.companions:
                comp_obj = f"{found_prefix}/{comp_name}"
                comp_size = store.stat(comp_obj)
                if comp_size is None or comp_size <= 0:
                    reasons.append(f"missing companion artifact {comp_name}")
                    sha_verified = False
                    continue
                comp_recorded = _extract_sha256_entry(sha_doc, comp_name)
                if comp_recorded is None or not is_hex64(comp_recorded):
                    reasons.append(f"sha256.json missing/invalid digest for companion {comp_name}")
                    sha_verified = False
                    continue
                comp_actual, _ = store.sha256_object(comp_obj)
                if comp_actual != comp_recorded:
                    reasons.append(f"SHA-256 mismatch for companion {comp_name}")
                    sha_verified = False

    sha_audit = str((sha_doc or {}).get("training_data_audit") or "").strip()
    audit_tag = sha_audit or manifest_audit.strip()
    prov_err = _check_provenance(audit_tag, allow_zero_exclusions=not bool(sha_audit))
    if prov_err is not None:
        reasons.append(prov_err)

    sha_metrics = (sha_doc or {}).get("eval_metrics")
    sha_metrics_map = sha_metrics if isinstance(sha_metrics, dict) else {}

    if target.kind == "hsvc_base":
        gates_ok, gate_details, eval_metrics, gate_failures = _evaluate_hsvc_base_gates(sha_doc, latest_eval)
    elif target.kind == "hsvc_ref_enc":
        gates_ok, gate_details, eval_metrics, gate_failures = _evaluate_hsvc_ref_enc_gates(
            sha_doc, expected_hsvc_base_sha
        )
    else:
        gates_ok, gate_details, eval_metrics, gate_failures = _evaluate_standard_gates(
            target, sha_metrics_map, latest_eval
        )
    reasons.extend(gate_failures)

    ready_for_apply = bool(
        found_prefix is not None
        and gcs_uri is not None
        and is_hex64(computed_sha)
        and sha_verified
        and gates_ok
        and prov_err is None
        and len(reasons) == 0
    )

    if ready_for_apply:
        stage = "READY"
    elif found_prefix is not None:
        stage = "GATE-FAILED"
    elif latest_step is not None:
        stage = "IN-PROGRESS"
    else:
        stage = "NOT-STARTED"

    return Report(
        model_id=target.model_id,
        alias=target.alias,
        manifest_status=manifest_status,
        stage=stage,
        step=latest_step,
        gcs_uri=gcs_uri,
        artifact_bytes=found_size,
        sha256=computed_sha,
        sha256_verified=sha_verified,
        gates_passed=gates_ok,
        gate_details=gate_details,
        eval_metrics=eval_metrics,
        training_data_audit=audit_tag,
        reasons=reasons,
        ready_for_apply=ready_for_apply,
        post_wire=target.post_wire,
    )


def evaluate_all(
    targets: Sequence[Target],
    store: Store,
    manifest: Mapping[str, Any],
) -> list[Report]:
    by_id = {
        str(m["model_id"]): m
        for m in manifest.get("models", [])
        if isinstance(m, dict) and m.get("model_id")
    }
    eval_cache: dict[str, list[dict[str, Any]]] = {}
    sha_doc_cache: dict[str, dict[str, Any] | None] = {}
    reports: list[Report] = []
    hsvc_base_sha: str | None = None

    existing_base = by_id.get("hsvc-base-48k")
    if isinstance(existing_base, dict) and is_hex64(existing_base.get("sha256")):
        hsvc_base_sha = str(existing_base["sha256"]).lower()

    for target in targets:
        entry = by_id.get(target.model_id)
        if entry is None:
            raise ValueError(f"Model '{target.model_id}' missing from weights.json")
        rep = evaluate_target(
            target,
            store,
            entry,
            expected_hsvc_base_sha=hsvc_base_sha if target.kind == "hsvc_ref_enc" else None,
            eval_cache=eval_cache,
            sha_doc_cache=sha_doc_cache,
        )
        if target.kind == "hsvc_base" and rep.sha256 and rep.sha256_verified:
            hsvc_base_sha = rep.sha256
        reports.append(rep)
    return reports


def _all_models_graduated(manifest: Mapping[str, Any]) -> bool:
    """Return True iff every Gate 4 clean-room target in TARGETS is verified & promoted in manifest."""
    by_id = {
        str(m["model_id"]): m
        for m in manifest.get("models", [])
        if isinstance(m, dict) and m.get("model_id")
    }
    for target in TARGETS:
        entry = by_id.get(target.model_id)
        if not isinstance(entry, dict):
            return False
        if entry.get("status") != "ready":
            return False
        if entry.get("commercial_clean") is not True:
            return False
        if entry.get("clean_room_retrain_required") is not False:
            return False
        if not is_hex64(entry.get("sha256")):
            return False
    return True


def _flip_clean_room_only_flag(deploy_root: Path, *, enabled: bool = True) -> list[Path]:
    """Atomically flip ACESTEP_CLEAN_ROOM_ONLY in deploy.mjs and deploy/gpu.yaml (zero regex)."""
    touched: list[Path] = []
    old_bool = "false" if enabled else "true"
    new_bool = "true" if enabled else "false"

    deploy_mjs = deploy_root / "deploy.mjs"
    if deploy_mjs.is_file():
        old_token = f"'ACESTEP_CLEAN_ROOM_ONLY={old_bool}'"
        new_token = f"'ACESTEP_CLEAN_ROOM_ONLY={new_bool}'"
        src = deploy_mjs.read_text(encoding="utf-8")
        if old_token in src:
            updated = src.replace(old_token, new_token, 1)
            tmp = deploy_mjs.with_suffix(deploy_mjs.suffix + ".cutover-tmp")
            tmp.write_text(updated, encoding="utf-8")
            os.replace(tmp, deploy_mjs)
            touched.append(deploy_mjs)

    cloudrun_yaml = deploy_root / "deploy" / "gpu.yaml"
    if cloudrun_yaml.is_file():
        lines = cloudrun_yaml.read_text(encoding="utf-8").splitlines(keepends=True)
        old_val = f'value: "{old_bool}"'
        new_val = f'value: "{new_bool}"'
        changed = False
        for idx in range(len(lines) - 1):
            if lines[idx].strip() == "- name: ACESTEP_CLEAN_ROOM_ONLY":
                next_line = lines[idx + 1]
                if next_line.strip() == old_val:
                    lines[idx + 1] = next_line.replace(old_val, new_val, 1)
                    changed = True
                    break
        if changed:
            tmp = cloudrun_yaml.with_suffix(cloudrun_yaml.suffix + ".cutover-tmp")
            tmp.write_text("".join(lines), encoding="utf-8")
            os.replace(tmp, cloudrun_yaml)
            touched.append(cloudrun_yaml)

    return touched


def apply_cutover(
    manifest_path: Path,
    reports: Sequence[Report],
    *,
    deploy_root: Path | None = None,
) -> dict[str, Any]:
    """Atomically promote verified clean-room models in weights.json (strict fail-closed).

    Once all 12 Gate 4 clean-room models graduate to status='ready', also atomically flips
    ACESTEP_CLEAN_ROOM_ONLY=true in deploy.mjs and deploy/gpu.yaml under deploy_root.
    """
    failed = [r for r in reports if not r.ready_for_apply]
    if failed:
        lines = [
            f"  - {r.model_id} [{r.stage}]: {'; '.join(r.reasons)}"
            for r in failed
        ]
        raise RuntimeError(
            "Clean-room cutover REFUSED (fail-closed: 1 or more models failed verification):\n"
            + "\n".join(lines)
        )

    manifest = load_manifest(manifest_path)
    report_by_id = {r.model_id: r for r in reports}
    updated_ids: list[str] = []
    for entry in manifest["models"]:
        if not isinstance(entry, dict):
            continue
        mid = str(entry.get("model_id") or "")
        rep = report_by_id.get(mid)
        if rep is None:
            continue
        assert rep.sha256 is not None and rep.gcs_uri is not None
        entry["status"] = "ready"
        entry["sha256"] = rep.sha256
        entry["gcs_prefix"] = rep.gcs_uri
        entry["gcs_uri"] = rep.gcs_uri
        entry["commercial_clean"] = True
        entry["clean_room_retrain_required"] = False
        if rep.training_data_audit:
            entry["training_data_audit"] = rep.training_data_audit
        if rep.eval_metrics:
            entry["eval_metrics"] = dict(rep.eval_metrics)
        updated_ids.append(mid)

    missing_ids = sorted(set(report_by_id) - set(updated_ids))
    if missing_ids:
        raise RuntimeError(f"Manifest missing target entries: {missing_ids}")

    # Retire the 4 replaced legacy `clean_room_retrain_required` rows cleanly once their replacements graduate
    by_id_after = {
        str(m["model_id"]): m
        for m in manifest["models"]
        if isinstance(m, dict) and m.get("model_id")
    }
    for legacy_id, replacements in RETIRED_BY_CLEAN_REPLACEMENTS.items():
        legacy_entry = by_id_after.get(legacy_id)
        if legacy_entry is None:
            continue
        if all(
            isinstance(by_id_after.get(rep_id), dict)
            and by_id_after[rep_id].get("status") == "ready"
            and by_id_after[rep_id].get("commercial_clean") is True
            and by_id_after[rep_id].get("clean_room_retrain_required") is False
            and is_hex64(by_id_after[rep_id].get("sha256"))
            for rep_id in replacements
        ):
            legacy_entry["status"] = "retired"
            legacy_entry["clean_room_retrain_required"] = False
            legacy_entry["replaced_by"] = list(replacements)

    serialized = json.dumps(manifest, indent=2) + "\n"
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".cutover-tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, manifest_path)

    resolved_deploy_root = deploy_root
    if resolved_deploy_root is None and manifest_path.resolve().parent.name == "worker":
        resolved_deploy_root = manifest_path.resolve().parents[1]
    if resolved_deploy_root is not None and _all_models_graduated(manifest):
        _flip_clean_room_only_flag(resolved_deploy_root, enabled=True)

    return manifest


def format_status_table(reports: Sequence[Report]) -> str:
    header = (
        f"{'MODEL':<27} {'MANIFEST':<16} {'STAGE':<12} {'STEP':>7} "
        f"{'SHA256':<14} {'GATES / STATUS'}"
    )
    sep = "-" * 108
    lines = [header, sep]
    for rep in reports:
        step_str = str(rep.step) if rep.step is not None else "-"
        sha_str = (rep.sha256[:12] + ("*" if rep.sha256_verified else "!")) if rep.sha256 else "-"
        if rep.ready_for_apply:
            summary = "PASS (ready to cut over)"
        else:
            summary = "; ".join(rep.reasons[:3])
            if len(rep.reasons) > 3:
                summary += f" (+{len(rep.reasons) - 3} more)"
        lines.append(
            f"{rep.model_id:<27} {rep.manifest_status:<16} {rep.stage:<12} {step_str:>7} "
            f"{sha_str:<14} {summary}"
        )
    ready_count = sum(1 for r in reports if r.ready_for_apply)
    lines.append(sep)
    lines.append(f"Summary: {ready_count}/{len(reports)} clean-room models ready for atomic cutover")
    return "\n".join(lines)


def format_post_cutover_commands() -> str:
    return "\n".join(
        [
            "",
            "Post-cutover verification & service wiring checklist (run once models reach READY):",
            "  1. Atomic manifest cutover:      python3 worker/retrain/cutover.py --apply",
            "  2. Wire Muscriptor AMT:          editing/transcribe.ts -> muscriptor-clean.onnx",
            "  3. Wire BeatThisLive & S-KEY:    editing/analyze.py -> beat-live.onnx + skey-clean.onnx",
            "  4. Wire clean speaker verify:    verify/Dockerfile -> redimnet2_clean.onnx + tidyvoice_nap_192.npy (NAP_MATRIX_PATH)",
            "  5. Flip clean separator defaults: editing/dispatch.ts + voice/{verify,service}.ts + clean.py/swap.py -> msst 6stem/drum_kit/dereverb/debleed",
            "  6. Verify worker + backend gates:",
            "       python3 worker/patch.py --dry-run",
            "       npx tsc --noEmit && npm run build && npx vitest run",
            "       tests/.venv/bin/pytest tests/python --ignore=tests/python/test_runtime.py tests/worker/test_phase0_worker.py verify/tests -q",
            "  7. Redeploy services:            node deploy.mjs acestep && node deploy.mjs api && node deploy.mjs analyze && node deploy.mjs verify",
        ]
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automated fail-closed 12-model Gate 4 clean-room cutover tool.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Dry-run mode: query GCS, verify gates/digests, and print status table (exit 0).",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Fail-closed atomic cutover: update worker/weights.json only if all targets pass.",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="Target model ID or alias (repeatable or comma-separated). Defaults to all 12 clean-room models.",
    )
    parser.add_argument(
        "--bucket",
        type=str,
        default=resolve_gcs_bucket(),
        help=f"GCS bucket holding clean-room weights (default: {DEFAULT_BUCKET}).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to worker/weights.json.",
    )
    parser.add_argument(
        "--local-root",
        type=Path,
        default=None,
        help="Optional local directory mirroring the GCS bucket (for offline verification/tests).",
    )
    parser.add_argument(
        "--deploy-root",
        type=Path,
        default=None,
        help="Optional backend root containing deploy.mjs and deploy/gpu.yaml (auto-resolved when manifest sits in worker/).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report instead of tabular output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        targets = resolve_targets(args.model)
        manifest = load_manifest(args.manifest)
        store: Store = (
            LocalStore(args.local_root, bucket_name=args.bucket)
            if args.local_root is not None
            else GcsStore(args.bucket)
        )
        reports = evaluate_all(targets, store, manifest)
    except Exception as exc:
        sys.stderr.write(f"[cutover] ERROR: {exc}\n")
        return 1

    if args.apply:
        try:
            apply_cutover(args.manifest, reports, deploy_root=args.deploy_root)
        except Exception as exc:
            if args.json:
                print(json.dumps({"applied": False, "error": str(exc), "reports": [r.to_dict() for r in reports]}, indent=2))
            else:
                print(format_status_table(reports))
                sys.stderr.write(f"\n[cutover] {exc}\n")
            return 1
        if args.json:
            print(json.dumps({"applied": True, "manifest": str(args.manifest), "reports": [r.to_dict() for r in reports]}, indent=2))
        else:
            print(format_status_table(reports))
            print(f"\n[cutover] Atomically updated {len(reports)} model(s) in {args.manifest}")
            print(format_post_cutover_commands())
        return 0

    # Default / --check dry-run mode
    if args.json:
        print(json.dumps({"applied": False, "reports": [r.to_dict() for r in reports]}, indent=2))
    else:
        print(format_status_table(reports))
        print(format_post_cutover_commands())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
