"""Reproducible GCS model weight stager & cryptographic SHA-256 manifest verifier.

Stages HuggingFace foundation weights (default: MIT `ACE-Step/acestep-5Hz-lm-4B`) into
`gs://rawchunks-acestep-us-central1/<prefix>/` BEFORE Cloud Run switches env vars so
`HF_HUB_OFFLINE=1` startup never crash-loops.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Optional, Sequence
import urllib.parse

DEFAULT_BUCKET = "rawchunks-acestep-us-central1"
DEFAULT_HF_REPO = "ACE-Step/acestep-5Hz-lm-4B"
DEFAULT_GCS_PREFIX = "acestep-5Hz-lm-4B"
DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent / "weights.json"
DEFAULT_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"

_SKIP_EXTENSIONS = (".gguf", ".lock", ".metadata")
_SKIP_PARTS = ("__pycache__", ".cache", ".git")


@dataclass(frozen=True)
class StagedFile:
    relative_path: str
    size_bytes: int
    sha256: str


def is_hex64(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value.lower())
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def composite_sha256(files: Sequence[StagedFile]) -> str:
    """Compute a deterministic 64-hex manifest SHA-256 over sorted (relative_path, sha256) pairs."""
    if not files:
        raise ValueError("Cannot compute composite SHA-256 over an empty file list")
    if len(files) == 1:
        return files[0].sha256
    h = hashlib.sha256()
    for item in sorted(files, key=lambda f: f.relative_path):
        h.update(f"{item.relative_path}:{item.sha256}\n".encode("utf-8"))
    return h.hexdigest()


def load_hf_token(env_path: Optional[Path] = None) -> str:
    """Resolve existing HF_TOKEN strictly from process environment or backend/.env (never invented)."""
    token = (os.getenv("HF_TOKEN") or "").strip()
    if token:
        return token
    candidate = env_path if env_path is not None else DEFAULT_ENV_PATH
    if candidate.is_file():
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            if key.strip() == "HF_TOKEN":
                cleaned = val.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    raise RuntimeError(
        "HF_TOKEN is not set in the environment or backend/.env; "
        "provide the real HF_TOKEN before staging private/gated HuggingFace checkpoints."
    )


def should_stage_file(relative_path: str) -> bool:
    rel = relative_path.strip("/")
    if not rel:
        return False
    parts = Path(rel).parts
    if any(part in _SKIP_PARTS for part in parts):
        return False
    lower = rel.lower()
    if any(lower.endswith(ext) for ext in _SKIP_EXTENSIONS):
        return False
    return True


def collect_local_files(root: Path) -> list[StagedFile]:
    """Hash every eligible weight/config file under *root* deterministically."""
    staged: list[StagedFile] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if not should_stage_file(rel):
            continue
        staged.append(
            StagedFile(
                relative_path=rel,
                size_bytes=path.stat().st_size,
                sha256=sha256_file(path),
            )
        )
    return staged


def download_hf_repo(
    repo_id: str,
    dest_dir: Path,
    *,
    revision: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> Path:
    """Download a HuggingFace model repo into *dest_dir* via official huggingface_hub or authenticated API."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    token = hf_token if hf_token is not None else load_hf_token()
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(dest_dir),
            token=token,
            ignore_patterns=["*.gguf", "*.lock", ".cache/**"],
        )
        return dest_dir
    except ImportError:
        import httpx

        rev = revision or "main"
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        tree_url = f"https://huggingface.co/api/models/{repo_id}/tree/{urllib.parse.quote(rev, safe='')}"
        with httpx.Client(timeout=httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=30.0), follow_redirects=True) as cli:
            resp = cli.get(tree_url, params={"recursive": "true"}, headers=headers)
            resp.raise_for_status()
            entries = resp.json()
            for entry in entries:
                if entry.get("type") != "file":
                    continue
                rel = str(entry.get("path") or "").strip("/")
                if not should_stage_file(rel):
                    continue
                target = dest_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(target.suffix + ".part")
                dl_url = f"https://huggingface.co/{repo_id}/resolve/{urllib.parse.quote(rev, safe='')}/{urllib.parse.quote(rel, safe='/')}"
                expected_oid = str((entry.get("lfs") or {}).get("oid") or "").strip().lower()
                with cli.stream("GET", dl_url, headers=headers) as r:
                    r.raise_for_status()
                    h = hashlib.sha256()
                    with tmp.open("wb") as fh:
                        for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                            if chunk:
                                fh.write(chunk)
                                h.update(chunk)
                actual_sha = h.hexdigest().lower()
                if is_hex64(expected_oid) and actual_sha != expected_oid:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"SHA-256 mismatch downloading {repo_id}/{rel}: expected {expected_oid}, got {actual_sha}"
                    )
                os.replace(tmp, target)
        return dest_dir


def upload_staged_directory(
    local_dir: Path,
    bucket: Any,
    gcs_prefix: str,
    *,
    model_id: str,
    repo_url: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Upload verified files from *local_dir* to `gs://<bucket>/<gcs_prefix>/` and emit `sha256.json`."""
    prefix = gcs_prefix.strip("/")
    files = collect_local_files(local_dir)
    if not files:
        raise RuntimeError(f"No stageable files found under {local_dir}")

    weight_files = [
        f
        for f in files
        if f.relative_path.endswith((".safetensors", ".bin", ".pth", ".ckpt", ".onnx"))
    ]
    primary_files = weight_files or files
    digest = composite_sha256(primary_files)

    sha_doc: dict[str, Any] = {
        "model_id": model_id,
        "repo_url": repo_url,
        "gcs_prefix": f"gs://{bucket.name if bucket is not None else DEFAULT_BUCKET}/{prefix}/",
        "sha256": digest,
        "files": {
            f.relative_path: {"sha256": f.sha256, "bytes": f.size_bytes}
            for f in files
        },
    }

    if not dry_run:
        if bucket is None:
            raise RuntimeError("GCS bucket instance is required when dry_run=False")
        for f in files:
            src = local_dir / f.relative_path
            blob = bucket.blob(f"{prefix}/{f.relative_path}")
            if blob.exists() and blob.size == f.size_bytes:
                continue
            blob.upload_from_filename(str(src), timeout=600)
        sha_bytes = (json.dumps(sha_doc, indent=2) + "\n").encode("utf-8")
        bucket.blob(f"{prefix}/sha256.json").upload_from_string(sha_bytes, content_type="application/json")

    return sha_doc


def update_weights_manifest(
    manifest_path: Path,
    *,
    model_id: str,
    sha256_hex: str,
    status: str = "verified-gcs",
    shards: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Update a single model's verified 64-hex SHA-256 digest in weights.json atomically."""
    if not is_hex64(sha256_hex):
        raise ValueError(f"Refusing non-64-hex SHA-256 digest for {model_id}: {sha256_hex!r}")
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = doc.get("models") or []
    updated = None
    for entry in models:
        if entry.get("model_id") == model_id:
            entry["sha256"] = sha256_hex.lower()
            entry["status"] = status
            if shards is not None:
                entry["shards"] = dict(shards)
            updated = entry
            break
    if updated is None:
        raise KeyError(f"Model '{model_id}' not found in {manifest_path}")
    tmp = manifest_path.with_suffix(".json.part")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    return updated


def verify_gcs_prefix_digests(
    bucket: Any,
    gcs_prefix: str,
    *,
    stream_missing: bool = False,
) -> tuple[str, dict[str, str]]:
    """Verify live GCS object SHA-256s for *gcs_prefix* (reads sha256.json or streams real bytes)."""
    prefix = gcs_prefix.strip("/")
    sha_blob = bucket.blob(f"{prefix}/sha256.json")
    if sha_blob.exists():
        doc = json.loads(sha_blob.download_as_text(encoding="utf-8"))
        top = str(doc.get("sha256") or "").strip().lower()
        files_map = doc.get("files") or {}
        shards = {
            str(k): str(v.get("sha256")).lower()
            for k, v in files_map.items()
            if isinstance(v, dict) and is_hex64(v.get("sha256"))
        }
        if is_hex64(top):
            return top, shards

    if not stream_missing:
        raise FileNotFoundError(
            f"No sha256.json found under gs://{bucket.name}/{prefix}/ (pass --stream-verify to hash live blobs)"
        )

    staged: list[StagedFile] = []
    for blob in bucket.list_blobs(prefix=f"{prefix}/"):
        rel = blob.name[len(prefix) + 1 :] if blob.name.startswith(f"{prefix}/") else blob.name
        if not should_stage_file(rel):
            continue
        if not rel.endswith((".safetensors", ".bin", ".pth", ".ckpt", ".onnx")):
            continue
        h = hashlib.sha256()
        with blob.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        staged.append(StagedFile(relative_path=rel, size_bytes=int(blob.size or 0), sha256=h.hexdigest()))

    if not staged:
        raise FileNotFoundError(f"No weight objects found under gs://{bucket.name}/{prefix}/")
    return composite_sha256(staged), {f.relative_path: f.sha256 for f in staged}


def stage_model_to_gcs(
    *,
    model_id: str = DEFAULT_GCS_PREFIX,
    repo_id: str = DEFAULT_HF_REPO,
    revision: Optional[str] = None,
    bucket_name: str = DEFAULT_BUCKET,
    gcs_prefix: str = DEFAULT_GCS_PREFIX,
    manifest_path: Optional[Path] = DEFAULT_MANIFEST_PATH,
    work_dir: Optional[Path] = None,
    dry_run: bool = False,
    hf_token: Optional[str] = None,
    bucket: Any = None,
) -> dict[str, Any]:
    """Download *repo_id*, verify SHA-256s, upload to GCS, and record verified digest in weights.json."""
    own_tmp = None
    if work_dir is None:
        own_tmp = tempfile.TemporaryDirectory(prefix="rawchunks-stage-")
        local_dir = Path(own_tmp.name) / model_id
    else:
        local_dir = Path(work_dir) / model_id

    try:
        download_hf_repo(repo_id, local_dir, revision=revision, hf_token=hf_token)
        target_bucket = bucket
        if target_bucket is None and not dry_run:
            from google.cloud import storage

            target_bucket = storage.Client().bucket(bucket_name)
        sha_doc = upload_staged_directory(
            local_dir,
            target_bucket,
            gcs_prefix,
            model_id=model_id,
            repo_url=f"https://huggingface.co/{repo_id}",
            dry_run=dry_run,
        )
        if manifest_path is not None and not dry_run:
            shards = {
                k: v["sha256"]
                for k, v in sha_doc["files"].items()
                if k.endswith((".safetensors", ".bin", ".pth", ".ckpt", ".onnx"))
            }
            update_weights_manifest(
                manifest_path,
                model_id=model_id,
                sha256_hex=sha_doc["sha256"],
                status="verified-gcs",
                shards=shards if len(shards) > 1 else None,
            )
        return sha_doc
    finally:
        if own_tmp is not None:
            own_tmp.cleanup()


def main(argv: Optional[Iterable[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Stage HuggingFace weights (default: acestep-5Hz-lm-4B) to GCS and update weights.json."
    )
    parser.add_argument("--model-id", default=DEFAULT_GCS_PREFIX)
    parser.add_argument("--repo", default=DEFAULT_HF_REPO)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--bucket", default=os.getenv("ACESTEP_GCS_BUCKET", DEFAULT_BUCKET))
    parser.add_argument("--prefix", default=DEFAULT_GCS_PREFIX)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Hash locally without uploading to GCS or mutating manifest.")
    parser.add_argument("--verify-gcs", action="store_true", help="Verify an already-staged GCS prefix instead of uploading.")
    parser.add_argument("--stream-verify", action="store_true", help="Stream live GCS blobs if sha256.json is absent.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.verify_gcs:
        from google.cloud import storage

        bucket = storage.Client().bucket(args.bucket)
        digest, shards = verify_gcs_prefix_digests(bucket, args.prefix, stream_missing=args.stream_verify)
        print(json.dumps({"model_id": args.model_id, "sha256": digest, "shards": shards}, indent=2))
        if not args.dry_run and args.manifest.is_file():
            update_weights_manifest(
                args.manifest,
                model_id=args.model_id,
                sha256_hex=digest,
                status="verified-gcs",
                shards=shards if len(shards) > 1 else None,
            )
        return

    doc = stage_model_to_gcs(
        model_id=args.model_id,
        repo_id=args.repo,
        revision=args.revision,
        bucket_name=args.bucket,
        gcs_prefix=args.prefix,
        manifest_path=args.manifest,
        work_dir=args.work_dir,
        dry_run=args.dry_run,
    )
    print(json.dumps({"model_id": doc["model_id"], "sha256": doc["sha256"], "files": len(doc["files"])}, indent=2))


if __name__ == "__main__":
    main()
