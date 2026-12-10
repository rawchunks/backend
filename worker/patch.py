"""Install reviewed overlays only on the exact pinned ACE-Step source.

This build step validates every source/target before the first write. It is
idempotent on the applied overlay and fails on any unknown upstream edit.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path


def _is_sha256_hex(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value.lower())
    )


def verify_overlay_sync(overlay: Path, manifest: Path, root: Path | None = None) -> int:
    """Validate 100% two-way sync and syntax across overlay/ and source.json without writing."""
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    files_map = expected.get("files")
    if not isinstance(files_map, dict) or not files_map:
        raise RuntimeError(f"Invalid manifest files mapping: {manifest}")

    manifest_keys = set(files_map.keys())
    disk_keys = {
        p.relative_to(overlay).as_posix()
        for p in sorted(overlay.rglob("*.py"))
        if "__pycache__" not in p.parts
    }
    missing_from_manifest = sorted(disk_keys - manifest_keys)
    if missing_from_manifest:
        raise RuntimeError(f"Overlay files unregistered in source.json: {missing_from_manifest}")

    checked = 0
    for relative, source_hash in files_map.items():
        source = overlay / relative
        if not source.is_file():
            raise RuntimeError(f"Missing overlay: {relative}")
        if source_hash is not None and not _is_sha256_hex(source_hash):
            raise RuntimeError(f"Invalid SHA-256 source hash for {relative}: {source_hash!r}")
        data = source.read_bytes()
        compile(data, str(source), "exec")
        if root is not None and root.is_dir():
            target = root / relative
            current = target.read_bytes() if target.exists() else None
            if current != data:
                if source_hash is None:
                    if current is not None:
                        raise RuntimeError(f"Unexpected existing module: {relative}")
                elif current is None or hashlib.sha256(current).hexdigest() != source_hash:
                    raise RuntimeError(f"Pinned upstream source mismatch: {relative}")
        checked += 1
    return checked


def install(root: Path, overlay: Path, manifest: Path, *, dry_run: bool = False):
    if dry_run:
        return verify_overlay_sync(overlay, manifest, root if root.is_dir() else None)
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    updates = []
    for relative, source_hash in expected["files"].items():
        source = overlay / relative
        target = root / relative
        if not source.is_file():
            raise RuntimeError(f"Missing overlay: {relative}")
        data = source.read_bytes()
        current = target.read_bytes() if target.exists() else None
        if current == data:
            continue
        if source_hash is None:
            if current is not None:
                raise RuntimeError(f"Unexpected existing module: {relative}")
        elif current is None or hashlib.sha256(current).hexdigest() != source_hash:
            raise RuntimeError(f"Pinned upstream source mismatch: {relative}")
        compile(data, str(target), "exec")
        updates.append((target, data))
    # Full preflight means a drifting anchor never produces a partial patch.
    for target, data in updates:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".rawchunks-tmp")
        temporary.write_bytes(data)
        os.replace(temporary, target)
    return len(updates)


def _default_path(docker_path: Path, local_name: str) -> Path:
    if docker_path.exists():
        return docker_path
    return Path(__file__).resolve().parent / local_name


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/app/ACE-Step-1.5"))
    parser.add_argument(
        "--overlay",
        type=Path,
        default=_default_path(Path("/tmp/rawchunks-overlay"), "overlay"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=_default_path(Path("/tmp/rawchunks-source.json"), "source.json"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify full overlay sync with source.json and compile all overlays without writing.",
    )
    args = parser.parse_args()
    count = install(args.root, args.overlay, args.manifest, dry_run=args.dry_run)
    if args.dry_run:
        print(f"Verified {count} ACE-Step worker overlays in sync with {args.manifest.name} (dry-run)")
    else:
        print(f"Installed {count} ACE-Step worker overlays")
