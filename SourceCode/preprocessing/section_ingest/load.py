"""Kiểm bundle và nạp các bảng nguồn bằng psql."""

import argparse
import json
import subprocess
from pathlib import Path

from .__main__ import TABLE_KEYS, file_sha


def verify_bundle(
    bundle: Path,
    expected_sha256: str | None = None,
    *,
    require_byte_verified: bool = False,
) -> dict:
    """Kiểm manifest, loader, dữ liệu và blob trước khi nạp."""
    bundle = bundle.resolve(strict=True)
    if not (bundle / "READY").is_file() or (bundle / "FAILED").exists():
        raise ValueError("BUNDLE_NOT_READY")
    manifest_path = bundle / "MANIFEST.json"
    if manifest_path.is_symlink():
        raise ValueError("INVALID_MANIFEST_PATH")
    if expected_sha256 is not None and file_sha(manifest_path) != expected_sha256:
        raise ValueError("MANIFEST_HASH_MISMATCH")
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["schema_version"] != "semeval-v2.2":
        raise ValueError("SOURCE_SCHEMA_MISMATCH")
    ingest_mode = manifest.get("ingest_mode", "byte_verified")
    if ingest_mode not in ("byte_verified", "metadata_only"):
        raise ValueError(f"INVALID_INGEST_MODE: {ingest_mode!r}")
    if require_byte_verified and ingest_mode != "byte_verified":
        raise ValueError("METADATA_ONLY_BUNDLE_REQUIRES_REMOTE_BYTES")
    counts, files = manifest["counts"], manifest["files"]
    if (set(counts) != set(TABLE_KEYS) or
            any(type(n) is not int or n < 0 for n in counts.values()) or
            not counts["documents"]):
        raise ValueError("INVALID_BUNDLE_COUNTS")
    required = {"load_semeval.sql"}
    for table, count in counts.items():
        if count:
            required.add(f"{table}.jsonl")
            if table != "holds":
                required.add(f"{table}.csv")
    if not required <= files.keys():
        raise ValueError("MISSING_BUNDLE_FILES")
    for name, info in files.items():
        relative = Path(name)
        path = (bundle / relative).resolve()
        if (relative.anchor or ".." in relative.parts or
                not path.is_relative_to(bundle) or not path.is_file()):
            raise ValueError(f"INVALID_BUNDLE_PATH {name}")
        if path.stat().st_size != info["bytes"] or file_sha(path) != info["sha256"]:
            raise ValueError(f"BUNDLE_HASH_MISMATCH {name}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--require-byte-verified", action="store_true")
    args = parser.parse_args()
    counts = verify_bundle(
        args.bundle,
        args.manifest_sha256,
        require_byte_verified=args.require_byte_verified,
    )
    if not args.verify_only:
        subprocess.run(
            ["psql", "-X", "-w", "-v", "ON_ERROR_STOP=1", "-f", "load_semeval.sql"],
            cwd=args.bundle.resolve(), check=True,
        )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
