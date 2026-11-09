"""Deterministic identities and immutable blob storage."""

import hashlib
import json
from pathlib import Path


def stable_id(prefix: str, *parts: object) -> str:
    """Create a deterministic ID without ambiguous field separators."""
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return prefix + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _store(root: Path, data: bytes, suffix: str) -> str:
    digest = hashlib.sha256(data).hexdigest()
    path = root / "blobs" / digest[:2] / (digest + suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data:
        raise ValueError("CONTENT_ADDRESS_COLLISION")
    if not path.exists():
        path.write_bytes(data)
    return path.relative_to(root).as_posix()
