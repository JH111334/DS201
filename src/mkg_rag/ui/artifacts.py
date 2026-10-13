"""Đọc artifact fixture có hash; UI không gọi pipeline hoặc model."""

import hashlib
import json
from pathlib import Path


def load_artifact(path: Path) -> tuple[dict[str, object], str]:
    """Chặn artifact thiếu version/evidence hoặc gán nhầm measured."""
    raw = path.read_bytes()
    payload = json.loads(raw)
    if payload.get("schema_version") != "fixture-result-v1" or payload.get("evidence_class") != "synthetic_fixture":
        raise ValueError("Artifact không hợp fixture contract")
    return payload, hashlib.sha256(raw).hexdigest()
