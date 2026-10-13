"""Tạo receipt replay CPU cho fixture do nhóm viết."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mkg_rag.data.manifest import load_fixture
from mkg_rag.pipeline import run


def main() -> int:
    """Replay fixture và lưu lineage; không báo benchmark score."""
    source = ROOT / "fixtures/pilot.json"
    config_path = ROOT / "configs/baseline.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    documents, evidence, query = load_fixture(source)
    result = run(query, documents, evidence, config)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    result["lineage"] = {
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "fixture_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "code_revision": revision.stdout.strip() if revision.returncode == 0 else "UNCOMMITTED",
        "evaluation_role": "contract_replay",
        "gold_status": "fixture_only",
        "seed": 0,
        "resource": "CPU; training/inference NOT_RUN",
    }
    target = ROOT / "artifacts/fixture-result.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Fixture replay: PASS; artifact=artifacts/fixture-result.json; generation=NOT_RUN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
