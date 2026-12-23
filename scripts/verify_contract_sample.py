"""Tạo dữ liệu tổng hợp và kiểm các CLI ingest, loader và scorer trên CPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SourceCode"))

from _section_ingest_fixture import _doc_with_asset, _make_jpeg_bytes, _make_mpo_bytes
from verify_image_handoff import require, sha256
from verify_system_paths_integrity import require_canonical_input


def write_json(path: Path, value: object) -> None:
    path.write_bytes((json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))


def run_cli(args: list[str], trace: list[dict], *, reject: str | None = None) -> None:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "SourceCode"), PYTHONIOENCODING="utf-8",
               PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, encoding="utf-8",
                            capture_output=True, timeout=60)
    if reject:
        require(result.returncode != 0 and reject in result.stderr,
                f"NEGATIVE_CONTROL_FAILED {args[0]} {reject}")
    else:
        require(result.returncode == 0, result.stderr.strip())
    trace.append({
        "entrypoint": " ".join(args[:2]) if args[0] == "-m" else args[0],
        "exit_code": result.returncode,
        "expected_rejection": reject,
        "runtime_warning": "RuntimeWarning" in result.stderr,
    })


def _verify_scoring_contract(root, trace, bundle, canonical, manifest_hash):
    """Kiểm tra chấm điểm và từ chối dự đoán trùng."""
    inference = root / "inference"
    evaluator = root / "evaluator"
    inference.mkdir()
    evaluator.mkdir()
    qid = "fixture-1"
    write_json(inference / "queries.jsonl", {"query_id": qid, "question": "Địa danh mẫu là gì?"})
    write_json(inference / "splits.json", {"query_ids": {"validation": [qid]}})
    write_json(evaluator / "answer_refs.jsonl", {"query_id": qid, "answer": "Huế"})
    write_json(evaluator / "scope.json", {
        "source_revision": "synthetic-fixture",
        "queries_sha256": sha256(inference / "queries.jsonl"),
        "splits_sha256": sha256(inference / "splits.json"),
    })
    write_json(evaluator / "FILES.json", {"files": [
        {"file": name, "sha256": sha256(evaluator / name)} for name in ("answer_refs.jsonl", "scope.json")
    ]})
    predictions = root / "predictions.jsonl"
    write_json(predictions, {"query_id": qid, "prediction": "Huế.", "abstained": False})
    score_cli = ["scripts/score_vqa.py", "--inference", str(inference), "--evaluator", str(evaluator),
                 "--split", "validation"]
    scores = root / "scores"
    run_cli([*score_cli, "--run", f"fixture={predictions}", "--out", str(scores)], trace)
    metrics = json.loads((scores / "summary.json").read_bytes())["runs"]["fixture"]
    require(metrics["em"] == metrics["token_f1"] == metrics["n"] == 1, "FIXTURE_SCORE_DRIFT")
    duplicate = root / "duplicate.jsonl"
    duplicate.write_bytes(predictions.read_bytes() * 2)
    bad_scores = root / "bad-scores"
    run_cli([*score_cli, "--run", f"fixture={duplicate}", "--out", str(bad_scores)], trace,
            reject="invalid or duplicate query_id")
    require(not bad_scores.exists() and require_canonical_input(bundle, sha256(canonical)) == manifest_hash,
            "NEGATIVE_CONTROL_CHANGED_POSITIVE_STATE")
    return metrics

def _verify_ingest_contract(root, trace):
    """Thử bản đủ byte, bản metadata và lỗi đầu vào."""
    source = _make_mpo_bytes(64, 48, orientation=6)
    rgb = _make_jpeg_bytes(24, 32)
    asset_root = root / "assets"
    asset_root.mkdir()
    (asset_root / "source.jpg").write_bytes(source)
    (asset_root / "rgb.jpg").write_bytes(rgb)
    doc = _doc_with_asset("doc:" + "2" * 64, "source.jpg", source, "image/jpeg", 48, 64,
                          derived_path="rgb.jpg", derived_sha256=hashlib.sha256(rgb).hexdigest(),
                          derived_kind="RGB_DERIVATIVE")
    canonical = root / "canonical.jsonl"
    write_json(canonical, doc)
    bundle = root / "bundle"
    ingest = ["-m", "preprocessing.section_ingest", "--input", str(canonical)]
    run_cli([*ingest, "--asset-root", str(asset_root), "--out", str(bundle),
             "--input-sha256", sha256(canonical), "--ingest-mode", "byte_verified"], trace)
    manifest_hash = require_canonical_input(bundle, sha256(canonical))
    manifest = json.loads((bundle / "MANIFEST.json").read_bytes())
    for field in ("mpo_normalized", "exif_transposed", "derived_rgb_verified"):
        require(manifest["asset_verification_summary"][f"{field}_unique_assets"] == 1, "FIXTURE_COUNTER_DRIFT")
    loader = ["-m", "preprocessing.section_ingest.load", "--verify-only", "--require-byte-verified"]
    run_cli([*loader, "--bundle", str(bundle), "--manifest-sha256", manifest_hash], trace)

    try:
        require_canonical_input(bundle, "0" * 64)
    except ValueError as exc:
        require(str(exc) == "BUNDLE_CANONICAL_INPUT_MISMATCH", "WRONG_CANONICAL_MISMATCH")
    else:
        raise ValueError("FOREIGN_CANONICAL_ACCEPTED")
    metadata = root / "metadata-only"
    run_cli([*ingest, "--out", str(metadata), "--ingest-mode", "metadata_only"], trace)
    run_cli([*loader, "--bundle", str(metadata)], trace, reject="METADATA_ONLY_BUNDLE_REQUIRES_REMOTE_BYTES")
    wrong_out = root / "bad-ingest"
    run_cli([*ingest, "--asset-root", str(asset_root), "--out", str(wrong_out),
             "--input-sha256", "0" * 64], trace, reject="INPUT_HASH_MISMATCH")
    require(not (wrong_out / "READY").exists(), "INVALID_INPUT_PUBLISHED")
    run_cli([*loader, "--bundle", str(bundle), "--manifest-sha256", "0" * 64], trace,
            reject="MANIFEST_HASH_MISMATCH")
    return canonical, bundle, manifest_hash, manifest

def verify(root: Path) -> None:
    root = root.resolve()
    root.mkdir(parents=True)
    trace: list[dict] = []
    canonical, bundle, manifest_hash, manifest = _verify_ingest_contract(root, trace)

    metrics = _verify_scoring_contract(root, trace, bundle, canonical, manifest_hash)

    sources = (
        "scripts/verify_contract_sample.py", "scripts/verify_system_paths_integrity.py",
        "scripts/score_vqa.py", "scripts/_section_ingest_fixture.py",
        "SourceCode/preprocessing/section_ingest/__main__.py",
        "SourceCode/preprocessing/section_ingest/assets.py", "SourceCode/preprocessing/section_ingest/load.py",
    )
    write_json(root / "trace.json", {
        "verdict": "PASS_SYNTHETIC_CONSUMER_CHAIN",
        "evidence_class": "SYNTHETIC_CPU_FIXTURE",
        "python": sys.version.split()[0], "source_sha256": {path: sha256(ROOT / path) for path in sources},
        "canonical_sha256": sha256(canonical), "bundle_manifest_sha256": manifest_hash,
        "bundle_counts": manifest["counts"], "fixture_metrics": metrics, "commands": trace,
        "audit_coverage_matrix": {
            "EXERCISED_PASS": ["ingest_mpo_exif_rgb", "loader_manifest_and_admission_guards",
                               "scorer_positive_and_duplicate_rejection", "canonical_binding_reject"],
            "STATIC_READ_ONLY": ["fixture_scope_and_score_config"],
            "UNSCANNED_OR_SKIPPED_BRANCHES": ["psql", "real_data_admission", "gpu", "model_gain"],
        },
        "backlog_p0_p1_remaining": ["P0_FULL_CANONICAL_AND_RIGHTS", "P1_SQL_REPLAY_AND_DENSE_RESUME"],
    })
    print(f"PASS_SYNTHETIC_CONSUMER_CHAIN {manifest_hash}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Thư mục đầu ra mới")
    verify(parser.parse_args().out)
