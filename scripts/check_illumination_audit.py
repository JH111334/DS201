"""System Illumination (04/05) continuous canary and mismatch audit for DS201 ingest."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "SourceCode"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocessing.data_processor import DataProcessor, _read_jsonl
from preprocessing.section_ingest.__main__ import export_bundle
from preprocessing.section_ingest.load import verify_bundle


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_illumination_audit(package_dir: Path, out_artifact: Path) -> dict[str, object]:
    """Execute continuous end-to-end consumer canary and evaluate G0-G4 gates."""
    processor = DataProcessor()

    # G0: Source & effective contract lock
    source_files = [
        ROOT_DIR / "SourceCode" / "preprocessing" / "data_processor.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "wiki_ingest_contracts.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "section_ingest" / "_crawler_schema.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "section_ingest" / "mapping.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "section_ingest" / "assets.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "section_ingest" / "__main__.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "section_ingest" / "load.py",
    ]
    source_hashes = {str(p.relative_to(ROOT_DIR).as_posix()): _file_sha256(p) for p in source_files}

    # G1 & G4: Continuous consumer canary across metadata -> canonical ingest -> bundle -> reader
    with tempfile.TemporaryDirectory() as tmp:
        bundle_dir = Path(tmp) / "canonical_bundle"
        report = processor.audit_and_ingest_metadata_package(
            package_dir,
            bundle_out_dir=bundle_dir,
            asset_root=None,
            verify_sha256sums=True,
        )

        # Mismatch checks on real output rows
        docs_out = _read_jsonl(bundle_dir / "documents.jsonl")
        assets_out = _read_jsonl(bundle_dir / "image_assets.jsonl")
        holds_out = _read_jsonl(bundle_dir / "holds.jsonl")
        manifest_out = json.loads((bundle_dir / "MANIFEST.json").read_text(encoding="utf-8"))

        doc_id_preserves_source = all(
            d["doc_id"] == d["metadata"]["source_doc_id"] and d["doc_id"].startswith("doc:")
            for d in docs_out
        )
        asset_id_canonical_prefix = all(a["asset_id"] == f"sha256:{a['sha256']}" for a in assets_out)
        untyped_captured = any(h["reason"] == "UNTYPED_IMAGE_MISSING_SCHEMA_FIELDS" for h in holds_out)

        # Negative gate check: metadata_only bundle MUST fail when require_byte_verified=True
        byte_gate_enforced = False
        try:
            verify_bundle(bundle_dir, require_byte_verified=True)
        except ValueError as exc:
            byte_gate_enforced = "METADATA_ONLY_BUNDLE_REQUIRES_REMOTE_BYTES" in str(exc)

        # Check mKG v6 reader compatibility on real vicultural_kb_wiki_all.jsonl
        canon_corpus_dir = Path(tmp) / "mkg_probe"
        canon_corpus_dir.mkdir(parents=True)
        (canon_corpus_dir / "documents.jsonl").write_bytes((bundle_dir / "documents.jsonl").read_bytes())
        (canon_corpus_dir / "text_units.jsonl").write_bytes((bundle_dir / "text_units.jsonl").read_bytes())
        (canon_corpus_dir / "image_assets.jsonl").write_bytes((bundle_dir / "image_assets.jsonl").read_bytes())
        mkg_dir = canon_corpus_dir / "mkg"
        mkg_dir.mkdir()
        src_mkg = package_dir / "04_mkg_export" / "vicultural_kb_wiki_all.jsonl"
        (mkg_dir / "vicultural_kb_wiki_all.jsonl").write_bytes(src_mkg.read_bytes())
        pipeline = processor.load_ds201_full_corpus(canon_corpus_dir)
        mkg_units_loaded = any(u.unit_id.startswith("mkg_") for u in pipeline.text_units)

        # Negative control: conflicting revision under same doc_id must fail-closed
        first_doc = json.loads((package_dir / "03_normalized" / "canonical_docs.jsonl").read_text(encoding="utf-8").splitlines()[0])
        conflict_doc = json.loads(json.dumps(first_doc))
        conflict_doc["revision_id"] = int(conflict_doc.get("revision_id") or 1) + 1
        conflict_doc["title"] = conflict_doc["title"] + " [CONFLICT]"
        conflict_in = Path(tmp) / "conflict_canon.jsonl"
        conflict_in.write_text(json.dumps(first_doc) + "\n" + json.dumps(conflict_doc) + "\n", encoding="utf-8")
        conflict_blocked = False
        try:
            export_bundle(conflict_in, None, Path(tmp) / "conflict_out", ingest_mode="metadata_only")
        except ValueError as exc:
            conflict_blocked = "CONFLICTING_DUPLICATE_ROW" in str(exc)

    checks = {
        "doc_id_preserves_source_exact": doc_id_preserves_source,
        "asset_id_canonical_sha256_prefix": asset_id_canonical_prefix,
        "untyped_image_assets_routed_to_holds": untyped_captured,
        "metadata_only_cannot_falsify_byte_verified": byte_gate_enforced,
        "mkg_v6_section_texts_ingested": mkg_units_loaded,
        "conflicting_revision_same_doc_id_blocked": conflict_blocked,
        "sha256sums_zero_mismatch": len(report.sha256sums_mismatches) == 0,
        "zero_orphan_foreign_keys": len(report.orphan_fk_links) == 0,
    }

    gates = {
        "G0_SETUP_CONTRACT": "PASS" if report.sha256sums_mismatches == () and len(source_hashes) == 7 else "HOLD_CONTRACT",
        "G1_IMPLEMENTATION_INTEGRATION": "PASS" if all(checks.values()) else "HOLD_INTEGRATION",
        "G2_DATA_ADMISSION": "HOLD_REMOTE_70GB_BYTES_METADATA_ONLY_VERIFIED",
        "G3_EFFECT_AUTHORIZATION": "PASS_LOCAL_READ_WRITE_ONLY_NO_EXTERNAL_PUSH",
        "G4_MEASUREMENT": "PASS_SCOPED_METADATA" if report.passed and all(checks.values()) else "HOLD_RELEASE",
    }

    audit_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "package_release": report.source_release,
        "evidence_tier": report.verification_tier,
        "denominator": {
            "total_documents": report.total_documents,
            "distinct_doc_ids": report.distinct_doc_ids,
            "unique_pages": report.unique_pages,
            "valid_multi_revision_pages": list(report.valid_multi_revision_pages),
            "image_manifest_rows": report.image_manifest_rows,
            "unique_assets": report.unique_assets,
            "document_image_links": report.document_image_links,
            "shared_assets_count": report.shared_assets_count,
            "canonical_bundle_counts": report.canonical_bundle_counts,
            "bundle_ingest_mode": manifest_out.get("ingest_mode"),
            "holds_total_in_bundle": len(holds_out),
        },
        "checks": checks,
        "gates": gates,
        "source_sha256": source_hashes,
        "verdict": "PASS_PATCH_SCOPED" if all(checks.values()) and report.passed else "FAIL",
    }

    out_artifact.parent.mkdir(parents=True, exist_ok=True)
    out_artifact.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit_payload


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=ROOT_DIR / "data" / "metadata_intake")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "Receipts" / "illumination_ingest_audit.json")
    args = parser.parse_args()
    result = run_illumination_audit(args.package_dir, args.out)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["verdict"] == "PASS_PATCH_SCOPED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
