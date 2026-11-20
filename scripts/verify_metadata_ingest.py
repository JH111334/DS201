"""Verify preprocessing, data management, and canonical ingest against real metadata package and fixtures."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "SourceCode"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocessing.data_processor import (
    DataProcessor,
    _classify_manifest_image_hold,
    _read_jsonl,
)


def verify_fixtures(processor: DataProcessor, package_dir: Path) -> dict[str, dict[str, object]]:
    """Run deterministic negative/boundary verification against partner fixtures."""
    fixtures_dir = package_dir / "fixtures"
    results: dict[str, dict[str, object]] = {}

    conflict_path = fixtures_dir / "conflicting_revision" / "crawl_manifest.jsonl"
    if conflict_path.is_file():
        audit = processor.audit_document_manifests(conflict_path)
        results["conflicting_revision"] = {
            "detected": len(audit["conflicting_revisions"]) > 0,
            "count": len(audit["conflicting_revisions"]),
            "status": "PASS" if len(audit["conflicting_revisions"]) == 1 else "FAIL",
        }

    missing_path = fixtures_dir / "missing_doc_id" / "crawl_manifest.jsonl"
    if missing_path.is_file():
        audit = processor.audit_document_manifests(missing_path)
        results["missing_doc_id"] = {
            "missing_rows": audit["missing_doc_id_rows"],
            "status": "PASS" if audit["missing_doc_id_rows"] >= 1 else "FAIL",
        }

    matching_path = fixtures_dir / "matching_status" / "sources.jsonl"
    if matching_path.is_file():
        audit = processor.audit_document_manifests(matching_path)
        counts = audit["matching_status_counts"]
        ok = counts.get("REDIRECT_MATCH", 0) >= 1 and counts.get("AMBIGUOUS_MATCH", 0) >= 1
        results["matching_status"] = {
            "matching_status_counts": counts,
            "status": "PASS" if ok else "FAIL",
        }

    holds_path = fixtures_dir / "image_holds" / "images.jsonl"
    if holds_path.is_file():
        classified = {
            row["fixture_case"]: _classify_manifest_image_hold(row)
            for row in _read_jsonl(holds_path)
        }
        expected_cases = {
            "zero_byte": "ZERO_BYTE_IMAGE",
            "download_failed": "DOWNLOAD_FAILED",
            "invalid_image": "INVALID_IMAGE",
            "sha1_mismatch": "COMMONS_SHA1_MISMATCH",
            "unknown_license": "RIGHTS_HOLD_OR_UNKNOWN_LICENSE",
            "rights_review_required": "RIGHTS_HOLD_OR_UNKNOWN_LICENSE",
        }
        ok = all(classified.get(k) == v for k, v in expected_cases.items())
        results["image_holds"] = {
            "classified": classified,
            "status": "PASS" if ok else "FAIL",
        }

    return results


def main() -> int:
    default_pkg = ROOT_DIR / "data" / "metadata_intake"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=default_pkg)
    parser.add_argument("--asset-root", type=Path, default=None)
    parser.add_argument("--keep-manifest-out", type=Path, default=None)
    parser.add_argument("--out-report", type=Path, default=None)
    args = parser.parse_args()

    processor = DataProcessor()
    with tempfile.TemporaryDirectory() as tmp_dir:
        bundle_dir = Path(tmp_dir) / "canonical_bundle"
        report = processor.audit_and_ingest_metadata_package(
            args.package_dir,
            bundle_out_dir=bundle_dir,
            asset_root=args.asset_root,
            verify_sha256sums=True,
        )
        if args.keep_manifest_out is not None and (bundle_dir / "MANIFEST.json").is_file():
            args.keep_manifest_out.parent.mkdir(parents=True, exist_ok=True)
            args.keep_manifest_out.write_bytes((bundle_dir / "MANIFEST.json").read_bytes())
        fixture_results = verify_fixtures(processor, args.package_dir)

    validation_ref_path = args.package_dir / "VALIDATION.json"
    parity_checks: dict[str, bool] = {}
    if validation_ref_path.is_file():
        ref_counts = json.loads(validation_ref_path.read_text(encoding="utf-8")).get("counts", {})
        parity_checks = {
            "documents_match": report.total_documents == ref_counts.get("documents"),
            "distinct_doc_ids_match": report.distinct_doc_ids == ref_counts.get("distinct_doc_ids"),
            "unique_pages_match": report.unique_pages == ref_counts.get("unique_pages"),
            "conflicting_revisions_zero": len(report.conflicting_revisions) == ref_counts.get("conflicting_revision_count", 0),
            "unique_assets_match": report.unique_assets == ref_counts.get("unique_assets"),
            "image_manifest_rows_match": report.image_manifest_rows == ref_counts.get("image_manifest_rows"),
            "document_image_links_match": report.document_image_links == ref_counts.get("document_image_links"),
            "shared_assets_match": report.shared_assets_count == ref_counts.get("assets_linked_to_multiple_docs"),
            "mapped_mkg_urls_match": report.mapped_mkg_urls == ref_counts.get("mapped_mkg_urls"),
            "canonical_sample_docs_match": report.canonical_bundle_counts.get("documents") == ref_counts.get("canonical_sample_docs"),
            "mkg_sample_docs_match": report.mkg_export_rows == ref_counts.get("mkg_sample_docs"),
        }

    if args.asset_root is not None:
        parity_checks["byte_verified_bundle_active"] = report.ingest_mode == "byte_verified"
        if (args.asset_root / "SHA256SUMS.txt").is_file():
            parity_checks["asset_sha256sums_zero_mismatch"] = (
                len(report.asset_sha256sums_mismatches) == 0 and report.asset_sha256sums_verified > 0
            )

    all_fixtures_pass = all(v.get("status") == "PASS" for v in fixture_results.values())
    all_parity_pass = all(parity_checks.values()) if parity_checks else True
    overall_pass = report.passed and all_fixtures_pass and all_parity_pass

    if not overall_pass:
        overall_status = "FAIL"
    elif report.ingest_mode == "metadata_only":
        overall_status = "PASS_METADATA_SCOPE"
    elif report.canonical_bundle_counts.get("documents") == report.total_documents:
        overall_status = "PASS_BYTE_VERIFIED_FULL_CORPUS"
    else:
        overall_status = "PASS_BYTE_VERIFIED_SAMPLE_SCOPE"

    payload = {
        "overall_status": overall_status,
        "report": asdict(report),
        "parity_checks": parity_checks,
        "fixture_results": fixture_results,
    }
    if args.out_report is not None:
        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        args.out_report.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
