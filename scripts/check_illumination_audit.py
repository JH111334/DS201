"""System Illumination (04/05) continuous canary and mismatch audit for DS201 ingest."""

from __future__ import annotations

import argparse
import hashlib
import io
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


def _build_jpeg_bytes(width: int, height: int, orientation: int | None = None) -> bytes:
    from PIL import Image

    im = Image.new("RGB", (width, height), (32, 64, 96))
    buf = io.BytesIO()
    if orientation is not None:
        exif = Image.Exif()
        exif[274] = orientation
        im.save(buf, format="JPEG", exif=exif.tobytes())
    else:
        im.save(buf, format="JPEG")
    return buf.getvalue()


def _make_synthetic_single_doc(
    base_doc: dict[str, object],
    *,
    doc_id: str,
    width: int,
    height: int,
    data: bytes,
    local_rel_path: str,
    asset_root: Path,
    derived_rel_path: str | None = None,
    derived_sha: str | None = None,
) -> Path:
    img_path = asset_root / local_rel_path
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(data)
    img_sha = hashlib.sha256(data).hexdigest()

    synth_doc = json.loads(json.dumps(base_doc))
    synth_doc["doc_id"] = doc_id
    synth_doc["sections"] = [
        {
            "index": 0,
            "section_id": "sec_000",
            "title": "Test",
            "text": "Sample paragraph.",
            "blocks": [
                {
                    "block_id": "blk_p0",
                    "block_type": "paragraph",
                    "block_order": 0,
                    "paragraph_id": "p0",
                    "text": "Sample paragraph.",
                },
                {
                    "block_id": "blk_i0",
                    "block_type": "image",
                    "block_order": 1,
                    "image_id": "occ_0",
                    "association_type": "section_level",
                    "association_evidence": "ARTICLE_DOM_BLOCK",
                    "associated_section_id": "sec_000",
                },
            ],
        }
    ]
    asset_entry: dict[str, object] = {
        "image_id": "occ_0",
        "sha256": img_sha,
        "local_path": local_rel_path,
        "filename": Path(local_rel_path).name,
        "original_url": "https://upload.wikimedia.org/synthetic.jpg",
        "file_page_url": "https://commons.wikimedia.org/wiki/File:Synthetic.jpg",
        "download_url": "https://upload.wikimedia.org/synthetic.jpg",
        "mime_type": "image/jpeg",
        "width": width,
        "height": height,
        "file_size_bytes": len(data),
        "association_type": "section_level",
        "association_evidence": "ARTICLE_DOM_BLOCK",
        "associated_paragraph_id": None,
        "associated_section_id": "sec_000",
        "rights_status": "LICENSE_VERIFIED",
        "license_review_required": False,
        "sha1_mismatch": False,
    }
    if derived_rel_path is not None and derived_sha is not None:
        asset_entry["derived_path"] = derived_rel_path
        asset_entry["derived_sha256"] = derived_sha
        asset_entry["derived_kind"] = "RGB_DERIVATIVE"
    synth_doc["image_assets"] = [asset_entry]
    synth_doc["untyped_image_assets"] = []
    synth_doc["supplemental_references"] = []
    out_jsonl = asset_root / f"{doc_id.replace(':', '_')}.jsonl"
    out_jsonl.write_text(json.dumps(synth_doc) + "\n", encoding="utf-8")
    return out_jsonl


def _verify_foreign_keys(doc_images_out, valid_doc_ids, valid_sections, assets_by_id, blocks_by_key):
    """Đối chiếu mã tài liệu, mục và khối ảnh."""
    fk_exact = True
    for occ in doc_images_out:
        did = occ["doc_id"]
        sec_key = occ["section_key"]
        blk_id = occ["source_block_id"]
        aid = occ["asset_id"]
        if did not in valid_doc_ids or (did, sec_key) not in valid_sections or aid not in assets_by_id:
            fk_exact = False
            break
        blk = blocks_by_key.get((did, blk_id))
        if blk is None or blk["block_type"] != "image" or blk["section_key"] != sec_key:
            fk_exact = False
            break
    return fk_exact

def _check_media_summary(doc_images_out, assets_by_id, manifest_out, assets_out, docs_out, total_documents):
    """Đếm lại các biến đổi ảnh từ từng lần xuất hiện."""
    source_vs_derived_ok = True
    deriv_occ = 0
    deriv_assets: set[str] = set()
    mpo_occ = 0
    mpo_assets: set[str] = set()
    exif_occ = 0
    exif_assets: set[str] = set()
    byte_occ = 0
    for occ in doc_images_out:
        meta = occ.get("metadata") or {}
        if meta.get("verification_tier") == "BYTES_VERIFIED":
            byte_occ += 1
        aid = occ["asset_id"]
        src_media = meta.get("source_media") or {}
        asset_row = assets_by_id.get(aid, {})
        if src_media.get("sha256") != asset_row.get("sha256"):
            source_vs_derived_ok = False
        if src_media.get("mpo_normalized"):
            mpo_occ += 1
            mpo_assets.add(aid)
        if src_media.get("exif_transposed"):
            exif_occ += 1
            exif_assets.add(aid)
        deriv = meta.get("normalized_derivative")
        if deriv is not None:
            if not deriv.get("verified") or deriv.get("derived_sha256") == asset_row.get("sha256"):
                source_vs_derived_ok = False
            deriv_occ += 1
            deriv_assets.add(aid)

    summary = manifest_out.get("asset_verification_summary") or {}
    recomputed_ok = (
        summary.get("byte_verified_occurrences") == byte_occ == len(doc_images_out) > 0
        and summary.get("unique_verified_assets") == len(assets_out) > 0
        and summary.get("mpo_normalized_occurrences") == mpo_occ
        and summary.get("mpo_normalized_unique_assets") == len(mpo_assets)
        and summary.get("exif_transposed_occurrences") == exif_occ
        and summary.get("exif_transposed_unique_assets") == len(exif_assets)
        and summary.get("derived_rgb_verified_occurrences") == deriv_occ
        and summary.get("derived_rgb_verified_unique_assets") == len(deriv_assets)
    )
    if len(docs_out) == 40 and total_documents >= 40:
        recomputed_ok = recomputed_ok and len(mpo_assets) > 0 and len(exif_assets) > 0 and len(deriv_assets) > 0
    return source_vs_derived_ok, recomputed_ok

def _verify_byte_bundle_integrity(
    bundle_dir: Path,
    manifest_out: dict[str, object],
    doc_images_out: list[dict[str, object]],
    assets_out: list[dict[str, object]],
    total_documents: int,
) -> dict[str, bool]:
    docs_out = _read_jsonl(bundle_dir / "documents.jsonl")
    sections_out = _read_jsonl(bundle_dir / "document_sections.jsonl")
    blocks_out = _read_jsonl(bundle_dir / "document_blocks.jsonl")

    strict_gate_passed = verify_bundle(bundle_dir, require_byte_verified=True) == manifest_out["counts"]

    valid_sections = {(s["doc_id"], s["section_key"]) for s in sections_out}
    blocks_by_key = {(b["doc_id"], b["block_id"]): b for b in blocks_out}
    assets_by_id = {a["asset_id"]: a for a in assets_out}
    valid_doc_ids = {d["doc_id"] for d in docs_out}

    fk_exact = _verify_foreign_keys(
        doc_images_out,
        valid_doc_ids,
        valid_sections,
        assets_by_id,
        blocks_by_key,
    )

    blob_bytes_match = True
    for a in assets_out:
        blob_rel = str(a["blob_uri"])
        blob_path = (bundle_dir / blob_rel).resolve()
        if not blob_path.is_relative_to(bundle_dir.resolve()) or not blob_path.is_file():
            blob_bytes_match = False
            break
        if hashlib.sha256(blob_path.read_bytes()).hexdigest() != a["sha256"]:
            blob_bytes_match = False
            break

    source_vs_derived_ok, recomputed_ok = _check_media_summary(
        doc_images_out,
        assets_by_id,
        manifest_out,
        assets_out,
        docs_out,
        total_documents,
    )

    return {
        "byte_verified_bundle_passes_strict_gate": strict_gate_passed,
        "image_section_block_fk_exact": fk_exact,
        "blob_bytes_match_image_assets_sha256": blob_bytes_match,
        "source_vs_derived_distinction_preserved": source_vs_derived_ok,
        "telemetry_liveness_nonzero_and_consistent": recomputed_ok,
    }


def _build_audit_coverage_matrix(checks, asset_root):
    audit_coverage_matrix = {
        "EXERCISED_PASS": sorted(k for k, v in checks.items() if v),
        "STATIC_READ_ONLY": [
            "Documents/Foundation/Schema/schema.sql",
            "config/image_policy.yaml",
        ],
        "UNSCANNED_OR_SKIPPED_BRANCHES": (
            [
                "full_canonical_1381_ingest_not_exercised",
                "postgresql_psql_execution_not_run_in_python_audit",
            ]
            if asset_root is not None
            else [
                "byte_verified_local_asset_decode",
                "postgresql_psql_execution_not_run_in_python_audit",
            ]
        ),
    }
    return audit_coverage_matrix


def _write_audit_report(
    *,
    report,
    manifest_out,
    holds_out,
    checks,
    gates,
    audit_coverage_matrix,
    source_hashes,
    verdict,
    out_artifact,
):
    """Ghi kết luận cùng phạm vi dữ liệu đã kiểm tra."""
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
            "asset_sha256sums_verified": report.asset_sha256sums_verified,
            "canonical_bundle_counts": report.canonical_bundle_counts,
            "bundle_ingest_mode": manifest_out.get("ingest_mode"),
            "holds_total_in_bundle": len(holds_out),
            "asset_verification_summary": manifest_out.get("asset_verification_summary", {}),
        },
        "checks": checks,
        "gates": gates,
        "audit_coverage_matrix": audit_coverage_matrix,
        "source_sha256": source_hashes,
        "verdict": verdict,
    }

    out_artifact.parent.mkdir(parents=True, exist_ok=True)
    out_artifact.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit_payload

def _read_audit_tables(bundle_dir):
    """Đọc các bảng vừa xuất và đối chiếu định danh nguồn."""
    docs_out = _read_jsonl(bundle_dir / "documents.jsonl")
    assets_out = _read_jsonl(bundle_dir / "image_assets.jsonl")
    doc_images_out = _read_jsonl(bundle_dir / "document_images.jsonl")
    holds_out = _read_jsonl(bundle_dir / "holds.jsonl")
    manifest_out = json.loads((bundle_dir / "MANIFEST.json").read_text(encoding="utf-8"))

    doc_id_preserves_source = all(
        d["doc_id"] == d["metadata"]["source_doc_id"] and d["doc_id"].startswith("doc:")
        for d in docs_out
    )
    asset_id_canonical_prefix = all(a["asset_id"] == f"sha256:{a['sha256']}" for a in assets_out)
    untyped_captured = any(h["reason"] == "UNTYPED_IMAGE_MISSING_SCHEMA_FIELDS" for h in holds_out)
    return assets_out, doc_images_out, manifest_out, holds_out, doc_id_preserves_source, asset_id_canonical_prefix, untyped_captured

def _audit_verdict(checks, report, asset_root, source_hashes):
    """Tách kết luận kiểm tra metadata và kết luận theo byte."""
    all_checks_pass = all(checks.values()) and report.passed
    if asset_root is None:
        g2_gate = "HOLD_REMOTE_70GB_BYTES_METADATA_ONLY_VERIFIED"
        g4_gate = "PASS_SCOPED_METADATA" if all_checks_pass else "HOLD_RELEASE"
        verdict = "PASS_PATCH_SCOPED" if all_checks_pass else "FAIL"
    else:
        full_corpus = report.canonical_bundle_counts.get("documents") == report.total_documents
        g2_gate = "PASS_FULL_CORPUS_BYTE_VERIFIED" if full_corpus else "PASS_40DOCS_BYTE_VERIFIED__HOLD_FULL_CANONICAL_INGEST"
        g4_gate = (
            ("PASS_SCOPED_FULL_CORPUS_BYTE_VERIFIED" if full_corpus else "PASS_SCOPED_40DOCS_BYTE_VERIFIED")
            if all_checks_pass
            else "HOLD_RELEASE"
        )
        verdict = (
            ("PASS_FULL_CORPUS_BYTE_VERIFIED" if full_corpus else "PASS_40DOCS_BYTE_VERIFIED")
            if all_checks_pass
            else "FAIL"
        )

    gates = {
        "G0_SETUP_CONTRACT": (
            "PASS"
            if not report.sha256sums_mismatches and not report.asset_sha256sums_mismatches and len(source_hashes) == 7
            else "HOLD_CONTRACT"
        ),
        "G1_IMPLEMENTATION_INTEGRATION": "PASS" if all(checks.values()) else "HOLD_INTEGRATION",
        "G2_DATA_ADMISSION": g2_gate,
        "G3_EFFECT_AUTHORIZATION": "PASS_LOCAL_READ_WRITE_ONLY_NO_EXTERNAL_PUSH",
        "G4_MEASUREMENT": g4_gate,
    }

    audit_coverage_matrix = _build_audit_coverage_matrix(checks, asset_root)
    return verdict, gates, audit_coverage_matrix

def _probe_image_rejections(tmp_root, first_doc, byte_checks) -> None:
    """Phát hiện hoán đổi kích thước và thay đổi ảnh dẫn xuất."""
    # Negative control 2: unrotated orientation=1 JPEG with swapped dimensions must fail-closed
    neg_asset_root = tmp_root / "neg_assets"
    unrot_jpg = _build_jpeg_bytes(40, 20, orientation=1)
    unrot_sha = hashlib.sha256(unrot_jpg).hexdigest()
    neg_orient_in = _make_synthetic_single_doc(
        first_doc,
        doc_id="doc:neg_orient",
        width=20,
        height=40,
        data=unrot_jpg,
        local_rel_path=f"images/_assets/{unrot_sha}.jpg",
        asset_root=neg_asset_root,
    )
    unrot_swap_blocked = False
    try:
        export_bundle(neg_orient_in, neg_asset_root, tmp_root / "neg_orient_out", ingest_mode="byte_verified")
    except ValueError as exc:
        unrot_swap_blocked = "ASSET_METADATA_MISMATCH" in str(exc)
    byte_checks["negative_exif_swap_without_rotation_blocked"] = unrot_swap_blocked

    # Negative control 3: tampered derived RGB file must raise DERIVED_ASSET_HASH_MISMATCH
    orig_jpg = _build_jpeg_bytes(100, 50, orientation=1)
    deriv_expected_sha = hashlib.sha256(_build_jpeg_bytes(50, 25)).hexdigest()
    deriv_rel = f"images/_rgb/{deriv_expected_sha}.jpg"
    (neg_asset_root / "images" / "_rgb").mkdir(parents=True, exist_ok=True)
    (neg_asset_root / deriv_rel).write_bytes(_build_jpeg_bytes(48, 24))
    neg_deriv_in = _make_synthetic_single_doc(
        first_doc,
        doc_id="doc:neg_deriv",
        width=100,
        height=50,
        data=orig_jpg,
        local_rel_path=f"images/_assets/{hashlib.sha256(orig_jpg).hexdigest()}.jpg",
        asset_root=neg_asset_root,
        derived_rel_path=deriv_rel,
        derived_sha=deriv_expected_sha,
    )
    tampered_deriv_blocked = False
    try:
        export_bundle(neg_deriv_in, neg_asset_root, tmp_root / "neg_deriv_out", ingest_mode="byte_verified")
    except ValueError as exc:
        tampered_deriv_blocked = "DERIVED_ASSET_HASH_MISMATCH" in str(exc)
    byte_checks["negative_tampered_derived_rgb_blocked"] = tampered_deriv_blocked

def _probe_import_guards(package_dir, tmp_root, bundle_dir, processor):
    """Kiểm tra từ chối gói thiếu byte và phát hiện trùng khóa."""
    first_doc = json.loads((package_dir / "03_normalized" / "canonical_docs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    meta_probe_in = tmp_root / "meta_probe.jsonl"
    meta_probe_in.write_text(json.dumps(first_doc) + "\n", encoding="utf-8")
    meta_probe_out = tmp_root / "meta_probe_bundle"
    export_bundle(meta_probe_in, None, meta_probe_out, ingest_mode="metadata_only")
    byte_gate_enforced = False
    try:
        verify_bundle(meta_probe_out, require_byte_verified=True)
    except ValueError as exc:
        byte_gate_enforced = "METADATA_ONLY_BUNDLE_REQUIRES_REMOTE_BYTES" in str(exc)

    # Check mKG v6 reader compatibility on real vicultural_kb_wiki_all.jsonl
    canon_corpus_dir = tmp_root / "mkg_probe"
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

    # Negative control 1: conflicting revision under same doc_id must fail-closed
    conflict_doc = json.loads(json.dumps(first_doc))
    conflict_doc["revision_id"] = int(conflict_doc.get("revision_id") or 1) + 1
    conflict_doc["title"] = conflict_doc["title"] + " [CONFLICT]"
    conflict_in = tmp_root / "conflict_canon.jsonl"
    conflict_in.write_text(json.dumps(first_doc) + "\n" + json.dumps(conflict_doc) + "\n", encoding="utf-8")
    conflict_blocked = False
    try:
        export_bundle(conflict_in, None, tmp_root / "conflict_out", ingest_mode="metadata_only")
    except ValueError as exc:
        conflict_blocked = "CONFLICTING_DUPLICATE_ROW" in str(exc)
    return first_doc, byte_gate_enforced, mkg_units_loaded, conflict_blocked

def _audit_source_hashes():
    """Định danh mã nguồn tham gia xuất và đọc dữ liệu."""
    source_files = [
        Path(__file__).resolve(),
        ROOT_DIR / "SourceCode" / "preprocessing" / "data_processor.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "corpus_readers.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "wiki_ingest_contracts.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "section_ingest" / "_crawler_schema.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "section_ingest" / "mapping.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "section_ingest" / "assets.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "section_ingest" / "__main__.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "section_ingest" / "load.py",
    ]
    source_hashes = {str(p.relative_to(ROOT_DIR).as_posix()): _file_sha256(p) for p in source_files}
    return source_hashes


def run_illumination_audit(
    package_dir: Path,
    out_artifact: Path,
    *,
    asset_root: Path | None = None,
) -> dict[str, object]:
    """Execute continuous end-to-end consumer canary and evaluate G0-G4 gates."""
    processor = DataProcessor()

    source_hashes = _audit_source_hashes()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        bundle_dir = tmp_root / "canonical_bundle"
        report = processor.audit_and_ingest_metadata_package(
            package_dir,
            bundle_out_dir=bundle_dir,
            asset_root=asset_root,
            verify_sha256sums=True,
        )

        assets_out, doc_images_out, manifest_out, holds_out, doc_id_preserves_source, asset_id_canonical_prefix, untyped_captured = _read_audit_tables(
            bundle_dir,
        )

        # Negative gate check: metadata_only bundle MUST fail when require_byte_verified=True
        first_doc, byte_gate_enforced, mkg_units_loaded, conflict_blocked = _probe_import_guards(
            package_dir,
            tmp_root,
            bundle_dir,
            processor,
        )

        byte_checks: dict[str, bool] = {}
        if asset_root is not None:
            byte_checks = _verify_byte_bundle_integrity(
                bundle_dir,
                manifest_out,
                doc_images_out,
                assets_out,
                report.total_documents,
            )

            _probe_image_rejections(tmp_root, first_doc, byte_checks)

    checks: dict[str, bool] = {
        "doc_id_preserves_source_exact": doc_id_preserves_source,
        "asset_id_canonical_sha256_prefix": asset_id_canonical_prefix,
        "untyped_image_assets_routed_to_holds": untyped_captured,
        "metadata_only_cannot_falsify_byte_verified": byte_gate_enforced,
        "mkg_v6_section_texts_ingested": mkg_units_loaded,
        "conflicting_revision_same_doc_id_blocked": conflict_blocked,
        "sha256sums_zero_mismatch": (
            len(report.sha256sums_mismatches) == 0 and len(report.asset_sha256sums_mismatches) == 0
        ),
        "zero_orphan_foreign_keys": len(report.orphan_fk_links) == 0,
    }
    checks.update(byte_checks)

    verdict, gates, audit_coverage_matrix = _audit_verdict(checks, report, asset_root, source_hashes)

    return _write_audit_report(
        report=report,
        manifest_out=manifest_out,
        holds_out=holds_out,
        checks=checks,
        gates=gates,
        audit_coverage_matrix=audit_coverage_matrix,
        source_hashes=source_hashes,
        verdict=verdict,
        out_artifact=out_artifact,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package-dir",
        type=Path,
        default=ROOT_DIR / "data" / "metadata_intake",
    )
    parser.add_argument("--asset-root", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT_DIR / "Receipts" / "illumination_ingest_audit.json",
    )
    args = parser.parse_args()
    result = run_illumination_audit(args.package_dir, args.out, asset_root=args.asset_root)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["verdict"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
