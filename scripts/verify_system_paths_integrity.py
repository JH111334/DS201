"""Post-path-wiring end-to-end integrity, mismatch, and Illumination verifier for DS201."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unicodedata
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "SourceCode"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from contracts import MultimodalQuery
from preprocessing.data_processor import DataProcessor, _read_jsonl
from preprocessing.section_ingest.__main__ import export_bundle
from preprocessing.section_ingest.assets import evaluate_image_hold_reason
from preprocessing.section_ingest.load import verify_bundle

EXPECTED_SQL_IMAGE_ASSETS_COLUMNS = [
    "asset_id",
    "blob_uri",
    "sha256",
    "mime_type",
    "width",
    "height",
    "source_uri",
]


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _asset_entries(canon_docs, doc_quality_by_id):
    """Giữ thứ tự tài liệu và phân biệt ảnh chính với tài liệu bổ sung."""
    for doc in canon_docs:
        did = str(doc.get("doc_id") or "")
        doc_quality_by_id[did] = str(doc.get("quality_status") or "UNKNOWN")
        for bucket in ("image_assets", "untyped_image_assets", "supplemental_references"):
            for entry in doc.get(bucket, []):
                yield bucket, entry


def _inspect_local_file(path: Path, bucket: str, entry: dict[str, Any]) -> tuple[int, int]:
    """Phân biệt tệp bị thiếu với ảnh đủ điều kiện nhưng rỗng."""
    if not path.is_file():
        return 1, 0
    eligible = bucket == "image_assets" and evaluate_image_hold_reason(entry) is None
    return 0, int(eligible and path.stat().st_size == 0)


def _inspect_asset_paths(canon_docs, asset_root, resolved_asset_root):
    """Đếm tệp nguồn và bản dẫn xuất thiếu hoặc ngoài phạm vi."""
    escapes = 0
    missing_local_files = 0
    missing_derived_files = 0
    zero_byte_eligible = 0
    checked_local = 0
    checked_derived = 0
    cohort_asset_shas: set[str] = set()
    doc_quality_by_id: dict[str, str] = {}

    for bucket, entry in _asset_entries(canon_docs, doc_quality_by_id):
        if entry.get("sha256"):
            cohort_asset_shas.add(str(entry["sha256"]).lower())
        lp = entry.get("local_path")
        if lp:
            checked_local += 1
            p = (asset_root / str(lp)).resolve()
            if not p.is_relative_to(resolved_asset_root):
                escapes += 1
            else:
                missing, empty = _inspect_local_file(p, bucket, entry)
                missing_local_files += missing
                zero_byte_eligible += empty
        dp = entry.get("derived_path")
        if dp:
            checked_derived += 1
            dp_path = (asset_root / str(dp)).resolve()
            if not dp_path.is_relative_to(resolved_asset_root):
                escapes += 1
            elif not dp_path.is_file():
                missing_derived_files += 1
    return escapes, missing_local_files, missing_derived_files, zero_byte_eligible, checked_local, checked_derived, cohort_asset_shas, doc_quality_by_id

def _verify_knowledge_links(package_dir, cohort_asset_shas, asset_root, resolved_asset_root):
    """Đối chiếu ảnh trong bản đồ tri thức với tập nguồn."""
    kb_map = json.loads((package_dir / "04_mkg_export" / "kb_images_map.json").read_text(encoding="utf-8"))
    kb_map_cohort_checked = 0
    kb_map_cohort_missing = 0
    for val in kb_map.values():
        if not isinstance(val, str) or not val.strip():
            continue
        stem = Path(val).stem.lower()
        if stem in cohort_asset_shas:
            kb_map_cohort_checked += 1
            p = (asset_root / val).resolve()
            if not p.is_relative_to(resolved_asset_root) or not p.is_file():
                kb_map_cohort_missing += 1
    return kb_map_cohort_checked, kb_map_cohort_missing

def _verify_required_paths(package_dir, asset_root, processor):
    """Kiểm tra thành phần bắt buộc và mã băm gói."""
    required_pkg_files = [
        package_dir / "03_normalized" / "canonical_docs.jsonl",
        package_dir / "04_mkg_export" / "vicultural_kb_wiki_all.jsonl",
        package_dir / "04_mkg_export" / "kb_images_map.json",
        package_dir / "manifests" / "documents.jsonl",
        package_dir / "manifests" / "sources.jsonl",
        package_dir / "manifests" / "images.jsonl",
        package_dir / "manifests" / "image_assets.jsonl",
        package_dir / "manifests" / "document_images.jsonl",
        package_dir / "manifests" / "image_holds.jsonl",
        package_dir / "SHA256SUMS.txt",
    ]
    missing_required = [str(p.relative_to(package_dir).as_posix()) for p in required_pkg_files if not p.is_file()]
    if not (asset_root / "images" / "_assets").is_dir():
        missing_required.append("asset_root/images/_assets")
    if not (asset_root / "images" / "_rgb").is_dir():
        missing_required.append("asset_root/images/_rgb")
    if not (asset_root / "SHA256SUMS.txt").is_file():
        missing_required.append("asset_root/SHA256SUMS.txt")

    pkg_verified, pkg_mismatches = processor.verify_package_sha256sums(package_dir)
    asset_verified, asset_mismatches = processor.verify_package_sha256sums(asset_root)
    return missing_required, pkg_verified, pkg_mismatches, asset_verified, asset_mismatches

def _check_paths_and_pointers(package_dir: Path, asset_root: Path, processor: DataProcessor) -> dict[str, Any]:
    missing_required, pkg_verified, pkg_mismatches, asset_verified, asset_mismatches = _verify_required_paths(
        package_dir,
        asset_root,
        processor,
    )

    canon_docs = _read_jsonl(package_dir / "03_normalized" / "canonical_docs.jsonl")
    resolved_asset_root = asset_root.resolve()
    escapes, missing_local_files, missing_derived_files, zero_byte_eligible, checked_local, checked_derived, cohort_asset_shas, doc_quality_by_id = _inspect_asset_paths(
        canon_docs,
        asset_root,
        resolved_asset_root,
    )

    kb_map_cohort_checked, kb_map_cohort_missing = _verify_knowledge_links(
        package_dir,
        cohort_asset_shas,
        asset_root,
        resolved_asset_root,
    )

    return {
        "checks": {
            "required_paths_present": len(missing_required) == 0,
            "package_sha256sums_zero_mismatch": len(pkg_mismatches) == 0 and pkg_verified > 0,
            "asset_sha256sums_zero_mismatch": len(asset_mismatches) == 0 and asset_verified > 0,
            "all_pointer_paths_resolve_without_escape": (
                escapes == 0 and missing_local_files == 0 and missing_derived_files == 0 and zero_byte_eligible == 0
            ),
            "kb_images_map_cohort_paths_resolve": kb_map_cohort_missing == 0 and kb_map_cohort_checked > 0,
        },
        "telemetry": {
            "missing_required": missing_required,
            "package_sha256sums_verified": pkg_verified,
            "asset_sha256sums_verified": asset_verified,
            "canonical_docs_count": len(canon_docs),
            "pointer_local_checked": checked_local,
            "pointer_derived_checked": checked_derived,
            "kb_map_cohort_checked": kb_map_cohort_checked,
            "kb_map_cohort_missing": kb_map_cohort_missing,
        },
        "doc_quality_by_id": doc_quality_by_id,
    }


def _measure_text_units(text_units, doc_quality_by_id):
    """Tổng hợp độ dài, mã hóa và biên đoạn văn."""
    non_nfc = 0
    bad_spans = 0
    blank_units = 0
    lengths: list[int] = []
    max_whitespace_tokens = 0
    unit_quality_buckets: dict[str, int] = {}

    for u in text_units:
        txt = str(u["text"])
        if unicodedata.normalize("NFC", txt) != txt:
            non_nfc += 1
        if (int(u["char_end"]) - int(u["char_start"])) != len(txt):
            bad_spans += 1
        if not txt.strip():
            blank_units += 1
        lengths.append(len(txt))
        max_whitespace_tokens = max(max_whitespace_tokens, len(txt.split()))
        quality_label = doc_quality_by_id.get(u["doc_id"], "UNKNOWN")
        unit_quality_buckets[quality_label] = unit_quality_buckets.get(quality_label, 0) + 1

    lengths_sorted = sorted(lengths)
    p99_idx = min(len(lengths_sorted) - 1, int(0.99 * len(lengths_sorted))) if lengths_sorted else 0
    max_chars = lengths_sorted[-1] if lengths_sorted else 0
    p99_chars = lengths_sorted[p99_idx] if lengths_sorted else 0
    return non_nfc, bad_spans, blank_units, max_whitespace_tokens, unit_quality_buckets, max_chars, p99_chars

def _count_orphan_links(docs, sections, blocks, assets, doc_images):
    """Đếm các khóa ngoại thiếu bản ghi đích."""
    doc_ids = {d["doc_id"] for d in docs}
    section_keys = {(s["doc_id"], s["section_key"]) for s in sections}
    blocks_map = {(b["doc_id"], b["block_id"]): b for b in blocks}
    asset_ids = {a["asset_id"] for a in assets}

    orphan_fks = 0
    for occ in doc_images:
        did = occ["doc_id"]
        sk = occ["section_key"]
        bid = occ["source_block_id"]
        aid = occ["asset_id"]
        blk = blocks_map.get((did, bid))
        if (
            did not in doc_ids
            or (did, sk) not in section_keys
            or aid not in asset_ids
            or blk is None
            or blk["block_type"] != "image"
            or blk["section_key"] != sk
        ):
            orphan_fks += 1
    return orphan_fks

def _check_bundle_and_tail_units(bundle_dir: Path, doc_quality_by_id: dict[str, str], manifest_sha256: str) -> dict[str, Any]:
    counts = verify_bundle(bundle_dir, manifest_sha256, require_byte_verified=True)
    manifest = json.loads((bundle_dir / "MANIFEST.json").read_text(encoding="utf-8"))

    with (bundle_dir / "image_assets.csv").open("r", encoding="utf-8", newline="") as f:
        header = next(csv.reader(f))
    sql_columns_exact = header == EXPECTED_SQL_IMAGE_ASSETS_COLUMNS

    docs = _read_jsonl(bundle_dir / "documents.jsonl")
    sections = _read_jsonl(bundle_dir / "document_sections.jsonl")
    blocks = _read_jsonl(bundle_dir / "document_blocks.jsonl")
    assets = _read_jsonl(bundle_dir / "image_assets.jsonl")
    doc_images = _read_jsonl(bundle_dir / "document_images.jsonl")
    text_units = _read_jsonl(bundle_dir / "text_units.jsonl")

    orphan_fks = _count_orphan_links(docs, sections, blocks, assets, doc_images)

    # Phase 4: 100% worst-case tail & stratified text_units check (no [:k] truncation)
    non_nfc, bad_spans, blank_units, max_whitespace_tokens, unit_quality_buckets, max_chars, p99_chars = _measure_text_units(
        text_units,
        doc_quality_by_id,
    )

    summary = manifest.get("asset_verification_summary") or {}
    return {
        "counts": counts,
        "asset_verification_summary": summary,
        "checks": {
            "byte_verified_bundle_ready": counts == manifest["counts"] and manifest.get("ingest_mode") == "byte_verified",
            "sql_image_assets_columns_exact": sql_columns_exact,
            "zero_orphan_bundle_fks": orphan_fks == 0,
            "all_text_units_100pct_nfc_and_valid_spans": (
                len(text_units) > 0 and non_nfc == 0 and bad_spans == 0 and blank_units == 0
            ),
            "stratified_valid_and_warning_units_covered": (
                unit_quality_buckets.get("VALID", 0) > 0 and unit_quality_buckets.get("WARNING", 0) > 0
            ),
            "mpo_exif_derived_live_telemetry_nonzero": (
                summary.get("mpo_normalized_unique_assets", 0) > 0
                and summary.get("exif_transposed_unique_assets", 0) > 0
                and summary.get("derived_rgb_verified_unique_assets", 0) > 0
            ),
        },
        "tail_probe": {
            "text_units_scanned_100pct": len(text_units),
            "max_chars": max_chars,
            "p99_chars": p99_chars,
            "max_whitespace_tokens": max_whitespace_tokens,
            "non_nfc_units": non_nfc,
            "bad_span_units": bad_spans,
            "units_by_doc_quality": unit_quality_buckets,
        },
    }


def _probe_full_corpus(bundle_dir, package_dir, processor, pipeline):
    """Kiểm tra đường nạp đồ thị và ảnh của kho đầy đủ."""
    mkg_activated = False
    mkg_units_count = 0
    full_corpus_visual_objects = 0
    with tempfile.TemporaryDirectory() as tmp:
        corpus_dir = Path(tmp) / "ds201_full_corpus"
        corpus_dir.mkdir()
        for fname in ("documents.jsonl", "text_units.jsonl", "image_assets.jsonl", "document_images.jsonl"):
            (corpus_dir / fname).write_bytes((bundle_dir / fname).read_bytes())
        # Dùng đúng blob đã kiểm khi tải lại từ layout corpus khác.
        for row in _read_jsonl(bundle_dir / "image_assets.jsonl"):
            relative = Path(row["blob_uri"])
            source = (bundle_dir / relative).resolve()
            if relative.anchor or ".." in relative.parts or not source.is_relative_to(bundle_dir.resolve()):
                raise ValueError("INVALID_CORPUS_BLOB_PATH")
            target = corpus_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                try:
                    os.link(source, target)
                except OSError:
                    shutil.copyfile(source, target)
        mkg_dir = corpus_dir / "mkg"
        mkg_dir.mkdir()
        (mkg_dir / "vicultural_kb_wiki_all.jsonl").write_bytes(
            (package_dir / "04_mkg_export" / "vicultural_kb_wiki_all.jsonl").read_bytes()
        )
        full_pipe = processor.load_ds201_full_corpus(corpus_dir)
        mkg_units = [u for u in full_pipe.text_units if u.unit_id.startswith("mkg_")]
        mkg_units_count = len(mkg_units)
        full_corpus_visual_objects = len(full_pipe.visual_objects)
        full_assets_on_disk = sum(
            Path(asset.file_path).is_file() and Path(asset.file_path).is_relative_to(corpus_dir)
            for asset in full_pipe.image_assets
        )
        mkg_activated = (
            mkg_units_count > 0 and full_corpus_visual_objects == len(pipeline.visual_objects) > 0
            and full_assets_on_disk == len(full_pipe.image_assets) == len(pipeline.image_assets) > 0
        )
    return mkg_activated, mkg_units_count, full_corpus_visual_objects, full_assets_on_disk

def _probe_pipeline_modes(eligible_doc_ids, pipeline):
    """Đối chiếu chuyển chế độ trên một tài liệu đủ bằng chứng."""
    probe_title = ""
    mode_transition_idempotent = False
    full_dev_graph_and_visual_active = False
    baseline_has_zero_graph_and_visual = False
    abstain_gate_active = False
    probe_stats: dict[str, Any] = {}

    if eligible_doc_ids:
        # Prefer document with longest title + clean relation seed match
        selected_doc = max((pipeline.doc_map[did] for did in eligible_doc_ids), key=lambda d: len(d.title))
        probe_title = selected_doc.title
        q_text = f"{selected_doc.title} xây dựng thời nào và có thông tin gì?"

        mode_results = [
            pipeline.execute(MultimodalQuery(
                query_id=f"q_transition_{step}", question_text=q_text, mode=mode, top_k=3,
            ))
            for step, mode in enumerate(("baseline", "full_dev", "baseline", "full_dev", "baseline"))
        ]
        baselines = mode_results[::2]
        developments = mode_results[1::2]
        res_dev = developments[0]
        res_abstain = pipeline.execute(
            MultimodalQuery(
                query_id="q_abs",
                question_text="Tau vu tru Apollo 11 ha canh xuong Mat Trang nam nao?",
                mode="full_dev",
                top_k=2,
            )
        )
        baseline_signatures = [
            ([(d["doc_id"], d["rrf_score"]) for d in result.evidence_packet.retrieved_documents],
             result.answer, result.confidence, result.is_abstained)
            for result in baselines
        ]
        mode_transition_idempotent = (
            baseline_signatures[0] == baseline_signatures[1] == baseline_signatures[2]
            and not baselines[0].is_abstained
        )
        baseline_has_zero_graph_and_visual = all(
            not result.evidence_packet.graph_evidence.subgraph_triplets
            and not result.evidence_packet.visual_evidence
            for result in baselines
        )
        full_dev_graph_and_visual_active = all(
            not result.is_abstained
            and result.evidence_packet.graph_evidence.subgraph_triplets
            and result.evidence_packet.visual_evidence
            for result in developments
        )
        abstain_gate_active = bool(res_abstain.is_abstained)
        probe_stats = {
            "eligible_docs_with_kg_and_visual": len(eligible_doc_ids),
            "completed_mode_cycles": 2,
            "triplet_delta_by_cycle": [
                len(dev.evidence_packet.graph_evidence.subgraph_triplets)
                - len(base.evidence_packet.graph_evidence.subgraph_triplets)
                for base, dev in zip(baselines, developments)
            ],
            "visual_delta_by_cycle": [
                len(dev.evidence_packet.visual_evidence) - len(base.evidence_packet.visual_evidence)
                for base, dev in zip(baselines, developments)
            ],
            "probe_doc_id": selected_doc.doc_id,
            "probe_title": probe_title,
            "full_dev_triplets": len(res_dev.evidence_packet.graph_evidence.subgraph_triplets),
            "full_dev_visual_evidence": len(res_dev.evidence_packet.visual_evidence),
            "full_dev_confidence": res_dev.confidence,
        }
    return mode_transition_idempotent, full_dev_graph_and_visual_active, baseline_has_zero_graph_and_visual, abstain_gate_active, probe_stats

def _check_downstream_activation_and_mode_transitions(
    bundle_dir: Path, package_dir: Path, processor: DataProcessor
) -> dict[str, Any]:
    pipeline = processor.load_bundle_into_pipeline(bundle_dir)
    all_assets_exist_on_disk = len(pipeline.image_assets) > 0 and all(
        Path(a.file_path).is_file() for a in pipeline.image_assets
    )

    doc_ids_with_relations = {r.doc_id for r in pipeline.relations if r.doc_id}
    ent_to_doc = {e.entity_id: set(e.doc_ids) for e in pipeline.entities}
    doc_ids_with_visual = {
        did
        for al in pipeline.alignments
        for did in ent_to_doc.get(al.entity_id, ())
        if did in pipeline.doc_map
    }
    eligible_doc_ids = sorted(doc_ids_with_relations & doc_ids_with_visual)

    mode_transition_idempotent, full_dev_graph_and_visual_active, baseline_has_zero_graph_and_visual, abstain_gate_active, probe_stats = _probe_pipeline_modes(
        eligible_doc_ids,
        pipeline,
    )

    # Verify load_ds201_full_corpus on combined bundle + 04_mkg_export
    mkg_activated, mkg_units_count, full_corpus_visual_objects, full_assets_on_disk = _probe_full_corpus(
        bundle_dir,
        package_dir,
        processor,
        pipeline,
    )

    return {
        "checks": {
            "bundle_visual_objects_and_alignments_wired": (
                len(pipeline.visual_objects) > 0 and len(pipeline.alignments) > 0
            ),
            "bundle_asset_file_paths_exist_on_disk": all_assets_exist_on_disk,
            "baseline_full_dev_baseline_transition_idempotent": mode_transition_idempotent,
            "baseline_strictly_excludes_graph_and_visual": baseline_has_zero_graph_and_visual,
            "full_dev_activates_graph_and_visual_evidence": full_dev_graph_and_visual_active,
            "abstain_gate_blocks_out_of_domain_query": abstain_gate_active,
            "full_corpus_reader_activates_mkg_and_visual": mkg_activated,
        },
        "telemetry": {
            "pipeline_documents": len(pipeline.doc_map),
            "pipeline_text_units": len(pipeline.text_units),
            "pipeline_image_assets": len(pipeline.image_assets),
            "pipeline_visual_objects": len(pipeline.visual_objects),
            "pipeline_alignments": len(pipeline.alignments),
            "mkg_units_loaded": mkg_units_count,
            "full_corpus_visual_objects": full_corpus_visual_objects,
            "full_corpus_resolved_asset_files": full_assets_on_disk,
            "probe": probe_stats,
        },
    }


def require_canonical_input(bundle_dir: Path, input_sha256: str) -> str:
    """Chặn bundle khác đầu vào tại biên của verifier."""
    path = bundle_dir / "MANIFEST.json"
    payload = path.read_bytes()
    if json.loads(payload)["input_sha256"] != input_sha256:
        raise ValueError("BUNDLE_CANONICAL_INPUT_MISMATCH")
    return hashlib.sha256(payload).hexdigest()


def _collect_checks(phase1, phase2, phase3):
    """Gộp kiểm tra ba pha và nhận diện bản mã nguồn."""
    checks: dict[str, bool] = {}
    checks["bundle_bound_to_canonical_input_sha256"] = True
    checks.update(phase1["checks"])
    checks.update(phase2["checks"])
    checks.update(phase3["checks"])

    source_files = [
        Path(__file__).resolve(),
        ROOT_DIR / "SourceCode" / "preprocessing" / "data_processor.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "corpus_readers.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "section_ingest" / "assets.py",
        ROOT_DIR / "SourceCode" / "preprocessing" / "section_ingest" / "__main__.py",
        ROOT_DIR / "SourceCode" / "pipeline_orchestrator.py",
        ROOT_DIR / "SourceCode" / "development" / "topk_graph_search.py",
    ]
    source_sha256 = {str(p.relative_to(ROOT_DIR).as_posix()): _sha256(p) for p in source_files}
    all_pass = all(checks.values())
    return checks, source_sha256, all_pass

def run_verification(
    package_dir: Path,
    asset_root: Path,
    *,
    bundle_dir: Path | None = None,
    out_report: Path | None = None,
) -> dict[str, Any]:
    """Run complete post-path-wiring verification across DS201 modules and return sanitized report."""
    canonical_input = package_dir / "03_normalized" / "canonical_docs.jsonl"
    input_sha256 = _sha256(canonical_input)
    if bundle_dir is not None:
        require_canonical_input(bundle_dir, input_sha256)
    processor = DataProcessor()
    phase1 = _check_paths_and_pointers(package_dir, asset_root, processor)

    with ExitStack() as stack:
        if bundle_dir is None:
            tmp = stack.enter_context(tempfile.TemporaryDirectory())
            active_bundle = Path(tmp) / "verified_bundle"
            export_bundle(
                canonical_input,
                asset_root,
                active_bundle,
                ingest_mode="byte_verified",
                preserve_source_doc_id=True,
            )
        else:
            active_bundle = bundle_dir

        bundle_manifest_sha256 = require_canonical_input(active_bundle, input_sha256)
        phase2 = _check_bundle_and_tail_units(active_bundle, phase1["doc_quality_by_id"], bundle_manifest_sha256)
        phase3 = _check_downstream_activation_and_mode_transitions(active_bundle, package_dir, processor)

    checks, source_sha256, all_pass = _collect_checks(phase1, phase2, phase3)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "DS201_POST_PATH_WIRING_40DOCS_BYTE_VERIFIED",
        "verdict": "PASS_40DOCS_PATHS_INTEGRITY" if all_pass else "FAIL",
        "canonical_input_sha256": input_sha256,
        "bundle_manifest_sha256": bundle_manifest_sha256,
        "checks": checks,
        "telemetry": {
            "paths_and_pointers": phase1["telemetry"],
            "bundle_counts": phase2["counts"],
            "asset_verification_summary": phase2["asset_verification_summary"],
            "tail_unit_probe": phase2["tail_probe"],
            "downstream_activation": phase3["telemetry"],
        },
        "gates": {
            "G0_SETUP_CONTRACT": "PASS" if phase1["checks"]["package_sha256sums_zero_mismatch"] else "HOLD_CONTRACT",
            "G1_IMPLEMENTATION_INTEGRATION": "PASS" if all_pass else "HOLD_INTEGRATION",
            "G2_DATA_ADMISSION": "PASS_40DOCS_BYTE_VERIFIED__HOLD_FULL_CANONICAL_INGEST",
            "G3_EFFECT_AUTHORIZATION": "PASS_LOCAL_READ_WRITE_ONLY",
            "G4_MEASUREMENT": "PASS_SCOPED_40DOCS_CPU_INTEGRITY" if all_pass else "HOLD_RELEASE",
        },
        "audit_coverage_matrix": {
            "EXERCISED_PASS": sorted(k for k, v in checks.items() if v),
            "STATIC_READ_ONLY": [
                "Documents/Foundation/Schema/schema.sql",
                "config/image_policy.yaml",
            ],
            "UNSCANNED_OR_SKIPPED_BRANCHES": [
                "full_canonical_1381_ingest_not_exercised",
                "postgresql_psql_execution_not_run_in_python_script",
                "gpu_neural_encoder_and_vlm_generation_not_executed_cpu_only",
                "production_dense_tokenizer_and_training_tail_accumulation_not_exercised",
            ],
        },
        "backlog_p0_p1_remaining": [
            "P0_FULL_CANONICAL_REVISION_AND_RIGHTS",
            "P1_POSTGRESQL_REPLAY_FOR_THIS_MANIFEST",
            "P1_DENSE_ENCODER_RESUME_AND_TARGET_TOKENIZER",
        ],
        "source_sha256": source_sha256,
    }

    if out_report is not None:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    default_pkg = ROOT_DIR / "data" / "metadata_intake"
    default_assets = ROOT_DIR / "data" / "assets_40"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=default_pkg)
    parser.add_argument("--asset-root", type=Path, default=default_assets)
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--out-report", type=Path, default=None)
    args = parser.parse_args()

    result = run_verification(
        args.package_dir,
        args.asset_root,
        bundle_dir=args.bundle_dir,
        out_report=args.out_report,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["verdict"] == "PASS_40DOCS_PATHS_INTEGRITY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
