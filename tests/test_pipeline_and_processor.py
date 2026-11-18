"""Tests for DS201 core pipeline and cultural data processor."""

import tempfile
import unittest
from pathlib import Path

from contracts import (
    MultimodalQuery,
    SemEvalDocument,
    SemEvalImageAsset,
    SemEvalTextUnit,
)
from pipeline_orchestrator import build_sample_pipeline
from preprocessing.data_processor import DataProcessor, compute_sha256


class PipelineAndProcessorTest(unittest.TestCase):
    """Verify dual-mode pipeline and data processing contracts."""

    def test_pipeline_baseline_and_development_execution(self) -> None:
        pipeline = build_sample_pipeline()

        # 1. Baseline flat retrieval
        query_base = MultimodalQuery(
            query_id="Q_UNIT_01",
            question_text="Cột cờ Hà Nội xây dựng năm nào?",
            mode="baseline",
            top_k=2,
        )
        res_base = pipeline.execute(query_base)
        self.assertFalse(res_base.is_abstained)
        self.assertTrue(len(res_base.citations) > 0)
        self.assertIn("Cột cờ Hà Nội", res_base.answer)

        # 2. Full development graph-enhanced retrieval
        query_dev = MultimodalQuery(
            query_id="Q_UNIT_02",
            question_text="Cột cờ Hà Nội có liên quan gì đến Nhà Nguyễn?",
            mode="full_dev",
            top_k=2,
        )
        res_dev = pipeline.execute(query_dev)
        self.assertFalse(res_dev.is_abstained)
        self.assertTrue(len(res_dev.citations) >= 2)
        self.assertIn("Nhà Nguyễn", res_dev.answer)

    def test_data_processor_deduplication_and_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            img1 = tmppath / "img1.jpg"
            img2 = tmppath / "img2.jpg"
            zero_img = tmppath / "empty.jpg"

            # Create identical JPEG header + content
            img1.write_bytes(b"\xff\xd8\xff\xe0" + b"A" * 100)
            img2.write_bytes(b"\xff\xd8\xff\xe0" + b"A" * 100)
            # Create 0-byte corrupted image
            zero_img.write_bytes(b"")

            processor = DataProcessor()
            report = processor.scan_and_deduplicate_images(tmppath)

            self.assertEqual(report.total_files_scanned, 3)
            self.assertEqual(report.unique_valid_images, 1)
            self.assertEqual(report.duplicates_detected, 1)
            self.assertEqual(report.corrupted_or_empty_removed, 1)

    def test_compute_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "test.txt"
            p.write_text("vietnamese_culture", encoding="utf-8")
            digest = compute_sha256(p)
            self.assertEqual(len(digest), 64)



    def test_data_processor_recursive_dedup_and_manifest_fixtures(self) -> None:
        import json
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            nested = root / "images" / "_assets" / "ab"
            nested.mkdir(parents=True)
            valid_jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 32
            (nested / "a.jpg").write_bytes(valid_jpeg)
            (nested / "b.jpg").write_bytes(valid_jpeg)
            (nested / "bad.svg").write_bytes(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>")

            processor = DataProcessor(quarantine_dir=root / "quarantine")
            report = processor.scan_and_deduplicate_images(root / "images", recursive=True)
            self.assertEqual(report.total_files_scanned, 3)
            self.assertEqual(report.unique_valid_images, 1)
            self.assertEqual(report.duplicates_detected, 1)
            self.assertEqual(report.corrupted_or_empty_removed, 1)
            self.assertTrue(report.canonical_assets[0].asset_id.startswith("sha256:"))

            missing_manifest = root / "missing_doc.jsonl"
            missing_manifest.write_text(json.dumps({"page_id": 1, "revision_id": 1}) + "\n", encoding="utf-8")
            res_missing = processor.audit_document_manifests(missing_manifest)
            self.assertEqual(res_missing["missing_doc_id_rows"], 1)

            conflict_manifest = root / "conflict.jsonl"
            conflict_manifest.write_text(
                "\n".join([
                    json.dumps({"doc_id": "doc:1", "page_id": 1, "revision_id": 10, "source_record_bytes_sha256": "a" * 64}),
                    json.dumps({"doc_id": "doc:1", "page_id": 1, "revision_id": 11, "source_record_bytes_sha256": "b" * 64}),
                ]) + "\n",
                encoding="utf-8",
            )
            res_conflict = processor.audit_document_manifests(conflict_manifest)
            self.assertEqual(len(res_conflict["conflicting_revisions"]), 1)


if __name__ == "__main__":
    unittest.main()
