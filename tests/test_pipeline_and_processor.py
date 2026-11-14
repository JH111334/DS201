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


if __name__ == "__main__":
    unittest.main()
