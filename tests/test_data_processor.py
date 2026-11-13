"""Tests for DS201 cultural data processor (deduplication, quarantine, and hashing)."""

import tempfile
import unittest
from pathlib import Path

from preprocessing.data_processor import DataProcessor, compute_sha256


class DataProcessorTest(unittest.TestCase):
    """Verify data deduplication, hashing and quarantine contracts."""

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
