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



    def test_load_byte_verified_bundle_activates_visual_alignments_and_mode_transition(self) -> None:
        import hashlib
        import io
        import json
        from PIL import Image
        from preprocessing.section_ingest.__main__ import export_bundle

        img_buf = io.BytesIO()
        Image.new("RGB", (64, 48), (40, 80, 120)).save(img_buf, format="JPEG")
        jpg_bytes = img_buf.getvalue()
        jpg_sha = hashlib.sha256(jpg_bytes).hexdigest()

        doc = {
            "doc_id": "doc:" + ("d" * 64),
            "canonical_url": "https://vi.wikipedia.org/wiki/Van_Mieu_Test",
            "original_source_url": "https://vi.wikipedia.org/wiki/Van_Mieu_Test",
            "title": "Văn Miếu Hà Nội",
            "language": "vi",
            "revision_id": 101,
            "content_hash_sha256": "e" * 64,
            "provenance": {
                "run_id": "unit_test",
                "source_type": "SYNTHETIC",
                "source_record_checksum": "f" * 64,
                "created_at": "2026-11-21T00:00:00+00:00",
                "pipeline_version": "0.2.1",
            },
            "sections": [
                {
                    "index": 0,
                    "section_id": "sec_000",
                    "title": "Lịch sử",
                    "text": "Văn Miếu Hà Nội được xây dựng vào thời Nhà Lý năm 1070.",
                    "blocks": [
                        {
                            "block_id": "p0",
                            "block_type": "paragraph",
                            "block_order": 0,
                            "paragraph_id": "p0",
                            "text": "Văn Miếu Hà Nội được xây dựng vào thời Nhà Lý năm 1070.",
                        },
                        {
                            "block_id": "img0",
                            "block_type": "image",
                            "block_order": 1,
                            "image_id": "occ_0",
                            "association_type": "section_level",
                            "association_evidence": "ARTICLE_DOM_BLOCK",
                            "associated_section_id": "sec_000",
                        },
                    ],
                }
            ],
            "image_assets": [
                {
                    "image_id": "occ_0",
                    "sha256": jpg_sha,
                    "local_path": f"images/_assets/{jpg_sha}.jpg",
                    "filename": f"{jpg_sha}.jpg",
                    "original_url": "https://upload.wikimedia.org/van_mieu.jpg",
                    "file_page_url": "https://commons.wikimedia.org/wiki/File:Van_Mieu.jpg",
                    "download_url": "https://upload.wikimedia.org/van_mieu.jpg",
                    "mime_type": "image/jpeg",
                    "width": 64,
                    "height": 48,
                    "file_size_bytes": len(jpg_bytes),
                    "association_type": "section_level",
                    "association_evidence": "ARTICLE_DOM_BLOCK",
                    "associated_section_id": "sec_000",
                    "rights_status": "LICENSE_VERIFIED",
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "images" / "_assets").mkdir(parents=True)
            (root / "images" / "_assets" / f"{jpg_sha}.jpg").write_bytes(jpg_bytes)
            src = root / "canon.jsonl"
            src.write_text(json.dumps(doc) + "\n", encoding="utf-8")
            bundle_dir = root / "bundle"
            export_bundle(src, root, bundle_dir, ingest_mode="byte_verified", preserve_source_doc_id=True)

            pipeline = DataProcessor().load_bundle_into_pipeline(bundle_dir)
            self.assertEqual(len(pipeline.image_assets), 1)
            self.assertTrue(Path(pipeline.image_assets[0].file_path).is_file())
            self.assertEqual((pipeline.image_assets[0].width, pipeline.image_assets[0].height), (64, 48))
            self.assertEqual(len(pipeline.visual_objects), 1)
            self.assertEqual(len(pipeline.alignments), 1)

            q_base_1 = MultimodalQuery(
                query_id="qb1",
                question_text="Văn Miếu Hà Nội xây dựng thời nào?",
                mode="baseline",
                top_k=1,
            )
            q_dev = MultimodalQuery(
                query_id="qdev",
                question_text="Văn Miếu Hà Nội xây dựng thời nào?",
                mode="full_dev",
                top_k=1,
            )
            q_base_2 = MultimodalQuery(
                query_id="qb2",
                question_text="Văn Miếu Hà Nội xây dựng thời nào?",
                mode="baseline",
                top_k=1,
            )
            r_b1 = pipeline.execute(q_base_1)
            r_dev = pipeline.execute(q_dev)
            r_b2 = pipeline.execute(q_base_2)

            self.assertFalse(r_b1.is_abstained)
            self.assertEqual(len(r_b1.evidence_packet.graph_evidence.subgraph_triplets), 0)
            self.assertEqual(len(r_b1.evidence_packet.visual_evidence), 0)
            self.assertGreater(len(r_dev.evidence_packet.graph_evidence.subgraph_triplets), 0)
            self.assertGreater(len(r_dev.evidence_packet.visual_evidence), 0)
            self.assertEqual(r_b1.answer, r_b2.answer)
            self.assertEqual(r_b1.confidence, r_b2.confidence)


if __name__ == "__main__":
    unittest.main()
