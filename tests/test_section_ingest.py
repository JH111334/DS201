
"""Kiểm hợp đồng canonical và bundle semeval."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from preprocessing.section_ingest.__main__ import export_bundle
from preprocessing.section_ingest.load import verify_bundle


def canonical(text: str) -> dict:
    return {
        "doc_id": "wiki_1", "canonical_url": "https://vi.wikipedia.org/wiki/Mau",
        "original_source_url": "https://vi.wikipedia.org/wiki/Mau", "title": "Mẫu",
        "language": "vi", "revision_id": 7, "content_hash_sha256": "a" * 64,
        "provenance": {
            "run_id": "fixture", "source_type": "SYNTHETIC", "source_record_checksum": "b" * 64,
            "created_at": "2026-11-09", "pipeline_version": "0.2.1",
        },
        "sections": [{
            "index": 0, "section_id": "sec_000", "title": "Mẫu", "text": text,
            "blocks": [{
                "block_id": "p1", "block_type": "paragraph", "block_order": 0,
                "paragraph_id": "p1", "text": text,
            }],
        }],
    }


class SectionIngestTest(unittest.TestCase):
    def test_offsets_duplicate_and_loader(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = root / "input.jsonl"
            line = json.dumps(canonical("Vie\u0323\u0302t 🐢"))
            source.write_text(line + "\n" + line + "\n", encoding="utf8")
            out = root / "rows"
            manifest = export_bundle(source, root, out)
            self.assertEqual(manifest["counts"]["text_units"], 1)
            unit = json.loads((out / "text_units.jsonl").read_bytes())
            self.assertEqual((unit["text"], unit["char_start"], unit["char_end"]), ("Việt 🐢", 0, 6))
            self.assertEqual(
                manifest["input_sha256"], hashlib.sha256(source.read_bytes()).hexdigest()
            )
            loader = (out / "load_semeval.sql").read_text(encoding="utf8")
            self.assertIn("CALL semeval.assert_section_integrity();", loader)
            self.assertIn("NULL '\\N'", loader)
            self.assertTrue((out / "READY").is_file())
            self.assertEqual(verify_bundle(out), manifest["counts"])
            self.assertTrue(any(name.startswith("blobs/") for name in manifest["files"]))
            (out / "documents.csv").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "BUNDLE_HASH_MISMATCH documents.csv"):
                verify_bundle(out)
            with self.assertRaises(FileExistsError):
                export_bundle(source, root, out)

    def test_conflicting_revision_fails_closed(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = root / "input.jsonl"
            source.write_text(
                "\n".join(json.dumps(canonical(x)) for x in ("A", "B")), encoding="utf8"
            )
            out = root / "rows"
            with self.assertRaisesRegex(ValueError, "CONFLICTING_DUPLICATE_ROW"):
                export_bundle(source, root, out)
            self.assertTrue((out / "FAILED").is_file())
            self.assertFalse((out / "READY").exists())

    def test_bad_input_hash_creates_no_bundle(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = root / "input.jsonl"
            source.write_text(json.dumps(canonical("A")), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "CANONICAL_INPUT_HASH_MISMATCH"):
                export_bundle(source, root, root / "rows", "a" * 64)
            self.assertFalse((root / "rows").exists())

    def test_metadata_only_mode_preserves_doc_id_and_blocks_byte_promotion(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            doc = canonical("Nội dung văn hóa Việt Nam.")
            doc["doc_id"] = "doc:" + ("c" * 64)
            doc["sections"][0]["blocks"].append(
                {
                    "block_id": "img_zero",
                    "block_type": "image",
                    "block_order": 1,
                    "image_id": "occ_zero",
                    "association_type": "section_level",
                    "association_evidence": "ARTICLE_DOM_BLOCK",
                    "associated_section_id": "sec_000",
                }
            )
            doc["image_assets"] = [
                {
                    "image_id": "occ_zero",
                    "sha256": "1" * 64,
                    "local_path": "images/_assets/" + ("1" * 64) + ".jpg",
                    "filename": ("1" * 64) + ".jpg",
                    "original_url": "https://upload.wikimedia.org/example.jpg",
                    "file_page_url": "https://commons.wikimedia.org/wiki/File:Example.jpg",
                    "download_url": "https://upload.wikimedia.org/example.jpg",
                    "mime_type": "image/jpeg",
                    "width": 640,
                    "height": 480,
                    "file_size_bytes": 0,
                    "association_type": "section_level",
                    "association_evidence": "ARTICLE_DOM_BLOCK",
                    "associated_section_id": "sec_000",
                    "rights_status": "LICENSE_VERIFIED",
                }
            ]
            source = root / "canon.jsonl"
            source.write_text(json.dumps(doc), encoding="utf8")
            out = root / "bundle"
            manifest = export_bundle(
                source, None, out, ingest_mode="metadata_only", preserve_source_doc_id=True
            )
            self.assertEqual(manifest["ingest_mode"], "metadata_only")
            self.assertEqual(manifest["verification_tier"], "METADATA_ONLY_REMOTE_BYTES")
            self.assertEqual(manifest["counts"]["holds"], 1)
            exported_doc = json.loads((out / "documents.jsonl").read_text(encoding="utf8"))
            self.assertEqual(exported_doc["doc_id"], doc["doc_id"])
            hold_row = json.loads((out / "holds.jsonl").read_text(encoding="utf8"))
            self.assertEqual(hold_row["reason"], "ZERO_BYTE_IMAGE")
            with self.assertRaisesRegex(ValueError, "METADATA_ONLY_BUNDLE_REQUIRES_REMOTE_BYTES"):
                verify_bundle(out, require_byte_verified=True)

    def test_valid_multi_revision_diff_doc_id_vs_conflicting_same_doc_id(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            doc_a = canonical("Phiên bản 1")
            doc_a["doc_id"] = "doc:" + ("1" * 64)
            doc_a["page_id"] = 280715
            doc_a["revision_id"] = 75676500

            doc_b = canonical("Phiên bản 2")
            doc_b["doc_id"] = "doc:" + ("2" * 64)
            doc_b["page_id"] = 280715
            doc_b["revision_id"] = 75718750
            doc_b["canonical_url"] = "https://vi.wikipedia.org/wiki/Mau?oldid=75718750"

            source = root / "multi_rev.jsonl"
            source.write_text(
                "\n".join(json.dumps(x) for x in (doc_a, doc_b)), encoding="utf8"
            )
            out = root / "bundle_ok"
            manifest = export_bundle(source, None, out, ingest_mode="metadata_only")
            self.assertEqual(manifest["counts"]["documents"], 2)

            # Same doc_id with different revision must fail-closed
            doc_conflict = canonical("Phiên bản 2")
            doc_conflict["doc_id"] = doc_a["doc_id"]
            doc_conflict["revision_id"] = 99999999
            bad_source = root / "conflict_rev.jsonl"
            bad_source.write_text(
                "\n".join(json.dumps(x) for x in (doc_a, doc_conflict)), encoding="utf8"
            )
            with self.assertRaisesRegex(ValueError, "CONFLICTING_DUPLICATE_ROW"):
                export_bundle(bad_source, None, root / "bundle_bad", ingest_mode="metadata_only")
