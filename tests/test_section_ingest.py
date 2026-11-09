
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
