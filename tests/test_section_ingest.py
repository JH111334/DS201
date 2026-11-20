
"""Kiểm hợp đồng canonical và bundle semeval."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

from preprocessing.section_ingest.__main__ import export_bundle
from preprocessing.section_ingest.load import verify_bundle


def _make_jpeg_bytes(width: int, height: int, *, orientation: int | None = None) -> bytes:
    im = Image.new("RGB", (width, height), (48, 96, 144))
    buf = io.BytesIO()
    if orientation is not None:
        exif = Image.Exif()
        exif[274] = orientation
        im.save(buf, format="JPEG", exif=exif.tobytes())
    else:
        im.save(buf, format="JPEG")
    return buf.getvalue()


def _make_mpo_bytes(width: int, height: int, *, orientation: int | None = None) -> bytes:
    """Construct minimal real multi-frame MPO bytes decoded by Pillow with format == 'MPO'."""
    primary = Image.new("RGB", (width, height), (48, 96, 144))
    aux = Image.new("RGB", (max(8, width // 2), max(8, height // 2)), (96, 48, 24))
    buf = io.BytesIO()
    save_kwargs: dict[str, object] = {
        "format": "MPO",
        "save_all": True,
        "append_images": [aux],
    }
    if orientation is not None:
        exif = Image.Exif()
        exif[274] = orientation
        save_kwargs["exif"] = exif.tobytes()
    primary.save(buf, **save_kwargs)
    return buf.getvalue()


def _make_webp_bytes(width: int, height: int) -> bytes:
    im = Image.new("RGB", (width, height), (120, 60, 30))
    buf = io.BytesIO()
    im.save(buf, format="WEBP")
    return buf.getvalue()


def _doc_with_asset(
    doc_id: str,
    rel_path: str,
    data: bytes,
    mime_type: str,
    width: int,
    height: int,
    *,
    derived_path: str | None = None,
    derived_sha256: str | None = None,
    derived_kind: str | None = None,
) -> dict:
    doc = canonical("Nội dung di sản văn hóa Việt Nam.")
    doc["doc_id"] = doc_id
    doc["sections"][0]["blocks"].append(
        {
            "block_id": "img_1",
            "block_type": "image",
            "block_order": 1,
            "image_id": "occ_1",
            "association_type": "section_level",
            "association_evidence": "ARTICLE_DOM_BLOCK",
            "associated_section_id": "sec_000",
        }
    )
    sha = hashlib.sha256(data).hexdigest()
    asset_entry = {
        "image_id": "occ_1",
        "sha256": sha,
        "local_path": rel_path,
        "filename": Path(rel_path).name,
        "original_url": "https://upload.wikimedia.org/test_asset.jpg",
        "file_page_url": "https://commons.wikimedia.org/wiki/File:TestAsset.jpg",
        "download_url": "https://upload.wikimedia.org/test_asset.jpg",
        "mime_type": mime_type,
        "width": width,
        "height": height,
        "file_size_bytes": len(data),
        "association_type": "section_level",
        "association_evidence": "ARTICLE_DOM_BLOCK",
        "associated_section_id": "sec_000",
        "rights_status": "LICENSE_VERIFIED",
        "storage_variant": "ORIGINAL",
    }
    if derived_path is not None:
        asset_entry["derived_path"] = derived_path
    if derived_sha256 is not None:
        asset_entry["derived_sha256"] = derived_sha256
    if derived_kind is not None:
        asset_entry["derived_kind"] = derived_kind
    doc["image_assets"] = [asset_entry]
    return doc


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

    def test_mpo_source_normalized_to_jpeg_with_provenance(self):
        mpo_bytes = _make_mpo_bytes(48, 32, orientation=6)
        with Image.open(io.BytesIO(mpo_bytes)) as check_im:
            self.assertEqual(check_im.format, "MPO")
            self.assertGreaterEqual(getattr(check_im, "n_frames", 1), 2)

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            rel_path = "images/_assets/test_mpo.jpg"
            (root / "images" / "_assets").mkdir(parents=True)
            (root / rel_path).write_bytes(mpo_bytes)
            doc = _doc_with_asset("doc:mpo1", rel_path, mpo_bytes, "image/jpeg", 32, 48)
            source = root / "mpo.jsonl"
            source.write_text(json.dumps(doc), encoding="utf8")
            out = root / "bundle"
            manifest = export_bundle(source, root, out, ingest_mode="byte_verified")

            self.assertEqual(manifest["asset_verification_summary"]["mpo_normalized_unique_assets"], 1)
            self.assertEqual(manifest["asset_verification_summary"]["exif_transposed_unique_assets"], 1)
            asset_row = json.loads((out / "image_assets.jsonl").read_text(encoding="utf8"))
            self.assertEqual(asset_row["mime_type"], "image/jpeg")
            self.assertEqual(asset_row["sha256"], hashlib.sha256(mpo_bytes).hexdigest())
            self.assertEqual((asset_row["width"], asset_row["height"]), (32, 48))

            occ_row = json.loads((out / "document_images.jsonl").read_text(encoding="utf8"))
            src_media = occ_row["metadata"]["source_media"]
            self.assertEqual(src_media["pil_format"], "MPO")
            self.assertTrue(src_media["mpo_normalized"])
            self.assertEqual(src_media["exif_orientation"], 6)
            self.assertTrue(src_media["exif_transposed"])
            self.assertEqual((src_media["raw_width"], src_media["raw_height"]), (48, 32))
            self.assertEqual((src_media["display_width"], src_media["display_height"]), (32, 48))

    def test_exif_orientation_transposed_allowed_and_unrotated_swap_rejected(self):
        rotated_bytes = _make_jpeg_bytes(40, 20, orientation=6)
        unrot_bytes = _make_jpeg_bytes(40, 20, orientation=1)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "images" / "_assets").mkdir(parents=True)
            (root / "images" / "_assets" / "rot6.jpg").write_bytes(rotated_bytes)
            (root / "images" / "_assets" / "rot1.jpg").write_bytes(unrot_bytes)

            ok_doc = _doc_with_asset("doc:rot6", "images/_assets/rot6.jpg", rotated_bytes, "image/jpeg", 20, 40)
            ok_src = root / "ok.jsonl"
            ok_src.write_text(json.dumps(ok_doc), encoding="utf8")
            manifest = export_bundle(ok_src, root, root / "ok_bundle", ingest_mode="byte_verified")
            self.assertEqual(manifest["asset_verification_summary"]["exif_transposed_unique_assets"], 1)
            occ_row = json.loads((root / "ok_bundle" / "document_images.jsonl").read_text(encoding="utf8"))
            self.assertEqual(occ_row["metadata"]["source_media"]["dimension_match_basis"], "EXIF_TRANSPOSED_DISPLAY")

            bad_doc = _doc_with_asset("doc:rot1", "images/_assets/rot1.jpg", unrot_bytes, "image/jpeg", 20, 40)
            bad_src = root / "bad.jsonl"
            bad_src.write_text(json.dumps(bad_doc), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "ASSET_METADATA_MISMATCH"):
                export_bundle(bad_src, root, root / "bad_bundle", ingest_mode="byte_verified")

    def test_derived_rgb_verified_distinct_from_source_and_negative_controls(self):
        orig_webp = _make_webp_bytes(200, 100)
        deriv_jpg = _make_jpeg_bytes(100, 50)
        deriv_sha = hashlib.sha256(deriv_jpg).hexdigest()

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "images" / "_assets").mkdir(parents=True)
            (root / "images" / "_rgb").mkdir(parents=True)
            (root / "images" / "_assets" / "orig.webp").write_bytes(orig_webp)
            (root / "images" / "_rgb" / f"{deriv_sha}.jpg").write_bytes(deriv_jpg)

            ok_doc = _doc_with_asset(
                "doc:deriv_ok",
                "images/_assets/orig.webp",
                orig_webp,
                "image/webp",
                200,
                100,
                derived_path=f"images/_rgb/{deriv_sha}.jpg",
                derived_sha256=deriv_sha,
                derived_kind="RGB_DERIVATIVE",
            )
            ok_src = root / "ok.jsonl"
            ok_src.write_text(json.dumps(ok_doc), encoding="utf8")
            out = root / "bundle_ok"
            manifest = export_bundle(ok_src, root, out, ingest_mode="byte_verified")

            self.assertEqual(manifest["asset_verification_summary"]["derived_rgb_verified_unique_assets"], 1)
            asset_row = json.loads((out / "image_assets.jsonl").read_text(encoding="utf8"))
            self.assertEqual(asset_row["mime_type"], "image/webp")
            self.assertEqual(asset_row["sha256"], hashlib.sha256(orig_webp).hexdigest())
            self.assertEqual((asset_row["width"], asset_row["height"]), (200, 100))

            occ_row = json.loads((out / "document_images.jsonl").read_text(encoding="utf8"))
            deriv_meta = occ_row["metadata"]["normalized_derivative"]
            self.assertTrue(deriv_meta["verified"])
            self.assertEqual(deriv_meta["derived_sha256"], deriv_sha)
            self.assertEqual(deriv_meta["mime_type"], "image/jpeg")
            self.assertEqual(deriv_meta["mode"], "RGB")
            self.assertEqual((deriv_meta["width"], deriv_meta["height"]), (100, 50))

            # Negative 1: tampered derived bytes -> DERIVED_ASSET_HASH_MISMATCH
            (root / "images" / "_rgb" / f"{deriv_sha}.jpg").write_bytes(_make_jpeg_bytes(90, 45))
            with self.assertRaisesRegex(ValueError, "DERIVED_ASSET_HASH_MISMATCH"):
                export_bundle(ok_src, root, root / "bad_hash", ingest_mode="byte_verified")

            # Negative 2: missing derived file -> DERIVED_ASSET_MISSING
            (root / "images" / "_rgb" / f"{deriv_sha}.jpg").unlink()
            with self.assertRaisesRegex(ValueError, "DERIVED_ASSET_MISSING"):
                export_bundle(ok_src, root, root / "bad_missing", ingest_mode="byte_verified")

            # Negative 3: aspect-ratio swapped derivative -> DERIVED_ASSET_METADATA_MISMATCH
            swapped_jpg = _make_jpeg_bytes(50, 100)
            swapped_sha = hashlib.sha256(swapped_jpg).hexdigest()
            (root / "images" / "_rgb" / f"{swapped_sha}.jpg").write_bytes(swapped_jpg)
            swap_doc = _doc_with_asset(
                "doc:deriv_swap",
                "images/_assets/orig.webp",
                orig_webp,
                "image/webp",
                200,
                100,
                derived_path=f"images/_rgb/{swapped_sha}.jpg",
                derived_sha256=swapped_sha,
                derived_kind="RGB_DERIVATIVE",
            )
            swap_src = root / "swap.jsonl"
            swap_src.write_text(json.dumps(swap_doc), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "DERIVED_ASSET_METADATA_MISMATCH"):
                export_bundle(swap_src, root, root / "bad_swap", ingest_mode="byte_verified")

            # Negative 4: path escape -> DERIVED_ASSET_PATH_ESCAPE
            escape_doc = _doc_with_asset(
                "doc:deriv_escape",
                "images/_assets/orig.webp",
                orig_webp,
                "image/webp",
                200,
                100,
                derived_path="../outside.jpg",
                derived_sha256=deriv_sha,
                derived_kind="RGB_DERIVATIVE",
            )
            escape_src = root / "escape.jsonl"
            escape_src.write_text(json.dumps(escape_doc), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "DERIVED_ASSET_PATH_ESCAPE"):
                export_bundle(escape_src, root, root / "bad_escape", ingest_mode="byte_verified")

    def test_corrupt_single_frame_fails_closed(self):
        corrupt_jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 64
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            rel_path = "images/_assets/corrupt.jpg"
            (root / "images" / "_assets").mkdir(parents=True)
            (root / rel_path).write_bytes(corrupt_jpeg)
            doc = _doc_with_asset("doc:corrupt", rel_path, corrupt_jpeg, "image/jpeg", 10, 10)
            src = root / "corrupt.jsonl"
            src.write_text(json.dumps(doc), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "INVALID_IMAGE_BYTES"):
                export_bundle(src, root, root / "bad_corrupt", ingest_mode="byte_verified")

    def test_load_cli_require_byte_verified_gate(self):
        valid_jpg = _make_jpeg_bytes(32, 24)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            rel_path = "images/_assets/valid.jpg"
            (root / "images" / "_assets").mkdir(parents=True)
            (root / rel_path).write_bytes(valid_jpg)
            doc = _doc_with_asset("doc:cli_gate", rel_path, valid_jpg, "image/jpeg", 32, 24)
            src = root / "cli.jsonl"
            src.write_text(json.dumps(doc), encoding="utf8")

            byte_out = root / "byte_bundle"
            meta_out = root / "meta_bundle"
            export_bundle(src, root, byte_out, ingest_mode="byte_verified")
            export_bundle(src, None, meta_out, ingest_mode="metadata_only")

            pkg_root = Path(__file__).resolve().parents[1] / "SourceCode"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(pkg_root)

            ok_res = subprocess.run(
                [sys.executable, "-m", "preprocessing.section_ingest.load", "--bundle", str(byte_out), "--verify-only", "--require-byte-verified"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok_res.returncode, 0, ok_res.stderr)

            bad_res = subprocess.run(
                [sys.executable, "-m", "preprocessing.section_ingest.load", "--bundle", str(meta_out), "--verify-only", "--require-byte-verified"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_res.returncode, 0)
            self.assertIn("METADATA_ONLY_BUNDLE_REQUIRES_REMOTE_BYTES", bad_res.stderr)
