import hashlib
import json
import tempfile
import unicodedata
import unittest
from pathlib import Path

from PIL import Image

from preprocessing.section_ingest.assets import _verify_local_image_bytes
from scripts.score_vqa import answer_scores, score_run


class PilotEvaluationTest(unittest.TestCase):
    def test_unicode_and_token_multiplicity(self):
        self.assertEqual(answer_scores("  " + unicodedata.normalize("NFD", "HÁT Xoan!"), "Hát xoan.", False), (1, 1))
        self.assertEqual(answer_scores("Hát hát", "Hát xoan", False), (0, 0.5))
        self.assertEqual(answer_scores("áo", "ao", False), (0, 0))
        self.assertEqual(answer_scores("12,5%", "125", False), (0, 0))
        self.assertEqual(answer_scores("Huế", "Huế", True), (0, 0))

    def test_prediction_scope_and_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "run.jsonl"
            refs = {"q1": {"answer": "Huế"}}
            row = {"query_id": "q1", "prediction": "Huế", "abstained": False}
            for rows in [[], [row, row], [dict(row, query_id="x")], [dict(row, abstained="false")],
                         [dict(row, latency_ms=-1)]]:
                with self.subTest(rows=rows):
                    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf8")
                    with self.assertRaises(ValueError):
                        score_run(p, list(refs), refs)

    def test_raw_raster_and_exif_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = Image.new("RGB", (12, 7))
            exif = Image.Exif()
            for orientation in (1, 6):
                exif[274] = orientation
                p = root / "photo.jpg"
                photo.save(p, exif=exif)
                asset = dict(local_path=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                             width=7, height=12, mime_type="image/jpeg")
                if orientation == 1:
                    with self.assertRaisesRegex(ValueError, "ASSET_METADATA_MISMATCH"):
                        _verify_local_image_bytes(asset, root)
                else:
                    self.assertEqual(_verify_local_image_bytes(asset, root)[2:], (12, 7, "image/jpeg"))
                    for change, reason in [({"width": 9}, "METADATA"), ({"mime_type": "image/png"}, "METADATA"),
                                           ({"sha256": "0" * 64}, "HASH")]:
                        with self.assertRaisesRegex(ValueError, f"ASSET_{reason}_MISMATCH"):
                            _verify_local_image_bytes(dict(asset, **change), root)

    def test_mpo_jpeg_container(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = Image.new("RGB", (12, 7))
            p = root / "pair.mpo"
            photo.save(p, format="MPO", save_all=True, append_images=[photo.copy()])
            with Image.open(p) as image:
                self.assertEqual(image.format, "MPO")
            asset = dict(local_path=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                         width=12, height=7, mime_type="image/jpeg")
            self.assertEqual(_verify_local_image_bytes(asset, root)[2:], (12, 7, "image/jpeg"))
