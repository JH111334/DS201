import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.score_vqa import answer_scores, score_run
from scripts.verify_image_handoff import checksums, verify_files


class HandoffTests(unittest.TestCase):
    def test_checksums_reject_duplicate_and_escaped_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "SHA256SUMS.txt"
            digest = "1" * 64
            for names in (["a.jpg", "a.jpg"], ["../a.jpg"], ["C:/a.jpg"]):
                with self.subTest(names=names):
                    path.write_text("".join(f"{digest}  {name}\n" for name in names), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "INVALID_OR_DUPLICATE_CHECKSUM_ENTRY"):
                        checksums(path)

    def test_changed_image_bytes_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "image.jpg"
            file.write_bytes(b"original")
            expected = {file.name: hashlib.sha256(b"original").hexdigest()}
            self.assertEqual(verify_files(root, expected), len(b"original"))
            file.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "CHECKSUM_MISMATCH"):
                verify_files(root, expected)

    def test_scorer_normalization_and_scope(self) -> None:
        self.assertEqual(answer_scores("HA\u0301T xoan!", "Hát xoan.", False), (1, 1))
        self.assertEqual(answer_scores("hát hát", "hát xoan", False), (0, 0.5))
        self.assertEqual(answer_scores("áo", "ao", False), (0, 0))
        self.assertEqual(answer_scores("Huế", "Huế", True), (0, 0))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            row = {"query_id": "q1", "prediction": "Huế", "abstained": False}
            refs = {"q1": {"answer": "Huế"}}
            for rows in ([], [row, row], [dict(row, query_id="q2")], [dict(row, abstained="false")]):
                with self.subTest(rows=rows):
                    path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        score_run(path, ["q1"], refs)
            path.write_text(json.dumps(row), encoding="utf-8")
            self.assertEqual(score_run(path, ["q1"], refs)[1]["em"], 1)
