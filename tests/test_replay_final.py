"""Kiểm tra chấm điểm theo câu."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.replay_final import replay


class ReplayTest(unittest.TestCase):
    def test_alias_and_duplicates(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.csv"
            header = "query_id,reference,B1,B2,B3\n"
            row = "1,Tuồng,TUỒNG!,Tuong,NA\n"
            path.write_text(header + row, encoding="utf8")
            scores = replay(path, 1)
            self.assertEqual(scores["B1"], (1, 1))
            self.assertEqual(scores["B2"], (0, 0))
            with self.assertRaises(ValueError):
                replay(path, 2)
            path.write_text(header + row * 2, encoding="utf8")
            with self.assertRaises(ValueError):
                replay(path, 2)

    def test_blob_prefix_per_file(self) -> None:
        """Kiểm tra tệp có độ dài khác nhau và tệp bị thay đổi cùng độ dài."""
        import hashlib
        import runpy

        path = Path(__file__).resolve().parents[1] / "SourceCode/wiki1421_b64/gv/scripts/gv_visual_graph"
        module = runpy.run_path(str(path / "gv_hf_revision.py"))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {}
            for name, data in (("a", b"1"), ("b", b"123")):
                (root / name).write_bytes(data)
                blob = f"blob {len(data)}\0".encode() + data
                files[name] = {"size": len(data), "git_blob_sha1": hashlib.sha1(blob, usedforsecurity=False).hexdigest()}
            pin = module["ModelPin"]("fixture", root.name, files)
            module["verify_snapshot"](root, pin)
            (root / "b").write_bytes(b"456")
            with self.assertRaises(RuntimeError):
                module["verify_snapshot"](root, pin)
