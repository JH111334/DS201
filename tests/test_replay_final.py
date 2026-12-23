"""Kiểm tra chấm điểm theo câu."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.replay_final import FINAL, MODELS, _read_reference, _read_summary, replay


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

    def test_summary_rejects_wrong_model_count_duplicates_and_nonfinite_scores(self) -> None:
        """Một bảng đủ chín dòng vẫn có thể thiếu cấu hình hoặc sai đơn vị."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.csv"
            header = "model,n,EM_pct_A2,TokenF1_pct_A2\n"
            rows = [f"{model},3,10,55\n" for model in sorted(MODELS)]
            path.write_text(header + "".join(rows), encoding="utf8")
            self.assertEqual(_read_summary(path, 3)["B2"], (0.10, 0.55))
            for bad in ("other,3,10,55", "B2,3,10,55", "B1,2,10,55", "B1,3,nan,55", "B1,3,10,101"):
                with self.subTest(row=bad), self.assertRaises(ValueError):
                    path.write_text(header + bad + "\n" + "".join(rows[1:]), encoding="utf8")
                    _read_summary(path, 3)

    def test_tail_contract(self) -> None:
        """Lô cuối gồm hai câu phải nằm trong tập kích thước đã xác nhận."""
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            paths = ["configs/full_test.json", "results/test.json", "receipts/B3/contract.json"]
            for name in paths:
                (folder / name).parent.mkdir(parents=True)
                (folder / name).write_bytes((FINAL / name).read_bytes())
            count, scores = _read_reference(folder)
            self.assertEqual(count, 20418)
            self.assertEqual(tuple(scores), ("B1", "B2", "B3"))
            contract = folder / paths[-1]
            data = json.loads(contract.read_bytes())
            for width, allowed in ((32, [32, 16]), (16, [16, 2])):
                with self.subTest(width=width), self.assertRaises(ValueError):
                    data.update(decode_batch_size=width, allowed_decode_widths=allowed)
                    contract.write_text(json.dumps(data), encoding="utf8")
                    _read_reference(folder)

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
