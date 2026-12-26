"""Kiểm tra chấm điểm theo câu."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.replay_final import (
    FINAL, MODELS, _read_reference, _read_summary, exact_match_states, paired_counts, replay, verify_states,
)


class ReplayTest(unittest.TestCase):
    """Kiểm tra hợp đồng điểm số và đối chiếu dự đoán gốc."""

    def test_all_match_states(self) -> None:
        """Mỗi tổ hợp có đúng một câu, gồm cả trường hợp cả ba nhánh đều sai."""
        with TemporaryDirectory() as temp:
            path = Path(temp) / "states.csv"
            rows = ["query_id,reference,B1,B2,B3"]
            for i in range(8):
                answers = ",".join("Đàn đáy" if x == "1" else "Đàn bầu" for x in f"{i:03b}")
                rows.append(f"{i},Đàn đáy,{answers}")
            path.write_text("\n".join(rows), encoding="utf-8-sig")
            self.assertEqual(exact_match_states(path, 8), {f"{i:03b}": 1 for i in range(8)})
            with self.assertRaises(ValueError):
                exact_match_states(path, 9)
            path.write_text("\n".join(rows + rows[1:2]), encoding="utf8")
            with self.assertRaises(ValueError):
                exact_match_states(path, 9)

    def test_real_transition_counts(self) -> None:
        """Đếm các lần sửa đúng rồi mất khớp, không suy từ hiệu trung bình."""
        states = verify_states()
        self.assertEqual(sum(states.values()), 20418)
        self.assertEqual((states["011"], states["010"], states["001"]), (81, 113, 201))
        self.assertEqual(states["011"] + states["010"], 194)
        self.assertEqual(sum(states.values()) - states["000"], 1542)

    def test_paired_export(self) -> None:
        """Tính lại toàn bộ sáu hàng so sánh, gồm cả trường hợp hai nhánh cùng sai."""
        import csv
        path = FINAL.parents[1] / "results/vqa/paired_counts.csv"
        with path.open(encoding="utf8", newline="") as stream:
            expected = list(csv.DictReader(stream))
        actual = paired_counts(FINAL / "results/201FINAL.csv", 20418)
        self.assertEqual([{k: str(v) for k, v in row.items()} for row in actual], expected)

    def test_reversed_predictions(self) -> None:
        """Đảo thứ tự câu không làm đổi thống kê, giữ nguyên dấu và chuỗi NA."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.csv"
            header = "query_id,reference,B1,B2,B3\n"
            rows = ["a,Xe bò,Xe bò,Xe lam,Xe bò\n", "b,NA,Nam,NA,NA\n", "c,Tuồng,Tuong,Sai,Tuồng\n"]
            for order in (rows, rows[::-1]):
                path.write_text(header + "".join(order), encoding="utf8")
                first = paired_counts(path, 3)[0]
                self.assertEqual((first["wins"], first["ties"], first["losses"]), (1, 1, 1))
            for bad in [" a,Tuồng,A,B,C", "a,Tuồng,A,B", "a,Tuồng,A,B,C,D"]:
                path.write_text(header + bad, encoding="utf8")
                with self.assertRaises(ValueError):
                    paired_counts(path, 1)

    def test_alias_and_duplicates(self) -> None:
        """Phân biệt chữ hoa, dấu tiếng Việt và mã câu trùng."""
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
