"""Đối chứng dương và âm cho chương trình kiểm tra kết quả."""
import unittest
from unittest.mock import patch

import review
from review import config

from review import by_key, records, select_runs, token_f1, verify_answers, verify_files, verify_retrieval


class ReviewTest(unittest.TestCase):
    """Mỗi ca thay một đầu vào trong bộ nhớ, không sửa kết quả gốc."""

    def test_validation_test_pairing(self) -> None:
        """Bỏ từng lượt và tráo checkpoint mà vẫn giữ nguyên số hàng."""
        path = "retrieval/all_runs.csv"
        rows = records(path)
        for i, row in enumerate(rows):
            if row["phase"] != "full":
                continue
            variants = [rows[:i] + rows[i + 1:]]
            if row["system"].startswith("Q"):
                variants.append(rows[:i] + [dict(row, weights_sha256="0" * 64)] + rows[i + 1:])
            for edited in variants:
                with self.subTest(index=i, length=len(edited)), patch.object(
                    review, "records", side_effect=lambda k, v=edited: v if k == path else records(k)
                ), self.assertRaises(ValueError):
                    verify_retrieval()

    def test_recipe_drift(self) -> None:
        """Cấu hình phải khớp giữa bước học, giải mã và chấm điểm."""
        for file, field, value in (
            ("train", "training_arguments.max_steps", 126),
            ("train", "training_arguments.learning_rate", 0.001),
            ("full_test", "tail_B3", 0),
            ("full_test", "split", "val"),
            ("stage2", "h1_rrf_k", 1),
            ("generation", "V6-RAFT.parent", "G1"),
            ("adapter_config", "r", 8),
            ("semantic", "n_per_arm", 20416),
            ("retrieval", "training.grad_accum", 4),
        ):
            path = f"config/{file}.json"
            edited = config(path)
            obj = edited
            *parents, last = field.split(".")
            for parent in parents:
                obj = obj[parent]
            obj[last] = value
            with self.subTest(field=field), patch.object(
                review, "config", side_effect=lambda k, v=edited, target=path: v if k == target else config(k)
            ), self.assertRaises(ValueError):
                (verify_retrieval if file == "retrieval" else verify_answers)()

    def test_tables(self) -> None:
        """Phát hiện tráo dự đoán, mất dòng, lặp cặp và nhật ký lỗi."""
        for path, field, value in (
            ("vqa/models.csv", "column", "B2"),
            ("vqa/models.csv", "source_SHA256", "0" * 64),
            ("training/pangea.csv", "loss", "NaN"),
            ("training/qwen.csv", "step", "5900"),
            ("vqa/report_ci.csv", "metric", "other"),
            ("retrieval/paired_ci.csv", "r10_ci95_low", "1"),
            ("retrieval/cross_paired_ci.csv", "mrr10_ci95_high", "-1"),
        ):
            rows = records(path)
            wrong = rows[:-1] + [{**rows[-1], field: value}]
            for edited in (wrong, rows[:-1], rows[:-1] + [rows[0]]):
                with self.subTest(path=path, field=field), patch.object(
                    review, "records", side_effect=lambda k, v=edited, target=path: v if k == target else records(k)
                ), self.assertRaises(ValueError):
                    (verify_retrieval if path.startswith("retrieval") else verify_answers)()

    def test_manifest_coverage(self) -> None:
        """Không cho phép bỏ qua tệp bằng cách xóa mã băm."""
        manifest = config("sha256.json")
        for path in manifest:
            edited = manifest.copy()
            del edited[path]
            with self.subTest(path=path), patch.object(review, "config", return_value=edited):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    verify_files()

    def test_evidence(self) -> None:
        verify_files()
        self.assertEqual(len(verify_retrieval()), 8)
        self.assertEqual(len(verify_answers()), 9)

    def test_full_test_excludes_validation_and_smoke(self) -> None:
        rows = records("retrieval/all_runs.csv")
        sample = select_runs(rows)
        self.assertEqual(sum(map(len, sample.values())), 16)
        rows.extend(row.copy() for row in rows.copy() if row["split"] == "val")
        self.assertEqual(select_runs(rows), sample)

    def test_seed_substitution_at_constant_size(self) -> None:
        rows = records("retrieval/all_runs.csv")
        row = next(r for r in rows if r["split"] == "test" and r["seed"] == "17")
        row["seed"] = "42"
        with self.assertRaisesRegex(ValueError, "seed"):
            select_runs(rows)

    def test_duplicate_and_nonfinite(self) -> None:
        with self.assertRaises(ValueError):
            by_key([{"id": "a"}, {"id": "a"}], "id")
        rows = records("retrieval/all_runs.csv")
        next(r for r in rows if r["split"] == "test")["mrr@10"] = "nan"
        with self.assertRaises(ValueError):
            select_runs(rows)

    def test_f1_preserves_multiplicity(self) -> None:
        self.assertEqual(token_f1("xe xe", "xe bò"), 0.5)
        self.assertEqual(token_f1("", "xe bò"), 0.0)
        self.assertEqual(token_f1("tuồng", "tuong"), 0.0)


if __name__ == "__main__":
    unittest.main()
