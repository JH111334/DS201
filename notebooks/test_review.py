"""Đối chứng dương và âm cho chương trình kiểm tra kết quả."""
import unittest

from review import by_key, records, select_runs, token_f1, verify_answers, verify_files, verify_retrieval


class ReviewTest(unittest.TestCase):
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
