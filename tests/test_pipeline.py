"""Kiểm failure boundaries và replay fixture của pipeline chung."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

from mkg_rag.contracts import Evidence, Query
from mkg_rag.data.manifest import load_fixture, validate_group_split
from mkg_rag.evaluation.metrics import recall_at_k
from mkg_rag.graph.validation import validate_graph
from mkg_rag.pipeline import run
from mkg_rag.retrieval.lexical import retrieve_graph

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    """Chặn leakage, provenance lỗi và compute chưa được mở."""

    def setUp(self) -> None:
        """Nạp fixture do nhóm viết và config CPU."""
        self.documents, self.evidence, self.query = load_fixture(ROOT / "fixtures/pilot.json")
        self.config = json.loads((ROOT / "configs/baseline.json").read_text(encoding="utf-8"))

    def test_replay_is_deterministic_and_generation_stays_closed(self) -> None:
        """Giữ ranking/hash contract ổn định và không bịa đáp án."""
        result = run(self.query, self.documents, self.evidence, self.config)
        self.assertEqual(result, run(self.query, self.documents, self.evidence, self.config))
        self.assertEqual(result["document_ids"], ["d1"])
        self.assertEqual(result["evidence_ids"], ["n1", "n2"])
        self.assertIsNone(result["answer"])
        self.assertTrue(result["abstained"])
        self.assertEqual(result["generation_status"], "NOT_RUN")

    def test_no_match_abstains_without_unrelated_graph(self) -> None:
        """Không trả evidence không liên quan khi lexical recall rỗng."""
        result = run(Query("q2", "i2", "từkhôngcó"), self.documents, self.evidence, self.config)
        self.assertEqual(result["document_ids"], [])
        self.assertEqual(result["evidence_ids"], [])

    def test_visual_region_invalid_cases_fail_closed(self) -> None:
        """Chặn NaN, bbox âm, diện tích rỗng và thiếu region."""
        for bbox in (None, (-0.1, 0, 1, 1), (0.5, 0.5, 0.5, 1), (0, 0, float("nan"), 1)):
            with self.assertRaises(ValueError):
                Evidence("x", "d1", "text", "fixture://x", "visual", bbox)

    def test_dangling_and_cross_document_edges_fail(self) -> None:
        """Không merge offline xuyên document hoặc dùng edge mồ côi."""
        for neighbor in ("missing", "n3"):
            evidence = [replace(self.evidence[0], neighbors=(neighbor,)), *self.evidence[1:]]
            with self.assertRaises(ValueError):
                validate_graph(self.documents, evidence)

    def test_graph_search_respects_document_scope_and_budget(self) -> None:
        """Không trả node ngoài recall hoặc vượt evidence budget."""
        result = retrieve_graph("bảo tàng", ["d1"], self.evidence, 1)
        self.assertEqual(len(result), 1)
        self.assertNotIn("n3", result)

    def test_group_leakage_is_rejected(self) -> None:
        """Chặn group dùng đồng thời train và test."""
        with self.assertRaises(ValueError):
            validate_group_split({"train": ["entity1"], "test": ["entity1"]})
        validate_group_split({"train": ["entity1"], "test": ["entity2"]})

    def test_every_execution_gate_must_be_explicitly_false(self) -> None:
        """Chặn gate thiếu hoặc vô tình mở inference/training/download."""
        for key in ("inference_enabled", "training_enabled", "dataset_download_enabled", "model_download_enabled"):
            for value in (True, None):
                config = dict(self.config, **{key: value})
                with self.assertRaises(ValueError):
                    run(self.query, self.documents, self.evidence, config)

    def test_recall_requires_judged_gold_and_counts_unique_evidence(self) -> None:
        """Giữ denominator gold thật, không nâng fixture thành benchmark."""
        self.assertEqual(recall_at_k(["a", "a"], {"a", "b"}, 2), 0.5)
        with self.assertRaises(ValueError):
            recall_at_k(["a"], set(), 1)


if __name__ == "__main__":
    unittest.main()
