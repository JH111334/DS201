"""Kiểm xếp hạng có phạm vi, cổng nguồn và fallback của Stage 2."""

from __future__ import annotations

import unittest

import numpy as np

from ds201_temporal_learning.graph.wiki1421_retrieval import (
    Candidate,
    Edge,
    Entity,
    RetrievalIndex,
    Scope,
    Stage2Config,
)


class Wiki1421RetrievalTests(unittest.TestCase):
    """So đầu ra Stage 2 theo từng invariant của shortlist và graph."""

    def test_two_distinct_entities_change_flat_order_and_legacy_preserves_tie(self) -> None:
        """Đo tác dụng của entity thứ hai trong cùng bài."""
        scope = Scope("doc-a", "r1")
        units = (Candidate("u-old", scope), Candidate("u-aspect", scope))
        entities = (Entity("a", (), (scope,), 0), Entity("b", (), (scope,), 1))
        entity_matrix = np.array([[1.0, 0.0], [0.8, 0.6]], dtype=np.float32)
        index = RetrievalIndex(entities, (), entity_matrix, np.zeros((0, 2), dtype=np.float32))
        feature = {"u-old": ["a"], "u-aspect": ["a", "a", "b"]}
        query = entity_matrix[0]

        flat = index.select(units, "Họa tiết là gì?", query, query, unit_entities=feature)
        legacy = index.select(
            units,
            "Họa tiết là gì?",
            query,
            query,
            unit_entities=feature,
            config=Stage2Config(legacy_entity_bonus=True),
        )
        self.assertEqual(flat.flat_unit_ids, ("u-aspect", "u-old"))
        self.assertEqual(legacy.flat_unit_ids, ("u-old", "u-aspect"))
        self.assertIsNone(flat.flat_fallback_reason)
        self.assertEqual(flat.graph_fallback_reason, "NO_ELIGIBLE_ONE_HOP_EDGE")

    def test_graph_only_expands_verified_edges_in_seed_scope(self) -> None:
        """Chặn cạnh ngoài scope, lệch revision, candidate và quote chưa kiểm."""
        a = Scope("doc-a", "r1")
        b = Scope("doc-b", "r1")
        a_old = Scope("doc-a", "r0")
        units = (Candidate("u-a", a), Candidate("u-b", b))
        entities = (Entity("hub", ("Trống đồng",), (a,), 0),)
        edges = (
            Edge(
                "good", "hub", "lit_gi_1", a, "q-good", ("outside-1", "outside-2"), 0, verified=True
            ),
            Edge("other-doc", "hub", "b", b, "q-other", ("u-b",), 1, verified=True),
            Edge("old", "hub", "a", a_old, "q-old", ("u-a",), 2, verified=True),
            Edge(
                "candidate",
                "hub",
                "c",
                a,
                "q-candidate",
                ("u-a",),
                3,
                final_status="candidate",
                verified=True,
            ),
            Edge("unverified", "hub", "d", a, "q-unverified", ("u-a",), 4),
            Edge("literal-hop", "lit_gi_1", "e", a, "q-other-hop", ("u-a",), 5, verified=True),
        )
        query = np.asarray([1.0, 0.0], dtype=np.float32)
        index = RetrievalIndex(entities, edges, query[None, :], np.tile(query, (6, 1)))

        selected = index.select(units, "Trống đồng", query, query)
        self.assertEqual(tuple(e.edge.relation_id for e in selected.edges), ("good",))
        self.assertEqual(selected.edges[0].edge.unit_ids, ("outside-1", "outside-2"))
        self.assertEqual(selected.flat_unit_ids, ("u-a", "u-b"))
        self.assertEqual(selected.flat_fallback_reason, "NO_ENTITY_UNIT_SUPPORT")
        self.assertIsNone(selected.graph_fallback_reason)

    def test_graph_scores_all_seed_edges_before_budget_with_soft_doc_prior(self) -> None:
        """Dùng điểm relation và prior thực, sau đó áp giới hạn node."""
        a = Scope("doc-a", "r1")
        b = Scope("doc-b", "r1")
        candidates = (Candidate("u-a", a), Candidate("u-b", b))
        entities = (Entity("a", (), (a,), 0), Entity("b", (), (b,), 1))
        edges = (
            Edge("edge-a", "a", "x", a, "q-a", ("u-a",), 0, verified=True),
            Edge("edge-b", "b", "y", b, "q-b", ("u-b",), 1, verified=True),
        )
        query = np.asarray([1.0, 0.0], dtype=np.float32)
        entity_matrix = np.asarray([[1.0, 0.0], [0.8, 0.6]], dtype=np.float32)
        close = np.asarray([[0.78, 0.6257795], [0.80, 0.60]], dtype=np.float32)
        index = RetrievalIndex(entities, edges, entity_matrix, close)
        kwargs = {"max_nodes": 2, "max_relations": 1}
        without_prior = index.select(
            candidates,
            "Nơi tổ chức?",
            query,
            query,
            config=Stage2Config(doc_prior_weight=0.0, **kwargs),
        )
        with_prior = index.select(
            candidates, "Nơi tổ chức?", query, query, config=Stage2Config(**kwargs)
        )

        self.assertEqual(without_prior.edges[0].edge.relation_id, "edge-b")
        self.assertEqual(with_prior.edges[0].edge.relation_id, "edge-a")
        self.assertGreater(with_prior.edges[0].score, with_prior.edges[0].cosine)
        self.assertEqual(len(with_prior.edges), 1)

    def test_diacritics_and_ambiguous_aliases_need_cosine_margin(self) -> None:
        """Alias NFC giữ dấu và không được tự nâng hạng khi đa nghĩa."""
        scope = Scope("doc-a", "r1")
        entities = (Entity("a", ("Huế",), (scope,), 0), Entity("b", ("Huế",), (scope,), 1))
        query = np.asarray([1.0, 0.0], dtype=np.float32)
        matrix = np.asarray([[0.8, 0.6], [0.79, 0.61310685]], dtype=np.float32)
        index = RetrievalIndex(entities, (), matrix, np.zeros((0, 2), dtype=np.float32))
        units = (Candidate("u-a", scope),)
        ambiguous = index.select(units, "Huế", query, query, config=Stage2Config(alias_margin=0.03))
        separated = index.select(
            units, "Hue\u0302\u0301", query, query, config=Stage2Config(alias_margin=0.005)
        )
        no_diacritics = index.select(
            units, "Hue", query, query, config=Stage2Config(alias_margin=0.005)
        )
        self.assertFalse(any(s.alias_match for s in ambiguous.seeds))
        self.assertTrue(separated.seeds[0].alias_match)
        self.assertFalse(any(s.alias_match for s in no_diacritics.seeds))

    def test_repeat_and_weak_evidence_preserve_anchor(self) -> None:
        """Kết quả Flat lặp lại sau lượt Graph và giữ anchor khi thiếu seed."""
        scope = Scope("doc-a", "r1")
        units = (Candidate("u2", scope), Candidate("u1", scope))
        entities = (Entity("a", (), (scope,), 0),)
        matrix = np.asarray([[1.0, 0.0]], dtype=np.float32)
        edge = Edge("r", "a", "b", scope, "q", ("u1",), 0, verified=True)
        index = RetrievalIndex(entities, (edge,), matrix, matrix)
        weak_query = np.asarray([0.0, 1.0], dtype=np.float32)
        before = index.select(units, "Câu chung", weak_query, weak_query)
        graph = index.select(units, "Câu có liên quan", matrix[0], matrix[0])
        after = index.select(units, "Câu chung", weak_query, weak_query)

        self.assertEqual(before, after)
        self.assertEqual(after.flat_unit_ids, ("u2", "u1"))
        self.assertEqual(after.graph_fallback_reason, "NO_SCOPED_ENTITY_SEED")
        self.assertEqual(len(graph.edges), 1)

    def test_invalid_vector_candidate_and_literal_rows_fail_closed(self) -> None:
        """Từ chối input không đủ điều kiện ở biên ranking."""
        scope = Scope("doc-a", "r1")
        matrix = np.asarray([[1.0, 0.0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Typed literal"):
            RetrievalIndex((Entity("lit_gi_1", (), (scope,), 0),), (), matrix, matrix)
        index = RetrievalIndex((Entity("a", (), (scope,), 0),), (), matrix, matrix)
        with self.assertRaisesRegex(ValueError, "chưa chuẩn hóa"):
            index.select((Candidate("u", scope),), "Câu hỏi", matrix[0] * 2, matrix[0])
        with self.assertRaisesRegex(ValueError, "revision"):
            index.select(
                (Candidate("u", scope), Candidate("v", Scope("doc-a", "r0"))),
                "Câu hỏi",
                matrix[0],
                matrix[0],
            )


if __name__ == "__main__":
    unittest.main()
