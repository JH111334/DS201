"""Đối chiếu kết quả hợp hạng với công thức vô hướng trên CPU."""

import unittest
from unittest.mock import patch

import numpy as np

from SourceCode.baseline.flat_hybrid_search import FlatHybridSearchEngine
from SourceCode.contracts import MultimodalQuery, SemEvalTextUnit
from SourceCode.encoders.text_encoder import DenseTextEncoder


class HybridSearchTest(unittest.TestCase):
    def setUp(self) -> None:
        passages = ("áo dài", "tuồng", "áo tứ thân", "áo dài", "ca trù", "tranh", "đàn bầu")
        units = [SemEvalTextUnit(str(i), "b", "d", text) for i, text in enumerate(passages)]
        self.engine = FlatHybridSearchEngine(units, DenseTextEncoder(dimension=16), k_rrf=13)

    def test_scalar_parity_ties_and_top_k(self) -> None:
        """Bảo toàn cả điểm float32, thứ tự đồng điểm và giới hạn bốn lần K."""
        encoder = self.engine.text_encoder
        self.assertEqual(encoder.encode([]).shape, (0, 16))
        for question in ("áo", "là", "tuồng và tranh"):
            lexical = self.engine.bm25_indexer.score(question)
            dense = encoder.compute_similarity(encoder.encode([question])[0], self.engine.corpus_embeddings)
            lexical_order = np.argsort(-lexical).tolist()
            dense_order = np.argsort(-dense).tolist()
            for alpha, top_k in ((0.0, 1), (0.7, 2), (1.0, 2), (0.0, 1)):
                with self.subTest(question=question, alpha=alpha, top_k=top_k):
                    scores = np.array([
                        (1 - alpha) / (14 + lexical_order.index(i)) + alpha / (14 + dense_order.index(i))
                        for i in range(len(lexical))
                    ], dtype=np.float32)
                    indices = np.argsort(-scores)[:4 * top_k]
                    hits = self.engine.search(MultimodalQuery("q", question, alpha=alpha, top_k=top_k))
                    self.assertEqual(
                        [(h.rank, h.unit_id, h.score) for h in hits],
                        [(rank, str(i), float(scores[i])) for rank, i in enumerate(indices, 1)],
                    )

    def test_rejects_shape_mismatch_and_nonfinite_scores(self) -> None:
        query = MultimodalQuery("q", "áo")
        for values in (np.zeros(1), np.full(7, np.inf), np.full(7, np.nan)):
            with patch.object(self.engine.text_encoder, "compute_similarity", return_value=values):
                with self.assertRaises(ValueError):
                    self.engine.search(query)
        with patch.object(self.engine.bm25_indexer, "score", return_value=np.full(7, np.nan)):
            with self.assertRaisesRegex(ValueError, "BM25"):
                self.engine.search(query)
