"""Đối chiếu kết quả hợp hạng với công thức vô hướng trên CPU."""

import unittest
from unittest.mock import patch

import numpy as np

from SourceCode.baseline.flat_hybrid_search import FlatHybridSearchEngine
from SourceCode.contracts import MultimodalQuery, SemEvalTextUnit
from SourceCode.encoders.text_encoder import DenseTextEncoder


class HybridSearchTest(unittest.TestCase):
    """Kiểm tra độ ổn định và biên đầu vào của hai kênh."""

    def setUp(self) -> None:
        passages = ("áo dài", "tuồng", "áo tứ thân", "áo dài", "ca trù", "tranh", "đàn bầu")
        units = [SemEvalTextUnit(str(i), "b", "d", text) for i, text in enumerate(passages)]
        self.engine = FlatHybridSearchEngine(units, DenseTextEncoder(dimension=16), k_rrf=13)

    def test_scalar_parity_ties_and_top_k(self) -> None:
        """Đối chiếu với phép sắp xếp ổn định của Python ở cả hai biên alpha."""
        encoder = self.engine.text_encoder
        self.assertEqual(encoder.encode([]).shape, (0, 16))
        for question in ("áo", "là", "tuồng và tranh"):
            lexical = self.engine.bm25_indexer.score(question)
            dense = encoder.compute_similarity(encoder.encode([question])[0], self.engine.corpus_embeddings)
            lexical_order = sorted(range(len(lexical)), key=lexical.__getitem__, reverse=True)
            dense_order = sorted(range(len(dense)), key=dense.__getitem__, reverse=True)
            for alpha, top_k in ((0.0, 1), (0.7, 2), (1.0, 2), (0.0, 1)):
                with self.subTest(question=question, alpha=alpha, top_k=top_k):
                    scores = [
                        (1 - alpha) / (14 + lexical_order.index(i)) + alpha / (14 + dense_order.index(i))
                        for i in range(len(lexical))
                    ]
                    indices = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:4 * top_k]
                    hits = self.engine.search(MultimodalQuery("q", question, alpha=alpha, top_k=top_k))
                    self.assertEqual(
                        [(h.rank, h.unit_id, h.score) for h in hits],
                        [(rank, str(i), float(scores[i])) for rank, i in enumerate(indices, 1)],
                    )

    def test_rejects_shape_mismatch_and_nonfinite_scores(self) -> None:
        """Không xếp hạng nếu một kênh thiếu điểm hoặc trả giá trị không hữu hạn."""
        query = MultimodalQuery("q", "áo")
        for values in (np.zeros(1), np.ones(7, dtype=complex), np.full(7, np.inf), np.full(7, np.nan)):
            with patch.object(self.engine.text_encoder, "compute_similarity", return_value=values):
                with self.assertRaises(ValueError):
                    self.engine.search(query)
        with patch.object(self.engine.bm25_indexer, "score", return_value=np.full(7, np.nan)):
            with self.assertRaisesRegex(ValueError, "BM25"):
                self.engine.search(query)

    def test_precision_near_tie(self) -> None:
        """Hai đoạn đổi vị trí khi alpha vượt 0,5 dù điểm float32 trùng nhau."""
        lexical = np.array([7, 6, 5, 4, 3, 2, 1], dtype=np.uint8)
        dense = lexical.copy()
        dense[:2] = [6, 7]
        with patch.object(self.engine.bm25_indexer, "score", return_value=lexical), patch.object(
            self.engine.text_encoder, "compute_similarity", return_value=dense
        ):
            for alpha, first in [(0.5, "0"), (0.50000001, "1"), (0.5, "0")]:
                hits = self.engine.search(MultimodalQuery("q", "áo", alpha=alpha))
                self.assertEqual(hits[0].unit_id, first)
                self.assertEqual(np.float32(hits[0].score), np.float32(hits[1].score))

    def test_repeated_scores_across_blocks(self) -> None:
        """Kiểm tra 400 ứng viên khi nhiều đoạn khác mã có cùng nội dung."""
        units = [SemEvalTextUnit(str(i), "b", "d", "tuồng") for i in range(513)]
        engine = FlatHybridSearchEngine(units, DenseTextEncoder(dimension=16))
        hits = engine.search(MultimodalQuery("q", "tuồng", top_k=np.uint8(100)))
        self.assertEqual([h.unit_id for h in hits], [str(i) for i in range(400)])

    def test_invalid_parameters(self) -> None:
        """Không để kiểu bool thay thế trọng số hoặc số lượng ứng viên."""
        units = self.engine.text_units
        for k in (-1, 1.25, True):
            with self.assertRaises(ValueError):
                FlatHybridSearchEngine(units, k_rrf=k)
        with self.assertRaises(ValueError):
            FlatHybridSearchEngine([units[0], units[0]])
        for options in ({"top_k": True}, {"top_k": 1.5}, {"alpha": False}):
            with self.assertRaises(ValueError):
                self.engine.search(MultimodalQuery("q", "áo", **options))
