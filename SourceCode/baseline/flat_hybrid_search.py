"""Hợp nhất thứ hạng BM25 và truy xuất vector cho từng đoạn văn."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Sequence

import numpy as np

try:
    from contracts import MultimodalQuery, SemEvalTextUnit, TextUnitHit
except (ImportError, ValueError):
    from SourceCode.contracts import MultimodalQuery, SemEvalTextUnit, TextUnitHit
try:
    from encoders.text_encoder import BM25Indexer, DenseTextEncoder
except (ImportError, ValueError):
    from SourceCode.encoders.text_encoder import BM25Indexer, DenseTextEncoder
try:
    from errors import ProjectContractError
except (ImportError, ValueError):
    from SourceCode.errors import ProjectContractError


def _descending_ranks(scores: np.ndarray, label: str) -> np.ndarray:
    """Gán hạng từ một, ưu tiên thứ tự kho khi điểm bằng nhau."""
    if scores.dtype.kind not in "iuf":
        raise ValueError(f"{label} cần điểm số thực")
    if not np.all(np.isfinite(scores)):
        raise ValueError(f"{label} scores contain NaN or Inf values")
    # Đảo hai lần để giữ thứ tự đồng điểm mà không đổi dấu số nguyên không dấu.
    order = len(scores) - 1 - np.argsort(scores[::-1], kind="stable")[::-1]
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


class FlatHybridSearchEngine:
    """Tìm đoạn theo câu hỏi trước khi gom các đoạn cùng bài."""

    def __init__(
        self,
        text_units: Sequence[SemEvalTextUnit],
        text_encoder: DenseTextEncoder | None = None,
        k_rrf: int = 60,
    ) -> None:
        """Lập hai chỉ mục theo cùng thứ tự đoạn, dùng chung hằng số RRF."""
        if isinstance(k_rrf, bool) or not isinstance(k_rrf, Integral) or k_rrf < 0:
            raise ProjectContractError("k_rrf phải là số nguyên không âm")
        if not text_units:
            raise ProjectContractError("text_units cannot be empty for FlatHybridSearchEngine")

        self.text_units = tuple(text_units)
        if len({unit.unit_id for unit in self.text_units}) != len(self.text_units):
            raise ProjectContractError("Mã đoạn bị trùng")
        self.k_rrf = int(k_rrf)
        self.text_encoder = text_encoder or DenseTextEncoder()

        corpus_texts = [u.text for u in self.text_units]
        self.bm25_indexer = BM25Indexer().fit(corpus_texts)

        self.corpus_embeddings = self.text_encoder.encode(corpus_texts)

    def search(self, query: MultimodalQuery) -> list[TextUnitHit]:
        """Dùng alpha cho kênh vector và 1 − alpha cho BM25."""
        if isinstance(query.top_k, bool) or not isinstance(query.top_k, Integral) or not 1 <= query.top_k <= 100:
            raise ProjectContractError("top_k phải là số nguyên từ 1 đến 100")
        if isinstance(query.alpha, bool) or not isinstance(query.alpha, Real) or not 0 <= query.alpha <= 1:
            raise ProjectContractError("alpha phải là trọng số từ 0 đến 1")
        n_units = len(self.text_units)

        bm25_scores = self.bm25_indexer.score(query.question_text)
        q_vec = self.text_encoder.encode([query.question_text])[0]
        dense_scores = self.text_encoder.compute_similarity(q_vec, self.corpus_embeddings)
        if dense_scores.shape != bm25_scores.shape or bm25_scores.shape != (n_units,):
            raise ValueError("Mỗi kênh phải trả đúng một điểm cho mỗi đoạn")
        lexical_ranks = _descending_ranks(bm25_scores, "BM25")
        dense_ranks = _descending_ranks(dense_scores, "Dense similarity")

        # Làm tròn về float32 trước khi xếp hạng có thể gộp hai điểm khác nhau.
        alpha = float(query.alpha)
        rrf_scores = (
            (1.0 - alpha) / (self.k_rrf + lexical_ranks)
            + alpha / (self.k_rrf + dense_ranks)
        )
        if not np.all(np.isfinite(rrf_scores)):
            raise ValueError("RRF scores contain NaN or Inf values")
        ranked_indices = np.argsort(-rrf_scores, kind="stable")
        # Nhiều đoạn có thể cùng thuộc một bài, nên lấy dư trước khi gom.
        top_k = min(int(query.top_k) * 4, n_units)

        hits: list[TextUnitHit] = []
        for rank_pos, idx in enumerate(ranked_indices[:top_k], start=1):
            unit = self.text_units[idx]
            hit = TextUnitHit(
                unit_id=unit.unit_id,
                doc_id=unit.doc_id,
                text=unit.text,
                score=float(rrf_scores[idx]),
                lexical_score=float(bm25_scores[idx]),
                dense_score=float(dense_scores[idx]),
                rank=rank_pos,
            )
            hits.append(hit)

        return hits
