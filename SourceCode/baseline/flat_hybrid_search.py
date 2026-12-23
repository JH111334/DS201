"""Flat-Hybrid retrieval engine combining BM25 lexical and Dense vector similarity via RRF."""

from __future__ import annotations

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
    """Xếp từ 1 theo điểm giảm dần, giữ quy tắc đồng hạng của NumPy."""
    if not np.all(np.isfinite(scores)):
        raise ValueError(f"{label} scores contain NaN or Inf values")
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[np.argsort(-scores)] = np.arange(1, len(scores) + 1, dtype=np.int32)
    return ranks


class FlatHybridSearchEngine:
    """Executes parallel BM25 and Dense search, combining ranks via Reciprocal Rank Fusion."""

    def __init__(
        self,
        text_units: Sequence[SemEvalTextUnit],
        text_encoder: DenseTextEncoder | None = None,
        k_rrf: int = 60,
    ) -> None:
        if not text_units:
            raise ProjectContractError("text_units cannot be empty for FlatHybridSearchEngine")

        self.text_units = tuple(text_units)
        self.k_rrf = k_rrf
        self.text_encoder = text_encoder or DenseTextEncoder()

        # Build BM25 index
        corpus_texts = [u.text for u in self.text_units]
        self.bm25_indexer = BM25Indexer().fit(corpus_texts)

        # Precompute dense passage embeddings
        self.corpus_embeddings = self.text_encoder.encode(corpus_texts)

    def search(self, query: MultimodalQuery) -> list[TextUnitHit]:
        """Execute hybrid search using Reciprocal Rank Fusion (RRF)."""
        n_docs = len(self.text_units)
        if n_docs == 0:
            return []

        bm25_scores = self.bm25_indexer.score(query.question_text)
        q_vec = self.text_encoder.encode([query.question_text])[0]
        dense_scores = self.text_encoder.compute_similarity(q_vec, self.corpus_embeddings)
        if dense_scores.shape != bm25_scores.shape or bm25_scores.shape != (n_docs,):
            raise ValueError("Mỗi kênh phải trả đúng một điểm cho mỗi đoạn")
        lexical_ranks = _descending_ranks(bm25_scores, "BM25")
        dense_ranks = _descending_ranks(dense_scores, "Dense similarity")

        # Chỉ làm tròn sau khi cộng hai kênh để bảo toàn thứ tự xếp hạng.
        alpha = query.alpha
        rrf_scores = (
            (1.0 - alpha) / (self.k_rrf + lexical_ranks)
            + alpha / (self.k_rrf + dense_ranks)
        ).astype(np.float32)
        if not np.all(np.isfinite(rrf_scores)):
            raise ValueError("RRF scores contain NaN or Inf values")
        ranked_indices = np.argsort(-rrf_scores)
        top_k = min(query.top_k * 4, n_docs)  # Retrieve extra passage candidates for doc aggregation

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
