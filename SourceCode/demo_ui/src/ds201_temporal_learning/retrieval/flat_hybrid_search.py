"""Flat-Hybrid retrieval engine combining BM25 lexical and Dense vector similarity via RRF."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..contracts import MultimodalQuery, SemEvalTextUnit, TextUnitHit
from ..encoders.text_encoder import BM25Indexer, DenseTextEncoder
from ..errors import ProjectContractError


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

        # 1. BM25 Lexical branch
        bm25_scores = self.bm25_indexer.score(query.question_text)
        if not np.all(np.isfinite(bm25_scores)):
            raise ValueError("BM25 scores contain NaN or Inf values")
        lexical_ranks = np.empty(n_docs, dtype=np.int32)
        # Higher score -> better rank (rank 1 is best)
        lexical_sorted_indices = np.argsort(-bm25_scores)
        for rank, idx in enumerate(lexical_sorted_indices, start=1):
            lexical_ranks[idx] = rank

        # 2. Dense Semantic Vector branch
        q_vec = self.text_encoder.encode([query.question_text])[0]
        dense_scores = self.text_encoder.compute_similarity(q_vec, self.corpus_embeddings)
        if not np.all(np.isfinite(dense_scores)):
            raise ValueError("Dense similarity scores contain NaN or Inf values")
        dense_ranks = np.empty(n_docs, dtype=np.int32)
        dense_sorted_indices = np.argsort(-dense_scores)
        for rank, idx in enumerate(dense_sorted_indices, start=1):
            dense_ranks[idx] = rank

        # 3. Reciprocal Rank Fusion (RRF)
        # RRF(d) = (1 - alpha) * (1 / (k + rank_bm25)) + alpha * (1 / (k + rank_dense))
        alpha = query.alpha
        rrf_scores = np.zeros(n_docs, dtype=np.float32)
        for i in range(n_docs):
            w_lex = (1.0 - alpha) / (self.k_rrf + lexical_ranks[i])
            w_dense = alpha / (self.k_rrf + dense_ranks[i])
            rrf_scores[i] = w_lex + w_dense

        # 4. Rank and construct hits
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
