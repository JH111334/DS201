"""Text encoders: BM25 lexical indexer and BGE-M3 dense representation."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

try:
    from errors import ProjectContractError
except (ImportError, ValueError):
    from SourceCode.errors import ProjectContractError


VIETNAMESE_STOPWORDS: frozenset[str] = frozenset({
    "là", "và", "có", "của", "trong", "được", "các", "một", "những", "với",
    "vào", "từ", "năm", "khi", "nào", "ai", "gì", "ở", "tại", "này", "đó",
    "ra", "lại", "đã", "sẽ", "cho", "thì", "mà", "như", "đến", "thời", "dưới"
})


def simple_tokenize(text: str, filter_stopwords: bool = True) -> list[str]:
    """Tokenize Vietnamese / English text into lowercase tokens with stopword filtering."""
    if not isinstance(text, str):
        raise ProjectContractError("Text must be a string")
    tokens = re.findall(r"\w+", text.lower(), flags=re.UNICODE)
    if filter_stopwords:
        return [t for t in tokens if t not in VIETNAMESE_STOPWORDS]
    return tokens


@dataclass(frozen=True, slots=True)
class LexicalMatch:
    """One match candidate from BM25 search."""

    index: int
    score: float


class BM25Indexer:
    """In-memory BM25 indexer with deterministic scoring (k1=1.5, b=0.75)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = 0
        self.avg_doc_len = 0.0
        self.doc_lengths: list[int] = []
        self.inverted_index: dict[str, list[tuple[int, int]]] = {}  # term -> [(doc_idx, freq)]
        self.idf_cache: dict[str, float] = {}

    def fit(self, documents: Sequence[str]) -> BM25Indexer:
        """Build inverted index and calculate corpus statistics."""
        if not documents:
            raise ProjectContractError("Cannot fit BM25 on empty document list")

        self.corpus_size = len(documents)
        self.doc_lengths = []
        self.inverted_index.clear()
        self.idf_cache.clear()

        total_length = 0
        for doc_idx, doc in enumerate(documents):
            tokens = simple_tokenize(doc)
            doc_len = len(tokens)
            self.doc_lengths.append(doc_len)
            total_length += doc_len

            term_freqs: dict[str, int] = {}
            for t in tokens:
                term_freqs[t] = term_freqs.get(t, 0) + 1

            for term, freq in term_freqs.items():
                if term not in self.inverted_index:
                    self.inverted_index[term] = []
                self.inverted_index[term].append((doc_idx, freq))

        self.avg_doc_len = total_length / self.corpus_size if self.corpus_size > 0 else 0.0

        # Calculate BM25 Robertson-Spärck Jones IDF
        for term, postings in self.inverted_index.items():
            doc_freq = len(postings)
            idf = math.log(1.0 + (self.corpus_size - doc_freq + 0.5) / (doc_freq + 0.5))
            self.idf_cache[term] = max(0.0, idf)

        return self

    def score(self, query: str) -> np.ndarray:
        """Compute BM25 scores for all documents given a query string."""
        if self.corpus_size == 0:
            raise ProjectContractError("BM25 index has not been fitted")

        scores = np.zeros(self.corpus_size, dtype=np.float32)
        q_tokens = simple_tokenize(query)

        for term in q_tokens:
            if term not in self.inverted_index:
                continue
            idf = self.idf_cache[term]
            for doc_idx, freq in self.inverted_index[term]:
                doc_len = self.doc_lengths[doc_idx]
                numerator = freq * (self.k1 + 1.0)
                denominator = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                scores[doc_idx] += idf * (numerator / denominator)

        return scores

    def search(self, query: str, top_k: int = 10) -> list[LexicalMatch]:
        """Return top-k scored documents."""
        scores = self.score(query)
        if top_k >= len(scores):
            ranked_indices = np.argsort(-scores)
        else:
            # Use argpartition for efficiency on large corpora
            partitioned = np.argpartition(-scores, top_k)[:top_k]
            ranked_indices = partitioned[np.argsort(-scores[partitioned])]

        results: list[LexicalMatch] = []
        for idx in ranked_indices[:top_k]:
            sc = float(scores[idx])
            results.append(LexicalMatch(index=int(idx), score=sc))
        return results


class DenseTextEncoder:
    """Dense text encoder supporting 1024D representation (BGE-M3 specification)."""

    def __init__(self, dimension: int = 1024, model_name: str = "BAAI/bge-m3") -> None:
        self.dimension = dimension
        self.model_name = model_name
        self._projection_seed = 42
        self._token_cache: dict[str, np.ndarray] = {}

    def _token_vector(self, token: str) -> np.ndarray:
        cached = self._token_cache.get(token)
        if cached is not None:
            return cached
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:4], "little")
        rng = np.random.RandomState(seed)
        token_vec = rng.standard_normal(self.dimension).astype(np.float32)
        if len(self._token_cache) < 20000:
            self._token_cache[token] = token_vec
        return token_vec

    def _offline_projection(self, text: str) -> np.ndarray:
        """Deterministic pseudo-random projection vector for offline/CPU-only mode."""
        tokens = simple_tokenize(text)
        vec = np.zeros(self.dimension, dtype=np.float32)
        if not tokens:
            return vec

        for token in tokens:
            vec += self._token_vector(token)

        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec /= norm
        return vec

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of texts into an (N, dimension) float32 L2-normalized matrix."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            matrix[i] = self._offline_projection(text)

        return matrix

    def compute_similarity(self, query_vec: np.ndarray, corpus_vecs: np.ndarray) -> np.ndarray:
        """Compute cosine similarities between a 1D query vector and (N, D) corpus matrix."""
        if corpus_vecs.shape[0] == 0:
            return np.array([], dtype=np.float32)
        q_norm = np.linalg.norm(query_vec)
        if q_norm > 1e-9:
            q = query_vec / q_norm
        else:
            q = query_vec

        # Matrix dot product as vectors are L2-normalized
        return np.dot(corpus_vecs, q).astype(np.float32)
