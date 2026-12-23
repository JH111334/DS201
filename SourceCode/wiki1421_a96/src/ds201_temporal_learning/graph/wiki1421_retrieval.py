"""Xếp lại unit H1 và duyệt cạnh một hop trong scope Wiki1421."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    _float_array: TypeAlias = NDArray[np.float32]

_WORDS = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class Scope:
    """Định danh bài và revision của bằng chứng."""

    doc_id: str
    revision_id: str


@dataclass(frozen=True, slots=True)
class Candidate:
    """Giữ ID và scope của một unit H1 theo thứ hạng đầu vào."""

    unit_id: str
    scope: Scope


@dataclass(frozen=True, slots=True)
class Entity:
    """Nối thực thể có vector và các scope xuất hiện đã đối soát."""

    entity_id: str
    aliases: tuple[str, ...]
    scopes: tuple[Scope, ...]
    vector_row: int


@dataclass(frozen=True, slots=True)
class Edge:
    """Nối cạnh có hướng với quyết định và mapping nguồn đã kiểm."""

    relation_id: str
    subject_id: str
    object_id: str
    scope: Scope
    evidence_id: str
    unit_ids: tuple[str, ...]
    vector_row: int
    final_status: str = "supported"
    role: str = "asserted_evidence"
    verified: bool = False


@dataclass(frozen=True, slots=True)
class Stage2Config:
    """Giữ cấu hình xếp hạng và trần tài nguyên để đối chứng trên Dev."""

    beta: float = 0.5
    entity_rrf_k: int = 20
    h1_rrf_k: int = 60
    entity_min_cosine: float = 0.35
    relation_min_cosine: float = 0.0
    alias_margin: float = 0.03
    doc_prior_weight: float = 0.05
    max_units: int = 20
    max_docs: int = 10
    max_nodes: int = 15
    max_relations: int = 10
    legacy_entity_bonus: bool = False

    def __post_init__(self) -> None:
        """Chặn tham số sai miền trước khi truy xuất."""
        caps = (
            self.entity_rrf_k,
            self.h1_rrf_k,
            self.max_units,
            self.max_docs,
            self.max_nodes,
            self.max_relations,
        )
        if any(type(value) is not int or value < 1 for value in caps):
            raise ValueError("Hằng số xếp hạng và ngân sách Stage 2 phải dương")
        if not all(
            math.isfinite(x) and x >= 0.0
            for x in (self.beta, self.alias_margin, self.doc_prior_weight)
        ):
            raise ValueError("Trọng số và margin của Stage 2 không hợp lệ")
        if not all(-1.0 <= x <= 1.0 for x in (self.entity_min_cosine, self.relation_min_cosine)):
            raise ValueError("Ngưỡng cosine phải thuộc khoảng [-1, 1]")


@dataclass(frozen=True, slots=True)
class ScopedSeed:
    """Lưu seed theo bài và revision cùng tín hiệu đã chọn."""

    entity_id: str
    scope: Scope
    rank: int
    cosine: float
    alias_match: bool


@dataclass(frozen=True, slots=True)
class RankedEdge:
    """Lưu cạnh được chọn cùng cosine và điểm sau prior của bài."""

    edge: Edge
    cosine: float
    score: float


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Tách unit Flat và cạnh Graph để cùng đi qua bộ đóng gói nguồn."""

    flat_unit_ids: tuple[str, ...]
    edges: tuple[RankedEdge, ...]
    seeds: tuple[ScopedSeed, ...]
    flat_fallback_reason: str | None
    graph_fallback_reason: str | None


def _words(value: str) -> tuple[str, ...]:
    return tuple(_WORDS.findall(unicodedata.normalize("NFC", value.casefold())))


def _eligible(edge: Edge) -> bool:
    return (
        edge.verified
        and edge.final_status == "supported"
        and edge.role == "asserted_evidence"
        and bool(edge.evidence_id and edge.unit_ids)
        and edge.subject_id != edge.object_id
    )


def _validate_rows(rows: Sequence[int], size: int) -> None:
    if len(set(rows)) != len(rows) or any(
        type(row) is not int or not 0 <= row < size for row in rows
    ):
        raise ValueError("Row map của index Stage 2 ngoài phạm vi hoặc trùng dòng")


def _query_vector(vector: _float_array, dimension: int) -> _float_array:
    import numpy as np

    value = np.asarray(vector, dtype=np.float32)
    if value.shape != (dimension,) or not np.isfinite(value).all():
        raise ValueError("Query vector Stage 2 lệch chiều hoặc có giá trị không hữu hạn")
    if not np.isclose(np.linalg.norm(value), 1.0, atol=1e-3):
        raise ValueError("Query vector Stage 2 chưa chuẩn hóa L2")
    return value


def _flat_score(h1_rank: int, ranks: Sequence[int], config: Stage2Config) -> float:
    base = 1.0 / (config.h1_rrf_k + h1_rank)
    if config.legacy_entity_bonus:
        return base + (config.beta / (config.h1_rrf_k + ranks[0]) if ranks else 0.0)
    ceiling = config.entity_rrf_k + 1
    entity_bonus = sum(
        weight * ceiling / (config.entity_rrf_k + rank)
        for weight, rank in zip((1.0, 0.5), ranks, strict=False)
    )
    return (config.h1_rrf_k + 1) * base + config.beta * entity_bonus / 1.5


class RetrievalIndex:
    """Chấm cosine chính xác trong bài ứng viên từ ma trận A4 đã kiểm."""

    def __init__(
        self,
        entities: Sequence[Entity],
        edges: Sequence[Edge],
        entity_vectors: _float_array,
        relation_vectors: _float_array,
    ) -> None:
        """Lập bảng tra scope, alias và cạnh kề một lần trên CPU."""
        if (
            entity_vectors.ndim != 2
            or relation_vectors.ndim != 2
            or entity_vectors.shape[1] != relation_vectors.shape[1]
            or entity_vectors.shape[1] == 0
            or str(entity_vectors.dtype) != "float32"
            or str(relation_vectors.dtype) != "float32"
        ):
            raise ValueError("Ma trận entity và relation phải là float32 cùng chiều vector")
        _validate_rows([entity.vector_row for entity in entities], len(entity_vectors))
        _validate_rows([edge.vector_row for edge in edges], len(relation_vectors))
        if len({e.entity_id for e in entities}) != len(entities) or len(
            {r.relation_id for r in edges}
        ) != len(edges):
            raise ValueError("Index Stage 2 chứa ID entity hoặc relation trùng")
        if any(e.entity_id.startswith("lit_gi_") for e in entities):
            raise ValueError("Typed literal không được cấp dòng vector để làm seed")
        self._entity_vectors = entity_vectors
        self._relation_vectors = relation_vectors
        self._entity_rows = {entity.entity_id: entity.vector_row for entity in entities}
        self._entities_by_scope: dict[Scope, set[str]] = defaultdict(set)
        self._aliases: dict[tuple[str, ...], set[str]] = defaultdict(set)
        self._edges_by_seed: dict[tuple[Scope, str], list[Edge]] = defaultdict(list)
        self._index_entities(entities)
        self._index_edges(edges)

    def _index_entities(self, entities: Sequence[Entity]) -> None:
        for entity in entities:
            for scope in entity.scopes:
                self._entities_by_scope[scope].add(entity.entity_id)
            for value in entity.aliases:
                words = _words(value)
                if len("".join(words)) >= 3:
                    self._aliases[words].add(entity.entity_id)
        self._alias_lengths = sorted({len(words) for words in self._aliases})

    def _index_edges(self, edges: Sequence[Edge]) -> None:
        for edge in edges:
            if not _eligible(edge):
                continue
            for endpoint in (edge.subject_id, edge.object_id):
                # Literal không có dòng entity A4 nên không được lập adjacency làm seed.
                if endpoint in self._entities_by_scope.get(edge.scope, ()):
                    self._edges_by_seed[edge.scope, endpoint].append(edge)

    def _aliases_for_query(
        self,
        question: str,
        aliases: Sequence[str],
        scores: Mapping[str, float],
        config: Stage2Config,
    ) -> set[str]:
        tokens = _words(question)
        terms = {_words(alias) for alias in aliases}
        for size in self._alias_lengths:
            if size > len(tokens):
                break
            terms.update(tokens[j : j + size] for j in range(len(tokens) - size + 1))
        matched = set()
        for term in terms:
            entity_ids = self._aliases.get(term, set())
            in_scope = sorted(entity_ids.intersection(scores), key=lambda eid: (-scores[eid], eid))
            if not in_scope:
                continue
            best = in_scope[0]
            if len(entity_ids) == 1 or (
                len(in_scope) > 1
                and scores[best] >= config.entity_min_cosine
                and scores[best] - scores[in_scope[1]] >= config.alias_margin
            ):
                matched.add(best)
        return matched

    def _rank_seeds(
        self,
        scopes: Sequence[Scope],
        question: str,
        aliases: Sequence[str],
        query: _float_array,
        config: Stage2Config,
        local_mentions: Mapping[Scope, set[str]],
    ) -> tuple[ScopedSeed, ...]:
        ids = sorted(set().union(*(self._entities_by_scope.get(scope, ()) for scope in scopes)))
        if not ids:
            return ()
        values = self._entity_vectors[[self._entity_rows[eid] for eid in ids]] @ query
        scores = {eid: float(value) for eid, value in zip(ids, values, strict=True)}
        matched = self._aliases_for_query(question, aliases, scores, config)
        eligible = (eid for eid in ids if eid in matched or scores[eid] >= config.entity_min_cosine)
        ranks = {
            eid: rank
            for rank, eid in enumerate(
                sorted(eligible, key=lambda eid: (eid not in matched, -scores[eid], eid)), 1
            )
        }
        seeds = []
        for eid, rank in ranks.items():
            possible = [s for s in scopes if eid in self._entities_by_scope.get(s, ())]
            # Hub chỉ mở thêm bài khi unit H1 trong bài đó có mention đã kiểm.
            supported = [s for s in possible if eid in local_mentions.get(s, ())]
            for scope in supported or possible[:1]:
                seeds.append(ScopedSeed(eid, scope, rank, scores[eid], eid in matched))
        scope_rank = {scope: i for i, scope in enumerate(scopes)}
        return tuple(sorted(seeds, key=lambda seed: (seed.rank, scope_rank[seed.scope])))

    def _rerank_flat(
        self,
        candidates: Sequence[Candidate],
        seeds: Sequence[ScopedSeed],
        unit_entities: Mapping[str, Collection[str]],
        config: Stage2Config,
    ) -> tuple[tuple[str, ...], str | None]:
        ranked = {(seed.scope, seed.entity_id): seed.rank for seed in seeds}
        support = False
        scored = []
        for h1_rank, candidate in enumerate(candidates, 1):
            ids = set(unit_entities.get(candidate.unit_id, ()))
            ranks = sorted(
                ranked[candidate.scope, eid] for eid in ids if (candidate.scope, eid) in ranked
            )
            support = support or bool(ranks)
            scored.append((-_flat_score(h1_rank, ranks, config), h1_rank, candidate.unit_id))
        return tuple(
            item[2] for item in sorted(scored)
        ), None if support else "NO_ENTITY_UNIT_SUPPORT"

    def _rank_edges(
        self,
        seeds: Sequence[ScopedSeed],
        doc_ranks: Mapping[str, int],
        query: _float_array,
        config: Stage2Config,
        blocked_units: Collection[str],
    ) -> tuple[RankedEdge, ...]:
        pool = {
            edge.relation_id: edge
            for seed in seeds
            for edge in self._edges_by_seed.get((seed.scope, seed.entity_id), ())
            if not any(unit in blocked_units for unit in edge.unit_ids)
        }
        if not pool:
            return ()
        values = self._relation_vectors[[edge.vector_row for edge in pool.values()]] @ query
        ranked = []
        for edge, value in zip(pool.values(), values, strict=True):
            cosine = float(value)
            if cosine >= config.relation_min_cosine:
                score = cosine + config.doc_prior_weight / doc_ranks[edge.scope.doc_id]
                ranked.append(RankedEdge(edge, cosine, score))
        ranked.sort(
            key=lambda item: (-item.score, doc_ranks[item.edge.scope.doc_id], item.edge.relation_id)
        )

        selected: list[RankedEdge] = []
        nodes: set[tuple[Scope, str]] = set()
        for item in ranked:
            edge = item.edge
            endpoints = {(edge.scope, edge.subject_id), (edge.scope, edge.object_id)}
            if len(nodes | endpoints) > config.max_nodes:
                continue
            selected.append(item)
            nodes.update(endpoints)
            if len(selected) == config.max_relations:
                break
        return tuple(selected)

    def select(
        self,
        candidates: Sequence[Candidate],
        question: str,
        entity_query: _float_array,
        relation_query: _float_array,
        *,
        aliases: Sequence[str] = (),
        unit_entities: Mapping[str, Collection[str]] | None = None,
        config: Stage2Config = Stage2Config(),
        blocked_units: Collection[str] = (),
    ) -> RetrievalResult:
        """Xếp lại unit gốc và thêm cạnh một hop có quote đã đối soát."""
        scopes = tuple(dict.fromkeys(candidate.scope for candidate in candidates))
        docs = tuple(dict.fromkeys(scope.doc_id for scope in scopes))
        unit_ids = {candidate.unit_id for candidate in candidates}
        if (
            len(unit_ids) != len(candidates)
            or len(candidates) > config.max_units
            or len(docs) > config.max_docs
            or len(scopes) != len(docs)
        ):
            raise ValueError("Shortlist H1 trùng unit, lệch revision hoặc vượt giới hạn Stage 2")
        if not candidates:
            return RetrievalResult((), (), (), "EMPTY_SHORTLIST", "EMPTY_SHORTLIST")
        mentions = unit_entities if unit_entities is not None else {}
        local_mentions: dict[Scope, set[str]] = defaultdict(set)
        for candidate in candidates:
            local_mentions[candidate.scope].update(mentions.get(candidate.unit_id, ()))
        entity_q = _query_vector(entity_query, self._entity_vectors.shape[1])
        relation_q = _query_vector(relation_query, self._relation_vectors.shape[1])
        seeds = self._rank_seeds(scopes, question, aliases, entity_q, config, local_mentions)
        flat_units, flat_fallback = self._rerank_flat(candidates, seeds, mentions, config)
        edges = self._rank_edges(
            seeds, {doc: i for i, doc in enumerate(docs, 1)}, relation_q, config, blocked_units
        )
        graph_fallback = (
            None if edges else "NO_ELIGIBLE_ONE_HOP_EDGE" if seeds else "NO_SCOPED_ENTITY_SEED"
        )
        return RetrievalResult(flat_units, edges, seeds, flat_fallback, graph_fallback)
