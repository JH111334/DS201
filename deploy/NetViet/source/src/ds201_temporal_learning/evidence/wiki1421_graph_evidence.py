"""Xác minh quote, nguồn và seed của ứng viên Graph Wiki1421."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import NotRequired, TypedDict

from ..graph.wiki1421_retrieval import Edge, RetrievalResult, Scope, ScopedSeed


class CorpusUnit(TypedDict):
    """Trường corpus được renderer Wiki1421 sử dụng."""

    doc_id: str
    revision_id: str | int
    section_id: str
    title: str
    text: str
    source_url: str
    section_title: NotRequired[str]
    image_sha256: NotRequired[str]


class Segment(TypedDict):
    """Tọa độ nguồn dùng để dựng lại trích dẫn."""

    unit_id: str
    start: int
    end: int


class GraphSource(TypedDict):
    """Vị trí trích dẫn đã được resolver xác minh."""

    doc_id: str
    source_revision: str
    section_key: str
    quote: str
    evidence_id: str
    relation_id: str
    unit_ids: Sequence[str]
    segments: Sequence[Segment]


Passage = dict[str, str]
_SENTENCE_END = re.compile(r"[.!?…]\s+")


@dataclass(frozen=True, slots=True)
class GraphPassage:
    """Nối đoạn đã đối chiếu với cạnh và nguồn của trích dẫn."""

    passage: Passage
    quote: str
    edge: Edge
    source: GraphSource


def normalized(text: str) -> str:
    """Chuẩn NFC và khoảng trắng để so nội dung nguồn."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def native_passage(unit_id: str, unit: CorpusUnit, *, text: str | None = None) -> Passage:
    """Giữ đúng tiêu đề, section và URL như H1 export."""
    title = unit["title"]
    if unit.get("section_title"):
        title = f"{title} — {unit['section_title']}"
    body = unit["text"] if text is None else text
    return {
        "unit_id": unit_id,
        "doc_id": unit["doc_id"],
        "text": f"{title}: {body}" if title else body,
        "source_url": unit["source_url"],
    }


def graph_passage(source: GraphSource, corpus: Mapping[str, CorpusUnit]) -> tuple[Passage, str]:
    """Dùng đoạn nguồn nguyên vẹn hoặc quote xuyên unit cùng bối cảnh."""
    ids = source["unit_ids"]
    quote = source["quote"]
    units = [corpus[uid] for uid in ids]
    if not units or any(
        (u["doc_id"], str(u["revision_id"]), u["section_id"])
        != (source["doc_id"], str(source["source_revision"]), source["section_key"])
        for u in units
    ):
        raise ValueError("Quote nằm ngoài bài, revision hoặc section của mapping")
    segments = source["segments"]
    if len(segments) != len(units):
        raise ValueError("Số span nguồn không khớp")
    parts = []
    for uid, unit, seg in zip(ids, units, segments, strict=True):
        if seg["unit_id"] != uid or not 0 <= seg["start"] < seg["end"] <= len(unit["text"]):
            raise ValueError("Span nguồn vượt giới hạn hoặc sai ID")
        parts.append(unit["text"][seg["start"] : seg["end"]])
    if normalized(quote) not in {normalized(" ".join(parts)), normalized("".join(parts))}:
        raise ValueError("Span nguồn không khôi phục đúng quote")
    if len(units) == 1:
        if normalized(quote) not in normalized(units[0]["text"]):
            raise ValueError("Quote không nằm trong unit đã ghim")
        return native_passage(ids[0], units[0]), quote
    prefix = units[0]["text"][: source["segments"][0]["start"]]
    # Giữ nguyên dấu câu của tiền đề đã xuất hiện ngay trước span.
    matches = list(_SENTENCE_END.finditer(prefix.rstrip()))
    start = matches[-2].end() if len(matches) >= 2 else 0
    tail = prefix[start:].strip()
    body = f"{tail} {quote}" if tail and len(tail) <= 400 else quote
    digest = hashlib.sha256(source["evidence_id"].encode("utf-8")).hexdigest()
    return native_passage(f"graph-span:{digest}", units[0], text=body), quote


def _anchor_priority(seeds: Sequence[ScopedSeed]) -> tuple[bool, int]:
    return min(((not seed.alias_match, seed.rank) for seed in seeds), default=(True, 2**31))


def _graph_anchor_decision(
    edge: Edge,
    flat: Sequence[Passage],
    seeds: Sequence[ScopedSeed],
    corpus: Mapping[str, CorpusUnit],
    shortlist: Sequence[str],
    unit_entities: Mapping[str, Collection[str]],
) -> str:
    """So endpoint Graph với thực thể đã có trong đoạn Flat cùng scope."""
    grounded = {
        (Scope(corpus[uid]["doc_id"], str(corpus[uid]["revision_id"])), eid)
        for uid in shortlist
        for eid in unit_entities.get(uid, ())
    }
    graph_anchors = [
        seed
        for seed in seeds
        if seed.scope == edge.scope
        and seed.entity_id in (edge.subject_id, edge.object_id)
        and (seed.alias_match or (seed.scope, seed.entity_id) in grounded)
    ]
    if not graph_anchors:
        return "NO_SCOPED_GRAPH_ANCHOR"
    flat_mentions = {
        (Scope(corpus[uid]["doc_id"], str(corpus[uid]["revision_id"])), eid)
        for passage in flat
        if (uid := passage["unit_id"]) in corpus
        for eid in unit_entities.get(uid, ())
    }
    flat_priority = _anchor_priority(
        [seed for seed in seeds if (seed.scope, seed.entity_id) in flat_mentions]
    )
    if _anchor_priority(graph_anchors) >= flat_priority:
        return "FLAT_ANCHOR_AT_LEAST_AS_STRONG"
    return "STRONGER_SCOPED_GRAPH_ANCHOR"


def graph_options(
    selection: RetrievalResult,
    flat_ids: set[str],
    corpus: Mapping[str, CorpusUnit],
    evidence: Mapping[str, GraphSource],
    query_image_sha256: str | None,
) -> dict[str, GraphPassage]:
    options: dict[str, GraphPassage] = {}
    seen_quotes = set()
    for ranked in selection.edges:
        source = evidence[ranked.edge.evidence_id]
        if query_image_sha256 and any(
            corpus[uid].get("image_sha256") == query_image_sha256 for uid in source["unit_ids"]
        ):
            continue
        passage, quote = graph_passage(source, corpus)
        uid = passage["unit_id"]
        quote_key = (source["doc_id"], source["section_key"], normalized(quote))
        if uid in flat_ids or uid in options or quote_key in seen_quotes:
            continue
        seen_quotes.add(quote_key)
        options[uid] = GraphPassage(passage, quote, ranked.edge, source)
    return options


def guard_decision(
    graph: Sequence[Passage],
    options: Mapping[str, GraphPassage],
    flat: Sequence[Passage],
    ranking: RetrievalResult,
    corpus: Mapping[str, CorpusUnit],
    *,
    shortlist: Sequence[str],
    unit_entities: Mapping[str, Collection[str]],
) -> tuple[str, str | None]:
    """So ứng viên Graph đã qua render với đúng đoạn Flat đứng đầu."""
    candidate = options.get(graph[0]["unit_id"]) if graph else None
    if candidate is None:
        return "NO_GRAPH_PASSAGE_FITS", None
    decision = _graph_anchor_decision(
        candidate.edge,
        flat,
        ranking.seeds,
        corpus,
        shortlist,
        unit_entities,
    )
    return decision, candidate.edge.relation_id
