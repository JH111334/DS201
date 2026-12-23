"""Nối cạnh offline Wiki40 với đoạn canonical cho baseline có graph."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

from ..retrieval.b2_index import (
    CLEAN,
    GRAPH,
    Catalog,
    Scope,
    read_jsonl,
    read_member,
    require,
    scope,
)
from ..retrieval.b2_retriever import B2Result, Passage


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """Cạnh rules cùng trace về quote đã đối chiếu."""

    relation_id: str
    evidence_id: str
    proposition_id: str
    section: Scope
    subject_id: str
    object_id: str
    chunk_id: str


def _citation_free(text: str) -> str:
    text = re.sub(r"\[\s*\d+\s*\]", "", unicodedata.normalize("NFC", text))
    return "".join(text.split())


def _source_chunk(
    ref: dict,
    unit: dict,
    section: dict,
    catalog: Catalog,
    blocks: dict[tuple[Scope, str], str],
) -> str | None:
    start, end = ref["span_start"], ref["span_end"]
    quote = ref["evidence_quote"]
    section_key = scope(ref)
    require(
        scope(unit) == section_key
        and type(start) is int
        and type(end) is int
        and 0 <= start < end <= len(unit["text"])
        and unit["text"][start:end] == quote,
        "Quote không khớp offset trong chunk dẫn xuất",
    )
    start += unit["char_start"]
    end += unit["char_start"]
    require(section["text"][start:end] == quote, "Quote lệch sau khi đổi sang offset section")
    spans = [
        s
        for s in unit["source_spans"]
        if s["section_char_start"] <= start and end <= s["section_char_end"]
    ]
    if len(spans) != 1:
        return None
    cid = blocks.get((section_key, spans[0]["block_id"]))
    if cid is not None and _citation_free(quote) in _citation_free(catalog.chunks[cid]["text"]):
        return cid
    return None


@dataclass(frozen=True, slots=True)
class _GraphTables:
    """Các bảng tra cứu theo khóa nguồn của cùng một gói đồ thị."""

    by_block: dict[tuple[Scope, str], str]
    sections: dict[Scope, dict]
    units: dict[str, dict]
    citations: dict[str, dict]
    relations: dict[str, dict]
    entities: dict[str, dict]
    by_relation: dict[str, dict]


def _read_graph_tables(rows: Callable[[str], list[dict]], catalog: Catalog) -> _GraphTables:
    """Kiểm tra khóa duy nhất của khối và quyết định trước khi lọc cạnh."""
    by_block = {
        (scope(c), c["source_block_id"]): c["chunk_id"] for c in catalog.chunks.values()
    }
    require(len(by_block) == len(catalog.chunks), "Block canonical có ID không đơn trị")
    sections = {scope(r): r for r in rows(CLEAN + "document_sections.jsonl")}
    units = _unique_id(rows(CLEAN + "text_units.jsonl"), "chunk_id")
    citations = _unique_id(rows(GRAPH + "kg_evidence.jsonl"), "evidence_id")
    relations = _unique_id(rows(GRAPH + "kg_relations.jsonl"), "relation_id")
    entities = _unique_id(rows(GRAPH + "kg_entities.jsonl"), "entity_id")
    decisions = rows(GRAPH + "decisions/edge_decisions_rules.jsonl")
    by_relation = {row["input_ids"]["relation_id"]: row for row in decisions}
    require(
        len(by_relation) == len(decisions) and by_relation.keys() == relations.keys(),
        "Quyết định graph thiếu hoặc trùng relation ID",
    )
    return _GraphTables(by_block, sections, units, citations, relations, entities, by_relation)


@dataclass(frozen=True, slots=True)
class B2Graph:
    """Giữ các cạnh có thể truy ngược về đoạn thật, chỉ trong bài và revision."""

    catalog_sha256: str
    archive_sha256: str
    edges: dict[tuple[str, str], tuple[GraphEdge, ...]]
    counts: dict[str, int]

    @classmethod
    def load(cls, path: Path, expected_sha256: str, catalog: Catalog) -> B2Graph:
        """Kiểm pin của handoff, danh tính cạnh và quote canonical."""
        with path.open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
            require(digest == expected_sha256, "ZIP graph không khớp pin")
            handle.seek(0)
            with ZipFile(handle) as archive:
                return cls._load_tables(archive, catalog, digest)

    @classmethod
    def _load_tables(cls, archive: ZipFile, catalog: Catalog, digest: str) -> B2Graph:
        def rows(name: str) -> list[dict]:
            return read_jsonl(read_member(archive, name))

        tables = _read_graph_tables(rows, catalog)
        counts: Counter[str] = Counter()
        scoped: dict[tuple[str, str], list[GraphEdge]] = defaultdict(list)
        for relation_id, decision in sorted(tables.by_relation.items()):
            state = decision["final_status"], decision["evidence_role"]
            counts[state[0]] += 1
            if state != ("supported", "asserted_evidence"):
                continue
            ref = decision["source_refs"]
            identity = decision["input_ids"]
            relation = tables.relations[relation_id]
            ev_id = ref["evidence_id"]
            citation = tables.citations[ev_id]
            section_key = scope(ref)
            require(
                decision["versions"]["corpus"] == catalog.release
                and decision["versions"]["model"] == "RULES_ONLY"
                and decision["versions"]["rules"] == "ds201-edge-rules-v1.0"
                and section_key in catalog.sections
                and section_key == scope(citation)
                and all(
                    ref[k] == citation[k]
                    for k in ("unit_id", "span_start", "span_end", "evidence_quote")
                )
                and citation["relation_id"] == relation_id
                and relation["doc_id"] == section_key[0]
                and relation["evidence_quote"] == ref["evidence_quote"]
                and all(
                    relation[k] == identity[k] for k in ("predicate", "subject_id", "object_id")
                )
                and all(identity[k] in tables.entities for k in ("subject_id", "object_id")),
                f"Cạnh graph lệch lineage: {relation_id}",
            )
            cid = _source_chunk(
                ref,
                tables.units[ref["unit_id"]],
                tables.sections[section_key],
                catalog,
                tables.by_block,
            )
            if cid is None:
                counts["unsupported_canonical_quote"] += 1
                continue
            scoped[section_key[:2]].append(
                GraphEdge(
                    relation_id,
                    ev_id,
                    identity["proposition_group_id"],
                    section_key,
                    identity["subject_id"],
                    identity["object_id"],
                    cid,
                )
            )
            counts["eligible"] += 1
        return cls(
            catalog.catalog_sha256,
            digest,
            {key: tuple(edges) for key, edges in scoped.items()},
            dict(counts),
        )

    def rank(
        self,
        catalog: Catalog,
        result: B2Result,
        *,
        max_hops: int,
        max_edges: int,
    ) -> tuple[list[Passage], dict[str, GraphEdge]]:
        """Ưu tiên cạnh ở section ảnh rồi mở rộng theo entity trong cùng bài."""
        require(catalog.catalog_sha256 == self.catalog_sha256, "Graph thuộc corpus khác")
        require(type(max_hops) is int and 0 <= max_hops <= 2, "Graph hỗ trợ 0–2 hop")
        require(type(max_edges) is int and 1 <= max_edges <= 32, "Giới hạn cạnh graph sai")
        seed_sections = {scope(o) for h in result.image_hits for o in h["occurrences"]}
        picked: dict[str, GraphEdge] = {}
        groups: set[str] = set()
        for doc in result.document_hits:
            edges = self.edges.get((doc["doc_id"], doc["source_revision"]), ())
            frontier: set[str] = set()
            for hop in range(max_hops + 1):
                next_frontier: set[str] = set()
                for edge in edges:
                    if len(groups) >= max_edges:
                        break
                    linked = (
                        edge.section in seed_sections
                        if hop == 0
                        else (edge.subject_id in frontier or edge.object_id in frontier)
                    )
                    if linked and edge.proposition_id not in groups:
                        groups.add(edge.proposition_id)
                        picked.setdefault(edge.chunk_id, edge)
                        next_frontier.update((edge.subject_id, edge.object_id))
                if not next_frontier:
                    break
                frontier = next_frontier
        passages: list[Passage] = []
        for cid in picked:
            row = catalog.chunks[cid]
            passages.append(
                {
                    "unit_id": cid,
                    "doc_id": row["doc_id"],
                    "text": row["text"],
                    "source_url": row["source_url"],
                }
            )
        return passages, picked


def _unique_id(rows: list[dict], field: str) -> dict[str, dict]:
    indexed = {r[field]: r for r in rows}
    require(len(indexed) == len(rows), f"ID trùng: {field}")
    return indexed
