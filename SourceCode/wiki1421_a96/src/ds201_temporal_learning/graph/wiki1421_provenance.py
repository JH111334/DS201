"""Xác minh quote Graph Wiki1421 và nối về offset gốc của các unit H1."""

from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, TypedDict

Scope = tuple[str, str, str]
Interval = tuple[int, int]
Row = Mapping[str, Any]
USABLE_MAPPING_STATUSES = frozenset({"exact", "normalized", "cross_unit"})


class UnitSegment(TypedDict):
    """Giữ khoảng half-open theo codepoint trong văn bản gốc của unit H1."""

    unit_id: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class H1Unit:
    """Định danh unit và dạng chuẩn hóa dùng để tìm quote."""

    unit_id: str
    source_block_id: str
    text: str
    normalized: str


@dataclass(frozen=True, slots=True)
class UnitAnchor:
    """Gắn văn bản unit H1 với một khoảng duy nhất trong section canonical."""

    unit: H1Unit
    start: int
    end: int


def _scope(row: Row) -> Scope:
    parts = (
        row.get("doc_id"),
        row.get("source_revision", row.get("revision_id")),
        row.get("section_key", row.get("section_id")),
    )
    if any(
        not isinstance(v, (str, int)) or isinstance(v, bool) or not str(v).strip() for v in parts
    ):
        raise ValueError("Thiếu doc_id, revision hoặc section trong provenance")
    return str(parts[0]), str(parts[1]), str(parts[2])


def _key(row: Row, field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Thiếu định danh {field} trong provenance")
    return value


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _groups(text: str) -> Iterator[Interval]:
    start = 0
    for pos, char in enumerate(text):
        if pos and not unicodedata.combining(char):
            yield start, pos
            start = pos
    if text:
        yield start, len(text)


def _offsets(text: str) -> tuple[str, list[Interval]]:
    chars: list[str] = []
    offsets: list[Interval] = []
    pending: Interval | None = None
    for start, end in _groups(text):
        for char in unicodedata.normalize("NFC", text[start:end]):
            if char.isspace():
                if chars:
                    pending = (pending[0] if pending else start, end)
                continue
            if pending:
                chars.append(" ")
                offsets.append(pending)
                pending = None
            chars.append(char)
            offsets.append((start, end))
    normalized = "".join(chars)
    # Với tổ hợp Unicode vượt ranh giới nhóm, giữ fail-closed ở bước map offset.
    if normalized != _normalize(text):
        return "", []
    return normalized, offsets


def _find(text: str, query: str) -> Iterator[int]:
    pos = text.find(query)
    while pos >= 0:
        yield pos
        pos = text.find(query, pos + 1)


def _raw_match(text: str, query: str, normalized_start: int) -> Interval | None:
    normalized, offsets = _offsets(text)
    if not offsets or not normalized.startswith(query, normalized_start):
        return None
    start, end = offsets[normalized_start][0], offsets[normalized_start + len(query) - 1][1]
    return (start, end) if _normalize(text[start:end]) == query else None


def _validated_interval(start: Any, end: Any, text: str) -> Interval | None:
    if type(start) is int and type(end) is int and 0 <= start < end <= len(text):
        return start, end
    return None


def _project_span(source: str, dest: str, start: int, end: int) -> Interval | None:
    """Ánh xạ hai văn bản tương đương NFC/whitespace về offset gốc."""
    if source == dest:
        return start, end
    src_text, src_offsets = _offsets(source)
    if not src_text or src_text != _normalize(dest):
        return None
    selected = [i for i, (left, right) in enumerate(src_offsets) if left < end and start < right]
    if not selected:
        return None
    quote = src_text[selected[0] : selected[-1] + 1].strip()
    if not quote or quote != _normalize(source[start:end]):
        return None
    index = selected[0] + int(src_text[selected[0]] == " ")
    return _raw_match(dest, quote, index)


def _block_positions(section: Row, text: str) -> dict[str, Interval]:
    positions: dict[str, Interval] = {}
    duplicates: set[str] = set()
    for block in section.get("source_spans", ()):
        interval = _validated_interval(
            block.get("section_char_start"), block.get("section_char_end"), text
        )
        if interval is None:
            continue
        key = _key(block, "block_id")
        if key in positions:
            duplicates.add(key)
        positions[key] = interval
    return {key: val for key, val in positions.items() if key not in duplicates}


def _anchor_unit(unit: H1Unit, section: str, blocks: Mapping[str, Interval]) -> UnitAnchor | None:
    if unit.source_block_id not in blocks:
        return None
    left, right = blocks[unit.source_block_id]
    block_text = section[left:right]
    matches = list(_find(_normalize(block_text), unit.normalized))
    if len(matches) != 1:
        return None
    interval = _raw_match(block_text, unit.normalized, matches[0])
    if interval is None:
        return None
    return UnitAnchor(unit, left + interval[0], left + interval[1])


def _anchored_graph_quote(
    graph_unit: Row, evidence: Row, section_text: str, quote: str
) -> Interval | None:
    if _scope(graph_unit) != _scope(evidence):
        return None
    graph_text = graph_unit.get("text")
    if not isinstance(graph_text, str):
        return None
    chunk = _validated_interval(
        graph_unit.get("char_start"), graph_unit.get("char_end"), section_text
    )
    span = _validated_interval(evidence.get("char_start"), evidence.get("char_end"), graph_text)
    if chunk is None or span is None:
        return None
    if not quote or _normalize(graph_text[span[0] : span[1]]) != quote:
        return None
    projected = _project_span(graph_text, section_text[chunk[0] : chunk[1]], *span)
    if projected is None:
        return None
    return chunk[0] + projected[0], chunk[0] + projected[1]


def _cover_span(text: str, anchors: Sequence[UnitAnchor], span: Interval) -> list[UnitSegment]:
    start, end = span
    intersecting = [a for a in anchors if a.start < end and start < a.end]
    single = [a for a in intersecting if a.start <= start and end <= a.end]
    if len(single) > 1:
        return []
    using = single or intersecting
    segments: list[UnitSegment] = []
    cursor = start
    for anchor in using:
        left, right = max(start, anchor.start), min(end, anchor.end)
        if left < cursor or text[cursor:left].strip():
            return []
        original = _project_span(
            text[anchor.start : anchor.end],
            anchor.unit.text,
            left - anchor.start,
            right - anchor.start,
        )
        if original is None:
            return []
        segments.append({"unit_id": anchor.unit.unit_id, "start": original[0], "end": original[1]})
        cursor = right
    return segments if cursor == end else []


def _direct_segments(units: Sequence[H1Unit], quote: str) -> Iterator[UnitSegment]:
    for unit in units:
        for start in _find(unit.normalized, quote):
            span = _raw_match(unit.text, quote, start)
            if span is not None:
                yield {"unit_id": unit.unit_id, "start": span[0], "end": span[1]}


def _section_hits(text: str, normalized_text: str, quote: str) -> list[Interval]:
    return [
        span
        for start in _find(normalized_text, quote)
        if (span := _raw_match(text, quote, start)) is not None
    ]


def _materialized_rows(rows: Iterable[Row], field: str) -> dict[str, Row]:
    result: dict[str, Row] = {}
    for row in rows:
        key = _key(row, field)
        if key in result:
            raise ValueError(f"Trùng định danh {field}: {key}")
        result[key] = row
    return result


def _classify_match(segments, by_id, raw_quote, direct, canonical_matches, resolution):
    """Phân biệt khớp nguyên văn, khớp chuẩn hóa và trích dẫn qua nhiều đoạn."""
    if len(segments) > 1:
        status = "cross_unit"
    elif segments:
        first = segments[0]
        raw = by_id[first["unit_id"]].text[first["start"] : first["end"]]
        status = "exact" if raw == raw_quote else "normalized"
    else:
        status = "ambiguous" if len(direct) > 1 or len(canonical_matches) > 1 else "unmapped"
        resolution = {
            "ambiguous": "multiple_unit_or_source_spans",
            "unmapped": "missing_source_coverage",
        }[status]
    return status, resolution


def _resolve_quote(
    *,
    graph_by_id,
    row,
    text,
    normalized,
    anchors,
    units,
    canon_normalized,
    by_id,
    raw_quote,
):
    """Ưu tiên vị trí nguồn trước khi dò trích dẫn theo văn bản."""
    graph_unit = graph_by_id.get(row.get("unit_id"))
    source_span = (
        _anchored_graph_quote(graph_unit, row, text, normalized)
        if graph_unit and text
        else None
    )
    segments = _cover_span(text, anchors, source_span) if source_span else []
    resolution = "source_span" if segments else ""
    direct = [] if segments or not normalized else list(_direct_segments(units, normalized))
    canonical_matches: list[Interval] = []
    if len(direct) == 1:
        canonical_matches = (
            _section_hits(text, canon_normalized, normalized) if source_span else []
        )
        if source_span is None or canonical_matches == [source_span]:
            segments, resolution = direct, "single_unit_match"
    if not segments and normalized and text:
        canonical_matches = canonical_matches or _section_hits(
            text, canon_normalized, normalized
        )
        candidates = [source_span] if source_span else canonical_matches
        if len(candidates) == 1:
            source_span = candidates[0]
            segments = _cover_span(text, anchors, source_span)
            if segments:
                resolution = "canonical_section_match"
    status, resolution = _classify_match(segments, by_id, raw_quote, direct, canonical_matches, resolution)
    return source_span, segments, resolution, status

def _index_sections(corpus, canonical_sections, graph_units):
    """Lập chỉ mục đoạn và lưu kết quả đối chiếu theo mục."""
    by_scope: defaultdict[Scope, list[H1Unit]] = defaultdict(list)
    by_id: dict[str, H1Unit] = {}
    for row in _materialized_rows(corpus, "unit_id").values():
        text = row.get("text")
        if not isinstance(text, str) or not (normalized := _normalize(text)):
            continue
        unit = H1Unit(row["unit_id"], str(row.get("source_block_id") or ""), text, normalized)
        by_id[unit.unit_id] = unit
        by_scope[_scope(row)].append(unit)
    sections: dict[Scope, Row] = {}
    for section in canonical_sections:
        scope = _scope(section)
        if scope in sections:
            raise ValueError(f"Trùng section canonical: {scope}")
        sections[scope] = section
    graph_by_id = _materialized_rows(graph_units, "unit_id")

    @cache
    def section_index(scope: Scope) -> tuple[str, str, tuple[UnitAnchor, ...]]:
        section = sections.get(scope, {})
        text = section.get("text")
        if not isinstance(text, str) or not text:
            return "", "", ()
        blocks = _block_positions(section, text)
        anchors = (
            anchor for u in by_scope[scope] if (anchor := _anchor_unit(u, text, blocks)) is not None
        )
        return (
            text,
            _normalize(text),
            tuple(sorted(anchors, key=lambda a: (a.start, a.end, a.unit.unit_id))),
        )
    return by_scope, by_id, graph_by_id, section_index

def build_mapping(
    corpus: Sequence[Row],
    evidence: Iterable[Row],
    *,
    canonical_sections: Iterable[Row] = (),
    graph_units: Iterable[Row] = (),
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Nối toàn bộ evidence với span H1, ưu tiên offset canonical có kiểm chứng.

    Sections đọc từ artifact đã ghim, dùng text và source_spans theo codepoint.
    Graph units tùy chọn cung cấp char_start/end theo section; evidence có offset
    cục bộ trong graph unit. Chỉ khôi phục xuyên unit khi các neo hợp lệ phủ đủ
    span theo thứ tự nguồn và khoảng hở chỉ chứa khoảng trắng đã được chứng thực.
    """
    by_scope, by_id, graph_by_id, section_index = _index_sections(
        corpus,
        canonical_sections,
        graph_units,
    )

    results: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for evidence_id, row in _materialized_rows(evidence, "evidence_id").items():
        scope = _scope(row)
        raw_quote = row.get("quote")
        if not isinstance(raw_quote, str):
            raise ValueError(f"Quote sai kiểu: {evidence_id}")
        normalized = _normalize(raw_quote)
        units = by_scope[scope]
        text, canon_normalized, anchors = section_index(scope)
        source_span, segments, resolution, status = _resolve_quote(
            graph_by_id=graph_by_id,
            row=row,
            text=text,
            normalized=normalized,
            anchors=anchors,
            units=units,
            canon_normalized=canon_normalized,
            by_id=by_id,
            raw_quote=raw_quote,
        )
        counts[status] += 1
        result: dict[str, Any] = {
            "evidence_id": evidence_id,
            "status": status,
            "doc_id": scope[0],
            "source_revision": scope[1],
            "section_key": scope[2],
            "quote": raw_quote,
            "unit_ids": [segment["unit_id"] for segment in segments],
            "segments": segments,
        }
        if resolution:
            result["resolution"] = resolution
        if source_span and segments and resolution != "single_unit_match":
            result["canonical_section_start"], result["canonical_section_end"] = source_span
        results.append(result)
    return results, dict(counts)
