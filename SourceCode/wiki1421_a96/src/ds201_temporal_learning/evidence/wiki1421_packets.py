"""Đóng gói bằng chứng Stage 2 theo hợp đồng renderer CulturalPangea."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..graph.wiki1421_retrieval import RetrievalResult
from ..ServiceAdapters.pangea_continuation import RenderedEvidence
from ..vqa.experiments import limit_packet

from typing import TypedDict


class PassageSource(TypedDict):
    """Trường văn bản và nguồn của đoạn truy xuất."""

    title: str
    text: str
    doc_id: str
    source_url: str


class GraphSource(TypedDict):
    """Vị trí trích dẫn và mã bằng chứng của cạnh."""

    unit_ids: list[str]
    quote: str
    doc_id: str
    source_revision: str
    section_key: str
    segments: list[dict[str, Any]]
    evidence_id: str

Passage = dict[str, str]
Render = Callable[[Sequence[Passage]], RenderedEvidence]
_SENTENCE_END = re.compile(r"[.!?…]\s+")


def normalized(text: str) -> str:
    """Chuẩn NFC và khoảng trắng để so nội dung nguồn."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def native_passage(unit_id: str, unit: PassageSource, *, text: str | None = None) -> Passage:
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


def graph_passage(source: GraphSource, corpus: Mapping[str, dict]) -> tuple[Passage, str]:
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


def _fit(
    candidates: Sequence[tuple[Passage, str | None]],
    k: int,
    render: Render,
) -> list[Passage]:
    selected: list[Passage] = []
    content: set[str] = set()
    for passage, quote in candidates:
        if len(selected) == k:
            break
        key = normalized(passage["text"])
        if key in content or any(p["unit_id"] == passage["unit_id"] for p in selected):
            continue
        trial = [*selected, passage]
        packed = render(trial)
        if (
            len(packed.passages) != len(trial)
            or any(row["truncated"] for row in packed.trace)
            or (
                quote
                and normalized(quote).replace("<image>", "[ảnh]")
                not in normalized(packed.rendered_units[passage["unit_id"]])
            )
        ):
            continue
        selected.append(passage)
        content.add(key)
    return selected


def packet_variants(
    baseline: dict[str, Any],
    ranked_ids: Sequence[str],
    selection: RetrievalResult,
    corpus: Mapping[str, dict],
    evidence: Mapping[str, Mapping[str, Any]],
    *,
    k: int,
    render: Render,
    closed_route: bool = False,
    query_image_sha256: str | None = None,
) -> tuple[dict[str, dict], dict[str, Any]]:
    """Xuất bốn arm native và trace riêng cho quote lọt qua renderer."""
    closed = limit_packet(baseline, 0)
    b1 = limit_packet(baseline, k)
    output = {"B0": closed, "B1": b1, "B2": b1, "B3": b1}
    trace: dict[str, Any] = {
        "flat_fallback": selection.flat_fallback_reason,
        "graph_fallback": selection.graph_fallback_reason,
        "graph_sources": [],
        "displaced_flat_unit_ids": [],
        "closed_routed": closed_route,
    }
    if closed_route or k == 0:
        if closed_route:
            output.update(B2=closed, B3=closed)
        return output, trace
    if tuple(selection.flat_unit_ids) != tuple(ranked_ids):
        passages = [(native_passage(uid, corpus[uid]), None) for uid in selection.flat_unit_ids]
        flat = _fit(passages, k, render)
        if flat:
            output["B2"] = {**b1, "passages": flat}
        else:
            trace["flat_fallback"] = "NO_ENTITY_PASSAGE_FITS"
    output["B3"] = output["B2"]
    additions = []
    by_unit: dict[str, Any] = {}
    flat_ids = {row["unit_id"] for row in output["B2"]["passages"]}
    seen_quotes = set()
    for ranked in selection.edges:
        source = evidence[ranked.edge.evidence_id]
        if query_image_sha256 and any(
            corpus[uid].get("image_sha256") == query_image_sha256 for uid in source["unit_ids"]
        ):
            continue
        passage, quote = graph_passage(source, corpus)
        quote_key = (source["doc_id"], source["section_key"], normalized(quote))
        if (
            passage["unit_id"] in flat_ids
            or passage["unit_id"] in by_unit
            or quote_key in seen_quotes
        ):
            continue
        seen_quotes.add(quote_key)
        by_unit[passage["unit_id"]] = source
        additions.append((passage, quote))
    graph = _fit([*additions, *((row, None) for row in output["B2"]["passages"])], k, render)
    chosen = {row["unit_id"] for row in graph}
    trace["graph_sources"] = [
        {
            "packet_unit_id": unit,
            "evidence_id": by_unit[unit]["evidence_id"],
            "relation_id": by_unit[unit]["relation_id"],
            "source_unit_ids": list(by_unit[unit]["unit_ids"]),
            "source_segments": [dict(seg) for seg in by_unit[unit]["segments"]],
            "outside_h1_top20": any(uid not in ranked_ids for uid in by_unit[unit]["unit_ids"]),
        }
        for unit in by_unit
        if unit in chosen
    ]
    if trace["graph_sources"]:
        output["B3"] = {**b1, "passages": graph}
        trace["graph_fallback"] = None
        trace["displaced_flat_unit_ids"] = sorted(flat_ids - chosen)
    elif not trace["graph_fallback"]:
        trace["graph_fallback"] = "NO_NEW_QUOTE_SURVIVES_RENDER"
    return output, trace
