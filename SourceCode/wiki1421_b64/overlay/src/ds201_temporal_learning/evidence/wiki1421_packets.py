"""Đóng gói bằng chứng Stage 2 theo hợp đồng renderer CulturalPangea."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

from ..graph.wiki1421_retrieval import RetrievalResult
from ..ServiceAdapters.pangea_continuation import RenderedEvidence
from ..vqa.experiments import limit_packet
from .wiki1421_graph_evidence import (
    Passage,
    graph_options,
    guard_decision,
    normalized,
)
from .wiki1421_graph_evidence import (
    native_passage as native_passage,
)

Render = Callable[[Sequence[Passage]], RenderedEvidence]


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


def _validate_guard_budget(entities: Mapping[str, Collection[str]] | None, k: int) -> None:
    if entities is not None and k != 1:
        raise ValueError("Chính sách thay đoạn Graph chỉ dùng với K=1")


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
    guarded_unit_entities: Mapping[str, Collection[str]] | None = None,
) -> tuple[dict[str, dict], dict[str, Any]]:
    """Xuất bốn arm native và trace riêng cho quote lọt qua renderer."""
    _validate_guard_budget(guarded_unit_entities, k)
    b1 = limit_packet(baseline, k)
    output = {"B0": limit_packet(baseline, 0), "B1": b1, "B2": b1, "B3": b1}
    trace: dict[str, Any] = {
        "flat_fallback": selection.flat_fallback_reason,
        "graph_fallback": selection.graph_fallback_reason,
        "graph_sources": [],
        "displaced_flat_unit_ids": [],
        "closed_routed": closed_route,
    }
    if closed_route or k == 0:
        if closed_route:
            output.update(B2=output["B0"], B3=output["B0"])
        return output, trace
    if tuple(selection.flat_unit_ids) != tuple(ranked_ids):
        passages = [(native_passage(uid, corpus[uid]), None) for uid in selection.flat_unit_ids]
        flat = _fit(passages, k, render)
        if flat:
            output["B2"] = {**b1, "passages": flat}
        else:
            trace["flat_fallback"] = "NO_ENTITY_PASSAGE_FITS"
    output["B3"] = output["B2"]
    flat_passages = output["B2"]["passages"]
    flat_ids = {row["unit_id"] for row in flat_passages}
    options = graph_options(selection, flat_ids, corpus, evidence, query_image_sha256)
    additions = [(candidate.passage, candidate.quote) for candidate in options.values()]
    graph = _fit([*additions, *((row, None) for row in flat_passages)], k, render)
    if guarded_unit_entities is not None:
        decision, relation_id = guard_decision(
            graph,
            options,
            flat_passages,
            selection,
            corpus,
            shortlist=ranked_ids,
            unit_entities=guarded_unit_entities,
        )
        trace["graph_selection"] = {"decision": decision, "candidate_relation_id": relation_id}
        if decision in {"NO_SCOPED_GRAPH_ANCHOR", "FLAT_ANCHOR_AT_LEAST_AS_STRONG"}:
            trace["graph_fallback"] = decision
            return output, trace
    chosen = {row["unit_id"] for row in graph}
    trace["graph_sources"] = [
        {
            "packet_unit_id": unit,
            "evidence_id": candidate.source["evidence_id"],
            "relation_id": candidate.source["relation_id"],
            "source_unit_ids": list(candidate.source["unit_ids"]),
            "source_segments": [dict(seg) for seg in candidate.source["segments"]],
            "outside_h1_top20": any(uid not in ranked_ids for uid in candidate.source["unit_ids"]),
        }
        for unit, candidate in options.items()
        if unit in chosen
    ]
    if trace["graph_sources"]:
        output["B3"] = {**b1, "passages": graph}
        trace["graph_fallback"] = None
        trace["displaced_flat_unit_ids"] = sorted(flat_ids - chosen)
    elif not trace["graph_fallback"]:
        trace["graph_fallback"] = "NO_NEW_QUOTE_SURVIVES_RENDER"
    return output, trace
