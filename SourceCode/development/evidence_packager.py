"""Evidence packager serializing multimodal graph and text context into semeval-vqa-evidence-2.2 JSON."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Sequence

try:
    from contracts import (
        DocumentCandidate,
        EvidencePacket,
        EvidenceSummary,
        GraphEvidence,
        MultimodalQuery,
        VisualEvidence,
    )
except (ImportError, ValueError):
    from SourceCode.contracts import (
        DocumentCandidate,
        EvidencePacket,
        EvidenceSummary,
        GraphEvidence,
        MultimodalQuery,
        VisualEvidence,
    )
try:
    from errors import ProjectContractError
except (ImportError, ValueError):
    from SourceCode.errors import ProjectContractError


class EvidencePackager:
    """Constructs and validates semeval-vqa-evidence-2.2 EvidencePackets."""

    SCHEMA_VERSION = "semeval-vqa-evidence-2.2"

    def __init__(self, abstain_threshold: float = 0.01) -> None:
        self.abstain_threshold = abstain_threshold

    def package(
        self,
        query: MultimodalQuery,
        retrieved_documents: Sequence[DocumentCandidate],
        graph_evidence: GraphEvidence,
        visual_evidence: Sequence[VisualEvidence] = (),
    ) -> EvidencePacket:
        """Assemble retrieved context and graph facts into a structured EvidencePacket."""
        if not query.question_text.strip():
            raise ProjectContractError("Query question_text cannot be blank")

        # Format retrieved docs summary
        doc_summaries: list[dict[str, Any]] = []
        for doc in retrieved_documents:
            doc_summaries.append(
                {
                    "doc_id": doc.doc_id,
                    "source_revision": doc.source_revision,
                    "title": doc.title,
                    "rrf_rank": doc.rrf_rank,
                    "rrf_score": round(doc.rrf_score, 6),
                }
            )

        top_confidence = retrieved_documents[0].rrf_score if retrieved_documents else 0.0
        
        # Check if query has real grounded evidence in candidate documents or knowledge graph
        has_lexical_evidence = any(
            unit.lexical_score > 0.0
            for doc in retrieved_documents
            for unit in doc.matched_units
        )
        has_graph_evidence = len(graph_evidence.subgraph_triplets) > 0

        # In full_dev mode, graph facts are required; in baseline mode, verified lexical match is required
        if query.mode == "full_dev":
            has_grounded_evidence = has_graph_evidence
        else:
            has_grounded_evidence = has_lexical_evidence

        has_sufficient = (
            len(retrieved_documents) > 0
            and has_grounded_evidence
            and (top_confidence >= self.abstain_threshold)
        )
        abstain = not has_sufficient

        summary = EvidenceSummary(
            top_confidence=float(round(top_confidence, 4)),
            has_sufficient_evidence=has_sufficient,
            abstain_recommended=abstain,
        )

        return EvidencePacket(
            schema_version=self.SCHEMA_VERSION,
            query={
                "query_id": query.query_id,
                "question_text": query.question_text,
                "query_image_sha256": query.query_image_sha256,
            },
            retrieved_documents=tuple(doc_summaries),
            graph_evidence=graph_evidence,
            visual_evidence=tuple(visual_evidence),
            summary=summary,
        )

    def to_dict(self, packet: EvidencePacket) -> dict[str, Any]:
        """Convert EvidencePacket to serializable Python dictionary."""
        return asdict(packet)

    def to_json(self, packet: EvidencePacket, indent: int = 2) -> str:
        """Serialize EvidencePacket to canonical JSON string."""
        data = self.to_dict(packet)
        return json.dumps(data, indent=indent, ensure_ascii=False)
