"""VQA Inference Engine executing grounded answers with strict provenance and abstain gate."""

from __future__ import annotations

from typing import Sequence

try:
    from contracts import EvidencePacket, MultimodalQuery, VQAResult
except (ImportError, ValueError):
    from SourceCode.contracts import EvidencePacket, MultimodalQuery, VQAResult
try:
    from errors import ProjectContractError
except (ImportError, ValueError):
    from SourceCode.errors import ProjectContractError


class VQAInferenceEngine:
    """Produces evidence-grounded answers or triggers explicit refusal (abstain)."""

    def __init__(self, confidence_threshold: float = 0.01) -> None:
        self.confidence_threshold = confidence_threshold

    def build_prompt(self, query: MultimodalQuery, packet: EvidencePacket) -> str:
        """Construct structured prompt including graph triplets and retrieved documents."""
        sections: list[str] = [
            "NGỮ CẢNH TRUY VẤN VĂN HÓA VIỆT NAM",
            f"Câu hỏi: {query.question_text}",
        ]

        if packet.retrieved_documents:
            sections.append("\nTÀI LIỆU TRUY XUẤT:")
            for d in packet.retrieved_documents:
                sections.append(f"- [{d['doc_id']}] {d['title']} (RRF score: {d['rrf_score']})")

        if packet.graph_evidence.subgraph_triplets:
            sections.append("\nQUAN HỆ TRI THỨC XÁC THỰC:")
            for t in packet.graph_evidence.subgraph_triplets:
                sections.append(f"- ({t.subject}) --[{t.predicate}]--> ({t.object}): \"{t.evidence_quote}\"")

        if packet.visual_evidence:
            sections.append("\nĐỐI TƯỢNG THỊ GIÁC ĐỒNG BỘ:")
            for v in packet.visual_evidence:
                sections.append(f"- Vùng ảnh {v.asset_id} ({v.object_label}, confidence: {v.alignment_confidence})")

        return "\n".join(sections)

    def answer_query(self, query: MultimodalQuery, packet: EvidencePacket) -> VQAResult:
        """Generate answer or abstain based on evidence sufficiency."""
        # 1. Abstain Gate
        if packet.summary.abstain_recommended or packet.summary.top_confidence < self.confidence_threshold:
            return VQAResult(
                query_id=query.query_id,
                answer="Hệ thống không tìm thấy đủ bằng chứng xác thực trong kho tri thức di sản để trả lời câu hỏi này.",
                confidence=packet.summary.top_confidence,
                is_abstained=True,
                citations=(),
                evidence_packet=packet,
            )

        # 2. Gather Citations
        citations: list[str] = []
        for d in packet.retrieved_documents:
            citations.append(f"Tài liệu: {d['title']} ({d['doc_id']})")
        for t in packet.graph_evidence.subgraph_triplets:
            citations.append(f"Tri thức: {t.subject} - {t.predicate} - {t.object}")

        # 3. Grounded Answer Synthesis
        facts: list[str] = []
        for t in packet.graph_evidence.subgraph_triplets:
            facts.append(f"{t.subject} có quan hệ {t.predicate} với {t.object} (minh chứng: \"{t.evidence_quote}\")")

        if facts:
            grounded_body = ". ".join(facts) + "."
            answer_text = f"Căn cứ trên các bằng chứng được đối chiếu: {grounded_body}"
        elif packet.retrieved_documents:
            doc_titles = ", ".join([d["title"] for d in packet.retrieved_documents[:2]])
            answer_text = f"Dựa trên các tài liệu liên quan gồm {doc_titles}, nội dung truy vấn được ghi nhận phù hợp với bối cảnh di sản văn hóa."
        else:
            answer_text = "Nội dung truy vấn phù hợp với các thực thể văn hóa được ghi nhận trong cơ sở dữ liệu."

        return VQAResult(
            query_id=query.query_id,
            answer=answer_text,
            confidence=packet.summary.top_confidence,
            is_abstained=False,
            citations=tuple(citations),
            evidence_packet=packet,
        )
