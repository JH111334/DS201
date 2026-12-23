"""End-to-End Orchestrator for Multimodal Cultural Retrieval and Evidence-Grounded VQA."""

from __future__ import annotations

from typing import Sequence

try:
    from contracts import (
        EvidenceAlignment,
        GraphEvidence,
        KGEntity,
        KGRelation,
        MultimodalQuery,
        SemEvalDocument,
        SemEvalImageAsset,
        SemEvalTextUnit,
        VisualObject,
        VQAResult,
    )
except (ImportError, ValueError):
    from SourceCode.contracts import (
        EvidenceAlignment,
        GraphEvidence,
        KGEntity,
        KGRelation,
        MultimodalQuery,
        SemEvalDocument,
        SemEvalImageAsset,
        SemEvalTextUnit,
        VisualObject,
        VQAResult,
    )
try:
    from baseline.flat_hybrid_search import FlatHybridSearchEngine
    from baseline.document_ranker import DocumentRanker
    from development.topk_graph_search import TopKGraphSearchEngine
    from development.evidence_packager import EvidencePackager
    from vqa.vqa_inference_engine import VQAInferenceEngine
except (ImportError, ValueError):
    from SourceCode.baseline.flat_hybrid_search import FlatHybridSearchEngine
    from SourceCode.baseline.document_ranker import DocumentRanker
    from SourceCode.development.topk_graph_search import TopKGraphSearchEngine
    from SourceCode.development.evidence_packager import EvidencePackager
    from SourceCode.vqa.vqa_inference_engine import VQAInferenceEngine


class CulturalRetrievalPipeline:
    """Unified pipeline orchestrating Baseline (Flat-Hybrid) and Full Development (mKG-RAG)."""

    def __init__(
        self,
        documents: Sequence[SemEvalDocument],
        text_units: Sequence[SemEvalTextUnit],
        image_assets: Sequence[SemEvalImageAsset] = (),
        entities: Sequence[KGEntity] = (),
        relations: Sequence[KGRelation] = (),
        visual_objects: Sequence[VisualObject] = (),
        *legacy_alignments: Sequence[EvidenceAlignment],
        alignments: Sequence[EvidenceAlignment] | None = None,
    ) -> None:
        """Giữ đối số liên kết ở vị trí thứ bảy cho các trình gọi cũ."""
        if len(legacy_alignments) > 1 or (legacy_alignments and alignments is not None):
            raise TypeError("alignments supplied more than once")
        if legacy_alignments:
            alignments = legacy_alignments[0]
        elif alignments is None:
            alignments = ()
        self.doc_map = {d.doc_id: d for d in documents}
        self.text_units = tuple(text_units)
        self.image_assets = tuple(image_assets)
        self.entities = tuple(entities)
        self.relations = tuple(relations)
        self.visual_objects = tuple(visual_objects)
        self.alignments = tuple(alignments)

        # Initialize core components
        self.search_engine = FlatHybridSearchEngine(text_units=self.text_units)
        self.document_ranker = DocumentRanker(documents=self.doc_map)
        self.graph_engine = TopKGraphSearchEngine(
            entities=self.entities,
            relations=self.relations,
            visual_objects=self.visual_objects,
            alignments=self.alignments,
            image_assets=self.image_assets,
        )
        self.packager = EvidencePackager()
        self.vqa_engine = VQAInferenceEngine()

    def execute(self, query: MultimodalQuery) -> VQAResult:
        """Execute retrieval and answering pipeline according to specified mode."""
        # 1. Flat-Hybrid Search (BM25 + Dense RRF)
        hits = self.search_engine.search(query)

        # 2. Document Candidate Consolidation
        top_docs = self.document_ranker.rank_documents(hits, top_k=query.top_k)

        # 3. Branching by mode
        if query.mode == "baseline":
            # Baseline: flat context only, no knowledge graph traversal
            empty_graph = GraphEvidence(subgraph_nodes=(), subgraph_triplets=())
            packet = self.packager.package(
                query=query,
                retrieved_documents=top_docs,
                graph_evidence=empty_graph,
                visual_evidence=(),
            )
        else:
            # Full Development: Top-K Bounded Graph Search (mKG-RAG)
            graph_evidence, visual_evidence = self.graph_engine.search_subgraph(
                query=query,
                top_k_candidates=top_docs,
            )
            packet = self.packager.package(
                query=query,
                retrieved_documents=top_docs,
                graph_evidence=graph_evidence,
                visual_evidence=visual_evidence,
            )

        # 4. VQA Answering Gate
        return self.vqa_engine.answer_query(query, packet)


def _sample_graph():
    """Tạo thực thể và liên kết ảnh theo mã tài liệu mẫu."""
    entities = [
        KGEntity(
            entity_id="e_cot_co",
            canonical_name="Cột cờ Hà Nội",
            entity_type="Di tích",
            aliases=("Kỳ đài Hà Nội", "Cột cờ"),
            doc_ids=("doc_cot_co",),
        ),
        KGEntity(
            entity_id="e_nha_nguyen",
            canonical_name="Nhà Nguyễn",
            entity_type="Triều đại",
            aliases=("triều Nguyễn", "vua Gia Long"),
            doc_ids=("doc_cot_co",),
        ),
        KGEntity(
            entity_id="e_chieu_cao",
            canonical_name="33,4 m",
            entity_type="Đo lường",
            aliases=("33,4 mét",),
            doc_ids=("doc_cot_co",),
        ),
        KGEntity(
            entity_id="e_van_mieu",
            canonical_name="Văn Miếu - Quốc Tử Giám",
            entity_type="Di tích",
            aliases=("Văn Miếu", "Quốc Tử Giám"),
            doc_ids=("doc_van_mieu",),
        ),
    ]

    relations = [
        KGRelation(
            relation_id="rel_01",
            subject_id="e_cot_co",
            predicate="xây_dựng_thời",
            object_id="e_nha_nguyen",
            evidence_quote="được xây dựng từ năm 1805 đến năm 1812 dưới thời vua Gia Long triều Nguyễn",
            doc_id="doc_cot_co",
        ),
        KGRelation(
            relation_id="rel_02",
            subject_id="e_cot_co",
            predicate="chiều_cao",
            object_id="e_chieu_cao",
            evidence_quote="với chiều cao tổng cộng 33,4 mét",
            doc_id="doc_cot_co",
        ),
    ]

    visual_objects = [
        VisualObject(
            object_id="vo_cc_01",
            asset_id="asset_cot_co_01",
            label="Kỳ đài",
            bbox=(120, 45, 480, 600),
            confidence=0.94,
        )
    ]

    alignments = [
        EvidenceAlignment(
            alignment_id="al_01",
            entity_id="e_cot_co",
            object_id="vo_cc_01",
            confidence=0.92,
        )
    ]
    return entities, relations, visual_objects, alignments

def _sample_corpus():
    """Dữ liệu mẫu dùng chung cho hai chế độ truy xuất."""
    docs = [
        SemEvalDocument(
            doc_id="doc_cot_co",
            source_revision="75688039",
            title="Cột cờ Hà Nội",
            url="https://vi.wikipedia.org/wiki/C%E1%BB%99t_c%E1%BB%9D_H%C3%A0_N%E1%BB%99i",
        ),
        SemEvalDocument(
            doc_id="doc_van_mieu",
            source_revision="76123456",
            title="Văn Miếu - Quốc Tử Giám",
            url="https://vi.wikipedia.org/wiki/V%C4%83n_Mi%E1%BA%BFu_-_Qu%E1%BB%91c_T%E1%BB%AD_Gi%C3%A1m",
        ),
        SemEvalDocument(
            doc_id="doc_chua_mot_cot",
            source_revision="75987654",
            title="Chùa Một Cột",
            url="https://vi.wikipedia.org/wiki/Ch%C3%B9a_M%E1%BB%99t_C%E1%BB%99t",
        ),
    ]

    units = [
        SemEvalTextUnit(
            unit_id="u_cc_01",
            block_id="b_cc_01",
            doc_id="doc_cot_co",
            text="Cột cờ Hà Nội còn gọi là Kỳ đài Hà Nội là một di tích lịch sử nằm trong khuôn viên Bảo tàng Lịch sử Quân sự Việt Nam.",
        ),
        SemEvalTextUnit(
            unit_id="u_cc_02",
            block_id="b_cc_02",
            doc_id="doc_cot_co",
            text="Công trình được xây dựng từ năm 1805 đến năm 1812 dưới thời vua Gia Long triều Nguyễn với chiều cao tổng cộng 33,4 mét.",
        ),
        SemEvalTextUnit(
            unit_id="u_vm_01",
            block_id="b_vm_01",
            doc_id="doc_van_mieu",
            text="Văn Miếu được xây dựng vào năm 1070 dưới thời vua Lý Thánh Tông là nơi thờ Khổng Tử và các bậc hiền triết Nho giáo.",
        ),
        SemEvalTextUnit(
            unit_id="u_cmc_01",
            block_id="b_cmc_01",
            doc_id="doc_chua_mot_cot",
            text="Chùa Một Cột tên chữ là Diên Hựu tự được xây dựng vào năm 1049 dưới thời vua Lý Thái Tông có kiến trúc tựa đài sen trên mặt nước.",
        ),
    ]

    assets = [
        SemEvalImageAsset(
            asset_id="asset_cot_co_01",
            sha256="8a3f890a56b1c7849e89d20c3a887b21e8d90fa3b4c12d5e6f7a8b9c0d1e2f3a",
            file_path="data/raw/images/cot_co_01.jpg",
            width=1024,
            height=768,
        ),
        SemEvalImageAsset(
            asset_id="asset_van_mieu_01",
            sha256="1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c",
            file_path="data/raw/images/van_mieu_01.jpg",
            width=1024,
            height=768,
        ),
    ]
    return docs, units, assets

def build_sample_pipeline() -> CulturalRetrievalPipeline:
    """Create a self-contained sample pipeline with verified Vietnamese cultural entities."""
    docs, units, assets = _sample_corpus()

    entities, relations, visual_objects, alignments = _sample_graph()

    return CulturalRetrievalPipeline(
        documents=docs,
        text_units=units,
        image_assets=assets,
        entities=entities,
        relations=relations,
        visual_objects=visual_objects,
        alignments=alignments,
    )
