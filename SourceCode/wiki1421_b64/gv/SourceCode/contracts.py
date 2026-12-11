"""Input and output contracts for DS201."""

from __future__ import annotations

from dataclasses import dataclass

try:
    from .errors import ProjectContractError
except (ImportError, ValueError):
    try:
        from errors import ProjectContractError
    except (ImportError, ValueError):
        from SourceCode.errors import ProjectContractError
from enum import Enum


class Era(str, Enum):
    """Supported historical eras."""

    BCE = "BCE"
    CE = "CE"


@dataclass(frozen=True, slots=True)
class HistoricalYear:
    """Represent a historical year with no civil year zero."""

    era: Era
    year: int

    def __post_init__(self) -> None:
        if self.year < 1:
            raise ProjectContractError("HistoricalYear.year must be positive")

    @property
    def astronomical(self) -> int:
        """Map 1 BCE to 0 and 1 CE to 1 for arithmetic only."""
        return self.year if self.era is Era.CE else 1 - self.year


def _require(value: str, name: str) -> None:
    """Reject blank identifiers and text fields."""
    if not isinstance(value, str) or not value.strip():
        raise ProjectContractError(f"{name} must be a non-empty string")


@dataclass(frozen=True, slots=True)
class TemporalQuery:
    """Identify one evidence-grounded temporal retrieval request."""

    query_id: str
    text: str
    start: HistoricalYear
    end: HistoricalYear
    corpus_version: str
    top_k: int = 10

    def __post_init__(self) -> None:
        for name in ("query_id", "text", "corpus_version"):
            _require(getattr(self, name), name)
        if self.start.astronomical > self.end.astronomical:
            raise ProjectContractError("start must not be after end")
        if self.top_k < 1 or self.top_k > 100:
            raise ProjectContractError("top_k must be in [1, 100]")


@dataclass(frozen=True, slots=True)
class TemporalHit:
    """Return one ranked historical chunk with separate scores."""

    chunk_id: str
    rank: int
    content_score: float
    temporal_score: float
    evidence_uri: str
    representation_version: str

    def __post_init__(self) -> None:
        for name in ("chunk_id", "evidence_uri", "representation_version"):
            _require(getattr(self, name), name)
        if self.rank < 1:
            raise ProjectContractError("rank must be positive")


# ============================================================================
# SemEval v2.2 Database & Retrieval Contracts
# ============================================================================

@dataclass(frozen=True, slots=True)
class SemEvalDocument:
    """Canonical document entry in semeval.documents."""

    doc_id: str
    source_revision: str
    title: str
    url: str
    lang: str = "vi"
    created_at: str = ""

    def __post_init__(self) -> None:
        for name in ("doc_id", "source_revision", "title", "url"):
            _require(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class SemEvalSection:
    """Document section entry in semeval.document_sections."""

    section_key: str
    doc_id: str
    heading: str
    level: int = 1
    order_index: int = 0
    parent_key: str | None = None

    def __post_init__(self) -> None:
        for name in ("section_key", "doc_id", "heading"):
            _require(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class SemEvalBlock:
    """Document block entry in semeval.document_blocks."""

    block_id: str
    section_key: str
    block_type: str
    order_index: int
    content_hash: str

    def __post_init__(self) -> None:
        for name in ("block_id", "section_key", "block_type", "content_hash"):
            _require(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class SemEvalTextUnit:
    """Fine-grained text passage in semeval.text_units."""

    unit_id: str
    block_id: str
    doc_id: str
    text: str
    token_count: int = 0
    char_start: int = 0
    char_end: int = 0

    def __post_init__(self) -> None:
        for name in ("unit_id", "block_id", "doc_id", "text"):
            _require(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class SemEvalImageAsset:
    """Deduplicated image asset in semeval.image_assets."""

    asset_id: str
    sha256: str
    file_path: str
    width: int = 0
    height: int = 0
    mime_type: str = "image/jpeg"

    def __post_init__(self) -> None:
        for name in ("asset_id", "sha256", "file_path"):
            _require(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class SemEvalDocumentImage:
    """Mapping between document, section and image asset in semeval.document_images."""

    doc_image_id: str
    doc_id: str
    asset_id: str
    section_key: str
    caption: str = ""
    alt_text: str = ""

    def __post_init__(self) -> None:
        for name in ("doc_image_id", "doc_id", "asset_id", "section_key"):
            _require(getattr(self, name), name)


# ============================================================================
# Knowledge Graph & Multimodal Alignment Contracts
# ============================================================================

@dataclass(frozen=True, slots=True)
class KGEntity:
    """Cultural knowledge entity."""

    entity_id: str
    canonical_name: str
    entity_type: str
    aliases: tuple[str, ...] = ()
    doc_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("entity_id", "canonical_name", "entity_type"):
            _require(getattr(self, name), name)
        if not isinstance(self.aliases, tuple):
            object.__setattr__(self, "aliases", tuple(self.aliases))
        if not isinstance(self.doc_ids, tuple):
            object.__setattr__(self, "doc_ids", tuple(self.doc_ids))


@dataclass(frozen=True, slots=True)
class KGRelation:
    """Knowledge graph triplet with provenance quote and exact span invariant."""

    relation_id: str
    subject_id: str
    predicate: str
    object_id: str
    evidence_quote: str
    doc_id: str
    source_revision: str = ""
    section_key: str = ""
    unit_id: str = ""
    char_start: int | None = None
    char_end: int | None = None

    def __post_init__(self) -> None:
        for name in ("relation_id", "subject_id", "predicate", "object_id", "evidence_quote", "doc_id"):
            _require(getattr(self, name), name)
        if (self.char_start is not None) or (self.char_end is not None):
            if self.char_start is None or self.char_end is None:
                raise ProjectContractError("Both char_start and char_end must be provided together")
            if self.char_start < 0 or self.char_end <= self.char_start:
                raise ProjectContractError("Invalid char_start/char_end range on KGRelation")
            if (self.char_end - self.char_start) != len(self.evidence_quote):
                raise ProjectContractError(
                    f"KGRelation span mismatch: char_end({self.char_end}) - char_start({self.char_start}) "
                    f"= {self.char_end - self.char_start} != len(evidence_quote) ({len(self.evidence_quote)})"
                )


@dataclass(frozen=True, slots=True)
class VisualObject:
    """Detected visual object within an image asset, scoped to an article occurrence."""

    object_id: str
    asset_id: str
    label: str
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixel_xyxy
    confidence: float
    doc_id: str = ""
    source_revision: str = ""
    section_key: str = ""
    occurrence_id: str = ""
    src_object_id: str = ""
    model_rev: str = ""
    bbox_coord_system: str = "pixel_xyxy"
    bbox_norm: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        for name in ("object_id", "asset_id", "label"):
            _require(getattr(self, name), name)
        if not isinstance(self.bbox, tuple):
            object.__setattr__(self, "bbox", tuple(int(x) for x in self.bbox))
        if len(self.bbox) != 4:
            raise ProjectContractError("VisualObject.bbox must contain exactly 4 coordinates")
        if self.bbox_norm is not None:
            if not isinstance(self.bbox_norm, tuple):
                object.__setattr__(self, "bbox_norm", tuple(float(x) for x in self.bbox_norm))
            if len(self.bbox_norm) != 4:
                raise ProjectContractError("VisualObject.bbox_norm must contain exactly 4 normalized coordinates")
            x1, y1, x2, y2 = self.bbox_norm
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                raise ProjectContractError(
                    f"VisualObject.bbox_norm out of [0, 1] bounds: {self.bbox_norm}"
                )
        if not self.src_object_id:
            object.__setattr__(self, "src_object_id", self.object_id)


@dataclass(frozen=True, slots=True)
class VisualRelation:
    """Visual relation between two VisualObjects in the same image occurrence (maps to semeval.visual_relations)."""

    visual_relation_id: str
    asset_id: str
    src_object_id: str
    dst_object_id: str
    predicate: str
    score: float
    model_rev: str
    union_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    union_bbox_norm: tuple[float, float, float, float] | None = None
    bbox_coord_system: str = "pixel_xyxy"
    doc_id: str = ""
    source_revision: str = ""
    section_key: str = ""
    occurrence_id: str = ""

    def __post_init__(self) -> None:
        for name in ("visual_relation_id", "asset_id", "src_object_id", "dst_object_id", "predicate", "model_rev"):
            _require(getattr(self, name), name)
        if not (0.0 <= float(self.score) <= 1.0):
            raise ProjectContractError(f"VisualRelation.score must be in [0, 1], got {self.score}")
        if not isinstance(self.union_bbox, tuple):
            object.__setattr__(self, "union_bbox", tuple(int(x) for x in self.union_bbox))
        if len(self.union_bbox) != 4:
            raise ProjectContractError("VisualRelation.union_bbox must contain exactly 4 coordinates")
        if self.union_bbox_norm is not None and not isinstance(self.union_bbox_norm, tuple):
            object.__setattr__(self, "union_bbox_norm", tuple(float(x) for x in self.union_bbox_norm))


@dataclass(frozen=True, slots=True)
class EvidenceAlignment:
    """Alignment between text entity/relation and visual object/relation scoped to a document occurrence."""

    alignment_id: str
    entity_id: str
    object_id: str
    confidence: float
    doc_id: str = ""
    source_revision: str = ""
    section_key: str = ""
    occurrence_id: str = ""
    asset_id: str = ""
    src_object_id: str = ""
    visual_relation_id: str | None = None
    relation_id: str | None = None
    visual_scope: str = "object"
    status: str = "candidate"
    method: str = ""
    matcher_version: str = ""
    model_rev: str = ""
    alignment_subtype: str = ""
    pixel_observation: str = ""
    caption_contribution: str = ""

    def __post_init__(self) -> None:
        for name in ("alignment_id", "entity_id", "object_id"):
            _require(getattr(self, name), name)
        if self.visual_scope not in ("object", "visual_relation", "whole_image"):
            raise ProjectContractError(
                f"EvidenceAlignment.visual_scope must be object|visual_relation|whole_image, got {self.visual_scope}"
            )
        if self.status not in ("candidate", "verified", "rejected"):
            raise ProjectContractError(
                f"EvidenceAlignment.status must be candidate|verified|rejected, got {self.status}"
            )
        if not self.src_object_id:
            object.__setattr__(self, "src_object_id", self.object_id)


@dataclass(frozen=True, slots=True)
class RelationAlignmentBridge:
    """Cross-modal relation bridge linking a VisualRelation occurrence to a KGRelation in the same section."""

    bridge_id: str
    doc_id: str
    source_revision: str
    section_key: str
    occurrence_id: str
    visual_relation_id: str
    text_relation_id: str
    visual_predicate: str
    text_predicate: str
    asset_id: str = ""
    subj_alignment_id: str | None = None
    obj_alignment_id: str | None = None
    subject_object_id: str | None = None
    object_object_id: str | None = None
    endpoint_mapping: str = "direct"
    bridge_role: str = "context_navigation_only"
    status: str = "candidate"
    score: float = 0.0
    text_status: str = "candidate"
    dual_roi_verified: bool = False
    pixel_observation: str = ""
    caption_contribution: str = ""
    reason: str = ""
    policy_version: str = ""

    def __post_init__(self) -> None:
        for name in (
            "bridge_id",
            "doc_id",
            "source_revision",
            "section_key",
            "occurrence_id",
            "visual_relation_id",
            "text_relation_id",
            "visual_predicate",
            "text_predicate",
        ):
            _require(getattr(self, name), name)
        if self.endpoint_mapping not in ("direct", "inverse"):
            raise ProjectContractError(
                f"RelationAlignmentBridge.endpoint_mapping must be direct|inverse, got {self.endpoint_mapping}"
            )
        if self.bridge_role not in ("asserted_cross_modal_evidence", "context_navigation_only"):
            raise ProjectContractError(
                f"RelationAlignmentBridge.bridge_role invalid: {self.bridge_role}"
            )
        if self.status not in ("candidate", "verified", "rejected"):
            raise ProjectContractError(
                f"RelationAlignmentBridge.status must be candidate|verified|rejected, got {self.status}"
            )


# ============================================================================
# Retrieval & Candidate Ranking Contracts
# ============================================================================

@dataclass(frozen=True, slots=True)
class MultimodalQuery:
    """Incoming user query containing text and optional image."""

    query_id: str
    question_text: str
    query_image_sha256: str | None = None
    query_image_path: str | None = None
    top_k: int = 5
    alpha: float = 0.5  # Weight between BM25 (1 - alpha) and Dense (alpha)
    mode: str = "full_dev"  # "baseline" or "full_dev"

    def __post_init__(self) -> None:
        for name in ("query_id", "question_text"):
            _require(getattr(self, name), name)
        if self.top_k < 1 or self.top_k > 100:
            raise ProjectContractError("top_k must be in [1, 100]")
        if not (0.0 <= self.alpha <= 1.0):
            raise ProjectContractError("alpha must be in [0.0, 1.0]")
        if self.mode not in ("baseline", "full_dev"):
            raise ProjectContractError("mode must be 'baseline' or 'full_dev'")


@dataclass(frozen=True, slots=True)
class TextUnitHit:
    """Ranked text unit candidate."""

    unit_id: str
    doc_id: str
    text: str
    score: float
    lexical_score: float = 0.0
    dense_score: float = 0.0
    rank: int = 1

    def __post_init__(self) -> None:
        for name in ("unit_id", "doc_id", "text"):
            _require(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class DocumentCandidate:
    """Consolidated document candidate from RRF."""

    doc_id: str
    title: str
    source_revision: str
    rrf_score: float
    rrf_rank: int
    matched_units: tuple[TextUnitHit, ...] = ()
    matched_images: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("doc_id", "title"):
            _require(getattr(self, name), name)


# ============================================================================
# Evidence Packet & VQA Contracts (semeval-vqa-evidence-2.2)
# ============================================================================

@dataclass(frozen=True, slots=True)
class GraphNodeEvidence:
    """Entity node in subgraph evidence."""

    entity_id: str
    canonical_name: str
    type: str


@dataclass(frozen=True, slots=True)
class GraphTripletEvidence:
    """Relation triplet in subgraph evidence."""

    subject: str
    predicate: str
    object: str
    evidence_quote: str
    relation_id: str = ""
    unit_id: str = ""
    scope_qualifier: str = "exact"
    has_disjunction_choice: bool = False
    disjunction_group_id: str = ""
    visual_relation_id: str | None = None
    occurrence_id: str = ""


@dataclass(frozen=True, slots=True)
class GraphEvidence:
    """Knowledge graph evidence package."""

    subgraph_nodes: tuple[GraphNodeEvidence, ...]
    subgraph_triplets: tuple[GraphTripletEvidence, ...]
    visual_relations: tuple[dict[str, object], ...] = ()


@dataclass(frozen=True, slots=True)
class VisualEvidence:
    """Visual asset evidence with object localization."""

    asset_id: str
    sha256: str
    bbox: tuple[int, int, int, int]
    object_label: str
    alignment_confidence: float
    occurrence_id: str = ""
    alignment_status: str = "verified"
    visual_basis: str = ""
    pixel_observation: str = ""
    caption_contribution: str = ""


@dataclass(frozen=True, slots=True)
class EvidenceSummary:
    """Audit summary for answering gate."""

    top_confidence: float
    has_sufficient_evidence: bool
    abstain_recommended: bool


@dataclass(frozen=True, slots=True)
class EvidencePacket:
    """Standardized multimodal evidence packet for VLM."""

    schema_version: str
    query: dict[str, str | None]
    retrieved_documents: tuple[dict[str, object], ...]
    graph_evidence: GraphEvidence
    visual_evidence: tuple[VisualEvidence, ...]
    summary: EvidenceSummary


@dataclass(frozen=True, slots=True)
class VQAResult:
    """Final answer returned by VQA engine."""

    query_id: str
    answer: str
    confidence: float
    is_abstained: bool
    citations: tuple[str, ...]
    evidence_packet: EvidencePacket | None = None
