"""Data contracts and schemas for SemEval 2027 MM-CultureQA pipeline."""

from __future__ import annotations

import re
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Any, Union
from urllib.parse import urlparse
from pydantic import BaseModel, Field, HttpUrl, field_validator, model_validator


class MatchingStatus(str, Enum):
    EXACT_URL_MATCH = "EXACT_URL_MATCH"
    CANONICAL_URL_MATCH = "CANONICAL_URL_MATCH"
    REDIRECT_MATCH = "REDIRECT_MATCH"
    TITLE_MATCH_REVIEW_REQUIRED = "TITLE_MATCH_REVIEW_REQUIRED"
    NO_REFERENCE_RECORD = "NO_REFERENCE_RECORD"
    AMBIGUOUS_MATCH = "AMBIGUOUS_MATCH"


class SourceType(str, Enum):
    EVQA_KB = "EVQA_KB"
    WIKIWEB2M = "WIKIWEB2M"
    WIKIPEDIA_LIVE_API = "WIKIPEDIA_LIVE_API"
    SYNTHETIC = "SYNTHETIC"


class RightsStatus(str, Enum):
    LICENSE_VERIFIED = "LICENSE_VERIFIED"
    PUBLIC_DOMAIN_VERIFIED = "PUBLIC_DOMAIN_VERIFIED"
    LICENSE_METADATA_INCOMPLETE = "LICENSE_METADATA_INCOMPLETE"
    RIGHTS_REVIEW_REQUIRED = "RIGHTS_REVIEW_REQUIRED"
    UNKNOWN_LICENSE = "UNKNOWN_LICENSE"
    DOWNLOAD_FAILED = "DOWNLOAD_FAILED"
    INVALID_IMAGE = "INVALID_IMAGE"


class ValidationStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_RUN = "NOT_RUN"
    BLOCKED = "BLOCKED"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    SKIPPED_BY_SCOPE = "SKIPPED_BY_SCOPE"


class DataQualityStatus(str, Enum):
    VALID = "VALID"
    WARNING = "WARNING"
    QUARANTINED = "QUARANTINED"
    INCOMPLETE = "INCOMPLETE"


class BlockType(str, Enum):
    PARAGRAPH = "paragraph"
    IMAGE = "image"


class ImageAssociationType(str, Enum):
    POSITIONAL_ADJACENT = "positional_adjacent"
    SECTION_LEVEL = "section_level"
    INFOBOX = "infobox"
    GALLERY = "gallery"
    UNASSOCIATED = "unassociated"


class TargetRecord(BaseModel):
    """Target entity for acquisition."""
    target_id: str
    target_name: str
    target_topic: Optional[str] = None
    expected_language: str = "en"
    wikipedia_url: str
    priority: int = 1
    notes: Optional[str] = None


class RawRecord(BaseModel):
    """Layer 1: Immutable raw source payload with provenance."""
    raw_id: str
    source_type: SourceType
    source_url: str
    canonical_url: Optional[str] = None
    payload: Dict[str, Any]
    retrieved_at: str
    raw_checksum_sha256: str
    source_record_bytes_sha256: Optional[str] = None
    parsed_payload_sha256: Optional[str] = None
    source_revision: Optional[str] = None
    source_archive_checksum: Optional[str] = None
    source_archive_path: Optional[str] = None

    @field_validator("raw_checksum_sha256")
    @classmethod
    def validate_raw_checksum_sha256(cls, v: str) -> str:
        if not isinstance(v, str) or not re.fullmatch(r"^[0-9a-f]{64}$", v):
            raise ValueError(f"raw_checksum_sha256 must be a 64-character lowercase hex string: {v!r}")
        return v

    @field_validator("parsed_payload_sha256", "source_record_bytes_sha256", "source_archive_checksum")
    @classmethod
    def validate_optional_sha256(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            if not isinstance(v, str) or not re.fullmatch(r"^[0-9a-f]{64}$", v):
                raise ValueError(f"Checksum must be a 64-character lowercase hex string: {v!r}")
        return v

    @field_validator("retrieved_at")
    @classmethod
    def validate_retrieved_at(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("retrieved_at must be a non-empty ISO 8601 datetime string")
        clean = v.strip()
        if not re.search(r"\d[Tt ]\d", clean):
            raise ValueError(f"retrieved_at is not a valid ISO 8601 datetime string (must include both date and time): {v!r}")
        clean_upper = clean.upper()
        try:
            iso_str = clean[:-1] + "+00:00" if clean_upper.endswith("Z") else clean
            dt = datetime.fromisoformat(iso_str)
        except Exception as ex:
            raise ValueError(f"retrieved_at is not a valid ISO 8601 datetime string: {v!r}") from ex
        if dt.tzinfo is None:
            raise ValueError(f"retrieved_at is not a valid ISO 8601 datetime string (must include timezone information, e.g. 'Z' or '+00:00'): {v!r}")
        return clean

    @staticmethod
    def _validate_http_url(v: Any, field_name: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{field_name} must be a non-empty string")
        clean = v.strip()
        try:
            parsed = urlparse(clean)
        except Exception as ex:
            raise ValueError(f"{field_name} is malformed: {v!r}") from ex
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"{field_name} must have http or https scheme: {v!r}")
        if not parsed.hostname or not parsed.hostname.strip() or not parsed.hostname.strip(" ."):
            raise ValueError(f"{field_name} must contain a valid hostname: {v!r}")
        try:
            port = parsed.port
        except ValueError as ex:
            raise ValueError(f"{field_name} has invalid port: {v!r}") from ex
        if port is not None and not (1 <= port <= 65535):
            raise ValueError(f"{field_name} port must be between 1 and 65535: {v!r}")
        return clean

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, v: str) -> str:
        return cls._validate_http_url(v, "source_url")

    @field_validator("canonical_url")
    @classmethod
    def validate_canonical_url(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            return cls._validate_http_url(v, "canonical_url")
        return v

    @field_validator("payload")
    @classmethod
    def validate_payload(cls, v: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(v, dict) or len(v) == 0:
            raise ValueError("payload must be a non-empty dictionary")
        return v


class InterimRecord(BaseModel):
    """Layer 2: Source matching resolution record."""
    target_id: str
    original_target_url: str
    canonical_url: Optional[str] = None
    redirect_destination_url: Optional[str] = None
    source_type: Optional[SourceType] = None
    source_record_id: Optional[str] = None
    matching_method: str
    matching_status: MatchingStatus
    match_evidence: str
    retrieved_at: str
    source_revision: Optional[str] = None


class ImageReference(BaseModel):
    """Image associated with a document section."""
    asset_id: str
    source_url: str
    section_index: int
    section_title: Optional[str] = None
    reference_description: Optional[str] = None
    caption: Optional[str] = None
    alt_text: Optional[str] = None
    mime_type: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    rights_status: RightsStatus = RightsStatus.UNKNOWN_LICENSE
    license_name: Optional[str] = None
    license_url: Optional[str] = None
    attribution_text: Optional[str] = None
    # Rich WikiWeb2M source-specific image features
    is_caption_sample: Optional[int] = None
    in_wit: Optional[int] = None
    raw_attr_desc: Optional[str] = None
    clean_attr_desc: Optional[str] = None
    raw_ref_desc: Optional[str] = None
    clean_ref_desc: Optional[str] = None
    captions: Optional[List[str]] = None


class ParagraphBlock(BaseModel):
    """Block representing a paragraph or formatted text/list in a document section."""
    block_id: str
    block_type: BlockType = BlockType.PARAGRAPH
    block_order: int
    paragraph_id: str
    text: str
    source_kind: Optional[str] = None

    @field_validator("block_type")
    @classmethod
    def validate_block_type(cls, v: Any) -> BlockType:
        if v not in (BlockType.PARAGRAPH, BlockType.PARAGRAPH.value):
            raise ValueError(
                f"block_type for ParagraphBlock must be {BlockType.PARAGRAPH.value!r}, got {v!r}"
            )
        return BlockType.PARAGRAPH


class ImageBlock(BaseModel):
    """Block representing an image placement within a document section."""
    block_id: str
    block_type: BlockType = BlockType.IMAGE
    block_order: int
    image_id: str
    association_type: ImageAssociationType
    association_evidence: str = "none"
    associated_section_id: Optional[str] = None

    @field_validator("block_type")
    @classmethod
    def validate_block_type(cls, v: Any) -> BlockType:
        if v not in (BlockType.IMAGE, BlockType.IMAGE.value):
            raise ValueError(
                f"block_type for ImageBlock must be {BlockType.IMAGE.value!r}, got {v!r}"
            )
        return BlockType.IMAGE

    @field_validator("associated_section_id")
    @classmethod
    def validate_image_block_associated_section_id(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            if not isinstance(v, str) or not v.strip() or v.strip() in ("-1", "unassociated"):
                raise ValueError(
                    f"associated_section_id must be a non-empty string and not '-1' or 'unassociated': {v!r}"
                )
        return v


class CanonicalSection(BaseModel):
    """Section of a canonical document."""
    index: int
    title: str
    text: str
    depth: int = 1
    heading_level: int = 2
    parent_index: Optional[int] = None
    subsection_index: Optional[int] = None
    image_indices: List[int] = Field(default_factory=list)
    # Rich WikiWeb2M source-specific section features
    is_section_summarization_sample: Optional[int] = None
    section_raw_1st_sentence: Optional[str] = None
    section_clean_1st_sentence: Optional[str] = None
    section_rest_sentence: Optional[str] = None
    section_contains_table_or_list: Optional[int] = None
    section_contains_images: Optional[int] = None
    # v5 hierarchy and block structure
    section_id: Optional[str] = None
    section_level: Optional[int] = None
    section_order: Optional[int] = None
    parent_section_id: Optional[str] = None
    blocks: List[Union[ParagraphBlock, ImageBlock]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _populate_v5_defaults(self) -> CanonicalSection:
        if self.section_order is None:
            self.section_order = self.index
        if self.section_level is None:
            self.section_level = self.heading_level
        if self.section_id is not None and self.blocks:
            for blk in self.blocks:
                if isinstance(blk, ImageBlock):
                    if blk.associated_section_id is None:
                        blk.associated_section_id = self.section_id
                    elif blk.associated_section_id != self.section_id:
                        raise ValueError(
                            f"ImageBlock {blk.block_id!r} associated_section_id {blk.associated_section_id!r} "
                            f"does not match containing section_id {self.section_id!r}"
                        )
        return self


class ProvenanceMetadata(BaseModel):
    """Provenance audit metadata for documents."""
    run_id: str
    source_type: SourceType
    source_archive_checksum: Optional[str] = None
    source_archive_path: Optional[str] = None
    source_record_checksum: str
    source_record_bytes_sha256: Optional[str] = None
    parsed_payload_sha256: Optional[str] = None
    created_at: str
    git_commit: Optional[str] = None
    pipeline_version: str
    raw_id: Optional[str] = None
    source_revision: Optional[str] = None
    retrieved_at: Optional[str] = None


class ImageAsset(BaseModel):
    """v5 image asset with licensing, metadata, and structural association."""
    image_id: str
    asset_id: Optional[str] = None
    sha256: str
    local_path: str
    filename: str
    original_url: str
    file_page_url: str
    download_url: str
    caption: Optional[str] = None
    alt_text: Optional[str] = None
    mime_type: str
    width: int
    height: int
    file_size_bytes: Optional[int] = None
    license: Optional[str] = None
    license_url: Optional[str] = None
    attribution: Optional[str] = None
    file_version_timestamp: Optional[str] = None
    commons_sha1: Optional[str] = None
    association_type: ImageAssociationType
    association_evidence: str
    associated_paragraph_id: Optional[str] = None
    associated_section_id: str
    license_review_required: bool = False
    sha1_mismatch: Optional[bool] = None
    rights_status: Optional[RightsStatus] = None
    download_status: Optional[str] = None
    source_rights_status: Optional[str] = None
    storage_variant: Optional[str] = None
    original_sha256: Optional[str] = None
    derived_sha256: Optional[str] = None
    derived_path: Optional[str] = None
    derived_kind: Optional[str] = None
    file_title: Optional[str] = None
    repository: Optional[str] = None
    source_url: Optional[str] = None
    role: Optional[str] = None
    candidate_asset_ids: List[str] = Field(default_factory=list)

    @field_validator("local_path")
    @classmethod
    def normalize_local_path_posix(cls, v: str) -> str:
        if isinstance(v, str):
            return v.replace("\\", "/")
        return v

    @field_validator("associated_section_id")
    @classmethod
    def validate_associated_section_id(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip() or v.strip() in ("-1", "unassociated"):
            raise ValueError(
                f"associated_section_id must be a non-empty string and not '-1' or 'unassociated': {v!r}"
            )
        return v

    @field_validator("associated_paragraph_id")
    @classmethod
    def validate_associated_paragraph_id(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            if not isinstance(v, str) or not v.strip() or v.strip() in ("-1", "unassociated"):
                raise ValueError(
                    f"associated_paragraph_id must be None or a non-empty string and not '-1' or 'unassociated': {v!r}"
                )
        return v


class CanonicalDocument(BaseModel):
    """Layer 3: Canonical, rich multimodal document representation."""
    doc_id: str
    canonical_url: str
    original_source_url: str
    title: str
    language: str = "en"
    sections: List[CanonicalSection]
    images: List[ImageReference] = Field(default_factory=list)
    provenance: ProvenanceMetadata
    content_hash_sha256: str
    quality_status: DataQualityStatus = DataQualityStatus.VALID
    quality_notes: Optional[str] = None
    quality_status_basis: Optional[str] = None
    source_metadata: Dict[str, Any] = Field(default_factory=dict)
    # v5/v6 document metadata and image assets
    page_id: Optional[int] = None
    page_key: Optional[str] = None
    page_url: Optional[str] = None
    revision_id: Optional[int] = None
    revision_timestamp: Optional[str] = None
    matching_status: Optional[str] = None
    dataset_release: Optional[str] = None
    source_record_kind: Optional[str] = None
    source_record_bytes_sha256: Optional[str] = None
    country_assignments: List[str] = Field(default_factory=list)
    category_assignments: List[str] = Field(default_factory=list)
    page_categories: List[str] = Field(default_factory=list)
    image_assets: List[ImageAsset] = Field(default_factory=list)
    untyped_image_assets: List[Dict[str, Any]] = Field(default_factory=list)
    supplemental_references: List[Dict[str, Any]] = Field(default_factory=list)

    @field_validator("doc_id")
    @classmethod
    def _validate_non_empty_doc_id(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("MISSING_DOC_ID: CanonicalDocument.doc_id must be non-empty")
        return v.strip()

    @model_validator(mode="after")
    def _validate_image_asset_references(self) -> CanonicalDocument:
        if not self.image_assets:
            return self
        section_ids = {s.section_id for s in self.sections if s.section_id is not None}
        for asset in self.image_assets:
            if not section_ids:
                raise ValueError(
                    f"ImageAsset {asset.image_id!r} has associated_section_id {asset.associated_section_id!r} "
                    f"but document has no sections with valid section_id."
                )
            if asset.associated_section_id not in section_ids:
                raise ValueError(
                    f"ImageAsset {asset.image_id!r} has associated_section_id {asset.associated_section_id!r} "
                    f"which does not match any section_id in document: {sorted(section_ids)}"
                )
        return self


class ImageAssetRecord(BaseModel):
    """Layer 4: Image asset registry item."""
    asset_id: str
    source_url: str
    parent_doc_id: str
    section_index: int
    section_title: Optional[str] = None
    reference_description: Optional[str] = None
    caption: Optional[str] = None
    alt_text: Optional[str] = None
    original_mime_type: Optional[str] = None
    http_status: Optional[int] = None
    original_dimensions: Optional[List[int]] = None # [width, height]
    file_size_bytes: Optional[int] = None
    original_sha256: Optional[str] = None
    derived_sha256: Optional[str] = None
    local_original_path: Optional[str] = None
    local_derived_path: Optional[str] = None
    conversion_history: List[str] = Field(default_factory=list)
    license_name: Optional[str] = None
    license_url: Optional[str] = None
    creator: Optional[str] = None
    attribution_text: Optional[str] = None
    license_evidence_source: Optional[str] = None
    rights_status: RightsStatus = RightsStatus.UNKNOWN_LICENSE
    references: List[Dict[str, Any]] = Field(default_factory=list)
    run_id: Optional[str] = None
    error_message: Optional[str] = None


class CrawlRunRecord(BaseModel):
    """Audit record for a pipeline or crawl run."""
    run_id: str
    started_at: str
    ended_at: Optional[str] = None
    config_hash: str
    source_versions: Dict[str, str] = Field(default_factory=dict)
    target_list_sha256: Optional[str] = None
    software_version: str
    git_commit: Optional[str] = None
    records_processed: int = 0
    records_successful: int = 0
    records_failed: int = 0
    errors: List[Union[Dict[str, Any], str]] = Field(default_factory=list)
    status: str = "RUNNING"


class ValidationResult(BaseModel):
    """Result of an automated QA check."""
    check_name: str
    category: str
    status: ValidationStatus
    details: str
    evidence: Optional[Dict[str, Any]] = None
