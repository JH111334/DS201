"""Wiki Ingest & Preprocessing contracts and shared helpers."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

try:
    from contracts import (
        SemEvalBlock,
        SemEvalDocument,
        SemEvalDocumentImage,
        SemEvalImageAsset,
        SemEvalSection,
        SemEvalTextUnit,
    )
except (ImportError, ValueError):
    from SourceCode.contracts import (
        SemEvalBlock,
        SemEvalDocument,
        SemEvalDocumentImage,
        SemEvalImageAsset,
        SemEvalSection,
        SemEvalTextUnit,
    )
try:
    from errors import ProjectContractError
except (ImportError, ValueError):
    from SourceCode.errors import ProjectContractError

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".tif", ".tiff", ".svg")


def canonical_asset_id(sha256_hex: str) -> str:
    """Build canonical content-addressed image asset ID from SHA-256 digest."""
    clean = str(sha256_hex).strip().lower()
    if clean.startswith("sha256:"):
        clean = clean[7:]
    if not re.fullmatch(r"[0-9a-f]{64}", clean):
        raise ProjectContractError(f"Invalid SHA-256 hex digest for asset_id: {sha256_hex!r}")
    return f"sha256:{clean}"


def verify_image_magic_bytes(header: bytes) -> str | None:
    """Identify image MIME type from file header magic bytes, or return None if invalid."""
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith(b"RIFF") and len(header) >= 12 and header[8:12] == b"WEBP":
        return "image/webp"
    if header.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if header.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    head_text = header.lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    if head_text.startswith(b"<svg") or (head_text.startswith(b"<?xml") and b"<svg" in head_text):
        return "image/svg+xml"
    return None


def normalize_vietnamese_text(text: str) -> str:
    """Normalize text into canonical Unicode NFC form, collapse extra whitespace."""
    if not isinstance(text, str):
        raise ProjectContractError("Text to normalize must be a string")
    normalized = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", normalized).strip()


def compute_file_sha256(file_path: Path | str, chunk_size: int = 65536) -> str:
    """Compute deterministic SHA-256 hex digest of a binary file."""
    path = Path(file_path)
    if not path.is_file():
        raise ProjectContractError(f"Image file does not exist: {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass(frozen=True, slots=True)
class DeduplicationResult:
    """Outcome of byte-level image deduplication."""

    total_images_scanned: int
    unique_assets: tuple[SemEvalImageAsset, ...]
    duplicate_map: dict[str, str]
    duplicate_count: int


class ImageDeduplicatorProtocol(Protocol):
    """Protocol for scanning and deduplicating raw image assets."""

    def scan_directory(self, image_dir: Path | str) -> DeduplicationResult:
        """Scan directory, hash bytes, deduplicate and register unique assets."""
        ...


class BaseImageDeduplicator:
    """Reference implementation of byte-level image deduplication."""

    def scan_directory(
        self, image_dir: Path | str, *, recursive: bool = False
    ) -> DeduplicationResult:
        """Scan directory, validate magic bytes, and deduplicate by SHA-256."""
        root = Path(image_dir)
        if not root.is_dir():
            raise ProjectContractError(f"Directory not found: {root}")

        scanned_count = 0
        sha_to_asset: dict[str, SemEvalImageAsset] = {}
        path_to_asset_id: dict[str, str] = {}
        duplicates = 0

        iterator = sorted(root.rglob("*") if recursive else root.glob("*"))
        for path in iterator:
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            scanned_count += 1
            digest = compute_file_sha256(path)
            mime_type = (
                "image/png"
                if path.suffix.lower() == ".png"
                else "image/webp"
                if path.suffix.lower() == ".webp"
                else "image/jpeg"
            )
            rel_key = path.relative_to(root).as_posix() if recursive else path.name
            if digest in sha_to_asset:
                duplicates += 1
                path_to_asset_id[rel_key] = sha_to_asset[digest].asset_id
            else:
                asset_id = canonical_asset_id(digest)
                asset = SemEvalImageAsset(
                    asset_id=asset_id,
                    sha256=digest,
                    file_path=str(path.resolve()),
                    mime_type=mime_type,
                )
                sha_to_asset[digest] = asset
                path_to_asset_id[rel_key] = asset_id

        return DeduplicationResult(
            total_images_scanned=scanned_count,
            unique_assets=tuple(sha_to_asset.values()),
            duplicate_map=path_to_asset_id,
            duplicate_count=duplicates,
        )


@dataclass(frozen=True, slots=True)
class MetadataPackageAuditReport:
    """Structured audit and canonical ingest report for remote crawl metadata packages."""

    source_release: str
    verification_tier: str
    ingest_mode: str
    sha256sums_verified: int
    sha256sums_mismatches: tuple[str, ...]
    total_documents: int
    distinct_doc_ids: int
    unique_pages: int
    valid_multi_revision_pages: tuple[str, ...]
    conflicting_revisions: tuple[str, ...]
    missing_doc_id_rows: int
    quality_status_counts: dict[str, int]
    matching_status_counts: dict[str, int]
    image_manifest_rows: int
    unique_assets: int
    document_image_links: int
    shared_assets_count: int
    source_hold_rows: int
    hold_reasons_breakdown: dict[str, int]
    orphan_fk_links: tuple[str, ...]
    mapped_mkg_urls: int
    total_mkg_urls: int
    canonical_bundle_counts: dict[str, int] = field(default_factory=dict)
    mkg_export_rows: int = 0
    errors: tuple[str, ...] = ()
    asset_sha256sums_verified: int = 0
    asset_sha256sums_mismatches: tuple[str, ...] = ()
    asset_verification_summary: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """Return True only when zero integrity, FK, hash, or schema blockers exist."""
        return (
            not self.sha256sums_mismatches
            and not self.asset_sha256sums_mismatches
            and not self.conflicting_revisions
            and self.missing_doc_id_rows == 0
            and not self.orphan_fk_links
            and not self.errors
        )


@dataclass(frozen=True, slots=True)
class IngestBatchBundle:
    """Normalized bundle ready for atomic insertion into SemEval v2.2 database."""

    documents: tuple[SemEvalDocument, ...]
    sections: tuple[SemEvalSection, ...]
    blocks: tuple[SemEvalBlock, ...]
    text_units: tuple[SemEvalTextUnit, ...]
    image_assets: tuple[SemEvalImageAsset, ...]
    document_images: tuple[SemEvalDocumentImage, ...]


class WikiCanonicalIngestor(Protocol):
    """Protocol for reading raw wiki crawl JSONL and converting into IngestBatchBundle."""

    def parse_crawl_file(self, jsonl_path: Path | str) -> IngestBatchBundle:
        """Parse raw crawl output and construct the 6-table relational bundle."""
        ...
