"""Wiki Ingest & Preprocessing contracts and skeleton logic.

This module provides the standardized contracts, interfaces, and skeleton helpers
for data ingestion, byte-level image deduplication, text canonicalization, and
database loading into the SemEval v2.2 schema.
"""

from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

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


def normalize_vietnamese_text(text: str) -> str:
    """Normalize text into canonical Unicode NFC form, strip extra whitespace."""
    if not isinstance(text, str):
        raise ProjectContractError("Text to normalize must be a string")
    normalized = unicodedata.normalize("NFC", text)
    # Collapse multiple consecutive whitespace/newlines into single space
    import re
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
    duplicate_map: dict[str, str]  # filename/path -> canonical asset_id
    duplicate_count: int


class ImageDeduplicatorProtocol(Protocol):
    """Protocol for scanning and deduplicating raw image assets."""

    def scan_directory(self, image_dir: Path | str) -> DeduplicationResult:
        """Scan directory, hash bytes, deduplicate and register unique assets."""
        ...


class BaseImageDeduplicator:
    """Reference implementation of byte-level image deduplication."""

    def scan_directory(self, image_dir: Path | str) -> DeduplicationResult:
        """Scan directory and group by SHA-256."""
        root = Path(image_dir)
        if not root.is_dir():
            raise ProjectContractError(f"Directory not found: {root}")

        scanned_count = 0
        sha_to_asset: dict[str, SemEvalImageAsset] = {}
        path_to_asset_id: dict[str, str] = {}
        duplicates = 0

        # Deterministic alphabetical ordering
        for path in sorted(root.glob("*")):
            if not path.is_file() or path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            scanned_count += 1
            digest = compute_file_sha256(path)
            if digest in sha_to_asset:
                duplicates += 1
                canonical_asset = sha_to_asset[digest]
                path_to_asset_id[path.name] = canonical_asset.asset_id
            else:
                asset_id = f"asset_{digest[:16]}"
                mime_type = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
                asset = SemEvalImageAsset(
                    asset_id=asset_id,
                    sha256=digest,
                    file_path=str(path.resolve()),
                    mime_type=mime_type,
                )
                sha_to_asset[digest] = asset
                path_to_asset_id[path.name] = asset_id

        return DeduplicationResult(
            total_images_scanned=scanned_count,
            unique_assets=tuple(sha_to_asset.values()),
            duplicate_map=path_to_asset_id,
            duplicate_count=duplicates,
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
