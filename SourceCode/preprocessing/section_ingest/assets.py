"""Preserve image occurrences, evaluate hold policies, and verify content-addressed assets."""

from __future__ import annotations

import hashlib
import io
import mimetypes
from pathlib import Path
from typing import Any

from .storage import stable_id, _store

ALLOWED_INGEST_MODES = ("byte_verified", "metadata_only")


def canonical_asset_id(digest: str) -> str:
    """Return canonical content-addressed asset identifier."""
    return f"sha256:{digest}"


def evaluate_image_hold_reason(asset: dict[str, Any]) -> str | None:
    """Return canonical hold reason if an image asset fails safety, integrity, or rights checks."""
    if not asset.get("sha256") or not asset.get("local_path"):
        return "IMAGE_BYTES_UNAVAILABLE"
    if asset.get("file_size_bytes") == 0:
        return "ZERO_BYTE_IMAGE"
    dl_status = asset.get("download_status")
    rights_status = asset.get("rights_status")
    if dl_status == "DOWNLOAD_FAILED" or rights_status == "DOWNLOAD_FAILED":
        return "DOWNLOAD_FAILED"
    if dl_status == "INVALID_IMAGE" or rights_status == "INVALID_IMAGE" or asset.get("raster_decoded") is False:
        return "INVALID_IMAGE"
    if asset.get("sha1_mismatch") is True:
        return "COMMONS_SHA1_MISMATCH"
    if asset.get("mime_type") == "image/svg+xml" and not asset.get("derived_sha256"):
        return "SVG_NOT_ENCODER_READY"
    if rights_status in ("UNKNOWN_LICENSE", "RIGHTS_REVIEW_REQUIRED") or asset.get("license_review_required") is True:
        return "RIGHTS_HOLD_OR_UNKNOWN_LICENSE"
    return None


def _verify_local_image_bytes(
    asset: dict[str, Any], asset_root: Path
) -> tuple[bytes, str, int, int, str] | None:
    """Read and cryptographically verify local image bytes and raster metadata."""
    path = (asset_root / asset["local_path"]).resolve()
    if not path.is_relative_to(asset_root.resolve()):
        raise ValueError("ASSET_PATH_ESCAPE")
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    if len(data) == 0:
        raise ValueError("ZERO_BYTE_IMAGE_ON_DISK")
    digest = hashlib.sha256(data).hexdigest()
    if digest != asset["sha256"]:
        raise ValueError("ASSET_HASH_MISMATCH")

    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        image.verify()
    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
        mime = Image.MIME.get(image.format) or asset.get("mime_type", "application/octet-stream")
        # Some source records describe an MPO by its JPEG container MIME.
        container_mime = "image/jpeg" if image.format == "MPO" else mime
        if asset["mime_type"] not in (mime, container_mime):
            raise ValueError("ASSET_METADATA_MISMATCH")
        declared = (asset["width"], asset["height"])
        if declared != image.size:
            # Accept display dimensions only when the EXIF rotation explains the swap.
            if declared != (height, width) or image.getexif().get(274) not in (5, 6, 7, 8):
                raise ValueError("ASSET_METADATA_MISMATCH")
    return data, digest, width, height, container_mime


def _append_hold(result: dict[str, Any], doc_id: str, block_id: str, reason: str, **extra: Any) -> None:
    entry: dict[str, Any] = {"doc_id": doc_id, "block_id": block_id, "reason": reason}
    entry.update(extra)
    result["holds"].append(entry)


def add_assets(
    doc: dict[str, Any],
    result: dict[str, Any],
    section_keys: dict[int, str],
    asset_root: Path | None,
    output_root: Path,
    ingest_mode: str = "byte_verified",
) -> None:
    """Attach verified bytes (or verified remote metadata) and structural source provenance."""
    if ingest_mode not in ALLOWED_INGEST_MODES:
        raise ValueError(f"INVALID_INGEST_MODE: {ingest_mode!r}")
    if ingest_mode == "byte_verified" and asset_root is None:
        raise ValueError("ASSET_ROOT_REQUIRED_FOR_BYTE_VERIFIED_MODE")

    document = result["documents"][0]
    doc_id = document["doc_id"]
    sections = doc["sections"]
    assets = {a["image_id"]: a for a in doc.get("image_assets", [])}
    seen_assets: set[str] = set()

    for section in sections:
        sec_key = section_keys[section["index"]]
        for block in section.get("blocks", []):
            if block["block_type"] != "image":
                continue
            asset = assets.get(block["image_id"])
            if not asset:
                _append_hold(result, doc_id, block["block_id"], "IMAGE_BYTES_UNAVAILABLE")
                continue

            if asset["associated_section_id"] != sec_key:
                raise ValueError("ASSET_SECTION_MISMATCH")

            hold_reason = evaluate_image_hold_reason(asset)
            if hold_reason is not None:
                _append_hold(
                    result,
                    doc_id,
                    block["block_id"],
                    hold_reason,
                    source_image_id=asset.get("image_id"),
                )
                continue

            if ingest_mode == "byte_verified":
                assert asset_root is not None
                verified = _verify_local_image_bytes(asset, asset_root)
                if verified is None:
                    _append_hold(result, doc_id, block["block_id"], "IMAGE_BYTES_UNAVAILABLE")
                    continue
                data, digest, width, height, mime = verified
                blob = _store(output_root, data, mimetypes.guess_extension(mime) or ".bin")
                verification_tier = "BYTES_VERIFIED"
            else:
                digest = str(asset["sha256"]).lower()
                width = int(asset["width"])
                height = int(asset["height"])
                mime = str(asset["mime_type"])
                if width <= 0 or height <= 0:
                    _append_hold(result, doc_id, block["block_id"], "INVALID_IMAGE")
                    continue
                blob = f"metadata-only://sha256/{digest}"
                verification_tier = "METADATA_ONLY_REMOTE_BYTES"

            asset_id = canonical_asset_id(digest)
            if asset_id not in seen_assets:
                result["image_assets"].append(
                    {
                        "asset_id": asset_id,
                        "blob_uri": blob,
                        "sha256": digest,
                        "mime_type": mime,
                        "width": width,
                        "height": height,
                        "source_uri": None,
                    }
                )
                seen_assets.add(asset_id)

            parent_id = asset.get("associated_paragraph_id")
            matches = (
                [
                    b
                    for b in result["document_blocks"]
                    if b["metadata"].get("source_paragraph_id") == parent_id
                ]
                if parent_id
                else []
            )
            if parent_id and (len(matches) != 1 or matches[0]["section_key"] != sec_key):
                raise ValueError("INVALID_PARAGRAPH_ASSOCIATION")

            occurrence_id = stable_id("o_", doc_id, block["block_id"], asset_id)
            metadata = {
                "source_image_id": asset["image_id"],
                "source_width": asset.get("width"),
                "source_height": asset.get("height"),
                "source_mime_type": asset.get("mime_type"),
                "source_block_id": block["block_id"],
                "associated_paragraph_id": parent_id,
                "license": asset.get("license"),
                "attribution": asset.get("attribution"),
                "file_page_url": asset.get("file_page_url"),
                "file_version_timestamp": asset.get("file_version_timestamp"),
                "commons_sha1": asset.get("commons_sha1"),
                "license_review_required": bool(asset.get("license_review_required", False)),
                "sha1_mismatch": asset.get("sha1_mismatch"),
                "verification_tier": verification_tier,
                "semantic_status": "NOT_VERIFIED",
                "original_url": asset.get("original_url"),
                "download_url": asset.get("download_url"),
            }
            result["document_images"].append(
                {
                    "occurrence_id": occurrence_id,
                    "doc_id": doc_id,
                    "asset_id": asset_id,
                    "occurrence_no": 1 + sum(x["asset_id"] == asset_id for x in result["document_images"]),
                    "section_key": sec_key,
                    "caption": asset.get("caption"),
                    "anchor_char": matches[0]["char_start"] if matches else None,
                    "source_block_id": block["block_id"],
                    "association_type": block["association_type"],
                    "association_evidence": block["association_evidence"],
                    "metadata": metadata,
                }
            )

    for untyped in doc.get("untyped_image_assets", []):
        blk_id = untyped.get("source_block_id") or untyped.get("image_id") or "untyped_image"
        _append_hold(
            result,
            doc_id,
            str(blk_id),
            "UNTYPED_IMAGE_MISSING_SCHEMA_FIELDS",
            missing_fields=untyped.get("schema_missing_fields", []),
        )

    for supp in doc.get("supplemental_references", []):
        blk_id = supp.get("image_id") or supp.get("asset_id") or "supplemental_ref"
        _append_hold(
            result,
            doc_id,
            str(blk_id),
            "SUPPLEMENTAL_OUTSIDE_ARTICLE_DOM",
        )

    if doc.get("images") and not doc.get("image_assets") and not doc.get("untyped_image_assets"):
        _append_hold(
            result,
            doc_id,
            "doc_level",
            "LEGACY_IMAGES_REQUIRE_VERIFIED_ASSET_MANIFEST",
            image_count=len(doc["images"]),
        )
