"""Preserve image occurrences, evaluate hold policies, and verify content-addressed assets."""

from __future__ import annotations

import hashlib
import io
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..wiki_ingest_contracts import verify_image_magic_bytes
from .storage import stable_id, _store

ALLOWED_INGEST_MODES = ("byte_verified", "metadata_only")

CANONICAL_MIME_EXTENSIONS: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/tiff": ".tif",
}
EXIF_ORIENTATION_TAG = 274
EXIF_TRANSPOSED_ORIENTATIONS = frozenset({5, 6, 7, 8})
ASPECT_RATIO_TOLERANCE_PX = 2


@dataclass(frozen=True, slots=True)
class VerifiedLocalImage:
    """Cryptographically verified source image bytes plus normalized RGB derivative receipt."""

    data: bytes
    sha256: str
    mime_type: str
    width: int
    height: int
    source_media: dict[str, Any]
    normalized_derivative: dict[str, Any] | None = None


def canonical_asset_id(digest: str) -> str:
    """Return canonical content-addressed asset identifier."""
    return f"sha256:{digest}"


def _read_exif_orientation(image: Any) -> int | None:
    """Safely extract EXIF orientation tag (0x0112 / 274) if present."""
    try:
        exif = image.getexif()
        if not exif:
            return None
        raw_val = exif.get(EXIF_ORIENTATION_TAG)
        return int(raw_val) if raw_val is not None else None
    except Exception:
        return None


def _verify_derived_rgb_asset(
    asset: dict[str, Any],
    asset_root: Path,
    source_display_size: tuple[int, int],
) -> dict[str, Any] | None:
    """Verify normalized RGB derivative separately without overwriting source identity."""
    raw_path = asset.get("derived_path")
    raw_sha = asset.get("derived_sha256")
    if not raw_path and not raw_sha:
        return None
    if not raw_path or not raw_sha:
        raise ValueError("DERIVED_ASSET_INCOMPLETE_METADATA")

    resolved_root = asset_root.resolve()
    dpath = (asset_root / str(raw_path)).resolve()
    if not dpath.is_relative_to(resolved_root):
        raise ValueError("DERIVED_ASSET_PATH_ESCAPE")
    if not dpath.is_file():
        raise ValueError("DERIVED_ASSET_MISSING")

    dbytes = dpath.read_bytes()
    if len(dbytes) == 0:
        raise ValueError("DERIVED_ASSET_ZERO_BYTE")

    expected_sha = str(raw_sha).strip().lower()
    actual_sha = hashlib.sha256(dbytes).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError("DERIVED_ASSET_HASH_MISMATCH")

    from PIL import Image

    try:
        with Image.open(io.BytesIO(dbytes)) as dim_v:
            dim_v.verify()
        with Image.open(io.BytesIO(dbytes)) as dim:
            dim.seek(0)
            dim.load()
            d_fmt = dim.format
            d_mode = dim.mode
            dw, dh = dim.size
            d_frames = getattr(dim, "n_frames", 1)
            d_orient = _read_exif_orientation(dim)
            d_mime = Image.MIME.get(d_fmt) if d_fmt else None
    except Exception as exc:
        raise ValueError(f"DERIVED_ASSET_INVALID_IMAGE: {exc}") from exc

    sw, sh = source_display_size
    if (
        d_fmt != "JPEG"
        or d_mime != "image/jpeg"
        or d_frames != 1
        or d_orient not in (None, 0, 1)
    ):
        raise ValueError("DERIVED_ASSET_METADATA_MISMATCH")
    if asset.get("derived_kind") == "RGB_DERIVATIVE" and d_mode != "RGB":
        raise ValueError("DERIVED_ASSET_METADATA_MISMATCH")
    if dw <= 0 or dh <= 0 or dw > sw or dh > sh:
        raise ValueError("DERIVED_ASSET_METADATA_MISMATCH")
    if abs(dw * sh - dh * sw) > ASPECT_RATIO_TOLERANCE_PX * max(sw, sh):
        raise ValueError("DERIVED_ASSET_METADATA_MISMATCH")

    return {
        "present": True,
        "verified": True,
        "derived_kind": asset.get("derived_kind"),
        "derived_path": str(raw_path),
        "derived_sha256": expected_sha,
        "mime_type": d_mime,
        "pil_format": d_fmt,
        "mode": d_mode,
        "width": int(dw),
        "height": int(dh),
        "exif_orientation": d_orient,
    }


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


def _resolve_dimensions(exif_orient, raw_h, raw_w, asset):
    """Chấp nhận kích thước hiển thị hoặc kích thước gốc khi EXIF xoay ảnh."""
    exif_transposed = exif_orient in EXIF_TRANSPOSED_ORIENTATIONS
    display_w, display_h = (raw_h, raw_w) if exif_transposed else (raw_w, raw_h)
    meta_w, meta_h = int(asset["width"]), int(asset["height"])
    if (meta_w, meta_h) == (display_w, display_h):
        dim_basis = "EXIF_TRANSPOSED_DISPLAY" if exif_transposed else "EXACT"
    elif exif_transposed and (meta_w, meta_h) == (raw_w, raw_h):
        dim_basis = "RAW_PIXEL_BEFORE_EXIF_TRANSPOSE"
    else:
        raise ValueError("ASSET_METADATA_MISMATCH")
    return exif_transposed, display_w, display_h, dim_basis

def _verify_image_frames(Image, data, pil_format, n_frames):
    """Kiểm tra tính toàn vẹn và giải mã khung ảnh đầu tiên."""
    auxiliary_frame_warning = None
    try:
        with Image.open(io.BytesIO(data)) as image_verify:
            image_verify.verify()
    except Exception as exc:
        if pil_format == "MPO" or n_frames > 1:
            auxiliary_frame_warning = f"{type(exc).__name__}: {exc}"
        else:
            raise ValueError(f"INVALID_IMAGE_BYTES: {exc}") from exc

    try:
        with Image.open(io.BytesIO(data)) as image_decode:
            image_decode.seek(0)
            image_decode.load()
    except Exception as exc:
        raise ValueError(f"INVALID_IMAGE_BYTES: {exc}") from exc
    return auxiliary_frame_warning

def _verify_payload_digest(data, asset):
    """Xác minh nội dung và chữ ký định dạng ảnh."""
    if len(data) == 0:
        raise ValueError("ZERO_BYTE_IMAGE_ON_DISK")
    digest = hashlib.sha256(data).hexdigest()
    if digest != str(asset["sha256"]).lower():
        raise ValueError("ASSET_HASH_MISMATCH")

    if verify_image_magic_bytes(data[:512]) is None:
        raise ValueError("INVALID_IMAGE_MAGIC_BYTES")
    return digest

def _verify_local_image_bytes(
    asset: dict[str, Any], asset_root: Path
) -> VerifiedLocalImage | None:
    """Read and cryptographically verify local image bytes, MPO/EXIF conventions, and RGB derivative."""
    resolved_root = asset_root.resolve()
    path = (asset_root / asset["local_path"]).resolve()
    if not path.is_relative_to(resolved_root):
        raise ValueError("ASSET_PATH_ESCAPE")
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    digest = _verify_payload_digest(data, asset)

    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as probe:
            pil_format = probe.format
            n_frames = getattr(probe, "n_frames", 1)
            raw_w, raw_h = probe.size
            exif_orient = _read_exif_orientation(probe)
            pil_mode = probe.mode
    except Exception as exc:
        raise ValueError(f"INVALID_IMAGE_BYTES: {exc}") from exc

    auxiliary_frame_warning = _verify_image_frames(Image, data, pil_format, n_frames)

    raw_pil_mime = Image.MIME.get(pil_format) if pil_format else None
    declared_mime = str(asset["mime_type"])
    if pil_format == "MPO":
        if not data.startswith(b"\xff\xd8\xff") or declared_mime != "image/jpeg":
            raise ValueError("ASSET_METADATA_MISMATCH")
        canonical_mime = "image/jpeg"
        mpo_normalized = True
    else:
        if not raw_pil_mime or raw_pil_mime != declared_mime:
            raise ValueError("ASSET_METADATA_MISMATCH")
        canonical_mime = raw_pil_mime
        mpo_normalized = False

    exif_transposed, display_w, display_h, dim_basis = _resolve_dimensions(
        exif_orient,
        raw_h,
        raw_w,
        asset,
    )

    derived_info = _verify_derived_rgb_asset(asset, asset_root, (display_w, display_h))
    source_media = {
        "verified": True,
        "local_path": asset.get("local_path"),
        "sha256": digest,
        "storage_variant": asset.get("storage_variant"),
        "pil_format": pil_format,
        "pil_mime": raw_pil_mime,
        "canonical_mime": canonical_mime,
        "mpo_normalized": mpo_normalized,
        "n_frames": int(n_frames),
        "mode": pil_mode,
        "raw_width": int(raw_w),
        "raw_height": int(raw_h),
        "display_width": int(display_w),
        "display_height": int(display_h),
        "exif_orientation": exif_orient,
        "exif_transposed": exif_transposed,
        "dimension_match_basis": dim_basis,
        "auxiliary_frame_warning": auxiliary_frame_warning,
    }
    return VerifiedLocalImage(
        data=data,
        sha256=digest,
        mime_type=canonical_mime,
        width=int(display_w),
        height=int(display_h),
        source_media=source_media,
        normalized_derivative=derived_info,
    )


def _append_hold(result: dict[str, Any], doc_id: str, block_id: str, reason: str, **extra: Any) -> None:
    entry: dict[str, Any] = {"doc_id": doc_id, "block_id": block_id, "reason": reason}
    entry.update(extra)
    result["holds"].append(entry)


def _append_unlinked_assets(doc, result, doc_id) -> None:
    """Ghi nhận ảnh thiếu liên kết và nguồn tham khảo ngoài."""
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

def _append_occurrence(
    *,
    asset,
    result,
    sec_key,
    doc_id,
    block,
    asset_id,
    verification_tier,
    source_media,
    normalized_derivative,
) -> None:
    """Liên kết lần xuất hiện với đúng đoạn văn và nguồn ảnh."""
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
        "source_media": source_media,
        "normalized_derivative": normalized_derivative,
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

def _resolve_asset(*, ingest_mode, asset_root, asset, result, doc_id, block, output_root, seen_assets):
    """Tạo bản ghi tài sản một lần cho mỗi mã băm."""
    if ingest_mode == "byte_verified":
        assert asset_root is not None
        verified = _verify_local_image_bytes(asset, asset_root)
        if verified is None:
            _append_hold(result, doc_id, block["block_id"], "IMAGE_BYTES_UNAVAILABLE")
            return None
        data = verified.data
        digest = verified.sha256
        mime = verified.mime_type
        width = verified.width
        height = verified.height
        source_media = verified.source_media
        normalized_derivative = verified.normalized_derivative
        ext = CANONICAL_MIME_EXTENSIONS.get(mime) or mimetypes.guess_extension(mime) or ".bin"
        blob = _store(output_root, data, ext)
        verification_tier = "BYTES_VERIFIED"
    else:
        digest = str(asset["sha256"]).lower()
        width = int(asset["width"])
        height = int(asset["height"])
        mime = str(asset["mime_type"])
        if width <= 0 or height <= 0:
            _append_hold(result, doc_id, block["block_id"], "INVALID_IMAGE")
            return None
        source_media = {
            "verified": False,
            "local_path": asset.get("local_path"),
            "sha256": digest,
            "storage_variant": asset.get("storage_variant"),
            "canonical_mime": mime,
            "mpo_normalized": False,
            "display_width": width,
            "display_height": height,
            "exif_transposed": False,
        }
        if asset.get("derived_path") or asset.get("derived_sha256"):
            normalized_derivative = {
                "present": True,
                "verified": False,
                "derived_kind": asset.get("derived_kind"),
                "derived_path": asset.get("derived_path"),
                "derived_sha256": asset.get("derived_sha256"),
            }
        else:
            normalized_derivative = None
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
    return asset_id, verification_tier, source_media, normalized_derivative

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

            resolved = _resolve_asset(
                ingest_mode=ingest_mode,
                asset_root=asset_root,
                asset=asset,
                result=result,
                doc_id=doc_id,
                block=block,
                output_root=output_root,
                seen_assets=seen_assets,
            )
            if resolved is None:
                continue
            asset_id, verification_tier, source_media, normalized_derivative = resolved

            _append_occurrence(
                asset=asset,
                result=result,
                sec_key=sec_key,
                doc_id=doc_id,
                block=block,
                asset_id=asset_id,
                verification_tier=verification_tier,
                source_media=source_media,
                normalized_derivative=normalized_derivative,
            )

    _append_unlinked_assets(doc, result, doc_id)
