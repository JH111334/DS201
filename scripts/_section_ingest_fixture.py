"""Tạo tài liệu và byte ảnh tổng hợp cho CLI kiểm định và test."""

import hashlib
import io
from pathlib import Path

from PIL import Image


def _make_jpeg_bytes(width: int, height: int, *, orientation: int | None = None) -> bytes:
    im = Image.new("RGB", (width, height), (48, 96, 144))
    buf = io.BytesIO()
    if orientation is not None:
        exif = Image.Exif()
        exif[274] = orientation
        im.save(buf, format="JPEG", exif=exif.tobytes())
    else:
        im.save(buf, format="JPEG")
    return buf.getvalue()


def _make_mpo_bytes(width: int, height: int, *, orientation: int | None = None) -> bytes:
    """Construct minimal real multi-frame MPO bytes decoded by Pillow with format == 'MPO'."""
    primary = Image.new("RGB", (width, height), (48, 96, 144))
    aux = Image.new("RGB", (max(8, width // 2), max(8, height // 2)), (96, 48, 24))
    buf = io.BytesIO()
    save_kwargs: dict[str, object] = {
        "format": "MPO",
        "save_all": True,
        "append_images": [aux],
    }
    if orientation is not None:
        exif = Image.Exif()
        exif[274] = orientation
        save_kwargs["exif"] = exif.tobytes()
    primary.save(buf, **save_kwargs)
    return buf.getvalue()


def _doc_with_asset(
    doc_id: str,
    rel_path: str,
    data: bytes,
    mime_type: str,
    width: int,
    height: int,
    *,
    derived_path: str | None = None,
    derived_sha256: str | None = None,
    derived_kind: str | None = None,
) -> dict:
    doc = canonical("Nội dung di sản văn hóa Việt Nam.")
    doc["doc_id"] = doc_id
    doc["sections"][0]["blocks"].append(
        {
            "block_id": "img_1",
            "block_type": "image",
            "block_order": 1,
            "image_id": "occ_1",
            "association_type": "section_level",
            "association_evidence": "ARTICLE_DOM_BLOCK",
            "associated_section_id": "sec_000",
        }
    )
    sha = hashlib.sha256(data).hexdigest()
    asset_entry = {
        "image_id": "occ_1",
        "sha256": sha,
        "local_path": rel_path,
        "filename": Path(rel_path).name,
        "original_url": "https://upload.wikimedia.org/test_asset.jpg",
        "file_page_url": "https://commons.wikimedia.org/wiki/File:TestAsset.jpg",
        "download_url": "https://upload.wikimedia.org/test_asset.jpg",
        "mime_type": mime_type,
        "width": width,
        "height": height,
        "file_size_bytes": len(data),
        "association_type": "section_level",
        "association_evidence": "ARTICLE_DOM_BLOCK",
        "associated_section_id": "sec_000",
        "rights_status": "LICENSE_VERIFIED",
        "storage_variant": "ORIGINAL",
    }
    if derived_path is not None:
        asset_entry["derived_path"] = derived_path
    if derived_sha256 is not None:
        asset_entry["derived_sha256"] = derived_sha256
    if derived_kind is not None:
        asset_entry["derived_kind"] = derived_kind
    doc["image_assets"] = [asset_entry]
    return doc


def canonical(text: str) -> dict:
    return {
        "doc_id": "wiki_1", "canonical_url": "https://vi.wikipedia.org/wiki/Mau",
        "original_source_url": "https://vi.wikipedia.org/wiki/Mau", "title": "Mẫu",
        "language": "vi", "revision_id": 7, "content_hash_sha256": "a" * 64,
        "provenance": {
            "run_id": "fixture", "source_type": "SYNTHETIC", "source_record_checksum": "b" * 64,
            "created_at": "2026-11-09", "pipeline_version": "0.2.1",
        },
        "sections": [{
            "index": 0, "section_id": "sec_000", "title": "Mẫu", "text": text,
            "blocks": [{
                "block_id": "p1", "block_type": "paragraph", "block_order": 0,
                "paragraph_id": "p1", "text": text,
            }],
        }],
    }
