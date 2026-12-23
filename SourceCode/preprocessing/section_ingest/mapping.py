"""Map canonical source structure to section-aware relational rows."""

import hashlib
import json
import unicodedata
from pathlib import Path
from .storage import stable_id, _store
from .assets import add_assets
from ._crawler_schema import CanonicalDocument


def _append_document(*, parts, output_root, doc, result, doc_id, url, revision, source_uri) -> None:
    """Lưu toàn văn và thông tin phiên bản nguồn."""
    full_text = "\n\n".join(parts)
    text_uri = _store(output_root, full_text.encode("utf8"), ".txt")
    language = doc["language"]
    result["documents"].append(
        {
            "doc_id": doc_id,
            "source_key": url,
            "source_revision": revision,
            "title": doc["title"],
            "lang": language,
            "source_uri": url,
            "text_uri": text_uri,
            "sha256": hashlib.sha256(full_text.encode("utf8")).hexdigest(),
            "metadata": {
                "canonical_uri": source_uri,
                "source_doc_id": doc["doc_id"],
                "provenance": doc["provenance"],
                "page_id": doc.get("page_id"),
                "revision_timestamp": doc.get("revision_timestamp"),
                "country_assignments": doc["country_assignments"],
                "category_assignments": doc["category_assignments"],
                "review_status": "REVIEW_REQUIRED",
            },
        }
    )

def _append_section(section_keys, section, result, doc_id, source_uri):
    """Ghi thứ tự mục, quan hệ cha và danh sách khối."""
    key = section_keys[section["index"]]
    parent = section.get("parent_section_id")
    if parent is None and section.get("parent_index") is not None:
        parent = section_keys[section["parent_index"]]
    if parent is not None and parent not in section_keys.values():
        raise ValueError("MISSING_PARENT_SECTION")
    result["document_sections"].append(
        {
            "doc_id": doc_id,
            "section_key": key,
            "parent_section_key": parent,
            "title": section["title"],
            "level": section.get("section_level") or section["heading_level"],
            "ordinal": section["index"],
            "metadata": {
                "source_index": section["index"],
                "canonical_uri": source_uri,
            },
        }
    )
    blocks = section.get("blocks") or (
        [
            {
                "block_id": key + "_text",
                "block_type": "paragraph",
                "block_order": 0,
                "paragraph_id": None,
                "text": section["text"],
            }
        ]
        if section["text"].strip()
        else []
    )
    return key, blocks

def _append_section_block(*, block, blocks_by_id, parts, cursor, result, doc_id, key, section):
    """Ghi một khối nội dung và cập nhật vị trí trong văn bản."""
    block_id = block["block_id"]
    if block_id in blocks_by_id:
        raise ValueError("DUPLICATE_BLOCK_ID")
    paragraph = block["block_type"] == "paragraph"
    text = (
        unicodedata.normalize("NFC", block.get("text", ""))
        if paragraph
        else None
    )
    start = end = None
    if paragraph:
        if not text:
            raise ValueError("EMPTY_PARAGRAPH")
        if parts:
            cursor += 2
        start = cursor
        parts.append(text)
        cursor += len(text)
        end = cursor
        result["text_units"].append(
            {
                "unit_id": stable_id("u_", doc_id, block_id),
                "doc_id": doc_id,
                "parent_unit_id": None,
                "kind": "chunk",
                "section_key": key,
                "ordinal": len(result["text_units"]),
                "char_start": start,
                "char_end": end,
                "text": text,
                "source_block_id": block_id,
            }
        )
    row = {
        "doc_id": doc_id,
        "block_id": block_id,
        "section_key": key,
        "ordinal": block["block_order"],
        "block_type": block["block_type"],
        "text": text,
        "char_start": start,
        "char_end": end,
        "metadata": {
            "source_paragraph_id": block.get("paragraph_id"),
            "source_image_id": block.get("image_id"),
            "derivation": "source_blocks"
            if section.get("blocks")
            else "section_text",
        },
    }
    result["document_blocks"].append(row)
    blocks_by_id[block_id] = row
    return cursor

def map_document(
    document: dict,
    asset_root: Path | None,
    output_root: Path,
    *,
    ingest_mode: str = "byte_verified",
    preserve_source_doc_id: bool = True,
) -> dict:
    """Preserve source structure and emit SemEval source rows.

    Offsets are zero-based Unicode code points in the stored NFC text. Image
    associations remain structural observations. Missing bytes enter HOLD.
    """
    doc = CanonicalDocument.model_validate(document).model_dump(mode="json")
    url = doc["canonical_url"]
    revision = str(
        doc.get("revision_id") or doc["provenance"].get("source_revision") or ""
    )
    if not revision or revision == "0":
        revision = doc["provenance"]["source_record_checksum"]
    raw_doc_id = str(doc.get("doc_id") or "").strip()
    if preserve_source_doc_id and raw_doc_id:
        doc_id = raw_doc_id
    else:
        doc_id = stable_id("d_", url, revision)
    source_uri = _store(
        output_root,
        json.dumps(doc, ensure_ascii=False, sort_keys=True).encode("utf8"),
        ".json",
    )
    result = {
        name: []
        for name in [
            "documents",
            "document_sections",
            "document_blocks",
            "image_assets",
            "document_images",
            "text_units",
            "holds",
        ]
    }
    sections = doc["sections"]
    section_keys = {
        s["index"]: s.get("section_id") or f"section_{s['index']}" for s in sections
    }
    if len(section_keys) != len(sections) or len(set(section_keys.values())) != len(sections):
        raise ValueError("DUPLICATE_SECTION_ID")
    parts: list[str] = []
    cursor = 0
    blocks_by_id = {}
    for section in sections:
        key, blocks = _append_section(section_keys, section, result, doc_id, source_uri)
        for block in blocks:
            cursor = _append_section_block(
                block=block,
                blocks_by_id=blocks_by_id,
                parts=parts,
                cursor=cursor,
                result=result,
                doc_id=doc_id,
                key=key,
                section=section,
            )
    _append_document(
        parts=parts,
        output_root=output_root,
        doc=doc,
        result=result,
        doc_id=doc_id,
        url=url,
        revision=revision,
        source_uri=source_uri,
    )
    add_assets(doc, result, section_keys, asset_root, output_root, ingest_mode=ingest_mode)
    return result
