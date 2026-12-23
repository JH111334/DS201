"""Đọc kho văn hóa và khôi phục quan hệ theo đúng thứ tự nguồn."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

try:
    from contracts import (
        KGEntity,
        KGRelation,
        SemEvalDocument,
        SemEvalImageAsset,
        SemEvalTextUnit,
    )
except (ImportError, ValueError):
    from SourceCode.contracts import (
        KGEntity,
        KGRelation,
        SemEvalDocument,
        SemEvalImageAsset,
        SemEvalTextUnit,
    )
from .wiki_ingest_contracts import canonical_asset_id, normalize_vietnamese_text


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _register_document_entities(docs: list[SemEvalDocument], entities_dict: dict[str, KGEntity]) -> None:
    """Khởi tạo thực thể tài liệu trước khi đọc quan hệ."""
    for d in docs:
        e_id = f"e_{d.doc_id}"
        clean_title = normalize_vietnamese_text(d.title)
        aliases = [clean_title]
        if "–" in clean_title or "-" in clean_title:
            aliases.extend([part.strip() for part in re.split(r"[–-]", clean_title) if part.strip()])
        entities_dict[e_id] = KGEntity(
            entity_id=e_id,
            canonical_name=clean_title,
            entity_type="Di tích",
            aliases=tuple(aliases),
            doc_ids=(d.doc_id,),
        )


def _load_corpus_images(root: Path) -> list[SemEvalImageAsset]:
    """Giải quyết đường dẫn ảnh của kho văn hóa."""
    assets: list[SemEvalImageAsset] = []
    img_path = root / "images.jsonl"
    if not img_path.is_file():
        img_path = root / "image_assets.jsonl"
    img_dir = root / "mkg" / "kb_images_640"
    if img_path.is_file():
        for item in _read_jsonl(img_path):
            sha = item.get("source_sha256") or item.get("sha256") or ""
            rel_p = (
                item.get("relative_path")
                or item.get("local_path")
                or item.get("blob_uri")
                or item.get("source_uri")
                or f"sha256://{sha}"
            )
            full_p = img_dir / rel_p if (img_dir / rel_p).is_file() else (root / rel_p if (root / rel_p).is_file() else Path(rel_p))
            assets.append(
                SemEvalImageAsset(
                    asset_id=item.get("asset_id") or (canonical_asset_id(sha) if len(sha) == 64 else f"asset_{sha[:16]}"),
                    sha256=sha,
                    file_path=str(full_p.resolve() if full_p.is_file() else full_p),
                    width=int(item.get("width") or 0),
                    height=int(item.get("height") or 0),
                    mime_type=item.get("mime_type", "image/jpeg"),
                )
            )
    return assets


def _load_corpus_text(root: Path) -> tuple[list[SemEvalDocument], dict[str, SemEvalDocument], list[SemEvalTextUnit]]:
    """Đọc tài liệu và đoạn theo thứ tự nguồn."""
    docs: list[SemEvalDocument] = []
    for item in _read_jsonl(root / "documents.jsonl"):
        docs.append(
            SemEvalDocument(
                doc_id=item.get("document_id") or item["doc_id"],
                source_revision=str(item.get("revision_id") or item.get("source_revision") or ""),
                title=item["title"],
                url=item.get("source_url") or item.get("canonical_url") or item.get("source_uri") or "",
                lang=item.get("language") or item.get("lang") or "vi",
            )
        )
    url_to_doc = {d.url: d for d in docs if d.url}

    units: list[SemEvalTextUnit] = []
    unit_path = root / "knowledge_units.jsonl"
    if not unit_path.is_file():
        unit_path = root / "text_units.jsonl"
    if unit_path.is_file():
        for item in _read_jsonl(unit_path):
            text_content = item.get("text", "")
            units.append(
                SemEvalTextUnit(
                    unit_id=item["unit_id"],
                    block_id=item.get("section_key") or item.get("source_block_id") or item["unit_id"],
                    doc_id=item.get("document_id") or item["doc_id"],
                    text=text_content,
                    token_count=len(text_content.split()),
                )
            )
    return docs, url_to_doc, units


def _append_topic_assignments(
    doc_data: dict[str, Any], entities_dict: dict[str, KGEntity], rel_counter: int, relations_list: list[KGRelation]
) -> int:
    """Nối bằng chứng chủ đề theo thứ tự trong bản xuất cũ."""
    doc_id = doc_data.get("document_id")
    e_doc_id = f"e_{doc_id}"
    for assignment in doc_data.get("assignments", []):
        topic_id = assignment.get("topic_id", "")
        category = assignment.get("category_id", "Văn hóa")
        for ev in assignment.get("topic_evidence", []):
            quote = ev.get("support_quote", "")
            rel_kind = ev.get("relation_kind", "LIÊN_QUAN")
            if quote and topic_id:
                t_entity_id = f"e_topic_{topic_id}"
                if t_entity_id not in entities_dict:
                    entities_dict[t_entity_id] = KGEntity(
                        entity_id=t_entity_id,
                        canonical_name=topic_id.replace("_", " "),
                        entity_type=category,
                        aliases=(topic_id,),
                        doc_ids=(doc_id,) if doc_id else (),
                    )
                rel_counter += 1
                relations_list.append(
                    KGRelation(
                        relation_id=f"rel_{rel_counter:05d}",
                        subject_id=e_doc_id,
                        predicate=rel_kind,
                        object_id=t_entity_id,
                        evidence_quote=quote,
                        doc_id=doc_id,
                    )
                )
    return rel_counter


def _detect_dynasties(
    dynasty_patterns: dict[str, list[str]], lower_text: str, entities: dict[str, KGEntity], unit: SemEvalTextUnit
) -> list[str]:
    """Giữ mẫu khớp đầu tiên của mỗi triều đại."""
    detected_dynasties: list[str] = []
    for d_name, p_list in dynasty_patterns.items():
        for pat in p_list:
            if re.search(r"\b" + pat + r"\b", lower_text):
                e_id = f"e_{d_name.lower().replace(' ', '_')}"
                if e_id not in entities:
                    entities[e_id] = KGEntity(
                        entity_id=e_id,
                        canonical_name=d_name,
                        entity_type="Triều đại",
                        aliases=(pat,),
                        doc_ids=(unit.doc_id,),
                    )
                detected_dynasties.append(d_name)
                break
    return detected_dynasties
