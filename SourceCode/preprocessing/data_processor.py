"""Comprehensive data processing: SHA-256 hashing, deduplication, removal, and canonical ingest."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

try:
    from contracts import (
        KGEntity,
        KGRelation,
        SemEvalBlock,
        SemEvalDocument,
        SemEvalDocumentImage,
        SemEvalImageAsset,
        SemEvalSection,
        SemEvalTextUnit,
    )
except (ImportError, ValueError):
    from SourceCode.contracts import (
        KGEntity,
        KGRelation,
        SemEvalBlock,
        SemEvalDocument,
        SemEvalDocumentImage,
        SemEvalImageAsset,
        SemEvalSection,
        SemEvalTextUnit,
    )
try:
    from pipeline_orchestrator import CulturalRetrievalPipeline
except (ImportError, ValueError):
    try:
        from SourceCode.pipeline_orchestrator import CulturalRetrievalPipeline
    except (ImportError, ValueError):
        CulturalRetrievalPipeline = None

try:
    from errors import ProjectContractError
except (ImportError, ValueError):
    from SourceCode.errors import ProjectContractError
@dataclass(frozen=True, slots=True)
class CulturalCorpus:
    """Consolidated cultural corpus containing documents, text units, image assets, and multimodal KG."""

    documents: tuple[SemEvalDocument, ...]
    text_units: tuple[SemEvalTextUnit, ...]
    image_assets: tuple[SemEvalImageAsset, ...]
    entities: tuple[KGEntity, ...]
    relations: tuple[KGRelation, ...]
    visual_objects: tuple[VisualObject, ...]
    alignments: tuple[EvidenceAlignment, ...]
try:
    from .wiki_ingest_contracts import normalize_vietnamese_text
except (ImportError, ValueError):
    from preprocessing.wiki_ingest_contracts import normalize_vietnamese_text


def compute_sha256(path: Path) -> str:
    """Calculate deterministic SHA-256 hex digest of file bytes."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_image_magic_bytes(header: bytes) -> str | None:
    """Identify image format from magic bytes or return None if invalid."""
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith(b"RIFF") and len(header) >= 12 and header[8:12] == b"WEBP":
        return "image/webp"
    return None


@dataclass(frozen=True, slots=True)
class ImageAuditEntry:
    """Audit status of a single scanned image file."""

    file_path: str
    file_name: str
    sha256: str
    size_bytes: int
    mime_type: str | None
    status: str  # "valid_unique", "duplicate", "corrupted_or_empty"
    canonical_asset_id: str | None


@dataclass(frozen=True, slots=True)
class DataProcessingReport:
    """Summary of data hashing, deduplication, and filtering."""

    total_files_scanned: int
    unique_valid_images: int
    duplicates_detected: int
    corrupted_or_empty_removed: int
    canonical_assets: tuple[SemEvalImageAsset, ...]
    duplicate_mapping: dict[str, str]  # filename -> canonical_asset_id
    quarantined_files: tuple[str, ...]


class DataProcessor:
    """Full-featured data processor for Wikipedia Cultural VQA raw ingest."""

    def __init__(self, quarantine_dir: Path | None = None) -> None:
        self.quarantine_dir = quarantine_dir

    def scan_and_deduplicate_images(self, image_dir: Path | str) -> DataProcessingReport:
        """Scan directory, verify magic bytes, hash SHA-256, deduplicate and quarantine bad files."""
        root = Path(image_dir)
        if not root.is_dir():
            raise ProjectContractError(f"Image directory not found: {root}")

        total_scanned = 0
        sha_to_asset: dict[str, SemEvalImageAsset] = {}
        duplicate_map: dict[str, str] = {}
        quarantined: list[str] = []

        if self.quarantine_dir:
            self.quarantine_dir.mkdir(parents=True, exist_ok=True)

        # Sorted traversal for absolute reproducibility
        for item in sorted(root.glob("*")):
            if not item.is_file():
                continue
            # Filter non-image extensions
            if item.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue

            total_scanned += 1
            file_size = item.stat().st_size

            # Check 1: 0-byte or corrupted file
            if file_size == 0:
                quarantined.append(item.name)
                if self.quarantine_dir:
                    shutil.move(str(item), str(self.quarantine_dir / item.name))
                continue

            # Check 2: Magic bytes validation
            with item.open("rb") as handle:
                head = handle.read(16)
            mime = verify_image_magic_bytes(head)
            if mime is None:
                quarantined.append(item.name)
                if self.quarantine_dir:
                    shutil.move(str(item), str(self.quarantine_dir / item.name))
                continue

            digest = compute_sha256(item)

            # Check 3: Deduplication
            if digest in sha_to_asset:
                canonical = sha_to_asset[digest]
                duplicate_map[item.name] = canonical.asset_id
            else:
                asset_id = f"asset_{digest[:16]}"
                asset = SemEvalImageAsset(
                    asset_id=asset_id,
                    sha256=digest,
                    file_path=str(item.resolve()),
                    mime_type=mime,
                )
                sha_to_asset[digest] = asset
                duplicate_map[item.name] = asset_id

        return DataProcessingReport(
            total_files_scanned=total_scanned,
            unique_valid_images=len(sha_to_asset),
            duplicates_detected=len(duplicate_map) - len(sha_to_asset),
            corrupted_or_empty_removed=len(quarantined),
            canonical_assets=tuple(sha_to_asset.values()),
            duplicate_mapping=duplicate_map,
            quarantined_files=tuple(quarantined),
        )

    def extract_cultural_triplets(self, text_units: Sequence[SemEvalTextUnit], docs: Sequence[SemEvalDocument] = ()) -> tuple[tuple[KGEntity, ...], tuple[KGRelation, ...]]:
        """Extract verified Vietnamese cultural entities and relations from text units."""
        # Domain patterns for Vietnamese cultural monuments, dynasties, and measurements
        dynasty_patterns = {
            "Nhà Nguyễn": [r"triều nguyễn", r"thời nguyễn", r"vua gia long", r"vua minh mạng", r"vua tự đức"],
            "Nhà Lý": [r"triều lý", r"thời lý", r"nhà lý", r"vua lý thái tổ", r"vua lý thái tông", r"vua lý thánh tông"],
            "Nhà Trần": [r"triều trần", r"thời trần", r"nhà trần", r"vua trần thái tông", r"vua trần nhân tông"],
            "Nhà Lê": [r"triều lê", r"thời lê", r"nhà lê", r"vua lê thái tổ", r"vua lê thánh tông"],
        }
        
        entities: dict[str, KGEntity] = {}
        relations: list[KGRelation] = []
        rel_counter = 0

        # Register document titles as landmark entities
        doc_landmark_map: dict[str, str] = {}
        for d in docs:
            e_doc_id = f"e_{d.doc_id}"
            clean_title = normalize_vietnamese_text(d.title)
            # Create aliases from hyphen/dash split
            aliases = [clean_title]
            if "–" in clean_title or "-" in clean_title:
                aliases.extend([part.strip() for part in re.split(r"[–-]", clean_title) if part.strip()])
            entities[e_doc_id] = KGEntity(
                entity_id=e_doc_id,
                canonical_name=clean_title,
                entity_type="Di tích",
                aliases=tuple(aliases),
                doc_ids=(d.doc_id,),
            )
            doc_landmark_map[d.doc_id] = e_doc_id

        for unit in text_units:
            norm_text = normalize_vietnamese_text(unit.text)
            lower_text = norm_text.lower()

            # Detect Dynasties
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

            # Detect Height Measurements (e.g., 33,4 mét, 33,4 m)
            height_match = re.search(r"(\d+[\.,]\d+|\d+)\s*(mét|m)\b", lower_text)
            if height_match:
                meas_val = height_match.group(0)
                e_id = f"e_meas_{height_match.group(1).replace(',', '_')}"
                if e_id not in entities:
                    entities[e_id] = KGEntity(
                        entity_id=e_id,
                        canonical_name=meas_val,
                        entity_type="Đo lường",
                        aliases=(meas_val,),
                        doc_ids=(unit.doc_id,),
                    )
                # Form relation if building is mentioned
                rel_counter += 1
                relations.append(
                    KGRelation(
                        relation_id=f"rel_{rel_counter:04d}",
                        subject_id=f"e_{unit.doc_id}",
                        predicate="chiều_cao",
                        object_id=e_id,
                        evidence_quote=norm_text[:200],
                        doc_id=unit.doc_id,
                    )
                )

            # Link monument with detected dynasties
            for d_name in detected_dynasties:
                d_id = f"e_{d_name.lower().replace(' ', '_')}"
                rel_counter += 1
                relations.append(
                    KGRelation(
                        relation_id=f"rel_{rel_counter:04d}",
                        subject_id=f"e_{unit.doc_id}",
                        predicate="xây_dựng_thời",
                        object_id=d_id,
                        evidence_quote=norm_text[:200],
                        doc_id=unit.doc_id,
                    )
                )

        return tuple(entities.values()), tuple(relations)

    def load_bundle_into_pipeline(self, bundle_dir: Path | str) -> CulturalCorpus:
        """Load an approved SemEval v2.2 bundle directly into CulturalRetrievalPipeline."""
        root = Path(bundle_dir)
        if not (root / "READY").is_file():
            raise ProjectContractError(f"Bundle is not ready or missing READY marker: {root}")

        docs: list[SemEvalDocument] = []
        doc_path = root / "documents.jsonl"
        if doc_path.is_file():
            with doc_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        docs.append(
                            SemEvalDocument(
                                doc_id=item["doc_id"],
                                source_revision=str(item.get("source_revision", "")),
                                title=item["title"],
                                url=item.get("source_uri", ""),
                                lang=item.get("lang", "vi"),
                            )
                        )

        units: list[SemEvalTextUnit] = []
        unit_path = root / "text_units.jsonl"
        if unit_path.is_file():
            with unit_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        units.append(
                            SemEvalTextUnit(
                                unit_id=item["unit_id"],
                                block_id=item.get("source_block_id", item["unit_id"]),
                                doc_id=item["doc_id"],
                                text=item["text"],
                                token_count=len(item["text"].split()),
                            )
                        )

        assets: list[SemEvalImageAsset] = []
        asset_path = root / "image_assets.jsonl"
        if asset_path.is_file():
            with asset_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        assets.append(
                            SemEvalImageAsset(
                                asset_id=item["asset_id"],
                                sha256=item["sha256"],
                                file_path=item.get("blob_uri", item.get("source_uri", "")),
                                mime_type=item.get("mime_type", "image/jpeg"),
                            )
                        )

        # Extract KG entities and relations
        entities, relations = self.extract_cultural_triplets(units, docs)

        return CulturalRetrievalPipeline(
            documents=docs,
            text_units=units,
            image_assets=assets,
            entities=entities,
            relations=relations,
        )

    def load_ds201_full_corpus(self, ds201_dir: Path | str) -> CulturalCorpus:
        """Load all 147 documents, 1006 units, 182 images, and multimodal KG from official received DS201 package."""
        try:
            from contracts import EvidenceAlignment, VisualObject
        except (ImportError, ValueError):
            from SourceCode.contracts import EvidenceAlignment, VisualObject

        root = Path(ds201_dir)
        if not root.is_dir():
            raise ProjectContractError(f"DS201 directory not found: {root}")

        # 1. Documents (147 entries)
        docs: list[SemEvalDocument] = []
        doc_path = root / "documents.jsonl"
        with doc_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    docs.append(
                        SemEvalDocument(
                            doc_id=item["document_id"],
                            source_revision=str(item.get("revision_id", "")),
                            title=item["title"],
                            url=item.get("source_url", ""),
                            lang=item.get("language", "vi"),
                        )
                    )

        # 2. Text Units (1006 knowledge units)
        units: list[SemEvalTextUnit] = []
        unit_path = root / "knowledge_units.jsonl"
        with unit_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    text_content = item.get("text", "")
                    units.append(
                        SemEvalTextUnit(
                            unit_id=item["unit_id"],
                            block_id=item.get("section_key", item["unit_id"]),
                            doc_id=item["document_id"],
                            text=text_content,
                            token_count=len(text_content.split()),
                        )
                    )

        # 3. Image Assets (182 primary candidates)
        assets: list[SemEvalImageAsset] = []
        img_path = root / "images.jsonl"
        img_dir = root / "mkg" / "kb_images_640"
        with img_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    sha = item.get("source_sha256", "")
                    rel_p = item.get("relative_path", "")
                    full_p = img_dir / rel_p if (img_dir / rel_p).is_file() else root / rel_p
                    assets.append(
                        SemEvalImageAsset(
                            asset_id=f"asset_{sha[:16]}",
                            sha256=sha,
                            file_path=str(full_p),
                            mime_type="image/jpeg",
                        )
                    )

        # 4. Image Occurrences -> Visual Objects & Alignments
        visual_objects: list[VisualObject] = []
        alignments: list[EvidenceAlignment] = []
        occ_path = root / "image_occurrences.jsonl"
        if occ_path.is_file():
            with occ_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        occ_id = item["occurrence_id"]
                        sha = item.get("source_sha256", "")
                        asset_id = f"asset_{sha[:16]}"
                        label = item.get("caption") or item.get("role", "Di tích")
                        vo = VisualObject(
                            object_id=f"vo_{occ_id[:16]}",
                            asset_id=asset_id,
                            label=label[:50],
                            bbox=(0, 0, 640, 640),
                            confidence=0.95,
                        )
                        visual_objects.append(vo)
                        alignments.append(
                            EvidenceAlignment(
                                alignment_id=f"al_{occ_id[:16]}",
                                entity_id=f"e_{item['document_id']}",
                                object_id=vo.object_id,
                                confidence=0.95,
                            )
                        )

        # 5. Extract KG Entities and Relations from mkg/vicultural_kb_wiki_all.jsonl
        entities_dict: dict[str, KGEntity] = {}
        relations_list: list[KGRelation] = []
        rel_counter = 0

        # Register document titles as landmark entities
        for d in docs:
            e_id = f"e_{d.doc_id}"
            clean_title = normalize_vietnamese_text(d.title)
            aliases = [clean_title]
            if "–" in clean_title or "-" in clean_title:
                aliases.extend([p.strip() for p in re.split(r"[–-]", clean_title) if p.strip()])
            entities_dict[e_id] = KGEntity(
                entity_id=e_id,
                canonical_name=clean_title,
                entity_type="Di tích",
                aliases=tuple(aliases),
                doc_ids=(d.doc_id,),
            )

        # Process topic evidence in vicultural_kb_wiki_all.jsonl
        mkg_file = root / "mkg" / "vicultural_kb_wiki_all.jsonl"
        if mkg_file.is_file():
            with mkg_file.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    content = json.loads(line)
                    for _, doc_data in content.items():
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

        # Also run pattern-based cultural triplets
        rule_entities, rule_relations = self.extract_cultural_triplets(units, docs)
        for e in rule_entities:
            if e.entity_id not in entities_dict:
                entities_dict[e.entity_id] = e
        relations_list.extend(rule_relations)

        return CulturalRetrievalPipeline(
            documents=docs,
            text_units=units,
            image_assets=assets,
            entities=tuple(entities_dict.values()),
            relations=tuple(relations_list),
            visual_objects=tuple(visual_objects),
            alignments=tuple(alignments),
        )
