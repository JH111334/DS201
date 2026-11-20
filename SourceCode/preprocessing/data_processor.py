"""Comprehensive data processing: SHA-256 hashing, deduplication, hold audit, and canonical ingest."""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

try:
    from contracts import (
        EvidenceAlignment,
        KGEntity,
        KGRelation,
        SemEvalDocument,
        SemEvalImageAsset,
        SemEvalTextUnit,
        VisualObject,
    )
except (ImportError, ValueError):
    from SourceCode.contracts import (
        EvidenceAlignment,
        KGEntity,
        KGRelation,
        SemEvalDocument,
        SemEvalImageAsset,
        SemEvalTextUnit,
        VisualObject,
    )
try:
    from errors import ProjectContractError
except (ImportError, ValueError):
    from SourceCode.errors import ProjectContractError
try:
    from pipeline_orchestrator import CulturalRetrievalPipeline
except (ImportError, ValueError):
    from SourceCode.pipeline_orchestrator import CulturalRetrievalPipeline
from .section_ingest.__main__ import export_bundle
from .section_ingest.assets import evaluate_image_hold_reason
from .section_ingest.load import verify_bundle
from .wiki_ingest_contracts import (
    IMAGE_EXTENSIONS,
    MetadataPackageAuditReport,
    canonical_asset_id,
    compute_file_sha256,
    normalize_vietnamese_text,
    verify_image_magic_bytes,
)


def compute_sha256(path: Path) -> str:
    """Calculate deterministic SHA-256 hex digest of file bytes."""
    return compute_file_sha256(path)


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
    duplicate_mapping: dict[str, str]
    quarantined_files: tuple[str, ...]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _classify_manifest_image_hold(row: dict[str, Any]) -> str | None:
    """Classify hold reasons for metadata rows where local bytes may be absent."""
    if row.get("placement_status") == "SUPPLEMENTAL_REFERENCE_OUTSIDE_TARGET_ARTICLE_DOM":
        return "SUPPLEMENTAL_OUTSIDE_ARTICLE_DOM"
    return evaluate_image_hold_reason(row)


class DataProcessor:
    """Full-featured data processor for Wikipedia Cultural VQA raw ingest and metadata audits."""

    def __init__(self, quarantine_dir: Path | None = None) -> None:
        self.quarantine_dir = quarantine_dir

    def _quarantine_file(self, item: Path, rel_key: str) -> None:
        if not self.quarantine_dir:
            return
        dest = self.quarantine_dir / rel_key
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(item), str(dest))

    def scan_and_deduplicate_images(
        self,
        image_dir: Path | str,
        *,
        recursive: bool = False,
        quarantine_svg: bool = True,
    ) -> DataProcessingReport:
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

        iterator = sorted(root.rglob("*") if recursive else root.glob("*"))
        for item in iterator:
            if not item.is_file() or item.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            total_scanned += 1
            rel_key = item.relative_to(root).as_posix() if recursive else item.name
            if item.stat().st_size == 0:
                quarantined.append(rel_key)
                self._quarantine_file(item, rel_key)
                continue

            with item.open("rb") as handle:
                head = handle.read(512)
            mime = verify_image_magic_bytes(head)
            if mime is None or (quarantine_svg and mime == "image/svg+xml"):
                quarantined.append(rel_key)
                self._quarantine_file(item, rel_key)
                continue

            digest = compute_sha256(item)
            if digest in sha_to_asset:
                duplicate_map[rel_key] = sha_to_asset[digest].asset_id
            else:
                asset_id = canonical_asset_id(digest)
                asset = SemEvalImageAsset(
                    asset_id=asset_id,
                    sha256=digest,
                    file_path=str(item.resolve()),
                    mime_type=mime,
                )
                sha_to_asset[digest] = asset
                duplicate_map[rel_key] = asset_id

        return DataProcessingReport(
            total_files_scanned=total_scanned,
            unique_valid_images=len(sha_to_asset),
            duplicates_detected=len(duplicate_map) - len(sha_to_asset),
            corrupted_or_empty_removed=len(quarantined),
            canonical_assets=tuple(sha_to_asset.values()),
            duplicate_mapping=duplicate_map,
            quarantined_files=tuple(quarantined),
        )

    def verify_package_sha256sums(self, package_dir: Path | str) -> tuple[int, tuple[str, ...]]:
        """Verify all files listed in SHA256SUMS.txt inside a metadata package."""
        root = Path(package_dir).resolve()
        sums_path = root / "SHA256SUMS.txt"
        if not sums_path.is_file():
            return 0, ()

        verified = 0
        mismatches: list[str] = []
        for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                mismatches.append(f"MALFORMED_LINE: {line}")
                continue
            expected_sha, rel_name = parts[0].lower(), parts[1].strip()
            target = (root / rel_name).resolve()
            if not target.is_relative_to(root) or not target.is_file():
                mismatches.append(f"MISSING_FILE: {rel_name}")
                continue
            actual_sha = compute_sha256(target)
            if actual_sha != expected_sha:
                mismatches.append(f"HASH_MISMATCH: {rel_name}")
            else:
                verified += 1
        return verified, tuple(mismatches)

    def audit_document_manifests(
        self, manifest_path: Path | str, sources_path: Path | str | None = None
    ) -> dict[str, Any]:
        """Audit document manifests for missing doc_ids, conflicting revisions, and multi-revision pages."""
        rows = _read_jsonl(Path(manifest_path))
        doc_records: dict[str, tuple[Any, Any]] = {}
        page_to_docs: dict[str, set[str]] = {}
        conflicting_revisions: list[str] = []
        missing_doc_id = 0
        quality_counts: Counter[str] = Counter()
        matching_counts: Counter[str] = Counter()

        for idx, row in enumerate(rows):
            doc_id = str(row.get("doc_id") or "").strip()
            if not doc_id:
                missing_doc_id += 1
                continue
            rev_id = row.get("revision_id")
            bytes_sha = row.get("source_record_bytes_sha256")
            sig = (rev_id, bytes_sha)
            if doc_id in doc_records and doc_records[doc_id] != sig:
                conflicting_revisions.append(
                    f"CONFLICTING_REVISION_FOR_DOC_ID: {doc_id} ({doc_records[doc_id]} vs {sig} at row {idx})"
                )
            doc_records[doc_id] = sig

            page_key = str(row.get("page_key") or row.get("page_id") or "")
            if page_key:
                page_to_docs.setdefault(page_key, set()).add(doc_id)

            quality_counts[str(row.get("quality_status") or "UNKNOWN")] += 1
            matching_counts[str(row.get("matching_status") or "NULL")] += 1

        if sources_path is not None and Path(sources_path).is_file():
            source_rows = _read_jsonl(Path(sources_path))
            source_doc_ids = {str(r.get("doc_id") or "").strip() for r in source_rows if r.get("doc_id")}
            missing_in_sources = set(doc_records) - source_doc_ids
            if missing_in_sources:
                conflicting_revisions.append(
                    f"MISSING_IN_SOURCES_MANIFEST: {len(missing_in_sources)} doc_ids"
                )

        multi_rev_pages = tuple(sorted(pk for pk, docs in page_to_docs.items() if len(docs) > 1))
        return {
            "total_documents": len(rows),
            "distinct_doc_ids": len(doc_records),
            "valid_doc_ids": set(doc_records),
            "unique_pages": len(page_to_docs),
            "valid_multi_revision_pages": multi_rev_pages,
            "conflicting_revisions": tuple(conflicting_revisions),
            "missing_doc_id_rows": missing_doc_id,
            "quality_status_counts": dict(quality_counts),
            "matching_status_counts": dict(matching_counts),
        }

    def audit_image_manifests(
        self,
        images_path: Path | str,
        *,
        assets_path: Path | str | None = None,
        doc_images_path: Path | str | None = None,
        holds_path: Path | str | None = None,
        mkg_map_path: Path | str | None = None,
        valid_doc_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Audit image occurrences, SHA-256 assets, document-image links, holds, and mKG image maps."""
        img_rows = _read_jsonl(Path(images_path))
        hold_reasons: Counter[str] = Counter()
        orphan_links: list[str] = []

        for row in img_rows:
            reason = _classify_manifest_image_hold(row)
            if reason is not None:
                hold_reasons[reason] += 1

        unique_assets: set[str] = set()
        if assets_path is not None and Path(assets_path).is_file():
            for row in _read_jsonl(Path(assets_path)):
                aid = str(row.get("asset_id") or "")
                sha = str(row.get("sha256") or "")
                if sha:
                    expected_aid = canonical_asset_id(sha)
                    if aid and aid != expected_aid:
                        orphan_links.append(f"ASSET_ID_HASH_MISMATCH: {aid} vs {expected_aid}")
                    unique_assets.add(aid or expected_aid)
        else:
            for row in img_rows:
                if row.get("sha256"):
                    unique_assets.add(canonical_asset_id(str(row["sha256"])))

        asset_to_docs: dict[str, set[str]] = {}
        doc_img_count = 0
        if doc_images_path is not None and Path(doc_images_path).is_file():
            doc_img_rows = _read_jsonl(Path(doc_images_path))
            doc_img_count = len(doc_img_rows)
            for row in doc_img_rows:
                pid = str(row.get("parent_doc_id") or row.get("doc_id") or "")
                aid = str(row.get("asset_id") or "")
                if valid_doc_ids is not None and pid not in valid_doc_ids:
                    orphan_links.append(f"ORPHAN_DOC_FK: {pid}")
                if unique_assets and aid not in unique_assets:
                    orphan_links.append(f"ORPHAN_ASSET_FK: {aid}")
                if aid and pid:
                    asset_to_docs.setdefault(aid, set()).add(pid)

        source_hold_rows = 0
        if holds_path is not None and Path(holds_path).is_file():
            source_hold_rows = len(_read_jsonl(Path(holds_path)))

        mapped_mkg_urls = 0
        total_mkg_urls = 0
        if mkg_map_path is not None and Path(mkg_map_path).is_file():
            mkg_map = json.loads(Path(mkg_map_path).read_text(encoding="utf-8"))
            total_mkg_urls = len(mkg_map)
            mapped_mkg_urls = sum(1 for val in mkg_map.values() if isinstance(val, str) and val.strip())

        shared_assets_count = sum(1 for docs in asset_to_docs.values() if len(docs) >= 2)
        return {
            "image_manifest_rows": len(img_rows),
            "unique_assets": len(unique_assets),
            "document_image_links": doc_img_count,
            "shared_assets_count": shared_assets_count,
            "source_hold_rows": source_hold_rows,
            "hold_reasons_breakdown": dict(hold_reasons),
            "orphan_fk_links": tuple(orphan_links[:50]),
            "mapped_mkg_urls": mapped_mkg_urls,
            "total_mkg_urls": total_mkg_urls,
        }

    def audit_and_ingest_metadata_package(
        self,
        package_dir: Path | str,
        *,
        bundle_out_dir: Path | str | None = None,
        asset_root: Path | str | None = None,
        verify_sha256sums: bool = True,
    ) -> MetadataPackageAuditReport:
        """Audit a remote crawl metadata package and run canonical section ingest in explicit mode."""
        root = Path(package_dir)
        if not root.is_dir():
            raise ProjectContractError(f"Metadata package directory not found: {root}")

        sha_verified = 0
        sha_mismatches: tuple[str, ...] = ()
        if verify_sha256sums:
            sha_verified, sha_mismatches = self.verify_package_sha256sums(root)

        doc_manifest = root / "manifests" / "documents.jsonl"
        if not doc_manifest.is_file():
            doc_manifest = root / "crawl_manifest.jsonl"
        sources_manifest = root / "manifests" / "sources.jsonl"
        doc_audit = self.audit_document_manifests(doc_manifest, sources_manifest)

        img_audit = self.audit_image_manifests(
            root / "manifests" / "images.jsonl",
            assets_path=root / "manifests" / "image_assets.jsonl",
            doc_images_path=root / "manifests" / "document_images.jsonl",
            holds_path=root / "manifests" / "image_holds.jsonl",
            mkg_map_path=root / "04_mkg_export" / "kb_images_map.json",
            valid_doc_ids=doc_audit["valid_doc_ids"],
        )

        ingest_mode = "byte_verified" if asset_root is not None else "metadata_only"
        verification_tier = "BYTES_VERIFIED" if asset_root is not None else "METADATA_ONLY_REMOTE_BYTES"
        asset_sha_verified = 0
        asset_sha_mismatches: tuple[str, ...] = ()
        if asset_root is not None and verify_sha256sums:
            asset_root_path = Path(asset_root)
            if (asset_root_path / "SHA256SUMS.txt").is_file():
                asset_sha_verified, asset_sha_mismatches = self.verify_package_sha256sums(asset_root_path)

        canonical_counts: dict[str, int] = {}
        asset_verification_summary: dict[str, Any] = {}
        errors: list[str] = []
        canon_path = root / "03_normalized" / "canonical_docs.jsonl"
        if canon_path.is_file() and bundle_out_dir is not None:
            out_dir = Path(bundle_out_dir)
            if out_dir.exists():
                shutil.rmtree(out_dir)
            resolved_asset_root = Path(asset_root) if asset_root is not None else None
            manifest = export_bundle(
                canon_path,
                resolved_asset_root,
                out_dir,
                ingest_mode=ingest_mode,
                preserve_source_doc_id=True,
            )
            canonical_counts = verify_bundle(
                out_dir,
                require_byte_verified=(ingest_mode == "byte_verified"),
            )
            if canonical_counts != manifest["counts"]:
                errors.append("VERIFY_BUNDLE_COUNTS_MISMATCH")
            asset_verification_summary = dict(manifest.get("asset_verification_summary", {}))

        mkg_path = root / "04_mkg_export" / "vicultural_kb_wiki_all.jsonl"
        mkg_rows = len(_read_jsonl(mkg_path)) if mkg_path.is_file() else 0

        release_info_path = root / "VALIDATION.json"
        source_release = "unknown"
        if release_info_path.is_file():
            source_release = str(json.loads(release_info_path.read_text(encoding="utf-8")).get("source_release", "unknown"))

        return MetadataPackageAuditReport(
            source_release=source_release,
            verification_tier=verification_tier,
            ingest_mode=ingest_mode,
            sha256sums_verified=sha_verified,
            sha256sums_mismatches=sha_mismatches,
            total_documents=doc_audit["total_documents"],
            distinct_doc_ids=doc_audit["distinct_doc_ids"],
            unique_pages=doc_audit["unique_pages"],
            valid_multi_revision_pages=doc_audit["valid_multi_revision_pages"],
            conflicting_revisions=doc_audit["conflicting_revisions"],
            missing_doc_id_rows=doc_audit["missing_doc_id_rows"],
            quality_status_counts=doc_audit["quality_status_counts"],
            matching_status_counts=doc_audit["matching_status_counts"],
            image_manifest_rows=img_audit["image_manifest_rows"],
            unique_assets=img_audit["unique_assets"],
            document_image_links=img_audit["document_image_links"],
            shared_assets_count=img_audit["shared_assets_count"],
            source_hold_rows=img_audit["source_hold_rows"],
            hold_reasons_breakdown=img_audit["hold_reasons_breakdown"],
            orphan_fk_links=img_audit["orphan_fk_links"],
            mapped_mkg_urls=img_audit["mapped_mkg_urls"],
            total_mkg_urls=img_audit["total_mkg_urls"],
            canonical_bundle_counts=canonical_counts,
            mkg_export_rows=mkg_rows,
            errors=tuple(errors),
            asset_sha256sums_verified=asset_sha_verified,
            asset_sha256sums_mismatches=asset_sha_mismatches,
            asset_verification_summary=asset_verification_summary,
        )

    def extract_cultural_triplets(
        self, text_units: Sequence[SemEvalTextUnit], docs: Sequence[SemEvalDocument] = ()
    ) -> tuple[tuple[KGEntity, ...], tuple[KGRelation, ...]]:
        """Extract verified Vietnamese cultural entities and relations from text units."""
        dynasty_patterns = {
            "Nhà Nguyễn": [r"triều nguyễn", r"thời nguyễn", r"vua gia long", r"vua minh mạng", r"vua tự đức"],
            "Nhà Lý": [r"triều lý", r"thời lý", r"nhà lý", r"vua lý thái tổ", r"vua lý thái tông", r"vua lý thánh tông"],
            "Nhà Trần": [r"triều trần", r"thời trần", r"nhà trần", r"vua trần thái tông", r"vua trần nhân tông"],
            "Nhà Lê": [r"triều lê", r"thời lê", r"nhà lê", r"vua lê thái tổ", r"vua lê thánh tông"],
        }

        entities: dict[str, KGEntity] = {}
        relations: list[KGRelation] = []
        rel_counter = 0

        for d in docs:
            e_doc_id = f"e_{d.doc_id}"
            clean_title = normalize_vietnamese_text(d.title)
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

        for unit in text_units:
            norm_text = normalize_vietnamese_text(unit.text)
            lower_text = norm_text.lower()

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

    def _load_bundle_tables(self, root: Path) -> tuple[list[SemEvalDocument], list[SemEvalTextUnit], list[SemEvalImageAsset]]:
        docs: list[SemEvalDocument] = []
        doc_path = root / "documents.jsonl"
        if doc_path.is_file():
            for item in _read_jsonl(doc_path):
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
            for item in _read_jsonl(unit_path):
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
            for item in _read_jsonl(asset_path):
                raw_blob = item.get("blob_uri") or ""
                resolved_blob = root / raw_blob if raw_blob else None
                if resolved_blob is not None and resolved_blob.is_file():
                    file_path_str = str(resolved_blob.resolve())
                else:
                    file_path_str = raw_blob or item.get("source_uri") or f"sha256://{item['sha256']}"
                assets.append(
                    SemEvalImageAsset(
                        asset_id=item["asset_id"],
                        sha256=item["sha256"],
                        file_path=file_path_str,
                        width=int(item.get("width") or 0),
                        height=int(item.get("height") or 0),
                        mime_type=item.get("mime_type", "image/jpeg"),
                    )
                )
        return docs, units, assets

    def _load_document_image_alignments(
        self, root: Path, assets: Sequence[SemEvalImageAsset]
    ) -> tuple[list[VisualObject], list[EvidenceAlignment]]:
        """Build VisualObject and EvidenceAlignment links from document_images.jsonl or image_occurrences.jsonl."""
        visual_objects: list[VisualObject] = []
        alignments: list[EvidenceAlignment] = []
        occ_path = root / "document_images.jsonl"
        if not occ_path.is_file():
            occ_path = root / "image_occurrences.jsonl"
        if not occ_path.is_file():
            return visual_objects, alignments

        assets_by_id = {a.asset_id: a for a in assets}
        for item in _read_jsonl(occ_path):
            occ_id = str(item.get("occurrence_id") or "")
            if not occ_id:
                continue
            sha = str(item.get("source_sha256") or item.get("sha256") or "")
            asset_id = str(
                item.get("asset_id")
                or (canonical_asset_id(sha) if len(sha) == 64 else f"asset_{sha[:16]}")
            )
            doc_id = str(item.get("document_id") or item.get("doc_id") or "")
            if not doc_id:
                continue
            asset = assets_by_id.get(asset_id)
            width = asset.width if asset and asset.width > 0 else 640
            height = asset.height if asset and asset.height > 0 else 640
            label = str(item.get("caption") or item.get("section_key") or item.get("role") or "Di tích").strip() or "Di tích"
            vo = VisualObject(
                object_id=f"vo_{occ_id[:16]}",
                asset_id=asset_id,
                label=label[:50],
                bbox=(0, 0, width, height),
                confidence=0.95,
            )
            visual_objects.append(vo)
            alignments.append(
                EvidenceAlignment(
                    alignment_id=f"al_{occ_id[:16]}",
                    entity_id=f"e_{doc_id}",
                    object_id=vo.object_id,
                    confidence=0.95,
                )
            )
        return visual_objects, alignments

    def load_bundle_into_pipeline(self, bundle_dir: Path | str) -> CulturalRetrievalPipeline:
        """Load an approved SemEval v2.2 bundle directly into CulturalRetrievalPipeline."""
        root = Path(bundle_dir)
        if not (root / "READY").is_file():
            raise ProjectContractError(f"Bundle is not ready or missing READY marker: {root}")

        docs, units, assets = self._load_bundle_tables(root)
        entities, relations = self.extract_cultural_triplets(units, docs)
        visual_objects, alignments = self._load_document_image_alignments(root, assets)

        return CulturalRetrievalPipeline(
            documents=docs,
            text_units=units,
            image_assets=assets,
            entities=entities,
            relations=relations,
            visual_objects=visual_objects,
            alignments=alignments,
        )

    def _ingest_mkg_entries(
        self,
        mkg_file: Path,
        url_to_doc: dict[str, SemEvalDocument],
        entities_dict: dict[str, KGEntity],
        relations_list: list[KGRelation],
    ) -> list[SemEvalTextUnit]:
        """Parse both legacy topic-assignment mKG JSONL and v6 MKGExporter section-based JSONL."""
        extra_units: list[SemEvalTextUnit] = []
        rel_counter = len(relations_list)

        for row in _read_jsonl(mkg_file):
            for entry_key, doc_data in row.items():
                if not isinstance(doc_data, dict):
                    continue
                if "assignments" in doc_data:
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
                elif "section_texts" in doc_data:
                    url = str(doc_data.get("url") or entry_key)
                    doc_obj = url_to_doc.get(url)
                    if not doc_obj:
                        continue
                    for s_idx, (s_title, s_text) in enumerate(
                        zip(doc_data.get("section_titles", []), doc_data.get("section_texts", []))
                    ):
                        clean_text = normalize_vietnamese_text(f"{s_title}: {s_text}")
                        if clean_text:
                            extra_units.append(
                                SemEvalTextUnit(
                                    unit_id=f"mkg_{doc_obj.doc_id}_{s_idx}",
                                    block_id=f"sec_{s_idx}",
                                    doc_id=doc_obj.doc_id,
                                    text=clean_text,
                                    token_count=len(clean_text.split()),
                                )
                            )
        return extra_units

    def load_ds201_full_corpus(self, ds201_dir: Path | str) -> CulturalRetrievalPipeline:
        """Load documents, units, image assets, and multimodal KG from an extracted DS201 package."""
        root = Path(ds201_dir)
        if not root.is_dir():
            raise ProjectContractError(f"DS201 directory not found: {root}")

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

        visual_objects, alignments = self._load_document_image_alignments(root, assets)

        entities_dict: dict[str, KGEntity] = {}
        relations_list: list[KGRelation] = []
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

        mkg_file = root / "mkg" / "vicultural_kb_wiki_all.jsonl"
        if not mkg_file.is_file():
            mkg_file = root / "04_mkg_export" / "vicultural_kb_wiki_all.jsonl"
        if mkg_file.is_file():
            units.extend(self._ingest_mkg_entries(mkg_file, url_to_doc, entities_dict, relations_list))

        rule_entities, rule_relations = self.extract_cultural_triplets(units, docs)
        for ent in rule_entities:
            if ent.entity_id not in entities_dict:
                entities_dict[ent.entity_id] = ent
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
