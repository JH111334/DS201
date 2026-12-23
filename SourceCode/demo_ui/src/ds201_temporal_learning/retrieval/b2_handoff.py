"""Kiểm cache bàn giao và dựng hai index offline theo phạm vi dữ liệu."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypedDict
from zipfile import ZipFile

import numpy as np

from ..contracts import DocumentCandidate, TextUnitHit
from .b2_index import (
    SIGLIP,
    B2Index,
    Catalog,
    Matrix,
    Scope,
    _remap_images,
    checked_matrix,
    digest,
    project_text_rows,
    read_jsonl,
    read_member,
    require,
    scope,
    validate_text_rows,
)

from .b2_retriever import B2Result

PREFIX = "embedding_data/"
SCHEMA = "ds201-b2-handoff-index-v1"
PROOF = "CACHE-PROVENANCE-PROOF-BGE-SIGLIP.md"
PAYLOADS = {"image.npy", "text.npy", "image_ids.json", "image_source_rows.json", "text_ids.json"}


class IndexBuildReceipt(TypedDict):
    """Tóm tắt phạm vi và digest của hai manifest."""

    status: str
    evidence_class: str
    handoff_sha256: str
    producer_note_sha256: str
    catalog_sha256: str
    wiki40: dict[str, object]
    full_staging: dict[str, object]


@dataclass(frozen=True, slots=True)
class HandoffIndex:
    """Giữ tập hàng đã kiểm, cùng ID để ghi index xác định."""

    images: Matrix
    image_ids: list[str]
    source_rows: list[int]
    text: Matrix
    text_ids: list[str]

    def write(self, output: Path) -> None:
        """Ghi ma trận và ID theo thứ tự dùng trong chỉ mục."""
        output.mkdir()
        np.save(output / "image.npy", self.images, allow_pickle=False)
        np.save(output / "text.npy", self.text, allow_pickle=False)
        _write_json(output / "image_ids.json", self.image_ids)
        _write_json(output / "image_source_rows.json", self.source_rows)
        _write_json(output / "text_ids.json", self.text_ids)


def _write_json(path: Path, value: object) -> None:
    path.write_bytes((json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n").encode())


def _unique(rows: list[dict], key: str) -> dict[str, dict]:
    indexed = {row[key]: row for row in rows}
    require(len(indexed) == len(rows), f"Trùng ID trong cột {key}")
    return indexed


def _rows(archive: ZipFile, name: str) -> list[dict]:
    return read_jsonl(read_member(archive, PREFIX + name + ".jsonl"))


def _read_text(
    archive: ZipFile,
    prefix: str,
    sections: dict[Scope, str],
    catalog: Catalog | None,
) -> tuple[list[str], Matrix, dict[str, tuple[int, ...]]]:
    base = PREFIX + prefix + "bge_m3_chunk_"
    ids = json.loads(read_member(archive, base + "ids.json"))
    rows = read_jsonl(read_member(archive, base + "row_map.jsonl"))
    units = _rows(archive, prefix + "text_units")
    if catalog is None:
        validate_text_rows(units, sections, rows, ids)
        projection = {}
    else:
        projection = project_text_rows(catalog, units, sections, rows, ids)
    return (
        ids,
        checked_matrix(read_member(archive, base + "embeddings.npy"), len(ids), 1024),
        projection,
    )


def _read_images(
    archive: ZipFile,
    prefix: str,
    sections: dict[Scope, str],
) -> tuple[list[dict], Matrix, dict[str, int], list[str]]:
    rows = _rows(archive, prefix + "siglip_row_map")
    matrix = checked_matrix(
        read_member(archive, PREFIX + prefix + "siglip_image_embeddings.npy"),
        len(rows),
        768,
    )
    assets = _unique(_rows(archive, prefix + "image_assets"), "asset_id")
    occurrences = _unique(_rows(archive, prefix + "document_images"), "occurrence_id")
    objects = _rows(archive, prefix + "visual_objects")
    require(
        len(rows) == len(occurrences) == len(objects)
        and len({row["object_id"] for row in objects}) == len(objects),
        "Không đủ hoặc trùng occurrence/visual object",
    )
    first: dict[str, int] = {}
    seen: set[str] = set()
    for i, (row, obj) in enumerate(zip(rows, objects, strict=True)):
        oid, aid = row["occurrence_id"], row["asset_id"]
        asset, occurrence = assets[aid], occurrences[oid]
        require(
            oid not in seen
            and row["row_index"] == i
            and row["model_rev"] == SIGLIP
            and scope(row) in sections
            and all(
                row[k] == obj[k]
                for k in (
                    "object_id",
                    "src_object_id",
                    "occurrence_id",
                    "asset_id",
                    "doc_id",
                    "source_revision",
                    "section_key",
                )
            )
            and all(row[k] == occurrence[k] for k in ("asset_id", "doc_id", "section_key"))
            and row["blob_uri"] == asset["blob_uri"]
            and row["sha256"] == asset["sha256"]
            and aid == "sha256:" + asset["sha256"],
            f"Row SigLIP {i} lệch asset/occurrence/section",
        )
        seen.add(oid)
        j = first.setdefault(aid, i)
        require(
            bool(np.allclose(matrix[i], matrix[j], atol=1e-6, rtol=0)),
            f"Vector cùng asset lệch tại row {i}",
        )
    return rows, matrix, first, sorted(assets.keys() - first.keys())


def _manifest(directory: Path, fields: dict) -> dict:
    data = {
        "schema_version": SCHEMA,
        "image_encoder": SIGLIP,
        "text_encoder": "BAAI/bge-m3",
        "model_lineage": "producer_note_unverified",
        **fields,
        "files": {file.name: digest(file.read_bytes()) for file in sorted(directory.iterdir())},
    }
    _write_json(directory / "b2_handoff_manifest.json", data)
    return data


def _build_wiki(
    archive: ZipFile,
    catalog: Catalog,
    sections: dict[Scope, str],
    dest: Path,
    fields: dict,
) -> dict:
    rows, matrix, first, missing = _read_images(archive, "img/pilot40/", sections)
    require(not missing, "Handoff thiếu vector trong gallery Wiki40")
    text_ids, text, projection = _read_text(archive, "document/pilot40/", sections, catalog)
    image_ids = [r["asset_id"] for r in catalog.assets]
    handoff = HandoffIndex(
        _remap_images(catalog, matrix, rows),
        image_ids,
        [first[a] for a in image_ids],
        text,
        text_ids,
    )
    handoff.write(dest)
    _write_json(dest / "text_projection.json", projection)
    return _manifest(
        dest,
        {
            **fields,
            "scope": "wiki40",
            "usage": "cache_replay_only",
            "catalog_sha256": catalog.catalog_sha256,
            "gallery_sha256": catalog.gallery_sha256,
            "image_input_occurrences": len(rows),
            "image_shape": list(handoff.images.shape),
            "text_shape": list(text.shape),
            "mapped_canonical_chunks": len(projection),
            "unmapped_canonical_chunks": len(catalog.chunks) - len(projection),
        },
    )


def _build_full(archive: ZipFile, sections: dict[Scope, str], dest: Path, fields: dict) -> dict:
    rows, matrix, first, missing = _read_images(archive, "img/", sections)
    text_ids, text, _ = _read_text(archive, "document/", sections, None)
    image_ids = sorted(first)
    order = [first[aid] for aid in image_ids]
    HandoffIndex(matrix[order], image_ids, order, text, text_ids).write(dest)
    _write_json(dest / "assets_without_vectors.json", missing)
    return _manifest(
        dest,
        {
            **fields,
            "scope": "full",
            "usage": "staging_only",
            "image_input_occurrences": len(rows),
            "image_shape": [len(order), matrix.shape[1]],
            "text_shape": list(text.shape),
            "assets_without_vectors": len(missing),
            "documents": len({s[:2] for s in sections}),
            "sections": len(sections),
        },
    )


def build_handoff_indexes(
    corpus_zip: Path,
    embedding_zip: Path,
    expected_sha: str,
    output: Path,
) -> IndexBuildReceipt:
    """Dựng index Wiki40 và staging full từ ZIP vector đã khóa checksum."""
    require(not output.exists(), "Thư mục output đã tồn tại")
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        embedding_zip.open("rb") as handle,
        ZipFile(corpus_zip) as corpus,
        TemporaryDirectory(prefix="b2-handoff-", dir=output.parent) as temp,
    ):
        bundle_sha = file_digest(handle, "sha256").hexdigest()
        require(bundle_sha == expected_sha, "SHA-256 ZIP embedding không khớp")
        handle.seek(0)
        catalog = Catalog.load(corpus)
        stage = Path(temp) / "indexes"
        stage.mkdir()
        with ZipFile(handle) as archive:
            members = archive.namelist()
            require(len(set(members)) == len(members), "ZIP embedding có member trùng")
            section_rows = _rows(archive, "document/document_sections")
            sections = {scope(row): row["text"] for row in section_rows}
            docs = _unique(_rows(archive, "document/documents"), "doc_id")
            require(
                len(sections) == len(section_rows)
                and catalog.sections <= sections.keys()
                and all(d in docs and docs[d]["source_revision"] == rev for d, rev, _ in sections),
                "Section thiếu bài/revision hoặc thiếu corpus Wiki40",
            )
            proof = read_member(archive, PREFIX + "img/" + PROOF)
            require(
                proof == read_member(archive, PREFIX + "document/" + PROOF),
                "Hai bản ghi provenance không khớp",
            )
            fields = {"handoff_sha256": bundle_sha, "producer_note_sha256": digest(proof)}
            wiki = _build_wiki(archive, catalog, sections, stage / "wiki40", fields)
            full = _build_full(archive, sections, stage / "full-staging", fields)
        require(not output.exists(), "Thư mục output vừa được tạo")
        stage.rename(output)
    return {
        "status": "PASS_HANDOFF_INDEX_BUILD",
        "evidence_class": "offline_cache_and_rows_verified",
        **fields,
        "catalog_sha256": catalog.catalog_sha256,
        "wiki40": {
            **wiki,
            "manifest_sha256": digest(
                (output / "wiki40" / "b2_handoff_manifest.json").read_bytes()
            ),
        },
        "full_staging": {
            **full,
            "manifest_sha256": digest(
                (output / "full-staging" / "b2_handoff_manifest.json").read_bytes()
            ),
        },
    }


def load_wiki40_handoff(corpus_zip: Path, index_dir: Path) -> B2Index:
    """Nạp lại index Wiki40 đã xuất cho B2 cache replay."""
    with ZipFile(corpus_zip) as archive:
        catalog = Catalog.load(archive)
    raw = (index_dir / "b2_handoff_manifest.json").read_bytes()
    spec = json.loads(raw)
    require(
        spec["schema_version"] == SCHEMA
        and spec["usage"] == "cache_replay_only"
        and spec["scope"] == "wiki40"
        and spec["catalog_sha256"] == catalog.catalog_sha256
        and spec["gallery_sha256"] == catalog.gallery_sha256
        and spec["image_encoder"] == SIGLIP
        and spec["text_encoder"] == "BAAI/bge-m3"
        and spec["model_lineage"] == "producer_note_unverified",
        "Index handoff ngoài phạm vi Wiki40",
    )
    files = spec["files"]
    require(set(files) == PAYLOADS | {"text_projection.json"}, "Danh sách payload index sai")
    payload = {name: (index_dir / name).read_bytes() for name in files}
    for name, data in payload.items():
        require(digest(data) == files[name], f"Hash payload index sai: {name}")
    require(
        json.loads(payload["image_ids.json"]) == [r["asset_id"] for r in catalog.assets],
        "Thứ tự ảnh index handoff sai",
    )
    source_rows = json.loads(payload["image_source_rows.json"])
    occurrence_count = sum(len(rows) for rows in catalog.occurrences.values())
    require(
        len(set(source_rows)) == len(source_rows) == len(catalog.assets)
        and all(type(i) is int and 0 <= i < occurrence_count for i in source_rows)
        and spec["image_input_occurrences"] == occurrence_count,
        "Ánh xạ row ảnh của index sai",
    )
    ids = json.loads(payload["text_ids.json"])
    rows = json.loads(payload["text_projection.json"])
    require(
        len(set(ids)) == len(ids)
        and rows.keys() <= catalog.chunks.keys()
        and spec["mapped_canonical_chunks"] == len(rows)
        and spec["unmapped_canonical_chunks"] == len(catalog.chunks) - len(rows)
        and all(
            r and r == sorted(set(r)) and all(type(i) is int and 0 <= i < len(ids) for i in r)
            for r in rows.values()
        ),
        "Ánh xạ text của index handoff sai",
    )
    require(
        {row for indices in rows.values() for row in indices} == set(range(len(ids))),
        "Index handoff có vector chữ không nối được về nguồn",
    )
    return B2Index(
        catalog,
        checked_matrix(payload["image.npy"], len(catalog.assets), 768),
        checked_matrix(payload["text.npy"], len(ids), 1024),
        {cid: tuple(indices) for cid, indices in rows.items()},
        spec["image_encoder"],
        spec["text_encoder"],
        digest(raw),
        "pilot_replay",
        "derived_source_block",
    )


def _append_section_units(
    catalog: Catalog, hit: Mapping[str, Any], units: list[TextUnitHit], seen_cids: set[str]
) -> None:
    """Lấy tối đa hai đoạn mỗi mục khi ảnh chưa trỏ trực tiếp đến đoạn."""
    doc_id, revision = hit["doc_id"], hit["source_revision"]
    for sec_scope, chunk_ids in catalog.by_section.items():
        if sec_scope[:2] != (doc_id, revision):
            continue
        for cid in chunk_ids[:2]:
            if cid not in seen_cids and cid in catalog.chunks:
                seen_cids.add(cid)
                units.append(
                    TextUnitHit(
                        unit_id=cid,
                        doc_id=doc_id,
                        text=catalog.chunks[cid]["text"],
                        score=float(hit["score_image"]),
                        dense_score=float(hit["score_image"]),
                        rank=len(units) + 1,
                    )
                )


def b2_result_to_document_candidates(
    result: B2Result,
    catalog: Catalog | None = None,
    doc_titles: Mapping[str, str] | None = None,
) -> tuple[DocumentCandidate, ...]:
    """Chuyển đổi B2Result sang tuple DocumentCandidate cho CulturalRetrievalPipeline."""
    candidates: list[DocumentCandidate] = []
    for hit in result.document_hits:
        doc_id = hit["doc_id"]
        revision = hit["source_revision"]
        title = (doc_titles or {}).get(doc_id) or hit["source_url"].rsplit("/", 1)[-1] or doc_id
        units: list[TextUnitHit] = []
        seen_cids: set[str] = set()
        for img_hit in result.image_hits:
            for occ in img_hit["occurrences"]:
                if occ["doc_id"] != doc_id or occ["source_revision"] != revision:
                    continue
                cid = occ.get("chunk_id")
                if not cid or cid in seen_cids:
                    continue
                seen_cids.add(cid)
                chunk = catalog.chunks.get(cid) if catalog is not None else None
                text = chunk["text"] if chunk is not None else f"[{occ['section_key']}] {hit['source_url']}"
                dense = float(occ["score_text"] if occ["score_text"] is not None else hit["score_image"])
                units.append(
                    TextUnitHit(
                        unit_id=cid,
                        doc_id=doc_id,
                        text=text,
                        score=float(hit["score_image"]),
                        dense_score=dense,
                        rank=len(units) + 1,
                    )
                )
        if catalog is not None and not units:
            _append_section_units(catalog, hit, units, seen_cids)
        candidates.append(
            DocumentCandidate(
                doc_id=doc_id,
                title=title,
                source_revision=revision,
                rrf_score=float(hit["score_image"]),
                rrf_rank=int(hit["rank"]),
                matched_units=tuple(units[:4]),
                matched_images=tuple(hit["asset_ids"]),
            )
        )
    return tuple(candidates)
