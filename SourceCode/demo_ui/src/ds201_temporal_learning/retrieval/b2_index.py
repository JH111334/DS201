"""Nạp corpus và chỉ mục B2 từ các gói bàn giao cục bộ."""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TypedDict
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray

from ..errors import ProjectContractError

Scope = tuple[str, str, str]
Matrix = NDArray[np.float32]
GALLERY_PREFIX = "bundle/"
CLEAN = "data/processed/pilot40_clean/"
GRAPH = "data/processed/pilot40_mkg_graph/"
SIGLIP = "google/siglip-base-patch16-224@7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"


class Asset(TypedDict):
    """Nhận diện ảnh và thứ tự gallery chính thức."""

    asset_id: str
    gallery_row_id: int
    sha256: str
    blob_uri: str
    width: int
    height: int


class Section(TypedDict):
    """Giữ khóa đầy đủ và permalink của section."""

    doc_id: str
    source_revision: str
    section_key: str
    source_url: str


class Occurrence(Section):
    """Giữ một vị trí ảnh trong một bản sửa đổi của bài."""

    occurrence_id: str
    asset_id: str
    metadata: dict


class Chunk(Section):
    """Giữ đoạn canonical mà consumer đọc."""

    chunk_id: str
    source_block_id: str
    ordinal: int
    text: str


def digest(data: bytes) -> str:
    """Tính SHA-256 của một payload."""
    return hashlib.sha256(data).hexdigest()


def require(ok: bool, message: str) -> None:
    """Dừng khi dữ liệu vi phạm hợp đồng."""
    if not ok:
        raise ProjectContractError(message)


def scope(row: Section) -> Scope:
    """Lấy khóa section theo phiên bản bài."""
    return row["doc_id"], row["source_revision"], row["section_key"]


def read_member(archive: ZipFile, name: str) -> bytes:
    """Đọc một member an toàn, không giải nén ra filesystem."""
    parts = PurePosixPath(name)
    require(
        bool(name)
        and not parts.is_absolute()
        and not {"..", "."}.intersection(parts.parts)
        and "\\" not in name
        and ":" not in name,
        f"Đường dẫn trong ZIP không hợp lệ: {name}",
    )
    try:
        return archive.read(name)
    except KeyError as exc:
        raise ProjectContractError(f"Thiếu member {name}") from exc


def read_jsonl(payload: bytes) -> list[dict]:
    """Đọc JSONL từ bytes UTF-8."""
    return [json.loads(line) for line in payload.splitlines() if line.strip()]


def checked_matrix(payload: bytes, rows: int, dimension: int) -> Matrix:
    """Nạp ma trận float32 đã chuẩn hóa L2."""
    matrix = np.load(io.BytesIO(payload), allow_pickle=False)
    require(
        isinstance(matrix, np.ndarray)
        and matrix.shape == (rows, dimension)
        and matrix.dtype == np.float32,
        f"Ma trận phải có shape {(rows, dimension)} và dtype float32",
    )
    require(bool(np.isfinite(matrix).all()), "Ma trận chứa NaN/Inf")
    require(bool(np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4)), "Chuẩn L2 sai")
    matrix.flags.writeable = False
    return matrix


def _check_occurrence_rights(witnesses: list[Occurrence], entries: list[dict]) -> None:
    metadata = {o["occurrence_id"]: o["metadata"] for o in witnesses}
    fields = ("license", "license_review_required", "attribution", "file_page_url")
    require(
        len(entries) == len(witnesses)
        and {r["occurrence_id"] for r in entries} == metadata.keys()
        and all(r["license"] and r["license_review_required"] is False for r in entries)
        and all(all(e[k] == metadata[e["occurrence_id"]].get(k) for k in fields) for e in entries),
        "Rights thiếu hoặc chưa xác minh theo occurrence",
    )


def _index_catalog(
    assets: list[Asset], occurrences: list[Occurrence], chunks: list[Chunk],
    docs: list[dict], sections: list[Section], rights: list[dict],
) -> tuple[dict[str, list[Occurrence]], dict[str, Chunk], dict[Scope, list[str]], frozenset[Scope]]:
    """Ràng buộc quyền ảnh, bản sửa đổi và đoạn văn trước khi dựng chỉ mục."""
    known = {(r["doc_id"], r["source_revision"]): r["source_uri"] for r in docs}
    eligible = {
        row["asset_id"]: row for row in rights if row["rights_status"] == "LICENSE_RECORDED"
    }
    require(
        len(rights) == len(eligible) == len(assets)
        and set(eligible) == {a["asset_id"] for a in assets},
        "Gallery có ảnh HOLD hoặc rights trùng/thiếu",
    )
    for index, asset in enumerate(assets):
        require(asset["gallery_row_id"] == index, "gallery_row_id không liên tục")
        require(
            asset["asset_id"] == "sha256:" + asset["sha256"]
            and eligible[asset["asset_id"]]["sha256"] == asset["sha256"]
            and eligible[asset["asset_id"]]["image_path"] == GALLERY_PREFIX + asset["blob_uri"],
            "Asset/rights SHA không khớp",
        )
    section_keys = frozenset(scope(row) for row in sections)
    require(len(section_keys) == len(sections), "Section trùng khóa")
    require(len(known) == len(docs), "Document trùng khóa")
    require(len({row["asset_id"] for row in assets}) == len(assets), "Asset trùng ID")
    require(
        len({row["occurrence_id"] for row in occurrences}) == len(occurrences),
        "Occurrence trùng ID",
    )
    by_asset: dict[str, list[Occurrence]] = defaultdict(list)
    by_section: dict[Scope, list[str]] = defaultdict(list)
    chunk_rows: dict[str, Chunk] = {}
    for row in occurrences:
        asset_id = row["asset_id"]
        require(
            scope(row) in section_keys
            and asset_id in eligible
            and known.get(scope(row)[:2]) == row["source_url"],
            "Occurrence thiếu section, quyền ảnh hoặc lệch nguồn",
        )
        by_asset[asset_id].append(row)
    for row in chunks:
        require(
            scope(row) in section_keys
            and row["chunk_id"] not in chunk_rows
            and known.get(scope(row)[:2]) == row["source_url"],
            "Chunk trùng ID hoặc lệch nguồn",
        )
        chunk_rows[row["chunk_id"]] = row
        by_section[scope(row)].append(row["chunk_id"])
    require(set(by_asset) == {row["asset_id"] for row in assets}, "Gallery thiếu occurrence")
    for aid, witnesses in by_asset.items():
        _check_occurrence_rights(witnesses, eligible[aid]["rights_by_occurrence"])
    return by_asset, chunk_rows, by_section, section_keys


@dataclass(frozen=True, slots=True)
class Catalog:
    """Giữ graph nối asset, occurrence, section và chunk canonical."""

    assets: tuple[Asset, ...]
    occurrences: dict[str, tuple[Occurrence, ...]]
    chunks: dict[str, Chunk]
    by_section: dict[Scope, tuple[str, ...]]
    sections: frozenset[Scope]
    gallery_sha256: str
    release: str
    a1_manifest_sha256: str
    catalog_sha256: str

    @classmethod
    def load(cls, archive: ZipFile) -> Catalog:
        """Đọc bảng có checksum và kiểm quan hệ khóa."""
        sums = {
            path.lstrip("*"): sha
            for line in read_member(archive, "SHA256SUMS.txt").decode("utf-8").splitlines()
            if line.strip()
            for sha, path in [line.split(maxsplit=1)]
        }

        def checked(name: str) -> bytes:
            data = read_member(archive, name)
            require(digest(data) == sums.get(name), f"Checksum sai: {name}")
            return data

        manifest = json.loads(checked("manifest.json"))
        gallery = checked("gallery.jsonl")
        assets = sorted(read_jsonl(gallery), key=lambda row: row["gallery_row_id"])
        occurrences = read_jsonl(checked("occurrences.jsonl"))
        chunks = read_jsonl(checked("chunks.jsonl"))
        docs = read_jsonl(checked("documents.jsonl"))
        sections = read_jsonl(checked("sections.jsonl"))
        rights_bytes = read_member(archive, "gallery_rights.jsonl")
        rights = read_jsonl(rights_bytes)
        require(digest(gallery) == manifest["gallery_sha256"], "Checksum gallery sai")
        counts = manifest["counts"]
        for name, items in (
            ("assets", assets),
            ("occurrences", occurrences),
            ("chunks", chunks),
            ("sections", sections),
            ("documents", docs),
        ):
            require(len(items) == counts[name], f"Số dòng sai: {name}")
        by_asset, chunk_rows, by_section, section_keys = _index_catalog(
            assets, occurrences, chunks, docs, sections, rights
        )
        require(
            digest(checked("a1_bundle_manifest.json")) == manifest["a1_bundle_manifest_sha256"],
            "Manifest A1 sai",
        )
        return cls(
            tuple(assets),
            {k: tuple(sorted(v, key=lambda r: r["occurrence_id"])) for k, v in by_asset.items()},
            chunk_rows,
            {
                k: tuple(sorted(v, key=lambda cid: (chunk_rows[cid]["ordinal"], cid)))
                for k, v in by_section.items()
            },
            section_keys,
            digest(gallery),
            manifest["release"],
            manifest["a1_bundle_manifest_sha256"],
            digest(
                (digest(read_member(archive, "SHA256SUMS.txt")) + digest(rights_bytes)).encode()
            ),
        )


@dataclass(frozen=True, slots=True)
class B2Index:
    """Giữ hai không gian vector và ánh xạ text về chunk canonical."""

    catalog: Catalog
    image_vectors: Matrix
    text_vectors: Matrix
    text_rows: dict[str, tuple[int, ...]]
    image_encoder: str
    text_encoder: str
    index_sha256: str
    cache_kind: str
    text_profile: str
    producer_witness_sha256: str | None = None

    @classmethod
    def from_pilot(cls, corpus_zip: Path, cache_zip: Path) -> B2Index:
        """Gắn cache pilot SigLIP và BGE đã có theo provenance."""
        with ZipFile(corpus_zip) as corpus, ZipFile(cache_zip) as cache:
            catalog = Catalog.load(corpus)
            receipt = json.loads(
                read_member(cache, GRAPH + "PILOT40_CONSUMER_AND_T1_T3_RECEIPT.json")
            )
            proof = receipt["row_maps_verification"]
            visual_map = read_member(cache, GRAPH + "siglip_row_map.jsonl")
            text_map = read_member(cache, GRAPH + "bge_m3_chunk_row_map.jsonl")
            for data, key in (
                (visual_map, "siglip_row_map_sha256"),
                (text_map, "bge_chunk_row_map_sha256"),
            ):
                require(digest(data) == proof[key], f"Hash row map sai: {key}")
            image_payload = read_member(cache, GRAPH + "siglip_image_embeddings.npy")
            text_payload = read_member(cache, GRAPH + "bge_m3_chunk_embeddings.npy")
            img_rows, txt_rows = read_jsonl(visual_map), read_jsonl(text_map)
            images = checked_matrix(image_payload, len(img_rows), 768)
            text = checked_matrix(text_payload, len(txt_rows), 1024)
            remapped = _remap_images(catalog, images, img_rows)
            canonical_map = _project_text_rows(catalog, cache, txt_rows)
            pins = tuple(digest(p) for p in (visual_map, text_map, image_payload, text_payload))
            fingerprint = digest((catalog.catalog_sha256 + "".join(pins)).encode())
        return cls(
            catalog,
            remapped,
            text,
            canonical_map,
            SIGLIP,
            "BAAI/bge-m3",
            fingerprint,
            "pilot_replay",
            "derived_source_block",
        )

    @classmethod
    def from_manifest(cls, corpus_zip: Path, cache_dir: Path) -> B2Index:
        """Nạp cache canonical có lineage được ghi từ lần export."""
        with ZipFile(corpus_zip) as archive:
            catalog = Catalog.load(archive)
        manifest = (cache_dir / "b2_index_manifest.json").read_bytes()
        spec = json.loads(manifest)
        require(spec["schema_version"] == "ds201-b2-index-v1", "Schema index không hỗ trợ")
        require(spec["catalog_sha256"] == catalog.catalog_sha256, "Index thuộc catalog khác")
        require(spec["gallery_sha256"] == catalog.gallery_sha256, "Index thuộc gallery khác")
        require(
            set(spec["files"]) == {"image_ids.json", "chunk_ids.json", "image.npy", "text.npy"},
            "Manifest thiếu file hoặc có tên ngoài hợp đồng",
        )
        payload = {name: (cache_dir / name).read_bytes() for name in spec["files"]}
        for name, data in payload.items():
            require(digest(data) == spec["files"][name], f"Hash index sai: {name}")
        require(
            json.loads(payload["image_ids.json"]) == [r["asset_id"] for r in catalog.assets],
            "Thứ tự asset không khớp gallery",
        )
        ids = json.loads(payload["chunk_ids.json"])
        require(
            len(ids) == len(catalog.chunks) and set(ids) == set(catalog.chunks),
            "Chunk ID trong cache thiếu, thừa hoặc trùng",
        )
        for model in (spec["image_encoder"], spec["text_encoder"]):
            require(bool(re.fullmatch(r"[^@]+@[0-9a-f]{40}", model)), "Model revision chưa ghim")
        settings_sha = digest(json.dumps(spec["settings"], sort_keys=True).encode())
        require(settings_sha == spec["producer_witness_sha256"], "Hash cấu hình encoder sai")
        return cls(
            catalog,
            checked_matrix(payload["image.npy"], len(catalog.assets), 768),
            checked_matrix(payload["text.npy"], len(ids), 1024),
            {cid: (i,) for i, cid in enumerate(ids)},
            spec["image_encoder"],
            spec["text_encoder"],
            digest(manifest),
            "pinned",
            "canonical_chunk",
            spec["producer_witness_sha256"],
        )


def _remap_images(catalog: Catalog, matrix: Matrix, rows: list[dict]) -> Matrix:
    """Nối occurrence hàng cache về thứ tự asset chính thức."""
    occurrences = {o["occurrence_id"]: o for v in catalog.occurrences.values() for o in v}
    first: dict[str, int] = {}
    seen: set[str] = set()
    assets = {a["asset_id"]: a for a in catalog.assets}
    for i, row in enumerate(rows):
        oid, aid = row["occurrence_id"], row["asset_id"]
        expected = occurrences.get(oid)
        require(
            row["row_index"] == i and row["model_rev"] == SIGLIP, "Row SigLIP sai thứ tự hoặc pin"
        )
        require(
            expected is not None
            and scope(row) == scope(expected)
            and aid == expected["asset_id"]
            and row["sha256"] == assets[aid]["sha256"]
            and oid not in seen,
            "Row SigLIP lệch provenance hoặc trùng occurrence",
        )
        seen.add(oid)
        j = first.setdefault(aid, i)
        require(
            bool(np.allclose(matrix[i], matrix[j], atol=1e-6, rtol=0)), "Vector cùng asset lệch"
        )
    require(seen == set(occurrences), "Cache thiếu occurrence")
    result = matrix[[first[r["asset_id"]] for r in catalog.assets]]
    result.flags.writeable = False
    return result


def _project_text_rows(
    catalog: Catalog, cache: ZipFile, rows: list[dict]
) -> dict[str, tuple[int, ...]]:
    """Nối chunk dẫn xuất tới canonical theo section và block nguồn."""
    ids = json.loads(read_member(cache, GRAPH + "bge_m3_chunk_ids.json"))
    units = read_jsonl(read_member(cache, CLEAN + "text_units.jsonl"))
    sections = {
        scope(r): r["text"]
        for r in read_jsonl(read_member(cache, CLEAN + "document_sections.jsonl"))
    }
    return project_text_rows(catalog, units, sections, rows, ids)


def project_text_rows(
    catalog: Catalog,
    unit_rows: list[dict],
    sections: dict[Scope, str],
    rows: list[dict],
    ids: list[str],
) -> dict[str, tuple[int, ...]]:
    """Ánh xạ vector chunk dẫn xuất về các block canonical cùng nguồn."""
    units = {r["chunk_id"]: r for r in unit_rows}
    validate_text_rows(unit_rows, sections, rows, ids)
    blocks: dict[tuple[Scope, str], list[str]] = defaultdict(list)
    for cid, chunk in catalog.chunks.items():
        blocks[scope(chunk), chunk["source_block_id"]].append(cid)
    result: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        unit = units[ids[i]]
        s = scope(row)
        require(s in catalog.sections, "Row BGE thiếu section canonical")
        matched = {cid for span in unit["source_spans"] for cid in blocks[s, span["block_id"]]}
        require(bool(matched), "Chunk BGE thiếu block canonical")
        for cid in matched:
            result[cid].append(i)
    return {cid: tuple(v) for cid, v in result.items()}


def validate_text_rows(
    unit_rows: list[dict],
    sections: dict[Scope, str],
    rows: list[dict],
    ids: list[str],
) -> None:
    """Kiểm thứ tự ID, span và văn bản nguồn của từng row BGE."""
    units = {r["chunk_id"]: r for r in unit_rows}
    require(
        len(ids) == len(set(ids)) == len(rows) == len(units) == len(unit_rows),
        "BGE chunk ID trùng hoặc thiếu",
    )
    for i, row in enumerate(rows):
        unit = units[ids[i]]
        s = scope(row)
        start, end = row["char_start"], row["char_end"]
        section = sections.get(s, "")
        require(
            row["row_index"] == i
            and row["chunk_id"] == ids[i]
            and scope(unit) == s
            and row["model_rev"] == "BAAI/bge-m3"
            and start == unit["char_start"]
            and end == unit["char_end"]
            and 0 <= start < end <= len(section)
            and section[start:end] == unit["text"]
            and row["source_spans"] == unit["source_spans"],
            f"Row BGE {i} lệch ID hoặc span nguồn",
        )
