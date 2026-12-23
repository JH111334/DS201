"""Nạp gói Graph/Entity Wiki1421 và ràng buộc bằng chứng theo scope."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .wiki1421_retrieval import Edge, Entity, RetrievalIndex, Scope

JINA_MODEL = "jinaai/jina-clip-v2"
JINA_REVISION = "e10d47f5691d0454a0fb5d13f46f2199b74cb436"
GRAPH_BUILD_SIGNATURE = "229794693ec08bd4a1d4092159672f8d7abba22004d8703a4a1c106d4547262a"
_PINS = dict(
    (
        (
            "graph/graph_build_manifest.json",
            "f4d5feb1262f821ee30c2c0bc7aebc3d84f81d670eec54898cad32b882632e83",
        ),
        (
            "embeddings/vector_manifest.json",
            "e3a55123079be88c908eb0cc4b90edc27e006034aac9aa71f01ebf086c11765f",
        ),
        (
            "graph/jinaclip_v2_gi_entity_row_map.jsonl",
            "243f363797339efeab076628b104f4098c0ccd002fde7dbbad11ca06c992bf74",
        ),
        (
            "graph/jinaclip_v2_gi_relation_row_map.jsonl",
            "89c1ddbe93ed3a13bac45bec9328f852bd66d33a408ca87288b06f88eb320ae7",
        ),
    )
)
_SCOPE = ("doc_id", "source_revision", "section_key")
_SOURCE = (*_SCOPE, "unit_id", "char_start", "char_end")
_OCCURRENCE = (*_SCOPE, "occurrence_id", "asset_id")
_USABLE = frozenset(("exact", "normalized", "cross_unit"))
_ASSERTED = ("supported", "asserted_evidence")
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
Row = dict[str, Any]


@dataclass(frozen=True, slots=True)
class Stage2Bundle:
    """Giữ chỉ mục A4 và bằng chứng đã xác minh nguồn."""

    index: RetrievalIndex
    graph_manifest: Mapping[str, Any]
    vector_manifest: Mapping[str, Any]
    evidence: Mapping[str, Mapping[str, Any]]
    unit_entities: Mapping[str, frozenset[str]]
    bridges: Mapping[str, tuple[Mapping[str, Any], ...]]


def _checked(root: Path, relative: str, sha256: str) -> Path:
    file = (root / relative).resolve(strict=True)
    if (
        Path(relative).is_absolute()
        or ".." in Path(relative).parts
        or not file.is_relative_to(root)
        or not _HASH.fullmatch(sha256)
    ):
        raise ValueError(f"Đường dẫn hoặc SHA không hợp lệ: {relative}")
    with file.open("rb") as reader:
        if file_digest(reader, "sha256").hexdigest() != sha256:
            raise ValueError(f"SHA-256 gói Wiki1421 lệch: {relative}")
    return file


def _rows(path: Path) -> Iterator[Row]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Dòng JSONL không hợp lệ: {path.name}")
                yield row


def _unique(rows: Iterable[Row], field: str) -> dict[str, Row]:
    table: dict[str, Row] = {}
    for row in rows:
        key = row.get(field)
        if type(key) is not str or not key or key in table:
            raise ValueError(f"Khóa {field} rỗng hoặc trùng")
        table[key] = row
    return table


def _tuple(row: Mapping[str, Any], fields: tuple[str, ...]) -> tuple[Any, ...]:
    return tuple(row.get(key) for key in fields)


def _literal(row: Row) -> bool:
    value = row["entity_type"].casefold()
    return (
        value == "typed_literal"
        or value.startswith("typed_literal:")
        or row["entity_id"].startswith("lit_gi_")
    )


def _embedded_by_a4(row: Row) -> bool:
    """Khớp điều kiện A4 v3.1.0 để xác minh đủ tập ID của NPY."""
    return not row["entity_type"].casefold().startswith("typed_literal:") and not row[
        "entity_id"
    ].startswith("lit_gi_")


def _row_map(path: Path, id_key: str, expected: set[str], count: int) -> dict[str, Row]:
    rows = _unique(_rows(path), id_key)
    if rows.keys() != expected or len(rows) != count:
        raise ValueError(f"Tập ID hoặc số dòng sai: {path.name}")
    for row_index, row in enumerate(rows.values()):
        if (
            type(row.get("row_index")) is not int
            or row["row_index"] != row_index
            or row.get("model_id") != JINA_MODEL
            or row.get("model_revision") != JINA_REVISION
            or row.get("task") != "none_document_default"
        ):
            raise ValueError(f"Dòng A4 không khớp index, encoder hoặc task: {path.name}")
    return rows


def _matrix(path: Path, n_rows: int) -> Any:
    import numpy as np

    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    if matrix.shape != (n_rows, 1024) or matrix.dtype != np.float32:
        raise ValueError(f"Shape hoặc dtype sai: {path.name}")
    for offset in range(0, n_rows, 4096):
        batch = matrix[offset : offset + 4096]
        if (
            not np.isfinite(batch).all()
            or np.max(np.abs(np.linalg.norm(batch, axis=1) - 1.0)) > 1e-3
        ):
            raise ValueError(f"Vector không hữu hạn hoặc lệch chuẩn L2: {path.name}")
    return matrix


def _tables(root: Path, graph: Row) -> dict[str, Path]:
    tables = {}
    for name, digest in graph["table_sha256"].items():
        relative = name if name.startswith("per_doc_graphs/") else f"graph/{name}"
        tables[name] = _checked(root, relative, digest)
    if graph["decision_file"] != "decisions/edge_decisions.jsonl" or (
        graph["table_sha256"][graph["decision_file"]] != graph["decision_sha256"]
    ):
        raise ValueError("Decision layer lệch manifest graph")
    return tables


def _vectors(
    root: Path, vector: Row, key: str, entity_or_relation: set[str]
) -> tuple[dict[str, Row], Any]:
    prefix = "entities" if key == "entity" else "relations"
    row_path = vector["files"][f"{key}_row_map_jsonl"]
    if row_path != f"graph/jinaclip_v2_gi_{key}_row_map.jsonl":
        raise ValueError(f"Sai tên row map A4: {key}")
    matrix_path = vector["files"][f"{key}_embeddings_npy"]
    if matrix_path != f"embeddings/jinaclip_v2_gi_{key}_embeddings.npy":
        raise ValueError(f"Sai tên ma trận A4: {key}")
    count = vector[f"{prefix}_encoded"]
    rows = _row_map(
        _checked(root, row_path, _PINS[row_path]), f"{key}_id", entity_or_relation, count
    )
    return rows, _matrix(_checked(root, matrix_path, vector[f"{key}_npy_sha256"]), count)


def _verify_entities(
    entities: Mapping[str, Row], docs: Mapping[str, Row], row_map: Mapping[str, Row]
) -> list[Entity]:
    """Giữ scope từ bảng thực thể và membership graph theo bài."""
    document_nodes = {
        doc_id: {node["entity_id"] for node in row["text_nodes"]} for doc_id, row in docs.items()
    }
    result = []
    for entity_id, vector_row in row_map.items():
        row = entities[entity_id]
        if _tuple(row, ("canonical_name", "entity_type", "aliases", "doc_ids")) != _tuple(
            vector_row, ("canonical_name", "entity_type", "aliases", "doc_ids")
        ):
            raise ValueError(f"Metadata entity khác row map: {entity_id}")
        if _literal(row):
            continue
        scopes = tuple(Scope(doc_id, docs[doc_id]["source_revision"]) for doc_id in row["doc_ids"])
        if not scopes or any(entity_id not in document_nodes[scope.doc_id] for scope in scopes):
            raise ValueError(f"Membership graph thiếu entity {entity_id}")
        aliases = tuple(dict.fromkeys([row["canonical_name"], *row["aliases"]]))
        result.append(Entity(entity_id, aliases, scopes, vector_row["row_index"]))
    return result


def _mapping(source: Row, mapping: Row) -> tuple[tuple[str, ...], tuple[Mapping[str, Any], ...]]:
    if _tuple(source, _SCOPE) != _tuple(mapping, _SCOPE) or source["quote"] != mapping.get("quote"):
        raise ValueError(f"Scope hoặc quote mapping sai: {source['evidence_id']}")
    status = mapping.get("status")
    if status not in _USABLE and status not in {"ambiguous", "unmapped"}:
        raise ValueError(f"Trạng thái mapping không hợp lệ: {source['evidence_id']}")
    if status not in _USABLE:
        return (), ()
    ids = tuple(mapping.get("unit_ids") or ())
    segments = tuple(mapping.get("segments") or ())
    if not ids or len(ids) != len(set(ids)) or tuple(x["unit_id"] for x in segments) != ids:
        raise ValueError(f"Unit không khớp segments: {source['evidence_id']}")
    if (status == "cross_unit") != (len(ids) > 1):
        raise ValueError(f"Loại span không khớp số unit: {source['evidence_id']}")
    if any(
        type(x["start"]) is not int or type(x["end"]) is not int or not 0 <= x["start"] < x["end"]
        for x in segments
    ):
        raise ValueError(f"Offset mapping sai: {source['evidence_id']}")
    return ids, tuple(MappingProxyType(dict(x)) for x in segments)


def _words(value: str) -> tuple[str, ...]:
    return tuple(_WORDS.findall(unicodedata.normalize("NFC", value.casefold())))


def _mentions(quote: str, surface: str) -> bool:
    name = _words(surface)
    body = _words(quote)
    return bool(name) and any(body[i : i + len(name)] == name for i in range(len(body)))


def _verify_relation(
    rel: Row,
    source: Row,
    decision: Row,
    vector_row: Row,
    entities: Mapping[str, Row],
    docs: Mapping[str, Row],
) -> None:
    relation_id = rel["relation_id"]
    comparison = ("doc_id", "source_revision", "predicate", "predicate_tier")
    if (
        _tuple(rel, _SOURCE) != _tuple(source, _SOURCE)
        or _tuple(rel, _SOURCE) != _tuple(decision["source_refs"], _SOURCE)
        or _tuple(rel, comparison) != _tuple(vector_row, comparison)
        or decision["final_status"] != vector_row["final_status"]
        or rel["evidence_quote"] != source["quote"]
        or rel["source_revision"] != docs[rel["doc_id"]]["source_revision"]
        or any(
            rel["doc_id"] not in entities[rel[k]]["doc_ids"] for k in ("subject_id", "object_id")
        )
    ):
        raise ValueError(f"Scope hoặc provenance relation không khớp: {relation_id}")
    identity = decision["input_ids"]
    if any(identity.get(key) != rel[key] for key in ("relation_id", "unit_id")) or any(
        key in identity and identity[key] != rel[key]
        for key in ("subject_id", "predicate", "object_id")
    ):
        raise ValueError(f"Quyết định relation lệch định danh: {relation_id}")


def _verified_bridges(
    tables: Mapping[str, Path], accepted: Mapping[str, Row]
) -> dict[str, tuple[Mapping[str, Any], ...]]:
    """Xác minh chỉ dấu bridge, để quyền ảnh được kiểm tại query runtime."""
    visual_relations = _unique(_rows(tables["visual_relations.jsonl"]), "visual_relation_id")
    objects = _unique(_rows(tables["visual_objects.jsonl"]), "object_id")
    alignments = _unique(_rows(tables["evidence_alignments.jsonl"]), "alignment_id")
    occurrences = {_tuple(x, _OCCURRENCE) for x in _rows(tables["siglip_row_map.jsonl"])}
    result: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for bridge in _unique(_rows(tables["vrel_trel_alignments.jsonl"]), "bridge_id").values():
        text = accepted.get(bridge["text_relation_id"])
        if text is None or (bridge["bridge_role"], bridge["status"]) != (
            "asserted_cross_modal_evidence",
            "verified",
        ):
            continue
        visual = visual_relations[bridge["visual_relation_id"]]
        src = alignments[bridge["subj_alignment_id"]]
        dst = alignments[bridge["obj_alignment_id"]]
        endpoints = visual["src_object_id"], visual["dst_object_id"]
        subject_object, object_object = (objects[k] for k in endpoints)
        scope = _tuple(bridge, _OCCURRENCE)
        expected_ids = (text["subject_id"], text["object_id"])
        if bridge["endpoint_mapping"] == "inverse":
            expected_ids = expected_ids[::-1]
        if (
            bridge["endpoint_mapping"] not in {"direct", "inverse"}
            or scope not in occurrences
            or any(
                _tuple(item, _OCCURRENCE) != scope
                for item in (visual, src, dst, subject_object, object_object)
            )
            or _tuple(bridge, _SCOPE) != _tuple(text, _SCOPE)
            or (src["object_id"], dst["object_id"]) != endpoints
            or (bridge["subject_object_id"], bridge["object_object_id"]) != endpoints
            or (src["entity_id"], dst["entity_id"]) != expected_ids
            or (src["status"], dst["status"]) != ("verified", "verified")
            or bridge["dual_roi_verified"] is not True
            or bridge["text_status"] != "supported"
            or bridge["text_predicate"] != text["predicate"]
            or bridge["visual_predicate"] != visual["predicate"]
        ):
            raise ValueError(f"Bridge asserted không qua kiểm tra scope/ROI: {bridge['bridge_id']}")
        result[text["relation_id"]].append(MappingProxyType(bridge))
    return {key: tuple(items) for key, items in result.items()}


def _verified_edges(*, entities, relations, source_rows, decisions, relation_rows, nodes, docs, mappings):
    """Chỉ lập chỉ mục cạnh có bằng chứng đã đối chiếu."""
    seeds = {row.entity_id for row in entities}
    edges: list[Edge] = []
    accepted: dict[str, Row] = {}
    stored: dict[str, Mapping[str, Any]] = {}
    unit_entities: dict[str, set[str]] = defaultdict(set)
    for relation_id, rel in relations.items():
        source = source_rows[relation_id]
        choice = decisions[relation_id]
        record = relation_rows[relation_id]
        _verify_relation(rel, source, choice, record, nodes, docs)
        unit_ids, segments = _mapping(source, mappings[source["evidence_id"]])
        if (choice["final_status"], choice["evidence_role"]) != _ASSERTED or not unit_ids:
            continue
        edge = Edge(
            relation_id,
            rel["subject_id"],
            rel["object_id"],
            Scope(rel["doc_id"], rel["source_revision"]),
            source["evidence_id"],
            unit_ids,
            record["row_index"],
            verified=True,
        )
        edges.append(edge)
        accepted[relation_id] = rel
        stored[edge.evidence_id] = MappingProxyType(
            {
                **source,
                "revision_id": source["source_revision"],
                "mapping_status": mappings[edge.evidence_id]["status"],
                "unit_ids": unit_ids,
                "segments": segments,
                "scope_qualifier": choice.get("scope_qualifier"),
                "modality_polarity": choice.get("modality_polarity"),
            }
        )
        if len(unit_ids) == 1:
            for entity_id, key in (
                (edge.subject_id, "subject_surface"),
                (edge.object_id, "object_surface"),
            ):
                if entity_id in seeds and _mentions(source["quote"], source[key]):
                    unit_entities[unit_ids[0]].add(entity_id)
    return edges, accepted, stored, unit_entities

def _read_graph_tables(root, graph, mapping):
    """Liên kết bảng nguồn với quyết định duyệt cạnh."""
    tables = _tables(root, graph)
    nodes = _unique(_rows(tables["kg_entities.jsonl"]), "entity_id")
    relations = _unique(_rows(tables["kg_relations.jsonl"]), "relation_id")
    decisions = _unique(_rows(tables[graph["decision_file"]]), "relation_id")
    evidence = _unique(_rows(tables["kg_evidence.jsonl"]), "evidence_id")
    source_rows = _unique(evidence.values(), "relation_id")
    docs = _unique(_rows(tables["per_doc_graphs/gi_subgraphs.jsonl"]), "doc_id")
    mappings = _unique(mapping, "evidence_id")
    if (
        relations.keys() != source_rows.keys()
        or relations.keys() != decisions.keys()
        or mappings.keys() != evidence.keys()
    ):
        raise ValueError("Mapping, quyết định và nguồn phải phủ đủ đồ thị")
    return tables, nodes, relations, decisions, source_rows, docs, mappings

def _read_bundle_manifests(root):
    """Kiểm tra phiên bản đồ thị và chỉ mục vector."""
    graph_path = "graph/graph_build_manifest.json"
    vector_path = "embeddings/vector_manifest.json"
    graph = json.loads(_checked(root, graph_path, _PINS[graph_path]).read_bytes())
    vector = json.loads(_checked(root, vector_path, _PINS[vector_path]).read_bytes())
    if (
        graph["build_run_signature"] != GRAPH_BUILD_SIGNATURE
        or vector["build_run_signature"] != GRAPH_BUILD_SIGNATURE
        or graph["gt_stage_signature"] != vector["gt_stage_signature"]
        or graph["pipeline_version"] != vector["pipeline_version"]
        or vector["multimodal_encoder_model_id"] != JINA_MODEL
        or vector["multimodal_encoder_revision"] != JINA_REVISION
        or vector["dimension"] != 1024
        or vector["dtype"] != "float32"
        or vector["l2_normalized"] is not True
    ):
        raise ValueError("Manifest không khớp gói Wiki1421/A4 đã khóa")
    return graph, vector

def _load_embedding_tables(root, vector, nodes, relations, docs):
    """Kiểm tra mã hàng trước khi khởi tạo chỉ mục vector."""
    entity_ids = {key for key, row in nodes.items() if _embedded_by_a4(row)}
    entity_rows, entity_matrix = _vectors(root, vector, "entity", entity_ids)
    relation_rows, relation_matrix = _vectors(root, vector, "relation", set(relations))
    entities = _verify_entities(nodes, docs, entity_rows)
    return entities, entity_matrix, relation_rows, relation_matrix


def load_bundle(root: Path, mapping: Iterable[Row]) -> Stage2Bundle:
    """Kiểm graph, row map và hai ma trận A4 trước khi tạo index Stage 2."""
    root = root.resolve(strict=True)
    graph, vector = _read_bundle_manifests(root)
    tables, nodes, relations, decisions, source_rows, docs, mappings = _read_graph_tables(
        root,
        graph,
        mapping,
    )
    entities, entity_matrix, relation_rows, relation_matrix = _load_embedding_tables(root, vector, nodes, relations, docs)
    edges, accepted, stored, unit_entities = _verified_edges(
        entities=entities,
        relations=relations,
        source_rows=source_rows,
        decisions=decisions,
        relation_rows=relation_rows,
        nodes=nodes,
        docs=docs,
        mappings=mappings,
    )
    bridges = _verified_bridges(tables, accepted)
    return Stage2Bundle(
        RetrievalIndex(entities, edges, entity_matrix, relation_matrix),
        MappingProxyType(graph),
        MappingProxyType(vector),
        MappingProxyType(stored),
        MappingProxyType({key: frozenset(value) for key, value in unit_entities.items()}),
        MappingProxyType(bridges),
    )
