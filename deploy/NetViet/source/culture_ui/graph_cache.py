"""Gói graph đã qua kiểm tra nguồn, chỉ dùng trong ảnh triển khai bất biến."""

from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any
import json

import numpy as np

from culture_ui.bm25_cache import digest


def paths(root: Path) -> SimpleNamespace:
    """Định vị bộ dữ liệu đã ghim."""
    base = root / "graphdata"
    mapping = base / "source-map-v2"
    return SimpleNamespace(
        bundle=base / "payload/full_crawl_mkg_gi_v1",
        bundle_receipt=base / "staging-receipt.json",
        corpus=base / "canonical/corpus_wiki1421.jsonl",
        mapping=mapping / "provenance-mapping.jsonl",
        mapping_receipt=mapping / "provenance-mapping-receipt.json",
    )


def load(root: Path, expected: str) -> Any:
    """Đọc cấu trúc từ JSON và ánh xạ hai ma trận gốc chỉ đọc."""
    from ds201_temporal_learning.graph.wiki1421_retrieval import Entity, Edge, RetrievalIndex, Scope

    cache = root / "ready-graph.json"
    if digest(cache) != expected:
        raise ValueError("Gói đồ thị đã thay đổi")
    raw = json.loads(cache.read_bytes())
    if digest(root / "wiki1421-stage2.json") != raw["config"] or digest(paths(root).corpus) != raw["corpus"]:
        raise ValueError("Sai cấu hình hoặc corpus của đồ thị")
    matrices = []
    for key in ("entity", "relation"):
        file = paths(root).bundle / f"embeddings/jinaclip_v2_gi_{key}_embeddings.npy"
        if digest(file) != raw["vectors"][key]:
            raise ValueError("Sai ma trận đồ thị")
        matrices.append(np.load(file, mmap_mode="r", allow_pickle=False))
    entities = [Entity(uid, tuple(names), tuple(Scope(*s) for s in scopes), row)
                for uid, names, scopes, row in raw["entities"]]
    edges = [Edge(uid, a, b, Scope(*scope), eid, tuple(units), row, status, role, verified)
             for uid, a, b, scope, eid, units, row, status, role, verified in raw["edges"]]
    for record in raw["evidence"].values():
        record["unit_ids"] = tuple(record["unit_ids"])
        record["segments"] = tuple(map(MappingProxyType, record["segments"]))
    return SimpleNamespace(index=RetrievalIndex(entities, edges, *matrices),
                           unit_entities={u: frozenset(v) for u, v in raw["units"].items()},
                           evidence=raw["evidence"])


def build(root: Path) -> None:
    """Đóng gói sau khi kiểm tra toàn bộ, đối chiếu lại từng bảng tra."""
    from dataclasses import astuple
    from unittest.mock import patch
    import run_wiki1421_stage2 as s
    from ds201_temporal_learning.graph import wiki1421_bundle as bundle

    cfg = root / "wiki1421-stage2.json"
    args = paths(root)
    config = s.stage_config(cfg)
    original = bundle.RetrievalIndex
    raw = dict(config=digest(cfg), corpus=digest(args.corpus))

    def record(entities: list, edges: list, *matrices: np.ndarray) -> Any:
        raw.update(entities=list(map(astuple, entities)), edges=list(map(astuple, edges)))
        return original(entities, edges, *matrices)

    with patch.object(bundle, "RetrievalIndex", record):
        graph = s.checked_loader(args, config)
    raw.update(vectors={k: graph.vector_manifest[k + "_npy_sha256"] for k in ("entity", "relation")},
               evidence=dict(graph.evidence), units={u: sorted(v) for u, v in graph.unit_entities.items()})
    cache = root / "ready-graph.json"
    cache.write_text(json.dumps(raw, ensure_ascii=False, default=dict, allow_nan=False), encoding="utf8")
    expected = digest(cache)
    ready = load(root, expected)
    if graph.unit_entities != ready.unit_entities or graph.evidence != ready.evidence:
        raise ValueError("Sai khác bằng chứng")
    if vars(graph.index).keys() != vars(ready.index).keys():
        raise ValueError("Sai schema đồ thị")
    for key, source in vars(graph.index).items():
        value = vars(ready.index)[key]
        if not (np.array_equal(source, value) if isinstance(source, np.ndarray) else source == value):
            raise ValueError("Sai khác bảng tra " + key)
    (root / "ready-graph.sha256").write_text(expected, encoding="ascii")
    print("Graph verified", len(raw["entities"]), len(raw["edges"]), expected, flush=True)


if __name__ == "__main__":
    build(Path("/models"))
