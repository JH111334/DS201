"""Đọc provenance và ghi các gói replay Wiki1421."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from run_pangea_rag_experiments import load_json

from ds201_temporal_learning.graph.wiki1421_bundle import Stage2Bundle
from ds201_temporal_learning.graph.wiki1421_provenance import build_mapping
from ds201_temporal_learning.graph.wiki1421_retrieval import RetrievalResult, Stage2Config
from ds201_temporal_learning.vqa.experiments import (
    file_sha256,
    indexed,
    json_bytes,
    read_jsonl,
    require,
)


def verify_gv_parity(receipt: Mapping[str, Any], graph: Mapping[str, Any], zip_sha256: str) -> None:
    """Nối hậu kiểm G_v curated với bảng hình ảnh trong G_I đã ghim."""
    if (
        receipt.get("status") != "GV_CURATED_CPU_REPLAY_MATCHES_ACTIVE_GI_VISUAL_PROJECTION"
        or receipt.get("gi_build_signature") != graph["build_run_signature"]
        or receipt.get("gi_zip_sha256_drive_and_config_match") != zip_sha256
    ):
        raise ValueError("Receipt G_v không thuộc release G_I đã mở")
    for name, count in (
        ("visual_objects.jsonl", "visual_objects_total"),
        ("visual_relations.jsonl", "visual_relations_total"),
    ):
        projection = receipt["gi_visual_projection_comparison"][name]
        if (
            projection.get("all_gi_fields_equal") is not True
            or projection.get("rows") != graph["counts"][count]
            or projection.get("gi_sha256") != graph["table_sha256"][name]
        ):
            raise ValueError(f"Projection G_v khác bảng G_I: {name}")
    for name in ("siglip_roi_row_map.jsonl", "siglip_vrel_row_map.jsonl"):
        if receipt["siglip_row_maps_three_way_match"][name] != graph["table_sha256"][name]:
            raise ValueError(f"Row map G_v khác G_I: {name}")


def selection_identity(
    args: Namespace, config: dict, bundle: Stage2Bundle
) -> dict[str, str] | None:
    """Ràng buộc nhánh chọn đoạn K=1 với G_v và cấu hình Stage 2 gốc."""
    require(bool(args.guard_config) == bool(args.gv_receipt), "Cần cả guard config và receipt G_v")
    if args.guard_config is None:
        return None
    policy = load_json(args.guard_config)
    guard_sha = file_sha256(args.guard_config)
    gv_sha = file_sha256(args.gv_receipt)
    require(
        policy.get("schema_version") == "ds201-wiki1421-graph-selection-v1"
        and policy.get("policy") == "stronger_scoped_anchor"
        and type(policy.get("k")) is int
        and policy["k"] == 1
        and policy.get("base_config_sha256") == file_sha256(args.config)
        and policy.get("gv_receipt_sha256") == gv_sha,
        "Guard, receipt G_v hoặc cấu hình gốc sai SHA/hợp đồng",
    )
    verify_gv_parity(load_json(args.gv_receipt), bundle.graph_manifest, config["graph_zip_sha256"])
    return {"policy": policy["policy"], "config_sha256": guard_sha, "gv_receipt_sha256": gv_sha}


def map_sources(args: Namespace, config: dict) -> None:
    """Tạo crosswalk có receipt, dùng hai thành phần canonical đã khóa."""
    from collections import Counter, defaultdict

    stage = load_json(args.bundle_receipt)
    canonical = config["canonical_source"]
    corpus_sha = file_sha256(args.corpus)
    require(
        corpus_sha == stage["h1_quote_audit"]["corpus_sha256"]
        and stage["build_run_signature"] == config["graph_build_signature"]
        and stage["zip_sha256"] == config["graph_zip_sha256"]
        and file_sha256(args.sections) == canonical["sections_sha256"]
        and file_sha256(args.graph_units) == canonical["graph_units_sha256"],
        "Corpus hoặc nguồn tọa độ canonical khác bản đã ghim",
    )
    graph = args.bundle / "graph"
    evidence_path = graph / "kg_evidence.jsonl"
    decisions_path = graph / "decisions/edge_decisions.jsonl"
    for path in (evidence_path, decisions_path):
        key = f"full_crawl_mkg_gi_v1/{path.relative_to(args.bundle).as_posix()}"
        require(file_sha256(path) == stage["staged_files_sha256"][key], "Graph input khác release")
    evidence = read_jsonl(evidence_path)
    decisions = indexed(read_jsonl(decisions_path), "relation_id")
    rows, counts = build_mapping(
        read_jsonl(args.corpus),
        evidence,
        canonical_sections=read_jsonl(args.sections),
        graph_units=read_jsonl(args.graph_units),
    )
    by_status = defaultdict(Counter)
    for row, source in zip(rows, evidence, strict=True):
        require(row["evidence_id"] == source["evidence_id"], "Sai thứ tự mapping")
        category = decisions[source["relation_id"]]["final_status"]
        by_status[category][row["status"]] += 1
    require(not args.out.exists(), "Cần thư mục mapping mới")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as directory:
        temp = Path(directory) / "mapping"
        temp.mkdir()
        digest = write_lines(temp / "provenance-mapping.jsonl", rows)
        (temp / "provenance-mapping-receipt.json").write_bytes(
            json_bytes(
                {
                    "scope": "WIKI1421_STAGE2_OFFLINE_PROVENANCE",
                    "corpus_sha256": corpus_sha,
                    "build_run_signature": config["graph_build_signature"],
                    "mapping_sha256": digest,
                    "evidence_sha256": file_sha256(evidence_path),
                    "canonical_source": canonical,
                    "counts": counts,
                    "by_edge_status": dict(by_status),
                    "rows": len(rows),
                }
            )
        )
        temp.rename(args.out)


def write_lines(path: Path, rows: list[dict]) -> str:
    """Ghi JSONL ổn định và trả SHA của đúng nội dung đã ghi."""
    with path.open("xb") as file:
        for row in rows:
            file.write(json_bytes(row))
    return file_sha256(path)


def write_replay(output: Path, packets: dict, trace: list[dict], receipt: dict) -> None:
    """Công bố packet, trace và receipt sau khi ghi đủ nội dung."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "replay"
        staged.mkdir()
        files = {
            f"{name}.jsonl": write_lines(staged / f"{name}.jsonl", rows)
            for name, rows in packets.items()
        }
        files["trace.jsonl"] = write_lines(staged / "trace.jsonl", trace)
        (staged / "receipt.json").write_bytes(json_bytes({**receipt, "artifacts_sha256": files}))
        staged.rename(output)


def replay_settings(ablation: str, config: dict) -> tuple[dict, Stage2Config]:
    """Giải đúng một ablation cho replay xếp hạng."""
    fusion = dict(config["fusion"])
    settings = Stage2Config(**config["ranking"])
    if ablation == "single-query":
        fusion["entity_image_weight"] = fusion["relation_image_weight"]
    if ablation == "legacy-entity":
        settings = replace(settings, legacy_entity_bonus=True)
    return fusion, settings


def bridge_trace(
    bundle: Stage2Bundle, ranking: RetrievalResult, image_sha: str, selection: dict[str, str] | None
) -> dict[str, list[str]]:
    """Ghi bridge đã nối nguồn và bỏ asset trùng ảnh hỏi."""
    if selection is None:
        return {}
    return {
        "verified_bridge_ids_on_ranked_relations": [
            bridge["bridge_id"]
            for row in ranking.edges
            for bridge in bundle.bridges.get(row.edge.relation_id, ())
            if bridge["asset_id"] != f"sha256:{image_sha}"
        ]
    }


def preflight_output(bundle: Stage2Bundle, guard: dict[str, str] | None) -> dict:
    """Xuất kết quả preflight kèm lineage guard khi đã kiểm."""
    return {
        "status": "STAGE2_BUNDLE_CPU_CHECKED",
        "evidence_ids": len(bundle.evidence),
        **({"graph_selection": guard} if guard else {}),
    }
