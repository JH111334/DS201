"""Kiểm nguồn, tạo cache query và replay Stage 2 Wiki1421 trên shortlist H1."""

from __future__ import annotations

from typing import Any, NamedTuple
import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from prepare_pangea_h1_evidence import (
    _check_hf_cache,
    _index_identity,
    _snapshot_verified,
    native_stage,
)
from run_pangea_rag_experiments import load_dev_roles, load_json

from ds201_temporal_learning.evidence.wiki1421_packets import packet_variants
from ds201_temporal_learning.graph.wiki1421_bundle import load_bundle
from ds201_temporal_learning.graph.wiki1421_provenance import build_mapping
from ds201_temporal_learning.graph.wiki1421_queries import fuse_queries
from ds201_temporal_learning.graph.wiki1421_retrieval import Candidate, Scope, Stage2Config
from ds201_temporal_learning.ServiceAdapters.pangea_continuation import (
    NATIVE_PINS,
    native_modules,
    render_evidence,
)
from ds201_temporal_learning.ServiceAdapters.wiki1421_device import (
    is_rtx_pro_6000,
    require_rtx_pro_6000,
)
from ds201_temporal_learning.ServiceAdapters.wiki1421_jina import (
    component_worker,
    native_query_job,
)
from ds201_temporal_learning.vqa.experiments import (
    ROLE_CAPS,
    file_sha256,
    fingerprint,
    indexed,
    json_bytes,
    limit_packet,
    read_jsonl,
    require,
    valid_sha,
)

ROOT = Path(__file__).resolve().parents[1]
STATE = "ds201-wiki1421-stage2-v1"
CACHE = "ds201-wiki1421-stage2-components-v1"
DEV_ROLES = ("DEV_A96", "DEV_B64", "DEV_CONFIRM96")
QUERY_KEYS = {"id", "query_id", "question", "image", "image_path", "image_sha256"}


def write_lines(path: Path, rows: list[dict]) -> str:
    """Ghi JSONL ổn định và trả SHA của đúng nội dung đã ghi."""
    with path.open("xb") as file:
        for row in rows:
            file.write(json_bytes(row))
    return file_sha256(path)


def stage_config(path: Path) -> dict:
    """Khóa cap, revision và vai trò phát triển trước đọc dữ liệu."""
    config = load_json(path)
    require(
        config.get("schema_version") == STATE
        and config.get("release_status") == "DEV_ONLY"
        and config.get("dimension") == 1024
        and config.get("passage_budgets") == [0, 1, 2, 4]
        and config.get("evidence_tokens") == 1024,
        "Sai hợp đồng Stage 2",
    )
    for key in ("graph_zip_sha256", "graph_build_signature"):
        require(valid_sha(config[key]), f"Thiếu pin {key}")
    require(re.fullmatch(r"[0-9a-f]{40}", config["encoder_revision"]), "Thiếu revision Jina")
    settings = Stage2Config(**config["ranking"])
    require(
        (settings.max_units, settings.max_docs, settings.max_nodes, settings.max_relations)
        == (20, 10, 15, 10),
        "Trần Stage 2 khác thiết kế Dev",
    )
    return config


def anchor(folder: Path, cohorts: Path, config: dict) -> tuple[dict, list[dict], dict, dict]:
    """Xác minh nguyên bản H1, thứ tự cohort và metadata ảnh trước Stage 2."""
    receipt_path = folder / "receipt.json"
    receipt = load_json(receipt_path)
    role = receipt.get("role")
    require(
        receipt.get("status") == "RUN_COMPLETE"
        and receipt.get("scope") == "H1_NATIVE_QUERY_ONLY"
        and role in DEV_ROLES
        and receipt.get("cohorts_sha256") == file_sha256(cohorts)
        and receipt["index_identity"]["encoder_revision"] == config["encoder_revision"],
        "Cần H1 native hoàn tất trên đúng cohort Dev và encoder",
    )
    for name in ("queries.jsonl", "rankings.jsonl", "evidence.jsonl"):
        require(file_sha256(folder / name) == receipt["artifacts_sha256"][name], f"Lệch H1 {name}")
    queries = read_jsonl(folder / "queries.jsonl")
    rankings = indexed(read_jsonl(folder / "rankings.jsonl"))
    packets = indexed(read_jsonl(folder / "evidence.jsonl"))
    roles = load_dev_roles(cohorts)[role]
    cohort_ids = [r["query_id"] for r in roles]
    require(
        list(indexed(queries)) == list(rankings) == list(packets) == cohort_ids
        and len(queries) == ROLE_CAPS[role] == receipt["queries"],
        "H1 khác tập hoặc thứ tự Dev đã ghim",
    )
    for row, expected in zip(queries, roles, strict=True):
        require(
            set(row) == QUERY_KEYS
            and row["id"] == row["query_id"]
            and row["image"] == row["image_path"]
            and row["image_sha256"] == expected["image_sha256"],
            "Query H1 sai hợp đồng hoặc ảnh khác SHA của cohort",
        )
    return receipt, queries, rankings, packets


def checked_loader(args: argparse.Namespace, config: dict):
    """Ghìm receipt staging, graph, mapping và corpus vào cùng một release."""
    stage = load_json(args.bundle_receipt)
    mapping = load_json(args.mapping_receipt)
    corpus_sha = file_sha256(args.corpus)
    mapping_sha = file_sha256(args.mapping)
    require(
        stage["zip_sha256"] == config["graph_zip_sha256"]
        and stage["build_run_signature"] == config["graph_build_signature"]
        and stage["h1_quote_audit"]["corpus_sha256"] == corpus_sha
        and mapping["corpus_sha256"] == corpus_sha
        and mapping["mapping_sha256"] == mapping_sha
        and mapping["evidence_sha256"] == file_sha256(args.bundle / "graph/kg_evidence.jsonl")
        and mapping["build_run_signature"] == config["graph_build_signature"],
        "Corpus, mapping hoặc bundle sai lineage",
    )
    graph_root = args.bundle / "graph"
    for name, relative in (
        ("graph_build_manifest.json", graph_root / "graph_build_manifest.json"),
        ("vector_manifest.json", args.bundle / "embeddings/vector_manifest.json"),
    ):
        branch = "graph" if relative.parent == graph_root else "embeddings"
        key = f"full_crawl_mkg_gi_v1/{branch}/{name}"
        require(
            file_sha256(relative) == stage["staged_files_sha256"][key], f"Manifest thay đổi: {name}"
        )
    result = load_bundle(args.bundle, read_jsonl(args.mapping))
    require(
        result.vector_manifest["multimodal_encoder_revision"] == config["encoder_revision"]
        and result.graph_manifest["build_run_signature"] == config["graph_build_signature"],
        "Sai revision hoặc signature của bundle đã mở",
    )
    return result


def map_sources(args: argparse.Namespace, config: dict) -> None:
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


def shortlist(row: dict, baseline: dict, corpus: dict, query: dict) -> list[Candidate]:
    """Giữ MaxP document order và phạm vi unit gốc của H1."""
    hits = row["hits"]
    require(isinstance(hits, list) and len(hits) <= 20, "H1 trả vượt 20 unit")
    docs = list(dict.fromkeys(hit["doc_id"] for hit in hits))[:10]
    require(docs == baseline["candidate_doc_ids"], "Thứ tự Top-K bài khác H1")
    result = []
    seen = set()
    for hit in hits:
        uid = hit["id"]
        unit = corpus[uid]
        require(unit["doc_id"] == hit["doc_id"], "H1 có doc_id sai")
        if hit["doc_id"] in docs and uid not in seen:
            require(unit.get("image_sha256") != query["image_sha256"], "H1 lọt ảnh self-match")
            seen.add(uid)
            result.append(Candidate(uid, Scope(hit["doc_id"], str(unit["revision_id"]))))
    return result


def verified_tokenizer(snapshot: Path, config: dict):
    """Mở đúng tokenizer G1 bằng file local ghim checksum."""
    import transformers

    spec = config["tokenizer"]
    require(transformers.__version__ == spec["transformers"], "Sai Transformers của renderer G1")
    require(snapshot.name == spec["revision"], "Sai revision tokenizer G1")
    for name, pin in spec["files"].items():
        path = (snapshot / name).resolve()
        require(
            path.parent == snapshot.resolve() and file_sha256(path) == pin,
            f"Sai tokenizer file {name}",
        )
    return transformers.AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)


def cache_identity(queries: list[dict]) -> str:
    """Ghim question, ảnh và thứ tự vector trên toàn bộ cohort."""
    return fingerprint([{k: row[k] for k in sorted(QUERY_KEYS)} for row in queries])


def read_components(folder: Path, queries: list[dict], config: dict, anchor_sha: str):
    """Mở cache đọc-only và đối chiếu cả hai matrix với query gốc."""
    import numpy as np

    receipt = load_json(folder / "receipt.json")
    require(
        receipt.get("schema_version") == CACHE
        and receipt.get("status") == "RUN_COMPLETE"
        and receipt["query_sha256"] == cache_identity(queries)
        and receipt["h1_receipt_sha256"] == anchor_sha
        and receipt["encoder_revision"] == config["encoder_revision"]
        and is_rtx_pro_6000(receipt.get("gpu"))
        and receipt["profile"] == "H1_NATIVE_BICUBIC512_EXIF_RETRIEVAL_QUERY_COMPONENTS",
        "Cache ảnh/chữ sai query, profile hoặc revision",
    )
    arrays = []
    for name in ("image.npy", "text.npy"):
        path = folder / name
        require(file_sha256(path) == receipt["artifacts_sha256"][name], f"Cache sai SHA {name}")
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        require(
            arr.dtype == np.float32 and arr.shape == (len(queries), config["dimension"]),
            f"Cache sai dtype hoặc shape {name}",
        )
        arrays.append(arr)
    return arrays


def _encoder_inputs(
    *, anchor_sha: str, args: argparse.Namespace, config: Any, queries: Any, receipt: Any,
) -> tuple[int, Any, Any, Any]:
    """Kiểm tra quyết định cấp GPU, thời hạn và phiên bản encoder."""
    release = load_json(args.release)
    limit = release.get("max_gpu_seconds")
    require(
        release.get("schema_version") == "ds201-wiki1421-stage2-encode-release-v1"
        and release.get("decision") == "APPROVED_STAGE2_QUERY_ONLY"
        and isinstance(release.get("reviewer"), str)
        and release["reviewer"].strip()
        and release.get("h1_receipt_sha256") == anchor_sha
        and release.get("role") == receipt["role"]
        and release.get("queries") == len(queries)
        and type(limit) is int
        and 0 < limit <= 900,
        "Thiếu release Stage 2 query-only có trần GPU",
    )
    gpu_name = require_rtx_pro_6000()
    protocol = load_json(args.protocol)
    pins = protocol["h1_native"]
    source = load_json(args.encoder_receipt)
    require(
        file_sha256(args.encoder_receipt) == receipt["source_receipt_sha256"]
        and _index_identity(protocol, source) == receipt["index_identity"]
        and args.encoder.resolve().name == config["encoder_revision"]
        and file_sha256(args.notebook) == pins["notebook_sha256"]
        and file_sha256(args.native / "vcvqa_core.py") == pins["core_sha256"],
        "Nguồn worker, snapshot hoặc receipt encoder sai pin",
    )
    _snapshot_verified(args.encoder.resolve(strict=True), source["encoder_files"])
    _check_hf_cache(args.hf_cache, source["hf_dependencies"])
    return limit, gpu_name, pins, source


def _run_encoder(
    *, args: argparse.Namespace, dataset: Path, env: Any, limit: int, pins: Any, queries: Any,
    root: Path, source: Any, worker: str,
) -> tuple[Any, Any]:
    """Tạo truy vấn native và chạy worker offline trong thời hạn được cấp."""
    program = root / "encode.py"
    program.write_text(component_worker(worker), encoding="utf-8")
    core_path = str(args.native.resolve())
    code = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); "
        "from vcvqa_core import raw_text_vi; from pathlib import Path; "
        "lines = Path(sys.argv[2]).read_text(encoding='utf8').splitlines(); "
        "q = [json.loads(s) for s in lines]; "
        "Path(sys.argv[3]).write_text(json.dumps(raw_text_vi(q,'query')), encoding='utf8')"
    )
    text_path = root / "native-questions.json"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            code,
            core_path,
            str(args.h1_run / "queries.jsonl"),
            str(text_path),
        ],
        env=env,
        check=True,
        stdin=subprocess.DEVNULL,
        timeout=90,
    )
    job = native_query_job(queries, json.loads(text_path.read_bytes()))
    payload = root / "cache"
    job.update(
        tf451_dir=str(args.transformers_dir.resolve(strict=True)),
        transformers_version=pins["transformers"],
        encoder_path=str(args.encoder.resolve()),
        encoder_code_revision=source["hf_dependencies"]["jinaai/jina-clip-implementation"][
            "revision"
        ],
        dataset_root=str(dataset),
        components_out=str(payload),
    )
    job_path = root / "job.json"
    job_path.write_bytes(json_bytes(job))
    subprocess.run(
        [sys.executable, "-B", str(program), str(job_path)],
        env=env,
        check=True,
        stdin=subprocess.DEVNULL,
        timeout=limit,
    )
    return program, payload


def encode(args: argparse.Namespace, config: dict) -> None:
    """Chạy worker Jina offline đã ghim, chỉ khi có release query riêng."""
    receipt, queries, _, _ = anchor(args.h1_run, args.cohorts, config)
    anchor_sha = file_sha256(args.h1_run / "receipt.json")
    limit, gpu_name, pins, source = _encoder_inputs(
        anchor_sha=anchor_sha, args=args, config=config, queries=queries, receipt=receipt,
    )
    dataset = args.dataset.resolve(strict=True)
    paths: dict[Path, str] = {}
    for row in queries:
        path = (dataset / row["image_path"]).resolve(strict=True)
        require(path.is_relative_to(dataset), "Ảnh query thoát dataset")
        if path not in paths:
            paths[path] = file_sha256(path)
        require(paths[path] == row["image_sha256"], "Byte ảnh khác H1")
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_CACHE=str(args.hf_cache.resolve()),
        USE_TF="0",
    )
    _, worker = native_stage(load_json(args.notebook))
    require(not args.out.exists(), "Cần thư mục cache mới")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        root = Path(tmp)
        env["HF_MODULES_CACHE"] = str(root / "hf_modules")
        program, payload = _run_encoder(
            args=args, dataset=dataset, env=env, limit=limit, pins=pins, queries=queries,
            root=root, source=source, worker=worker,
        )
        (payload / "receipt.json").write_bytes(
            json_bytes(
                {
                    "schema_version": CACHE,
                    "status": "RUN_COMPLETE",
                    "profile": "H1_NATIVE_BICUBIC512_EXIF_RETRIEVAL_QUERY_COMPONENTS",
                    "h1_receipt_sha256": anchor_sha,
                    "encoder_revision": config["encoder_revision"],
                    "query_sha256": cache_identity(queries),
                    "release_sha256": file_sha256(args.release),
                    "gpu": gpu_name,
                    "worker_sha256": file_sha256(program),
                    "unique_image_count": len(paths),
                    "artifacts_sha256": {
                        n: file_sha256(payload / n) for n in ("image.npy", "text.npy")
                    },
                }
            )
        )
        read_components(payload, queries, config, anchor_sha)
        payload.rename(args.out)


def routing_policy(path: Path | None, config: dict, identity: dict) -> float | None:
    """Chỉ bật Closed tự động với ngưỡng đã kiểm trên B64 và đúng lineage."""
    if path is None:
        return None
    value = load_json(path)
    threshold = value.get("min_entity_score")
    require(
        value.get("status") == "B64_VALIDATED"
        and value.get("index_identity") == identity
        and value.get("config_sha256") == fingerprint(config)
        and valid_sha(value.get("b64_evaluation_sha256"))
        and type(threshold) in (float, int)
        and -1 <= threshold <= 1,
        "Gate Closed chưa được kiểm trên B64 hoặc khác lineage",
    )
    return float(threshold)


def _index_corpus(args: argparse.Namespace) -> tuple[Any, Any]:
    """Lập tập đoạn cần chặn theo mã băm ảnh truy vấn."""
    corpus = indexed(read_jsonl(args.corpus), "id")
    image_units: dict[str, set[str]] = {}
    for uid, unit in corpus.items():
        if image_sha := unit.get("image_sha256"):
            image_units.setdefault(image_sha, set()).add(uid)
    return corpus, image_units


def _evidence_renderer(args: argparse.Namespace, config: Any) -> Any:
    """Gắn bộ tách token đã kiểm tra vào hàm hiển thị bằng chứng."""
    runner, _, _ = native_modules()
    tokenizer = verified_tokenizer(args.tokenizer, config)
    require(runner.EVIDENCE_TOKENS == config["evidence_tokens"], "Renderer token cap khác protocol")

    def render(passages):
        return render_evidence(runner, tokenizer, passages)
    return render


class _ReplayIndex(NamedTuple):
    """Kho đoạn và chỉ mục đồ thị dùng chung cho toàn bộ truy vấn."""

    bundle: Any
    corpus: dict[str, Any]
    image_units: dict[str, set[str]]


def _rank_queries(
    *, args: argparse.Namespace, index: _ReplayIndex, gate: Any, packets: Any, queries: Any,
    rankings: Any, render: Any, settings: Any, vectors: Any,
) -> tuple[Any, Any]:
    """Chấm từng truy vấn và lưu trạng thái xếp hạng cùng các bằng chứng."""
    bundle, corpus, image_units = index
    results = {name: [] for name in ("B0", "B1", "B2", "B3")}
    traces = []
    for i, query in enumerate(queries):
        started = perf_counter()
        uid = query["query_id"]
        baseline = limit_packet(packets[uid], 4)
        candidates = shortlist(rankings[uid], baseline, corpus, query)
        ranking = bundle.index.select(
            candidates,
            query["question"],
            vectors.entity[i],
            vectors.relation[i],
            config=settings,
            unit_entities=bundle.unit_entities,
            blocked_units=image_units.get(query["image_sha256"], ()),
        )
        ranking_ms = (perf_counter() - started) * 1000
        route = (
            gate is not None and max((seed.cosine for seed in ranking.seeds), default=-1.0) < gate
        )
        ret, trace = packet_variants(
            baseline,
            [c.unit_id for c in candidates],
            ranking,
            corpus,
            bundle.evidence,
            k=args.k,
            render=render,
            closed_route=route,
            query_image_sha256=query["image_sha256"],
        )
        for name, packet in ret.items():
            results[name].append(limit_packet(packet, args.k))
        traces.append(
            {
                "query_id": uid,
                "image_sha256": query["image_sha256"],
                **trace,
                "seeds": [asdict(seed) for seed in ranking.seeds],
                "ranked_relations": [
                    {"id": row.edge.relation_id, "cosine": row.cosine, "score": row.score}
                    for row in ranking.edges
                ],
                "token_counts": {
                    name: render(p["passages"]).evidence_token_count for name, p in ret.items()
                },
                "ranking_ms": ranking_ms,
                "total_ms": (perf_counter() - started) * 1000,
            }
        )
    return results, traces


def _query_vectors(
    args: argparse.Namespace, config: Any, identity: Any, queries: Any,
) -> tuple[str, Any, Any, Any, Any]:
    """Tính vector truy vấn sau khi kiểm định cache."""
    anchor_sha = file_sha256(args.h1_run / "receipt.json")
    image, text = read_components(args.components, queries, config, anchor_sha)
    fusion = dict(config["fusion"])
    settings = Stage2Config(**config["ranking"])
    if args.ablation == "single-query":
        fusion["entity_image_weight"] = fusion["relation_image_weight"]
    if args.ablation == "legacy-entity":
        settings = replace(settings, legacy_entity_bonus=True)
    gate = routing_policy(args.routing_policy, config, identity)
    vectors = fuse_queries(image, text, **fusion)
    return anchor_sha, fusion, settings, gate, vectors


def retrieve(args: argparse.Namespace, config: dict) -> None:
    """Replay CPU dựa trên H1, ma trận A4 đã ghim và cache modality."""
    source_receipt, queries, rankings, packets = anchor(args.h1_run, args.cohorts, config)
    identity = source_receipt["index_identity"]
    require(identity["corpus_sha256"] == file_sha256(args.corpus), "Corpus replay khác H1")
    require(not args.out.exists(), "Cần thư mục kết quả mới")
    require(
        args.ablation == "none" or source_receipt["role"] == "DEV_A96",
        "Chỉ A96 được thay một yếu tố",
    )
    anchor_sha, fusion, settings, gate, vectors = _query_vectors(args, config, identity, queries)
    corpus, image_units = _index_corpus(args)
    bundle = checked_loader(args, config)
    render = _evidence_renderer(args, config)

    results, traces = _rank_queries(
        args=args, index=_ReplayIndex(bundle, corpus, image_units), gate=gate, packets=packets,
        queries=queries, rankings=rankings, render=render, settings=settings, vectors=vectors,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        out = Path(tmp) / "replay"
        out.mkdir()
        files = {
            f"{name}.jsonl": write_lines(out / f"{name}.jsonl", rows)
            for name, rows in results.items()
        }
        files["trace.jsonl"] = write_lines(out / "trace.jsonl", traces)
        (out / "receipt.json").write_bytes(
            json_bytes(
                {
                    "schema_version": STATE,
                    "scope": "STAGE2_DERIVED_DEV_PACKETS",
                    "status": "RUN_COMPLETE",
                    "role": source_receipt["role"],
                    "queries": len(queries),
                    "k": args.k,
                    "h1_receipt_sha256": anchor_sha,
                    "rankings_sha256": source_receipt["artifacts_sha256"]["rankings.jsonl"],
                    "cohorts_sha256": source_receipt["cohorts_sha256"],
                    "index_identity": identity,
                    "config_sha256": fingerprint(config),
                    "graph_zip_sha256": config["graph_zip_sha256"],
                    "mapping_sha256": file_sha256(args.mapping),
                    "vector_cache_receipt_sha256": file_sha256(args.components / "receipt.json"),
                    "renderer_sha256": NATIVE_PINS["run_vqa"],
                    "tokenizer_identity_sha256": fingerprint(config["tokenizer"]),
                    "ranking": asdict(settings),
                    "fusion": fusion,
                    "ablation": args.ablation,
                    "routing_policy_sha256": file_sha256(args.routing_policy)
                    if args.routing_policy
                    else None,
                    "artifacts_sha256": files,
                }
            )
        )
        out.rename(args.out)


def parser() -> argparse.ArgumentParser:
    """Định nghĩa giao diện CPU preflight/replay và Jina query-only cache."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=ROOT / "configs/wiki1421-stage2.json")
    commands = cli.add_subparsers(dest="operation", required=True)
    e = commands.add_parser("encode")
    r = commands.add_parser("retrieve")
    p = commands.add_parser("preflight")
    m = commands.add_parser("map-provenance")
    for name in ("bundle", "bundle-receipt", "corpus", "sections", "graph-units", "out"):
        m.add_argument(f"--{name}", type=Path, required=True)
    for command in (r, p):
        for name in ("bundle", "bundle-receipt", "mapping", "mapping-receipt", "corpus"):
            command.add_argument(f"--{name}", type=Path, required=True)
    for command in (r, e):
        for name in ("h1-run", "cohorts", "out"):
            command.add_argument(f"--{name}", type=Path, required=True)
    for name in (
        "dataset",
        "release",
        "encoder",
        "encoder-receipt",
        "notebook",
        "native",
        "hf-cache",
        "transformers-dir",
    ):
        e.add_argument(f"--{name}", type=Path, required=True)
    e.add_argument("--protocol", type=Path, default=ROOT / "configs/pangea-rag-continuation.json")
    r.add_argument("--components", type=Path, required=True)
    r.add_argument("--tokenizer", type=Path, required=True)
    r.add_argument("--k", type=int, choices=(0, 1, 2, 4), required=True)
    r.add_argument("--ablation", choices=("none", "single-query", "legacy-entity"), default="none")
    r.add_argument("--routing-policy", type=Path)
    return cli


def main() -> int:
    """Điều phối các bước đã khóa và báo lỗi fail-closed."""
    args = parser().parse_args()
    try:
        config = stage_config(args.config)
        if args.operation == "map-provenance":
            map_sources(args, config)
        elif args.operation == "preflight":
            bundle = checked_loader(args, config)
            print(
                json.dumps(
                    {"status": "STAGE2_BUNDLE_CPU_CHECKED", "evidence_ids": len(bundle.evidence)}
                )
            )
        elif args.operation == "encode":
            encode(args, config)
        else:
            retrieve(args, config)
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Dừng: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
