"""Xuất evidence Train/Dev bằng H1 native, chỉ encode các query được duyệt."""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from build_pangea_image_lineage import image_path, sha256

_HEX = re.compile(r"[0-9a-f]{64}\Z")
_REVISION = re.compile(r"[0-9a-f]{40}\Z")
_FUNCTIONS = {"build_fast_bm25_index", "run_fast_bm25", "fast_dense_rank_gpu"}
_FILTER = "H1_EXACT_SHA_SELF_MATCH_NATIVE_PACKET"
_PARTNER_FILTER = "wiki1421-h1-filter-receipt-v1"
_PARTNER_ROW_MAP = "wiki1421-row-map-v1"
_ORIGINAL = "ORIGINAL_H1"
_RECONSTRUCTED = "RECONSTRUCTED_D2"
_DEPENDENCY_FILES = {
    "jinaai/jina-clip-implementation": {
        "configuration_clip.py",
        "eva_model.py",
        "hf_model.py",
        "modeling_clip.py",
        "processing_clip.py",
        "rope_embeddings.py",
        "transform.py",
    },
    "jinaai/xlm-roberta-flash-implementation": {
        "block.py",
        "configuration_xlm_roberta.py",
        "embedding.py",
        "mha.py",
        "mlp.py",
        "modeling_lora.py",
        "modeling_xlm_roberta.py",
        "rotary.py",
        "stochastic_depth.py",
        "xlm_padding.py",
    },
    "jinaai/jina-embeddings-v3": {
        "config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    },
}
_INDEX_KEYS = ("index_sha256", "row_map_sha256", "filter_sha256", "encoder_revision")


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _unique(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    result = {row[key]: row for row in rows}
    if len(result) != len(rows) or any(not isinstance(k, str) or not k for k in result):
        raise ValueError(f"Khóa {key} rỗng hoặc lặp")
    return result


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        if isinstance(value, list):
            for row in value:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")


def _checked_sha(path: Path, expected: str) -> None:
    if not isinstance(expected, str) or not _HEX.fullmatch(expected) or sha256(path) != expected:
        raise ValueError(f"Thiếu pin hoặc sai SHA-256: {path.name}")


def native_stage(notebook: dict[str, Any]) -> tuple[ast.Module, str]:
    """Lấy đúng các hàm H1 và tạo worker chỉ encode query từ notebook đã ghim."""
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if cell.get("cell_type") != "code" or "JINA_WORKER_CODE =" not in source:
            continue
        tree = ast.parse(source)
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in _FUNCTIONS]
        matches = [
            n.value
            for n in tree.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "JINA_WORKER_CODE" for t in n.targets)
        ]
        if {n.name for n in nodes} != _FUNCTIONS or len(nodes) != 3 or len(matches) != 1:
            raise ValueError("Notebook thiếu helper H1 đúng revision")
        return ast.Module(body=nodes, type_ignores=[]), query_only_worker(
            ast.literal_eval(matches[0])
        )
    raise ValueError("Không thấy cell H1 trong notebook đã ghim")


def query_only_worker(source: str) -> str:
    """Giữ encode ảnh/chữ của H1; bỏ nhánh dựng index và ghim model local."""
    tree = ast.parse(source)
    main = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"), None)
    if main is None:
        raise ValueError("Worker native thiếu main")
    corpus_assignment = next(
        (
            n
            for n in main.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "c_out" for t in n.targets)
        ),
        None,
    )
    corpus_build = next(
        (
            n
            for n in main.body
            if isinstance(n, ast.If) and ast.unparse(n.test) == "not c_out.is_file()"
        ),
        None,
    )
    loads = [
        n
        for n in ast.walk(main)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "AutoModel.from_pretrained"
    ]
    if corpus_assignment is None or corpus_build is None or len(loads) != 1:
        raise ValueError("Worker thay đổi cấu trúc dựng index hoặc nạp encoder")
    main.body = [n for n in main.body if n is not corpus_assignment and n is not corpus_build]
    loader = loads[0]
    if not loader.args or ast.literal_eval(loader.args[0]) != "jinaai/jina-clip-v2":
        raise ValueError("Encoder notebook khác Jina-CLIP v2")
    loader.args[0] = ast.parse('job["encoder_path"]', mode="eval").body
    loader.keywords.append(ast.keyword(arg="local_files_only", value=ast.Constant(value=True)))
    loader.keywords.append(
        ast.keyword(
            arg="code_revision",
            value=ast.parse('job.get("encoder_code_revision")', mode="eval").body,
        )
    )
    main.body.insert(
        0,
        ast.parse(
            'if transformers.__version__ != job["transformers_version"]:\n'
            '    raise RuntimeError("Transformers khác runtime H1 đã ghim")'
        ).body[0],
    )
    return ast.unparse(tree) + "\n"


def select_queries(args: argparse.Namespace, protocol: dict, receipt: dict) -> list[dict]:
    """Chỉ nối ảnh và câu hỏi từ manifest A2; sidecar huấn luyện không đi vào H1."""
    _checked_sha(args.queries, protocol["queries_sha256"])
    _checked_sha(args.splits, protocol["splits_sha256"])
    _checked_sha(args.cohorts, receipt["cohorts_sha256"])
    _checked_sha(args.selection, receipt["selection_sha256"])
    cohorts = _json(args.cohorts)
    if cohorts.get("schema_version") != "ds201-pangea-rag-cohorts-v1":
        raise ValueError("Cohorts sai schema")
    if args.role in cohorts.get("blockers", []) or (
        args.role == "DEV_CONFIRM96"
        and cohorts.get("historical_exposure_status") != "COMPLETE_WITNESS"
    ):
        raise ValueError(f"Cohort chưa qua gate: {args.role}")
    selected = _json(args.selection)
    if not isinstance(selected, list) or not selected or len(selected) != len(set(selected)):
        raise ValueError("Selection phải chứa danh sách ID duy nhất có thứ tự")
    cap = receipt["max_queries"]
    if type(cap) is not int or cap <= 0 or len(selected) > cap:
        raise ValueError("Vượt trần query đã duyệt")
    allowed = _unique(cohorts["cohorts"][args.role], "query_id")
    split = "train" if args.role == "TRAIN_ELIGIBLE" else "validation"
    membership = set(_json(args.splits)["query_ids"][split])
    if not set(selected) <= allowed.keys() & membership:
        raise ValueError("Selection vượt cohort hoặc chứa query ngoài Train/Dev")
    rows = _unique(_jsonl(args.queries), "query_id")
    result, read_images = [], {}
    root = args.dataset.resolve(strict=True)
    for qid in selected:
        row, group = rows[qid], allowed[qid]
        relative = row["image_path"]
        expected = group["image_sha256"]
        if relative not in read_images:
            read_images[relative] = sha256(image_path(root, relative))
        if read_images[relative] != expected:
            raise ValueError(f"Ảnh khác SHA đã đóng băng: {qid}")
        result.append(
            {
                "id": qid,
                "query_id": qid,
                "question": row["question"],
                "image": relative,
                "image_path": relative,
                "image_sha256": expected,
            }
        )
    return result


def _snapshot_verified(snapshot: Path, files: dict[str, str]) -> None:
    if not isinstance(files, dict) or "config.json" not in files:
        raise ValueError("Snapshot encoder thiếu manifest tệp")
    observed = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()}
    if observed != set(files) or not any(f.endswith((".safetensors", ".bin")) for f in files):
        raise ValueError("Tập tệp snapshot encoder không khớp manifest")
    for name, digest in files.items():
        _checked_sha(snapshot / name, digest)


def _index_identity(protocol: dict, receipt: dict) -> dict[str, str]:
    return {"corpus_sha256": protocol["corpus_sha256"]} | {k: receipt[k] for k in _INDEX_KEYS}


def _sha_indices(corpus: list[dict]) -> dict[str, list[int]]:
    result: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(corpus):
        if row.get("image_sha256"):
            result[row["image_sha256"]].append(i)
    return dict(result)


def _check_row_map(corpus: list[dict], row_map: Any, protocol: dict) -> None:
    ordered_ids = list(_unique(corpus, "id"))
    cfg = protocol["h1_native"]
    if (
        len(corpus) != cfg["corpus_rows"]
        or len({r["doc_id"] for r in corpus}) != cfg["corpus_docs"]
    ):
        raise ValueError("Kích thước corpus khác H1 đã ghim")
    if isinstance(row_map, list) and row_map == ordered_ids:
        return
    if (
        not isinstance(row_map, dict)
        or row_map.get("schema") != _PARTNER_ROW_MAP
        or row_map.get("release_id") != protocol["wiki_release"]
        or row_map.get("corpus_sha256") != protocol["corpus_sha256"]
        or row_map.get("total_rows") != len(corpus)
        or row_map.get("total_documents") != cfg["corpus_docs"]
        or row_map.get("unit_ids_in_row_order") != ordered_ids
        or not isinstance(row_map.get("rows"), list)
        or len(row_map["rows"]) != len(corpus)
    ):
        raise ValueError("Row map không khớp thứ tự corpus H1")
    for i, (row, decoded) in enumerate(zip(corpus, row_map["rows"], strict=True)):
        expected = {key: row.get(key) for key in ("doc_id", "image", "image_sha256")}
        expected.update(row=i, unit_id=row["id"])
        if decoded != expected or type(decoded["row"]) is not int:
            raise ValueError(f"Row map sai định danh hoặc metadata tại hàng {i}")


def _check_filter(corpus: list[dict], metadata: Any, protocol: dict, receipt: dict) -> str:
    provenance = receipt.get("index_provenance", _ORIGINAL)
    if not isinstance(metadata, dict):
        raise ValueError("Receipt bộ lọc cần là một JSON object")
    if metadata.get("filter_id") == _FILTER and provenance == _ORIGINAL:
        return provenance
    if metadata.get("schema") != _PARTNER_FILTER or provenance != _RECONSTRUCTED:
        raise ValueError("Receipt bộ lọc thiếu schema hoặc lineage của index")
    policy = metadata["filter_policy"]
    mask = _sha_indices(corpus)
    if (
        metadata["corpus"]["sha256"] != protocol["corpus_sha256"]
        or metadata["corpus"]["release_id"] != protocol["wiki_release"]
        or metadata["corpus"]["units"] != len(corpus)
        or metadata["index"]["sha256"] != receipt["index_sha256"]
        or metadata["row_map"]["sha256"] != receipt["row_map_sha256"]
        or metadata["row_map"]["total_rows"] != len(corpus)
        or metadata["index"]["shape"] != [len(corpus), protocol["h1_native"]["vector_dimension"]]
        or metadata["index"]["dtype"] != "float32"
        or policy.get("exclude_exact_self_match") is not True
        or policy.get("corpus_sha256_to_row_indices") != mask
    ):
        raise ValueError("Receipt bộ lọc khác corpus, index, row map hoặc mask SHA thực")
    return provenance


def _check_hf_cache(cache: Path | None, dependencies: dict) -> None:
    if (
        cache is None
        or not isinstance(dependencies, dict)
        or set(dependencies) != set(_DEPENDENCY_FILES)
    ):
        raise ValueError("Thiếu HF cache và inventory mã transitive của Jina")
    root = cache.resolve(strict=True)
    for repo, required in _DEPENDENCY_FILES.items():
        spec = dependencies[repo]
        revision = spec["revision"]
        files = spec["files"]
        base = root / ("models--" + repo.replace("/", "--"))
        if (
            not isinstance(revision, str)
            or not _REVISION.fullmatch(revision)
            or not isinstance(files, dict)
            or not required <= files.keys()
        ):
            raise ValueError(f"Revision hoặc inventory HF chưa đủ cho {repo}")
        if (base / "refs" / "main").read_text(encoding="utf-8").strip() != revision:
            raise ValueError(f"HF cache refs/main không trỏ phiên bản đã ghim của {repo}")
        for name, digest in files.items():
            path = base / "snapshots" / revision / name
            if not path.resolve(strict=True).is_relative_to(base):
                raise ValueError(f"Tệp HF cache trỏ ra ngoài repo {repo}")
            _checked_sha(path, digest)


def _read_index(path: Path, rows: int, dimension: int, *, normalized: bool = False) -> Any:
    """Xác minh shape, dtype và giá trị hữu hạn trên CPU trước khi khởi động worker."""
    import numpy as np

    vectors = np.load(path, mmap_mode="r", allow_pickle=False)
    if vectors.shape != (rows, dimension) or vectors.dtype != np.float32:
        raise ValueError("Hình dạng hoặc dtype của corpus vectors không khớp")
    if not np.isfinite(vectors).all():
        raise ValueError("Corpus vectors có NaN/Inf")
    if normalized and not np.allclose(np.einsum("ij,ij->i", vectors, vectors), 1.0, atol=1e-4):
        raise ValueError("Corpus vectors dựng lại không đạt chuẩn hóa L2")
    return vectors


def _check_compute_release(
    args: argparse.Namespace, protocol: dict, receipt: dict, provenance: str
) -> None:
    if receipt.get("compute_release") != "APPROVED_H1_QUERY_ONLY":
        raise ValueError("Chưa có release compute H1")
    if provenance == _ORIGINAL:
        return
    if args.index_approval is None or args.index_witness is None:
        raise ValueError("Index dựng lại cần phê duyệt riêng và witness preflight trước khi encode")
    _checked_sha(args.index_approval, receipt["index_approval_sha256"])
    approval = _json(args.index_approval)
    _checked_sha(args.index_witness, approval["reproduction_witness_sha256"])
    witness = _json(args.index_witness)
    identity = _index_identity(protocol, receipt)
    if (
        approval.get("schema_version") != "ds201-h1-derived-index-review-v1"
        or approval.get("decision") != "FROZEN_DERIVED_INDEX_REVIEWED"
        or approval.get("scope") != "H1_TRAIN_DEV_PROSPECTIVE"
        or approval.get("index_identity") != identity
        or not isinstance(approval.get("reviewer"), str)
        or not approval["reviewer"].strip()
        or witness.get("status") != "INPUTS_CHECKED_NO_GPU"
        or witness.get("scope") != "H1_NATIVE_QUERY_ONLY"
        or witness.get("index_provenance") != _RECONSTRUCTED
        or witness.get("index_identity") != identity
    ):
        raise ValueError("Phê duyệt index dựng lại chưa đúng phạm vi hoặc SHA lineage")


def check_inputs(
    args: argparse.Namespace, protocol: dict, receipt: dict
) -> tuple[list[dict], Any, str]:
    cfg = protocol["h1_native"]
    for path, key in (
        (args.notebook, "notebook_sha256"),
        (args.native / "vcvqa_core.py", "core_sha256"),
        (args.native / "vcvqa_eval_and_rag.py", "eval_rag_sha256"),
    ):
        _checked_sha(path, cfg[key])
    _checked_sha(args.corpus, protocol["corpus_sha256"])
    for path, key in (
        (args.index, "index_sha256"),
        (args.row_map, "row_map_sha256"),
        (args.filter_receipt, "filter_sha256"),
    ):
        _checked_sha(path, receipt[key])
        if cfg.get(key) is not None and cfg[key] != receipt[key]:
            raise ValueError(f"Receipt {key} khác protocol")
    corpus = _jsonl(args.corpus)
    provenance = _check_filter(corpus, _json(args.filter_receipt), protocol, receipt)
    if (
        receipt.get("scope") != "H1_NATIVE_QUERY_ONLY"
        or (provenance == _ORIGINAL and receipt.get("index_lineage_verified") is not True)
        or not _REVISION.fullmatch(str(receipt.get("encoder_revision", "")))
        or not receipt.get("lineage_witness")
        or (cfg.get("revision") is not None and cfg["revision"] != receipt["encoder_revision"])
    ):
        raise ValueError("Chưa xác minh encoder/processor đúng lineage của H1 index")
    _check_row_map(corpus, _json(args.row_map), protocol)
    _snapshot_verified(args.encoder.resolve(strict=True), receipt["encoder_files"])
    if provenance == _RECONSTRUCTED:
        required_encoder_files = {
            "model.safetensors",
            "preprocessor_config.json",
            "tokenizer.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
        }
        if not required_encoder_files <= receipt["encoder_files"].keys():
            raise ValueError("Snapshot Jina thiếu trọng số hoặc thành phần tokenizer/processor")
        _check_hf_cache(args.hf_cache, receipt["hf_dependencies"])
        if not (args.transformers_dir / "transformers" / "__init__.py").is_file():
            raise ValueError("Thiếu thư mục overlay Transformers 4.51.3 cho H1")
    vectors = _read_index(
        args.index, len(corpus), cfg["vector_dimension"], normalized=provenance == _RECONSTRUCTED
    )
    return corpus, vectors, provenance


def _native_modules(
    args: argparse.Namespace, corpus: Any, protocol: Any,
) -> tuple[Any, Any, Any, Any, str, Any, Any]:
    """Chỉ nạp hai mô-đun từ thư mục native đã ghim."""
    cfg, parameters = protocol["h1_native"], protocol["inference_reference"]
    by_unit = _unique(corpus, "id")
    helpers, worker = native_stage(_json(args.notebook))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    sys.path.insert(0, str(args.native.resolve()))
    core = importlib.import_module("vcvqa_core")
    fusion = importlib.import_module("vcvqa_eval_and_rag")
    for module in (core, fusion):
        if Path(module.__file__).resolve().parent != args.native.resolve():
            raise ValueError("Module H1 được nạp từ ngoài thư mục đã ghim")
    return cfg, parameters, by_unit, helpers, worker, core, fusion


def _encode_queries(
    *, args: argparse.Namespace, cfg: Any, core: Any, corpus_vecs: Any, np: Any, queries: Any,
    receipt: Any, remaining: Any, worker: str,
) -> Any:
    """Mã hóa mỗi ảnh một lần và kiểm kích thước ma trận truy vấn."""
    unique_imgs = list(dict.fromkeys(q["image_path"] for q in queries))
    positions = {name: position for position, name in enumerate(unique_imgs)}
    questions = core.raw_text_vi(queries, "query")
    output_vecs = args.out / "query_vectors.npy"
    worker_path = args.out / "h1_query_only_worker.py"
    with worker_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(worker)
    real_worker = {
        "tf451_dir": str(args.transformers_dir.resolve(strict=True)),
        "transformers_version": cfg["transformers"],
        "encoder_path": str(args.encoder.resolve()),
        "dataset_root": str(args.dataset.resolve()),
        "query_texts": questions,
        "unique_image_paths": unique_imgs,
        "query_to_unique_idx": [positions[q["image_path"]] for q in queries],
        "query_is_generic": [core.is_generic_question_vi(q) for q in questions],
        "alpha": 0.70,
        "query_vec_out": str(output_vecs.resolve()),
    }
    env = None
    if receipt.get("index_provenance") == _RECONSTRUCTED:
        cache = args.hf_cache.resolve(strict=True)
        real_worker["encoder_code_revision"] = receipt["hf_dependencies"][
            "jinaai/jina-clip-implementation"
        ]["revision"]
        env = os.environ | {
            "HF_HUB_CACHE": str(cache),
            "TRANSFORMERS_CACHE": str(cache),
            "HF_MODULES_CACHE": str((args.out / "hf_modules").resolve()),
        }
    _write(args.out / "query_job.json", real_worker)
    subprocess.run(
        [sys.executable, "-B", str(worker_path), str(args.out / "query_job.json")],
        check=True,
        env=env,
        timeout=remaining(),
    )
    query_vecs = np.load(output_vecs, allow_pickle=False)
    if (
        query_vecs.shape != (len(queries), corpus_vecs.shape[1])
        or not np.isfinite(query_vecs).all()
    ):
        raise ValueError("Query vectors lệch shape hoặc có NaN/Inf")
    return query_vecs


def _export_rankings(
    *, args: argparse.Namespace, bm25: Any, by_unit: Any, core: Any, dense: Any, fusion: Any,
    parameters: Any, queries: Any, top: int,
) -> None:
    """Hợp nhất thứ hạng theo loại câu hỏi và lưu cả hai kênh."""
    rankings, components = [], []
    for q, sparse_ranks, dense_ranks in zip(queries, bm25, dense, strict=True):
        generic = core.is_generic_question_vi(q["question"])
        weight = parameters["w_bm25_generic" if generic else "w_bm25_entity"]
        hits = fusion.reciprocal_rank_fusion(
            [sparse_ranks, dense_ranks],
            weights=[weight, parameters["w_jina"]],
            rrf_k=parameters["rrf_k"],
            top_k=top,
        )
        rankings.append({"query_id": q["query_id"], "hits": hits})
        components.append(
            {
                "query_id": q["query_id"],
                "bm25": sparse_ranks,
                "jina": dense_ranks,
                "h1_generic": bool(generic),
            }
        )
    rk = _unique(rankings, "query_id")
    evidence = fusion.export_flatten_evidence_packets(
        list(rk),
        rk,
        by_unit,
        passage_limit=parameters["max_evidence_passages"],
        max_candidate_docs=parameters["h1_max_candidate_docs"],
    )
    for name, output in (
        ("rankings.jsonl", rankings),
        ("components.jsonl", components),
        ("evidence.jsonl", evidence),
    ):
        _write(args.out / name, output)


def _rank_channels(
    *, args: argparse.Namespace, core: Any, corpus: Any, corpus_vecs: Any, helpers: str,
    parameters: Any, queries: Any, query_vecs: Any, remaining: Any, torch: Any,
) -> tuple[Any, Any, int]:
    """Duy trì thứ tự BM25 và Jina cùng trần thời gian."""
    import numpy as np

    by_sha = _sha_indices(corpus)
    scope = {
        "np": np,
        "math": math,
        "Counter": Counter,
        "torch": torch,
        "WIKI_CORPUS": corpus,
        "SHA_TO_CORPUS_IDX": {k: np.asarray(v, dtype=np.int32) for k, v in by_sha.items()},
        "raw_text_vi": core.raw_text_vi,
        "VietnameseBM25Retriever": core.VietnameseBM25Retriever,
    }
    exec(compile(helpers, str(args.notebook), "exec"), scope)
    top = parameters["h1_candidate_units"]
    bm25 = scope["run_fast_bm25"](*scope["build_fast_bm25_index"](corpus), queries, top_k=top)
    remaining()
    dense = scope["fast_dense_rank_gpu"](corpus_vecs, query_vecs, queries, top_k=top)
    remaining()
    return bm25, dense, top


def run_native(
    args: argparse.Namespace,
    protocol: dict,
    receipt: dict,
    queries: list[dict],
    corpus: list[dict],
    corpus_vecs: Any,
) -> float:
    """Dùng helper native cho cả hai nhánh điểm, RRF và đóng gói evidence."""
    import numpy as np
    import torch

    if receipt.get("compute_release") != "APPROVED_H1_QUERY_ONLY" or not torch.cuda.is_available():
        raise ValueError("Cần release compute H1 và runtime CUDA trước khi chạy")
    max_seconds = receipt["max_gpu_seconds"]
    if (
        not str(receipt.get("reviewer", "")).strip()
        or type(max_seconds) is not int
        or max_seconds <= 0
    ):
        raise ValueError("Release H1 thiếu người duyệt hoặc trần thời gian dương")
    started = time.monotonic()

    def remaining() -> float:
        seconds = max_seconds - (time.monotonic() - started)
        if seconds <= 0:
            raise ValueError("Hết ngân sách thời gian H1")
        return seconds

    cfg, parameters, by_unit, helpers, worker, core, fusion = _native_modules(args, corpus, protocol)
    query_vecs = _encode_queries(
        args=args, cfg=cfg, core=core, corpus_vecs=corpus_vecs, np=np, queries=queries,
        receipt=receipt, remaining=remaining, worker=worker,
    )
    bm25, dense, top = _rank_channels(
        args=args, core=core, corpus=corpus, corpus_vecs=corpus_vecs, helpers=helpers,
        parameters=parameters, queries=queries, query_vecs=query_vecs, remaining=remaining,
        torch=torch,
    )
    _export_rankings(
        args=args, bm25=bm25, by_unit=by_unit, core=core, dense=dense, fusion=fusion,
        parameters=parameters, queries=queries, top=top,
    )
    return time.monotonic() - started


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run"))
    parser.add_argument(
        "--role",
        required=True,
        choices=("DEV_A96", "DEV_B64", "DEV_PROMPT32", "DEV_CONFIRM96", "TRAIN_ELIGIBLE"),
    )
    for name in (
        "protocol",
        "receipt",
        "notebook",
        "native",
        "queries",
        "splits",
        "cohorts",
        "selection",
        "dataset",
        "corpus",
        "index",
        "row-map",
        "filter-receipt",
        "encoder",
        "transformers-dir",
        "out",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--index-approval", type=Path)
    parser.add_argument("--index-witness", type=Path)
    parser.add_argument("--hf-cache", type=Path)
    args = parser.parse_args()
    try:
        protocol, receipt = _json(args.protocol), _json(args.receipt)
        corpus, corpus_vecs, provenance = check_inputs(args, protocol, receipt)
        queries = select_queries(args, protocol, receipt)
        native_stage(_json(args.notebook))
        if args.action == "run":
            _check_compute_release(args, protocol, receipt, provenance)
        args.out.mkdir(parents=True, exist_ok=False)
        _write(args.out / "queries.jsonl", queries)
        duration = (
            run_native(args, protocol, receipt, queries, corpus, corpus_vecs)
            if args.action == "run"
            else None
        )
        artifact_names = ["queries.jsonl"]
        if args.action == "run":
            artifact_names += [
                "query_vectors.npy",
                "rankings.jsonl",
                "components.jsonl",
                "evidence.jsonl",
            ]
        _write(
            args.out / "receipt.json",
            {
                "status": "RUN_COMPLETE" if args.action == "run" else "INPUTS_CHECKED_NO_GPU",
                "scope": "H1_NATIVE_QUERY_ONLY",
                "role": args.role,
                "queries": len(queries),
                "runtime_seconds": duration,
                "cohorts_sha256": sha256(args.cohorts),
                "source_receipt_sha256": sha256(args.receipt),
                "index_identity": _index_identity(protocol, receipt),
                "index_provenance": provenance,
                "index_review_sha256": (
                    receipt["index_approval_sha256"]
                    if args.action == "run" and provenance == _RECONSTRUCTED
                    else None
                ),
                "artifacts_sha256": {name: sha256(args.out / name) for name in artifact_names},
            },
        )
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"H1 query only: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
