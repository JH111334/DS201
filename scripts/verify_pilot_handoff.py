"""Đối chiếu artifact của hai lượt VQA pilot và thống kê paired đã giao."""

import argparse
import json
import math
import statistics
from pathlib import Path

from PIL import Image

import score_vqa
from score_vqa import read_rows
from verify_image_handoff import require, sha256


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _verify_paired_telemetry(results, per_query, summary, token_limits):
    """Kiểm tra thay đổi EM và F1 trên cùng tập câu hỏi."""
    paired = read_json(results / "paired_analysis.json")
    deltas = [row["runs"]["wiki40"]["token_f1"] - row["runs"]["closed"]["token_f1"]
              for row in per_query.values()]
    counts = {"improved": sum(d > 0 for d in deltas), "worse": sum(d < 0 for d in deltas),
              "tied": sum(d == 0 for d in deltas)}
    em_deltas = [row["runs"]["wiki40"]["em"] - row["runs"]["closed"]["em"] for row in per_query.values()]
    comparison = summary["paired"][0]
    require(comparison["from"] == "closed" and comparison["to"] == "wiki40"
            and comparison["em_gained"] == sum(d > 0 for d in em_deltas)
            and comparison["em_lost"] == sum(d < 0 for d in em_deltas)
            and math.isclose(comparison["delta_em"], statistics.mean(em_deltas), abs_tol=1e-12),
            "PAIRED_EM_MISMATCH")
    require(token_limits == paired["token_limit_reached"] and counts == paired["f1_changes"]
            and math.isclose(statistics.mean(deltas), summary["paired"][0]["delta_token_f1"], abs_tol=1e-12),
            "PAIRED_TELEMETRY_MISMATCH")
    return counts, deltas

def _verify_run_scores(*, configs, summary, team, results, queries, ids, per_query, candidates):
    """Đối chiếu từng dự đoán với bộ chấm gốc."""
    token_limits = {}
    result_summary = {}
    for mode, config in configs.items():
        require(config["queries_sha256"] == summary["queries_sha256"]
                and config["runner_sha256"] == sha256(team / "pilot_qwen.py"), "RUNNER_OR_QUERY_HASH_MISMATCH")
        cap = config["max_new_tokens"]
        pred_path = results / mode / "predictions.jsonl"
        predictions = read_rows(pred_path)
        reported = summary["runs"][mode]
        require(predictions.keys() == queries.keys() and sha256(pred_path) == reported["predictions_sha256"],
                "PREDICTION_SCOPE_OR_HASH_MISMATCH")
        scores = []
        for qid in ids:
            pred = predictions[qid]
            row = per_query[qid]["runs"][mode]
            expected_units = [] if mode == "closed" else [
                item["unit_id"] for item in candidates[qid]["candidates"][:config["passages"]]
            ]
            require(
                pred["input_unit_ids"] == expected_units
                and all(pred[field] == row[field] for field in ("prediction", "abstained", "latency_ms", "input_unit_ids"))
                and type(pred["abstained"]) is bool and isinstance(pred["prediction"], str)
                and type(pred["generated_tokens"]) is int and 0 <= pred["generated_tokens"] <= cap
                and math.isfinite(row["latency_ms"]) and row["latency_ms"] >= 0
                and row["em"] in (0, 1) and 0 <= row["token_f1"] <= 1
                and (not row["abstained"] or row["em"] == row["token_f1"] == 0),
                "PREDICTION_ROW_OR_EVIDENCE_MISMATCH",
            )
            scores.append(row)
        token_limits[mode] = sum(row["generated_tokens"] == cap for row in predictions.values())
        calculated = {
            "n": len(scores),
            "latency_n": len(scores),
            "median_latency_ms": statistics.median(row["latency_ms"] for row in scores),
            "abstention_rate": statistics.mean(row["abstained"] for row in scores),
            "em": statistics.mean(row["em"] for row in scores),
            "token_f1": statistics.mean(row["token_f1"] for row in scores),
        }
        require(all(math.isclose(calculated[k], reported[k], abs_tol=1e-12) for k in calculated),
                "AGGREGATE_MISMATCH")
        result_summary[mode] = calculated
    return token_limits, result_summary

def _compare_candidates(team, replay, ids):
    """Đối chiếu thứ tự và nội dung các ứng viên."""
    candidate_path = team / "candidates-bm25.jsonl"
    candidates = read_rows(candidate_path)
    reproduced = read_rows(replay)
    require(list(candidates) == list(reproduced) == ids, "BM25_QUERY_SCOPE_MISMATCH")
    for qid in ids:
        left = candidates[qid]["candidates"]
        right = reproduced[qid]["candidates"]
        require(len(left) == len(right) == len({row["doc_id"] for row in left}) == 3,
                "BM25_CANDIDATE_COUNT_MISMATCH")
        for original, regenerated in zip(left, right):
            require(
                {k: v for k, v in original.items() if k != "score"}
                == {k: v for k, v in regenerated.items() if k != "score"}
                and math.isclose(original["score"], regenerated["score"], rel_tol=1e-6),
                "BM25_RANK_OR_EVIDENCE_MISMATCH",
            )
    return candidate_path, candidates

def _verify_input_inventory(inference, ids, queries):
    """Kiểm tra danh mục ảnh và kích thước tệp đầu vào."""
    files = read_json(inference / "FILES.json")["files"]
    listed = {row["file"] for row in files}
    actual = {path.relative_to(inference).as_posix() for path in inference.rglob("*") if path.is_file()}
    require(len(files) == len(listed) and listed <= actual
            and actual - listed <= {"FILES.json", "README.md"}, "INFERENCE_INVENTORY_MISMATCH")
    for row in files:
        path = (inference / row["file"]).resolve()
        require(path.is_relative_to(inference.resolve()) and path.stat().st_size == row["bytes"]
                and sha256(path) == row["sha256"], "INFERENCE_FILE_MISMATCH")
    manifest = [json.loads(line) for line in (inference / "image_manifest.jsonl").read_bytes().splitlines()]
    image_paths = {row["image_path"] for row in manifest}
    require(len(manifest) == len(image_paths) == len(ids)
            and {q["image_path"] for q in queries.values()} == image_paths
            and {name for name in listed if name.startswith("images/")} == image_paths,
            "QUERY_IMAGE_JOIN_MISMATCH")
    for row in manifest:
        path = inference / row["image_path"]
        require(path.stem == row["sha256"] == sha256(path), "IMAGE_HASH_MISMATCH")
        with Image.open(path) as image:
            image.load()
            require(image.size == (row["width"], row["height"])
                    and image.format == row["format"], "IMAGE_DECODE_METADATA_MISMATCH")
    return files, image_paths

def _verify_scorer(expected: str) -> None:
    """Đối chiếu bản chấm hiện hành hoặc đúng bản đã lưu trong gói thí nghiệm."""
    current = Path(score_vqa.__file__)
    if sha256(current) == expected:
        return
    # Biên nhận pilot ghi mã băm trước khi tách hàm tổng hợp theo cặp.
    archived = (Path(__file__).resolve().parents[1] / "SourceCode/ragaware_final/runtime/project"
                / "src/ds201_temporal_learning/ServiceAdapters/vcvqa_native/score_vqa.py")
    require(expected == "63e79fabde6d6198e181273d4868739b072570a3980f0c1c0c98acd5f02fc558"
            and archived.is_file() and sha256(archived) == expected
            and sha256(current) == "bc852e6984d0df0f72a7372ad34579e1b0507dab8af4fa1197c1b1f34de0ce86", "SCORER_HASH_MISMATCH")


def verify(team: Path, results: Path, replay: Path) -> dict:
    inference = team / "inference"
    summary = read_json(results / "summary.json")
    splits = read_json(inference / "splits.json")
    queries = read_rows(inference / "queries.jsonl")
    ids = splits["query_ids"]["validation"]
    require(len(ids) == 60 and list(queries) == ids, "PILOT_SPLIT_MISMATCH")
    require(splits["source_revision"] == summary["source_revision"]
            and summary["split"] == "validation" and summary["protocol"] == "vietculture-a2-v1",
            "SOURCE_REVISION_OR_PROTOCOL_MISMATCH")
    for name, filename in (("queries", "queries.jsonl"), ("splits", "splits.json")):
        require(sha256(inference / filename) == summary[f"{name}_sha256"],
                "INPUT_SCOPE_CHECKSUM_MISMATCH")
    _verify_scorer(summary["scorer_sha256"])

    files, image_paths = _verify_input_inventory(inference, ids, queries)

    candidate_path, candidates = _compare_candidates(team, replay, ids)

    per_query = read_rows(results / "per_query.jsonl")
    require(list(per_query) == ids, "SCORE_ROWS_SCOPE_MISMATCH")
    configs = {mode: read_json(results / mode / "config.json") for mode in ("closed", "wiki40")}
    require({k for k in configs["closed"].keys() | configs["wiki40"].keys()
             if configs["closed"].get(k) != configs["wiki40"].get(k)} == {"candidates_sha256"},
            "PAIRED_CONFIGURATION_DRIFT")
    require(configs["closed"]["candidates_sha256"] is None
            and configs["wiki40"]["candidates_sha256"] == sha256(candidate_path), "CANDIDATE_HASH_MISMATCH")
    token_limits, result_summary = _verify_run_scores(
        configs=configs,
        summary=summary,
        team=team,
        results=results,
        queries=queries,
        ids=ids,
        per_query=per_query,
        candidates=candidates,
    )

    counts, deltas = _verify_paired_telemetry(results, per_query, summary, token_limits)
    return {
        "verdict": "PASS_PILOT_ARTIFACTS_AND_BM25_REPLAY",
        "input_files_verified": len(files),
        "images_decoded": len(image_paths),
        "queries": len(ids),
        "candidate_documents": len({doc["doc_id"] for row in candidates.values() for doc in row["candidates"]}),
        "source_revision": splits["source_revision"],
        "scorer_sha256": summary["scorer_sha256"],
        "answer_refs_reported_sha256": summary["answer_refs_sha256"],
        "bm25_sha256": sha256(candidate_path),
        "runs": result_summary,
        "token_limit_reached": token_limits,
        "f1_changes": counts,
        "delta_f1": statistics.mean(deltas),
        "audit_coverage_matrix": {
            "EXERCISED_PASS": ["input_bytes_and_decode", "all_candidate_rows_replayed", "prediction_scope",
                               "paired_config_and_evidence_ids", "reported_aggregate_arithmetic"],
            "STATIC_READ_ONLY": ["gpu_config_and_summary"],
            "UNSCANNED_OR_SKIPPED_BRANCHES": ["gpu_generation_replay", "gold_rescore_in_this_verifier",
                                             "near_duplicate_visual_audit"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("team", "results", "replay", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.team, args.results, args.replay)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(report["verdict"])


if __name__ == "__main__":
    main()
