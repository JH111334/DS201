"""Chấm A2 đã ghim, đối chứng theo cụm ảnh và replay cổng evidence."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .experiments import (
    RUN_SCHEMA,
    file_sha256,
    fingerprint,
    indexed,
    read_jsonl,
    require,
    scope_score,
    valid_sha,
)

SCORES_SCHEMA = "ds201-pangea-rag-scores-v1"
POLICY_SCHEMA = "ds201-pangea-rag-policy-v1"


def read_run(
    predictions: Path,
    receipt: Path,
    arm: Mapping[str, Any],
    ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Chỉ nhận predictions nguyên vẹn của đúng cache key và đúng thứ tự ID."""
    record = json.loads(receipt.read_bytes())
    require(record.get("schema_version") == RUN_SCHEMA, "Sai schema biên nhận sinh")
    require(record.get("cache_key") == arm["cache_key"], "Sai cache key của predictions")
    require(record.get("predictions_sha256") == file_sha256(predictions), "Sai SHA predictions")
    rows = read_jsonl(predictions)
    require(list(indexed(rows)) == list(ids), "Predictions trùng, thiếu, thừa hoặc đổi thứ tự ID")
    return rows


def open_a2_scorer(
    scorer_path: Path,
    pins: Mapping[str, str],
    inference: Path,
    evaluator: Path,
    ids: Sequence[str],
) -> tuple[Any, dict[str, Any]]:
    """Nạp chính xác scorer gốc và chỉ mở refs cho đánh giá validation."""
    files = {
        "scorer_sha256": scorer_path,
        "queries_sha256": inference / "queries.jsonl",
        "splits_sha256": inference / "splits.json",
        "answer_refs_sha256": evaluator / "answer_refs.jsonl",
    }
    for name, path in files.items():
        digest = pins.get(name)
        require(valid_sha(digest) and file_sha256(path) == digest, f"Sai hoặc thiếu pin A2 {name}")
    spec = importlib.util.spec_from_file_location("_ds201_pinned_a2_score", scorer_path)
    require(spec is not None and spec.loader is not None, "Không mở được scorer A2")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    validation, refs, scope = module.evaluation_scope(inference, evaluator, "validation")
    require(scope.get("source_revision") == pins.get("a2_revision"), "Sai revision A2")
    require(set(ids).issubset(validation), "Có query không thuộc validation gốc")
    return module, {qid: refs[qid] for qid in ids}


def score_run(
    scorer: Any,
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    ids: Sequence[str],
    refs: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Giữ EM/F1 của scorer A2 và tổng hợp trace tài nguyên đã ghi."""
    details, summary = scorer.score_run(path, list(ids), refs)
    trace_fields = ("input_unit_ids", "evidence_tokens", "input_tokens", "generated_tokens")
    output = {}
    for original in rows:
        qid = original["query_id"]
        score = details[qid]
        entry = {key: score[key] for key in ("em", "token_f1", "abstained", "latency_ms")}
        entry.update({key: original[key] for key in trace_fields if key in original})
        output[qid] = entry
    attach_metrics(summary, list(output.values()))
    return output, summary


def attach_metrics(summary: dict[str, Any], rows: Sequence[Mapping[str, Any]]) -> None:
    """Báo token/latency có mẫu số và bỏ trống trường không đo."""
    for key in ("evidence_tokens", "input_tokens", "generated_tokens"):
        values = [row[key] for row in rows if key in row]
        require(all(type(value) is int and value >= 0 for value in values), f"Sai {key}")
        summary[f"{key}_n"] = len(values)
        summary[f"mean_{key}"] = statistics.mean(values) if values else None
    times = [row["latency_ms"] for row in rows if row.get("latency_ms") is not None]
    summary["p50_latency_ms"] = statistics.median(times) if times else None
    summary["p95_latency_ms"] = percentile(times, 0.95) if times else None
    summary["coverage"] = {
        "n": sum("input_unit_ids" in row for row in rows),
        "evidence_used": sum(bool(row.get("input_unit_ids")) for row in rows),
    }


def percentile(values: Sequence[float], fraction: float) -> float:
    """Nội suy phân vị trên cùng một định nghĩa dùng cho CI và p95."""
    require(values and 0 <= fraction <= 1, "Phân vị không hợp lệ")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def paired_cluster_bootstrap(
    differences: Mapping[str, float],
    groups: Mapping[str, str],
    replicates: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Tái lấy mẫu nguyên cụm ảnh trên contrast đã ghép theo query."""
    require(set(differences) == set(groups) and differences, "Contrast không khớp các nhóm")
    require(type(replicates) is int and replicates > 0, "Số bootstrap phải dương")
    grouped = defaultdict(list)
    for qid, value in differences.items():
        require(math.isfinite(value) and groups[qid], "Contrast hỏng")
        grouped[groups[qid]].append(value)
    clusters = [(math.fsum(grouped[key]), len(grouped[key])) for key in sorted(grouped)]
    estimate = math.fsum(differences.values()) / len(differences)
    ci = None
    if len(clusters) >= 2:
        rng = random.Random(seed)
        samples = []
        for _ in range(replicates):
            total, count = 0.0, 0
            for group, size in rng.choices(clusters, k=len(clusters)):
                total += group
                count += size
            samples.append(total / count)
        ci = [percentile(samples, 0.025), percentile(samples, 0.975)]
    return {
        "estimate": estimate,
        "ci95": ci,
        "n": len(differences),
        "image_groups": len(clusters),
        "replicates": replicates,
        "seed": seed,
    }


def contrast(
    scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    groups: Mapping[str, str],
    weights: Mapping[str, int],
    metric: str,
    replicates: int,
) -> dict[str, Any]:
    """Tính tương tác trực tiếp từ chênh lệch theo từng query."""
    require(sum(weights.values()) == 0, "Trọng số contrast phải tổng bằng 0")
    require(all(set(scores[name]) == set(groups) for name in weights), "Mất cặp query")
    diffs = {}
    for qid in groups:
        values = [scores[name][qid][metric] for name in weights]
        require(all(type(v) in (float, int) and 0 <= v <= 1 for v in values), "Điểm không hợp lệ")
        diffs[qid] = math.fsum(c * v for c, v in zip(weights.values(), values, strict=True))
    return paired_cluster_bootstrap(diffs, groups, replicates=replicates)


def compare_arms(
    phase: str,
    scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    groups: Mapping[str, str],
    replicates: int,
) -> dict[str, Any]:
    """Dùng contrast định trước, kèm mẫu số cứu/hỏng theo EM."""
    anchor = "A0" if phase in {"CONFIRM", "TUNE"} else next(iter(scores))
    pairs = [(name, anchor) for name in scores if name != anchor]
    formulas = {f"{right}-{left}": {right: 1, left: -1} for right, left in pairs}
    if phase == "STAGE2":
        formulas.update({"B2-B1": {"B2": 1, "B1": -1}, "B3-B2": {"B3": 1, "B2": -1}})
    parent_only = phase == "TUNE" and set(scores) == {"A0", "A1"}
    if phase in {"CONFIRM", "TUNE"} and not parent_only:
        formulas["B1-A1"] = {"B1": 1, "A1": -1}
        formulas["evidence_utility"] = {"B1": 1, "B0": -1, "A1": -1, "A0": 1}
        if "C1" in scores:
            formulas["conditioning_specific"] = {"B1": 1, "B0": -1, "C1": -1, "C0": 1}
    comparisons = {}
    for name, formula in formulas.items():
        comparisons[name] = {
            metric: contrast(scores, groups, formula, metric, replicates)
            for metric in ("token_f1", "em")
        }
        if len(formula) == 2:
            left = next(key for key, value in formula.items() if value < 0)
            right = next(key for key, value in formula.items() if value > 0)
            initially_right = [qid for qid in groups if scores[left][qid]["em"] == 1]
            initially_wrong = [qid for qid in groups if scores[left][qid]["em"] == 0]
            comparisons[name]["em_harm"] = {
                "n": sum(scores[right][qid]["em"] == 0 for qid in initially_right),
                "denominator": len(initially_right),
            }
            comparisons[name]["em_rescue"] = {
                "n": sum(scores[right][qid]["em"] == 1 for qid in initially_wrong),
                "denominator": len(initially_wrong),
            }
    return comparisons


def capability_slices(scores: Mapping[str, Mapping[str, Mapping[str, Any]]], labels: Mapping[str, str]) -> dict[str, Any]:
    """Báo F1 và EM theo nhóm câu do heuristic đề cử, giữ mẫu số từng nhóm."""
    result = {}
    for label in sorted(set(labels.values())):
        ids = [qid for qid, value in labels.items() if value == label]
        result[label] = {"n": len(ids), "arm_means": {
            arm: {key: statistics.mean(rows[qid][key] for qid in ids) for key in ("token_f1", "em")}
            for arm, rows in scores.items()}}
    return {"label_source": "QUESTION_METADATA_HEURISTIC", "slices": result}


def question_slice_metrics(
    phase: str,
    scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    groups: Mapping[str, str],
    strata: Mapping[str, str],
    *,
    choices: Mapping[str, str] | None = None,
    replicates: int = 10_000,
) -> dict[str, Any]:
    """Báo riêng proxy câu nhận diện chung và phần còn lại, giữ cặp theo ảnh."""
    require(set(groups) == set(strata), "Question strata khác tập query")
    require(choices is None or set(choices) == set(groups), "Choices khác tập strata")
    results = {}
    for name, proxy in (("generic_heuristic_recognition_proxy", True), ("other", False)):
        ids = [qid for qid in groups if (strata[qid] == "generic_heuristic") == proxy]
        subset = {arm: {qid: vals[qid] for qid in ids} for arm, vals in scores.items()}
        routed = sum(choices[qid] != "K0" for qid in ids) if choices is not None else None
        results[name] = {
            "n": len(ids),
            "image_groups": len({groups[qid] for qid in ids}),
            "arm_means": {
                arm: {
                    metric: math.fsum(vals[qid][metric] for qid in ids) / len(ids)
                    for metric in ("token_f1", "em")
                }
                for arm, vals in subset.items()
            }
            if ids
            else {},
            "paired_contrasts": compare_arms(
                phase, subset, {qid: groups[qid] for qid in ids}, replicates
            )
            if ids
            else {},
            "routed_with_evidence_n": routed,
            "route_rate": routed / len(ids) if routed is not None and ids else None,
        }
    return {
        "status": "HEURISTIC_PROXY_NOT_COMPREHENSIVE_RECOGNITION_LABEL",
        "slices": results,
    }


def gate_features(
    rankings: Mapping[str, dict[str, Any]],
    packets: Mapping[str, dict[str, Any]],
    ids: Sequence[str],
) -> dict[str, float | None]:
    """Lấy margin điểm của hai tài liệu đầu từ ranking và packet hợp lệ."""
    require(set(ids).issubset(rankings) and set(ids).issubset(packets), "Thiếu ranking hoặc packet")
    result = {}
    for qid in ids:
        packet, row = packets[qid], rankings[qid]
        hits = row.get("hits")
        require(isinstance(hits, list) and len(hits) <= 20, "Sai danh sách hits H1")
        by_unit = indexed(hits, "id")
        require(all(hit.get("doc_id") for hit in hits), "Thiếu doc_id trong rankings")
        rank_order = list(by_unit)
        ranks = []
        for passage in packet["passages"]:
            unit = passage["unit_id"]
            require(
                unit in by_unit and by_unit[unit].get("doc_id") == passage["doc_id"],
                "Đoạn packet không khớp ranking",
            )
            ranks.append(rank_order.index(unit))
        require(ranks == sorted(ranks), "Packet làm đổi thứ tự ranking sau lọc")
        docs = set()
        top_scores = []
        for hit in hits:
            score, doc = hit.get("score"), hit["doc_id"]
            if doc not in packet["candidate_doc_ids"] or doc in docs:
                continue
            if type(score) not in (float, int) or not math.isfinite(score):
                break
            docs.add(doc)
            top_scores.append(float(score))
            if len(top_scores) == 2:
                break
        margin = (
            top_scores[0] - top_scores[1] if packet["passages"] and len(top_scores) == 2 else None
        )
        require(margin is None or margin >= 0, "Ranking H1 đi ngược điểm RRF")
        result[qid] = margin
    return result


def fit_gate(
    scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    features: Mapping[str, float | None],
    source: Mapping[str, Any],
    token_tolerance: float = 0.005,
) -> dict[str, Any]:
    """Chọn K* và ngưỡng trên A96; chỉ xuất tín hiệu hợp lệ lúc inference."""
    ids = list(features)
    require(set(scores) == {"K0", "K1", "K2", "K4"}, "Fit gate chỉ nhận trọn EXP-A")
    means = {arm: scope_score(rows, ids) for arm, rows in scores.items()}
    best = max(means[arm] for arm in ("K1", "K2", "K4"))
    k = next(depth for depth in (1, 2, 4) if means[f"K{depth}"] >= best - token_tolerance)
    thresholds = (
        sorted(
            {
                percentile([v for v in features.values() if v is not None], q)
                for q in (0.25, 0.5, 0.75)
            }
        )
        if any(v is not None for v in features.values())
        else []
    )
    trials = [(means["K0"], 0, None)]
    for threshold in thresholds:
        accept = {
            qid for qid, feature in features.items() if feature is not None and feature > threshold
        }
        score = math.fsum(
            scores[f"K{k}" if qid in accept else "K0"][qid]["token_f1"] for qid in ids
        )
        trials.append((score / len(ids), len(accept), threshold))
    value, count, threshold = max(trials, key=lambda trial: (trial[0], -trial[1]))
    return {
        "schema_version": POLICY_SCHEMA,
        "feature": "top2_distinct_doc_rrf_margin",
        "k_star": k,
        "threshold": threshold,
        "calibration_mean_f1": value,
        "calibration_evidence_count": count,
        "calibration_n": len(ids),
        "k_scores": means,
        "source": dict(source),
    }


def gate_choice(policy: Mapping[str, Any], features: Mapping[str, float | None]) -> dict[str, str]:
    """Cổng đông cứng chỉ đọc điểm đã truy xuất; tie và missing về Closed."""
    require(policy.get("schema_version") == POLICY_SCHEMA, "Sai schema cổng")
    require(policy.get("feature") == "top2_distinct_doc_rrf_margin", "Sai loại tín hiệu cổng")
    threshold = policy.get("threshold")
    require(
        threshold is None or (type(threshold) in (float, int) and math.isfinite(threshold)),
        "Ngưỡng không hợp lệ",
    )
    require(policy.get("k_star") in (1, 2, 4), "K* không hợp lệ")
    return {
        qid: f"K{policy['k_star']}"
        if threshold is not None and value is not None and value > threshold
        else "K0"
        for qid, value in features.items()
    }


def scores_fingerprint(scores: Mapping[str, Any]) -> str:
    """Tách hash nội dung scores khỏi metadata ghi receipt."""
    return fingerprint(scores)
