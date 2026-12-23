"""Chấm lại pilot từ validation đã ghim và kiểm ảnh trùng byte xuyên split."""

import argparse
import gzip
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import score_vqa
from score_vqa import answer_scores, read_rows, score_run, tokens
from verify_image_handoff import require, sha256


def source_path(name: str) -> str:
    return name.replace(chr(92), "/").removeprefix("data/")


def query_id(revision: str, image: str, question: str | int) -> str:
    key = json.dumps([revision, image, question], ensure_ascii=False, separators=(",", ":"))
    return "vqa:" + hashlib.sha256(key.encode("utf-8")).hexdigest()


def _verify_pilot_scores(results, ids, pilot_refs, summary):
    """Tính lại điểm theo câu và loại câu hỏi."""
    details = read_rows(results / "per_query.jsonl")
    runs = {}
    for name in ("closed", "wiki40"):
        scored, metrics = score_run(results / name / "predictions.jsonl", ids, pilot_refs)
        require(details.keys() == scored.keys(), "RESCORE_SCOPE_MISMATCH")
        for qid, row in scored.items():
            require(all(math.isclose(row[k], details[qid]["runs"][name][k], abs_tol=1e-12)
                        for k in ("em", "token_f1")), "RESCORED_QUERY_MISMATCH")
        given = summary["runs"][name]
        require(all(math.isclose(metrics[k], given[k], abs_tol=1e-12) for k in ("em", "token_f1"))
                and metrics["predictions_sha256"] == given["predictions_sha256"], "RESCORED_METRICS_MISMATCH")
        runs[name] = metrics

    paired = json.loads((results / "paired_analysis.json").read_bytes())
    for question_type, want in paired["mean_f1_delta_by_question_type"].items():
        deltas = [
            details[qid]["runs"]["wiki40"]["token_f1"] - details[qid]["runs"]["closed"]["token_f1"]
            for qid, ref in pilot_refs.items() if ref["question_type"] == question_type
        ]
        require(len(deltas) == want["queries"]
                and math.isclose(statistics.mean(deltas), want["delta"], abs_tol=1e-12), "RESCORED_SLICE_MISMATCH")
    return runs

def _scan_gold_splits(split_dir, split, image_hash, revision, queries):
    """Đọc nhãn và mã băm ảnh riêng cho từng phân tập."""
    counts = {}
    image_hashes = {}
    pilot_refs = {}
    max_answer_tokens = 0
    validation_categories = Counter()
    for label, filename in (("train", "train_data.json"), ("validation", "val_data.json"),
                            ("test", "test_data.json")):
        local = split_dir / f"upstream-{filename}"
        require(sha256(local) == split["source_split_sha256"][f"splits/{filename}"],
                f"SPLIT_HASH_MISMATCH {label}")
        records = json.loads(local.read_bytes())
        digests = set()
        scope = set()
        for record in records:
            image = source_path(record["image_path"])
            digest = image_hash[image]
            digests.add(digest)
            for question in record["questions"]:
                qid = query_id(revision, image, question["question_id"])
                require(qid not in scope, f"DUPLICATE_SOURCE_QUERY_ID {label}")
                scope.add(qid)
                if label != "validation":
                    continue
                reference = question["answer"]
                max_answer_tokens = max(max_answer_tokens, len(tokens(reference)))
                require(answer_scores(reference, reference, False) == (1, 1.0)
                        and answer_scores("", reference, True) == (0, 0.0), "VALIDATION_SCORER_SELF_TEST_FAILED")
                if qid in queries:
                    require(queries[qid]["question"] == question["question"]
                            and Path(queries[qid]["image_path"]).stem == digest, "PILOT_SOURCE_JOIN_MISMATCH")
                    pilot_refs[qid] = question
                    validation_categories[record["category"]] += 1
        counts[label] = len(scope)
        image_hashes[label] = digests
    return counts, image_hashes, pilot_refs, max_answer_tokens, validation_categories

def verify(
    inference: Path, results: Path, split_dir: Path, verified_files: Path
) -> dict:
    split = json.loads((inference / "splits.json").read_bytes())
    summary = json.loads((results / "summary.json").read_bytes())
    revision = split["source_revision"]
    require(summary["source_revision"] == revision and summary["split"] == "validation"
            and summary["queries_sha256"] == sha256(inference / "queries.jsonl")
            and summary["splits_sha256"] == sha256(inference / "splits.json")
            and summary["scorer_sha256"] == sha256(Path(score_vqa.__file__)), "GOLD_PROTOCOL_MISMATCH")
    queries = read_rows(inference / "queries.jsonl")
    ids = split["query_ids"]["validation"]
    require(len(ids) == 60 and list(queries) == ids, "PILOT_SCOPE_MISMATCH")
    with gzip.open(verified_files, "rt", encoding="utf-8") as stream:
        source = json.load(stream)
    require(source["revision"] == revision, "SOURCE_MANIFEST_REVISION_MISMATCH")
    image_hash = {row["path"]: row["sha256"] for row in source["files"] if row["path"].startswith("images/")}

    counts, image_hashes, pilot_refs, max_answer_tokens, validation_categories = _scan_gold_splits(
        split_dir,
        split,
        image_hash,
        revision,
        queries,
    )

    require(counts == {"train": 94884, "validation": 20343, "test": 20418}, "SOURCE_SPLIT_COUNTS_MISMATCH")
    require(pilot_refs.keys() == queries.keys()
            and validation_categories == split["selection"]["per_category"]
            and Counter(ref["question_type"] for ref in pilot_refs.values()) == split["selection"]["per_question_type"],
            "PILOT_VALIDATION_STRATA_MISMATCH")
    other_splits = image_hashes["train"] | image_hashes["test"]
    pilot_images = {Path(q["image_path"]).stem for q in queries.values()}
    require(not pilot_images & other_splits, "PILOT_EXACT_IMAGE_LEAKAGE")

    runs = _verify_pilot_scores(results, ids, pilot_refs, summary)
    collisions = ((image_hashes["train"] & image_hashes["validation"])
                  | (image_hashes["train"] & image_hashes["test"])
                  | (image_hashes["validation"] & image_hashes["test"]))
    return {
        "verdict": "PASS_PINNED_SOURCE_RESCORE",
        "source_revision": revision,
        "source_split_sha256": split["source_split_sha256"],
        "verified_source_manifest_sha256": sha256(verified_files),
        "source_questions": counts,
        "validation_oracle_and_abstain_cases": counts["validation"],
        "validation_max_reference_tokens": max_answer_tokens,
        "pilot_matched_validation_gold": len(pilot_refs),
        "pilot_images_in_train_or_test_sha256": 0,
        "cross_split_exact_image_hashes": len(collisions),
        "runs": runs,
        "audit_coverage_matrix": {
            "EXERCISED_PASS": [
                "all_source_split_hashes", "full_validation_label_normalization", "pilot_scope_and_gold",
                "cross_split_exact_hash_audit", "rescore_both_runs_and_question_type_slices",
            ],
            "STATIC_READ_ONLY": ["source_license_as_published"],
            "UNSCANNED_OR_SKIPPED_BRANCHES": ["packaged_answer_refs_byte_identity", "gpu_inference_replay",
                                             "near_duplicate_visual_audit"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("inference", "results", "split-dir", "verified-files", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.inference, args.results, args.split_dir, args.verified_files)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(report["verdict"])


if __name__ == "__main__":
    main()
