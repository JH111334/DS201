"""Score one or more complete VietCultureVQA prediction files on the same A2 split."""

from typing import Any
import argparse
import hashlib
import json
import math
import statistics
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    indexed = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            key = row["query_id"]
            if not isinstance(key, str) or not key or key in indexed:
                raise ValueError(f"{path.name}:{line_no}: invalid or duplicate query_id")
            indexed[key] = row
    return indexed


def tokens(answer):
    normalized = unicodedata.normalize("NFC", answer.casefold())
    return normalized.strip().rstrip(".!?…").split()


def answer_scores(prediction, reference, abstained):
    expected = tokens(reference)
    if not expected:
        raise ValueError("Empty normalized reference")
    predicted = tokens(prediction)
    if abstained or not predicted:
        return 0, 0.0
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    return int(predicted == expected), 2 * overlap / (len(expected) + len(predicted))


def evaluation_scope(inference, evaluator, split):
    scope = json.loads((evaluator / "scope.json").read_bytes())
    inventory = json.loads((evaluator / "FILES.json").read_bytes())["files"]
    expected_hash = {item["file"]: item["sha256"] for item in inventory}
    for filename in ("answer_refs.jsonl", "scope.json"):
        if sha256(evaluator / filename) != expected_hash[filename]:
            raise ValueError(f"Evaluator checksum mismatch: {filename}")
    for filename, field in (("queries.jsonl", "queries_sha256"), ("splits.json", "splits_sha256")):
        if sha256(inference / filename) != scope[field]:
            raise ValueError(f"Wrong inference package: {filename}")
    splits = json.loads((inference / "splits.json").read_bytes())["query_ids"]
    ids = splits[split]
    all_ids = [qid for group in splits.values() for qid in group]
    references = read_rows(evaluator / "answer_refs.jsonl")
    if not ids or len(all_ids) != len(set(all_ids)) or references.keys() != set(all_ids):
        raise ValueError("Reference IDs and split membership disagree")
    return ids, references, scope


def score_run(path, ids, references):
    predictions = read_rows(path)
    expected = set(ids)
    if predictions.keys() != expected:
        raise ValueError(f"{path.name}: missing {len(expected - predictions.keys())}, "
                         f"unexpected {len(predictions.keys() - expected)} query IDs")
    rows = {}
    times = []
    for qid in ids:
        record = predictions[qid]
        pred, abstain = record["prediction"], record["abstained"]
        if not isinstance(pred, str) or type(abstain) is not bool or (not abstain and not pred.strip()):
            raise ValueError(f"{qid}: expected prediction text and boolean abstained")
        em, f1 = answer_scores(pred, references[qid]["answer"], abstain)
        latency = record.get("latency_ms")
        if latency is not None:
            if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
                raise ValueError(f"{qid}: invalid latency_ms")
            times.append(latency)
        rows[qid] = {"em": em, "token_f1": f1, "abstained": abstain, "prediction": pred,
                     "input_unit_ids": record.get("input_unit_ids", []), "latency_ms": latency}
    n = len(ids)
    summary = {k: sum(row[k] for row in rows.values()) / n for k in ("em", "token_f1", "abstained")}
    summary["abstention_rate"] = summary.pop("abstained")
    summary.update(n=n, latency_n=len(times), median_latency_ms=statistics.median(times) if times else None,
                   predictions_sha256=sha256(path))
    return rows, summary


def review_cases(ids, names, details):
    """Interleave paired gains/losses and remaining errors in source split order."""
    groups = {"em_gained": [], "em_lost": [], "all_missed": []}
    for qid in ids:
        scores = [details[name][qid]["em"] for name in names]
        if any(b < a for a, b in zip(scores, scores[1:])):
            groups["em_lost"].append(qid)
        elif any(b > a for a, b in zip(scores, scores[1:])):
            groups["em_gained"].append(qid)
        elif not any(scores):
            groups["all_missed"].append(qid)
    selected = []
    for index in range(12):
        for reason, group in groups.items():
            if index < len(group):
                selected.append((reason, group[index]))
    return selected[:12]


def _compare_runs(args: argparse.Namespace, ids: list[str], parser: argparse.ArgumentParser, refs: Any) -> tuple[Any, Any, Any, Any]:
    """Compare adjacent prediction files on the same evaluation IDs."""
    details, summaries, comparisons = {}, {}, []
    for value in args.run:
        name, sep, filename = value.partition("=")
        if not sep or not name.strip() or not filename or name in details:
            parser.error("Each --run needs a unique NAME and a file path")
        details[name], summaries[name] = score_run(Path(filename), ids, refs)
    names = list(details)
    for left, right in zip(names, names[1:]):
        a, b = details[left], details[right]
        comparisons.append({
            "from": left, "to": right,
            "em_gained": sum(b[k]["em"] > a[k]["em"] for k in ids),
            "em_lost": sum(b[k]["em"] < a[k]["em"] for k in ids),
            "delta_em": summaries[right]["em"] - summaries[left]["em"],
            "delta_token_f1": summaries[right]["token_f1"] - summaries[left]["token_f1"],
        })
    return details, summaries, comparisons, names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference", required=True, type=Path)
    parser.add_argument("--evaluator", required=True, type=Path)
    parser.add_argument("--split", choices=["train", "validation", "test"], required=True)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=predictions.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="New directory for evaluator results")
    args = parser.parse_args()
    ids, refs, scope = evaluation_scope(args.inference, args.evaluator, args.split)
    details, summaries, comparisons, names = _compare_runs(args, ids, parser, refs)
    report = dict(protocol="vietculture-a2-v1", split=args.split, source_revision=scope["source_revision"],
                  queries_sha256=scope["queries_sha256"], splits_sha256=scope["splits_sha256"],
                  answer_refs_sha256=sha256(args.evaluator / "answer_refs.jsonl"),
                  scorer_sha256=sha256(Path(__file__)), runs=summaries, paired=comparisons)
    if args.out.exists():
        parser.error("--out must be a new directory")
    cases = review_cases(ids, names, details)
    queries = read_rows(args.inference / "queries.jsonl")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        output = Path(temp) / "scores"
        output.mkdir()
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        with (output / "per_query.jsonl").open("w", encoding="utf8") as stream:
            for qid in ids:
                row = {"query_id": qid, "runs": {name: details[name][qid] for name in names}}
                stream.write(json.dumps(row) + "\n")
        with (output / "review.jsonl").open("w", encoding="utf8") as stream:
            for reason, qid in cases:
                row = dict(queries[qid], reason=reason, reference=refs[qid]["answer"],
                           runs={name: details[name][qid] for name in names})
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        output.rename(args.out)
    print(args.out / "summary.json")


if __name__ == "__main__":
    main()
