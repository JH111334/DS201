"""Export section-grounded BM25 candidates from a verified ingest bundle for the A2 pilot."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "SourceCode"))
from encoders.text_encoder import BM25Indexer
from preprocessing.section_ingest.load import verify_bundle


def rows(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--queries", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    verify_bundle(args.bundle, require_byte_verified=True)
    units = rows(args.bundle / "text_units.jsonl")
    titles = {r["doc_id"]: r["title"] for r in rows(args.bundle / "documents.jsonl")}
    index = BM25Indexer().fit([u["text"] for u in units])
    output = []
    for q in rows(args.queries):
        scores = index.score(q["question"])
        seen, candidates = set(), []
        for i in np.argsort(-scores, kind="stable"):
            u = units[i]
            if scores[i] <= 0 or len(candidates) == args.top_k:
                break
            if u["doc_id"] in seen:
                continue
            seen.add(u["doc_id"])
            candidates.append({k: u[k] for k in ("doc_id", "unit_id", "section_key", "source_block_id", "text")})
            candidates[-1].update(title=titles[u["doc_id"]], score=float(scores[i]))
        output.append({"query_id": q["query_id"], "candidates": candidates})
    with args.out.open("x", encoding="utf8") as stream:
        for row in output:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
