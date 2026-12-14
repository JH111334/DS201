"""Kiểm tra hoặc chấm lại ROUGE-L và BERTScore trên Full Test."""
import argparse
import csv
import hashlib
import json
import math
import os
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = ("B1", "B2", "B3")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


class Vietnamese:
    """Chuẩn hóa giống A2, giữ dấu tiếng Việt."""

    @staticmethod
    def tokenize(answer: str) -> list[str]:
        text = unicodedata.normalize("NFC", answer.casefold())
        return text.strip().rstrip(".!?…").split()


def read_csv(name: str, config: dict) -> list[dict]:
    path = ROOT / "results" / name
    require(digest(path) == config["csv_sha256"][name], name)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len({r["query_id"] for r in rows}) == 20418, name)
    return rows


def recompute(model: Path, config: dict, rows: list[dict], scores: dict) -> None:
    """Đối chiếu từng điểm bằng mô hình cục bộ đã khóa."""
    for name, expected in config["model_sha256"].items():
        require(digest(model / name) == expected, name)
    os.environ.update(HF_HUB_OFFLINE="1", USE_TF="0", USE_FLAX="0")
    import torch
    from bert_score import BERTScorer
    from rouge_score.rouge_scorer import RougeScorer

    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    scorer = BERTScorer(model_type=str(model.resolve()), num_layers=9, lang="vi",
                        idf=False, rescale_with_baseline=False, use_fast_tokenizer=False,
                        device="cpu", nthreads=1)
    rouge = RougeScorer(["rougeL"], tokenizer=Vietnamese())
    pairs = list(dict.fromkeys((r[k], r["reference"]) for r in rows for k in ARMS))
    cache = {}
    for i in range(0, len(pairs), 3000):
        batch = pairs[i:i+3000]
        predictions, references = zip(*batch)
        _, _, f1 = scorer.score(list(predictions), list(references), batch_size=48)
        for (a, b), f in zip(batch, f1.tolist(), strict=True):
            cache[a, b] = rouge.score(b, a)["rougeL"].fmeasure, f
    for row in rows:
        for arm in ARMS:
            r, b = cache[row[arm], row["reference"]]
            target = scores[row["query_id"]]
            require(abs(r - float(target[arm+"_rougeL"])) < 1e-12, "ROUGE-L")
            require(abs(b - float(target[arm+"_bertScore"])) < 1e-5, "BERTScore")
    print("Số câu đã đối chiếu cho mỗi nhánh", len(rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/semantic.json").read_bytes())
    metrics = json.loads((ROOT / "results/201FINAL.metrics.json").read_bytes())
    rows = read_csv("201FINAL.csv", config)
    scores = {v["query_id"]: v for v in read_csv("201FINAL.scores.csv", config)}
    require(scores.keys() == {v["query_id"] for v in rows}, "query_id")
    for arm in ARMS:
        for suffix, key in (("rougeL", "rougeL_f1"), ("bertScore", "bertscore_f1")):
            value = math.fsum(float(v[arm+"_"+suffix]) for v in scores.values()) / len(rows)
            require(abs(value - metrics[arm][key]) < 1e-12, key)
            print(arm, key, format(value, ".8f"))
    if args.model:
        recompute(args.model, config, rows, scores)


if __name__ == "__main__":
    main()
