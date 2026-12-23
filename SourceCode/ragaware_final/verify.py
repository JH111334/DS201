"""Đối chiếu kết quả 201FINAL trên CPU từ hồ sơ hoặc dự đoán gốc."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = ("B1", "B2", "B3")
BASE = "G1_lora_flat_rag"


def read(name: str) -> dict:
    return json.loads((ROOT / name).read_bytes())


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(label)


def verify() -> None:
    """Kiểm mã băm, mẫu số, chênh lệch và các lượt đánh giá."""
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        require(sha(ROOT / name) == digest, name)
    conf = read("configs/full_test.json")
    train = read("receipts/train.json")
    scores = read("results/201FINAL.metrics.json")
    test = read("results/test.json")
    count = conf["n"]
    require(count == 20418 and train["optimizer_updates"] == 127, "scope")
    require(train["child_adapter_sha256"] == conf["new_adapter"], "LoRA")
    for idx, arm in enumerate(ARMS):
        path = "receipts/" + arm + "/"
        run = read(path + "result.json")
        contract = read(path + "contract.json")
        require(run["status"] == "COMPLETE" and run["summary"]["n"] == count, arm)
        require(run["contract"] == sha(ROOT / path / "contract.json"), arm)
        require(contract["ids"] == conf["ids_sha256"] and contract["arm"] == arm, arm)
        require(contract["adapter_sha256"] == conf["new_adapter"], arm)
        require(contract["packet_file"] == read("receipts/stage2.json")["files"][arm], arm)
        require(contract["k"] == 4 and contract["prompt"] == conf["p1"], arm)
        require(run["summary"]["predictions_sha256"] == scores[arm]["sha"], arm)
        for key, metric in (("em","em"), ("f1","token_f1")):
            value = scores[arm][key]
            require(math.isclose(value, test["overall"][metric][idx]), metric)
            require(math.isclose(value, run["summary"][metric]), metric)
            for base in test["reference"]:
                pair = scores["paired"][f"{arm}_{base}_{key}"]
                require(sum(pair[k] for k in ("wins","ties","losses")) == count, metric)
                require(math.isclose(pair["delta"], value - scores[base][key], abs_tol=1e-10), metric)
        gains = [100 * (scores[arm][k] / scores[BASE][k] - 1) for k in ("em","f1","bleu")]
        print(arm, "EM / F1 / BLEU-4", *(f"{v:+.2f}%" for v in gains))


def _verify_paired_deltas(arrays, np, metrics) -> None:
    """Đối chiếu số câu tăng, hòa và giảm theo từng mốc."""
    for arm in ARMS:
        for base in (BASE, "G1_lora_closed"):
            for j, key in enumerate(("em","f1")):
                diff = arrays[arm][:, j] - arrays[base][:, j]
                diff[np.abs(diff) < 1e-12] = 0
                saved = metrics["paired"][f"{arm}_{base}_{key}"]
                require([int((diff > 0).sum()), int((diff == 0).sum()), int((diff < 0).sum())]
                        == [saved[k] for k in ("wins","ties","losses")], arm + key)

def replay(folder: Path) -> None:
    """Chấm lại từ nhãn A2 và các tệp dự đoán có mã băm trùng khớp."""
    import sys
    import numpy as np
    from sacrebleu.metrics import BLEU
    sys.path.insert(0, str(ROOT / "runtime/project/src/ds201_temporal_learning/ServiceAdapters/vcvqa_native"))
    import score_vqa as a2
    metrics = read("results/201FINAL.metrics.json")
    require(sha(folder / "answer_refs.jsonl") == read("results/G1-baseline.json")["answer_refs_sha256"], "A2")
    labels = a2.read_rows(folder / "answer_refs.jsonl")
    arrays = {}
    ids = []
    for arm in (*ARMS, BASE, "G1_lora_closed"):
        path = folder / (arm + ".jsonl")
        require(sha(path) == metrics[arm]["sha"], arm)
        items = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        rows = {item["query_id"]:item for item in items}
        if not ids:
            ids = list(rows)
        require(len(items) == len(rows) == 20418 and set(ids) == set(rows), arm)
        answers = [labels[i]["answer"] for i in ids]
        preds = [rows[i]["prediction"] for i in ids]
        values = np.array([a2.answer_scores(rows[i]["prediction"], labels[i]["answer"],
                                            rows[i]["abstained"]) for i in ids])
        arrays[arm] = values
        bleu = BLEU(tokenize="none", smooth_method="none", effective_order=False)
        result = bleu.corpus_score([" ".join(a2.tokens(t)) for t in preds],
                                   [[" ".join(a2.tokens(t)) for t in answers]])
        for k, v in zip(("em","f1","bleu"), (*values.mean(0), result.score/100), strict=True):
            require(abs(metrics[arm][k] - v) < 1e-10, arm + " " + k)
    _verify_paired_deltas(arrays, np, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    verify()
    if args.inputs:
        replay(args.inputs)
