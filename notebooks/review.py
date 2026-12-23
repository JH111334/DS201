"""Đọc bảng điểm và kiểm tra lại các phép tổng hợp trên CPU, không gọi mô hình."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
Row = dict[str, str]
METRICS = ("recall@1", "recall@5", "recall@10", "mrr@10")


def records(path: str) -> list[Row]:
    """Đọc CSV mà không chuyển chuỗi NA thành giá trị rỗng."""
    with (RESULTS / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def config(path: str) -> dict[str, Any]:
    """Đọc hồ sơ đã đóng gói cùng notebook."""
    return json.loads((RESULTS / path).read_bytes())


def require(ok: bool, message: str) -> None:
    """Vẫn kiểm tra khi Python chạy ở chế độ tối ưu."""
    if not ok:
        raise ValueError(message)


def close(value: float, expected: float, key: str, tol: float = 0.0000051) -> None:
    """So với sai số làm tròn của bảng nguồn."""
    require(math.isfinite(value) and abs(value - expected) <= tol,
            f"{key} lệch ({value} so với {expected})")


def by_key(rows: list[Row], field: str) -> dict[str, Row]:
    """Chặn khóa trùng trước khi lập chỉ mục."""
    index = {row[field]: row for row in rows}
    require(bool(index) and "" not in index and len(index) == len(rows), f"Thiếu hoặc trùng {field}")
    return index


def select_runs(rows: list[Row], split: str = "test") -> dict[str, list[Row]]:
    """Mỗi bộ mã hóa có đúng tập seed quy định trong giao thức."""
    protocol = config("config/retrieval.json")
    require(split in ("test", "val"), "Sai tập truy vấn")
    groups: dict[str, list[Row]] = {name: [] for name in protocol["systems"]}
    for row in rows:
        if (row["phase"], row["split"]) != ("full", split):
            continue
        name = row["system"]
        require(name in groups, f"Hệ thống lạ {name}")
        require((row["queries"], row["passages"]) == ("1000", "50000"), "Sai kích thước Vi-WIT")
        r1, r5, r10, mrr = (float(row[key]) for key in METRICS)
        require(0 <= r1 <= r5 <= r10 <= 1 and r1 <= mrr <= r10, f"Sai điểm {name}")
        groups[name].append(row)
    for name, runs in groups.items():
        actual = sorted(int(row["seed"]) for row in runs)
        require(actual == sorted(protocol["systems"][name]["seeds"]), f"Sai seed của {name}")
    return groups


def verify_retrieval() -> dict[str, Row]:
    """Tính lại trung bình, độ lệch chuẩn giữa seed và hiệu ghép cặp."""
    rows = records("retrieval/all_runs.csv")
    select_runs(rows, "val")
    groups = select_runs(rows)
    summary = by_key(records("retrieval/summary.csv"), "system")
    spread = by_key(records("retrieval/seed_sd.csv"), "system")
    require(groups.keys() == summary.keys() and len(groups) == 8, "Thiếu bộ truy xuất")
    for name, runs in groups.items():
        target = summary[name]
        require(len(runs) == int(target["num_runs"]), name)
        for key in METRICS:
            values = [float(row[key]) for row in runs]
            close(fmean(values), float(target[key]), name + key)
            if len(values) > 1:
                close(stdev(values), float(spread[name]["sd_" + key]), name + key)
        for key in ("query_p50_ms", "query_p95_ms"):
            close(fmean(float(row[key]) for row in runs), float(target[key]), key, 0.0051)
        peak = max(int(row["peak_vram_bytes"]) for row in runs) / 2**30
        close(peak, float(target["peak_vram_gib"]), name, 0.0051)
    for pair in records("retrieval/paired_ci.csv") + records("retrieval/cross_paired_ci.csv"):
        left, right = (summary[pair[k]] for k in ("system_A", "system_B"))
        for key in METRICS:
            if "delta_" + key in pair:
                close(float(left[key]) - float(right[key]), float(pair["delta_" + key]), key, 0.0000151)
    return summary


def verify_answers() -> dict[str, Row]:
    """Đối chiếu số câu, điểm từng nhánh và các chủ đề với bảng tổng."""
    models = by_key(records("vqa/models.csv"), "model")
    generation = config("config/generation.json")
    graph = config("vqa/graph.json")["overall"]
    n = generation["data"]["test"]
    require(len(models) == 9 and models.keys() == generation["models"].keys(), "Thiếu cấu hình VQA")
    require(graph["n"] == n == 20418 and graph["groups"] == 4263, "Sai mẫu số")
    require(all(int(m["n"]) == n for m in models.values()), "Sai số câu VQA")
    topics = by_key(records("vqa/topics.csv"), "id")
    require(len(topics) == 12 and sum(int(t["n"]) for t in topics.values()) == n, "Sai chủ đề")
    for arm in ("G1", "G1+Flat", "V6-RAFT", "B1", "B2", "B3"):
        score = sum(float(t[arm]) * int(t["n"]) for t in topics.values()) / n
        close(score, float(models[arm]["TokenF1_pct_A2"]), arm, 0.0051)
    for i, arm in enumerate(("B1", "B2", "B3")):
        for key, field in (("token_f1", "TokenF1_pct_A2"), ("em", "EM_pct_A2")):
            close(graph[key][i] * 100, float(models[arm][field]), arm, 1e-9)
    for pair in records("vqa/report_ci.csv"):
        metric = "TokenF1_pct_A2" if pair["metric"] == "F1_pp" else "BERTScore_E5_F1_x100"
        delta = float(models[pair["a"]][metric]) - float(models[pair["b"]][metric])
        close(delta, float(pair["delta"]), pair["a"], 0.0051)
        require(float(pair["low95"]) <= delta <= float(pair["high95"]), "Sai khoảng tin cậy")
    return models


def token_f1(prediction: str, reference: str) -> float:
    """F1 trên hai chuỗi đã chuẩn hóa, bảo toàn số lần lặp từ."""
    pred, gold = prediction.split(), reference.split()
    if not pred or not gold:
        return 0.0
    common = (Counter(pred) & Counter(gold)).total()
    return 2 * common / (len(pred) + len(gold))


def verify_files() -> None:
    """Kiểm tra SHA-256 và bản gốc CSV nếu có trong checkout."""
    for key, expected in config("sha256.json").items():
        digest = hashlib.sha256((RESULTS / key).read_bytes()).hexdigest()
        require(digest == expected, f"SHA-256 lệch tại {key}")
    folder = ROOT / "experiment"
    if (folder / "retrieval").is_dir():
        for path in (RESULTS / "retrieval").glob("*.csv"):
            source = folder / "retrieval" / ("stage1_viwit_" + path.name)
            require(source.read_bytes().splitlines() == path.read_bytes().splitlines(), path.name)
    for path in folder.glob("*_VQA_9_Experiments.csv"):
        require(path.read_bytes().splitlines() == (RESULTS / "vqa/models.csv").read_bytes().splitlines(),
                "Bảng VQA thay đổi")


if __name__ == "__main__":
    verify_files()
    print(f"Vi-WIT · {len(verify_retrieval())} hệ thống, 16 lượt test")
    print(f"VietCultureVQA · {len(verify_answers())} cấu hình, 20.418 câu mỗi cấu hình")
