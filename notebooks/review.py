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
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        rows = list(reader)
        require(bool(rows) and len(fields) == len(set(fields)) and all(
            None not in row and None not in row.values() for row in rows
        ), f"Sai cấu trúc CSV tại {path}")
        return rows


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
    require(bool(index) and all(key.strip() for key in index) and len(index) == len(rows), f"Thiếu hoặc trùng {field}")
    return index


def select_runs(rows: list[Row], split: str = "test") -> dict[str, list[Row]]:
    """Mỗi bộ mã hóa có đúng tập seed quy định trong giao thức."""
    protocol = config("config/retrieval.json")
    require(split in ("test", "val"), "Sai tập truy vấn")
    recipe = protocol["training"]
    batch = recipe["microbatch"] * recipe["grad_accum"]
    require(batch == recipe["effective_batch_size"] == 16 and recipe["steps_per_seed"] * batch
            == protocol["dataset"]["train_queries"] == 10000, "Sai lịch học truy xuất")
    require(recipe["seeds"] == [17, 42, 73] and recipe["temperature"] == 0.07, "Sai giao thức Vi-WIT")
    groups: dict[str, list[Row]] = {name: [] for name in protocol["systems"]}
    for row in rows:
        if (row["phase"], row["split"]) != ("full", split):
            continue
        name = row["system"]
        require(name in groups, f"Hệ thống lạ {name}")
        require((row["queries"], row["passages"]) == ("1000", "50000"), "Sai kích thước Vi-WIT")
        r1, r5, r10, mrr = (float(row[key]) for key in METRICS)
        require(0 <= r1 <= r5 <= r10 <= 1 and r1 <= mrr <= r10, f"Sai điểm {name}")
        require(0 <= float(row["empty_rate"]) <= 1 - r10 + 1e-10, "Sai tỷ lệ danh sách rỗng")
        require(0 <= float(row["query_p50_ms"]) <= float(row["query_p95_ms"]) < math.inf, "Sai độ trễ")
        groups[name].append(row)
    for name, runs in groups.items():
        actual = sorted(int(row["seed"]) for row in runs)
        require(actual == sorted(protocol["systems"][name]["seeds"]), f"Sai seed của {name}")
    return groups


def verify_retrieval() -> dict[str, Row]:
    """Tính lại trung bình, độ lệch chuẩn giữa seed và hiệu ghép cặp."""
    rows = records("retrieval/all_runs.csv")
    validation = select_runs(rows, "val")
    groups = select_runs(rows)
    summary = by_key(records("retrieval/summary.csv"), "system")
    spread = by_key(records("retrieval/seed_sd.csv"), "system")
    require(groups.keys() == summary.keys() and len(groups) == 8, "Thiếu bộ truy xuất")
    require(set(spread) == {name for name, runs in groups.items() if len(runs) > 1}, "Sai bảng seed")
    seen = set()
    for name, runs in groups.items():
        target = summary[name]
        require(sorted(target["seeds"].split(",")) == sorted(r["seed"] for r in runs), "Sai seed tổng hợp")
        if len(runs) > 1:
            weights = by_key(validation[name], "seed")
            for row in runs:
                key = row["weights_sha256"]
                require(key not in seen and len(key) == 64 and set(key) <= set("0123456789abcdef")
                        and key == weights[row["seed"]]["weights_sha256"], "Sai checkpoint theo seed")
                seen.add(key)
        require(len(runs) == int(target["num_runs"]), name)
        for key in METRICS:
            values = [float(row[key]) for row in runs]
            close(fmean(values), float(target[key]), name + key)
            if len(values) > 1:
                close(fmean(values), float(spread[name]["mean_" + key]), name + key)
                close(stdev(values), float(spread[name]["sd_" + key]), name + key)
        for key in ("query_p50_ms", "query_p95_ms"):
            close(fmean(float(row[key]) for row in runs), float(target[key]), key, 0.0051)
        peak = max(int(row["peak_vram_bytes"]) for row in runs) / 2**30
        close(peak, float(target["peak_vram_gib"]), name, 0.0051)
    for table, total in (("paired_ci", 5), ("cross_paired_ci", 12)):
        pairs = records(f"retrieval/{table}.csv")
        require(len(pairs) == len({(p["system_A"], p["system_B"]) for p in pairs}) == total,
                f"Thiếu hoặc lặp đối chứng {table}")
        _check_intervals(pairs, summary, METRICS[2:] if table == "paired_ci" else METRICS)
    return summary


def _check_intervals(pairs: list[Row], summary: dict[str, Row], metrics: tuple[str, ...]) -> None:
    """Đối chiếu hiệu A trừ B với khoảng 95% đã công bố."""
    for pair in pairs:
        left, right = (summary[pair[k]] for k in ("system_A", "system_B"))
        for key in metrics:
            prefix = key.replace("recall@", "r").replace("@", "")
            delta = float(pair["delta_" + key])
            close(float(left[key]) - float(right[key]), delta, key, 0.0000151)
            lo, hi = (float(pair[prefix + "_ci95_" + bound]) for bound in ("low", "high"))
            require(-1 <= lo <= delta <= hi <= 1, f"Sai khoảng {key}")


def _check_training(gen: dict[str, Any]) -> None:
    """Kiểm tra nguồn adapter, số cập nhật và các lô không đủ kích thước."""
    base, raft, branch = gen["G1_Q1"], gen["V6-RAFT"], gen["B1_B2_B3"]
    train = config("config/train.json")
    args = train["training_arguments"]
    adapter = config("config/adapter_config.json")
    test = config("config/full_test.json")
    require(base["rows"] == raft["rows"] == gen["data"]["train"] == 94884
            and base["effective_batch"] == 16 and base["updates"] == raft["updates"]
            == math.ceil(base["rows"] / base["effective_batch"]), "Sai lịch học đầy đủ")
    require((base["rank"], base["alpha"], base["dropout"]) == (16, 32, 0.05)
            == (adapter["r"], adapter["lora_alpha"], adapter["lora_dropout"])
            and adapter["base_model_name_or_path"] == train["model"]["id"]
            and test["runtime"]["model_signature"] == train["model"], "Sai mô hình hoặc LoRA")
    require(raft["parent"] == "G0" and branch["parent"] == "G1"
            and (raft["with_context"], raft["hidden_context"]) == (0.9, 0.1)
            and (raft["weight_Q3"], raft["weight_Jina"]) == (0.55, 0.45), "Sai giao thức RAFT")
    batch = args["per_device_train_batch_size"] * args["gradient_accumulation_steps"]
    require(branch["rows"] == train["rows"] == 2017 and batch == 16
            and math.ceil(train["rows"] / batch) == branch["updates"] == train["optimizer_steps"]
            == args["max_steps"] == 127 and args["seed"] == args["data_seed"] == train["seed"] == 42
            and args["learning_rate"] == 2e-5, "Sai lịch học tiếp")
    require(test["split"] == "test" and test["n"] == gen["data"]["test"]
            and test["batch"] == {"B1": 1, "B2": 1, "B3": 32}
            and test["tail_B3"] == test["n"] % test["batch"]["B3"], "Sai lô suy luận")
    require(test["h1"]["rrf_k"] == raft["rrf_k"] == config("config/stage2.json")["h1_rrf_k"] == 60
            and train["train_max_passages"] == 2 and test["k"] == test["h1"]["max_evidence_passages"] == 4,
            "Sai ngân sách bằng chứng")
    for model in ("pangea", "qwen"):
        rows = records(f"training/{model}.csv")
        require([int(r["step"]) for r in rows] == list(range(20, base["updates"] + 1, 20)),
                f"Sai bước ghi loss {model}")
        require(all(0 <= float(r[k]) < math.inf for r in rows for k in ("loss", "grad_norm", "learning_rate")),
                f"Sai nhật ký {model}")


def _check_predictions(models: dict[str, Row], n: int) -> None:
    """Nối bảng tổng với cột dự đoán và điểm A2 từng nhánh."""
    path = ROOT / "SourceCode/ragaware_final/results/201FINAL.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    semantic = config("vqa/semantic.json")
    scoring = config("config/semantic.json")
    require(scoring["n_per_arm"] == n and scoring["split"] == "Test", "Sai mẫu số chấm ngữ nghĩa")
    # mBERT tầng 9 dùng cho đối chứng phụ. Bảng chín mô hình dùng E5 tầng 12.
    for arm in ("B1", "B2", "B3"):
        row = models[arm]
        require(row["column"] == arm and row["source_SHA256"] == digest, f"Sai nguồn {arm}")
        for key, field, scale in (("em", "EM_pct_A2", 100), ("f1", "TokenF1_pct_A2", 100),
                                  ("bleu", "BLEU4_A2", 1), ("rougeL_f1", "ROUGE_L_A2", 1)):
            close(semantic[arm][key] * scale, float(row[field]), arm + key, 1e-9)


def verify_answers() -> dict[str, Row]:
    """Đối chiếu số câu, điểm từng nhánh và các chủ đề với bảng tổng."""
    models = by_key(records("vqa/models.csv"), "model")
    generation = config("config/generation.json")
    graph = config("vqa/graph.json")["overall"]
    n = generation["data"]["test"]
    require(len(models) == 9 and models.keys() == generation["models"].keys(), "Thiếu cấu hình VQA")
    require(graph["n"] == n == 20418 and graph["groups"] == 4263, "Sai mẫu số")
    require(all(int(m["n"]) == n for m in models.values()), "Sai số câu VQA")
    _check_training(generation)
    _check_predictions(models, n)
    topics = by_key(records("vqa/topics.csv"), "id")
    require(len(topics) == 12 and sum(int(t["n"]) for t in topics.values()) == n, "Sai chủ đề")
    for arm in ("G1", "G1+Flat", "V6-RAFT", "B1", "B2", "B3"):
        score = sum(float(t[arm]) * int(t["n"]) for t in topics.values()) / n
        close(score, float(models[arm]["TokenF1_pct_A2"]), arm, 0.0051)
    for i, arm in enumerate(("B1", "B2", "B3")):
        for key, field in (("token_f1", "TokenF1_pct_A2"), ("em", "EM_pct_A2")):
            close(graph[key][i] * 100, float(models[arm][field]), arm, 1e-9)
    pairs = records("vqa/report_ci.csv")
    expected = {("F1_pp", "B2", b) for b in ("B1", "G1", "G1+Flat")}
    expected.update(("E5_x100", "V6-RAFT", b) for b in ("G1", "G1+Flat"))
    expected.update({("F1_pp", "B3", "B2"), ("F1_pp", "G1", "G0")})
    require(len(pairs) == len(expected) and {(p["metric"], p["a"], p["b"]) for p in pairs} == expected,
            "Sai cặp đối chứng VQA")
    for pair in pairs:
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
    """Đòi hỏi đủ tệp công bố và đối chiếu những bảng giữ nguyên byte gốc."""
    manifest = config("sha256.json")
    required = {"report.pdf", "latex/main.tex", "latex/references.bib", "sources.json", "config/retrieval.json",
                "config/generation.json", "vqa/models.csv", "retrieval/summary.csv",
                "retrieval/all_runs.csv", "vqa/report_ci.csv", "vqa/em_states.csv", "vqa/paired_counts.csv"}
    actual = {
        p.relative_to(RESULTS).as_posix()
        for p in RESULTS.rglob("*")
        if p.is_file() and p.suffix in {".json", ".csv", ".svg", ".pdf", ".tex", ".bib", ".jpeg"}
        and p != RESULTS / "sha256.json"
    }
    require(required <= actual == manifest.keys(), "Danh sách SHA-256 không khớp bộ kết quả")
    for name, expected in manifest.items():
        path = (RESULTS / name).resolve()
        require(path.is_relative_to(RESULTS), f"Sai đường dẫn {name}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"SHA-256 lệch tại {name}")
    original = config("sources.json")["sha256"]
    for key in ("all_runs", "cross_paired_ci", "paired_ci", "seed_sd", "summary"):
        source = f"experiment/retrieval/stage1_viwit_{key}.csv"
        require(original[source] == manifest[f"retrieval/{key}.csv"], f"Lệch bảng gốc {key}")
    require(original["vqa/models.csv"] == manifest["vqa/models.csv"], "Bảng VQA thay đổi")


if __name__ == "__main__":
    verify_files()
    print(f"Vi-WIT · {len(verify_retrieval())} hệ thống, 16 lượt test")
    print(f"VietCultureVQA · {len(verify_answers())} cấu hình, 20.418 câu mỗi cấu hình")
