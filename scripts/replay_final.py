"""Đối chiếu điểm A2 từng câu với bảng chín cấu hình DS201."""
from __future__ import annotations

import csv
import json
import math
import runpy
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "SourceCode/ragaware_final"
SCORER = FINAL / "runtime/project/src/ds201_temporal_learning/ServiceAdapters/vcvqa_native/score_vqa.py"
answer_scores = runpy.run_path(str(SCORER))["answer_scores"]

ARMS = ("B1", "B2", "B3")
MODELS = frozenset((*ARMS, "Q0", "Q1", "G0", "G1", "G1+Flat", "V6-RAFT"))


class A2Score(NamedTuple):
    """Hai điểm A2 ở thang [0, 1], theo đúng thứ tự trả về của scorer."""

    em: float
    token_f1: float


def replay(path: Path, count: int) -> dict[str, tuple[float, float]]:
    """Dùng bản xuất không có lượt từ chối, giữ nguyên chuỗi NA và dấu tiếng Việt."""
    ids: set[str] = set()
    totals = {arm: [0.0, 0.0] for arm in ARMS}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["query_id", "reference", *ARMS]:
            raise ValueError("Sai cột dự đoán")
        for row in reader:
            key = row["query_id"]
            if not key or key in ids or None in row or any(not v or not v.strip() for v in row.values()):
                raise ValueError("Câu hỏi trùng hoặc thiếu dữ liệu")
            ids.add(key)
            for arm in ARMS:
                em, f1 = answer_scores(row[arm], row["reference"], False)
                totals[arm][0] += em
                totals[arm][1] += f1
    if len(ids) != count or not ids:
        raise ValueError("Sai số câu hỏi")
    return {arm: (em / count, f1 / count) for arm, (em, f1) in totals.items()}


def _read_summary(path: Path, count: int) -> dict[str, A2Score]:
    """Kiểm đủ chín cấu hình trước khi đổi phần trăm sang tỷ lệ."""
    summary: dict[str, A2Score] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not {"model", "n", "EM_pct_A2", "TokenF1_pct_A2"} <= set(header):
            raise ValueError("Sai cột bảng tổng hợp")
        for row in reader:
            model = row["model"]
            if model in summary or None in row or None in row.values() or int(row["n"]) != count:
                raise ValueError("Sai bảng tổng hợp")
            score = A2Score(float(row["EM_pct_A2"]) / 100, float(row["TokenF1_pct_A2"]) / 100)
            if not all(0 <= value <= 1 for value in score):
                raise ValueError(f"{model} có điểm A2 ngoài miền hợp lệ")
            summary[model] = score
    if summary.keys() != MODELS:
        raise ValueError("Sai danh sách cấu hình")
    return summary


def _read_reference(folder: Path) -> tuple[int, dict[str, A2Score]]:
    """Đối chiếu mẫu số và lô cuối với hợp đồng giải mã đã lưu."""
    conf = json.loads((folder / "configs/full_test.json").read_bytes())
    batch = json.loads((folder / "receipts/B3/contract.json").read_bytes())
    test = json.loads((folder / "results/test.json").read_bytes())["overall"]
    count = conf["n"]
    width = conf["batch"]["B3"]
    if conf["split"] != "test" or set(conf["arms"]) != set(ARMS) or count != test["n"]:
        raise ValueError("Sai phạm vi đánh giá")
    if width <= 0 or width != batch["decode_batch_size"] or count % width != conf["tail_B3"]:
        raise ValueError("Sai kích thước lô cuối")
    if conf["tail_B3"] and conf["tail_B3"] not in batch["allowed_decode_widths"]:
        raise ValueError("Lô cuối nằm ngoài hợp đồng giải mã")
    if test["abstained"] != [0] * len(ARMS) or test["groups"] != conf["groups"]:
        raise ValueError("Không thể suy ra trạng thái từ chối hoặc nhóm ảnh")
    reference = {
        arm: A2Score(em, f1)
        for arm, em, f1 in zip(ARMS, test["em"], test["token_f1"], strict=True)
    }
    return count, reference


def verify_results() -> dict[str, tuple[float, float]]:
    """Chấm B1–B3 trên CPU và đối chiếu cả bảng chín cấu hình lẫn hồ sơ từng nhánh."""
    runpy.run_path(str(FINAL / "verify.py"))["verify"]()
    count, reference = _read_reference(FINAL)
    summary = _read_summary(ROOT / "experiment/DS201_VQA_9_Experiments.csv", count)
    results = replay(FINAL / "results/201FINAL.csv", count)
    for arm, values in results.items():
        for source, expected in (("bảng", summary[arm]), ("hồ sơ", reference[arm])):
            for metric, score, target in zip(A2Score._fields, values, expected, strict=True):
                if not math.isclose(score, target, rel_tol=0, abs_tol=1e-10):
                    raise ValueError(f"{arm} {metric} lệch với {source}")
    return results


def main() -> None:
    """Xuất tỷ lệ EM và Token F1 cho từng nhánh."""
    print(json.dumps(verify_results(), indent=2))


if __name__ == "__main__":
    main()
