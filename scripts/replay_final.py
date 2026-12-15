"""Đối chiếu điểm A2 từng câu với bảng chín cấu hình DS201."""
from __future__ import annotations

import csv
import json
import math
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "SourceCode/ragaware_final"
SCORER = FINAL / "runtime/project/src/ds201_temporal_learning/ServiceAdapters/vcvqa_native/score_vqa.py"
answer_scores = runpy.run_path(str(SCORER))["answer_scores"]

ARMS = ("B1", "B2", "B3")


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


def main() -> None:
    """Kiểm tra hồ sơ trước khi so điểm với bảng tổng hợp."""
    runpy.run_path(str(FINAL / "verify.py"))["verify"]()
    conf = json.loads((FINAL / "configs/full_test.json").read_bytes())
    count = conf["n"]
    if count % conf["batch"]["B3"] != conf["tail_B3"]:
        raise ValueError("Sai kích thước lô cuối")
    test = json.loads((FINAL / "results/test.json").read_bytes())["overall"]
    if test["abstained"] != [0, 0, 0] or test["groups"] != conf["groups"]:
        raise ValueError("Không thể suy ra trạng thái từ chối hoặc nhóm ảnh")
    with (ROOT / "experiment/DS201_VQA_9_Experiments.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    summary = {r["model"]: r for r in rows}
    if len(rows) != 9 or len(summary) != 9 or any(int(r["n"]) != count for r in rows):
        raise ValueError("Sai bảng tổng hợp")
    results = replay(FINAL / "results/201FINAL.csv", count)
    for i, arm in enumerate(ARMS):
        for score, field, metric in zip(results[arm], ("EM_pct_A2", "TokenF1_pct_A2"),
                                         ("em", "token_f1"), strict=True):
            for expected in (float(summary[arm][field]) / 100, test[metric][i]):
                if not math.isclose(score, expected, rel_tol=0, abs_tol=1e-10):
                    raise ValueError(f"{arm} {field}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
