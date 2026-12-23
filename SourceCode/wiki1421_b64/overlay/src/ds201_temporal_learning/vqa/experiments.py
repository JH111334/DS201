"""Hợp đồng CPU cho các lượt đối chứng CulturalPangea trên validation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

JsonScalar = str | int | float | bool | None
JsonValue = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonRecord = dict[str, JsonValue]
JsonView = Mapping[str, JsonValue]

PLAN_SCHEMA = "ds201-pangea-rag-experiment-v1"
RUN_SCHEMA = "ds201-pangea-rag-arm-receipt-v1"
ROLE_CAPS = {"DEV_A96": 96, "DEV_B64": 64, "DEV_PROMPT32": 32, "DEV_CONFIRM96": 96}
ORACLE_CAP = 12
STAGE2_PHASES = ("STAGE2", "STAGE2_B64")
CAPS = {
    "A": 384,
    "B": 128,
    "P": 128,
    "CONFIRM": 576,
    "ORACLE": ORACLE_CAP,
    "STAGE2": 384,
    "STAGE2_B64": 320,
}
ROLES = {
    "A": "DEV_A96",
    "B": "DEV_B64",
    "P": "DEV_PROMPT32",
    "CONFIRM": "DEV_CONFIRM96",
    "ORACLE": "DEV_A96",
    "STAGE2": "DEV_A96",
    "STAGE2_B64": "DEV_B64",
}
PASSAGE_KEYS = {"unit_id", "doc_id", "text", "source_url"}
SHA = re.compile(r"[0-9a-f]{64}")


def file_sha256(path: Path) -> str:
    """Băm nội dung thực của một file local."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value: Any) -> bytes:
    """Mã hóa JSON ổn định để fingerprint."""
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def fingerprint(value: Any) -> str:
    """Băm một giá trị JSON đã chuẩn hóa."""
    return hashlib.sha256(json_bytes(value)).hexdigest()


def text_sha256(value: str) -> str:
    """Băm trực tiếp byte UTF-8 của prompt native."""
    return hashlib.sha256(value.encode()).hexdigest()


def valid_sha(value: Any) -> bool:
    """Chỉ chấp nhận SHA-256 hex thường."""
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def require(condition: Any, message: str) -> None:
    """Dừng sớm khi một điều kiện hợp đồng sai."""
    if not condition:
        raise ValueError(message)


def read_jsonl(path: Path) -> list[JsonRecord]:
    """Đọc JSONL thành danh sách object."""
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for index, line in enumerate(stream, 1):
            row = json.loads(line)
            require(isinstance(row, dict), f"JSONL phải chứa object: dòng {index}")
            rows.append(row)
    return rows


def indexed(rows: Iterable[JsonRecord], key: str = "query_id") -> dict[str, JsonRecord]:
    """Lập bảng ánh xạ khóa duy nhất và có thứ tự."""
    result: dict[str, JsonRecord] = {}
    for row in rows:
        identifier = row.get(key)
        require(isinstance(identifier, str) and identifier.strip(), f"Thiếu khóa {key}")
        require(identifier not in result, f"Trùng {key}: {identifier}")
        result[identifier] = row
    return result


def normalize_roles(raw: JsonView) -> dict[str, list[dict[str, str]]]:
    """Kiểm membership và tách nhóm ảnh giữa các vai trò Dev."""
    roles = {}
    for role, limit in ROLE_CAPS.items():
        values = raw.get(role)
        require(isinstance(values, list) and len(values) <= limit, f"Sai kích thước {role}")
        by_id = indexed(values)
        for row in by_id.values():
            require(row.get("split") == "validation", "Chỉ nhận validation")
            require(
                isinstance(row.get("image_group_id"), str) and row["image_group_id"].strip(),
                "Thiếu image_group_id",
            )
            require(valid_sha(row.get("image_sha256")), "Thiếu SHA-256 của ảnh")
        roles[role] = [
            {k: row[k] for k in ("query_id", "image_group_id", "image_sha256", "split")}
            for row in by_id.values()
        ]
    primary = ("DEV_A96", "DEV_B64", "DEV_CONFIRM96")
    for key in ("query_id", "image_group_id", "image_sha256"):
        selected: set[str] = set()
        for role in primary:
            current = {item[key] for item in roles[role]}
            require(not (current & selected), f"Overlap {key} giữa các vai trò Dev")
            selected |= current
    tuning = {row["query_id"]: row for row in roles["DEV_A96"]}
    require(
        all(tuning.get(row["query_id"]) == row for row in roles["DEV_PROMPT32"]),
        "DEV_PROMPT32 phải là tập con cùng provenance của DEV_A96",
    )
    return roles


def limit_packet(row: JsonView, k: int) -> JsonRecord:
    """Giữ thứ tự candidate và chỉ truyền các trường evidence native."""
    require(k in (0, 1, 2, 4), "K ngoài cấu hình đăng ký")
    require(set(row) == {"query_id", "candidate_doc_ids", "passages"}, "Sai schema packet")
    docs, passages = row["candidate_doc_ids"], row["passages"]
    require(isinstance(docs, list) and len(docs) <= 10, "Sai số candidate documents")
    require(all(isinstance(value, str) and value for value in docs), "doc_id không hợp lệ")
    require(len(set(docs)) == len(docs), "Trùng doc_id")
    require(isinstance(passages, list) and len(passages) <= 4, "Sai số đoạn evidence")
    seen = set()
    for passage in passages:
        require(isinstance(passage, dict) and set(passage) == PASSAGE_KEYS, "Sai schema đoạn")
        require(
            all(isinstance(value, str) and value.strip() for value in passage.values()),
            "Trường của đoạn evidence rỗng",
        )
        unit, doc = passage["unit_id"], passage["doc_id"]
        require(unit not in seen and doc in docs, "Evidence trùng hoặc ngoài candidate pool")
        parsed = urlsplit(passage["source_url"])
        require(parsed.scheme in {"https", "http"} and parsed.hostname, "source_url không hợp lệ")
        seen.add(unit)
    return {"query_id": row["query_id"], "candidate_doc_ids": docs, "passages": passages[:k]}


@dataclass(frozen=True, slots=True)
class Arm:
    """Một cấu hình sinh kết quả đã định danh trong protocol."""

    name: str
    adapter: str
    k: int
    prompt: str


def arms_for(phase: str, k: int | None, prompt: str, control: bool) -> list[Arm]:
    """Chọn đúng ma trận đối chứng và giới hạn các nhánh được duyệt."""
    require(phase in ROLES, "Pha không nằm trong protocol Dev")
    require(not control or phase == "CONFIRM", "Control chỉ dùng cho confirmation")
    if phase == "A":
        require(k is None and prompt == "P0", "EXP-A dùng P0 và các mức K cố định")
        return [Arm(f"K{depth}", "A", depth, "P0") for depth in (0, 1, 2, 4)]
    if phase == "ORACLE":
        require(k is None and prompt == "P0", "Oracle dùng cùng P0 và adapter cha EXP-A")
        return [Arm("K0", "A", 0, "P0"), Arm("ORACLE", "A", 4, "P0")]
    if phase in STAGE2_PHASES:
        require(k in (1, 2, 4) and prompt == "P1", "Stage 2 cần P1 và K đã khóa")
        require(phase != "STAGE2_B64" or k == 1, "B64 dùng đúng K=1 của A96")
        assert k is not None
        count = 5 if phase == "STAGE2_B64" else 4
        return [Arm(f"B{i}", "A", k if i else 0, "P1") for i in range(count)]
    require(k in (1, 2, 4), "Cần K* dương đã khóa")
    assert k is not None
    if phase == "B":
        require(prompt == "P0", "EXP-B dùng P0 để đồng nhất với EXP-A")
        return [Arm("K0", "A", 0, "P0"), Arm(f"K{k}", "A", k, "P0")]
    if phase == "P":
        require(prompt == "P0", "EXP-P dùng mặc định để so đúng P0/P1")
        return [Arm(f"{p}_K{depth}", "A", depth, p) for p in ("P0", "P1") for depth in (0, k)]
    require(prompt in {"P0", "P1"}, "Prompt chưa được khóa")
    return [
        Arm(f"{adapter}{suffix}", adapter, depth, prompt)
        for adapter in ("A", "B", "C")
        if adapter != "C" or control
        for suffix, depth in enumerate((0, k))
    ]


def arm_cache_key(common: JsonView, arm: JsonView) -> str:
    """Định danh theo artifact thực và input hiệu dụng, không theo tên arm."""
    return fingerprint(
        {
            "common": common,
            "effective_arm": {
                key: arm[key]
                for key in (
                    "packets_sha256",
                    "adapter_sha256",
                    "adapter_config_sha256",
                    "prompt_sha256",
                )
            },
        }
    )


def _validate_oracle(ids: list[str], phase: str, plan: Any) -> None:
    """Xác nhận nguồn duyệt và các giới hạn sử dụng cache."""
    if phase == "ORACLE":
        review = plan["oracle_provenance"]
        require(
            plan.get("generation_calls_max") == len(ids) and plan.get("cached_only_arms") == ["K0"],
            "Oracle bắt buộc dùng lại Closed và chỉ sinh một lượt mỗi query",
        )
        require(
            review.get("status") == "OWNER_REVIEWED"
            and isinstance(review.get("reviewer"), str)
            and review["reviewer"].strip()
            and all(
                valid_sha(review.get(key))
                for key in (
                    "source_plan_sha256",
                    "review_sha256",
                    "corpus_sha256",
                    "closed_receipt_sha256",
                    "closed_source_predictions_sha256",
                    "closed_subset_predictions_sha256",
                )
            ),
            "Thiếu provenance Oracle đã duyệt",
        )
        require(
            review["corpus_sha256"] == plan["index_identity"].get("corpus_sha256"),
            "Corpus Oracle khác corpus H1 EXP-A",
        )


def _validate_arms(*, arms: Any, common: dict[str, str], expected: Any, phase: str, plan: Any) -> None:
    """Kiểm tra ma trận nhánh, khóa cache và đường dẫn packet."""
    for raw, item in zip(arms, expected, strict=True):
        require(
            all(
                raw.get(key) == val
                for key, val in (
                    ("name", item.name),
                    ("adapter", item.adapter),
                    ("k", item.k),
                    ("prompt", item.prompt),
                )
            ),
            "Sai ma trận arm",
        )
        require(
            all(
                valid_sha(raw.get(key))
                for key in (
                    "packets_sha256",
                    "adapter_sha256",
                    "adapter_config_sha256",
                    "prompt_sha256",
                )
            ),
            "Sai digest của arm",
        )
        require(
            raw["prompt_sha256"] == text_sha256(plan["prompts"][item.prompt]), "Prompt hash sai"
        )
        require(raw.get("cache_key") == arm_cache_key(common, raw), "Sai cache key của arm")
        if phase in STAGE2_PHASES:
            require(raw.get("packet_file") == f"{item.name}.jsonl", "Packet Stage 2 sai đường dẫn")


def validate_plan(plan: JsonView) -> list[str]:
    """Kiểm lại plan trước khi chạy hoặc đọc cache."""
    require(
        plan.get("schema_version") == PLAN_SCHEMA and plan.get("split") == "validation",
        "Chỉ nhận plan Dev đã định danh",
    )
    phase = plan.get("phase")
    require(phase in ROLES and plan.get("role") == ROLES[phase], "Vai trò plan sai")
    rows = plan["queries"]
    ids = list(indexed(rows))
    require(0 < len(ids) <= ROLE_CAPS[plan["role"]], "Số câu ngoài giới hạn")
    require(
        all(
            row.get("split") == "validation"
            and valid_sha(row.get("image_sha256"))
            and row.get("image_group_id")
            for row in rows
        ),
        "Hỏng lineage query hoặc ảnh",
    )
    expected = arms_for(phase, plan.get("k_star"), plan["selected_prompt"], plan["include_control"])
    arms = plan["arms"]
    new_arms = 1 if phase == "ORACLE" else len(expected)
    require(len(arms) == len(expected) and new_arms * len(ids) <= CAPS[phase], "Vượt ngân sách")
    _validate_oracle(ids, phase, plan)
    common = plan["identity"]
    if phase in STAGE2_PHASES:
        require(
            valid_sha(plan.get("stage2_receipt_sha256"))
            and plan["stage2_receipt_sha256"] == common.get("stage2_receipt_sha256"),
            "Plan thiếu lineage Stage 2",
        )
    if phase == "STAGE2_B64":
        require(
            len(ids) == ROLE_CAPS["DEV_B64"]
            and new_arms * len(ids) == plan.get("generation_calls_max")
            and valid_sha(plan.get("stage2_guard_receipt_sha256"))
            and plan["stage2_guard_receipt_sha256"] == common.get("stage2_guard_receipt_sha256"),
            "B64 cần đủ cohort và receipt riêng cho Graph có guard",
        )
    if phase == "ORACLE":
        require(
            common.get("oracle_provenance_sha256") == fingerprint(plan["oracle_provenance"]),
            "SHA provenance Oracle không khớp",
        )
    require(common.get("queries_sha256") == fingerprint(rows), "Query fingerprint không khớp")
    require(common.get("runtime_sha256") == fingerprint(plan["runtime"]), "Runtime hash không khớp")
    require(
        common.get("baseline_pins_sha256") == fingerprint(plan["baseline_pins"]),
        "Baseline pins sai hash",
    )
    require(
        common.get("index_identity_sha256") == fingerprint(plan["index_identity"])
        and valid_sha(plan.get("h1_receipt_sha256")),
        "Thiếu H1 receipt hoặc index identity",
    )
    require(
        all(
            valid_sha(common.get(key))
            for key in (
                "runtime_sha256",
                "protocol_sha256",
                "roles_sha256",
                "baseline_pins_sha256",
                "index_identity_sha256",
            )
        ),
        "Thiếu các runtime/source pin",
    )
    _validate_arms(arms=arms, common=common, expected=expected, phase=phase, plan=plan)
    return ids


def load_arm_packets(
    folder: Path, arm: JsonView, ids: Sequence[str]
) -> list[JsonRecord]:
    """Đọc packet đã băm và kiểm lại đúng thứ tự ID trước khi gọi runner."""
    name = arm.get("packet_file", f"packets-K{arm['k']}.jsonl")
    path = folder / name
    require(path.resolve().parent == folder.resolve(), "Packet nằm ngoài thư mục plan")
    require(file_sha256(path) == arm["packets_sha256"], "Packet hash không khớp arm")
    rows = read_jsonl(path)
    require(list(indexed(rows)) == list(ids), "Sai thứ tự hoặc tập hợp query ID")
    require(all(limit_packet(row, arm["k"]) == row for row in rows), "Sai ngân sách packet")
    return rows


def scope_score(rows: JsonView, ids: Sequence[str]) -> float:
    """Điểm mean F1 theo đúng tập query đã đóng băng."""
    require(set(rows) == set(ids) and ids, "Scores thiếu/thừa ID")
    values = [rows[qid]["token_f1"] for qid in ids]
    require(
        all(
            type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1
            for value in values
        ),
        "Token F1 ngoài phạm vi",
    )
    return math.fsum(values) / len(ids)
