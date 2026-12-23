"""Chọn các mẫu dẫn xuất mà giữ nguyên query và split A2."""

from __future__ import annotations

import re
from collections import defaultdict, deque
from collections.abc import Iterable
from pathlib import PurePosixPath
from typing import Any, TypedDict

from .experiments import fingerprint, indexed, require, valid_sha

COHORT_SCHEMA = "ds201-pangea-rag-cohorts-v1"
SPLIT_COUNTS = {"train": 94884, "validation": 20343, "test": 20418}
COHORT_SIZES = {"DEV_A96": 96, "DEV_B64": 64, "DEV_CONFIRM96": 96}
GENERIC_QUESTION = re.compile(r"^(?:đây là gì|ảnh (?:này )?chụp gì|hình (?:ảnh )?này là gì)[?.!]*$")


class SplitManifest(TypedDict):
    """Mã câu được đóng băng cho từng phân tập."""

    query_ids: dict[str, list[str]]


class Exposure(TypedDict):
    """Lịch sử truy vấn từng dùng để chọn cấu hình."""

    query_ids: list[str]
    complete: bool
    provenance: str
    source_sha256: list[str]


class QueryRow(TypedDict):
    """Hai trường bắt buộc để phân nhóm câu hỏi theo ảnh."""

    image_path: str
    question: str

class CohortRow(TypedDict):
    """Khóa truy vấn và nhóm ảnh phục vụ đối chứng theo cặp."""

    query_id: str
    image_group_id: str
    image_sha256: str


def image_path(row: QueryRow) -> str:
    """Lấy đường dẫn tương đối canonical đang có trong A2."""
    value = row.get("image_path")
    require(isinstance(value, str) and bool(value), "Thiếu image_path")
    path = PurePosixPath(value)
    require(
        path.parts[:1] == ("images",)
        and len(path.parts) > 1
        and path.as_posix() == value
        and ".." not in path.parts
        and not any(char in value for char in "\\:\0"),
        "image_path phải nằm dưới images/ của A2",
    )
    return value


def split_membership(
    splits: SplitManifest, query_ids: set[str], *, expected_counts: dict[str, int]
) -> dict[str, str]:
    """Đối chiếu đúng thành viên và số lượng các split gốc."""
    source = splits.get("query_ids")
    require(isinstance(source, dict) and set(source) == set(expected_counts), "Sai tên split A2")
    members: dict[str, str] = {}
    for split, limit in expected_counts.items():
        ids = source[split]
        require(isinstance(ids, list) and len(ids) == limit, f"Sai số query của {split}")
        for uid in ids:
            require(isinstance(uid, str) and uid in query_ids, f"ID lạ trong {split}")
            require(uid not in members, f"Trùng ID giữa hoặc trong split: {uid}")
            members[uid] = split
    require(set(members) == query_ids, "Thiếu thành viên split A2")
    return members


def connect_groups(
    lineage: Iterable[dict[str, Any]], image_paths: set[str]
) -> tuple[dict[str, tuple[str, str]], bool]:
    """Gộp nhóm gần trùng đã khai báo và SHA ảnh bằng bao đóng bắc cầu."""
    rows = indexed(lineage, "image_path")
    require(set(rows) == image_paths, "Lineage phải phủ đúng toàn bộ đường dẫn ảnh A2")
    parents: dict[str, str] = {}

    def root(key: str) -> str:
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    hashes: dict[str, str] = {}
    for path, row in sorted(rows.items()):
        image_path(row)
        sha = row.get("image_sha256", row.get("sha256"))
        require(valid_sha(sha), "SHA ảnh không hợp lệ")
        if "image_sha256" in row and "sha256" in row:
            require(row["image_sha256"] == row["sha256"], "Hai trường SHA ảnh mâu thuẫn")
        hashes[path] = sha
        sha_root = root(sha)
        group = row.get("image_group_id")
        if group is not None:
            require(isinstance(group, str) and bool(group.strip()), "Nhóm ảnh không hợp lệ")
            group_root = root(f"group:{group}")
            low, high = sorted((sha_root, group_root))
            parents[high] = low
    resolved = {path: (sha, root(sha)) for path, sha in hashes.items()}
    near_witness = len(set(hashes.values())) > len({value[1] for value in resolved.values()})
    return resolved, near_witness


def question_stratum(query: QueryRow) -> str:
    """Giữ phân loại câu hỏi nếu manifest có, nếu thiếu dùng heuristic câu chung."""
    for field in ("question_type", "category"):
        if isinstance(query.get(field), str) and query[field].strip():
            return query[field].strip().casefold()
    question = " ".join(query["question"].casefold().split())
    return "generic_heuristic" if GENERIC_QUESTION.fullmatch(question) else "other_heuristic"


def stratified_order(
    rows: list[CohortRow], queries: dict[str, QueryRow], seed: int
) -> list[CohortRow]:
    """Xen kẽ theo loại câu hỏi và tạo thứ tự cố định trong mỗi loại."""
    groups: dict[str, deque[CohortRow]] = defaultdict(deque)
    for row in sorted(rows, key=lambda item: fingerprint([seed, item["query_id"]])):
        groups[question_stratum(queries[row["query_id"]])].append(row)
    ordered: list[CohortRow] = []
    active = deque(groups[name] for name in sorted(groups))
    while active:
        subgroup = active.popleft()
        ordered.append(subgroup.popleft())
        if subgroup:
            active.append(subgroup)
    return ordered


def historical_exposure(
    exposure: Exposure | None, members: dict[str, str]
) -> tuple[set[str], bool]:
    """Chỉ đánh dấu xác nhận độc lập khi đã có hồ sơ phạm vi đầy đủ."""
    if exposure is None:
        return set(), False
    rows = exposure.get("query_ids")
    require(isinstance(rows, list), "Thiếu danh sách ID từng dùng để chọn cấu hình")
    require(all(isinstance(uid, str) and uid in members for uid in rows), "ID exposure ngoài A2")
    require(len(set(rows)) == len(rows), "ID exposure trùng")
    require(type(exposure.get("complete")) is bool, "Thiếu cờ complete của exposure")
    require(
        isinstance(exposure.get("provenance"), str) and exposure["provenance"].strip(),
        "Thiếu nguồn đối soát exposure",
    )
    if exposure["complete"]:
        sources = exposure.get("source_sha256")
        require(
            isinstance(sources, list) and sources and all(valid_sha(x) for x in sources),
            "Exposure đầy đủ cần hash của nguồn đối soát",
        )
    return set(rows), exposure["complete"]


def _index_split_groups(members, queries, lineage):
    """Nhận diện nhóm xuất hiện ở nhiều phân tập."""
    by_split: dict[str, list[CohortRow]] = defaultdict(list)
    grouped_splits: dict[str, set[str]] = defaultdict(set)
    sha_splits: dict[str, set[str]] = defaultdict(set)
    for uid, split in members.items():
        require(
            isinstance(queries[uid].get("question"), str) and queries[uid]["question"].strip(),
            "Câu hỏi A2 thiếu hoặc rỗng",
        )
        sha, group = lineage[image_path(queries[uid])]
        grouped_splits[group].add(split)
        sha_splits[sha].add(split)
        by_split[split].append({"query_id": uid, "image_group_id": group, "image_sha256": sha})
    cross_split = {group for group, splits in grouped_splits.items() if len(splits) > 1}
    return by_split, sha_splits, cross_split

class CohortPlan(TypedDict):
    """Phân tập sau khi loại các nhóm ảnh có nguy cơ rò rỉ."""

    schema_version: str
    status: str
    blockers: list[str]
    seed: int
    historical_exposure_status: str
    cross_split_image_groups: int
    cross_split_exact_sha256: int
    cohorts: dict[str, list[CohortRow]]


def build_cohorts(
    queries: dict[str, QueryRow],
    members: dict[str, str],
    lineage: dict[str, tuple[str, str]],
    exposure: Exposure | None,
    *,
    seed: int = 42,
    role_sizes: dict[str, int] | None = None,
    prompt_size: int = 32,
) -> CohortPlan:
    """Khóa tập chọn cấu hình, kiểm lại và Train theo nhóm ảnh rời nhau."""
    sizes = COHORT_SIZES if role_sizes is None else role_sizes
    require(set(sizes) == set(COHORT_SIZES), "Sai vai trò của cohort")
    require(all(type(size) is int and size > 0 for size in sizes.values()), "Cỡ mẫu sai")
    require(type(prompt_size) is int and 0 < prompt_size <= sizes["DEV_A96"], "Sai cỡ prompt")
    by_split, sha_splits, cross_split = _index_split_groups(members, queries, lineage)
    exposed, complete = historical_exposure(exposure, members)
    blocked_groups = cross_split | {lineage[image_path(queries[uid])][1] for uid in exposed}
    ordered = stratified_order(by_split["validation"], queries, seed)
    distinct: list[CohortRow] = []
    used = set(blocked_groups)
    for row in ordered:
        group = row["image_group_id"]
        if group not in used:
            distinct.append(row)
            used.add(group)
    cohorts: dict[str, list[CohortRow]] = {}
    offset = 0
    for role in COHORT_SIZES:
        size = sizes[role] if role != "DEV_CONFIRM96" or complete else 0
        cohorts[role] = distinct[offset : offset + size]
        offset += size
    cohorts["DEV_PROMPT32"] = cohorts["DEV_A96"][:prompt_size]
    cohorts["TRAIN_ELIGIBLE"] = [
        row for row in by_split["train"] if row["image_group_id"] not in cross_split
    ]
    blockers = [role for role, count in sizes.items() if len(cohorts[role]) != count]
    if not cohorts["TRAIN_ELIGIBLE"]:
        blockers.append("TRAIN_ELIGIBLE")
    return {
        "schema_version": COHORT_SCHEMA,
        "status": "BLOCKED" if blockers else "COHORTS_PREPARED",
        "blockers": blockers,
        "seed": seed,
        "historical_exposure_status": "COMPLETE_WITNESS" if complete else "INCOMPLETE_WITNESS",
        "cross_split_image_groups": len(cross_split),
        "cross_split_exact_sha256": sum(len(splits) > 1 for splits in sha_splits.values()),
        "cohorts": cohorts,
    }
