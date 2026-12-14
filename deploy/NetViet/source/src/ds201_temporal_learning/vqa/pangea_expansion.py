"""Tuyển nhóm ảnh Train cho mở rộng supervision của CulturalPangea."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath
import re

from .experiments import fingerprint, require


@dataclass(frozen=True)
class ExpansionQuery:
    query_id: str
    image_path: str
    image_sha256: str
    capability: str
    category: str
    entity_group: str
    template: str


CAPABILITY_LIMITS = {
    "ATTRIBUTE_FUNCTION": 36,
    "HISTORICAL_KNOWLEDGE": 28,
    "CULTURAL_EXPLANATION": 28,
    "COMPARISON": 20,
    "VISUAL_DESCRIPTION": 12,
    "IDENTIFICATION": 4,
}
_QUESTION_TYPES = (
    ("COMPARISON", r"so sánh|khác (?:gì|biệt|nhau|với)|điểm giống|trong khi|khác thế nào"),
    ("HISTORICAL_KNOWLEDGE", r"nguồn gốc|lịch sử|thời (?:kỳ|gian|điểm|nào)|triều đại|thế kỷ|năm nào|có từ bao giờ|xuất hiện khi nào|được xây dựng khi nào"),
    ("ATTRIBUTE_FUNCTION", r"chất liệu|làm (?:bằng|từ)|nguyên liệu|công dụng|chức năng|vai trò|dùng để|sử dụng để|đặc điểm|cấu tạo|quy trình|cách làm|cách chế biến"),
    ("CULTURAL_EXPLANATION", r"ý nghĩa|vì sao|tại sao|tầm quan trọng|giá trị văn hóa|biểu tượng|phản ánh.*văn hóa|bản sắc"),
    ("VISUAL_DESCRIPTION", r"mô tả|trông như thế nào|đang (?:làm|diễn ra)|quan sát thấy|màu sắc"),
)


def capability(question: str) -> str:
    """Gợi ý loại câu từ chính văn bản để phân tầng, trước khi mở nhãn."""
    return next((name for name, pattern in _QUESTION_TYPES if re.search(pattern, question.casefold())), "IDENTIFICATION")


def expansion_candidates(
    queries: dict[str, dict], memberships: dict[str, str], image_shas: dict[str, str],
    cohorts: dict[str, list[dict]], previous: list[dict],
) -> list[ExpansionQuery]:
    held_out = {image_shas[row["image_path"]] for uid, row in queries.items() if memberships[uid] != "train"}
    excluded_groups = held_out | {row["image_sha256"] for row in previous}
    excluded_ids = {row["query_id"] for row in previous}
    excluded_entities = {PurePosixPath(row["image_path"]).parts[1:3] for row in previous}
    for role in ("DEV_A96", "DEV_B64", "DEV_PROMPT32", "DEV_CONFIRM96"):
        excluded_groups.update(row["image_sha256"] for row in cohorts[role])
    candidates = []
    for row in cohorts["TRAIN_ELIGIBLE"]:
        uid, expected = row["query_id"], row["image_sha256"]
        query = queries[uid]
        relative = query["image_path"]
        require(memberships[uid] == "train" and image_shas[relative] == expected, "Cohort lệch split hoặc SHA ảnh A2")
        if uid in excluded_ids or expected in excluded_groups:
            continue
        path = PurePosixPath(relative)
        require(len(path.parts) >= 4 and path.parts[0] == "images" and ".." not in path.parts, "Ảnh ngoài contract A2")
        category, entity = path.parts[1:3]
        question = query["question"]
        template = re.sub(r"\W+", " ", question.casefold()).strip()
        template = template.replace(entity.replace("_", " ").casefold(), "<entity>")
        novel = (category, entity) not in excluded_entities
        candidates.append((not novel, ExpansionQuery(uid, relative, expected, capability(question),
                                                    category, f"{category}/{entity}", template)))
    return [row for _, row in sorted(candidates, key=lambda x: (x[0], fingerprint([42, x[1].query_id])))]


def select_expansion(candidates: list[ExpansionQuery], excluded_shas: set[str],
                     *, limits: dict[str, int] | None = None) -> list[ExpansionQuery]:
    """Khóa quota năng lực và cân bằng chủ đề trên một nhóm ảnh mỗi câu."""
    buckets: dict[str, list[ExpansionQuery]] = defaultdict(list)
    for row in candidates:
        buckets[row.capability].append(row)
    picked: list[ExpansionQuery] = []
    used = set(excluded_shas)
    categories: Counter[str] = Counter()
    entities: Counter[str] = Counter()
    templates: Counter[str] = Counter()
    for kind, cap in (CAPABILITY_LIMITS if limits is None else limits).items():
        for _ in range(cap):
            eligible = (row for row in buckets[kind] if row.image_sha256 not in used
                        and entities[row.entity_group] < 2 and templates[row.template] < 3)
            row = min(eligible, default=None, key=lambda item: (categories[item.category], entities[item.entity_group]))
            require(row is not None, f"Thiếu nhóm ảnh duy nhất cho {kind}")
            used.add(row.image_sha256)
            categories[row.category] += 1
            entities[row.entity_group] += 1
            templates[row.template] += 1
            picked.append(row)
    return sorted(picked, key=lambda row: fingerprint([42, row.query_id]))
