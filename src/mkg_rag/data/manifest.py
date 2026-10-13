"""Đọc fixture được cấp phép; không tự mở dataset thật."""

from __future__ import annotations

import json
from pathlib import Path

from mkg_rag.contracts import Document, Evidence, Query


def load_fixture(path: Path) -> tuple[list[Document], list[Evidence], Query]:
    """Nạp fixture synthetic, giữ data role riêng khỏi benchmark."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("evidence_class") != "synthetic_fixture" or payload.get("license") != "MIT":
        raise ValueError("Loader hiện chỉ nhận fixture MIT; data thật cần ADR và manifest gate")
    documents = [Document(**item) for item in payload["documents"]]
    evidence = []
    for item in payload["evidence"]:
        item = dict(item)
        item["neighbors"] = tuple(item.get("neighbors", []))
        if item.get("bbox") is not None:
            item["bbox"] = tuple(item["bbox"])
        evidence.append(Evidence(**item))
    return documents, evidence, Query(**payload["query"])


def validate_group_split(groups: dict[str, list[str]]) -> None:
    """Chặn cùng entity/source/near-duplicate group ở nhiều split."""
    seen: dict[str, str] = {}
    for split, identifiers in groups.items():
        for identifier in identifiers:
            if not identifier or identifier in seen:
                raise ValueError("Group rỗng, lặp hoặc rò rỉ giữa các split")
            seen[identifier] = split
