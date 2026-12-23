"""Chuẩn bị đoạn Oracle đã được người phụ trách duyệt cho chẩn đoán Dev."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from .experiments import ORACLE_CAP, indexed, limit_packet, require, text_sha256, valid_sha

from typing import TypedDict


class OracleReview(TypedDict):
    """Bản duyệt quyết định đoạn hỗ trợ của từng câu."""

    schema_version: str
    status: str
    reviewer: str
    reviewed_at_utc: str
    review_protocol_sha256: str
    source_plan_sha256: str
    corpus_sha256: str
    cases: list[dict[str, Any]]


class OracleCase(TypedDict):
    """Các khoảng byte được duyệt theo mã câu."""

    query_id: str
    supports: list[dict[str, Any]]

class RenderTrace(TypedDict):
    """Dấu vết đoạn đã kết xuất cho từng câu."""

    evidence_trace: list[dict[str, Any]]


class EvidencePacket(TypedDict):
    """Các đoạn cung cấp cho bộ sinh."""

    passages: list[dict[str, Any]]


ORACLE_REVIEW_SCHEMA = "ds201-pangea-oracle-review-v1"
REVIEW_KEYS = {
    "schema_version",
    "status",
    "reviewer",
    "reviewed_at_utc",
    "review_protocol_sha256",
    "source_plan_sha256",
    "corpus_sha256",
    "cases",
}
CASE_KEYS = {"query_id", "supports"}
SPAN_KEYS = {"unit_id", "start_utf8", "end_utf8", "span_sha256"}


def review_cases(
    review: OracleReview, source_ids: Sequence[str], source_sha: str, corpus_sha: str
) -> dict[str, OracleCase]:
    """Ràng buộc quyết định người duyệt với đúng subset của plan EXP-A."""
    require(
        set(review) == REVIEW_KEYS and review.get("schema_version") == ORACLE_REVIEW_SCHEMA,
        "Oracle review có trường thừa hoặc sai schema",
    )
    require(
        review.get("status") == "OWNER_REVIEWED"
        and isinstance(review.get("reviewer"), str)
        and review["reviewer"].strip(),
        "Thiếu xác nhận của người phụ trách Oracle",
    )
    timestamp = review.get("reviewed_at_utc")
    require(isinstance(timestamp, str) and timestamp.endswith("Z"), "Cần ngày giờ duyệt UTC")
    datetime.fromisoformat(timestamp)
    require(valid_sha(review.get("review_protocol_sha256")), "Thiếu SHA quy trình duyệt Oracle")
    require(
        valid_sha(source_sha)
        and review.get("source_plan_sha256") == source_sha
        and valid_sha(corpus_sha)
        and review.get("corpus_sha256") == corpus_sha,
        "Oracle review thuộc plan EXP-A hoặc corpus khác",
    )
    cases = review.get("cases")
    require(
        isinstance(cases, list) and 0 < len(cases) <= ORACLE_CAP,
        "Oracle giới hạn từ 1 đến 12 query",
    )
    require(
        all(isinstance(case, dict) and set(case) == CASE_KEYS for case in cases),
        "Case Oracle chỉ chứa query_id và supports",
    )
    by_id = indexed(cases)
    require(set(by_id).issubset(source_ids), "Oracle có ID ngoài DEV_A96")
    for case in by_id.values():
        spans = case.get("supports")
        require(
            isinstance(spans, list) and 0 < len(spans) <= 4, "Oracle cần từ 1 đến 4 đoạn hỗ trợ"
        )
        require(
            all(isinstance(span, dict) and set(span) == SPAN_KEYS for span in spans),
            "Oracle chỉ dùng tọa độ và SHA của đoạn gốc",
        )
        indexed(spans, "unit_id")
    return {qid: by_id[qid] for qid in source_ids if qid in by_id}


def _source_passage(span: Mapping[str, Any], source: Mapping[str, Any]) -> dict[str, Any]:
    text = source.get("text")
    require(isinstance(text, str) and text.strip(), "Corpus thiếu nội dung nguồn Oracle")
    assert isinstance(text, str)
    body = text.encode("utf-8")
    start, end = span.get("start_utf8"), span.get("end_utf8")
    require(
        type(start) is int and type(end) is int and 0 <= start < end <= len(body),
        "Tọa độ UTF-8 Oracle ngoài phạm vi",
    )
    exact = body[start:end]
    require(
        valid_sha(span.get("span_sha256"))
        and hashlib.sha256(exact).hexdigest() == span["span_sha256"],
        "Sai SHA đoạn Oracle",
    )
    try:
        support = exact.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Tọa độ Oracle cắt giữa ký tự UTF-8") from exc
    require(
        all(
            token not in support
            for token in ("<image>", "<|im_start|>", "<|im_end|>", "<|endoftext|>")
        ),
        "Đoạn Oracle có token điều khiển",
    )
    return {
        "unit_id": source["id"],
        "doc_id": source["doc_id"],
        "source_url": source["source_url"],
        "text": support,
    }


def oracle_packets(
    cases: Mapping[str, OracleCase], corpus: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Trích đúng byte từ corpus đã ghim, giữ review nằm ngoài input mô hình."""
    sources = indexed(corpus, "id")
    packets = []
    for qid, case in cases.items():
        require(
            all(span["unit_id"] in sources for span in case["supports"]),
            "Đoạn Oracle không tồn tại trong corpus H1",
        )
        passages = [_source_passage(span, sources[span["unit_id"]]) for span in case["supports"]]
        docs = list(dict.fromkeys(passage["doc_id"] for passage in passages))
        packets.append(
            limit_packet({"query_id": qid, "candidate_doc_ids": docs, "passages": passages}, 4)
        )
    return packets


def supports_rendered_intact(row: RenderTrace, packet: EvidencePacket) -> bool:
    """Chỉ công nhận đoạn duyệt còn nguyên khi trace xác nhận chính xác byte."""
    trace, passages = row.get("evidence_trace"), packet["passages"]
    if not isinstance(trace, list) or not passages or len(trace) != len(passages):
        return False
    return all(
        isinstance(entry, dict)
        and entry.get("unit_id") == passage["unit_id"]
        and entry.get("doc_id") == passage["doc_id"]
        and entry.get("source_url") == passage["source_url"]
        and entry.get("truncated") is False
        and entry.get("rendered_text_sha256") == text_sha256(passage["text"])
        for entry, passage in zip(trace, passages, strict=True)
    )
