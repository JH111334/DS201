"""Chọn ngữ cảnh cho câu hỏi trước khi đưa sang mô hình trả lời."""

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from ..retrieval.b2_index import Catalog
from .live_retrieval import ImageRanking, LiveRetrievalWorkspace


@dataclass(frozen=True, slots=True)
class QuestionContext:
    """Một truy vấn và đoạn trích có thể truy ngược về nguồn."""

    question: str
    image_sha256: str
    title: str
    url: str
    chunk_id: str
    quote: str
    edge: dict | None


def words(text: str) -> set[str]:
    """Tách từ tiếng Việt để đối chiếu câu hỏi với nguồn."""
    return set(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text.casefold()))) - {
        "nào", "gì", "và", "là", "này", "đây", "của", "những", "một", "có", "các",
        "được", "trên", "trong", "với", "tại", "ở", "bao", "nhiêu", "ảnh", "như", "thế",
    }


def load_edges(path: Path, ws: LiveRetrievalWorkspace) -> list[dict]:
    """Đối chiếu lại nguồn khi nạp phần đồ thị dùng để trình chiếu."""
    if not ws.b2_index or not path.is_file():
        return []
    rows = json.loads(path.read_text(encoding="utf8"))
    for row in rows:
        chunk = ws.b2_index.catalog.chunks[row["chunk"]]
        if (chunk["doc_id"], chunk["source_revision"], chunk["section_key"]) != (
            row["doc_id"], row["revision"], row["section"]
        ) or not row["quote"] or row["quote"] not in chunk["text"]:
            raise ValueError("Liên kết không khớp đoạn gốc")
    return rows


def linked_edge(edges: list[dict], docs: dict, sections: set, terms: set[str]) -> dict | None:
    """Ghép thực thể trong bài ứng viên rồi mở rộng một bước qua ID chung."""
    candidates = [e for e in edges if (e["doc_id"], e["revision"]) in docs]
    seeds = set()
    for edge in candidates:
        for role in ("subject", "object"):
            name = words(edge[role + "_local_np"])
            if name and (name <= terms or len(name & terms) >= 2):
                seeds.add((edge["doc_id"], edge[role + "_id"]))
    ranked = []
    for edge in candidates:
        doc = edge["doc_id"]
        shared = any((doc, edge[key]) in seeds for key in ("subject_id", "object_id"))
        anchor = (doc, edge["revision"], edge["section"]) in sections
        if not (shared or anchor):
            continue
        label = " ".join(edge[k] for k in ("subject_local_np", "predicate_surface", "object_local_np"))
        matched = words(label) & terms
        if not terms or len(matched) < max(1, (len(terms) + 1) // 2):
            continue
        score = (len(matched), shared, anchor, -docs[(doc, edge["revision"])], -len(edge["quote"]))
        ranked.append((score, edge))
    return max(ranked, key=lambda pair: pair[0])[1] if ranked else None


def _section_sentences(
    cat: Catalog, sections: dict[tuple[str, str, str], int], terms: set[str],
) -> list[tuple[tuple[int, int, int], str, str]]:
    """Xếp ưu tiên theo từ trùng, hạng ảnh rồi độ ngắn của câu."""
    choices = []
    for key, rank in sections.items():
        for chunk_id in cat.by_section.get(key, ()):
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", cat.chunks[chunk_id]["text"]):
                if len(sentence) < 38:
                    continue
                score = (len(words(sentence) & terms), -rank, -len(sentence))
                choices.append((score, chunk_id, sentence))
    return choices


def select_context(ws: LiveRetrievalWorkspace, ranking: ImageRanking, question: str,
                   edges: list[dict], expanded: bool) -> QuestionContext | None:
    """Ưu tiên câu khớp trong mục chứa ảnh, giữ nguồn khi không có cạnh."""
    if not ws.b2_index or not ranking.result:
        return None
    cat = ws.b2_index.catalog
    sections = {}
    docs = {}
    for hit in ranking.result.image_hits:
        for occ in hit["occurrences"]:
            key = (occ["doc_id"], occ["source_revision"], occ["section_key"])
            sections.setdefault(key, hit["rank"])
            docs.setdefault(key[:2], hit["rank"])
    terms = words(question)
    edge = linked_edge(edges, docs, set(sections), terms) if expanded else None
    if edge:
        cid, quote = edge["chunk"], edge["quote"]
    else:
        choices = _section_sentences(cat, sections, terms)
        if not choices:
            return None
        best, cid, quote = max(choices, key=lambda item: item[0])
        if terms and not best[0]:
            return None
    row = cat.chunks[cid]
    return QuestionContext(question, ranking.sha, ws.doc_titles[row["doc_id"]], row["source_url"], cid, quote, edge)

