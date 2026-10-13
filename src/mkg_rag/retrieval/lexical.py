"""Truy xuất hai bước bằng lexical fixture; không phải QM-Retriever."""

from mkg_rag.contracts import Document, Evidence
from mkg_rag.preprocessing.text import tokens


def require_budget(value: int, ceiling: int = 100) -> None:
    """Chặn budget không hợp lệ trước truy xuất."""
    if type(value) is not int or not 1 <= value <= ceiling:
        raise ValueError("Budget phải là số nguyên trong giới hạn")


def overlap(question: str, text: str) -> float:
    """Đo độ giao token để làm anchor đơn giản."""
    query = tokens(question)
    return len(query & tokens(text)) / len(query) if query else 0.0


def recall_documents(question: str, documents: list[Document], top_k: int) -> list[str]:
    """Lấy document có token match với tie-break ổn định."""
    require_budget(top_k)
    ranked = sorted(documents, key=lambda item: (-overlap(question, item.text), item.document_id))
    return [item.document_id for item in ranked if overlap(question, item.text) > 0][:top_k]


def retrieve_graph(question: str, candidates: list[str], evidence: list[Evidence], top_k: int, hops: int = 1) -> list[str]:
    """Truy node rồi mở rộng trong recalled document và evidence budget."""
    require_budget(top_k)
    if type(hops) is not int or hops not in {0, 1}:
        raise ValueError("Fixture chỉ hỗ trợ 0 hoặc 1 hop")
    nodes = {item.evidence_id: item for item in evidence if item.document_id in candidates}
    ranked = sorted(nodes.values(), key=lambda item: (-overlap(question, item.text), item.evidence_id))
    selected = [item.evidence_id for item in ranked if overlap(question, item.text) > 0][:top_k]
    frontier = list(selected)
    for _ in range(hops):
        next_frontier = []
        for identifier in frontier:
            for neighbor in sorted(nodes[identifier].neighbors):
                if neighbor in nodes and neighbor not in selected and len(selected) < top_k:
                    selected.append(neighbor)
                    next_frontier.append(neighbor)
        frontier = next_frontier
    return selected
