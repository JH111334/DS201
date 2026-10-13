"""Kiểm graph offline theo document và provenance."""

from mkg_rag.contracts import Document, Evidence


def validate_graph(documents: list[Document], evidence: list[Evidence]) -> None:
    """Chặn duplicate ID, edge mồ côi và merge offline xuyên document."""
    document_ids = {item.document_id for item in documents}
    if len(document_ids) != len(documents):
        raise ValueError("Document ID lặp")
    nodes = {item.evidence_id: item for item in evidence}
    if len(nodes) != len(evidence):
        raise ValueError("Evidence ID lặp")
    for item in evidence:
        if item.document_id not in document_ids:
            raise ValueError("Evidence không có document gốc")
        for neighbor in item.neighbors:
            if neighbor not in nodes or nodes[neighbor].document_id != item.document_id:
                raise ValueError("Edge offline phải nối node trong cùng document")
