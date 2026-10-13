"""Replay lexical graph fixture với mọi compute gate đóng."""

from mkg_rag.contracts import Document, Evidence, Query
from mkg_rag.generation.policy import require_generation_disabled
from mkg_rag.graph.validation import validate_graph
from mkg_rag.retrieval.lexical import recall_documents, retrieve_graph


def run(query: Query, documents: list[Document], evidence: list[Evidence], config: dict[str, object]) -> dict[str, object]:
    """Trả bằng chứng fixture và giữ answer generation ở NOT_RUN."""
    require_generation_disabled(config)
    validate_graph(documents, evidence)
    document_ids = recall_documents(query.question, documents, config["document_top_k"])
    evidence_ids = retrieve_graph(query.question, document_ids, evidence, config["graph_top_k"], config["hops"])
    return {
        "schema_version": "fixture-result-v1",
        "pipeline_version": "0.1.0",
        "evidence_class": "synthetic_fixture",
        "query_id": query.query_id,
        "document_ids": document_ids,
        "evidence_ids": evidence_ids,
        "answer": None,
        "abstained": True,
        "generation_status": "NOT_RUN",
        "warnings": ["Chỉ replay contract lexical; chưa decode ảnh, xây graph bằng model hoặc chạy QM-Retriever."],
    }
