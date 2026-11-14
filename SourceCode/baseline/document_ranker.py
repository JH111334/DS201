"""Document ranker aggregating passage and image hits into Top-K document candidates."""

from __future__ import annotations

from typing import Mapping, Sequence

try:
    from contracts import DocumentCandidate, SemEvalDocument, TextUnitHit
except (ImportError, ValueError):
    from SourceCode.contracts import DocumentCandidate, SemEvalDocument, TextUnitHit
try:
    from errors import ProjectContractError
except (ImportError, ValueError):
    from SourceCode.errors import ProjectContractError


class DocumentRanker:
    """Aggregates fine-grained text unit hits to document-level candidates."""

    def __init__(self, documents: Mapping[str, SemEvalDocument], beta: float = 0.2) -> None:
        if not documents:
            raise ProjectContractError("Documents mapping cannot be empty")
        self.documents = dict(documents)
        self.beta = beta

    def rank_documents(self, hits: Sequence[TextUnitHit], top_k: int = 5) -> list[DocumentCandidate]:
        """Group text hits by doc_id and produce ranked DocumentCandidates."""
        if not hits:
            return []

        doc_groups: dict[str, list[TextUnitHit]] = {}
        for hit in hits:
            doc_groups.setdefault(hit.doc_id, []).append(hit)

        scored_docs: list[tuple[str, float, list[TextUnitHit]]] = []
        for doc_id, unit_hits in doc_groups.items():
            scores = [h.score for h in unit_hits]
            max_sc = max(scores)
            mean_sc = sum(scores) / len(scores)
            doc_score = max_sc + self.beta * mean_sc
            scored_docs.append((doc_id, doc_score, unit_hits))

        # Sort descending by aggregated score
        scored_docs.sort(key=lambda item: item[1], reverse=True)

        candidates: list[DocumentCandidate] = []
        for rank_pos, (doc_id, sc, unit_hits) in enumerate(scored_docs[:top_k], start=1):
            doc = self.documents.get(doc_id)
            title = doc.title if doc else f"Document {doc_id}"
            revision = doc.source_revision if doc else "unknown"

            candidate = DocumentCandidate(
                doc_id=doc_id,
                title=title,
                source_revision=revision,
                rrf_score=float(sc),
                rrf_rank=rank_pos,
                matched_units=tuple(unit_hits[:3]),  # Keep top 3 quote passages
                matched_images=(),
            )
            candidates.append(candidate)

        return candidates
