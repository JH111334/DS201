"""Top-K Multimodal Graph Search (mKG-RAG) using Bounded BFS."""

from __future__ import annotations

import re
from collections import deque
from typing import NamedTuple, Sequence

from ..contracts import (
    DocumentCandidate,
    EvidenceAlignment,
    GraphEvidence,
    GraphNodeEvidence,
    GraphTripletEvidence,
    KGEntity,
    KGRelation,
    MultimodalQuery,
    SemEvalDocumentImage,
    SemEvalImageAsset,
    VisualEvidence,
    VisualObject,
)


class _SearchOptions(NamedTuple):
    """Giới hạn duyệt đồ thị theo thứ tự tham số của API cũ."""

    max_hops: int = 2
    max_nodes: int = 15
    max_triplets: int = 10
    document_images: Sequence[SemEvalDocumentImage] = ()


class TopKGraphSearchEngine:
    """Extracts local multimodal subgraph from Top-K retrieved documents."""

    def __init__(
        self,
        entities: Sequence[KGEntity],
        relations: Sequence[KGRelation],
        visual_objects: Sequence[VisualObject] = (),
        alignments: Sequence[EvidenceAlignment] = (),
        image_assets: Sequence[SemEvalImageAsset] = (),
        *limits: int | Sequence[SemEvalDocumentImage],
        **options: int | Sequence[SemEvalDocumentImage],
    ) -> None:
        bounds = _SearchOptions(*limits, **options)
        self.entities = {e.entity_id: e for e in entities}
        self.relations = tuple(relations)
        self.visual_objects = {vo.object_id: vo for vo in visual_objects}
        self.alignments = tuple(alignments)
        self.image_assets = {ia.asset_id: ia for ia in image_assets}
        self.document_images = tuple(bounds.document_images)
        self.asset_to_docs: dict[str, set[str]] = {}
        for di in self.document_images:
            self.asset_to_docs.setdefault(di.asset_id, set()).add(di.doc_id)
        self.max_hops = bounds.max_hops
        self.max_nodes = bounds.max_nodes
        self.max_triplets = bounds.max_triplets

    def _find_seed_entities(self, query_text: str, candidate_doc_ids: set[str]) -> list[str]:
        """Identify seed entities present in the question text or candidate documents."""
        q_lower = query_text.lower()
        seeds: list[str] = []

        # Exact or alias match in question text within candidate docs
        for e_id, entity in self.entities.items():
            in_candidate_docs = any(d in candidate_doc_ids for d in entity.doc_ids)
            if not in_candidate_docs:
                continue

            # Check canonical name or aliases (Unicode-safe word boundaries incl. punctuation)
            names_to_check = [entity.canonical_name] + list(entity.aliases)
            for name in names_to_check:
                pattern = r"(?<!\w)" + re.escape(name.lower()) + r"(?!\w)"
                if re.search(pattern, q_lower):
                    seeds.append(e_id)
                    break

        return seeds

    def search_subgraph(
        self,
        query: MultimodalQuery,
        top_k_candidates: Sequence[DocumentCandidate],
    ) -> tuple[GraphEvidence, tuple[VisualEvidence, ...]]:
        """Traverse candidate document graph with bounded BFS."""
        if not top_k_candidates:
            empty_graph = GraphEvidence(subgraph_nodes=(), subgraph_triplets=())
            return empty_graph, ()

        candidate_doc_ids = {c.doc_id for c in top_k_candidates}
        adj, entity_to_vo = self._scope_edges(candidate_doc_ids, top_k_candidates)
        seeds = self._find_seed_entities(query.question_text, candidate_doc_ids)[: self.max_nodes]
        visited_nodes: list[str] = []
        visited_set: set[str] = set()
        selected_triplets: list[KGRelation] = []
        selected_visual: list[VisualEvidence] = []

        queue: deque[tuple[str, int]] = deque()
        for s in seeds:
            if s not in visited_set:
                visited_set.add(s)
                visited_nodes.append(s)
                queue.append((s, 0))

        while queue:
            curr_node, hop = queue.popleft()

            self._append_visual(entity_to_vo.get(curr_node, ()), selected_visual)

            if hop >= self.max_hops:
                continue

            for rel in adj.get(curr_node, []):
                if rel not in selected_triplets and len(selected_triplets) < self.max_triplets:
                    selected_triplets.append(rel)

                neighbor = rel.object_id if rel.subject_id == curr_node else rel.subject_id
                if neighbor not in visited_set and len(visited_nodes) < self.max_nodes:
                    visited_set.add(neighbor)
                    visited_nodes.append(neighbor)
                    queue.append((neighbor, hop + 1))

        graph_evidence = self._format_graph(visited_nodes, selected_triplets)
        best_visual: dict[tuple[str, tuple[int, int, int, int], str], VisualEvidence] = {}
        for ve in selected_visual:
            key = (ve.asset_id, ve.bbox, ve.object_label)
            prev = best_visual.get(key)
            if prev is None or ve.alignment_confidence > prev.alignment_confidence:
                best_visual[key] = ve
        ranked_visual = sorted(
            best_visual.values(),
            key=lambda item: (-item.alignment_confidence, item.asset_id, item.object_label),
        )

        return graph_evidence, tuple(ranked_visual[:5])

    def _append_visual(
        self, matches: Sequence[tuple[VisualObject, float]], selected_visual: list[VisualEvidence]
    ) -> None:
        """Giữ thứ tự phát hiện và dùng mã băm ảnh nếu có."""
        for vo, conf in matches:
            asset = self.image_assets.get(vo.asset_id)
            digest = asset.sha256 if asset else "unknown"
            selected_visual.append(
                VisualEvidence(
                    asset_id=vo.asset_id,
                    sha256=digest,
                    bbox=vo.bbox,
                    object_label=vo.label,
                    alignment_confidence=conf,
                )
            )

    def _scope_edges(
        self, candidate_doc_ids: set[str], top_k_candidates: Sequence[DocumentCandidate]
    ) -> tuple[dict[str, list[KGRelation]], dict[str, list[tuple[VisualObject, float]]]]:
        """Giữ thứ tự cạnh gốc để phép duyệt theo chiều rộng ổn định."""
        candidate_asset_ids = {aid for c in top_k_candidates for aid in c.matched_images}
        doc_scoped_entities = {
            e_id
            for e_id, ent in self.entities.items()
            if any(d in candidate_doc_ids for d in ent.doc_ids)
        }

        # Filter relations restricted to candidate documents
        active_relations = [r for r in self.relations if r.doc_id in candidate_doc_ids]

        # Build adjacency for entities
        adj: dict[str, list[KGRelation]] = {}
        for r in active_relations:
            adj.setdefault(r.subject_id, []).append(r)
            adj.setdefault(r.object_id, []).append(r)

        # Filter visual alignments strictly to candidate Top-K documents/assets
        entity_to_vo: dict[str, list[tuple[VisualObject, float]]] = {}
        for al in self.alignments:
            if al.entity_id not in doc_scoped_entities:
                continue
            vo = self.visual_objects.get(al.object_id)
            if vo is None:
                continue
            if self.asset_to_docs:
                if not (self.asset_to_docs.get(vo.asset_id, set()) & candidate_doc_ids):
                    continue
            elif candidate_asset_ids and vo.asset_id not in candidate_asset_ids:
                continue
            entity_to_vo.setdefault(al.entity_id, []).append((vo, al.confidence))

        return adj, entity_to_vo

    def _format_graph(
        self, visited_nodes: list[str], selected_triplets: list[KGRelation]
    ) -> GraphEvidence:
        """Chuyển mã thực thể sang tên hiển thị nếu có trong từ điển."""
        # Format GraphEvidence nodes
        node_evidences: list[GraphNodeEvidence] = []
        for n_id in visited_nodes:
            entity = self.entities.get(n_id)
            if entity:
                node_evidences.append(
                    GraphNodeEvidence(
                        entity_id=entity.entity_id,
                        canonical_name=entity.canonical_name,
                        type=entity.entity_type,
                    )
                )

        # Format GraphEvidence triplets
        triplet_evidences: list[GraphTripletEvidence] = []
        for r in selected_triplets:
            subj_name = self.entities[r.subject_id].canonical_name if r.subject_id in self.entities else r.subject_id
            obj_name = self.entities[r.object_id].canonical_name if r.object_id in self.entities else r.object_id
            triplet_evidences.append(
                GraphTripletEvidence(
                    subject=subj_name,
                    predicate=r.predicate,
                    object=obj_name,
                    evidence_quote=r.evidence_quote,
                )
            )

        return GraphEvidence(
            subgraph_nodes=tuple(node_evidences),
            subgraph_triplets=tuple(triplet_evidences),
        )
