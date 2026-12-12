"""Xếp hạng B2 ưu tiên ảnh và trả cùng danh sách cho hai nhánh RAG."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

from .b2_index import B2Index, Catalog, Chunk, Scope, require, scope

Split = Literal["train", "validation", "test", "interactive"]
Vector = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class B2Query:
    """Giữ ảnh và câu hỏi đúng schema Wiki40."""

    query_id: str
    split: Split
    image_path: str
    image_sha256: str
    question_vi: str

    def __post_init__(self) -> None:
        require(bool(self.query_id.strip()), "Query thiếu ID")
        require(self.split in ("train", "validation", "test", "interactive"), "Split không hợp lệ")
        require(bool(self.image_path.strip()), "B2 yêu cầu ảnh")
        require(bool(re.fullmatch(r"[a-f0-9]{64}", self.image_sha256)), "SHA query sai")
        object.__setattr__(
            self, "question_vi", unicodedata.normalize("NFC", self.question_vi).strip()
        )

    @property
    def uses_text(self) -> bool:
        """Xác định câu hỏi có từ khóa ngoài mẫu câu chung."""
        text = " ".join(self.question_vi.casefold().rstrip("?!.,…").split())
        return text not in {
            "",
            "đây là gì",
            "cái này là gì",
            "ảnh này là gì",
            "hình này là gì",
            "đây là hình ảnh về hoạt động gì",
        }


@dataclass(frozen=True, slots=True)
class B2Config:
    """Giữ cấu hình ranking có thể tái lập."""

    k_image: int = 10
    k_doc: int = 3
    exclude_exact_self_match: bool = True
    max_passages: int = 4
    evidence_tokens: int = 1024
    rerank_text: bool = True

    def __post_init__(self) -> None:
        for value in (self.k_image, self.k_doc, self.max_passages, self.evidence_tokens):
            require(type(value) is int and value > 0, "Giới hạn phải là số nguyên dương")
        require(type(self.exclude_exact_self_match) is bool, "Self-match cần cờ boolean")
        require(type(self.rerank_text) is bool, "Rerank cần cờ boolean")
        require(
            self.max_passages <= 4 and self.evidence_tokens <= 1024,
            "Ngân sách vượt hợp đồng VQA v2",
        )


@dataclass(frozen=True, slots=True)
class EmbeddingPair:
    """Giữ vector và fingerprint index mà encoder tương thích."""

    image: Vector
    text: Vector | None
    index_sha256: str


class EvidenceHit(TypedDict):
    """Kết quả truy ngược một occurrence về nguồn."""

    occurrence_id: str
    doc_id: str
    source_revision: str
    section_key: str
    source_url: str
    chunk_id: str | None
    score_text: float | None


class ImageHit(TypedDict):
    """Ảnh đã xếp hạng và các occurrence của ảnh."""

    rank: int
    asset_id: str
    gallery_row_id: int
    score_image: float
    occurrences: list[EvidenceHit]


class DocumentHit(TypedDict):
    """Bài đã gộp theo tài liệu và revision."""

    rank: int
    doc_id: str
    source_revision: str
    source_url: str
    score_image: float
    asset_ids: list[str]
    occurrence_ids: list[str]


@dataclass(frozen=True, slots=True)
class B2Result:
    """Xuất đúng trường trong candidates.schema.json."""

    query_id: str
    split: Split
    gallery_sha256: str
    k_image: int
    k_doc: int
    exclude_exact_self_match: bool
    image_hits: list[ImageHit]
    document_hits: list[DocumentHit]
    schema_version: str = "ds201-retrieval-handoff-v1"
    ranking_origin: str = "retriever"

    def to_dict(self) -> dict:
        """Tuần tự hóa theo hợp đồng bàn giao."""
        return asdict(self)


class Passage(TypedDict):
    """Đoạn nguồn mà loader VQA v2 đọc."""

    unit_id: str
    doc_id: str
    text: str
    source_url: str


class VQAEvidence(TypedDict):
    """Một dòng trong evidence.v2.jsonl."""

    query_id: str
    candidate_doc_ids: list[str]
    passages: list[Passage]


def _unit_vector(vector: Vector, dimension: int) -> Vector:
    vec = np.asarray(vector, dtype=np.float32)
    require(vec.shape == (dimension,) and bool(np.isfinite(vec).all()), "Vector query sai")
    norm = float(np.linalg.norm(vec.astype(np.float64)))
    require(norm > 0.0, "Vector query có chuẩn L2 bằng 0")
    return (vec.astype(np.float64) / norm).astype(np.float32)


def _group_documents(images: list[ImageHit], limit: int) -> list[DocumentHit]:
    docs: dict[tuple[str, str], DocumentHit] = {}
    for image in images:
        for occurrence in image["occurrences"]:
            key = occurrence["doc_id"], occurrence["source_revision"]
            doc = docs.setdefault(
                key,
                {
                    "rank": 0,
                    "doc_id": key[0],
                    "source_revision": key[1],
                    "source_url": occurrence["source_url"],
                    "score_image": image["score_image"],
                    "asset_ids": [],
                    "occurrence_ids": [],
                },
            )
            if image["asset_id"] not in doc["asset_ids"]:
                doc["asset_ids"].append(image["asset_id"])
            doc["occurrence_ids"].append(occurrence["occurrence_id"])
    best = sorted(
        docs.values(), key=lambda d: (-d["score_image"], d["doc_id"], d["source_revision"])
    )
    for i, doc in enumerate(best[:limit], 1):
        doc["rank"] = i
        doc["asset_ids"].sort()
        doc["occurrence_ids"].sort()
    return best[:limit]


class B2Retriever:
    """Xếp hạng ảnh, chọn đoạn và đóng gói kết quả từ index bất biến."""

    def __init__(self, index: B2Index, config: B2Config = B2Config()) -> None:
        self.index = index
        self.config = config

    def retrieve(self, query: B2Query, vectors: EmbeddingPair) -> B2Result:
        """Chọn top ảnh/bài và rerank đoạn cùng section bằng BGE."""
        index, cfg = self.index, self.config
        require(vectors.index_sha256 == index.index_sha256, "Vector query thuộc index khác")
        use_text = cfg.rerank_text and query.uses_text
        require(not use_text or vectors.text is not None, "Thiếu vector BGE của câu hỏi")
        img = np.clip(index.image_vectors @ _unit_vector(vectors.image, 768), -1, 1)
        text = (
            index.text_vectors @ _unit_vector(vectors.text, 1024)
            if use_text and vectors.text is not None
            else None
        )
        assets = sorted(
            (
                a
                for a in index.catalog.assets
                if not cfg.exclude_exact_self_match or a["sha256"] != query.image_sha256
            ),
            key=lambda a: (-float(img[a["gallery_row_id"]]), a["asset_id"]),
        )[: cfg.k_image]
        images: list[ImageHit] = []
        selected: dict[Scope, tuple[str | None, float | None]] = {}
        for rank, asset in enumerate(assets, 1):
            occurrences: list[EvidenceHit] = []
            for occurrence in index.catalog.occurrences[asset["asset_id"]]:
                s = scope(occurrence)
                if s not in selected:
                    selected[s] = self._choose_chunk(s, text)
                chunk_id, score = selected[s]
                occurrences.append(
                    {
                        "occurrence_id": occurrence["occurrence_id"],
                        "doc_id": s[0],
                        "source_revision": s[1],
                        "section_key": s[2],
                        "source_url": occurrence["source_url"],
                        "chunk_id": chunk_id,
                        "score_text": score,
                    }
                )
            i = asset["gallery_row_id"]
            images.append(
                {
                    "rank": rank,
                    "asset_id": asset["asset_id"],
                    "gallery_row_id": i,
                    "score_image": float(img[i]),
                    "occurrences": occurrences,
                }
            )
        return B2Result(
            query.query_id,
            query.split,
            index.catalog.gallery_sha256,
            cfg.k_image,
            cfg.k_doc,
            cfg.exclude_exact_self_match,
            images,
            _group_documents(images, cfg.k_doc),
            ranking_origin="manual_contract_fixture"
            if index.cache_kind == "pilot_replay"
            else "retriever",
        )

    def _choose_chunk(
        self, section: Scope, scores: Vector | None
    ) -> tuple[str | None, float | None]:
        ids = self.index.catalog.by_section.get(section, ())
        if not ids:
            return None, None
        if scores is None:
            return ids[0], None
        scored = [
            (cid, float(np.clip(max(scores[i] for i in self.index.text_rows[cid]), -1, 1)))
            for cid in ids
            if cid in self.index.text_rows
        ]
        return min(scored, key=lambda pair: (-pair[1], pair[0])) if scored else (ids[0], None)

    def evidence_candidates(self, result: B2Result) -> list[Passage]:
        """Lấy đoạn theo thứ tự B2 trước khi áp ngân sách VQA."""
        return flat_evidence_candidates(self.index.catalog, result)

    def to_vqa_evidence(
        self,
        result: B2Result,
        count_rendered_tokens: Callable[[Sequence[Passage]], int],
    ) -> VQAEvidence:
        """Đóng gói ứng viên B2 theo ngân sách VQA."""
        return pack_vqa_evidence(
            result,
            self.evidence_candidates(result),
            count_rendered_tokens,
            self.config,
        )


def flat_evidence_candidates(catalog: Catalog, result: B2Result) -> list[Passage]:
    """Đọc đoạn đã rank và khóa nguồn ở cùng revision, section."""
    require(result.gallery_sha256 == catalog.gallery_sha256, "Kết quả khác gallery")
    hits = [o for image in result.image_hits for o in image["occurrences"]]
    passages: list[Passage] = []
    seen: set[str] = set()
    for doc in result.document_hits:
        ids = set(doc["occurrence_ids"])
        for occurrence in (o for o in hits if o["occurrence_id"] in ids):
            cid = occurrence["chunk_id"]
            if cid is None or cid in seen:
                continue
            chunk: Chunk = catalog.chunks[cid]
            require(
                scope(chunk) == scope(occurrence)
                and scope(chunk)[:2] == (doc["doc_id"], doc["source_revision"]),
                "Passage lệch scope",
            )
            passages.append(
                {
                    "unit_id": cid,
                    "doc_id": chunk["doc_id"],
                    "text": chunk["text"],
                    "source_url": chunk["source_url"],
                }
            )
            seen.add(cid)
    return passages


def pack_vqa_evidence(
    result: B2Result,
    candidates: Sequence[Passage],
    count_rendered_tokens: Callable[[Sequence[Passage]], int],
    config: B2Config,
) -> VQAEvidence:
    """Áp một hợp đồng ngân sách cho cả Flat và Graph."""
    doc_ids = list(dict.fromkeys(row["doc_id"] for row in result.document_hits))
    allowed = set(doc_ids)
    passages: list[Passage] = []
    seen: set[str] = set()
    for candidate in candidates:
        require(candidate["doc_id"] in allowed, "Passage nằm ngoài top bài")
        cid = candidate["unit_id"]
        if cid in seen:
            continue
        if len(passages) == config.max_passages:
            break
        tokens = count_rendered_tokens([*passages, candidate])
        require(type(tokens) is int and tokens >= 0, "Token counter trả giá trị sai")
        if tokens <= config.evidence_tokens:
            passages.append(candidate)
            seen.add(cid)
    return {"query_id": result.query_id, "candidate_doc_ids": doc_ids, "passages": passages}
