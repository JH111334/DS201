"""Offline live retrieval, HSV 512D encoding, and Wiki40 B2/mKG wiring for DS201 demo."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from ..contracts import (
    DocumentCandidate,
    GraphEvidence,
    GraphNodeEvidence,
    GraphTripletEvidence,
    MultimodalQuery,
    VQAResult,
)
from ..evidence.evidence_packager import EvidencePackager
from ..graph.b2_graph import B2Graph, GraphEdge
from ..retrieval.b2_handoff import b2_result_to_document_candidates, load_wiki40_handoff
from ..retrieval.b2_index import B2Index, Catalog, Occurrence, scope
from ..retrieval.b2_retriever import B2Config, B2Query, B2Result, B2Retriever, EmbeddingPair, flat_evidence_candidates

SUPPORTED_METRICS = frozenset({"cosine", "euclidean"})
ALLOWED_GALLERY_EXTS = (".jpg", ".jpeg", ".png", ".webp")
SUPPORTED_ARCHIVE_SHAS = frozenset(
    {
        "fbe0202604880c34fce226ea5bcb2a1b5cc37d58df874308424e348ddf867d38",
        "daa30f20e53c6b8fb19e015486d92600d2c50481f34ed6b41a81cbcac0a182e3",
    }
)
GRAPH_ARCHIVE_SHA = "a31d1680a07497f33ff5f21f11b2d0d0d261f46b426dc7b2126163bbcfa181b3"
OUT_OF_DOMAIN_RE = re.compile(r"\b(?:apollo|mặt\s+trăng|nasa|mars|jupiter|galaxy)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class LiveGallerySample:
    """One real decoded heritage image with provenance from Wiki40/VietCultureVQA."""

    sample_id: str
    label: str
    doc_id: str
    doc_title: str
    source_revision: str
    asset_id: str
    sha256: str
    blob_uri: str
    gallery_row_id: int | None
    caption: str
    normalization_tag: str
    is_external_query: bool
    image_bytes: bytes


@dataclass(frozen=True, slots=True)
class LiveRetrievalHit:
    """One ranked visual match with decoded thumbnail and provenance."""

    rank: int
    asset_id: str
    doc_id: str
    doc_title: str
    sha256_short: str
    distance: float
    similarity_score: float
    normalization_tag: str
    blob_uri: str
    image: Image.Image


@dataclass(frozen=True, slots=True)
class LiveRetrievalResponse:
    """End-to-end result rendered in the 3-column Streamlit demo UI."""

    query_image: Image.Image
    query_sha256: str
    requested_encoder: str
    effective_encoder: str
    metric: str
    rag_mode: str
    top_k: int
    hits: tuple[LiveRetrievalHit, ...]
    vqa_result: VQAResult
    packet_dict: dict[str, Any]
    graph_triplets: tuple[dict[str, str], ...]
    passages: tuple[dict[str, str], ...]
    warnings: tuple[str, ...]


@dataclass(slots=True)
class LiveRetrievalWorkspace:
    """Cached offline corpus, feature index, and optional B2 SigLIP + B2Graph."""

    corpus_zip: Path | None
    samples: tuple[LiveGallerySample, ...]
    query_presets: tuple[LiveGallerySample, ...]
    hsv_matrix: np.ndarray
    doc_titles: dict[str, str]
    b2_index: B2Index | None
    b2_graph: B2Graph | None
    entity_names: dict[str, str]
    predicates: dict[str, str]
    color_gallery: tuple[LiveGallerySample, ...] = ()


@dataclass(frozen=True, slots=True)
class ImageRanking:
    """Kết quả tìm kiếm trước khi đóng gói bằng chứng."""

    image: Image.Image
    sha: str
    encoder: str
    hits: tuple[LiveRetrievalHit, ...]
    result: B2Result | None
    warnings: tuple[str, ...]


def decode_normalized_image(raw_bytes: bytes, max_edge: int = 512) -> Image.Image:
    """Decode JPEG/PNG/MPO/WEBP bytes safely with seek(0) and EXIF transpose."""
    with Image.open(io.BytesIO(raw_bytes)) as raw_im:
        raw_im.seek(0)
        img = ImageOps.exif_transpose(raw_im).convert("RGB")
    if max(img.size) > max_edge:
        img.thumbnail((max_edge, max_edge))
    return img


def extract_hsv_histogram_512(image: Image.Image) -> np.ndarray:
    """Extract L1-normalized 512D (8x8x8) HSV color histogram."""
    rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    try:
        import cv2

        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        vec = hist.flatten().astype(np.float32)
    except ImportError:
        hsv = np.asarray(Image.fromarray(rgb).convert("HSV"))
        h_q = np.clip((hsv[:, :, 0].astype(np.int32) * 8) // 256, 0, 7)
        s_q = np.clip((hsv[:, :, 1].astype(np.int32) * 8) // 256, 0, 7)
        v_q = np.clip((hsv[:, :, 2].astype(np.int32) * 8) // 256, 0, 7)
        flat = h_q * 64 + s_q * 8 + v_q
        vec = np.bincount(flat.ravel(), minlength=512).astype(np.float32)
    total = float(np.sum(vec))
    return (vec / total).astype(np.float32) if total > 1e-7 else np.zeros(512, dtype=np.float32)


def rank_dense_vectors(
    matrix: np.ndarray,
    query_vec: np.ndarray,
    *,
    metric: str,
    top_k: int,
    exclude_rows: set[int] | None = None,
) -> list[tuple[int, float, float]]:
    """Rank 2D float matrix against query vector strictly by cosine or euclidean."""
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"UNSUPPORTED_SEARCH_METRIC {metric}")
    arr = np.asarray(matrix, dtype=np.float32)
    q = np.asarray(query_vec, dtype=np.float32).flatten()
    if arr.ndim != 2 or arr.shape[0] == 0 or top_k <= 0:
        return []
    if arr.shape[1] != q.shape[0]:
        raise ValueError(f"Dimension mismatch: {q.shape[0]} vs {arr.shape[1]}")
    if not np.all(np.isfinite(arr)) or not np.all(np.isfinite(q)):
        raise ValueError("Non-finite NaN/Inf vector detected")

    if metric == "cosine":
        qn = q / (float(np.linalg.norm(q)) + 1e-8)
        fn = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8)
        sims = np.dot(fn, qn)
        dists = 1.0 - sims
        order = np.argsort(sims)[::-1]
    else:
        dists = np.linalg.norm(arr - q, axis=1)
        sims = np.clip(1.0 - dists, 0.0, 1.0)
        order = np.argsort(dists)

    excluded = exclude_rows or set()
    ranked: list[tuple[int, float, float]] = []
    for idx in order.tolist():
        if idx in excluded:
            continue
        ranked.append((int(idx), float(dists[idx]), float(max(0.0, sims[idx]))))
        if len(ranked) >= top_k:
            break
    return ranked


def discover_corpus_zip(repo_root: Path) -> Path | None:
    """Locate checked Wiki40 corpus archive via env override or local siblings."""
    candidates: list[Path] = []
    env_zip = os.environ.get("DS201_CORPUS_ZIP", "").strip()
    if env_zip:
        candidates.append(Path(env_zip))
    candidates.extend(
        [
            repo_root / "Wiki40_B2_RAG.zip",
            repo_root.parent / "DS201-Temporal-Retrieval-Learning" / "Wiki40_B2_RAG.zip",
            repo_root / "artifacts" / "Wiki40_B2_RAG.zip",
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _read_jsonl_zip(archive: ZipFile, name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in archive.read(name).splitlines() if line.strip()]


def _load_graph_bundle(
    repo_root: Path, catalog: Catalog
) -> tuple[B2Graph | None, dict[str, str], dict[str, str]]:
    graph_zip = repo_root / "ds201_pilot40_handover_for_qwen.zip"
    if not graph_zip.is_file():
        return None, {}, {}
    try:
        graph = B2Graph.load(graph_zip, GRAPH_ARCHIVE_SHA, catalog)
    except Exception:
        return None, {}, {}
    entity_names: dict[str, str] = {}
    predicates: dict[str, str] = {}
    with ZipFile(graph_zip) as zf:
        for row in _read_jsonl_zip(zf, "data/processed/pilot40_mkg_graph/kg_entities.jsonl"):
            entity_names[row["entity_id"]] = str(row.get("canonical_name") or row["entity_id"])
        for row in _read_jsonl_zip(zf, "data/processed/pilot40_mkg_graph/kg_relations.jsonl"):
            predicates[row["relation_id"]] = str(row.get("predicate") or "liên_quan")
    return graph, entity_names, predicates


def _pick_diverse_samples(
    zf: ZipFile,
    assets: list[dict[str, Any]],
    occ_by_asset: dict[str, list[dict[str, Any]]],
    doc_titles: dict[str, str],
    limit: int = 36,
) -> tuple[LiveGallerySample, ...]:
    candidates: list[tuple[int, int, dict[str, Any], dict[str, Any]]] = []
    seen_docs: set[str] = set()
    for asset in assets:
        member = "bundle/" + asset["blob_uri"]
        if not member.lower().endswith(ALLOWED_GALLERY_EXTS) or member not in zf.namelist():
            continue
        fsize = zf.getinfo(member).file_size
        if fsize > 400_000:
            continue
        occ = (occ_by_asset.get(asset["asset_id"]) or [{}])[0]
        did = str(occ.get("doc_id") or "")
        is_new_doc = 0 if did and did not in seen_docs else 1
        if did:
            seen_docs.add(did)
        candidates.append((is_new_doc, fsize, asset, occ))

    candidates.sort(key=lambda item: (item[0], item[1]))
    samples: list[LiveGallerySample] = []
    for _, _, asset, occ in candidates[:limit]:
        raw_bytes = zf.read("bundle/" + asset["blob_uri"])
        did = str(occ.get("doc_id") or "")
        title = doc_titles.get(did) or "Tư liệu di sản Wiki40"
        samples.append(
            LiveGallerySample(
                sample_id=asset["asset_id"],
                label=f"{title} ({asset['sha256'][:6]})",
                doc_id=did,
                doc_title=title,
                source_revision=str(occ.get("source_revision") or ""),
                asset_id=asset["asset_id"],
                sha256=asset["sha256"],
                blob_uri="bundle/" + asset["blob_uri"],
                gallery_row_id=int(asset["gallery_row_id"]),
                caption=str(occ.get("caption") or title),
                normalization_tag="NFC+RGB",
                is_external_query=False,
                image_bytes=raw_bytes,
            )
        )
    return tuple(samples)


def _load_external_queries(zf: ZipFile) -> tuple[LiveGallerySample, ...]:
    """Nối ảnh mẫu với query ID và SHA-256 trong manifest."""
    members = set(zf.namelist())
    required = {"examples/query_sources.jsonl", "examples/queries.jsonl"}
    if not required <= members:
        return ()
    rows = _read_jsonl_zip(zf, "examples/query_sources.jsonl")
    queries = {row["query_id"]: row for row in _read_jsonl_zip(zf, "examples/queries.jsonl")}
    presets: list[LiveGallerySample] = []
    for row in rows:
        query = queries.get(row["query_id"], {})
        matched_member = query.get("image_path", "")
        if (
            not isinstance(matched_member, str)
            or not matched_member.startswith("examples/query_images/")
            or matched_member not in members
        ):
            continue
        raw_bytes = zf.read(matched_member)
        sha = hashlib.sha256(raw_bytes).hexdigest()
        if sha != query.get("image_sha256"):
            continue
        src_path = str(row.get("source_image_path") or "")
        parts = [p for p in src_path.split("/") if p]
        topic = parts[-2].replace("_", " ") if len(parts) >= 2 else "Di sản Việt Nam"
        presets.append(
            LiveGallerySample(
                sample_id=row["query_id"],
                label=f"Ảnh kiểm thử thực tế: {topic} ({sha[:6]})",
                doc_id="",
                doc_title=topic,
                source_revision="",
                asset_id=f"query:{sha[:12]}",
                sha256=sha,
                blob_uri=matched_member,
                gallery_row_id=None,
                caption=src_path,
                normalization_tag="EXIF+RGB",
                is_external_query=True,
                image_bytes=raw_bytes,
            )
        )
    return tuple(presets)


def _gallery_preview(
    archive: ZipFile, asset: dict[str, Any], occ: dict[str, Any], titles: dict[str, str]
) -> LiveGallerySample:
    """Giữ định danh ảnh gốc khi đọc bản thu nhỏ để so màu."""
    title = titles[occ["doc_id"]]
    return LiveGallerySample(
        sample_id=asset["asset_id"], label=title, doc_id=occ["doc_id"], doc_title=title,
        source_revision=occ["source_revision"], asset_id=asset["asset_id"], sha256=asset["sha256"],
        blob_uri="bundle/" + asset["blob_uri"], gallery_row_id=asset["gallery_row_id"],
        caption=occ.get("caption") or title, normalization_tag="RGB", is_external_query=False,
        image_bytes=archive.read(asset["sha256"] + ".jpg"),
    )


def load_live_retrieval_workspace(repo_root: Path) -> LiveRetrievalWorkspace:
    """Load real Wiki40 heritage gallery, 512D HSV index, B2 SigLIP cache, and B2Graph."""
    corpus_zip = discover_corpus_zip(repo_root)
    if corpus_zip is None:
        return LiveRetrievalWorkspace(
            corpus_zip=None,
            samples=(),
            query_presets=(),
            hsv_matrix=np.zeros((0, 512), dtype=np.float32),
            doc_titles={},
            b2_index=None,
            b2_graph=None,
            entity_names={},
            predicates={},
        )

    index_dir = repo_root / "artifacts" / "b2-embeddings" / "verified-index" / "wiki40"
    b2_index = load_wiki40_handoff(corpus_zip, index_dir) if (index_dir / "b2_handoff_manifest.json").is_file() else None
    with ZipFile(corpus_zip) as zf:
        docs = _read_jsonl_zip(zf, "documents.jsonl")
        doc_titles = {row["doc_id"]: str(row.get("title") or row["doc_id"]) for row in docs}
        assets = sorted(_read_jsonl_zip(zf, "gallery.jsonl"), key=lambda r: r["gallery_row_id"])
        occ_by_asset: dict[str, list[dict[str, Any]]] = {}
        for row in _read_jsonl_zip(zf, "occurrences.jsonl"):
            occ_by_asset.setdefault(row["asset_id"], []).append(row)
        samples = _pick_diverse_samples(zf, assets, occ_by_asset, doc_titles, limit=36)
        ext_queries = _load_external_queries(zf)

    gallery = samples
    preview_path = index_dir.parents[1] / "wiki40-thumbnails.zip"
    if preview_path.exists() and b2_index is not None:
        with ZipFile(preview_path) as previews:
            gallery = tuple(
                _gallery_preview(previews, asset, occ_by_asset[asset["asset_id"]][0], doc_titles)
                for asset in assets
            )
    vecs = [extract_hsv_histogram_512(decode_normalized_image(s.image_bytes, 256)) for s in gallery]
    hsv_matrix = np.vstack(vecs) if vecs else np.zeros((0, 512), dtype=np.float32)
    b2_graph, ent_names, preds = (
        _load_graph_bundle(repo_root, b2_index.catalog) if b2_index is not None else (None, {}, {})
    )
    return LiveRetrievalWorkspace(
        corpus_zip=corpus_zip,
        samples=samples,
        query_presets=tuple((*ext_queries, *samples)),
        hsv_matrix=hsv_matrix,
        doc_titles=doc_titles,
        b2_index=b2_index,
        b2_graph=b2_graph,
        entity_names=ent_names,
        predicates=preds,
        color_gallery=gallery,
    )


def _read_thumb(ws: LiveRetrievalWorkspace, blob_uri: str, sample_by_blob: dict[str, LiveGallerySample]) -> Image.Image:
    if blob_uri in sample_by_blob:
        return decode_normalized_image(sample_by_blob[blob_uri].image_bytes, 384)
    if ws.corpus_zip is not None and ws.corpus_zip.is_file():
        with ZipFile(ws.corpus_zip) as zf:
            if blob_uri in zf.namelist():
                return decode_normalized_image(zf.read(blob_uri), 384)
    raise FileNotFoundError("Thiếu ảnh trong bộ sưu tập")


def _build_b2_res(query_sha, catalog, top_k, doc_hits, image_hits):
    b2_res = B2Result(
        query_id=f"live:{query_sha[:12]}",
        split="interactive",
        gallery_sha256=catalog.gallery_sha256,
        k_image=top_k,
        k_doc=len(doc_hits) or 1,
        exclude_exact_self_match=True,
        image_hits=image_hits,
        document_hits=doc_hits,
        ranking_origin="offline_hsv_demo",
    )
    return b2_res


def _map_occurrences(
    catalog: Catalog, occs: tuple[Occurrence, ...], samp: LiveGallerySample, sim: float,
    doc_map: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Gộp theo phiên bản bài viết và giữ thứ tự lần xuất hiện của ảnh."""
    ev_hits = []
    for occ in occs:
        s_key = scope(occ)
        cids = catalog.by_section.get(s_key, ())
        ev_hits.append(
            {
                "occurrence_id": occ["occurrence_id"],
                "doc_id": occ["doc_id"],
                "source_revision": occ["source_revision"],
                "section_key": occ["section_key"],
                "source_url": occ["source_url"],
                "chunk_id": cids[0] if cids else None,
                "score_text": None,
            }
        )
        dkey = (occ["doc_id"], occ["source_revision"])
        d_entry = doc_map.setdefault(
            dkey,
            {
                "rank": 0,
                "doc_id": dkey[0],
                "source_revision": dkey[1],
                "source_url": occ["source_url"],
                "score_image": sim,
                "asset_ids": [],
                "occurrence_ids": [],
            },
        )
        if samp.asset_id not in d_entry["asset_ids"]:
            d_entry["asset_ids"].append(samp.asset_id)
        d_entry["occurrence_ids"].append(occ["occurrence_id"])
    return ev_hits


def _synthesize_b2_from_hsv(
    ws: LiveRetrievalWorkspace,
    ranked_rows: list[tuple[int, float, float]],
    query_sha: str,
    top_k: int,
) -> tuple[B2Result | None, list[LiveRetrievalHit]]:
    if ws.b2_index is None:
        hits = [
            LiveRetrievalHit(
                rank=r_i + 1,
                asset_id=ws.samples[idx].asset_id,
                doc_id=ws.samples[idx].doc_id,
                doc_title=ws.samples[idx].doc_title,
                sha256_short=ws.samples[idx].sha256[:8],
                distance=round(dist, 4),
                similarity_score=round(sim, 4),
                normalization_tag=ws.samples[idx].normalization_tag,
                blob_uri=ws.samples[idx].blob_uri,
                image=decode_normalized_image(ws.samples[idx].image_bytes, 384),
            )
            for r_i, (idx, dist, sim) in enumerate(ranked_rows)
        ]
        return None, hits

    catalog = ws.b2_index.catalog
    by_asset_id = {a["asset_id"]: a for a in catalog.assets}
    image_hits = []
    doc_map: dict[tuple[str, str], dict[str, Any]] = {}
    ui_hits: list[LiveRetrievalHit] = []
    for rank_i, (idx, dist, sim) in enumerate(ranked_rows, 1):
        samp = (ws.color_gallery or ws.samples)[idx]
        asset = by_asset_id.get(samp.asset_id)
        occs = catalog.occurrences.get(samp.asset_id, ()) if asset else ()
        ev_hits = _map_occurrences(catalog, occs, samp, sim, doc_map)
        image_hits.append(
            {
                "rank": rank_i,
                "asset_id": samp.asset_id,
                "gallery_row_id": samp.gallery_row_id if samp.gallery_row_id is not None else idx,
                "score_image": sim,
                "occurrences": ev_hits,
            }
        )
        ui_hits.append(
            LiveRetrievalHit(
                rank=rank_i,
                asset_id=samp.asset_id,
                doc_id=samp.doc_id,
                doc_title=samp.doc_title,
                sha256_short=samp.sha256[:8],
                distance=round(dist, 4),
                similarity_score=round(sim, 4),
                normalization_tag=samp.normalization_tag,
                blob_uri=samp.blob_uri,
                image=decode_normalized_image(samp.image_bytes, 384),
            )
        )
    doc_hits = sorted(doc_map.values(), key=lambda d: (-d["score_image"], d["doc_id"]))[: min(top_k, 5)]
    for i, d in enumerate(doc_hits, 1):
        d["rank"] = i
    b2_res = _build_b2_res(query_sha, catalog, top_k, doc_hits, image_hits)
    return b2_res, ui_hits


def _rank_siglip(
    ws: LiveRetrievalWorkspace, matched_asset: dict[str, Any], query_sha: str, cleaned_q: str, top_k: int
) -> tuple[B2Result, list[LiveRetrievalHit]]:
    """Truy vấn chỉ mục SigLIP bằng vector có cùng mã băm ảnh."""
    if ws.b2_index is None:
        raise ValueError("Thiếu chỉ mục SigLIP")
    sample_by_blob = {s.blob_uri: s for s in (ws.color_gallery or ws.samples)}
    ui_hits: list[LiveRetrievalHit] = []
    cfg = B2Config(k_image=top_k, k_doc=min(top_k, 5), exclude_exact_self_match=True, rerank_text=False)
    retriever = B2Retriever(ws.b2_index, cfg)
    q_obj = B2Query(
        query_id=f"live:{query_sha[:12]}",
        split="interactive",
        image_path=matched_asset["blob_uri"],
        image_sha256=query_sha,
        question_vi=cleaned_q,
    )
    q_vec = ws.b2_index.image_vectors[matched_asset["gallery_row_id"]]
    b2_res = retriever.retrieve(q_obj, EmbeddingPair(q_vec, None, ws.b2_index.index_sha256))
    by_aid = {a["asset_id"]: a for a in ws.b2_index.catalog.assets}
    for ih in b2_res.image_hits:
        aid = ih["asset_id"]
        asset = by_aid[aid]
        occs = ih["occurrences"]
        did = occs[0]["doc_id"] if occs else ""
        sim = float(max(0.0, ih["score_image"]))
        blob = "bundle/" + asset["blob_uri"]
        ui_hits.append(
            LiveRetrievalHit(
                rank=ih["rank"],
                asset_id=aid,
                doc_id=did,
                doc_title=ws.doc_titles.get(did) or "Tư liệu Wiki40",
                sha256_short=asset["sha256"][:8],
                distance=round(max(0.0, 1.0 - sim), 4),
                similarity_score=round(sim, 4),
                normalization_tag="SigLIP-768D",
                blob_uri=blob,
                image=_read_thumb(ws, blob, sample_by_blob),
            )
        )
    return b2_res, ui_hits


def search_images(
    ws: LiveRetrievalWorkspace,
    *,
    question_text: str,
    metric: str,
    requested_encoder: str,
    top_k: int,
    preset: LiveGallerySample | None = None,
    uploaded_bytes: bytes | None = None,
) -> ImageRanking:
    """Xếp hạng ảnh độc lập với bước hỏi đáp."""
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"UNSUPPORTED_SEARCH_METRIC {metric}")

    warnings: list[str] = []
    raw_bytes = uploaded_bytes if uploaded_bytes is not None else (preset.image_bytes if preset is not None else b"")
    if not raw_bytes:
        raise ValueError("Missing query image bytes")

    query_img = decode_normalized_image(raw_bytes, max_edge=512)
    query_sha = hashlib.sha256(raw_bytes).hexdigest()
    cleaned_q = question_text.strip() or "Đây là gì?"

    # Check if SigLIP 768D index vector exists for this exact image SHA-256
    matched_asset = (
        next((a for a in ws.b2_index.catalog.assets if a["sha256"] == query_sha), None)
        if ws.b2_index is not None
        else None
    )
    use_siglip = (
        requested_encoder == "siglip"
        and ws.b2_index is not None
        and matched_asset is not None
        and metric == "cosine"
    )

    b2_res: B2Result | None = None
    ui_hits: list[LiveRetrievalHit] = []
    effective_encoder = "HSV 512D (CPU Live)"

    if use_siglip and ws.b2_index is not None and matched_asset is not None:
        effective_encoder = "SigLIP 768D (Wiki40 Cache)"
        b2_res, ui_hits = _rank_siglip(ws, matched_asset, query_sha, cleaned_q, top_k)
    else:
        if requested_encoder == "siglip":
            warnings.append(
                "Ảnh tải lên hoặc phép đo Euclidean dùng bộ trích xuất HSV 512 chiều trực tiếp trên CPU do chỉ mục ngoại tuyến chỉ giữ 475 vector SigLIP cho bộ Wiki40."
            )
        q_hsv = extract_hsv_histogram_512(decode_normalized_image(raw_bytes, 256))
        exclude = {i for i, s in enumerate(ws.color_gallery or ws.samples) if s.sha256 == query_sha}
        ranked = rank_dense_vectors(ws.hsv_matrix, q_hsv, metric=metric, top_k=top_k, exclude_rows=exclude)
        b2_res, ui_hits = _synthesize_b2_from_hsv(ws, ranked, query_sha, top_k)

    return ImageRanking(query_img, query_sha, effective_encoder, tuple(ui_hits), b2_res, tuple(warnings))


@dataclass(frozen=True, slots=True)
class _Evidence:
    """Cùng nguồn cho gói suy luận và bản hiển thị rút gọn."""

    candidates: tuple[DocumentCandidate, ...]
    nodes: dict[str, GraphNodeEvidence]
    triplets: list[GraphTripletEvidence]
    passages: list[dict[str, str]]
    display_triplets: list[dict[str, str]]


def _collect_evidence(
    ws: LiveRetrievalWorkspace, b2_res: B2Result | None, rag_mode: str
) -> _Evidence:
    """Giữ đoạn truy xuất ban đầu khi đồ thị không trả về đoạn phù hợp."""
    # Resolve Flat passages + Graph 1-hop triplets via real Wiki40 Catalog & B2Graph
    passages_out: list[dict[str, str]] = []
    triplets_out: list[dict[str, str]] = []
    contract_triplets: list[GraphTripletEvidence] = []
    contract_nodes: dict[str, GraphNodeEvidence] = {}
    doc_candidates: tuple[DocumentCandidate, ...] = ()

    if b2_res is not None and ws.b2_index is not None:
        cat = ws.b2_index.catalog
        doc_candidates = b2_result_to_document_candidates(b2_res, catalog=cat, doc_titles=ws.doc_titles)
        flat_passages = flat_evidence_candidates(cat, b2_res)[:4]
        picked_edges: dict[str, GraphEdge] = {}
        selected_passages = flat_passages
        if rag_mode == "mkg_graph" and ws.b2_graph is not None:
            g_passages, picked_edges = ws.b2_graph.rank(cat, b2_res, max_hops=1, max_edges=10)
            if g_passages:
                selected_passages = g_passages[:4]
        passages_out = [
            {
                "unit_id": p["unit_id"],
                "doc_title": ws.doc_titles.get(p["doc_id"], p["doc_id"]),
                "text": p["text"][:280] + ("..." if len(p["text"]) > 280 else ""),
            }
            for p in selected_passages
        ]
        for edge in picked_edges.values():
            subj = ws.entity_names.get(edge.subject_id, edge.subject_id)
            obj = ws.entity_names.get(edge.object_id, edge.object_id)
            pred = ws.predicates.get(edge.relation_id, "liên_quan")
            quote = cat.chunks[edge.chunk_id]["text"][:160]
            triplets_out.append({"Chủ thể": subj, "Quan hệ": pred, "Đối tượng": obj, "Minh chứng": quote})
            contract_nodes.setdefault(
                edge.subject_id,
                GraphNodeEvidence(entity_id=edge.subject_id, canonical_name=subj, type="entity"),
            )
            contract_nodes.setdefault(
                edge.object_id,
                GraphNodeEvidence(entity_id=edge.object_id, canonical_name=obj, type="entity"),
            )
            contract_triplets.append(
                GraphTripletEvidence(
                    subject=subj,
                    predicate=pred,
                    object=obj,
                    evidence_quote=quote,
                )
            )

    return _Evidence(doc_candidates, contract_nodes, contract_triplets, passages_out, triplets_out)


def _answer_from_evidence(
    ranking: ImageRanking, cleaned_q: str, rag_mode: str, top_k: int,
    evidence: _Evidence, warnings: list[str],
) -> VQAResult:
    """Không dùng cạnh và ứng viên để trả lời câu hỏi ngoài miền."""
    query_sha, ui_hits = ranking.sha, ranking.hits
    doc_candidates = evidence.candidates
    contract_nodes, contract_triplets = evidence.nodes, evidence.triplets
    passages_out = evidence.passages
    out_of_domain = bool(OUT_OF_DOMAIN_RE.search(cleaned_q))
    if out_of_domain:
        doc_candidates = ()
        contract_triplets = []
        contract_nodes = {}

    mquery = MultimodalQuery(
        query_id=f"live:{query_sha[:12]}",
        question_text=cleaned_q,
        query_image_sha256=query_sha,
        top_k=top_k,
        mode="baseline" if rag_mode == "flat_baseline" else "full_dev",
    )
    packager = EvidencePackager(abstain_threshold=0.05)
    g_ev = GraphEvidence(
        subgraph_nodes=tuple(contract_nodes.values()),
        subgraph_triplets=tuple(contract_triplets),
    )
    # In HSV demo on mKG mode, fallback cleanly if matched articles have no verified rules edge unless out_of_domain
    if not out_of_domain and mquery.mode == "full_dev" and not contract_triplets and doc_candidates:
        mquery = MultimodalQuery(
            query_id=mquery.query_id,
            question_text=cleaned_q,
            query_image_sha256=query_sha,
            top_k=top_k,
            mode="baseline",
        )
        if ui_hits:
            warnings.append("Chủ thể đứng đầu chưa có cạnh đồ thị trong gói quy tắc thử nghiệm; hệ thống lùi về ngữ cảnh đoạn văn phẳng.")

    packet = packager.package(mquery, doc_candidates, g_ev, ())
    abstained = packet.summary.abstain_recommended
    if abstained:
        answer = "Chưa đủ thông tin từ kho bằng chứng di sản để khẳng định câu trả lời."
    elif contract_triplets:
        t0 = contract_triplets[0]
        top_t = ui_hits[0].doc_title if ui_hits else ""
        answer = f"Liên quan tới {top_t}: {t0.subject} ({t0.predicate} -> {t0.object}). {passages_out[0]['text'] if passages_out else ''}"
    elif passages_out:
        answer = f"Ngữ cảnh truy xuất ({passages_out[0]['doc_title']}): {passages_out[0]['text']}"
    else:
        answer = f"Đã định vị {len(ui_hits)} ảnh di sản gần nhất trong thư viện."

    vqa_res = VQAResult(
        query_id=mquery.query_id,
        answer=answer,
        confidence=packet.summary.top_confidence,
        is_abstained=abstained,
        citations=tuple(d.doc_id for d in doc_candidates[:3]),
        evidence_packet=packet,
    )
    return vqa_res


def execute_live_retrieval(
    ws: LiveRetrievalWorkspace,
    *,
    question_text: str,
    metric: str,
    rag_mode: str,
    requested_encoder: str,
    top_k: int,
    preset: LiveGallerySample | None = None,
    uploaded_bytes: bytes | None = None,
) -> LiveRetrievalResponse:
    """Execute live visual retrieval and build real Wiki40 + mKG EvidencePacket."""
    ranking = search_images(
        ws, question_text=question_text, metric=metric, requested_encoder=requested_encoder,
        top_k=top_k, preset=preset, uploaded_bytes=uploaded_bytes,
    )
    cleaned_q = question_text.strip() or "Đây là gì?"
    query_img, query_sha, effective_encoder = ranking.image, ranking.sha, ranking.encoder
    ui_hits, b2_res, warnings = ranking.hits, ranking.result, list(ranking.warnings)

    evidence = _collect_evidence(ws, b2_res, rag_mode)
    passages_out, triplets_out = evidence.passages, evidence.display_triplets
    vqa_res = _answer_from_evidence(ranking, cleaned_q, rag_mode, top_k, evidence, warnings)
    packet_dict = asdict(vqa_res.evidence_packet)
    return LiveRetrievalResponse(
        query_image=query_img,
        query_sha256=query_sha,
        requested_encoder=requested_encoder,
        effective_encoder=effective_encoder,
        metric=metric,
        rag_mode=rag_mode,
        top_k=top_k,
        hits=tuple(ui_hits),
        vqa_result=vqa_res,
        packet_dict=packet_dict,
        graph_triplets=tuple(triplets_out),
        passages=tuple(passages_out),
        warnings=tuple(warnings),
    )
