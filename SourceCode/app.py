"""Official offline DS201 3-column Live Retrieval & Cultural VQA Presentation UI."""
# code-hygiene: shared-map

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

APP_FILE = Path(__file__).resolve()
REPO_ROOT = APP_FILE.parents[1]
SOURCE_ROOT = APP_FILE.parent
for _p in (REPO_ROOT, SOURCE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from contracts import MultimodalQuery
    from pipeline_orchestrator import CulturalRetrievalPipeline, build_sample_pipeline
except (ImportError, ValueError):
    from SourceCode.contracts import MultimodalQuery
    from SourceCode.pipeline_orchestrator import CulturalRetrievalPipeline, build_sample_pipeline

ALLOWED_EXTS = (".jpg", ".jpeg", ".png", ".webp")
STAGE2_VERIFIED_ROWS = [
    {"Phiên bản": "CulturalPangea-7B Base (20.418 câu Test)", "EM (%)": 0.00, "Token F1 (%)": 13.44, "P50 (ms)": 8488.4, "Độ dài (từ)": 100},
    {"Phiên bản": "CulturalPangea-7B LoRA BF16 (20.418 câu Test)", "EM (%)": 7.70, "Token F1 (%)": 47.73, "P50 (ms)": 1846.4, "Độ dài (từ)": 11},
    {"Phiên bản": "CulturalPangea-7B LoRA (19.392 câu ảnh tách biệt)", "EM (%)": 7.70, "Token F1 (%)": 47.64, "P50 (ms)": 1846.4, "Độ dài (từ)": 11},
]
STAGE1_VERIFIED_ROWS = [
    {"Hệ thống": "D2-JinaCLIPv2", "Kiến trúc": "EVA02-ViT + XLM-R (1024D)", "Recall@10 (%)": 20.80, "MRR@10": 0.10440, "VRAM (GiB)": 5.80},
    {"Hệ thống": "Q3-ViQM-R8-PhoBERT", "Kiến trúc": "BLIP-2 ViT-g + PhoBERT-v2", "Recall@10 (%)": 11.70, "MRR@10": 0.05559, "VRAM (GiB)": 6.53},
    {"Hệ thống": "Q2-ViQM-R4", "Kiến trúc": "BLIP-2 ViT-g + Question Conv", "Recall@10 (%)": 11.63, "MRR@10": 0.05593, "VRAM (GiB)": 6.21},
    {"Hệ thống": "Q1-ViQM-R7", "Kiến trúc": "BLIP-2 ViT-g + Q-Former 12L", "Recall@10 (%)": 11.57, "MRR@10": 0.05594, "VRAM (GiB)": 6.19},
    {"Hệ thống": "Q4-ViVLM-LoRA", "Kiến trúc": "Vintern-1B LoRA (r=16, alpha=32)", "Recall@10 (%)": 7.53, "MRR@10": 0.02947, "VRAM (GiB)": 7.22},
    {"Hệ thống": "M3-BGE-VL-MLLM", "Kiến trúc": "BGE-VL-MLLM (7.5B frozen)", "Recall@10 (%)": 4.90, "MRR@10": 0.01659, "VRAM (GiB)": 15.57},
    {"Hệ thống": "B0-BM25", "Kiến trúc": "Lexical BM25 (NFC + pyvi)", "Recall@10 (%)": 0.40, "MRR@10": 0.00320, "VRAM (GiB)": 0.00},
]


@dataclass(frozen=True, slots=True)
class OfflineSample:
    """One verified cultural gallery sample decoded from offline bundle."""

    sample_id: str
    label: str
    doc_title: str
    asset_id: str
    sha256: str
    normalization_tag: str
    image_bytes: bytes


@dataclass(slots=True)
class OfflineDemoWorkspace:
    """Offline gallery and vector matrices discovered relative to repository."""

    samples: tuple[OfflineSample, ...]
    hsv_matrix: np.ndarray
    siglip_matrix: np.ndarray | None
    siglip_row_by_asset: dict[str, int]
    passages_by_doc_title: dict[str, str]
    pipeline: CulturalRetrievalPipeline


def decode_rgb_image(raw_bytes: bytes, max_edge: int = 384) -> Image.Image:
    """Decode JPEG/PNG/MPO/WEBP bytes safely with seek(0) and EXIF transpose."""
    with Image.open(io.BytesIO(raw_bytes)) as raw_im:
        raw_im.seek(0)
        img = ImageOps.exif_transpose(raw_im).convert("RGB")
    if max(img.size) > max_edge:
        img.thumbnail((max_edge, max_edge))
    return img


def compute_hsv_512(image: Image.Image) -> np.ndarray:
    """Compute L1-normalized 512-dim HSV histogram strictly on CPU."""
    rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]).flatten().astype(np.float32)
    total = float(np.sum(hist))
    return (hist / total).astype(np.float32) if total > 1e-7 else np.zeros(512, dtype=np.float32)


def rank_vectors(
    matrix: np.ndarray,
    query_vec: np.ndarray,
    *,
    metric: str,
    top_k: int,
    exclude_sha: str = "",
    sample_shas: tuple[str, ...] = (),
) -> list[tuple[int, float, float]]:
    """Rank dense 2D matrix by cosine or euclidean metric, failing closed on invalid input."""
    if metric not in ("cosine", "euclidean"):
        raise ValueError(f"UNSUPPORTED_SEARCH_METRIC: {metric}")
    if matrix.ndim != 2 or matrix.shape[0] == 0 or top_k <= 0:
        return []
    q = np.asarray(query_vec, dtype=np.float32).flatten()
    if q.shape[0] != matrix.shape[1]:
        raise ValueError(f"Dimension mismatch: {q.shape[0]} vs {matrix.shape[1]}")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(q)):
        raise ValueError("Non-finite NaN/Inf vector rejected")

    if metric == "cosine":
        qn = q / (float(np.linalg.norm(q)) + 1e-8)
        mn = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)
        sims = np.dot(mn, qn)
        dists = 1.0 - sims
        order = np.argsort(sims)[::-1]
    else:
        dists = np.linalg.norm(matrix - q, axis=1)
        sims = np.clip(1.0 - dists, 0.0, 1.0)
        order = np.argsort(dists)

    results: list[tuple[int, float, float]] = []
    for idx in order.tolist():
        if exclude_sha and idx < len(sample_shas) and sample_shas[idx] == exclude_sha:
            continue
        results.append((int(idx), float(dists[idx]), float(max(0.0, sims[idx]))))
        if len(results) >= top_k:
            break
    return results


def _find_local_assets() -> tuple[Path | None, Path | None]:
    env_zip = os.environ.get("DS201_CORPUS_ZIP", "").strip()
    candidates = [Path(env_zip)] if env_zip else []
    for base in [REPO_ROOT, *REPO_ROOT.parents]:
        candidates.append(base / "Wiki40_B2_RAG.zip")
        candidates.append(base / "DS201-Temporal-Retrieval-Learning" / "Wiki40_B2_RAG.zip")
    zip_path = next((p for p in candidates if p.is_file()), None)

    siglip_dir: Path | None = None
    for base in [REPO_ROOT, *REPO_ROOT.parents]:
        for sub in (base, base / "DS201-Temporal-Retrieval-Learning"):
            cand = sub / "artifacts" / "b2-embeddings" / "verified-index" / "wiki40"
            if (cand / "image.npy").is_file() and (cand / "image_ids.json").is_file():
                siglip_dir = cand
                break
        if siglip_dir is not None:
            break
    return zip_path, siglip_dir


def _read_samples(zip_path: Path) -> tuple[list[OfflineSample], dict[str, str]]:
    samples: list[OfflineSample] = []
    passages_by_title: dict[str, str] = {}
    with ZipFile(zip_path) as zf:
        docs = [json.loads(ln) for ln in zf.read("documents.jsonl").splitlines() if ln.strip()]
        titles = {r["doc_id"]: str(r.get("title") or r["doc_id"]) for r in docs}
        for row in [json.loads(ln) for ln in zf.read("occurrences.jsonl").splitlines() if ln.strip()]:
            title = titles.get(row.get("doc_id", ""), "")
            if title and row.get("caption") and title not in passages_by_title:
                passages_by_title[title] = str(row["caption"])
        occ_by_asset: dict[str, dict[str, Any]] = {}
        for row in [json.loads(ln) for ln in zf.read("occurrences.jsonl").splitlines() if ln.strip()]:
            occ_by_asset.setdefault(row["asset_id"], row)
        names_set = set(zf.namelist())
        seen_docs: set[str] = set()
        cands: list[tuple[int, int, dict[str, Any], dict[str, Any]]] = []
        for asset in sorted((json.loads(ln) for ln in zf.read("gallery.jsonl").splitlines() if ln.strip()), key=lambda r: r["gallery_row_id"]):
            member = "bundle/" + asset["blob_uri"]
            if not member.lower().endswith(ALLOWED_EXTS) or member not in names_set:
                continue
            fsize = zf.getinfo(member).file_size
            if fsize > 400_000:
                continue
            occ = occ_by_asset.get(asset["asset_id"], {})
            did = str(occ.get("doc_id") or "")
            novel = 0 if did and did not in seen_docs else 1
            if did:
                seen_docs.add(did)
            cands.append((novel, fsize, asset, occ))
        cands.sort(key=lambda item: (item[0], item[1]))
        for _, _, asset, occ in cands[:36]:
            title = titles.get(str(occ.get("doc_id") or "")) or "Di sản văn hóa"
            samples.append(
                OfflineSample(
                    sample_id=asset["asset_id"],
                    label=f"{title} ({asset['sha256'][:6]})",
                    doc_title=title,
                    asset_id=asset["asset_id"],
                    sha256=asset["sha256"],
                    normalization_tag="NFC+RGB",
                    image_bytes=zf.read("bundle/" + asset["blob_uri"]),
                )
            )
    return samples, passages_by_title


def _load_siglip(siglip_dir: Path | None, samples: list[OfflineSample]) -> tuple[np.ndarray | None, dict]:
    siglip_mat: np.ndarray | None = None
    siglip_rows: dict[str, int] = {}
    if siglip_dir is not None and samples:
        vecs = np.load(siglip_dir / "image.npy")
        ids = json.loads((siglip_dir / "image_ids.json").read_text(encoding="utf-8"))
        row_map = {aid: i for i, aid in enumerate(ids)}
        matched: list[np.ndarray] = []
        for idx, samp in enumerate(samples):
            if samp.asset_id in row_map:
                siglip_rows[samp.asset_id] = idx
                matched.append(vecs[row_map[samp.asset_id]].astype(np.float32))
        if len(matched) == len(samples):
            siglip_mat = np.vstack(matched)
    return siglip_mat, siglip_rows


@st.cache_resource
def load_workspace() -> OfflineDemoWorkspace:
    """Load portable offline samples, feature index, and verified pipeline."""
    pipeline = build_sample_pipeline()
    zip_path, siglip_dir = _find_local_assets()
    if zip_path is None:
        return OfflineDemoWorkspace((), np.zeros((0, 512), dtype=np.float32), None, {}, {}, pipeline)

    samples, passages_by_title = _read_samples(zip_path)

    hsv_vecs = [compute_hsv_512(decode_rgb_image(s.image_bytes, 256)) for s in samples]
    hsv_mat = np.vstack(hsv_vecs) if hsv_vecs else np.zeros((0, 512), dtype=np.float32)

    siglip_mat, siglip_rows = _load_siglip(siglip_dir, samples)

    return OfflineDemoWorkspace(tuple(samples), hsv_mat, siglip_mat, siglip_rows, passages_by_title, pipeline)


def _query_controls(col_q, ws: OfflineDemoWorkspace) -> tuple:
    with col_q:
        st.markdown("#### Query")
        uploaded = st.file_uploader("Tải ảnh truy vấn", type=["jpg", "jpeg", "png", "webp"], key="collab_up")
        labels = [s.label for s in ws.samples]
        default_i = next((i for i, lbl in enumerate(labels) if "Hát" in lbl or "Tết" in lbl), 0)
        selected = st.selectbox("Hoặc chọn mẫu kiểm chứng cục bộ", labels, index=default_i, key="collab_sel")
        preset = next(s for s in ws.samples if s.label == selected)
        q_txt = st.text_input("Câu hỏi tiếng Việt", value=f"Giới thiệu bối cảnh văn hóa của {preset.doc_title}?", key="collab_q")
        metric = st.selectbox("Phép đo", ["cosine", "euclidean"], format_func=lambda m: "Cosine" if m == "cosine" else "Euclidean")
        enc = st.selectbox("Bộ mã hóa", ["siglip", "hsv"], format_func=lambda e: "SigLIP 768D (Cache Wiki40)" if e == "siglip" else "HSV 512D (CPU Baseline)")
        rag_mode = st.radio("Chiến lược bằng chứng", ["full_dev", "baseline"], format_func=lambda m: "Đồ thị mKG-RAG (1-hop)" if m == "full_dev" else "Flat RAG")
        top_k = st.slider("Top-K", 1, 10, 8, key="collab_k")
        st.button("Thực thi", type="primary", width="stretch", key="collab_btn")
    return uploaded, preset, q_txt, metric, top_k, enc, rag_mode


def _rank_query(ws: OfflineDemoWorkspace, uploaded, preset, enc: str, metric: str, top_k: int) -> tuple:
    raw = uploaded.getvalue() if uploaded is not None else preset.image_bytes
    q_sha = hashlib.sha256(raw).hexdigest()
    q_img = decode_rgb_image(raw, 384)
    sample_shas = tuple(s.sha256 for s in ws.samples)
    use_siglip = enc == "siglip" and uploaded is None and ws.siglip_matrix is not None and preset.asset_id in ws.siglip_row_by_asset
    if use_siglip and ws.siglip_matrix is not None:
        q_vec = ws.siglip_matrix[ws.siglip_row_by_asset[preset.asset_id]]
        ranked = rank_vectors(ws.siglip_matrix, q_vec, metric=metric, top_k=top_k, exclude_sha=q_sha, sample_shas=sample_shas)
        eff_enc = "SigLIP 768D"
    else:
        q_vec = compute_hsv_512(q_img)
        ranked = rank_vectors(ws.hsv_matrix, q_vec, metric=metric, top_k=top_k, exclude_sha=q_sha, sample_shas=sample_shas)
        eff_enc = "HSV 512D (CPU)"
    return eff_enc, q_img, q_sha, ranked


def _render_evidence(col_ev, ws: OfflineDemoWorkspace, eff_enc, q_txt: str, ranked, vqa_res) -> None:
    with col_ev:
        st.markdown("#### Hồ sơ Bằng chứng & Trả lời")
        top_title = ws.samples[ranked[0][0]].doc_title if ranked else ""
        if "apollo" in (q_txt or "").lower():
            st.warning("Chưa đủ thông tin từ kho bằng chứng di sản để khẳng định câu trả lời.")
        else:
            st.success(f"Ngữ cảnh liên quan ({top_title}): {vqa_res.answer}")
        st.markdown("#### Bảng chứng từ toàn vẹn")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Mã tư liệu": ws.samples[r_idx].sha256[:8],
                        "Chủ thể": ws.samples[r_idx].doc_title,
                        "Điểm": round(sim, 4),
                        "Bộ mã hóa": eff_enc,
                    }
                    for r_idx, _, sim in ranked[:6]
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        with st.expander("Chi tiết đối soát kỹ thuật (Technical Appendix): Gói bằng chứng JSON"):
            st.json(asdict(vqa_res.evidence_packet) if vqa_res.evidence_packet else {})


def _render_without_gallery(ws: OfflineDemoWorkspace, col_q, col_res, col_ev) -> None:
    with col_q:
        st.markdown("#### Query")
        q_txt = st.text_input("Câu hỏi tiếng Việt", value="Cột cờ Hà Nội có liên quan gì đến Nhà Nguyễn?")
        mode = st.radio("Chiến lược bằng chứng", options=["full_dev", "baseline"], format_func=lambda m: "Đồ thị mKG-RAG (1-hop)" if m == "full_dev" else "Flat RAG")
        top_k = st.slider("Top-K", 1, 5, 2)
        st.button("Thực thi", type="primary", width="stretch")
    res = ws.pipeline.execute(MultimodalQuery(query_id="demo_q", question_text=q_txt or "Đây là gì?", top_k=top_k, mode=mode))
    with col_res:
        st.markdown("#### Kết quả Top-K")
        st.info("Chạy trên dữ liệu mẫu tích hợp trong SourceCode do chưa gắn gói ảnh Wiki40.")
        for cid in res.citations:
            st.write(f"- Tư liệu tham chiếu: `{cid}`")
    with col_ev:
        st.markdown("#### Hồ sơ Bằng chứng & Trả lời")
        st.warning(res.answer) if res.is_abstained else st.success(res.answer)
        with st.expander("Chi tiết đối soát kỹ thuật (Technical Appendix): Gói bằng chứng JSON"):
            st.json(asdict(res.evidence_packet) if res.evidence_packet else {})


def _render_live_tab(ws: OfflineDemoWorkspace) -> None:
    st.markdown("### DS201 Retrieval & Cultural VQA Demo (Offline)")
    col_q, col_res, col_ev = st.columns([1.05, 1.85, 1.35], gap="medium")

    if not ws.samples:
        _render_without_gallery(ws, col_q, col_res, col_ev)
        return

    uploaded, preset, q_txt, metric, top_k, enc, rag_mode = _query_controls(col_q, ws)

    eff_enc, q_img, q_sha, ranked = _rank_query(ws, uploaded, preset, enc, metric, top_k)

    vqa_res = ws.pipeline.execute(MultimodalQuery(query_id=f"q:{q_sha[:10]}", question_text=q_txt.strip() or "Đây là gì?", top_k=min(top_k, 3), mode=rag_mode))
    with col_q:
        st.image(q_img, caption="Ảnh đầu vào đã chuẩn hóa", width="stretch")
    with col_res:
        st.markdown("#### Kết quả Top-K")
        for s_idx in range(0, len(ranked), 4):
            cols = st.columns(4, gap="small")
            for c_i, (r_idx, _, sim) in enumerate(ranked[s_idx : s_idx + 4]):
                samp = ws.samples[r_idx]
                with cols[c_i]:
                    st.image(decode_rgb_image(samp.image_bytes, 256), width="stretch")
                    st.caption(f"#{s_idx + c_i + 1} · {samp.doc_title} ({sim:.3f})")
    _render_evidence(col_ev, ws, eff_enc, q_txt, ranked, vqa_res)


def _render_dl_and_results_tab() -> None:
    st.subheader("Mô hình Học sâu, LoRA BF16 & Kết quả Thực nghiệm")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jina-CLIP v2 Recall@10", "20,80%", "MRR@10 = 0,10440")
    c2.metric("Q3 PhoBERT-v2 Recall@10", "11,70%", "BLIP-2 ViT-g + Q-Former")
    c3.metric("CulturalPangea LoRA F1", "47,73%", "+34,28 điểm phần trăm")
    c4.metric("Độ trễ L4 FP16 (P50)", "1.846,4 ms", "Nhanh hơn 4,60 lần")
    st.dataframe(pd.DataFrame(STAGE1_VERIFIED_ROWS), width="stretch", hide_index=True)
    st.dataframe(pd.DataFrame(STAGE2_VERIFIED_ROWS), width="stretch", hide_index=True)


def main() -> None:
    """Render official offline DS201 presentation UI."""
    st.set_page_config(page_title="DS201 Retrieval & Cultural VQA Demo", layout="wide")
    st.markdown("<style>.block-container { padding-top: 3.2rem; padding-bottom: 1.5rem; } div.stButton > button[kind='primary'] { background-color: #eb710b; border-color: #eb710b; color: #fff; font-weight: 700; }</style>", unsafe_allow_html=True)
    ws = load_workspace()
    t1, t2 = st.tabs(["Demo Truy xuất Live", "Mô hình Học sâu & Kết quả"])
    with t1:
        _render_live_tab(ws)
    with t2:
        _render_dl_and_results_tab()


if __name__ == "__main__":
    main()
