"""Trình chiếu truy xuất ảnh văn hóa trên bộ Wiki40 cục bộ."""

from __future__ import annotations

import logging
import os
from html import escape
import sys
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

import streamlit as st
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VCQA_DATA_ROOT", HERE.parents[1])).expanduser().resolve()
if str(HERE / "src") not in sys.path:
    sys.path.insert(0, str(HERE / "src"))

from ds201_temporal_learning.ui.live_retrieval import (
    ImageRanking, LiveRetrievalHit, LiveRetrievalWorkspace,
    load_live_retrieval_workspace, search_images,
)

from ds201_temporal_learning.ui.demo_context import QuestionContext, load_edges, select_context

QUESTIONS = {
    "Vịnh Hạ Long": "Hòn Đỉnh Hương được in trên tờ tiền nào?",
    "Hát xoan": "Hát Xoan được truyền dạy cho ai?",
    "Tết Trung thu": "Những lồng đèn tượng trưng cho điều gì?",
    "Bánh cuốn": "Bánh cuốn nhân thường ăn kèm với gì?",
    "Bánh giầy": "Bánh giầy gắn liền với địa danh nào?",
}

TOPICS = tuple(QUESTIONS)


@st.cache_resource(show_spinner=False)
def workspace() -> LiveRetrievalWorkspace:
    """Đọc danh mục một lần cho các phiên trình chiếu."""
    return load_live_retrieval_workspace(ROOT)


def select_image(ws: LiveRetrievalWorkspace) -> ImageRanking | None:
    """Chọn một nguồn ảnh và cập nhật ngay khi đổi truy vấn."""
    source = st.segmented_control(
        "Nguồn ảnh", ["Ảnh mẫu", "Tải ảnh lên"], default="Ảnh mẫu",
        required=True, label_visibility="collapsed", width="stretch", key="source",
    )
    preset, data = None, None
    if source == "Ảnh mẫu":
        by_title = {s.doc_title: s for s in ws.samples}
        titles = [t for t in TOPICS if t in by_title] or list(by_title)
        title = st.selectbox("Chọn ảnh", titles, label_visibility="collapsed", key="topic")
        preset = by_title[title]
    else:
        file = st.file_uploader(
            "Chọn ảnh từ máy", type=["jpg", "jpeg", "png", "webp"],
            max_upload_size=15, label_visibility="collapsed", key="upload",
        )
        if file is None:
            return None
        data = file.getvalue()
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP", "MPO"} or image.width * image.height > 32_000_000:
                raise ValueError("Ảnh không phù hợp")
            image.verify()
    return search_images(
        ws, question_text="", metric="cosine", requested_encoder="siglip",
        top_k=3, preset=preset, uploaded_bytes=data,
    )


@st.dialog("Tư liệu ảnh", width="medium")
def details(ws: LiveRetrievalWorkspace, hit: LiveRetrievalHit) -> None:
    """Mở đúng ảnh và nguồn của kết quả được chọn."""
    st.image(hit.image, width="stretch")
    st.subheader(hit.doc_title)
    if ws.b2_index:
        occurrences = ws.b2_index.catalog.occurrences.get(hit.asset_id, ())
        occ = next((row for row in occurrences if row["doc_id"] == hit.doc_id), {})
        caption = occ.get("caption")
        if caption and caption != hit.doc_title:
            st.write(caption)
        url = occ.get("source_url") or ""
        if url.startswith("https://vi.wikipedia.org/"):
            st.link_button("Xem bài gốc", url)


def show_matches(ws: LiveRetrievalWorkspace, ranking: ImageRanking) -> None:
    """Hiện ba ảnh đầu theo thứ tự điểm cosine."""
    if not ranking.hits:
        st.info("Không tìm thấy ảnh phù hợp.")
        return
    for start in range(0, min(3, len(ranking.hits)), 3):
        for col, hit in zip(st.columns(3, gap="small"), ranking.hits[start:start + 3]):
            with col, st.container(key=f"match_{hit.rank}"):
                st.image(hit.image, width="stretch")
                st.html(f'<span class="rank">{hit.rank:02}</span>')
                if st.button(hit.doc_title, key=f"open_{hit.rank}", width="stretch", icon=":material/arrow_outward:", icon_position="right"):
                    details(ws, hit)


@st.cache_resource(show_spinner=False)
def verified_edges() -> list[dict]:
    """Nạp phần đồ thị đã đối chiếu với danh mục ảnh."""
    return load_edges(ROOT / "artifacts/b2-embeddings/demo-graph.json", workspace())


def evidence(context: QuestionContext) -> None:
    """Hiện đoạn gốc và quan hệ nếu có, không sinh đáp án."""
    edge = context.edge
    relation = ""
    if edge:
        left, verb, right = (
            escape(edge[k]) for k in ("subject_local_np", "predicate_surface", "object_local_np")
        )
        relation = f'<div class="chain"><b>{left}</b><span>→ {verb} →</span><b>{right}</b></div>'
    url = context.url
    title = escape(context.title)
    if url.startswith("https://vi.wikipedia.org/"):
        title = f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">{title} ↗</a>'
    st.html(f'<article class="source"><div class="byline">Tư liệu liên quan · {title}</div>'
            f'{relation}<div class="quote">{escape(context.quote)}</div></article>')


def main() -> None:
    """Giao diện trình chiếu chung cho hai lớp."""
    st.set_page_config(page_title="VCQA - Văn hóa việt nam", layout="wide", initial_sidebar_state="collapsed")
    st.html(Path(__file__).with_name("presentation.css"))
    try:
        with st.spinner("Đang mở bộ sưu tập…"):
            ws = workspace()
    except (OSError, ValueError, KeyError, BadZipFile):
        logging.exception("Không đọc được Wiki40")
        st.error("Không mở được bộ sưu tập.")
        return
    if not ws.samples or not ws.b2_index:
        st.info("Không mở được bộ sưu tập.")
        return
    with st.container(key="heading"):
        title_col, mode_col = st.columns([4, 1], vertical_alignment="center")
        with title_col:
            st.html('<div class="mast"><span class="seal">✳</span><h1>VCQA - Văn hóa việt nam</h1></div>')
        with mode_col:
            expanded = st.toggle("Mở rộng", key="expanded")
    left, right = st.columns([1, 2.35], gap="large")
    with left, st.container(key="query"):
        st.subheader("Ảnh truy vấn")
        try:
            ranking = select_image(ws)
        except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
            st.warning("Vui lòng chọn ảnh JPG, PNG hoặc WebP hợp lệ, tối đa 32 megapixel.")
            return
        if ranking:
            st.image(ranking.image, width="stretch")
            topic = st.session_state.get("topic") if st.session_state.source == "Ảnh mẫu" else None
            question = st.text_area(
                "Câu hỏi", value=QUESTIONS.get(topic, ""), placeholder="Nhập câu hỏi về ảnh…",
                key=f"question_{ranking.sha}", height=92, max_chars=None,
            ).strip()
    with right:
        st.subheader("Ảnh tương đồng")
        if ranking is None:
            st.caption("Chọn ảnh để tìm trong bộ sưu tập.")
            return
        show_matches(ws, ranking)
        if question:
            context = select_context(ws, ranking, question, verified_edges() if expanded else [], expanded)
            if context:
                evidence(context)
            else:
                st.caption("Chưa tìm thấy tư liệu liên quan.")


if __name__ == "__main__":
    main()
