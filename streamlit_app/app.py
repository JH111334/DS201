"""Hiện receipt local; không download, train hoặc inference."""

import sys
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mkg_rag.ui.artifacts import load_artifact

st.title("mKG-RAG — Receipt fixture")
path = ROOT / "artifacts/fixture-result.json"
if path.is_file():
    try:
        result, digest = load_artifact(path)
        st.caption(f"SHA-256: {digest}")
        st.warning("Synthetic fixture; chưa có benchmark hoặc answer generation.")
        st.json(result)
    except (OSError, ValueError) as exc:
        st.error(str(exc))
else:
    st.info("Chạy scripts/run_fixture.py để tạo receipt local.")
