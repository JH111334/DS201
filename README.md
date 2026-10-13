# DS201 — mKG-RAG

**Hỏi đáp thị giác dựa trên đồ thị tri thức đa phương thức bằng mKG-RAG** là đề tài chung CS406–DS201. Đây là repo cộng tác private, mã nhóm MIT; [context và tiến độ](Documents/README.md) được viết riêng cho nhóm. [Nguồn phương pháp](THIRD_PARTY_NOTICES.md) đã pin.

Cài Python 3.12, `python -m pip install -e .`; chạy `python -m unittest discover -s tests -v`, `python scripts/validate_project.py`, `python scripts/run_fixture.py`. Khi không cài package trên PowerShell: `$env:PYTHONPATH='src'`.

Hiện chỉ lexical graph fixture CPU; chưa decode ảnh, xây SGG/QM, train hoặc generation. Data/model/compute cần gate riêng. UI optional: `python -m pip install -e .[ui]`, `streamlit run streamlit_app/app.py`; UI chỉ đọc artifact.

[Hướng dẫn cộng tác](CONTRIBUTING.md) · [kiến trúc](Documents/ARCHITECTURE.md) · [MIT](LICENSE).
