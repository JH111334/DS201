# Kiến trúc chung

Tiền đề: [TOPIC](TOPIC.md), [DATA](DATA.md), [EXPERIMENTS](EXPERIMENTS.md). Cả hai repo dùng package `mkg_rag` và core contract `MKG-RAG-20261013`; core manifest SHA-256 `468f43abc020c6f5d77b8ec3d6b66b17828ade8ed0a52a0d6ae10e741c8c5794`. Repo đồng hành: [JH111334/CS406](https://github.com/JH111334/CS406).

| Đường dẫn | Vai trò hiện có / gate tiếp theo |
|---|---|
| src/mkg_rag/contracts.py, data/ | Query/document/evidence, fixture loader và group leakage checks; data thật HOLD |
| preprocessing/, features/ | Token anchor và encoder interface; ảnh/learned encoder chưa triển khai |
| graph/ | Kiểm provenance, bbox và graph offline trong document; SGG/matching HOLD |
| retrieval/ | Lexical document recall + bounded fixture graph search; QM/vector search chưa triển khai |
| generation/ | Policy fail-closed; không có model/provider hoặc API client |
| evaluation/ | Retrieval recall cho gold judged; BEM/InfoSeek evaluator HOLD |
| pipeline.py, scripts/run_fixture.py | Contract replay CPU với config/fixture/code lineage |
| ui/, streamlit_app/ | Chỉ đọc version/evidence/warnings/SHA-256 của artifact |
| configs/, schemas/, registries/ | Gate, core hashes và nguồn immutable |
| tests/, .github/workflows/ | Regression về leakage, graph scope, invalid input và execution gate; CI offline |
| Documents/, Workflows/ | Context/tiến độ/decision chung và luồng phát triển |

Không có cấu hình host cá nhân, thư viện API provider, credential hoặc history workspace cá nhân. Core không gọi mạng. Folder/interface tồn tại chỉ là scaffold; không tự mở training hoặc suy luận. Source/data/models có revisions/license/gate riêng khi được bổ sung qua PR.
