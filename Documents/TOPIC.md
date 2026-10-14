# Truy xuất ảnh và VQA văn hóa Việt Nam

Quyết định người dùng 14/10/2026 theo [DECISIONS](DECISIONS.md): CS406 chỉ truy xuất ảnh; DS201 truy xuất ảnh kết hợp VQA. Chung [dataset](../data/DATA-CARD.md), gallery và protocol retrieval; Basic RAG trước mKG-RAG.

| Môn | Input | Output |
|---|---|---|
| CS406 | Truy vấn tiếng Việt, gallery/version, K | image ID, rank, score, nguồn/context |
| DS201 | Câu hỏi, ảnh câu hỏi/image ID, gallery và KB/version | Answer hoặc từ chối, image/context IDs, nguồn/evidence |

CS406 không có generator/VQA score. DS201 có VQA gold/evaluator riêng; QA labels không thay retrieval qrels. [ARCHITECTURE](ARCHITECTURE.md) mô tả luồng, [EXPERIMENTS](EXPERIMENTS.md) khóa contract.

[mKG-RAG](https://arxiv.org/abs/2508.05318v2) và [upstream pin](../THIRD_PARTY_NOTICES.md) là development. Adaptation đề xuất, chưa reproduction/implementation/metric.
