# Truy xuất ảnh và VQA văn hóa Việt Nam — DS201

Theo [quyết định](DECISIONS.md), DS201 kết hợp truy xuất bằng chứng và trả lời câu hỏi về ảnh. Dùng [dataset](../data/DATA-CARD.md); Basic RAG trước mKG-RAG, cùng VQA model/prompt/decode sau resource gate.

| Hợp đồng | Nội dung |
|---|---|
| Input | Câu hỏi, ảnh câu hỏi/image ID, gallery và KB/version |
| Output | Answer hoặc từ chối, image/context IDs và nguồn/evidence |
| Đánh giá | Retrieval qrels và VQA gold/normalization/evaluator là hai contract riêng |

[ARCHITECTURE](ARCHITECTURE.md) mô tả luồng, [EXPERIMENTS](EXPERIMENTS.md) khóa phép đánh giá. QA labels không tự thay retrieval qrels. Repo retrieval-only [CS406](https://github.com/JH111334/CS406) là dự án đồng hành, không là pipeline thứ hai của repo này.

[mKG-RAG](https://arxiv.org/abs/2508.05318v2) và [upstream pin](../THIRD_PARTY_NOTICES.md) là hướng development. Adaptation đề xuất, chưa reproduction/implementation/metric; qrels/gold/scorer/model/compute HOLD.
