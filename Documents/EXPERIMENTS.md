# Kế hoạch đánh giá DS201

Theo [TOPIC](../README.md#topic) và [DATA](DATA.md), baseline Basic RAG trước mKG-RAG. Metrics chưa chạy.

## Retrieval trong DS201

Khóa gallery/query/qrels/group split/K/evaluator hash. K=1/5/10 là đề xuất. Recall@K dùng judged relevant images; MRR dùng rank relevant đầu tiên; nDCG@K khi qrels graded. Báo judged coverage/unjudged policy; nhãn VQA không tự là qrels.

Cùng encoder/gallery/evidence budget; ablate từng thành phần graph. Chấm alias/chủ thể dễ nhầm/thiếu context trên slice đủ mẫu; paired wins/ties/losses, counterexamples và seed/CI.

## VQA

Review question-image-answer gold/aliases. Khóa Unicode NFC/whitespace/alias/tokenization trước Normalized EM/Token F1; không tự bỏ dấu tiếng Việt. Review correctness/support bởi ảnh/evidence, báo hallucination/abstention riêng. Official scorer UNKNOWN.

Chấm end-to-end và oracle image/evidence để tách lỗi retrieval/answer. Cùng VQA model/prompt/decode/evidence budget cho baseline/development. Không gộp kết quả với repo [CS406](https://github.com/JH111334/CS406).

## Split và resources

Group exact/near-duplicates, source/entity và QA paraphrase trước split; preprocessing học chỉ fit train. Answer val/test không vào index/graph/tuning. Test không chọn cấu hình. Ghi config/data/code/evaluator hash, latency, invalid và RAM/VRAM peak. Retrieval CPU trước; VQA/graph sau resource gate. Qrels/gold/split/model/compute HOLD.
