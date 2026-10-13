# Protocol thí nghiệm

Tiền đề: [TOPIC](TOPIC.md), [DATA](DATA.md). Chưa có measured benchmark; fixture chỉ kiểm behavior contract.

Khóa anchor/parent/hypothesis, manifest, group split, gold/qrels, evaluator/parser/slice và hashes trước comparison. So document-only → graph → multimodal graph → learned QM bằng một biến mỗi lần; giữ candidate/evidence budget và generator. Cấu hình paper Kd=10, Kg=10, l=1 chỉ PAPER_REPORTED, chưa FINAL_USED.

CS406 ablate visual regions/relations/alignment; DS201 ablate frozen vs learned representation và KL/converter. Báo Recall@K/MRR và evidence coverage; answer chính dùng E-VQA BEM hoặc InfoSeek evaluator theo answer type sau parity gate. Recall/EM fixture không thay official metrics.

Receipt tối thiểu: config/data/split/gold/evaluator/code hashes, seed/CI, denominator/coverage, invalid/abstention, latency/peak RAM/VRAM. Paired case/slice delta, wins/ties/losses, regression/rescued case/counterexample; tách observation khỏi nguyên nhân. Dừng/rollback khi leak, provenance sai, thiếu gold hoặc vượt resource.

Tier đầu là CPU baseline. Local RTX 2050 4 GB cần resource probe trước candidate; model size không chứng minh fit. Chạy cloud/training/generation phải có resource budget/model/license gate riêng; pipeline chốt không cấp phép compute.
