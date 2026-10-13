# Đề tài chung và final development pipeline

**Hỏi đáp thị giác dựa trên đồ thị tri thức đa phương thức bằng mKG-RAG**. CS406 và DS201 cùng một chủ đề, một hướng phát triển, cùng protocol dữ liệu/evaluation; khác trọng tâm giao nhận theo môn.

Input: image + question và knowledge documents có text/ảnh, rights/provenance/version. Output mục tiêu: answer/abstention và source/document/entity/relation/region evidence có receipt.

Nguồn thuật toán: [mKG-RAG, arXiv v2](https://arxiv.org/abs/2508.05318v2), §§3.1–3.2/4.1; code [commit e9cc3f5728bb](https://github.com/xandery-geek/mKG-RAG/tree/e9cc3f5728bb8cf1d3904614532a7345db0f0f47), accessed 2026-10-13.

Pipeline đích: rights/manifest/split gate → segment ảnh–text → textual graph + SGG/visual graph → matching → graph offline từng document → QM document recall → compose graph theo query → entity/relation search + bounded expansion → answer/citations/abstention → frozen evaluator/replay.

CS406 tập trung ảnh/bbox/SGG/visual alignment; DS201 tập trung representation/Question Converter/Q-Former và contrastive + KL. Cả nhóm cùng làm data/evaluator/integration; đây không phải hai đề tài độc lập.

Giả thuyết: Structured multimodal graph và learned query–evidence alignment cải thiện retrieval/answer so với document RAG khi giữ generator, evidence budget và split/evaluator. Bác bỏ nếu gain mất trên entity/source-held-out, do near-duplicate, tăng budget hoặc evidence không đúng.

Chốt hướng không chứng minh pipeline đã triển khai. Hiện chỉ lexical fixture replay, chưa decode ảnh, xây SGG, chạy QM hoặc generation. QM implementation/checkpoint trong upstream đã pin chưa được xác minh đầy đủ; cần giải quyết trước claim reproduction. Generator/dependency khác paper phải gắn nhãn adaptation.
