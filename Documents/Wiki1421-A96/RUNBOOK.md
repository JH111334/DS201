# Tái lập Wiki1421 A96

A96 lưu lần đối chứng bốn nhánh. [Runbook B64](../Wiki1421-B64/RUNBOOK.md) dẫn tới gói mã và biên nhận hiện hành, gồm Graph có guard và bộ dựng G_v khóa revision.

[Mã nguồn](../../SourceCode/wiki1421_a96/) giữ byte của các entry point và backend đã chạy. Hai tệp phụ được chỉnh khoảng trắng và đối chiếu cây cú pháp. [Manifest](../../SourceCode/wiki1421_a96/source-manifest.json) ghi SHA-256 từng tệp và cây staging. Các báo cáo [Entity](Bao-cao-Truy-van-Entity-Flat-RAG-DS201-v2.pdf) và [Graph Top-K](Bao-cao-Graph-TopK-Embedding-DS201-v2.pdf) mô tả phương pháp. [Bảng điểm](RESULTS.md) ghi kết quả native.

## Đầu vào đã ghim

| Tài sản | Dùng cho |
|---|---|
| [Handoff A2 và H1](https://drive.google.com/drive/folders/1s7V_7Ht9IVjFAnc6EciqgG1EXz-mZFL1) | Câu hỏi, split, ảnh A96, notebook H1 và bản D2 gồm corpus, index, row map, filter. |
| [Graph v3.1.0](https://drive.google.com/file/d/1ajVlFMacEt1QIJWyiaUebKp6EJFcuUc9/view) | Entity/relation, provenance, row map và vector. Mapping v2 ghim cùng corpus H1. |
| [Jina-CLIP v2](https://huggingface.co/jinaai/jina-clip-v2) | Trọng số được kiểm SHA và mount từ phiên Kaggle CPU riêng. Revision nằm trong receipt H1. |
| [CulturalPangea-7B](https://huggingface.co/neulab/CulturalPangea-7B), [G1 adapter](https://drive.google.com/drive/folders/1w7iygIxnZ8o8-8X8-gopOwfq49GaqTiV) | Snapshot base/vision và adapter G1, bản vá Q-Former trên checkout LLaVA. Revision nằm trong receipt runtime. |

Mã launcher trên Kaggle trỏ tới các nguồn riêng tư đã dùng ở lượt gốc. Tài khoản tái lập cần quyền đọc những nguồn này hoặc mount lại đúng byte. SHA trong receipt kiểm nội dung; quyền truy cập do chủ nguồn quản lý. Raw predictions, corpus, index, ảnh, weights và answer refs nằm ở nguồn đã ghim. Gold A2 chỉ được cấp cho scorer.

## Luồng đã chạy

1. **H1 query-only.** Kaggle mở GPU RTX PRO 6000 qua nguồn Generalist Gaming Agent. Launcher kiểm tên thiết bị và CUDA, rồi xác minh bytes Jina, D2, row map, filter và 96 ảnh. Transformers 4.51.3 chạy Jina. H1 xuất rankings và evidence với shortlist chung.
2. **Entity và Graph.** `run_wiki1421_stage2.py encode` xuất cache ảnh và chữ theo query. `retrieve` dùng A4 và mapping v2 để sinh B0–B3. Entity xếp lại shortlist. Graph duyệt một hop trong các bài đã truy xuất; khi thiếu cạnh hợp lệ, luồng dùng Flat + Entity.
3. **CulturalPangea.** `run_pangea_rag_inference.py infer-arm --arm all` dùng Transformers 4.57.6, nạp G1 một lần cho mỗi ma trận bốn arm và lưu receipt theo arm. `run_pangea_rag_experiments.py evaluate` dùng A2 cho EM, Token F1 và KTC theo cặp. [H1](Evidence/h1-receipt.json) · [Cache Jina](Evidence/jina-components-receipt.json) · [Replay](Evidence/replay-receipt.json).

Lượt đầu hoàn tất H1 và cache Jina rồi dừng trước khi sinh. Phiên khôi phục dùng lại hai receipt cùng cache, áp dụng bản vá Q-Former đã ghim, chạy chẩn đoán K, replay và sinh đủ 768 lượt cho hai ma trận. [Phiên H1](https://www.kaggle.com/code/qh0205/ds201-wiki1421-a96-e2e) · [Phiên chấm](https://www.kaggle.com/code/qh0205/ds201-wiki1421-a96-resume) · [Biên nhận hoàn tất](Evidence/kaggle-run-status.json).

## Kiểm CLI và replay

Tại `SourceCode/wiki1421_a96`, đặt `PYTHONPATH=src` rồi kiểm các lệnh sau bằng Python 3.12.

```powershell
$env:PYTHONPATH = 'src'
py -3.12 -B scripts/prepare_pangea_h1_evidence.py --help
py -3.12 -B scripts/run_wiki1421_stage2.py --help
py -3.12 -B scripts/run_pangea_rag_inference.py --help
py -3.12 -B scripts/run_pangea_rag_experiments.py --help
py -3.12 -B -m unittest discover -s tests
```

Để chạy replay CPU, dùng `run_wiki1421_stage2.py retrieve` với graph bundle, receipt bundle, mapping, receipt mapping, corpus, thư mục H1, cohort, cache ảnh/chữ, tokenizer và K=1. Replay từ mã bàn giao cho bốn packet khớp từng byte với phiên Kaggle. Khi sinh đáp án, dùng runtime đã xác nhận và release riêng của plan. [Biên nhận tái lập](Evidence/handoff-validation.json) · [Cấu hình Stage 2](../../SourceCode/wiki1421_a96/configs/wiki1421-stage2.json).
