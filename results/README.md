# DS201 · Kết quả và nguồn đối chiếu

[Trang chính](../README.md) · [Báo cáo nhóm](report.pdf) · [Notebook](../notebooks/) · [SHA-256](sha256.json)

[A96 và B64](vqa/dev.csv) là điểm theo tập phát triển. Dòng P0 chỉ khảo sát K nên để trống EM khi bảng nguồn chỉ nêu F1. Kết quả P1 đọc từ hai bảng tổng hợp A96 và B64. Mã lịch sử trong các gói này có tệp đã thay đổi so với manifest, vì vậy bảng Dev chỉ dùng để đối chiếu kết quả đã công bố.

## Truy xuất đoạn

| Nguồn | Phạm vi |
|---|---|
| [Toàn bộ lượt chạy](retrieval/all_runs.csv) | 9 lượt thử, 16 validation và 16 test đầy đủ. Chỉ nhóm full/test được tổng hợp. |
| [Tám hệ thống](retrieval/summary.csv) · [Độ lệch giữa seed](retrieval/seed_sd.csv) | Recall và MRR theo thang 0–1, độ trễ theo ms, bộ nhớ theo GiB. M3 thiếu phép đo độ trễ. |
| [Cùng họ](retrieval/paired_ci.csv) · [Khác họ](retrieval/cross_paired_ci.csv) | Hiệu A trừ B theo thang 0–1. Khoảng 95% đã tính theo nhóm truy vấn. |
| [Bộ mã hóa và dữ liệu](config/retrieval.json) | Mô tả kiến trúc, lô, seed và bộ tối ưu. Ba mã băm dạng tiền tố chỉ dùng nhận diện phiên bản. |

## Huấn luyện và suy luận

![Loss theo bước của hai bộ sinh](training/loss.svg)

| Tệp | Nội dung |
|---|---|
| [Qwen](training/qwen.csv) · [CulturalPangea](training/pangea.csv) | 296 mốc mỗi mô hình, từ bước 20 đến 5.920, trích trường log_history của Trainer. Cả hai trạng thái cuối ghi 5.931 bước. |
| [Các nhánh học](config/generation.json) · [Bộ thích nghi](config/adapter_config.json) | Phân biệt lịch học từ mô hình gốc, học tiếp từ G1 và kế hoạch thử nghiệm. |
| [Wiki1421](config/wiki.json) · [Đồ thị](config/stage2.json) | Số vùng, quan hệ, ngưỡng và ví dụ Quan họ. |
| [Học tiếp](config/train.json) · [Suy luận](config/full_test.json) | Cấu hình chạy B1–B3, phiên bản mô hình, prompt và ngân sách token. D2 tại đây là bản dựng lại. |
| [Chấm ngữ nghĩa](config/semantic.json) · [Kết quả](vqa/semantic.json) | mBERT tầng 9, tách khỏi cột E5 trong bảng chính. |

## Hỏi đáp

| Bảng | Cách đọc |
|---|---|
| [Thắng, hòa, thua](vqa/paired_counts.csv) · [Cách tính](../notebooks/05_a2_replay.ipynb) | Theo nhánh bên trái, cùng 20.418 câu mỗi cặp. Hai câu trả lời khác nhau có thể cùng điểm. |
| [Chín cấu hình](vqa/models.csv) | Mỗi hàng 20.418 câu. EM và Token F1 A2 theo %, E5 nhân 100. BLEU-4, ROUGE-L và TokenF1_UTS theo thang 0–1. |
| [G0, G1 và Flat](vqa/flat_rag_vs_g0_g1_full_test.csv) | Độ dài, độ trễ, tỷ lệ từ chối và mức chạm giới hạn 128 token. |
| [12 chủ đề](vqa/topics.csv) · [Chi tiết G1 và Flat](vqa/g1_vs_flat_12_categories.csv) | G1, Flat, V6 theo bảng đã làm tròn trong báo cáo. B1–B3 lấy từ kết quả theo nhóm. Tính trung bình có trọng số theo số câu. |
| [Ảnh trùng](vqa/g1_vs_flat_unseen_breakdown.csv) · [B1–B3](vqa/graph.json) | Các lát cắt theo SHA-256, độ khó, chủ đề và thay đổi bằng chứng. |
| [Đối chứng với G1 và Flat](vqa/paired.json) · [KTC trong báo cáo](vqa/report_ci.csv) | Tệp JSON dùng tỷ lệ 0–1. Tệp CSV dùng điểm phần trăm F1 hoặc điểm E5 đã nhân 100. |
| [Câu đổi trạng thái](vqa/cases.json) | Số trường hợp, các đáp án theo thứ tự G1, Flat, V6 và phép thử phụ tách khỏi bảng chín cấu hình. |

## Đối chiếu theo câu

[Tám trạng thái Exact Match](vqa/em_states.csv) phân nhóm từng câu theo thứ tự B1, B2, B3. Giá trị 1 biểu thị khớp đáp án sau chuẩn hóa. Chẳng hạn, 011 gồm 81 câu B2 và B3 cùng trả lời đúng khi B1 sai. Tổng tám hàng bằng 20.418 câu.

[Bộ chấm A2](../scripts/replay_final.py) tính lại từng trạng thái từ [dự đoán đầy đủ](../SourceCode/ragaware_final/results/201FINAL.csv). Chênh lệch Token F1 được tính riêng vì một câu sai Exact Match vẫn có thể khớp một phần đáp án.

## Nguồn và mức tái lập

[Bản kê 12 notebook gốc](training/source_notebooks.csv) lưu dấu vết các bước trích xuất, huấn luyện, suy luận và demo của nhóm tại revision `14d02b1`. [Bảng nguồn](sources.json) ghi SHA-256 của CSV và trạng thái Trainer trước khi trích xuất. Các bảng bổ sung về trường hợp, cấu hình và KTC được tổng hợp từ báo cáo, slide và hồ sơ chạy của nhóm.

[Chương trình đối chiếu](../notebooks/review.py) kiểm tra SHA-256, tập seed, trung bình, độ lệch chuẩn, phân vị, số câu và chênh lệch điểm. Các khoảng bootstrap được đọc từ bảng gốc. Tái huấn luyện cần dữ liệu và trọng số ngoài repo.

Các đường dẫn `experiment/` trong [bảng nguồn](sources.json) ghi vị trí ở phiên bản gốc. Bản hiện hành lưu mỗi bảng một lần trong [truy xuất](retrieval/) hoặc [hỏi đáp](vqa/). [Danh sách SHA-256](sha256.json) dùng đường dẫn tương đối từ thư mục này.

[Báo cáo](report.pdf) · [Nguồn LaTeX](latex/) · [Cấu hình](config/README.md)

Biên dịch từ `results/latex/` với IEEEtran và gói tiếng Việt bằng `pdflatex main.tex`, `bibtex main` rồi `pdflatex main.tex` hai lần.
