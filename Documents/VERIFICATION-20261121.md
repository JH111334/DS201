# Báo cáo kiểm chứng bàn giao DS201 ngày 21/11/2026

Phạm vi gồm Module 1 của DS201, gói ảnh bổ sung cho kho bằng chứng Wiki và pilot VQA A2 theo validation của VietCultureVQA. Tiền đề là [nền tảng ingest](Foundation/README.md), [data card](../data/DATA-CARD.md) và [biên nhận nhóm cho pilot](https://github.com/JH111334/DS201/blob/c08c8d24b78c5184f06a1de5272139dbf636c289/Documents/PILOT-RECEIPT-20261121.json). Wiki là kho evidence cho inference. Đáp án A2 dùng để chấm.

## A1 — Canonical ingest và đợt ảnh bổ sung

- **40 bài mẫu.** Bản replay hiện tại xác minh 34 tệp metadata và 1.030 tệp ảnh, 0 sai SHA-256. Bundle có 40 document, 1.133 section, 7.549 block, 5.629 text unit, 475 ảnh duy nhất, 496 liên kết ảnh và 1.449 dòng HOLD. Giữ doc ID nguồn. Không có khóa ngoại mồ côi. Có 7 ảnh MPO, 6 ảnh EXIF đảo kích thước và 8 cặp RGB derivative đạt kiểm định. Một ảnh vừa MPO vừa định hướng EXIF.
- **PostgreSQL 17.11.** Biên nhận của nhóm ghi PASS cho sáu bảng và 496 dòng ở view section_image_context. SHA-256 của DDL trên checkout khớp biên nhận (5a5985ede67d070a16fc5b03eaa9b10c64257c8ab0237c8c7a4655a0a26950cd). Manifest nhóm bắt đầu bằng ee42fb1298d7, manifest bundle kiểm lại bắt đầu bằng 5eddb718178c. Số đếm khớp giữa hai bundle. Lượt này chỉ chạy loader ở chế độ verify-only và đọc biên nhận SQL đã ghim.
- **1.381 bài ngoài mẫu.** Đã giải nén năm ZIP ảnh và ZIP index. Đối chiếu SHA-256 cả năm shard theo index. Khớp 5.032/5.032 tệp, tổng 9.016.113.461 byte, gồm 3.996 ảnh nguồn/rendition và 1.036 RGB. Có 195 đường dẫn trùng pilot, tất cả cùng checksum. SHA-256 SHA256SUMS.txt là 2ec792def132c6fb2f07f5f8a846df73c1ae6a8f80c40cd90ae47d96441e3854.
- **Join và quyền.** 1.381 doc ID đúng phần bù của 40 bài trong registry 1.421 tài liệu. Khớp toàn bộ 7.694 occurrence với manifest gốc, gồm 5.226 hàng có đường dẫn/khóa nối và 2.468 hàng thiếu đường dẫn. Phủ theo bài là 1.069 có byte, 280 không có hàng ảnh, 32 có hàng ảnh nhưng thiếu đường dẫn. Trong các hàng có byte, 2.021 vẫn mang RIGHTS_REVIEW_REQUIRED. Canonical JSONL được giao chỉ có 40 bài đầy đủ section/block. 1.381 bài còn ở phạm vi đối chiếu byte/manifest, chờ canonical cùng revision và quyết định về quyền trước khi mở rộng ingest.

## A2 — Split, BM25 và chấm lại GPU pilot

- Đã ghim và kiểm SHA-256 ba split gốc tại revision cc8be7959e9667e9802053bc7f50677f70ea5730. Đếm 94.884 train, 20.343 validation và 20.418 test, tổng 135.645. Bộ chấm tự kiểm oracle và abstain trên toàn bộ 20.343 nhãn validation. Đuôi dài nhất có 72 token theo bộ tách của scorer. Khớp 60/60 query ID, câu hỏi và SHA ảnh với nguồn validation. Mẫu chọn đủ 12 nhóm × 5 loại câu hỏi. Có 0 SHA ảnh pilot xuất hiện trong train/test và 455 SHA ảnh trùng xuyên split ở toàn tập. Near-duplicate thị giác vẫn chưa chạy. [Revision dữ liệu](https://huggingface.co/datasets/Dangindev/viet-cultural-vqa/tree/cc8be7959e9667e9802053bc7f50677f70ea5730)
- Kiểm 64 tệp inventory, giải mã đủ 60 ảnh pilot. BM25 tái tạo đúng từng byte candidates-bm25.jsonl cho 60/60 câu, mỗi câu ba document khác nhau. Kết quả phủ 33/40 tài liệu. SHA-256 là 5795ab69cd67a1cf2d8d23b885e4254872c5af2fe7c4f8156e4d7491030871b5.
- Đối chiếu hash runner, scorer, inputs và predictions. Closed không có unit evidence. Wiki40 tham chiếu đúng các unit được đưa vào prompt. Hai config lưu cùng revision Qwen 66285546d2b821cf421d4f5eb2576359d3770cd3, CUDA/FP16, greedy và cap 32 token. Trường khác nhau là checksum danh sách ứng viên. Chấm lại từ nhãn nguồn, khớp 120/120 dòng và cả năm lát cắt. Gói answer_refs.jsonl của lần chấm trước chưa có để kiểm đồng nhất byte. Smoke CPU 2 câu và resume 2 dòng do nhóm ghi trong biên nhận. GPU lần này được kiểm qua artifact và chấm lại, chưa chạy sinh lại.

| Validation pilot | EM | Token F1 | Abstain | Latency trung vị |
|---|---:|---:|---:|---:|
| Closed, 60 câu | 0% | 15,98% | 11/60 | 1.533 ms |
| Wiki40, 60 câu | 0% | 10,74% | 17/60 | 1.537 ms |

Wiki40 giảm 5,24 điểm phần trăm Token F1. Có 14 ca tăng, 19 hòa, 27 giảm. Số ca chạm cap là 28/60 ở Closed và 22/60 ở Wiki40. Lát mô tả giảm nhiều nhất (−12,39 điểm phần trăm). Pilot này chưa hỗ trợ chọn Wiki40 thay Closed. Chưa pin peak VRAM, chưa có phép đối chứng Flat–Graph hoặc qrels để đánh giá chất lượng retrieval.

## Illumination và bàn giao code

| Nhóm bao phủ | Bằng chứng |
|---|---|
| EXERCISED_PASS | Kiểm toàn bộ checksum và join của đợt bổ sung. DS201 đạt 15/15 kiểm định Illumination và 18/18 kiểm định đường dẫn/ID trên bundle 40 bài. Quét NFC và span đủ 5.629 text unit, kiểm baseline → full_dev → baseline và abstain ngoài miền. Chấm lại hai lượt GPU trên dữ liệu validation đã ghim. |
| STATIC_READ_ONLY | Đọc biên nhận SQL và CPU resume của nhóm. Đối chiếu DDL, công bố license nguồn và hash cấu hình GPU. |
| UNSCANNED_OR_SKIPPED_BRANCHES | Giải mã và ingest toàn bộ 1.381 bài, replay SQL trên manifest hiện tại, near-duplicate thị giác, tokenizer đích cho dense encoder, chạy pretrained SigLIP/SigLIP2 và resume B1, benchmark retrieval/VQA toàn tập và train. |

- **P0.** Xin canonical section/block cho 1.381 bài ở cùng release và giữ HOLD quyền trước khi mở rộng gallery. Gắn SQL receipt mới nếu nạp lại đúng manifest đang dùng.
- **P1.** B1 cần vectors, row IDs, ranking, receipt pretrained trên pixel thật cho 16 ảnh/32 đoạn và một lần resume. Dùng cohort phân tầng, kiểm giới hạn encoder trên phần đuôi. Sau đó mới chạy đối chứng kiểm soát trên cùng ID/nguồn/budget. Audit ảnh gần trùng trước benchmark hoặc train.

Unit test offline đạt 18/18. Các điểm vào mới gồm [đối chiếu ảnh](../scripts/verify_image_handoff.py), [BM25](../scripts/pilot_bm25.py), [kiểm artifact pilot](../scripts/verify_pilot_handoff.py), [đối chiếu gold gốc](../scripts/verify_pilot_gold.py) và [scorer A2](../scripts/score_vqa.py). Giữ scorer và BM25 theo code đã ghim của nhóm. Payload ảnh, splits gốc, gold và predictions lưu ngoài Git.
