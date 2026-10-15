# DS201 — Truy xuất ảnh và VQA văn hóa Việt Nam

Truy xuất bằng chứng cho câu hỏi về ảnh văn hóa Việt Nam, rồi trả lời kèm nguồn hoặc từ chối khi thiếu bằng chứng. Repo làm việc chung của **JH111334, khanghl và Minh Phạm**.

[Pipeline DS201](DS201-PIPELINE.pdf) · [Kiến trúc](Documents/ARCHITECTURE.md) · [Dữ liệu](data/DATA-CARD.md) · [Tiến độ](Documents/PROGRESS.md)

<a id="topic"></a>

## Đề tài và hợp đồng

| Thành phần | Phạm vi DS201 |
|---|---|
| Input | Câu hỏi, ảnh câu hỏi/image ID, gallery và KB/version |
| Output | Answer hoặc từ chối, image/context IDs và nguồn/evidence |
| Đánh giá | Retrieval qrels và VQA gold/normalization/evaluator tách riêng |

1. **Baseline:** Basic RAG truy xuất ảnh/context gắn image ID và nguồn; kết hợp câu hỏi, ảnh và evidence trong VQA model cố định sau gate.
2. **Development:** adaptation mKG-RAG sau baseline. Truy xuất document → tìm/mở rộng trên graph → cùng VQA model/prompt/decode để so sánh.
3. **Đánh giá:** giữ cùng split, encoder và evidence budget; chi tiết ở [EXPERIMENTS](Documents/EXPERIMENTS.md).

Pipeline là **thiết kế đề xuất, chưa đánh giá thực nghiệm**. Qrels/split/model/compute còn HOLD; nhãn VQA không tự là gold truy xuất. Không đưa đáp án validation/test vào index hoặc graph. VQA gold/scorer giữ HOLD; model/prompt/decode được cố định trước so sánh.

Chỉ giữ PDF đúng môn, nguyên byte và trình bày đã chốt. Repo đồng hành [CS406](https://github.com/JH111334/CS406) tách riêng; dùng chung quyết định về dữ liệu/protocol khi phù hợp, không gộp output hoặc metric hai môn.

## Kiến trúc thư mục

```text
DS201/
├── README.md
├── DS201-PIPELINE.pdf
├── Documents/                   # Kỹ thuật, định hướng, quyết định và trạng thái
├── Reference/                   # Nguồn tham khảo theo người đóng góp
│   ├── JH111334/
│   ├── khanghl/
│   └── choeee766/
├── SourceCode/                  # Khung triển khai dự kiến
│   ├── preprocessing/
│   ├── baseline/
│   ├── development/
│   ├── evaluation/
│   └── vqa/
├── configs/
│   ├── baseline/
│   └── development/
├── data/                        # Metadata và LFS hiện có
│   ├── raw/
│   ├── processed/
│   └── splits/
├── Reports/
│   ├── figures/
│   └── tables/
├── Receipts/
├── scripts/
└── tests/
```

Các nhánh triển khai mới chỉ có `.gitkeep` để Git lưu cấu trúc; **chưa có mã nguồn, config chạy, test, model hoặc dịch vụ**. `SourceCode/preprocessing` chuẩn bị dữ liệu; `baseline` và `development` giữ hai phương án; `evaluation` dùng cùng contract. `vqa` dành riêng cho DS201, dùng chung giữa hai phương án khi được triển khai. Không chạy model/compute trước khi các gate dữ liệu và đánh giá được mở.

`Documents` chứa nội dung nội bộ của project. `Reference` dành cho nguồn bên ngoài, thẻ nguồn và ghi chú theo người đóng góp; không thay quyết định/trạng thái project. `Reports` lưu báo cáo/hình/bảng; `Receipts` dành cho evidence run khi thực nghiệm được phép.

<a id="documents"></a>

## Tài liệu project

| Tài liệu | Nội dung |
|---|---|
| [ARCHITECTURE](Documents/ARCHITECTURE.md) | Input, xử lý, output theo từng giai đoạn |
| [DATA](Documents/DATA.md) và [data card](data/DATA-CARD.md) | Vai trò dữ liệu, provenance, split và nhãn cần review |
| [EXPERIMENTS](Documents/EXPERIMENTS.md) | Baseline/development, phép đánh giá và resource gates |
| [DECISIONS](Documents/DECISIONS.md) | Quyết định và lịch sử thay đổi |
| [PROGRESS](Documents/PROGRESS.md) | Phần đã kiểm và bước tiếp theo |
| [COLLABORATION](Documents/COLLABORATION.md) | Quy tắc làm việc chung và hướng dẫn agent |
| [THIRD_PARTY_NOTICES](Documents/THIRD_PARTY_NOTICES.md) | Nguồn phương pháp, giấy phép và attribution |

[mKG-RAG v2](https://arxiv.org/abs/2508.05318v2) và [upstream đã pin](Documents/THIRD_PARTY_NOTICES.md) là căn cứ cho hướng development, chưa là reproduction/implementation hoặc metric của nhóm. Dữ liệu dùng [Viet Cultural VQA](data/DATA-CARD.md) tại revision đã pin; quyền từng ảnh, qrels và các giới hạn giữ theo data card.

<a id="team"></a>

## Thành viên

| Thành viên | GitHub |
|---|---|
| JH111334 | [JH111334](https://github.com/JH111334) |
| khanghl | [khanghl](https://github.com/khanghl) |
| Minh Phạm | [choeee766](https://github.com/choeee766) |

Cả ba cùng làm dữ liệu, baseline và đánh giá. Phân công người phụ trách/review theo issue; không tự gán nhiệm vụ. Đọc [cách đóng góp](.github/CONTRIBUTING.md) trước khi sửa, giữ provenance và cập nhật quyết định/trạng thái khi cần.

## Giấy phép

[MIT](LICENSE) áp dụng cho phần nhóm sở hữu. Dataset, paper và nguồn bên thứ ba giữ giấy phép riêng trong [data card](data/DATA-CARD.md) và [notices](Documents/THIRD_PARTY_NOTICES.md).
