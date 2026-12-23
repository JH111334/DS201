# Nền tảng nhập liệu DS201

Chuyển canonical JSONL từ crawler theo section thành bundle nạp PostgreSQL semeval v2.2. Bundle giữ nguồn, revision, cấu trúc section và vị trí ảnh.

## Đầu vào

Canonical JSONL và thư mục chứa ảnh đã tải. Có thể ghim SHA-256 của canonical và manifest khi bàn giao giữa các máy.

## Xử lý

Kiểm cấu trúc canonical, chuẩn hóa NFC, tạo ID từ nguồn và revision, giữ offset Unicode và SHA-256 của ảnh. Ảnh thiếu byte vào HOLD. Hash sai hoặc trùng khóa khác nội dung làm dừng xuất bundle.

## Đầu ra

Sáu bảng documents, document_sections, document_blocks, image_assets, document_images và text_units. Bundle gồm CSV, JSONL, blob và manifest. Loader PostgreSQL nạp trong một transaction và chạy hai kiểm tra toàn vẹn.

## Điểm bàn giao

Cấp bundle READY cho phần retrieval và VQA. Các bước retrieval, sinh đáp án và đánh giá theo phân công nhóm.

## Chạy từ gốc repo

Thay các giá trị trong dấu góc trước khi chạy. Dùng thư mục xuất mới. `--input-sha256` và `--manifest-sha256` nhận hash từ nguồn bàn giao. Chỉ nạp bundle do module xuất hoặc có manifest đã ghim. Dùng PostgreSQL đã cài và database đã chọn. Lệnh áp dụng DDL dành cho database mới. Nạp lại cùng khóa làm rollback transaction.

```powershell
py -3.12 -m pip install -r SourceCode/preprocessing/section_ingest/requirements.txt
$env:PYTHONPATH = 'SourceCode'
py -3.12 -B -m preprocessing.section_ingest --input <canonical.jsonl> --asset-root <asset-root> --out <new-bundle>
py -3.12 -B -m preprocessing.section_ingest.load --bundle <new-bundle> --verify-only
# Chọn database DS201 bằng cấu hình PostgreSQL của bạn.
psql -X -v ON_ERROR_STOP=1 -f Documents/Foundation/Schema/schema.sql
py -3.12 -B -m preprocessing.section_ingest.load --bundle <new-bundle>
py -3.12 -B -m unittest discover -s tests -p test_section_ingest.py -v
```

[Tổng quan](DS201-Foundation.pdf) · [Crawl](Crawl/DS201-Crawl.pdf) · [Module](../Pipelines/DS201-PIPELINE.pdf) · [Đặc tả](Module/PIPELINE-SPECIFICATION.md) · [Schema](Schema/DS201-Schema.pdf) · [DDL](Schema/schema.sql) · [Phạm vi nhóm](../COLLABORATION.md)

Hợp đồng canonical lấy từ crawler SemEval MM-CultureQA 0.2.1. [Giấy phép Apache-2.0](../../SourceCode/preprocessing/section_ingest/LICENSE-APACHE-2.0.txt) đi cùng phần schema nguồn.
