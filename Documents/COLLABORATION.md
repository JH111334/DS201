# Làm việc chung

Nhóm có đúng ba [thành viên](Thành%20viên.md): JH111334, khanghl và Minh Phạm (choeee766), cùng thực hiện [đề tài](TOPIC.md) cho hai môn.

Chia việc theo issue: kiểm dữ liệu, xây qrels, thiết kế baseline, rồi development. Mỗi việc có người phụ trách, đầu ra và người review; chưa tự gán nhiệm vụ cho thành viên.

Dùng branch và PR cho thay đổi chung. Khi đổi quyết định, cập nhật [DECISIONS](DECISIONS.md), [PROGRESS](PROGRESS.md) và repo đồng hành [CS406](https://github.com/JH111334/CS406). Không sao chép file cá nhân giữa hai repo.

Giai đoạn này chỉ cập nhật tài liệu và dữ liệu được phép chia sẻ. Các phần code, tests và scripts ở workspace riêng không được đưa vào repo chung. Khóa nguồn dữ liệu và cách đánh giá trước khi nhóm bắt đầu baseline.

## Quy tắc agent và xuất bản hiện hành

Nguồn hướng dẫn chung của repo; đọc [đề tài](TOPIC.md), [quyết định](DECISIONS.md), [data card](../data/DATA-CARD.md) và [tiến độ](PROGRESS.md) theo nhiệm vụ.

- CS406 chỉ truy xuất ảnh; DS201 thêm VQA, gold/evaluator riêng. Basic RAG baseline trước mKG-RAG development; thiết kế đề xuất chưa là implementation hoặc metric thực nghiệm.
- Chỉ docs/metadata/dữ liệu được phép; không source, tests, scripts, CI, package, deploy config, folder code rỗng hay dịch vụ. Không đưa personal vault, Documenting, history máy, API hoặc keys vào đây.
- Viết tiếng Việt có dấu, gọn, có nguồn; giữ lịch sử và status chưa chạy/HOLD/UNKNOWN. Mirror dữ liệu cần quyền, revision/checksum và LFS; không sửa data hoặc license để làm sạch root.
- README là landing duy nhất; pipeline DS201 và thành viên ở Documents, CONTRIBUTING ở .github; LICENSE, notices và .gitattributes giữ contract. Native context dùng global host JIT pointer đến file này, không root AGENTS.
- Đúng ba thành viên; review và chia việc qua issue/PR, không tự gửi thông báo hay push khi chưa có chỉ thị rõ ràng. Quyết định chung áp dụng cả hai repo; không tự chạy model/compute đang HOLD.

Phân tách repo ngày 15/10/2026: chỉ giữ PDF DS201 tại Documents/Pipelines, không copy pipeline CS406. Liên kết sang repo đồng hành khi cần đối chiếu; giữ nguyên PDF gốc và hợp đồng dữ liệu. Chỉ thị người dùng cho đợt overhaul này cho phép commit và push riêng từng origin/main.
