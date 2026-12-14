# Mã nguồn Wiki1421 B64

`assemble.py` kiểm SHA-256 rồi ghép mã nền từ [snapshot A96](../wiki1421_a96/) và `overlay/` vào thư mục mới. Bản ghép dành cho kiểm CLI và tái lập B64 từ đầu vào đã mount. [Runbook](../../experiment/receipts/Wiki1421-B64/RUNBOOK.md) · [Manifest mã](source-manifest.json).

`overlay/` chứa phần retrieval và VQA theo receipt B64. `kaggle/` lưu launcher và metadata của hai job native qua Generalist Gaming Agent. Hai launcher tham chiếu dataset/kernel đã ghim của lượt gốc, với quyền đọc do chủ nguồn quản lý.

[Mã dựng G_v](gv/README_GV_V23.md) tương ứng với gói ZIP trên Drive. Bản Git chuẩn hóa dòng trống cuối tệp contract và đã đối chiếu cây cú pháp. [Gói ZIP phát hành](https://drive.google.com/file/d/1W3WyiNuby75FsQ4Q1pQY7dReG5pK30ix/view?usp=drivesdk). [Manifest revision](gv/scripts/gv_visual_graph/wiki1421-gv-revisions.json) · [Biên nhận](../../experiment/receipts/Wiki1421-B64/Evidence/gv/revision-verification.json).
