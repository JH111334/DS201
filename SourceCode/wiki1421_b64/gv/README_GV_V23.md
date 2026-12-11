# Dựng G_v v2.3 với revision cố định

Giải nén gói vào thư mục riêng và chạy từ thư mục đó. `SourceCode/` chứa contract cần cho script gộp của gói này.

Step 1 dùng `IDEA-Research/grounding-dino-base@12bdfa3120f3e7ec7b434d90674b3396eccf88eb`. Step 2 dùng `Qwen/Qwen2.5-VL-7B-Instruct@cc594898137f460bfe9f0759e9844b3ce807cfb5`. Hai bước kiểm SHA-256 của safetensors và Git blob ID của cấu hình, processor, tokenizer trước khi nạp từ snapshot. Step 2 kiểm thêm SHA-256 của ROI đầu vào từ receipt Step 1. Mỗi bước phân tách checkpoint theo revision lock và cấu hình. Step 2 tiếp tục dùng revision SigLIP đã ghim trong v2.3.

## Chạy lại hậu kiểm từ kết quả đã có

Chuẩn bị bốn ZIP gv_result_part_1_of_4.zip đến gv_result_part_4_of_4.zip trong cùng thư mục. Cần đúng bộ metadata full_crawl_clean của lượt extract, gồm image_assets.jsonl, document_images.jsonl và documents.jsonl. Các ZIP, metadata và ảnh được lưu riêng với mã nguồn. Cài NumPy trong môi trường Python rồi chạy từ gốc repo (thay đường dẫn results-dir bằng thư mục chứa ZIP). Chọn output-dir mới để giữ kết quả cũ.

```sh
python -m pip install numpy
python scripts/gv_visual_graph/merge_gv_parts.py --legacy-hf-main --results-dir "/path/to/MKGRAG_TEAM_BATCHES" --clean-dir "data/processed/full_crawl_clean" --output-dir "data/processed/full_crawl_gv_scene_graph_v23_curated_rebuild" --expected-parts 4 --curate-for-vqa
```

merge_gv_parts.py chứa luật hậu kiểm, relabel/reject, đồng bộ ID và vector, kiểm tra contract và xuất VREL_CURATION_AUDIT.jsonl. Đối chiếu MERGED_VISUAL_SGG_RECEIPT.json với mốc 4.369 asset, 12.357 ROI, 482 quan hệ cấp asset, 581 quan hệ cấp occurrence và 5.049 occurrence. Hai ma trận SigLIP có kích thước (12357, 768) và (482, 768).

## Chạy lại từ ảnh

1. Dùng bốn ZIP ảnh hiện có trong `MKGRAG_TEAM_BATCHES`. Xuất hai notebook, hai script extract, `gv_hf_revision.py` và manifest vào thư mục con `gv_v23_pinned` bằng lệnh dưới. Thêm shortcut vào My Drive hoặc chỉnh `DRIVE_DIR` trong cả hai notebook để trỏ đến thư mục cha.
2. Chọn cùng `TARGET_BATCH` và `RUN_TAG` trong NB1 và NB2. NB1 tạo ROI. NB2 trích quan hệ và tạo embedding SigLIP từ đầu ra NB1. Bản bàn giao chạy Qwen BF16. Để đối chiếu cấu hình đó, chọn GPU có BF16 và `QUANTIZE_MODE=none`.
3. NB2 xuất `gv_result_part_*_of_4_v23_pinned.zip` với tag mặc định. Merge chọn các ZIP đã khóa theo mặc định. Với tag tùy biến, truyền `--zip-glob` khớp đúng một lượt chạy. Đặt `--output-dir` vào thư mục mới.

```sh
python scripts/gv_visual_graph/split_images_into_parts_for_team.py --out-dir "/path/to/MKGRAG_TEAM_BATCHES" --num-parts 4 --refresh-code-only
python scripts/gv_visual_graph/merge_gv_parts.py --results-dir "/path/to/MKGRAG_TEAM_BATCHES" --clean-dir "data/processed/full_crawl_clean" --output-dir "data/processed/full_crawl_gv_scene_graph_v23_pinned" --expected-parts 4 --curate-for-vqa
```
