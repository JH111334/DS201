# Tái lập Wiki1421 B64

B64 là lần đối chứng Dev gần nhất của DS201. H1 và cache Jina chạy native trên 64 câu, hai nhánh Graph dùng replay CPU chung đầu vào, rồi CulturalPangea G1 sinh đủ 320 đáp án trên RTX PRO 6000. [Kết quả](Evidence/vqa/scores.json) · [Runbook A96 lưu đối chiếu](../Wiki1421-A96/RUNBOOK.md).

## Mã và tài sản đầu vào

| Thành phần | Bản dùng để tái lập |
|---|---|
| H1 và cache | [Job H1 B64](https://www.kaggle.com/code/qh0205/ds201-h1-and-cache-b64-rtx6000/1) và [launcher](../../../SourceCode/wiki1421_b64/kaggle/h1-cache/). Kiểm SHA corpus, D2, row map, filter và snapshot Jina trước khi lấy ranking và cache ảnh/chữ. [Biên nhận H1](Evidence/retrieval/h1-receipt.json) · [Cache](Evidence/retrieval/jina-components-receipt.json). |
| Graph và mapping | [Bundle G_I v3.1.0](https://drive.google.com/file/d/1ajVlFMacEt1QIJWyiaUebKp6EJFcuUc9/view). Cấu hình, mapping v2 và biên nhận phải khớp danh tính trong [replay B64](Evidence/retrieval/native-verification.json). |
| Đoạn evidence | `run_wiki1421_stage2.py retrieve` với cùng H1, cohort, cache và tokenizer, `--k 1`. Graph gốc dùng cấu hình mặc định. Guard dùng thêm `--guard-config` và `--gv-receipt` trỏ đến receipt parity của bộ G_v đã tiêu thụ. [Graph gốc](Evidence/retrieval/legacy-replay-receipt.json) · [Guard](Evidence/retrieval/guarded-replay-receipt.json) · [Receipt parity G_v](Evidence/gv/curated-cpu-parity-receipt.json). |
| Sinh và chấm | [Job B64 VQA](https://www.kaggle.com/code/qh0205/ds201-culturalpangea-b64/1) và [launcher](../../../SourceCode/wiki1421_b64/kaggle/vqa/) dùng năm arm B0–B4, prompt P1, adapter G1 chung. Chấm EM và Token F1 với gold A2. [Manifest lượt chạy](Evidence/vqa/input-manifest.json) · [Receipt](Evidence/vqa/native-verified-receipt.json). |

Từ repo root, ghép mã vào một thư mục mới. `--out` cần trỏ tới một thư mục chưa tồn tại bên trong thư mục cha có sẵn.

```powershell
$out = Join-Path ([IO.Path]::GetTempPath()) ('ds201-wiki1421-b64-' + [guid]::NewGuid())
py -3.12 -B SourceCode/wiki1421_b64/assemble.py --out $out
Push-Location $out
$env:PYTHONPATH = 'src'
py -3.12 -B scripts/run_wiki1421_stage2.py retrieve --help
py -3.12 -B scripts/run_pangea_rag_experiments.py plan --help
py -3.12 -B scripts/run_pangea_rag_inference.py infer-arm --help
py -3.12 -B -m unittest discover -s tests
Pop-Location
```

Cloud launchers ghi nguồn và SHA của lượt native. Máy tái lập cần quyền đọc các mount tương ứng. `Evidence/` lưu điểm và receipt. Corpus, index, ảnh, weights và predictions ở các nguồn runtime đã ghim. [Danh mục SHA-256](Evidence/SHA256SUMS.json).

Replay CPU từ mã bàn giao khớp byte các packet evidence của hai nhánh Graph trên 64 câu. Trace có chênh thời gian và sai số cosine rất nhỏ ở seed. Tập seed, đoạn được chọn và provenance đều khớp. [Biên nhận kiểm bản bàn giao](Evidence/publication-cpu-replay.json).

## Dựng G_v với hai revision cố định

Grounding DINO `12bdfa3120f3` tạo ROI. Qwen2.5-VL-7B `cc594898137f` trích cạnh thị giác. Manifest lưu revision đầy đủ và checksum tệp. Bộ dựng kiểm snapshot khi nạp, khóa checkpoint theo revision và kiểm SHA của ROI từ Step 1 trước khi Step 2 dùng. Lượt dựng cũ ghi `hf_main` và được đối chiếu riêng bằng replay CPU. [Gói và biên nhận trên Drive VCVQA](https://drive.google.com/drive/folders/1vyQJrJFB78NgfyaXnBmXuJDN_9gupEq_) · [Manifest revision](../../../SourceCode/wiki1421_b64/gv/scripts/gv_visual_graph/wiki1421-gv-revisions.json) · [Đối soát SHA Drive](Evidence/gv/drive-readback.json).

Khoá revision producer áp dụng cho lần dựng G_v sau. Stage 2 và B64 giữ nguyên corpus, index, graph, embedding và policy mặc định. Graph có guard vẫn là tùy chọn. Continuation LoRA chờ release riêng.
