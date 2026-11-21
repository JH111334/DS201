# Trạng thái kiểm chứng DS201 · 21/11/2026 · R2

Áp dụng cho truy xuất bằng chứng văn hóa Việt Nam và pilot VQA A2. Tiền đề gồm [báo cáo xác minh R1](VERIFICATION-20261121.md), [hợp đồng canonical ingest](Foundation/README.md) và [data card](../data/DATA-CARD.md). Vòng R2 dùng 04/05 và Checklist 03/04 để kiểm tuyến thực thi CPU, nguồn đầu vào, phản chứng và dấu vết bàn giao.

Biên nhận R2 ghi hash theo [snapshot d058375](https://github.com/JH111334/DS201/tree/d058375c678880fa7e8c49cc888ae855a6457060).

## Mismatch đã kiểm

| Cơ chế | Sửa và bằng chứng |
|---|---|
| Bundle truyền qua đường dẫn có thể khác canonical đang audit | Verifier khóa SHA-256 canonical, rồi chuyển SHA-256 manifest cho loader. CLI nhận bundle mẫu thay bundle 40 bài thoát 1 với BUNDLE_CANONICAL_INPUT_MISMATCH, không tạo receipt. |
| Full-corpus loader báo có visual object trong khi layout tạm thiếu blob | Đưa chính blob đã kiểm vào layout corpus tạm. Sau đọc lại, đủ 475/475 đường dẫn ảnh tồn tại trong layout, 496 visual object và 1.133 mKG unit. |
| Một vòng chuyển chế độ và chỉ đếm số dương | Hai vòng baseline → full_dev → baseline giữ ranking, câu trả lời và confidence của baseline. Graph và visual cùng có delta [3, 3]. Quét toàn bộ 5.629 text unit theo NFC/span và thống kê token theo khoảng trắng. |

## Bằng chứng và replay

- **Fixture CPU.** [Mẫu canonical tổng hợp](Verification-R2/canonical-sample.json), [trace CLI và output mẫu](Verification-R2/fixture-trace.json). Script tạo MPO, EXIF, RGB và bộ chấm A2 một câu, chạy ingest/verify-only/scorer thật. Các phản chứng gồm sai canonical SHA, metadata-only, sai manifest SHA và query ID trùng.
- **Dữ liệu thật.** [Receipt có SHA đầu vào, nguồn và output](Verification-R2/replay-receipt.json), [log đã lọc](Verification-R2/replay-log.txt). Unit test 18/18, Illumination 15/15, đường dẫn 19/19. Đối chiếu lại 5.032 ảnh bổ sung và 7.694 liên kết, kiểm artifact A2 và chấm lại từ split đã ghim. Kết quả pilot vẫn như R1.

Từ root repo, chạy fixture vào thư mục mới. Để kiểm liên repo, dùng bundle và SHA manifest vừa sinh theo [trạng thái CS406](https://github.com/JH111334/CS406/blob/3ea370fccb1270c0784f4ad5712c1701b6869dcb/Documents/VERIFICATION-STATUS-20261121-R2.md).

~~~powershell
$env:PYTHONPATH = "SourceCode"
py -3.12 -m unittest discover -s tests -v
py -3.12 scripts/verify_contract_sample.py --out $sample
~~~

Với dữ liệu thật, các biến trỏ vào thư mục đã giải nén và tệp đầu ra mới. Dùng đúng package 40 bài, gốc ảnh pilot, gốc ảnh bổ sung, bundle byte_verified và split gốc có checksum. Biến split root chứa upstream-train_data.json, upstream-val_data.json và upstream-test_data.json.

~~~powershell
py -3.12 scripts/check_illumination_audit.py --package-dir $package --asset-root $pilotAssets --out $illuminationReceipt
py -3.12 scripts/verify_system_paths_integrity.py --package-dir $package --asset-root $pilotAssets --bundle-dir $bundle --out-report $pathsReceipt
py -3.12 scripts/verify_image_handoff.py --package $package --pilot-root $pilotAssets --index-dir $index --asset-root $remainingAssets --out $imageReceipt
py -3.12 scripts/pilot_bm25.py --bundle $bundle --queries "$team/inference/queries.jsonl" --out $candidateReplay
py -3.12 scripts/verify_pilot_handoff.py --team $team --results $gpuResults --replay $candidateReplay --out $pilotReceipt
py -3.12 scripts/verify_pilot_gold.py --inference "$team/inference" --results $gpuResults --split-dir $sourceSplits --verified-files data/VERIFIED-FILES.json.gz --out $goldReceipt
~~~

## Phạm vi nghiệm thu

| Audit Coverage Matrix | Trạng thái |
|---|---|
| EXERCISED_PASS | Launcher CPU → bundle/scorer → output, positive và negative controls, hash/ID, hai vòng chuyển chế độ, delta consumer → receipt và đọc lại blob từ full-corpus layout. |
| STATIC_READ_ONLY | DDL và biên nhận PostgreSQL của nhóm cho bundle R1 khác manifest; cấu hình CUDA và artifact predictions của pilot đã nhận. |
| UNSCANNED_OR_SKIPPED_BRANCHES | Nạp PostgreSQL đúng manifest R2, canonical ingest 1.381 bài còn lại, kiểm ảnh gần trùng, tokenizer đích, huấn luyện với nhóm tích lũy gradient cuối, SigLIP/SigLIP2 resume, GPU generation replay, native hook. Drive publish, chi phí cloud và deploy ngoài scope R2. |

**P0** Cần canonical section/block đúng revision và rà quyền trước khi mở rộng gallery. **P1** Cần SQL receipt đúng manifest, qrels và B1 vectors/row IDs/ranking/pretrained pixels kèm resume. Trạng thái R2 là PASS_PATCH_SCOPED cho tuyến CPU đã chạy. Phạm vi triển khai, dữ liệu đầy đủ và đánh giá model vẫn ở gate tương ứng.
