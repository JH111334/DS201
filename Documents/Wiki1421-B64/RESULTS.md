# CulturalPangea G1 trên DEV_B64

Năm nhánh dùng cùng 64 câu thuộc 64 nhóm ảnh, adapter CulturalPangea G1, prompt P1 và cách sinh greedy FP16. Closed dùng K=0. Bốn nhánh RAG dùng K=1. Scorer dùng đáp án A2 sau khi sinh. [Lượt Kaggle](https://www.kaggle.com/code/qh0205/ds201-culturalpangea-b64/1) · [Biên nhận](Evidence/vqa/native-verified-receipt.json).

| Nhánh | Token F1 | EM | Số câu EM đúng | Token evidence trung bình |
|---|---:|---:|---:|---:|
| Closed | 47,59% | 12,50% | 8/64 | 0,00 |
| Flat | 45,69% | 10,94% | 7/64 | 191,03 |
| Flat + Entity | 41,20% | 10,94% | 7/64 | 186,19 |
| Graph gốc | 38,47% | 7,81% | 5/64 | 180,75 |
| Graph có guard | 44,08% | 12,50% | 8/64 | 198,38 |

Graph có guard tăng 5,62 điểm phần trăm F1 so với Graph gốc. KTC 95% chạy từ −1,20 đến +12,57 điểm. Guard cứu bốn ca EM và làm mất một ca đúng. So với Flat + Entity, guard tăng 2,89 điểm F1 với KTC 95% từ +0,44 đến +6,23. Khoảng tin cậy dùng 10.000 mẫu bootstrap theo cặp trên nhóm ảnh. [Điểm và đối chứng](Evidence/vqa/scores.json).

Guard chọn đoạn Graph ở 7/64 câu. Closed đạt F1 cao nhất trên mẫu này. Guard vẫn là tùy chọn vì kết quả so với Graph gốc thay đổi giữa [A96](../Wiki1421-A96/RESULTS.md) và B64. DEV_B64 là mẫu Dev. Continuation LoRA chưa chạy trong đợt này.
