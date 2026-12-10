# Entity và Graph trên Dev A96

Phép đo so sánh bốn cách cung cấp bằng chứng cho cùng CulturalPangea G1, prompt P1 và scorer A2. Mẫu gồm 96 câu validation thuộc 96 nhóm ảnh. Các nhánh có evidence giữ cùng shortlist H1, tối đa 20 đoạn thuộc 10 bài. Lượt chẩn đoán riêng với P0 cho Token F1 53,77%, 41,94%, 40,38% và 40,57% ở K=0/1/2/4. K=1 đứng đầu trong các mức có evidence. [Bảng chọn K](Evidence/context-budget-scores.json).

| Nhánh | Token F1 | EM | Token evidence trung bình |
|---|---:|---:|---:|
| Closed | 54,25% | 14,58% | 0,0 |
| Flat | 41,71% | 6,25% | 161,8 |
| Flat + Entity | 39,45% | 3,13% | 182,3 |
| Graph + Entity | 40,86% | 6,25% | 209,1 |

| So sánh | Chênh lệch Token F1, điểm phần trăm | KTC 95%, điểm phần trăm | Câu đổi evidence |
|---|---:|---:|---:|
| Flat so với Closed | −12,54 | −18,44 đến −7,00 | 96 |
| Flat + Entity so với Flat | −2,26 | −7,59 đến +3,01 | 64 |
| Graph + Entity so với Flat | −0,85 | −5,42 đến +3,59 | 92 |
| Graph + Entity so với Flat + Entity | +1,41 | −3,94 đến +6,83 | 95 |

KTC lấy từ 10.000 lần bootstrap theo nhóm ảnh, seed 42. So với Flat, Graph có 27 câu tăng F1, 40 câu hòa và 29 câu giảm. Theo EM, Graph giúp 2 câu chuyển sang đúng và làm 2 câu chuyển sang sai. [Bảng điểm A2](Evidence/vqa-scores.json) · [Đối soát theo cặp](Evidence/paired-content-readback.json).

## Vì sao điểm giảm

Adapter G1 học trả lời từ ảnh và câu hỏi. Collator gốc chuyển đáp án vào mục tiêu huấn luyện và dùng mặc định evidence rỗng. Khi thêm evidence, G1 có thể chuyển sang dựa vào đoạn cùng chủ đề nhưng thiếu chi tiết để phân biệt vật thể, địa danh hoặc sự kiện trong ảnh. A96 xác nhận điểm giảm khi chèn đoạn vào G1. Phép đo chưa định lượng riêng tác động của việc thiếu RAG-aware training, độ đủ của đoạn hay độ dài context. [Collator G1](../../SourceCode/wiki1421_a96/src/ds201_temporal_learning/ServiceAdapters/vcvqa_native/pangea.py) · [Sufficient Context](https://openreview.net/forum?id=Jjr2Odj8DJ).

Entity và Graph đã qua kiểm tra ID, provenance, shortlist tài liệu, đường dẫn quote và đầu vào thực sự tới bộ sinh. Graph có evidence qua cạnh ở 95 câu. Câu còn lại quay về Flat + Entity khi thiếu cạnh một hop hợp lệ. Cạnh hợp lệ cho biết đoạn có nguồn và khớp thực thể hoặc quan hệ đã chọn. Giá trị hỗ trợ đáp án vẫn cần rà theo câu. Với cùng K=1, đoạn Graph trung bình dài hơn đoạn Flat 47,4 token, nên chênh lệch đo được phản ánh cả nội dung và độ dài đoạn. [Biên nhận replay](Evidence/replay-receipt.json).

Graph lấy đoạn ngoài top-20 unit H1 ở 74 câu và giữ nguyên shortlist bài. Với câu nhận diện món ăn, Closed và Flat trả lời đúng “Cháo lòng”. Entity lấy bài Xúp vi cá mập và trả lời theo bài đó. Graph giữ bài Lòng lợn nhưng chọn đoạn về dồi, rồi trả lời “Dồi”. Ca này cho thấy scope đúng tới cấp bài vẫn có thể đưa một đoạn gây nhiễu. Trên 46 câu nhận diện theo heuristic, Closed đạt 63,00% Token F1 và Graph đạt 40,20%. Đây là lát cắt chẩn đoán. [Biên nhận tái lập](Evidence/handoff-validation.json) · [Nguồn đoạn về dồi](https://vi.wikipedia.org/w/index.php?oldid=74481068) · [Điểm theo lát cắt](Evidence/vqa-scores.json).

## Quyết định cho vòng kế tiếp

Giữ Closed làm mốc. Khóa encoder, corpus, index, shortlist và scorer. Trước khi mở LoRA tiếp nối, duyệt các ca có evidence đủ hỗ trợ và các ca nhiễu rõ ràng. Đo G1 với evidence xác minh để phân biệt thiếu nguồn với dùng sai nguồn. Cổng hiệu chỉnh đã chọn Closed trên cả 96 câu của mẫu A96, nên cần kiểm cổng ở B64 trước khi dùng ngoài mẫu này. [Kế hoạch chuẩn bị LoRA](RAG-AWARE-PREPARATION.md) · [Huấn luyện với context liên quan và nhiễu](https://openreview.net/forum?id=ZS4m74kZpH).

A96 được dùng để chọn K và khảo sát các nhánh. Nhóm trình bày số liệu này như chẩn đoán validation, với bảng Full Test lịch sử ở mục riêng. [Biên nhận native](Evidence/native-readback.json).
