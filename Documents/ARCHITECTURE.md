# Tiền xử lý - Modeling - Metrics

Theo [TOPIC](TOPIC.md), dùng chung retrieval; DS201 thêm VQA. [CS406 PDF](../CS406-PIPELINE.pdf) · [DS201 PDF](../DS201-PIPELINE.pdf) ở root.

| Giai đoạn | Input | Xử lý | Output |
|---|---|---|---|
| Tiền xử lý chung | Images, annotations, Cultural KB, manifest pin | Review links/quyền; group duplicates/source/entity; qrels; split trước fitting | Gallery IDs, context có nguồn, queries/qrels/group split |
| Tiền xử lý DS201 | Question-image-answer candidates | Review aliases/QA paraphrase; không index answer val/test | QA split và VQA gold/normalization riêng |
| Basic RAG | Query; DS201 thêm ảnh câu hỏi | Index/retrieve context gắn image ID, retrieval CPU trước | Ranked images/evidence; CS406 dừng tại đây |
| VQA DS201 | Question + ảnh câu hỏi + evidence | Model cố định sau license/revision/resource gate | Answer/support hoặc từ chối |
| mKG-RAG | Cùng gallery/query và train | Graph theo document, alignment; document recall → graph search/expansion | Ranked images/evidence; DS201 đưa vào cùng VQA model |
| Metrics | Predictions + held-out qrels/gold/config | Retrieval chung, VQA DS201 riêng; paired cases/resources | Metric table, errors, CI và resource report |

Giữ gallery/split/encoder/K/evidence budget; DS201 giữ model/prompt/decode. Kd=10/Kg=10/l=1 PAPER_REPORTED, chưa FINAL_USED. QM/SGG/model/resource HOLD; không cam kết VLM vừa 4 GB. Chưa có code.
