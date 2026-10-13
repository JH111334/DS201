# Tiến độ chung

Nguồn scope: [TOPIC](TOPIC.md); kế hoạch: [EXPERIMENTS](EXPERIMENTS.md). Ngày thiết lập 13/10/2026.

| Milestone | Trạng thái | Next gate |
|---|---|---|
| Chốt một topic/pipeline cho hai môn | DONE — quyết định nhóm | Giữ parity khi đổi contract |
| Source pin và license | DONE — source audit | QM/checkpoint và môi trường dependencies |
| Scaffold CPU/CI | PASS — 8 unit tests, validator và fixture replay CPU | Unit tests + validator + fixture replay trước publish |
| GitHub private/MIT | VERIFIED | Lưu privacy/license khi thay policy |
| khanghl/choeee766 — write cả hai repo | INVITED — PENDING_ACCEPTANCE | Partner tự chấp nhận lời mời |
| GitHub Actions CPU | PASS — [run](https://github.com/JH111334/DS201/actions/runs/38429571705) | Core/evaluator đổi cần replay mới |
| Git tree sạch | PASS — 51 files; export/clone sạch qua 8 tests + validator + fixture | Giữ core source được Git theo dõi |
| Data/split/evaluator | HOLD | Dossier và reviewer |
| SGG/QM/generation | NOT_IMPLEMENTED | Data/model/resource gates |
| Training/benchmark | NOT_RUN | Frozen evaluation contract |

Mỗi PR cập nhật dòng liên quan bằng lệnh/exit code + artifact URI/hash và next gate; không copy raw logs/diary. Artifact fixture ở ngoài Git; CI remote chỉ PASS sau khi workflow thực sự chạy. Kết quả paper không phải metric nhóm.


Receipt CI ở source commit `db2a0b2957ae00032247566954debe7df402eafe`; chỉ chứng minh package/tests/fixture CPU. Trước publish phải kiểm từ checkout Git sạch và đối chiếu tracked paths với core manifest.
