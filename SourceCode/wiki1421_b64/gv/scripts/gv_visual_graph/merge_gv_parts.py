# -*- coding: utf-8 -*-
r"""
Gộp kết quả Đồ thị Thị giác G_v từ tất cả các thành viên (`gv_result_part_[1-4]_of_4.zip`)
về bộ dữ liệu chuẩn trên máy Local CPU (đã nâng cấp 100% theo `Feedback v3` Mục 1–5):

  1. Công bố nguyên tử qua thư mục tạm (`staging_dir`): ghi xong toàn bộ `.jsonl`, `.npy` và
     `MERGED_VISUAL_SGG_RECEIPT.json`, kiểm định 100% mới hoán đổi sang `--output-dir` (không bao giờ
     để bảng mới nằm cạnh vector/receipt cũ nếu dừng giữa chừng).
  2. Kiểm tra tường minh bằng `require(...)` (không phụ thuộc `assert` có thể bị tắt khi chạy `python -O`):
     - Kiểm tra CRC từng ZIP, mã băm SHA-256 từng ZIP, tính đồng nhất cấu hình (`pipeline_version`,
       `script_sha256`, `config_fingerprint`, `siglip_model_rev`) và `np.array_equal` của `siglip_zero_placeholder.npy`
       giữa tất cả các Part.
     - Kiểm tra hai chiều tập `asset_id` (không thiếu, không thừa, không trùng) và đối chiếu `sha256`, `blob_uri`,
       `width`, `height` với `full_crawl_clean/image_assets.jsonl`.
     - Kiểm tra `row_index == 0..N-1` liên tục đúng thứ tự vật lý trong `*_row_map.jsonl`, ID duy nhất, tập ID khớp
       hai chiều với đồ thị cảnh, và khớp tọa độ `bbox_norm` / `union_bbox_norm`, `local_id`, `asset_id`.
     - Kiểm tra hai chiều `local_id <-> asset_object_id` ở cả hai đầu mút quan hệ, `union_bbox_norm` bằng đúng
       hình chữ nhật bao nhỏ nhất `[min_x1, min_y1, max_x2, max_y2]`, và tọa độ pixel nằm trong `[0..W, 0..H]`.
  3. Hỗ trợ tùy chọn `--curate-for-vqa`: xuất bản tinh lọc ngữ nghĩa độc lập (chuẩn hóa `đeo trang phục -> mặc`,
     `đeo nón lá -> đội`, loại bỏ `cầm thuyền/xe`, loại bỏ cạnh hành động rời rạc không tiếp xúc và khử fan-in
     nhiều người trỏ chung 1 hộp trang phục/nhạc cụ cá nhân) với **đồng bộ 100% ID, bảng SQL, bảng occurrence,
     row_map và ma trận vector `.npy`**, kèm nhật ký `VREL_CURATION_AUDIT.jsonl`.

Lệnh chạy mốc kỹ thuật nguyên gốc (Mục 5 Feedback v3):
  py "D:\DS201\DAn\DS201\scripts\merge_gv_parts.py" `
    --results-dir "D:\DS201\DAn\MKGRAG_TEAM_BATCHES" `
    --clean-dir "D:\DS201\DAn\DS201\data\processed\full_crawl_clean" `
    --zip-glob "gv_result_part_[1-4]_of_4.zip" `
    --output-dir "D:\DS201\DAn\DS201\data\processed\full_crawl_gv_scene_graph_v23"
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import time
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DS201_ROOT = SCRIPT_DIR.parents[1]
if str(DS201_ROOT) not in sys.path:
    sys.path.insert(0, str(DS201_ROOT))

from SourceCode.contracts import VisualObject, VisualRelation
from gv_hf_revision import DINO, QWEN, LOCK_SHA256


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"[MERGE INTEGRITY FAILURE] {message}")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", (text or "").strip())


def stable_id(prefix: str, *parts: str, length: int = 24) -> str:
    raw = "|".join(nfc(str(p)) for p in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl_file(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_jsonl_from_zip(zf: zipfile.ZipFile, member_name: str) -> list[dict[str, Any]]:
    raw = zf.read(member_name).decode("utf-8")
    return [json.loads(ln) for ln in raw.splitlines() if ln.strip()]


def load_npy_from_zip(zf: zipfile.ZipFile, member_name: str) -> np.ndarray:
    buf = io.BytesIO(zf.read(member_name))
    return np.load(buf)


def write_jsonl_sync(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_json_sync(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())


def save_npy_sync(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())


def box_metrics(box_a: list[float], box_b: list[float]) -> tuple[float, float, float]:
    """Trả về (iou, containment_of_b_in_a, min_edge_gap_norm)."""
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(1e-9, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1e-9, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    iou = inter / (area_a + area_b - inter) if inter > 0.0 else 0.0
    contain_b = inter / area_b
    gap_x = max(0.0, max(box_a[0], box_b[0]) - min(box_a[2], box_b[2]))
    gap_y = max(0.0, max(box_a[1], box_b[1]) - min(box_a[3], box_b[3]))
    edge_gap = (gap_x**2 + gap_y**2) ** 0.5
    return iou, contain_b, edge_gap


def curate_scene_graph_relations_for_vqa(
    sg: dict[str, Any],
    vrel_vec_by_id: dict[str, tuple[dict[str, Any], np.ndarray]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Tinh lọc ngữ nghĩa & hình học cho VQA/Matching (Feedback v3 Mục 3),
    đồng bộ 100% `asset_vrel_id`, `row_map` và vector `SigLIP`.
    """
    return _Curation().apply(sg, vrel_vec_by_id)


class _Curation:
    """Giữ thứ tự cạnh và liên kết mỗi cạnh được chọn với vector gốc."""


    def apply(self, sg: dict[str, Any], vrel_vec_by_id: dict[str, tuple[dict[str, Any], np.ndarray]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        self.vrel_vec_by_id = vrel_vec_by_id
        self.aid = sg["asset_id"]
        self.objs_by_lid = {o["local_id"]: o for o in sg["objects"]}
        self.audit_rows: list[dict[str, Any]] = []

        self.INVALID_CAM_TARGETS = {
            "thuyền gỗ", "thuyền rồng", "xe kéo truyền thống", "kiệu rước",
            "bàn thờ", "tượng thờ", "trang phục truyền thống", "cầu truyền thống",
            "mái đao cong", "mái đình chùa", "tháp chùa", "cổng tam quan", "cột gỗ kiến trúc",
        }
        self.DIRECT_CONTACT_PREDS = {"mặc", "đội", "đeo", "cầm", "chơi_nhạc_cụ", "gõ", "chế_tác"}
        self.PERSONAL_SINGLE_OWNER_TARGETS = {
            "trang phục truyền thống", "nón lá", "khăn vấn đầu",
            "trang sức cổ truyền", "nhạc cụ dây dân tộc", "sáo kèn dân tộc", "nhạc cụ tre nứa dân tộc",
        }

        self.stage1: list[tuple[dict[str, Any], str, float, float, float]] = []

        for vr in sg["relations"]:
            self._candidate(vr)
        self._owners()
        self._deduplicate()
        return self.curated_rels, self.audit_rows

    def _candidate(self, vr: dict[str, Any]) -> None:
        old_id = vr["asset_vrel_id"]
        s_lid, d_lid = vr["src_local_id"], vr["dst_local_id"]
        so, do = self.objs_by_lid[s_lid], self.objs_by_lid[d_lid]
        slbl, dlbl = so["label"], do["label"]
        old_pred = vr["predicate"]
        iou, contain_d, edge_gap = box_metrics(so["bbox_norm"], do["bbox_norm"])

        reject_reason: str | None = None
        new_pred = old_pred

        # 1. Loại bỏ các cặp trái nghĩa vật lý đã chỉ ra ở Feedback v3 Mục 3
        reject_reason = self._rejection(old_pred, slbl, dlbl, edge_gap)

        # 2. Kiểm tra tiếp xúc hình học với các hành động cầm/mặc/chơi nhạc cụ
        if reject_reason is None and old_pred in self.DIRECT_CONTACT_PREDS:
            if iou == 0.0 and edge_gap > 0.035:
                reject_reason = f"VQA_DISJOINT_NO_CONTACT:gap={edge_gap:.3f}"

        # 3. Chuẩn hóa từ vựng tiếng Việt cho `đeo` + kiểm tra vị trí hộp
        if reject_reason is None and old_pred == "đeo":
            new_pred, reject_reason = self._wear(so, do, contain_d, iou)
        if reject_reason is not None:
            self.audit_rows.append(
                {
                    "asset_id": self.aid,
                    "old_asset_vrel_id": old_id,
                    "new_asset_vrel_id": None,
                    "decision": "reject",
                    "reason": reject_reason,
                    "src_local_id": s_lid,
                    "src_label": slbl,
                    "old_predicate": old_pred,
                    "new_predicate": None,
                    "dst_local_id": d_lid,
                    "dst_label": dlbl,
                    "iou": round(iou, 4),
                    "edge_gap": round(edge_gap, 4),
                }
            )
            return

        self.stage1.append((vr, new_pred, iou, contain_d, edge_gap))

    def _rejection(self, old_pred: str, slbl: str, dlbl: str, edge_gap: float) -> str | None:
        if old_pred == "cầm" and dlbl in self.INVALID_CAM_TARGETS:
            return f"VQA_INVALID_HOLD_TARGET:{dlbl}"
        if old_pred == "đặt_trên" and dlbl == "người":
            return "VQA_INVALID_PLACED_ON_HUMAN"
        if old_pred == "đứng_trên" and dlbl in {"người", "trang phục truyền thống"}:
            return f"VQA_INVALID_STANDING_ON:{dlbl}"
        if old_pred == "che_phủ" and (slbl == "người" or (slbl == "thuyền gỗ" and "nhạc cụ" in dlbl)):
            return f"VQA_INVALID_COVER_PAIR:{slbl}->{dlbl}"
        if old_pred == "đeo" and dlbl == "ô lọng truyền thống":
            return "VQA_AMBIGUOUS_UMBRELLA_WEAR"
        if slbl == "trang phục truyền thống" and old_pred in {"đặt_trên", "trang_trí_trên"} and dlbl != "trang phục truyền thống":
            return f"VQA_IMPLAUSIBLE_COSTUME_SURFACE:{old_pred}->{dlbl}"
        if old_pred == "đặt_trên" and slbl == dlbl and edge_gap > 0.02:
            return f"VQA_DISJOINT_SAME_CLASS_PLACED_ON:{slbl}"

        return None

    def _wear(self, so: dict[str, Any], do: dict[str, Any], contain_d: float, iou: float) -> tuple[str, str | None]:
        new_pred = "đeo"
        reject_reason = None
        dlbl = do["label"]
        if dlbl == "trang phục truyền thống":
            if contain_d < 0.20 and iou < 0.08:
                reject_reason = f"VQA_LOW_COSTUME_OVERLAP:iou={iou:.3f}"
            else:
                new_pred = "mặc"
        elif dlbl == "nón lá":
            sy1, sy2 = so["bbox_norm"][1], so["bbox_norm"][3]
            d_cy = 0.5 * (do["bbox_norm"][1] + do["bbox_norm"][3])
            if (sy2 - sy1) > 0.10 and d_cy > sy1 + 0.65 * (sy2 - sy1):
                reject_reason = "VQA_HAT_TOO_LOW_FOR_WEARING"
            else:
                new_pred = "đội"
        elif dlbl == "khăn vấn đầu":
            new_pred = "đội"
        return new_pred, reject_reason

    def _owners(self) -> None:
        # 4. Khử Many-to-One Fan-in cho đồ vật cá nhân (1 áo dài / 1 nón lá / 1 cây đàn cá nhân chỉ thuộc 1 người khớp hộp nhất)
        self.best_by_personal_dst: dict[tuple[str, str], tuple[float, str]] = {}
        for vr, new_pred, iou, contain_d, edge_gap in self.stage1:
            d_lid = vr["dst_local_id"]
            dlbl = self.objs_by_lid[d_lid]["label"]
            if new_pred in self.DIRECT_CONTACT_PREDS and dlbl in self.PERSONAL_SINGLE_OWNER_TARGETS:
                fit_score = contain_d + 0.5 * iou + 0.1 * float(vr["score"]) - edge_gap
                gk = (new_pred, d_lid)
                if gk not in self.best_by_personal_dst or fit_score > self.best_by_personal_dst[gk][0]:
                    self.best_by_personal_dst[gk] = (fit_score, vr["src_local_id"])

    def _deduplicate(self) -> None:
        self.curated_rels: list[dict[str, Any]] = []
        self.seen_new_triples: set[tuple[str, str, str]] = set()

        for vr, new_pred, iou, _contain_d, edge_gap in self.stage1:
            old_id = vr["asset_vrel_id"]
            s_lid, d_lid = vr["src_local_id"], vr["dst_local_id"]
            slbl, dlbl = self.objs_by_lid[s_lid]["label"], self.objs_by_lid[d_lid]["label"]
            gk = (new_pred, d_lid)

            if new_pred in self.DIRECT_CONTACT_PREDS and dlbl in self.PERSONAL_SINGLE_OWNER_TARGETS:
                winner_src = self.best_by_personal_dst[gk][1]
                if s_lid != winner_src:
                    self.audit_rows.append(
                        {
                            "asset_id": self.aid,
                            "old_asset_vrel_id": old_id,
                            "new_asset_vrel_id": None,
                            "decision": "reject",
                            "reason": f"VQA_FANIN_LOSER_TO_{winner_src}",
                            "src_local_id": s_lid,
                            "src_label": slbl,
                            "old_predicate": vr["predicate"],
                            "new_predicate": None,
                            "dst_local_id": d_lid,
                            "dst_label": dlbl,
                            "iou": round(iou, 4),
                            "edge_gap": round(edge_gap, 4),
                        }
                    )
                    continue

            tk = (s_lid, new_pred, d_lid)
            if tk in self.seen_new_triples:
                self.audit_rows.append(
                    {
                        "asset_id": self.aid,
                        "old_asset_vrel_id": old_id,
                        "new_asset_vrel_id": None,
                        "decision": "reject",
                        "reason": "VQA_DUPLICATE_AFTER_NORMALIZATION",
                        "src_local_id": s_lid,
                        "src_label": slbl,
                        "old_predicate": vr["predicate"],
                        "new_predicate": new_pred,
                        "dst_local_id": d_lid,
                        "dst_label": dlbl,
                        "iou": round(iou, 4),
                        "edge_gap": round(edge_gap, 4),
                    }
                )
                continue
            self.seen_new_triples.add(tk)

            self._keep(vr, new_pred, iou, edge_gap)

    def _keep(self, vr: dict[str, Any], new_pred: str, iou: float, edge_gap: float) -> None:
        old_id = vr["asset_vrel_id"]
        s_lid, d_lid = vr["src_local_id"], vr["dst_local_id"]
        slbl, dlbl = self.objs_by_lid[s_lid]["label"], self.objs_by_lid[d_lid]["label"]
        new_id = stable_id("vrel_ast", self.aid, s_lid, new_pred, d_lid)
        vr_copy = dict(vr)
        vr_copy["local_id"] = f"VR{len(self.curated_rels) + 1}"
        vr_copy["asset_vrel_id"] = new_id
        vr_copy["predicate"] = new_pred

        # Đồng bộ hóa ngay trong bảng ánh xạ vector (vì union_bbox_norm của (s_lid, d_lid) giữ nguyên 100%!)
        old_meta, vec = self.vrel_vec_by_id[old_id]
        if new_id not in self.vrel_vec_by_id:
            new_meta = dict(old_meta)
            new_meta["asset_vrel_id"] = new_id
            new_meta["local_id"] = vr_copy["local_id"]
            new_meta["predicate"] = new_pred
            self.vrel_vec_by_id[new_id] = (new_meta, vec)
        else:
            self.vrel_vec_by_id[new_id][0]["local_id"] = vr_copy["local_id"]
            self.vrel_vec_by_id[new_id][0]["predicate"] = new_pred

        self.curated_rels.append(vr_copy)
        self.audit_rows.append(
            {
                "asset_id": self.aid,
                "old_asset_vrel_id": old_id,
                "new_asset_vrel_id": new_id,
                "decision": "relabel" if new_pred != vr["predicate"] else "keep",
                "reason": f"RELABELED_{vr['predicate']}_TO_{new_pred}" if new_pred != vr["predicate"] else "KEPT_CLEAN",
                "src_local_id": s_lid,
                "src_label": slbl,
                "old_predicate": vr["predicate"],
                "new_predicate": new_pred,
                "dst_local_id": d_lid,
                "dst_label": dlbl,
                "iou": round(iou, 4),
                "edge_gap": round(edge_gap, 4),
            }
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge parallel team Visual Scene Graph result ZIPs into canonical full G_v.")
    p.add_argument(
        "--results-dir",
        type=Path,
        default=Path(r"D:\DS201\DAn\MKGRAG_TEAM_RESULTS"),
        help="Thư mục chứa các file gv_result_part*.zip tải về từ Colab.",
    )
    p.add_argument(
        "--clean-dir",
        type=Path,
        default=Path(r"D:\DS201\DAn\DS201\data\processed\full_crawl_clean"),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"D:\DS201\DAn\DS201\data\processed\full_crawl_gv_scene_graph_v23"),
    )
    p.add_argument(
        "--zip-glob",
        type=str,
        default=None,
        help="Mẫu tên file ZIP kết quả cần nạp.",
    )
    p.add_argument(
        "--expected-parts",
        type=int,
        default=4,
        help="Số gói Part bắt buộc khi chạy chế độ Full (mặc định 4).",
    )
    p.add_argument(
        "--allow-subset",
        action="store_true",
        help="Cho phép kiểm tra tập con (ví dụ gói Pilot 50 ảnh) mà không bắt buộc đủ 4.369 ảnh.",
    )
    p.add_argument(
        "--curate-for-vqa",
        action="store_true",
        help="Xuất phiên bản tinh lọc ngữ nghĩa & hình học phục vụ VQA/Matching với đồng bộ 100%% ID + Vector + Audit Log.",
    )
    p.add_argument("--legacy-hf-main", action="store_true", help="Replay archive v2.3 với receipt hf_main.")
    return p.parse_args()


class _GraphMerge:
    """Ghép shard theo thứ tự chuẩn, kiểm tra liên kết trước khi công bố."""


    def run(self) -> None:
        self.t0 = time.time()
        self.args = parse_args()
        res_dir = self.args.results_dir.resolve()
        clean_dir = self.args.clean_dir.resolve()
        self.out_dir = self.args.output_dir.resolve()

        default_glob = "gv_result_part_[1-4]_of_4.zip" if self.args.legacy_hf_main else "gv_result_part_*_of_*_v23_pinned.zip"
        self.zip_files = sorted(res_dir.glob(self.args.zip_glob or default_glob))
        require(
            len(self.zip_files) > 0,
            f"Không tìm thấy file khớp '{self.args.zip_glob}' trong {res_dir}!",
        )
        if not self.args.allow_subset:
            require(
                len(self.zip_files) == self.args.expected_parts,
                f"Chế độ Full yêu cầu đúng {self.args.expected_parts} gói ZIP, nhưng tìm thấy {len(self.zip_files)}: {[z.name for z in self.zip_files]}",
            )

        self.canonical_assets = load_jsonl_file(clean_dir / "image_assets.jsonl")
        self.canonical_occs = load_jsonl_file(clean_dir / "document_images.jsonl")
        canonical_docs = load_jsonl_file(clean_dir / "documents.jsonl")

        self.canonical_asset_by_id = {a["asset_id"]: a for a in self.canonical_assets}
        require(len(self.canonical_asset_by_id) == len(self.canonical_assets), "Trùng lặp asset_id trong nguồn canonical!")
        self.doc_rev_map = {d["doc_id"]: str(d.get("source_revision", "")) for d in canonical_docs}

        self.sg_by_aid: dict[str, dict[str, Any]] = {}
        self.roi_vec_by_id: dict[str, tuple[dict[str, Any], np.ndarray]] = {}
        self.vrel_vec_by_id: dict[str, tuple[dict[str, Any], np.ndarray]] = {}
        self.zero_placeholder_vec: np.ndarray | None = None

        self.part_provenance: list[dict[str, Any]] = []
        self.config_sigs: set[tuple[str, str, str, str, str]] = set()

        self.agg_eligible_qwen = 0
        self.agg_returned_none = 0
        self.agg_imgs_with_edges_raw = 0
        self.agg_malformed_lines = 0
        self.agg_truncated_lines = 0
        self.agg_edges_rejected_filter = 0
        self.rejected_breakdown: Counter[str] = Counter()

        self.expected_part_roi_ids: set[str] = set()
        self.expected_part_vrel_ids: set[str] = set()

        for zpath in self.zip_files:
            self._read_part(zpath)
        self._curate()
        self._asset_tables()
        self._occurrences()
        self._check_matrices()
        self._receipt()
        self._publish()
        print(json.dumps(self.receipt, ensure_ascii=False, indent=2), flush=True)

    def _read_part(self, zpath: Path) -> None:
        zip_sha = sha256_file(zpath)
        with zipfile.ZipFile(zpath, "r") as zf:
            rec = self._check_archive(zf, zpath)
            self._count(rec)
            part_sgs, part_roi_ids_local, part_vrel_ids_local = self._index(zf, zpath, rec)
            self._vectors(zf, zpath, part_roi_ids_local, part_vrel_ids_local)
            p_ver = str(rec.get("pipeline_version", ""))
            s_sha = str(rec.get("script_sha256", ""))
            c_fp = str(rec.get("config_fingerprint", ""))
            sig_rev = str(rec.get("siglip_embeddings", {}).get("siglip_model_rev", ""))
            qwen_rev = str(rec.get("qwen_model_rev", ""))
            z_vec = load_npy_from_zip(zf, "embeddings/siglip_zero_placeholder.npy")
            require(z_vec.shape == (1, 768) and np.isfinite(z_vec).all(), f"Zero placeholder lỗi shape trong {zpath.name}!")
            if self.zero_placeholder_vec is None:
                self.zero_placeholder_vec = z_vec
            else:
                require(
                    np.array_equal(self.zero_placeholder_vec, z_vec),
                    f"siglip_zero_placeholder.npy của {zpath.name} không khớp từng phần tử với các Part trước!",
                )

            self.part_provenance.append(
                {
                    "zip_file": zpath.name,
                    "zip_sha256": zip_sha,
                    "pipeline_version": p_ver,
                    "script_sha256": s_sha,
                    "config_fingerprint": c_fp,
                    "qwen_model_rev": qwen_rev,
                    **({"dino_model_rev": DINO.identity, "revision_lock_sha256": LOCK_SHA256}
                       if not self.args.legacy_hf_main else {}),
                    "siglip_model_rev": sig_rev,
                    "gpu_name": rec.get("hardware", {}).get("gpu_name"),
                    "assets_in_part": len(part_sgs),
                    "rois_in_part": len(part_roi_ids_local),
                    "vrels_in_part_raw": len(part_vrel_ids_local),
                }
            )

    def _check_archive(self, zf: zipfile.ZipFile, zpath: Path) -> dict[str, Any]:
        bad_member = zf.testzip()
        require(bad_member is None, f"Lỗi CRC ở thành viên '{bad_member}' trong {zpath.name}!")
        names = set(zf.namelist())

        required_members = {
            "asset_scene_graphs.jsonl",
            "STEP2_IMAGE_RELATIONS_RECEIPT.json",
            "embeddings/siglip_zero_placeholder.npy",
            "embeddings/siglip_roi_embeddings.npy",
            "embeddings/siglip_roi_row_map.jsonl",
            "embeddings/siglip_vrel_embeddings.npy",
            "embeddings/siglip_vrel_row_map.jsonl",
        }
        missing_members = required_members - names
        require(not missing_members, f"Gói {zpath.name} thiếu thành phần bắt buộc: {sorted(missing_members)}")

        rec = json.loads(zf.read("STEP2_IMAGE_RELATIONS_RECEIPT.json").decode("utf-8"))
        p_ver = str(rec.get("pipeline_version", ""))
        s_sha = str(rec.get("script_sha256", ""))
        c_fp = str(rec.get("config_fingerprint", ""))
        sig_rev = str(rec.get("siglip_embeddings", {}).get("siglip_model_rev", ""))
        qwen_rev = str(rec.get("qwen_model_rev", ""))
        if self.args.legacy_hf_main:
            require("revision_lock_sha256" not in rec and qwen_rev.startswith(f"{QWEN.repo_id}@hf_main+"),
                    f"Receipt {zpath.name} không thuộc archive hf_main.")
        else:
            valid_qwen = {f"{QWEN.identity}+{mode}" for mode in ("bfloat16", "float16", "nf4")}
            require(rec.get("revision_lock_sha256") == LOCK_SHA256
                    and rec.get("dino_model_rev") == DINO.identity and qwen_rev in valid_qwen,
                    f"Receipt {zpath.name} không khớp revision G_v đã khóa.")
        self.config_sigs.add((p_ver, s_sha, c_fp, sig_rev, qwen_rev))
        return rec

    def _count(self, rec: dict[str, Any]) -> None:
        rc = rec.get("counts", {})
        self.agg_eligible_qwen += int(rc.get("eligible_2plus_rois_sent_to_qwen", 0))
        self.agg_returned_none += int(rc.get("images_returned_none", 0))
        self.agg_imgs_with_edges_raw += int(rc.get("images_with_kept_visual_relations", 0))
        self.agg_malformed_lines += int(rc.get("malformed_or_truncated_lines", 0))
        self.agg_truncated_lines += int(rc.get("truncated_last_lines", 0))
        self.agg_edges_rejected_filter += int(rc.get("edges_rejected_by_filter", 0))

        pf = rec.get("post_filter_audit", {})
        for k, v in pf.get("rejected_breakdown", {}).items():
            self.rejected_breakdown[k] += int(v)

    def _index(self, zf: zipfile.ZipFile, zpath: Path, rec: dict[str, Any]) -> tuple[list[dict[str, Any]], set[str], set[str]]:
        qwen_rev = str(rec.get("qwen_model_rev", ""))
        part_sgs = load_jsonl_from_zip(zf, "asset_scene_graphs.jsonl")
        if not self.args.legacy_hf_main:
            require(all(sg.get("dino_model_rev") == DINO.identity and sg.get("qwen_model_rev") == qwen_rev
                        for sg in part_sgs), f"Scene graph {zpath.name} chứa dòng khác revision.")
        part_roi_ids_local: set[str] = set()
        part_vrel_ids_local: set[str] = set()

        for sg in part_sgs:
            aid = sg["asset_id"]
            require(aid not in self.sg_by_aid, f"Trùng lặp asset_id '{aid}' khi nạp {zpath.name}!")
            require(aid in self.canonical_asset_by_id, f"Asset lạ không thuộc bộ canonical '{aid}' trong {zpath.name}!")
            ca = self.canonical_asset_by_id[aid]
            require(sg.get("sha256") == ca.get("sha256"), f"Lệch sha256 ở {aid} trong {zpath.name}!")
            require(sg.get("blob_uri") == ca.get("blob_uri"), f"Lệch blob_uri ở {aid} trong {zpath.name}!")
            if sg.get("is_usable_image", True):
                require(
                    int(sg["width"]) == int(ca["width"]) and int(sg["height"]) == int(ca["height"]),
                    f"Lệch kích thước ảnh ({sg['width']}x{sg['height']} vs {ca['width']}x{ca['height']}) ở {aid}!",
                )
            self.sg_by_aid[aid] = sg
            for o in sg["objects"]:
                if not o.get("is_full_frame", False) and sg.get("is_usable_image", True):
                    oid = o["asset_object_id"]
                    require(oid not in self.expected_part_roi_ids, f"Trùng asset_object_id '{oid}'!")
                    self.expected_part_roi_ids.add(oid)
                    part_roi_ids_local.add(oid)
            for vr in sg["relations"]:
                vid = vr["asset_vrel_id"]
                require(vid not in self.expected_part_vrel_ids, f"Trùng asset_vrel_id '{vid}'!")
                self.expected_part_vrel_ids.add(vid)
                part_vrel_ids_local.add(vid)
        return part_sgs, part_roi_ids_local, part_vrel_ids_local

    def _vectors(self, zf: zipfile.ZipFile, zpath: Path, part_roi_ids_local: set[str], part_vrel_ids_local: set[str]) -> None:
        r_mat = load_npy_from_zip(zf, "embeddings/siglip_roi_embeddings.npy")
        r_map = load_jsonl_from_zip(zf, "embeddings/siglip_roi_row_map.jsonl")
        require(
            r_mat.ndim == 2 and r_mat.shape[1] == 768 and r_mat.shape[0] == len(r_map),
            f"Lệch shape ROI .npy {r_mat.shape} vs row_map {len(r_map)} trong {zpath.name}!",
        )
        seen_rmap_ids: set[str] = set()
        for phys_idx, meta in enumerate(r_map):
            require(
                int(meta["row_index"]) == phys_idx,
                f"ROI row_index={meta['row_index']} != vị trí vật lý {phys_idx} trong {zpath.name}!",
            )
            oid = meta["asset_object_id"]
            require(oid not in self.roi_vec_by_id and oid not in seen_rmap_ids, f"Trùng ROI ID '{oid}' trong row_map {zpath.name}!")
            seen_rmap_ids.add(oid)
            self.roi_vec_by_id[oid] = (meta, r_mat[phys_idx])
        require(seen_rmap_ids == part_roi_ids_local, f"Tập ID trong siglip_roi_row_map không khớp 1-1 với ROI của {zpath.name}!")

        # Kiểm tra nghiêm ngặt VRel embeddings & row_map của từng Part
        v_mat = load_npy_from_zip(zf, "embeddings/siglip_vrel_embeddings.npy")
        v_map = load_jsonl_from_zip(zf, "embeddings/siglip_vrel_row_map.jsonl")
        require(
            v_mat.ndim == 2 and v_mat.shape[1] == 768 and v_mat.shape[0] == len(v_map),
            f"Lệch shape VRel .npy {v_mat.shape} vs row_map {len(v_map)} trong {zpath.name}!",
        )
        seen_vmap_ids: set[str] = set()
        for phys_idx, meta in enumerate(v_map):
            require(
                int(meta["row_index"]) == phys_idx,
                f"VRel row_index={meta['row_index']} != vị trí vật lý {phys_idx} trong {zpath.name}!",
            )
            vid = meta["asset_vrel_id"]
            require(vid not in self.vrel_vec_by_id and vid not in seen_vmap_ids, f"Trùng VRel ID '{vid}' trong row_map {zpath.name}!")
            seen_vmap_ids.add(vid)
            self.vrel_vec_by_id[vid] = (meta, v_mat[phys_idx])
        require(seen_vmap_ids == part_vrel_ids_local, f"Tập ID trong siglip_vrel_row_map không khớp 1-1 với cạnh của {zpath.name}!")

    def _curate(self) -> None:
        if not self.args.allow_subset:
            require(
                len(self.config_sigs) == 1,
                f"Các gói Part được chạy bằng cấu hình/phiên bản khác nhau: {self.config_sigs}",
            )
            expected_aid_set = set(self.canonical_asset_by_id.keys())
            loaded_aid_set = set(self.sg_by_aid.keys())
            require(
                loaded_aid_set == expected_aid_set,
                f"Tập asset nạp vào ({len(loaded_aid_set)}) không khớp hai chiều với canonical ({len(expected_aid_set)}): "
                f"thiếu={len(expected_aid_set - loaded_aid_set)}, dư={len(loaded_aid_set - expected_aid_set)}",
            )

        self.target_assets = [a for a in self.canonical_assets if a["asset_id"] in self.sg_by_aid] if self.args.allow_subset else self.canonical_assets

        # Tùy chọn tinh lọc đồng bộ cho VQA/Matching
        self.curation_audit_all: list[dict[str, Any]] = []
        self.curation_stats: Counter[str] = Counter()
        if self.args.curate_for_vqa:
            for arow in self.target_assets:
                aid = arow["asset_id"]
                sg_orig = self.sg_by_aid[aid]
                if not sg_orig["relations"]:
                    continue
                cur_rels, aud_rows = curate_scene_graph_relations_for_vqa(sg_orig, self.vrel_vec_by_id)
                sg_copy = dict(sg_orig)
                sg_copy["relations"] = cur_rels
                self.sg_by_aid[aid] = sg_copy
                self.curation_audit_all.extend(aud_rows)
                for ar in aud_rows:
                    self.curation_stats[f"{ar['decision']}:{ar['reason']}"] += 1

    def _asset_tables(self) -> None:
        # Dựng lại toàn bộ bảng theo đúng thứ tự canonical & kiểm tra khắt khe từng hộp / cạnh / vector
        self.ordered_sgs: list[dict[str, Any]] = []
        self.sql_visual_objects: list[dict[str, Any]] = []
        self.sql_visual_relations: list[dict[str, Any]] = []

        self.merged_roi_meta: list[dict[str, Any]] = []
        self.merged_roi_vecs: list[np.ndarray] = []
        self.merged_vrel_meta: list[dict[str, Any]] = []
        self.merged_vrel_vecs: list[np.ndarray] = []

        self.label_counter: Counter[str] = Counter()
        self.pred_counter: Counter[str] = Counter()
        self.seen_global_obj_ids: set[str] = set()
        self.seen_global_vrel_ids: set[str] = set()
        self.assets_with_final_edges = 0

        for arow in self.target_assets:
            aid = arow["asset_id"]
            sg = self.sg_by_aid[aid]
            self.ordered_sgs.append(sg)
            W_img, H_img = int(sg["width"]), int(sg["height"])

            full_objs = [o for o in sg["objects"] if o.get("is_full_frame", False)]
            require(len(full_objs) == 1 and full_objs[0]["local_id"] == "O0", f"Ảnh {aid} không có đúng 1 O0!")

            objs_by_lid: dict[str, dict[str, Any]] = {}
            obj_bbox_by_id: dict[str, list[float]] = {}

            self._objects(sg, aid, W_img, H_img, objs_by_lid, obj_bbox_by_id)
            self._edges(sg, aid, W_img, H_img, objs_by_lid, obj_bbox_by_id)

    def _objects(self, sg: dict[str, Any], aid: str, W_img: int, H_img: int, objs_by_lid: dict[str, Any], obj_bbox_by_id: dict[str, list[float]]) -> None:
        for o in sg["objects"]:
            oid = o["asset_object_id"]
            lid = o["local_id"]
            require(oid not in self.seen_global_obj_ids, f"Trùng toàn cục asset_object_id '{oid}'!")
            require(lid not in objs_by_lid, f"Trùng local_id '{lid}' trong ảnh {aid}!")
            self.seen_global_obj_ids.add(oid)
            objs_by_lid[lid] = o

            bx = o["bbox_norm"]
            px = o["bbox_pixel"]
            require(0.0 <= bx[0] < bx[2] <= 1.0 and 0.0 <= bx[1] < bx[3] <= 1.0, f"BBox chuẩn hóa lỗi ở {aid}: {bx}")
            require(0 <= px[0] < px[2] <= W_img and 0 <= px[1] < px[3] <= H_img, f"BBox pixel vượt khung {W_img}x{H_img} ở {aid}: {px}")

            self.sql_visual_objects.append(
                {
                    "object_id": oid,
                    "asset_id": aid,
                    "label": o["label"],
                    "bbox": bx,
                    "score": o["score"],
                    "model_rev": o["model_rev"],
                }
            )
            obj_bbox_by_id[oid] = bx

            if not o.get("is_full_frame", False):
                self.label_counter[o["label"]] += 1
                require(oid in self.roi_vec_by_id, f"Thiếu vector SigLIP cho ROI '{oid}' (ảnh {aid})!")
                m_info, vec = self.roi_vec_by_id[oid]
                require(m_info["asset_id"] == aid and m_info["local_id"] == lid, f"Lệch metadata ROI map ở '{oid}'!")
                require(
                    np.allclose(m_info["bbox_norm"], bx, atol=1e-6),
                    f"Lệch bbox_norm giữa ROI row_map và scene graph ở '{oid}'!",
                )
                m_copy = dict(m_info)
                m_copy["row_index"] = len(self.merged_roi_meta)
                self.merged_roi_meta.append(m_copy)
                self.merged_roi_vecs.append(vec)

    def _edges(self, sg: dict[str, Any], aid: str, W_img: int, H_img: int, objs_by_lid: dict[str, Any], obj_bbox_by_id: dict[str, list[float]]) -> None:
        if sg["relations"]:
            self.assets_with_final_edges += 1

        for vr in sg["relations"]:
            vid = vr["asset_vrel_id"]
            require(vid not in self.seen_global_vrel_ids, f"Trùng toàn cục asset_vrel_id '{vid}'!")
            self.seen_global_vrel_ids.add(vid)
            self.pred_counter[vr["predicate"]] += 1

            s_lid, d_lid = vr["src_local_id"], vr["dst_local_id"]
            require(s_lid in objs_by_lid and d_lid in objs_by_lid and s_lid != d_lid, f"Local ID đầu mút lỗi ở {aid}: {s_lid}->{d_lid}")
            require(s_lid != "O0" and d_lid != "O0", f"Cạnh quan hệ nối vào O0 ở {aid}!")
            # Kiểm tra khớp hai chiều giữa local_id và asset_object_id!
            require(
                objs_by_lid[s_lid]["asset_object_id"] == vr["src_asset_object_id"],
                f"Mâu thuẫn src_local_id '{s_lid}' và src_asset_object_id ở {aid}!",
            )
            require(
                objs_by_lid[d_lid]["asset_object_id"] == vr["dst_asset_object_id"],
                f"Mâu thuẫn dst_local_id '{d_lid}' và dst_asset_object_id ở {aid}!",
            )

            sb = obj_bbox_by_id[vr["src_asset_object_id"]]
            db = obj_bbox_by_id[vr["dst_asset_object_id"]]
            expected_ub = [min(sb[0], db[0]), min(sb[1], db[1]), max(sb[2], db[2]), max(sb[3], db[3])]
            ub = vr["union_bbox_norm"]
            upx = vr["union_bbox_pixel"]
            require(0.0 <= ub[0] < ub[2] <= 1.0 and 0.0 <= ub[1] < ub[3] <= 1.0, f"Union BBox chuẩn hóa lỗi ở {aid}: {ub}")
            require(
                np.allclose(ub, expected_ub, atol=1e-5),
                f"Union BBox {ub} không bằng đúng min/max {expected_ub} ở {aid}!",
            )
            require(0 <= upx[0] < upx[2] <= W_img and 0 <= upx[1] < upx[3] <= H_img, f"Union BBox pixel vượt khung ở {aid}: {upx}")

            self.sql_visual_relations.append(
                {
                    "visual_relation_id": vid,
                    "asset_id": aid,
                    "src_object_id": vr["src_asset_object_id"],
                    "dst_object_id": vr["dst_asset_object_id"],
                    "predicate": vr["predicate"],
                    "score": vr["score"],
                    "model_rev": vr["model_rev"],
                }
            )
            require(vid in self.vrel_vec_by_id, f"Thiếu vector SigLIP cho quan hệ '{vid}' (ảnh {aid})!")
            vm_info, vvec = self.vrel_vec_by_id[vid]
            require(vm_info["asset_id"] == aid, f"Lệch asset_id trong VRel row_map ở '{vid}'!")
            require(
                np.allclose(vm_info["union_bbox_norm"], ub, atol=1e-6),
                f"Lệch union_bbox_norm giữa VRel row_map và scene graph ở '{vid}'!",
            )
            vm_copy = dict(vm_info)
            vm_copy["row_index"] = len(self.merged_vrel_meta)
            self.merged_vrel_meta.append(vm_copy)
            self.merged_vrel_vecs.append(vvec)

    def _occurrences(self) -> None:
        # Chiếu sang canonical occurrences & kiểm tra khắt khe cả Constructor lẫn quan hệ khóa ngoại
        self.occ_visual_objects: list[dict[str, Any]] = []
        self.occ_visual_relations: list[dict[str, Any]] = []
        self.seen_occ_obj_ids: set[str] = set()
        self.seen_occ_vrel_ids: set[str] = set()

        self.occs_covered: set[str] = set()
        self.occs_with_vrels: set[str] = set()
        self.sections_with_vrels: set[tuple[str, str]] = set()
        self.docs_with_vrels: set[str] = set()
        self.referenced_aids: set[str] = set()

        for orow in self.canonical_occs:
            aid = orow["asset_id"]
            if aid not in self.sg_by_aid:
                require(self.args.allow_subset, f"Occurrence '{orow['occurrence_id']}' trỏ tới asset thiếu '{aid}'!")
                continue
            self.referenced_aids.add(aid)
            occ_id = orow["occurrence_id"]
            doc_id = orow["doc_id"]
            require(doc_id in self.doc_rev_map, f"Occurrence '{occ_id}' trỏ tới doc_id không tồn tại '{doc_id}'!")
            src_rev = self.doc_rev_map[doc_id]
            self.occs_covered.add(occ_id)
            sg = self.sg_by_aid[aid]

            lid_to_occ_obj: dict[str, dict[str, Any]] = {}
            self._project_objects(orow, sg, src_rev, lid_to_occ_obj)
            self._project_edges(orow, sg, src_rev, lid_to_occ_obj)

    def _project_objects(self, orow: dict[str, Any], sg: dict[str, Any], src_rev: str, lid_to_occ_obj: dict[str, dict[str, Any]]) -> None:
        aid = orow["asset_id"]
        occ_id = orow["occurrence_id"]
        doc_id = orow["doc_id"]
        sec_key = orow["section_key"]
        for o in sg["objects"]:
            lid = o["local_id"]
            if o.get("is_full_frame", False):
                occ_oid = f"vo_{occ_id}_full"
                occ_lbl = nfc(orow.get("caption") or o["label"] or "toàn cảnh bức ảnh")
            else:
                occ_oid = stable_id("vo_roi", occ_id, lid, o["asset_object_id"])
                occ_lbl = o["label"]
            require(occ_oid not in self.seen_occ_obj_ids, f"Trùng occurrence object_id '{occ_oid}'!")
            self.seen_occ_obj_ids.add(occ_oid)

            vo_dict = {
                "object_id": occ_oid,
                "asset_id": aid,
                "label": occ_lbl,
                "bbox": o["bbox_pixel"],
                "confidence": o["score"],
                "doc_id": doc_id,
                "source_revision": src_rev,
                "section_key": sec_key,
                "occurrence_id": occ_id,
                "src_object_id": o["asset_object_id"],
                "model_rev": o["model_rev"],
                "bbox_coord_system": "pixel_xyxy",
                "bbox_norm": o["bbox_norm"],
            }
            _ = VisualObject(
                object_id=vo_dict["object_id"],
                asset_id=vo_dict["asset_id"],
                label=vo_dict["label"],
                bbox=tuple(vo_dict["bbox"]),
                confidence=float(vo_dict["confidence"]),
                doc_id=vo_dict["doc_id"],
                source_revision=vo_dict["source_revision"],
                section_key=vo_dict["section_key"],
                occurrence_id=vo_dict["occurrence_id"],
                src_object_id=vo_dict["src_object_id"],
                model_rev=vo_dict["model_rev"],
                bbox_coord_system=vo_dict["bbox_coord_system"],
                bbox_norm=tuple(vo_dict["bbox_norm"]),
            )
            lid_to_occ_obj[lid] = vo_dict
            self.occ_visual_objects.append(vo_dict)

    def _project_edges(self, orow: dict[str, Any], sg: dict[str, Any], src_rev: str, lid_to_occ_obj: dict[str, dict[str, Any]]) -> None:
        aid = orow["asset_id"]
        occ_id = orow["occurrence_id"]
        doc_id = orow["doc_id"]
        sec_key = orow["section_key"]
        if sg["relations"]:
            self.occs_with_vrels.add(occ_id)
            self.sections_with_vrels.add((doc_id, sec_key))
            self.docs_with_vrels.add(doc_id)

        for vr in sg["relations"]:
            occ_vrel_id = stable_id("vrel_occ", occ_id, vr["local_id"], vr["asset_vrel_id"])
            require(occ_vrel_id not in self.seen_occ_vrel_ids, f"Trùng occurrence visual_relation_id '{occ_vrel_id}'!")
            self.seen_occ_vrel_ids.add(occ_vrel_id)

            s_vo = lid_to_occ_obj[vr["src_local_id"]]
            d_vo = lid_to_occ_obj[vr["dst_local_id"]]
            require(
                s_vo["src_object_id"] == vr["src_asset_object_id"] and d_vo["src_object_id"] == vr["dst_asset_object_id"],
                f"Đầu mút occurrence lệch đối tượng gốc ở '{occ_vrel_id}'!",
            )

            vr_dict = {
                "visual_relation_id": occ_vrel_id,
                "asset_vrel_id": vr["asset_vrel_id"],
                "asset_id": aid,
                "src_object_id": s_vo["object_id"],
                "dst_object_id": d_vo["object_id"],
                "src_asset_object_id": vr["src_asset_object_id"],
                "dst_asset_object_id": vr["dst_asset_object_id"],
                "predicate": vr["predicate"],
                "score": vr["score"],
                "model_rev": vr["model_rev"],
                "union_bbox": vr["union_bbox_pixel"],
                "union_bbox_norm": vr["union_bbox_norm"],
                "bbox_coord_system": "pixel_xyxy",
                "doc_id": doc_id,
                "source_revision": src_rev,
                "section_key": sec_key,
                "occurrence_id": occ_id,
            }
            _ = VisualRelation(
                visual_relation_id=vr_dict["visual_relation_id"],
                asset_id=vr_dict["asset_id"],
                src_object_id=vr_dict["src_object_id"],
                dst_object_id=vr_dict["dst_object_id"],
                predicate=vr_dict["predicate"],
                score=float(vr_dict["score"]),
                model_rev=vr_dict["model_rev"],
                union_bbox=tuple(vr_dict["union_bbox"]),
                union_bbox_norm=tuple(vr_dict["union_bbox_norm"]),
                bbox_coord_system=vr_dict["bbox_coord_system"],
                doc_id=vr_dict["doc_id"],
                source_revision=vr_dict["source_revision"],
                section_key=vr_dict["section_key"],
                occurrence_id=vr_dict["occurrence_id"],
            )
            self.occ_visual_relations.append(vr_dict)

    def _check_matrices(self) -> None:
        self.roi_mat = np.stack(self.merged_roi_vecs, axis=0).astype(np.float32) if self.merged_roi_vecs else np.zeros((0, 768), dtype=np.float32)
        self.vrel_mat = np.stack(self.merged_vrel_vecs, axis=0).astype(np.float32) if self.merged_vrel_vecs else np.zeros((0, 768), dtype=np.float32)

        require(self.roi_mat.ndim == 2 and self.roi_mat.shape == (len(self.merged_roi_meta), 768), f"Sai shape roi_mat: {self.roi_mat.shape}")
        require(self.vrel_mat.ndim == 2 and self.vrel_mat.shape == (len(self.merged_vrel_meta), 768), f"Sai shape vrel_mat: {self.vrel_mat.shape}")
        require(bool(np.isfinite(self.roi_mat).all()) and bool(np.isfinite(self.vrel_mat).all()), "Vector chứa NaN/Inf!")

        self.roi_max_l2_err = float(np.max(np.abs(np.linalg.norm(self.roi_mat, axis=1) - 1.0))) if self.roi_mat.shape[0] > 0 else 0.0
        self.vrel_max_l2_err = float(np.max(np.abs(np.linalg.norm(self.vrel_mat, axis=1) - 1.0))) if self.vrel_mat.shape[0] > 0 else 0.0
        require(self.roi_max_l2_err < 1e-3 and self.vrel_max_l2_err < 1e-3, f"Vector chưa chuẩn hóa L2: roi={self.roi_max_l2_err}, vrel={self.vrel_max_l2_err}")

        self.unreferenced_assets = [sg for sg in self.ordered_sgs if sg["asset_id"] not in self.referenced_aids]
        self.unreferenced_vrel_cnt = sum(len(sg["relations"]) for sg in self.unreferenced_assets)
        self.usable_assets_cnt = sum(1 for sg in self.ordered_sgs if sg.get("is_usable_image", True))
        self.zero_edge_non_none_eligible = max(0, self.agg_eligible_qwen - self.agg_returned_none - self.agg_imgs_with_edges_raw)

        self.status_label = (
            "SUBSET_VERIFIED_NOT_FULL_CORPUS"
            if self.args.allow_subset
            else ("MERGED_ALL_TEAM_PARTS_VQA_CURATED_100_PERCENT_VERIFIED" if self.args.curate_for_vqa else "MERGED_ALL_TEAM_PARTS_100_PERCENT_VERIFIED")
        )

    def _receipt(self) -> None:
        self.receipt = {
            "status": self.status_label,
            "merge_mode": "subset" if self.args.allow_subset else ("full_vqa_curated" if self.args.curate_for_vqa else "full_raw_baseline"),
            "output_dir": str(self.out_dir),
            "counts": {
                "unique_assets_verified": len(self.ordered_sgs),
                "usable_assets_total": self.usable_assets_cnt,
                "unusable_assets_total": len(self.ordered_sgs) - self.usable_assets_cnt,
                "sql_visual_objects_incl_full": len(self.sql_visual_objects),
                "fine_grained_rois_total": len(self.sql_visual_objects) - len(self.ordered_sgs),
                "sql_visual_relations_clean": len(self.sql_visual_relations),
                "occurrence_visual_objects_contract_verified": len(self.occ_visual_objects),
                "occurrence_visual_relations_contract_verified": len(self.occ_visual_relations),
                "unique_occurrences_covered": len(self.occs_covered),
                "occurrences_with_visual_relations": len(self.occs_with_vrels),
                "sections_with_visual_relations": len(self.sections_with_vrels),
                "docs_with_visual_relations": len(self.docs_with_vrels),
                "unreferenced_canonical_assets": len(self.unreferenced_assets),
                "relations_on_unreferenced_assets": self.unreferenced_vrel_cnt,
            },
            "sgg_pipeline_coverage": {
                "eligible_2plus_rois_sent_to_qwen": self.agg_eligible_qwen,
                "images_returned_none": self.agg_returned_none,
                "images_with_edges_before_vqa_curation": self.agg_imgs_with_edges_raw,
                "zero_edge_non_none_eligible": self.zero_edge_non_none_eligible,
                "assets_with_final_edges": self.assets_with_final_edges,
                "asset_edge_rate_overall": round(self.assets_with_final_edges / max(1, len(self.ordered_sgs)), 4),
                "asset_edge_rate_among_eligible": round(self.assets_with_final_edges / max(1, self.agg_eligible_qwen), 4),
                "malformed_or_truncated_lines_total": self.agg_malformed_lines,
                "truncated_last_lines_total": self.agg_truncated_lines,
                "edges_rejected_by_step2_filter_total": self.agg_edges_rejected_filter,
            },
            "embeddings": {
                "siglip_roi_shape": list(self.roi_mat.shape),
                "siglip_vrel_shape": list(self.vrel_mat.shape),
                "roi_row_map_len": len(self.merged_roi_meta),
                "vrel_row_map_len": len(self.merged_vrel_meta),
                "roi_max_l2_error": self.roi_max_l2_err,
                "vrel_max_l2_error": self.vrel_max_l2_err,
            },
            "vqa_curation_summary": {
                "enabled": bool(self.args.curate_for_vqa),
                "decisions_breakdown": dict(self.curation_stats.most_common(30)),
            },
            "post_filter_summary": {
                "step2_rejected_breakdown": dict(self.rejected_breakdown.most_common(25)),
                "top_20_roi_labels": dict(self.label_counter.most_common(20)),
                "top_20_visual_predicates": dict(self.pred_counter.most_common(20)),
            },
            "parts_provenance": self.part_provenance,
            "elapsed_seconds": round(time.time() - self.t0, 2),
        }

    def _publish(self) -> None:
        # Ghi toàn bộ vào thư mục staging cùng cấp rồi mới công bố nguyên tử sang out_dir!
        self.out_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir = self.out_dir.parent / f".staging_{self.out_dir.name}_{os.getpid()}"
        backup_dir = self.out_dir.parent / f".backup_{self.out_dir.name}_{os.getpid()}"
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

        try:
            staging_emb = staging_dir / "embeddings"
            staging_emb.mkdir(parents=True, exist_ok=True)

            write_jsonl_sync(staging_dir / "asset_scene_graphs.jsonl", self.ordered_sgs)
            write_jsonl_sync(staging_dir / "visual_objects_sql.jsonl", self.sql_visual_objects)
            write_jsonl_sync(staging_dir / "visual_relations_sql.jsonl", self.sql_visual_relations)
            write_jsonl_sync(staging_dir / "visual_objects.jsonl", self.occ_visual_objects)
            write_jsonl_sync(staging_dir / "visual_relations.jsonl", self.occ_visual_relations)
            if self.args.curate_for_vqa:
                write_jsonl_sync(staging_dir / "VREL_CURATION_AUDIT.jsonl", self.curation_audit_all)

            save_npy_sync(staging_emb / "siglip_roi_embeddings.npy", self.roi_mat)
            save_npy_sync(staging_emb / "siglip_vrel_embeddings.npy", self.vrel_mat)
            if self.zero_placeholder_vec is not None:
                save_npy_sync(staging_emb / "siglip_zero_placeholder.npy", self.zero_placeholder_vec)
            write_jsonl_sync(staging_emb / "siglip_roi_row_map.jsonl", self.merged_roi_meta)
            write_jsonl_sync(staging_emb / "siglip_vrel_row_map.jsonl", self.merged_vrel_meta)

            self.receipt["elapsed_seconds"] = round(time.time() - self.t0, 2)
            write_json_sync(staging_dir / "MERGED_VISUAL_SGG_RECEIPT.json", self.receipt)

            if self.out_dir.exists():
                if backup_dir.exists():
                    shutil.rmtree(backup_dir)
                os.replace(self.out_dir, backup_dir)
            os.replace(staging_dir, self.out_dir)
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            if backup_dir.exists() and not self.out_dir.exists():
                os.replace(backup_dir, self.out_dir)
            raise


def main() -> None:
    _GraphMerge().run()


if __name__ == "__main__":
    main()
