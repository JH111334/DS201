# -*- coding: utf-8 -*-
r"""
BƯỚC 1 ĐỘC LẬP (mKG-RAG Visual Entity / ROI Extraction V):
  1. Nhãn ở cấp `asset_id` là NHÃN QUAN SÁT THUẦN THỊ GIÁC (`observed_label_vi`), KHÔNG trộn caption theo bài
     vào đối tượng dùng chung nhiều bài (tránh rò rỉ ngữ cảnh liên bài; việc gắn tên riêng bài viết để ở Bước 3 Matching).
  2. Bảo toàn vật thể nhỏ & cặp chồng nhau (người + áo dài / nón / nhạc cụ):
     - Hạ ngưỡng diện tích tối thiểu xuống `0.004` (0,4% khung hình), cạnh tối thiểu `0.018`, `max_rois = 12`.
     - NMS `IoU = 0.50` CHỈ lọc trùng trong cùng nhãn (hoặc cặp nhãn kiến trúc tương đương như mái đao/mái đình),
       KHÔNG xóa hộp trang phục/nhạc cụ nằm đè lên hộp người biểu diễn!
  3. Xử lý an toàn cả ảnh siêu lớn `144 MP` (Part 3) lẫn ảnh suy biến `1×1`, `3×2` (Part 4) và ảnh lỗi decode:
     - Nâng `Image.MAX_IMAGE_PIXELS = 250_000_000` và thu nhỏ ngay khi giải mã (`max_side <= 1280`) để RAM máy chủ cực nhẹ.
     - Ghi rõ `image_status` (`ok` | `too_small_lt_16px` | `decode_error` | `missing_blob`), `decoded_width`, `decoded_height`;
       với ảnh không dùng được (`image_status != 'ok'`), gán `is_usable_image = False`, `O0.score = 0.0` và không trộn với ảnh hợp lệ.
  4. Khóa `config_fingerprint` (mã băm của phiên bản code + model + ngưỡng + danh sách `asset_id` có thứ tự của từng shard)
     trong `shard_XXXX.meta.json` để đổi cấu hình không bao giờ dùng nhầm checkpoint cũ!
"""
from __future__ import annotations
import logging

import argparse
import gc
import hashlib
import inspect
import json
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from PIL import Image, ImageFile, ImageOps
from gv_hf_revision import DINO, LOCK_SHA256, file_sha256, verified_snapshot

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 250_000_000  # Part 3 có ảnh 144.097.280 pixels

PIPELINE_STEP1_VERSION = "mkgrag-vn-step1-roi-v2.3-pinned"

DINO_PROMPT_BANK_A = (
    "curved roof . temple roof . wooden pillar . altar . statue . stone stele . "
    "ceremonial gate . palanquin . dragon boat . festival flag . lion dance . "
    "incense burner . lantern . water puppet . stage . pagoda tower . bridge . courtyard ."
)

DINO_PROMPT_BANK_B = (
    "traditional dress . conical hat . headscarf . necklace . drum . gong . "
    "string instrument . monochord zither . bamboo xylophone . flute . ox cart . wooden boat . "
    "weaving loom . pottery . bamboo basket . food dish . rice cake . folk game prop . umbrella . person ."
)

EN_TO_VI_OBSERVED_LABEL: dict[str, str] = {
    "curved roof": "mái đao cong",
    "temple roof": "mái đình chùa",
    "wooden pillar": "cột gỗ kiến trúc",
    "altar": "bàn thờ",
    "statue": "tượng thờ",
    "stone stele": "bia đá",
    "ceremonial gate": "cổng tam quan",
    "palanquin": "kiệu rước",
    "dragon boat": "thuyền rồng",
    "festival flag": "cờ lễ hội",
    "lion dance": "đầu lân sư rồng",
    "incense burner": "lư hương",
    "lantern": "đèn lồng",
    "water puppet": "con rối nước",
    "stage": "sân khấu biểu diễn",
    "pagoda tower": "tháp chùa",
    "bridge": "cầu truyền thống",
    "courtyard": "sân đình lễ hội",
    "traditional dress": "trang phục truyền thống",
    "conical hat": "nón lá",
    "headscarf": "khăn vấn đầu",
    "necklace": "trang sức cổ truyền",
    "drum": "trống lễ hội",
    "gong": "cồng chiêng",
    "string instrument": "nhạc cụ dây dân tộc",
    "monochord zither": "nhạc cụ dây dân tộc",
    "bamboo xylophone": "nhạc cụ tre nứa dân tộc",
    "flute": "sáo kèn dân tộc",
    "ox cart": "xe kéo truyền thống",
    "wooden boat": "thuyền gỗ",
    "weaving loom": "khung cửi dệt",
    "pottery": "đồ gốm thủ công",
    "bamboo basket": "đồ đan mây tre",
    "food dish": "món ăn truyền thống",
    "rice cake": "bánh truyền thống",
    "folk game prop": "đạo cụ trò chơi dân gian",
    "umbrella": "ô lọng truyền thống",
    "person": "người",
}

# Chỉ khử trùng chéo giữa các nhóm nhãn thực chất là cùng 1 cấu trúc vật lý
EQUIVALENT_VISUAL_GROUPS: list[frozenset[str]] = [
    frozenset({"mái đao cong", "mái đình chùa"}),
    frozenset({"thuyền rồng", "thuyền gỗ"}),
    frozenset({"món ăn truyền thống", "bánh truyền thống"}),
]


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", (text or "").strip())


def stable_id(prefix: str, *parts: str, length: int = 24) -> str:
    raw = "|".join(nfc(str(p)) for p in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_host_ram_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:") or line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return round(int(parts[1]) / 1024.0, 2)
    except Exception:
        logging.getLogger(__name__).debug("Failure in get_host_ram_mb while handling open")
    try:
        import psutil  # type: ignore

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 2)
    except Exception:
        return 0.0


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-9 else 0.0


def _are_equivalent_classes(lbl_a: str, lbl_b: str) -> bool:
    if lbl_a == lbl_b:
        return True
    for grp in EQUIVALENT_VISUAL_GROUPS:
        if lbl_a in grp and lbl_b in grp:
            return True
    return False


def _is_valid_co_nested_pair(lbl_a: str, lbl_b: str) -> bool:
    pair = {lbl_a, lbl_b}
    return pair == {"người", "trang phục truyền thống"}


def nms_detections(dets: list[dict[str, Any]], same_cls_iou: float = 0.50, max_rois: int = 12) -> list[dict[str, Any]]:
    """
    1. Khử trùng cùng nhãn (IoU >= 0.50) và nhóm kiến trúc tương đương (IoU >= 0.75).
    2. Chặn hộp bóng ma khác lớp trùng khít tọa độ (IoU >= 0.88 do quét 2 Bank A/B, ví dụ person == palanquin IoU=0.986),
       nhưng VẪN GIỮ cặp lồng nhau hợp lệ `người` + `trang phục truyền thống`!
    3. Dành tối thiểu 4 slot trong Top-12 cho vật thể khác `người` (nhạc cụ, trang phục, đạo cụ, kiến trúc)
       để cảnh đông người không bị 11-12 hộp `người` lấn mất hộp nhạc cụ!
    """
    sorted_dets = sorted(dets, key=lambda d: float(d["score"]), reverse=True)
    deduped: list[dict[str, Any]] = []
    for cand in sorted_dets:
        dup = False
        for prev in deduped:
            iou = compute_iou(cand["bbox_norm"], prev["bbox_norm"])
            if cand["label"] == prev["label"] and iou >= same_cls_iou:
                dup = True
                break
            if _are_equivalent_classes(cand["label"], prev["label"]) and iou >= 0.75:
                dup = True
                break
            if iou >= 0.88 and not (_is_valid_co_nested_pair(cand["label"], prev["label"]) and iou < 0.96):
                dup = True
                break
        if not dup:
            deduped.append(cand)

    if len(deduped) <= max_rois:
        return deduped

    humans = [d for d in deduped if d["label"] == "người"]
    non_humans = [d for d in deduped if d["label"] != "người"]
    reserved_non_human = min(len(non_humans), max(4, max_rois // 3))
    max_human_first = max_rois - reserved_non_human

    selected = humans[:max_human_first] + non_humans[:reserved_non_human]
    if len(selected) < max_rois:
        rem = [d for d in deduped if d not in selected]
        selected.extend(rem[: max_rois - len(selected)])
    return sorted(selected[:max_rois], key=lambda d: float(d["score"]), reverse=True)


def map_observed_label(raw_en_label: str) -> tuple[str, str]:
    clean_en = re.sub(r"\s+", " ", raw_en_label.strip().lower()).strip(".")
    if clean_en in EN_TO_VI_OBSERVED_LABEL:
        return nfc(EN_TO_VI_OBSERVED_LABEL[clean_en]), clean_en
    for k_en, v_vi in EN_TO_VI_OBSERVED_LABEL.items():
        if k_en in clean_en or clean_en in k_en:
            return nfc(v_vi), k_en
    return nfc(clean_en or "vật thể quan sát"), clean_en


def open_rgb_and_downscale(img_path: Path, max_proc_side: int = 1280) -> tuple[Image.Image | None, int, int, str]:
    """Mở ảnh an toàn (kể cả ảnh 144MP), xoay EXIF, ghi lại kích thước thật rồi thu nhỏ ngay lập tức để tiết kiệm RAM."""
    if not img_path.exists():
        return None, 0, 0, "missing_blob"
    try:
        with Image.open(img_path) as im:
            if getattr(im, "is_animated", False):
                im.seek(0)
            im_oriented = ImageOps.exif_transpose(im)
            orig_w, orig_h = im_oriented.width, im_oriented.height
            if orig_w < 16 or orig_h < 16:
                return None, orig_w, orig_h, "too_small_lt_16px"
            rgb = im_oriented.convert("RGB")
            if max(orig_w, orig_h) > max_proc_side:
                sc = max_proc_side / float(max(orig_w, orig_h))
                nw = max(16, int(round(orig_w * sc)))
                nh = max(16, int(round(orig_h * sc)))
                rgb_small = rgb.resize((nw, nh), Image.BILINEAR)
                del rgb
                return rgb_small, orig_w, orig_h, "ok"
            return rgb, orig_w, orig_h, "ok"
    except Exception as exc:
        return None, 0, 0, f"decode_error:{type(exc).__name__}"


def resolve_blob_path(row: dict[str, Any], blob_root: Path) -> Path:
    cand = blob_root / row.get("blob_uri", "")
    if cand.exists():
        return cand
    local_abs = row.get("local_abs_path", "")
    if local_abs and Path(local_abs).exists():
        return Path(local_abs)
    return cand


def auto_dino_batch_size() -> tuple[str, str, float, int]:
    import torch

    if not torch.cuda.is_available():
        return "cpu", "CPU", 0.0, 2
    props = torch.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / (1024**3), 2)
    if vram_gb >= 70.0:
        bs = 16
    elif vram_gb >= 35.0:
        bs = 12
    elif vram_gb >= 20.0:
        bs = 6
    else:
        bs = 2  # An toàn tuyệt đối trên Tesla T4 (14.56 GB VRAM, chỉ tốn ~5.1 GB)
    return "cuda", props.name, vram_gb, bs


def build_step1_config_fingerprint(args: argparse.Namespace) -> str:
    cfg = {
        "pipeline_version": PIPELINE_STEP1_VERSION,
        "dino_model_rev": DINO.identity,
        "revision_lock_sha256": LOCK_SHA256,
        "bank_a": DINO_PROMPT_BANK_A,
        "bank_b": DINO_PROMPT_BANK_B,
        "box_threshold": round(args.box_threshold, 4),
        "text_threshold": round(args.text_threshold, 4),
        "min_area_norm": round(args.min_area_norm, 6),
        "max_rois": args.max_rois,
        "shard_size": args.shard_size,
    }
    return sha256_str(json.dumps(cfg, sort_keys=True, ensure_ascii=False))[:16]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 1 Only: Extract Visual Entities (ROIs) with Grounding DINO.")
    p.add_argument("--clean-dir", type=Path, required=True)
    p.add_argument("--blob-root", type=Path, required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dino-model", choices=(DINO.repo_id,), default=DINO.repo_id)
    p.add_argument("--box-threshold", type=float, default=0.26)
    p.add_argument("--text-threshold", type=float, default=0.24)
    p.add_argument("--min-area-norm", type=float, default=0.004, help="Giữ được nhạc cụ/đạo cụ nhỏ (>= 0.4% diện tích ảnh).")
    p.add_argument("--max-rois", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--shard-size", type=int, default=200)
    p.add_argument("--max-assets", type=int, default=0)
    return p.parse_args()


def main() -> None:
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    t0 = time.time()
    args = parse_args()

    clean_dir = args.clean_dir.resolve()
    blob_root = args.blob_root.resolve()
    dino_rev = DINO.identity
    cfg_fp = build_step1_config_fingerprint(args)
    # Tách nhánh thư mục checkpoint theo fingerprint cấu hình để đổi tham số không bao giờ đạp lên bản cũ!
    ckpt_dir = args.checkpoint_dir.resolve() / f"cfg_{cfg_fp}"
    out_dir = args.output_dir.resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    assets_all = load_jsonl(clean_dir / "image_assets.jsonl")
    occs_all = load_jsonl(clean_dir / "document_images.jsonl")
    docs_all = load_jsonl(clean_dir / "documents.jsonl")

    if not assets_all:
        raise FileNotFoundError(f"Không tìm thấy image_assets.jsonl trong {clean_dir}")

    if args.max_assets > 0:
        assets_all = assets_all[: args.max_assets]
        allowed = {a["asset_id"] for a in assets_all}
        occs_all = [o for o in occs_all if o["asset_id"] in allowed]

    doc_rev_map = {d["doc_id"]: str(d.get("source_revision", "")) for d in docs_all}

    device, gpu_name, vram_gb, auto_bs = auto_dino_batch_size()
    batch_size = args.batch_size if args.batch_size > 0 else auto_bs
    shard_size = args.shard_size

    total = len(assets_all)
    num_shards = (total + shard_size - 1) // shard_size

    completed_map: dict[str, dict[str, Any]] = {}
    pending_shards: list[tuple[int, list[dict[str, Any]], Path, Path, str]] = []

    for s_idx in range(num_shards):
        s_file = ckpt_dir / f"shard_{s_idx:04d}.jsonl"
        m_file = ckpt_dir / f"shard_{s_idx:04d}.meta.json"
        chunk = assets_all[s_idx * shard_size : (s_idx + 1) * shard_size]
        expected_ids_hash = sha256_str("|".join(a["asset_id"] for a in chunk))

        if s_file.exists() and m_file.exists():
            try:
                meta = json.loads(m_file.read_text(encoding="utf-8"))
                if (meta.get("config_fingerprint") == cfg_fp
                        and meta.get("chunk_asset_ids_sha256") == expected_ids_hash
                        and meta.get("dino_model_rev") == dino_rev):
                    loaded = load_jsonl(s_file)
                    if ([r["asset_id"] for r in loaded] == [a["asset_id"] for a in chunk]
                            and all(r.get("dino_model_rev") == dino_rev for r in loaded)):
                        for r in loaded:
                            completed_map[r["asset_id"]] = r
                        continue
            except Exception:
                logging.getLogger(__name__).debug("Failure in main while handling loads")
        pending_shards.append((s_idx, chunk, s_file, m_file, expected_ids_hash))

    print(
        f"=== BƯỚC 1: TRÍCH XUẤT THỰC THỂ THỊ GIÁC THUẦN QUAN SÁT (ROI V) ===\n"
        f"  • GPU: {gpu_name} ({vram_gb} GB VRAM) | Batch={batch_size} | ConfigFP={cfg_fp}\n"
        f"  • Tiến độ Resume: Đã xong {len(completed_map)}/{total} ảnh ({num_shards - len(pending_shards)}/{num_shards} shards)",
        flush=True,
    )

    t_load_start = time.time()
    peak_host_ram_mb = get_host_ram_mb()

    if pending_shards:
        snapshot = verified_snapshot(DINO)
        processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            snapshot, local_files_only=True, use_safetensors=True
        ).to(device)
        model.eval()
        model_load_sec = round(time.time() - t_load_start, 2)

        post_sig = inspect.signature(processor.post_process_grounded_object_detection)
        has_new_thresh = "threshold" in post_sig.parameters

        for s_idx, s_assets, s_file, m_file, ids_hash in pending_shards:
            t_s = time.time()
            shard_out: list[dict[str, Any]] = []

            for b_start in range(0, len(s_assets), batch_size):
                b_rows = s_assets[b_start : b_start + batch_size]
                valid_imgs: list[Image.Image] = []
                valid_indices: list[int] = []
                decode_infos: list[tuple[int, int, str]] = []

                for local_i, arow in enumerate(b_rows):
                    pil_proc, orig_w, orig_h, img_status = open_rgb_and_downscale(
                        resolve_blob_path(arow, blob_root), max_proc_side=1280
                    )
                    if pil_proc is not None and img_status == "ok":
                        valid_imgs.append(pil_proc)
                        valid_indices.append(local_i)
                        decode_infos.append((orig_w, orig_h, "ok"))
                    else:
                        fallback_w = max(1, orig_w or int(arow.get("width") or 1))
                        fallback_h = max(1, orig_h or int(arow.get("height") or 1))
                        decode_infos.append((fallback_w, fallback_h, img_status))

                peak_host_ram_mb = max(peak_host_ram_mb, get_host_ram_mb())
                per_item_dets: dict[int, list[dict[str, Any]]] = defaultdict(list)

                if valid_imgs:
                    target_sizes = [(decode_infos[idx][1], decode_infos[idx][0]) for idx in valid_indices]
                    for prompt_bank in (DINO_PROMPT_BANK_A, DINO_PROMPT_BANK_B):
                        texts = [prompt_bank] * len(valid_imgs)
                        inputs = processor(images=valid_imgs, text=texts, return_tensors="pt", padding=True).to(device)
                        with torch.inference_mode():
                            outputs = model(**inputs)
                        post_kwargs: dict[str, Any] = {
                            "target_sizes": target_sizes,
                            "text_threshold": args.text_threshold,
                        }
                        if has_new_thresh:
                            post_kwargs["threshold"] = args.box_threshold
                        else:
                            post_kwargs["box_threshold"] = args.box_threshold
                        results = processor.post_process_grounded_object_detection(
                            outputs, inputs.input_ids, **post_kwargs
                        )

                        for r_pos, det_res in enumerate(results):
                            orig_i = valid_indices[r_pos]
                            w_img, h_img, _ = decode_infos[orig_i]

                            boxes = det_res["boxes"].detach().cpu().tolist()
                            scores = det_res["scores"].detach().cpu().tolist()
                            raw_labels = det_res.get("text_labels") or det_res.get("labels") or []

                            for box, sc, r_lbl in zip(boxes, scores, raw_labels):
                                if not isinstance(r_lbl, str):
                                    r_lbl = str(r_lbl)
                                x1, y1, x2, y2 = box
                                nx1 = round(max(0.0, min(1.0, x1 / w_img)), 6)
                                ny1 = round(max(0.0, min(1.0, y1 / h_img)), 6)
                                nx2 = round(max(0.0, min(1.0, x2 / w_img)), 6)
                                ny2 = round(max(0.0, min(1.0, y2 / h_img)), 6)
                                bw, bh = nx2 - nx1, ny2 - ny1
                                if bw < 0.018 or bh < 0.018 or (bw * bh) < args.min_area_norm:
                                    continue
                                if compute_iou([nx1, ny1, nx2, ny2], [0.0, 0.0, 1.0, 1.0]) > 0.94:
                                    continue

                                px1 = max(0, min(w_img - 1, int(round(nx1 * w_img))))
                                py1 = max(0, min(h_img - 1, int(round(ny1 * h_img))))
                                px2 = max(px1 + 1, min(w_img, int(round(nx2 * w_img))))
                                py2 = max(py1 + 1, min(h_img, int(round(ny2 * h_img))))
                                lbl_vi, lbl_en = map_observed_label(r_lbl)
                                per_item_dets[orig_i].append(
                                    {
                                        "label": lbl_vi,
                                        "label_en": lbl_en,
                                        "bbox_pixel": [px1, py1, px2, py2],
                                        "bbox_norm": [nx1, ny1, nx2, ny2],
                                        "score": round(float(sc), 4),
                                    }
                                )

                valid_imgs.clear()

                for local_i, arow in enumerate(b_rows):
                    aid = arow["asset_id"]
                    w_img, h_img, img_status = decode_infos[local_i]
                    usable = img_status == "ok"
                    kept_rois = (
                        nms_detections(per_item_dets.get(local_i, []), same_cls_iou=0.50, max_rois=args.max_rois)
                        if usable
                        else []
                    )

                    objects_list: list[dict[str, Any]] = [
                        {
                            "local_id": "O0",
                            "asset_object_id": stable_id("vo_ast", aid, "O0_full"),
                            "label": "toàn cảnh bức ảnh" if usable else "ảnh không khả dụng",
                            "label_en": "full_image" if usable else "unusable_image",
                            "is_full_frame": True,
                            "is_usable_image": usable,
                            "bbox_pixel": [0, 0, w_img, h_img],
                            "bbox_norm": [0.0, 0.0, 1.0, 1.0],
                            "score": 1.0 if usable else 0.0,
                            "model_rev": "full_frame_baseline_v1",
                        }
                    ]
                    for r_idx, roi in enumerate(kept_rois, start=1):
                        lid = f"O{r_idx}"
                        objects_list.append(
                            {
                                "local_id": lid,
                                "asset_object_id": stable_id("vo_ast", aid, lid, roi["label"], str(roi["bbox_norm"])),
                                "label": roi["label"],
                                "label_en": roi["label_en"],
                                "is_full_frame": False,
                                "is_usable_image": True,
                                "bbox_pixel": roi["bbox_pixel"],
                                "bbox_norm": roi["bbox_norm"],
                                "score": roi["score"],
                                "model_rev": dino_rev,
                            }
                        )

                    rec = {
                        "asset_id": aid,
                        "sha256": arow["sha256"],
                        "blob_uri": arow["blob_uri"],
                        "width": w_img,
                        "height": h_img,
                        "image_status": img_status,
                        "is_usable_image": usable,
                        "dino_model_rev": dino_rev,
                        "roi_count": len(kept_rois),
                        "objects": objects_list,
                    }
                    shard_out.append(rec)
                    completed_map[aid] = rec

            atomic_write_jsonl(s_file, shard_out)
            atomic_write_json(
                m_file,
                {
                    "config_fingerprint": cfg_fp,
                    "chunk_asset_ids_sha256": ids_hash,
                    "dino_model_rev": dino_rev,
                    "count": len(shard_out),
                },
            )
            roi_sum = sum(x["roi_count"] for x in shard_out)
            bad_cnt = sum(1 for x in shard_out if not x["is_usable_image"])
            print(
                f"  [Shard {s_idx + 1}/{num_shards}] Lưu {len(shard_out)} ảnh "
                f"({roi_sum} ROIs, {bad_cnt} ảnh lỗi/quá nhỏ) -> {s_file.name} ({round(time.time() - t_s, 1)}s)",
                flush=True,
            )

        del model
        del processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        model_load_sec = 0.0

    ordered_entities_rows = [completed_map[a["asset_id"]] for a in assets_all]
    sql_visual_objects: list[dict[str, Any]] = []
    label_counter: Counter[str] = Counter()
    status_counter: Counter[str] = Counter()

    for r_rec in ordered_entities_rows:
        aid = r_rec["asset_id"]
        status_counter[r_rec["image_status"]] += 1
        for o in r_rec["objects"]:
            if not o.get("is_full_frame", False):
                label_counter[o["label"]] += 1
            bx = o["bbox_norm"]
            assert 0.0 <= bx[0] < bx[2] <= 1.0 and 0.0 <= bx[1] < bx[3] <= 1.0, f"BBox vi phạm [0,1]: {bx}"
            # Khớp đúng cột chuẩn của bảng SQL semeval.visual_objects (lines 55-65 schema.sql)
            sql_visual_objects.append(
                {
                    "object_id": o["asset_object_id"],
                    "asset_id": aid,
                    "label": o["label"],
                    "bbox": bx,
                    "score": o["score"],
                    "model_rev": o["model_rev"],
                }
            )

    occ_visual_objects: list[dict[str, Any]] = []
    for orow in occs_all:
        aid = orow["asset_id"]
        if aid not in completed_map:
            continue
        occ_id = orow["occurrence_id"]
        doc_id = orow["doc_id"]
        sec_key = orow["section_key"]
        src_rev = doc_rev_map.get(doc_id, "")
        for o in completed_map[aid]["objects"]:
            lid = o["local_id"]
            if o.get("is_full_frame", False):
                occ_oid = f"vo_{occ_id}_full"
                occ_lbl = nfc(orow.get("caption") or o["label"] or "toàn cảnh bức ảnh")
            else:
                occ_oid = stable_id("vo_roi", occ_id, lid, o["asset_object_id"])
                occ_lbl = o["label"]
            occ_visual_objects.append(
                {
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
            )

    ent_out_path = out_dir / "image_entities_roi.jsonl"
    atomic_write_jsonl(ent_out_path, ordered_entities_rows)
    atomic_write_jsonl(out_dir / "visual_objects_sql.jsonl", sql_visual_objects)
    atomic_write_jsonl(out_dir / "visual_objects.jsonl", occ_visual_objects)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    )
    peak_host_ram_mb = max(peak_host_ram_mb, get_host_ram_mb())
    usable_total = sum(1 for x in ordered_entities_rows if x["is_usable_image"])
    zero_roi_cnt = sum(1 for x in ordered_entities_rows if x["is_usable_image"] and x["roi_count"] == 0)
    one_roi_cnt = sum(1 for x in ordered_entities_rows if x["is_usable_image"] and x["roi_count"] == 1)
    two_plus_cnt = sum(1 for x in ordered_entities_rows if x["is_usable_image"] and x["roi_count"] >= 2)

    script_sha256 = sha256_str(Path(__file__).read_text(encoding="utf-8"))
    receipt = {
        "status": "STEP1_IMAGE_ENTITIES_COMPLETED",
        "pipeline_version": PIPELINE_STEP1_VERSION,
        "script_sha256": script_sha256,
        "config_fingerprint": cfg_fp,
        "batch_size_used": batch_size,
        "ALL_BBOX_CHECKS_PASSED": True,
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "peak_vram_mb": peak_vram_mb,
            "peak_host_ram_mb": peak_host_ram_mb,
        },
        "dino_model_rev": dino_rev,
        "image_decode_breakdown": dict(status_counter),
        "counts": {
            "unique_assets_total": len(ordered_entities_rows),
            "usable_assets_total": usable_total,
            "unusable_assets_total": len(ordered_entities_rows) - usable_total,
            "usable_0_roi": zero_roi_cnt,
            "usable_1_roi": one_roi_cnt,
            "usable_2plus_rois_eligible_for_step2": two_plus_cnt,
            "eligible_2plus_roi_rate": round(two_plus_cnt / max(1, usable_total), 4),
            "fine_grained_rois_total": sum(x["roi_count"] for x in ordered_entities_rows),
            "sql_visual_objects_incl_full": len(sql_visual_objects),
            "occurrence_scoped_visual_objects": len(occ_visual_objects),
        },
        "top_20_observed_roi_labels": dict(label_counter.most_common(20)),
        "timings_sec": {
            "model_load_sec": model_load_sec,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "output_for_notebook_2": str(ent_out_path),
        "revision_lock_sha256": LOCK_SHA256,
        "image_entities_roi_sha256": file_sha256(ent_out_path),
    }
    atomic_write_json(out_dir / "STEP1_IMAGE_ENTITIES_RECEIPT.json", receipt)
    print("\n=== HOÀN TẤT BƯỚC 1 (EXTRACT ENTITY TRONG HÌNH) ===", flush=True)
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
