# -*- coding: utf-8 -*-
r"""
BƯỚC 2 ĐỘC LẬP (mKG-RAG Visual Relation SGG + BBox_union + SigLIP):
  1. Thống nhất tuyệt đối Prompt & Line-by-Line Parser:
     - Bỏ dấu `< >` gây nhiễu trong mẫu cú pháp, thêm 2 ví dụ thực tế cụ thể ngay trong prompt.
     - Phân tích từng dòng độc lập (nếu dòng cuối bị cắt ở trần 192 token thì các dòng hoàn chỉnh phía trên vẫn giữ nguyên!).
     - Thống kê tách bạch: `images_sent_to_qwen`, `images_returned_none`, `malformed_lines`, `edges_rejected`, `edges_kept`.
  2. Bộ lọc vị từ & thang điểm chặt chẽ:
     - Chặn cứng phủ định (`không_`, `chưa_`, `chẳng_`, `not_`, `without_`) TRƯỚC TIÊN -> không bao giờ biến `không_cầm` thành `cầm`!
     - Bỏ hoàn toàn khớp hậu tố/tiền tố mù; chỉ chấp nhận khớp chính xác từ điển vị từ thị giác & đồng nghĩa đã duyệt.
     - Kiểm tra nghiêm ngặt thang điểm `[5, 10]` (từ chối điểm `< 5` như `1` và từ chối điểm ngoài thang `> 10` như `99`).
  3. Khóa `config_fingerprint` + mã băm dữ liệu đầu vào `step1_Objects_sha256` cho từng shard:
     - Đổi prompt, parser, model hoặc chạy lại NB1 thay đổi ROI sẽ tự động tạo/chạy lại đúng shard mới, không dùng nhầm cạnh cũ!
  4. Quản lý RAM & Toàn vẹn Vector SigLIP:
     - Nâng `MAX_IMAGE_PIXELS = 250_000_000`, resize từng crop về `(224, 224)` ngay khi cắt (không giữ crop 144MP trong RAM!).
     - KHÔNG BAO GIỜ thay ảnh lỗi bằng ảnh đen mang ID của ROI thật (báo lỗi rõ ràng nếu mất nguồn pixel của ROI thật).
     - Xuất đầy đủ khóa nối `asset_vrel_id` trong `visual_relations.jsonl` (theo occurrence) để khớp 1-1 với `siglip_vrel_row_map.jsonl`.
     - Đo đầy đủ thời gian từng chặng (load model, inference, nhúng SigLIP, export) cùng `peak_host_ram_mb` và `peak_vram_mb`.
"""
from __future__ import annotations
import logging

import argparse
import gc
import hashlib
import json
import os
import time
from dataclasses import dataclass
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile, ImageOps
from gv_hf_revision import DINO, LOCK_SHA256, QWEN, file_sha256, verified_snapshot

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 250_000_000

SIGLIP_MODEL_ID = "google/siglip-base-patch16-224"
SIGLIP_REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
PIPELINE_STEP2_VERSION = "mkgrag-vn-step2-vrel-v2.3-pinned"

from gv_relations import (
    VREL_SYSTEM_PROMPT, VISUAL_PREDICATE_SYNONYMS, COSTUME_LABELS, HEADWEAR_LABELS, INSTRUMENT_LABELS, _box_iou, _is_human_obj,
    nfc, parse_vrel_lines, stable_id,
    post_filter_visual_predicate as post_filter_visual_predicate,
    validate_semantic_domain_range as validate_semantic_domain_range,
)


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_host_ram_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if not (line.startswith("VmHWM:") or line.startswith("VmRSS:")):
                    continue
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


def open_rgb_for_qwen(img_path: Path, max_side: int = 1024) -> Image.Image | None:
    """Giải mã và thu nhỏ ngay lập tức về <= 1024px để ảnh 144MP chỉ tốn vài MB RAM trước khi vào Qwen processor."""
    if not img_path.exists():
        return None
    try:
        with Image.open(img_path) as im:
            if getattr(im, "is_animated", False):
                im.seek(0)
            im_oriented = ImageOps.exif_transpose(im)
            if im_oriented.width < 16 or im_oriented.height < 16:
                return None
            rgb = im_oriented.convert("RGB")
            if max(rgb.width, rgb.height) > max_side:
                sc = max_side / float(max(rgb.width, rgb.height))
                nw = max(16, int(round(rgb.width * sc)))
                nh = max(16, int(round(rgb.height * sc)))
                rgb_s = rgb.resize((nw, nh), Image.BILINEAR)
                del rgb
                return rgb_s
            return rgb
    except Exception:
        return None


def open_rgb_full_for_crop(img_path: Path) -> Image.Image | None:
    """Giải mã ảnh gốc xoay EXIF để cắt vùng ROI / BBox_union chính xác rồi giải phóng ngay sau khi cắt."""
    if not img_path.exists():
        return None
    try:
        with Image.open(img_path) as im:
            if getattr(im, "is_animated", False):
                im.seek(0)
            im_oriented = ImageOps.exif_transpose(im)
            if im_oriented.width < 16 or im_oriented.height < 16:
                return None
            return im_oriented.convert("RGB")
    except Exception:
        return None


def resolve_blob_path(blob_uri: str, blob_root: Path) -> Path:
    return blob_root / blob_uri


def detect_gpu_profile(quantize_mode: str = "auto") -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {
            "device": "cpu",
            "gpu_name": "CPU",
            "vram_gb": 0.0,
            "dtype": torch.float32,
            "dtype_name": "float32",
            "quantize_resolved": "none",
            "qwen_batch": 1,
            "siglip_batch": 32,
        }
    props = torch.cuda.get_device_properties(0)
    major, _ = torch.cuda.get_device_capability(0)
    vram_gb = round(props.total_memory / (1024**3), 2)
    use_bf16 = major >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    dtype_name = "bfloat16" if use_bf16 else "float16"

    if quantize_mode == "nf4" or (quantize_mode == "auto" and vram_gb < 20.0):
        quant_resolved = "nf4"
    else:
        quant_resolved = "none"

    if vram_gb >= 70.0:
        q_b, s_b = 20, 128
    elif vram_gb >= 35.0:
        q_b, s_b = 14, 128
    elif vram_gb >= 20.0:
        q_b, s_b = 6, 128
    else:
        q_b, s_b = 1, 64

    return {
        "device": "cuda",
        "gpu_name": props.name,
        "vram_gb": vram_gb,
        "dtype": dtype,
        "dtype_name": dtype_name,
        "quantize_resolved": quant_resolved,
        "qwen_batch": q_b,
        "siglip_batch": s_b,
    }


def _qwen_generate_subbatch(
    model: Any,
    processor: Any,
    sub_items: list[tuple[dict[str, Any], Image.Image, str]],
    device: str,
    max_new_tokens: int = 192,
) -> list[str]:
    import torch
    from qwen_vl_utils import process_vision_info

    messages_batch = [
        [
            {"role": "system", "content": VREL_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_im},
                    {"type": "text", "text": u_prompt},
                ],
            },
        ]
        for _, pil_im, u_prompt in sub_items
    ]
    texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_batch]
    image_inputs, video_inputs = process_vision_info(messages_batch)
    inputs = processor(
        text=texts,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        gen_ids = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
    trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def qwen_generate_with_oom_guard(
    model: Any,
    processor: Any,
    batch_items: list[tuple[dict[str, Any], Image.Image, str]],
    device: str,
    max_new_tokens: int = 192,
) -> list[str]:
    import torch

    if not batch_items:
        return []
    try:
        return _qwen_generate_subbatch(model, processor, batch_items, device, max_new_tokens)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(batch_items) == 1:
            r_rec, im, prm = batch_items[0]
            im_s = im.resize((max(64, im.width // 2), max(64, im.height // 2)), Image.BILINEAR)
            return _qwen_generate_subbatch(model, processor, [(r_rec, im_s, prm)], device, max_new_tokens)
        mid = len(batch_items) // 2
        print(f"    [VRAM Guard] Tự động chia đôi batch {len(batch_items)} -> {mid} + {len(batch_items) - mid}", flush=True)
        return (
            qwen_generate_with_oom_guard(model, processor, batch_items[:mid], device, max_new_tokens)
            + qwen_generate_with_oom_guard(model, processor, batch_items[mid:], device, max_new_tokens)
        )


def _suggest_action_candidate_pairs(roi_objects: list[dict[str, Any]], max_hints: int = 8) -> list[str]:
    """Tạo danh sách cặp ứng viên người – nhạc cụ/trang phục/đạo cụ gần nhau (Feedback v2 Mục 4D)."""
    humans = [o for o in roi_objects if _is_human_obj(o)]
    non_humans = [o for o in roi_objects if not _is_human_obj(o)]
    if not humans or not non_humans:
        return []

    scored_pairs: list[tuple[float, str]] = []
    for h in humans:
        hx = 0.5 * (h["bbox_norm"][0] + h["bbox_norm"][2])
        hy = 0.5 * (h["bbox_norm"][1] + h["bbox_norm"][3])
        for nh in non_humans:
            ov = _box_iou(h["bbox_norm"], nh["bbox_norm"])
            if ov >= 0.88 and nh["label"] not in COSTUME_LABELS:
                continue
            nx = 0.5 * (nh["bbox_norm"][0] + nh["bbox_norm"][2])
            ny = 0.5 * (nh["bbox_norm"][1] + nh["bbox_norm"][3])
            dist = ((hx - nx) ** 2 + (hy - ny) ** 2) ** 0.5
            if ov > 0.01 or dist <= 0.68:
                prio = (0.0 if nh["label"] in INSTRUMENT_LABELS else (0.1 if nh["label"] in (COSTUME_LABELS | HEADWEAR_LABELS) else 0.2)) + dist
                scored_pairs.append((prio, f"{h['local_id']} ({h['label']}) <-> {nh['local_id']} ({nh['label']})"))

    scored_pairs.sort(key=lambda x: x[0])
    return [p_txt for _, p_txt in scored_pairs[:max_hints]]


def build_vrel_user_prompt(roi_objects: list[dict[str, Any]]) -> str:
    """Thuần thị giác 100%, kèm gợi ý các cặp ứng viên hành động gần nhau để tránh bị chuỗi không gian lấn át."""
    obj_lines = [
        f"{o['local_id']}: {o['label']}, ({o['bbox_norm'][0]:.3f}, {o['bbox_norm'][1]:.3f}, {o['bbox_norm'][2]:.3f}, {o['bbox_norm'][3]:.3f})"
        for o in roi_objects
    ]
    cand_hints = _suggest_action_candidate_pairs(roi_objects)
    hint_block = ""
    if cand_hints:
        hint_block = (
            "\nCác cặp người – vật thể ở gần nhau cần ưu tiên kiểm tra tương tác hành động trước "
            "(chỉ xuất cạnh nếu nhìn thấy tương tác thật trên ảnh, bỏ qua nếu chỉ nằm rời cạnh nhau):\n- "
            + "\n- ".join(cand_hints)
        )
    return (
        "Danh sách đối tượng quan sát được trong ảnh:\n"
        + "\n".join(obj_lines)
        + hint_block
        + "\nHãy xuất các quan hệ thị giác nhị phân khẳng định (hoặc NONE nếu không có):"
    )


def extract_tensor_from_hf_output(out: Any) -> Any:
    import torch

    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "image_embeds") and out.image_embeds is not None:
        return out.image_embeds
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state[:, 0]
    return out[0]


def build_step2_config_fingerprint(shard_size: int, quantize_resolved: str, dtype_name: str) -> str:
    cfg = {
        "pipeline_version": PIPELINE_STEP2_VERSION,
        "qwen_model_rev": QWEN.identity,
        "dino_model_rev": DINO.identity,
        "revision_lock_sha256": LOCK_SHA256,
        "quantize_resolved": quantize_resolved,
        "dtype_name": dtype_name,
        "system_prompt_sha256": sha256_str(VREL_SYSTEM_PROMPT),
        "allowed_predicates_sha256": sha256_str(json.dumps(VISUAL_PREDICATE_SYNONYMS, sort_keys=True, ensure_ascii=False)),
        "shard_size": shard_size,
    }
    return sha256_str(json.dumps(cfg, sort_keys=True, ensure_ascii=False))[:16]


def hash_step1_chunk_inputs(s_chunk: list[dict[str, Any]]) -> str:
    compact = [
        {
            "asset_id": r["asset_id"],
            "is_usable": r.get("is_usable_image", True),
            "dino_model_rev": r["dino_model_rev"],
            "objs": [(o["local_id"], o["asset_object_id"], o["label"], o["bbox_norm"]) for o in r["objects"]],
        }
        for r in s_chunk
    ]
    return sha256_str(json.dumps(compact, ensure_ascii=False))


def run_sgg_checkpoints(*args: Any, **kwargs: Any) -> tuple[dict[str, dict[str, Any]], str, str, Counter[str], Counter[str], dict[str, float]]:
    """Khôi phục các shard hợp lệ và chạy Qwen trên những ảnh còn thiếu."""
    return _SceneInference(*args, **kwargs).run()


@dataclass
class _SceneInference:
    """Khôi phục các shard hợp lệ và chạy Qwen trên những ảnh còn thiếu."""

    step1_rows: list[dict[str, Any]]
    blob_root: Path
    base_ckpt_dir: Path
    batch_size: int
    shard_size: int
    dtype: Any
    dtype_name: str
    quantize_resolved: str
    device: str

    def run(self) -> tuple[dict[str, dict[str, Any]], str, str, Counter[str], Counter[str], dict[str, float]]:
        import torch
        suffix = "+nf4" if self.quantize_resolved == "nf4" else f"+{self.dtype_name}"
        self.qwen_rev = f"{QWEN.identity}{suffix}"
        self.cfg_fp = build_step2_config_fingerprint(self.shard_size, self.quantize_resolved, self.dtype_name)
        self.ckpt_dir = self.base_ckpt_dir / f"cfg_{self.cfg_fp}"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        total = len(self.step1_rows)
        self.num_shards = (total + self.shard_size - 1) // self.shard_size
        self.reject_counter: Counter[str] = Counter()
        self.parse_stats: Counter[str] = Counter()

        self.completed_vrels: dict[str, dict[str, Any]] = {}
        self.pending_shards: list[tuple[int, list[dict[str, Any]], Path, Path, str]] = []

        self._resume()
        if not self.pending_shards:
            print(f"[BƯỚC 2 - SGG] Đã có sẵn 100% ({total}/{total} ảnh, ConfigFP={self.cfg_fp}) từ checkpoint Drive!", flush=True)
            return self.completed_vrels, self.qwen_rev, self.cfg_fp, self.reject_counter, self.parse_stats, {"qwen_load_sec": 0.0, "qwen_infer_sec": 0.0}

        print(
            f"[BƯỚC 2 - SGG] Đang nạp {QWEN.identity} (quant={self.quantize_resolved}, dtype={self.dtype_name}, "
            f"batch={self.batch_size}, shard={self.shard_size}, ConfigFP={self.cfg_fp}, resume {len(self.completed_vrels)}/{total} ảnh)...",
            flush=True,
        )
        qwen_load_sec = self._load()
        t_infer_start = time.time()
        for s_idx, s_chunk, s_file, m_file, inp_hash in self.pending_shards:
            self._shard(s_idx, s_chunk, s_file, m_file, inp_hash)
        qwen_infer_sec = round(time.time() - t_infer_start, 2)
        del self.model
        del self.processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return self.completed_vrels, self.qwen_rev, self.cfg_fp, self.reject_counter, self.parse_stats, {"qwen_load_sec": qwen_load_sec, "qwen_infer_sec": qwen_infer_sec}

    def _resume(self) -> None:
        for s_idx in range(self.num_shards):
            s_file = self.ckpt_dir / f"shard_{s_idx:04d}.jsonl"
            m_file = self.ckpt_dir / f"shard_{s_idx:04d}.meta.json"
            chunk = self.step1_rows[s_idx * self.shard_size : (s_idx + 1) * self.shard_size]
            inp_hash = hash_step1_chunk_inputs(chunk)

            if self._restore(s_file, m_file, chunk, inp_hash):
                continue
            self.pending_shards.append((s_idx, chunk, s_file, m_file, inp_hash))

    def _restore(self, s_file: Path, m_file: Path, chunk: list[dict[str, Any]], inp_hash: str) -> bool:
        if not s_file.exists() or not m_file.exists():
            return False
        try:
            meta = json.loads(m_file.read_text(encoding="utf-8"))
            if (meta.get("config_fingerprint") == self.cfg_fp
                    and meta.get("step1_chunk_sha256") == inp_hash
                    and meta.get("qwen_model_rev") == self.qwen_rev):
                loaded = load_jsonl(s_file)
                if ([r["asset_id"] for r in loaded] == [x["asset_id"] for x in chunk]
                        and all(r.get("qwen_model_rev") == self.qwen_rev for r in loaded)):
                    self._collect(loaded)
                    return True
        except Exception:
            logging.getLogger(__name__).debug("Failure in run_sgg_checkpoints while handling loads")
        return False

    def _collect(self, loaded: list[dict[str, Any]]) -> None:
        for r in loaded:
            self.completed_vrels[r["asset_id"]] = r
            for k_rej, cnt_rej in r.get("rejected_stats", {}).items():
                self.reject_counter[k_rej] += int(cnt_rej)
            for k_ps, cnt_ps in r.get("parse_stats", {}).items():
                self.parse_stats[k_ps] += int(cnt_ps)

    def _load(self) -> float:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        t_load = time.time()
        snapshot = verified_snapshot(QWEN)
        self.processor = AutoProcessor.from_pretrained(
            snapshot,
            local_files_only=True,
            min_pixels=224 * 28 * 28,
            max_pixels=448 * 28 * 28,
        )
        if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
            self.processor.tokenizer.padding_side = "left"

        load_kwargs: dict[str, Any] = {
            "torch_dtype": self.dtype,
            "attn_implementation": "sdpa",
            "device_map": {"": 0} if self.device == "cuda" else None,
        }
        if self.quantize_resolved == "nf4" and self.device == "cuda":
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=self.dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            snapshot, local_files_only=True, use_safetensors=True, **load_kwargs
        )
        self.model.eval()
        qwen_load_sec = round(time.time() - t_load, 2)
        return qwen_load_sec

    def _shard(self, s_idx: int, s_chunk: list[dict[str, Any]], s_file: Path, m_file: Path, inp_hash: str) -> None:
        t_s = time.time()
        shard_by_aid: dict[str, dict[str, Any]] = {}
        active_queue: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

        for r_rec in s_chunk:
            aid = r_rec["asset_id"]
            if not r_rec.get("is_usable_image", True):
                shard_by_aid[aid] = {
                    "asset_id": aid,
                    "qwen_model_rev": self.qwen_rev,
                    "skipped_reason": f"UNUSABLE_IMAGE:{r_rec.get('image_status', 'unknown')}",
                    "raw_response": "",
                    "relations": [],
                    "rejected_stats": {},
                    "parse_stats": {"skipped_unusable": 1},
                }
                self.parse_stats["skipped_unusable"] += 1
                continue

            rois = [o for o in r_rec["objects"] if not o.get("is_full_frame", False)]
            if len(rois) < 2:
                shard_by_aid[aid] = {
                    "asset_id": aid,
                    "qwen_model_rev": self.qwen_rev,
                    "skipped_reason": "FEWER_THAN_2_ROIS",
                    "raw_response": "",
                    "relations": [],
                    "rejected_stats": {},
                    "parse_stats": {"skipped_lt_2_rois": 1},
                }
                self.parse_stats["skipped_lt_2_rois"] += 1
            else:
                active_queue.append((r_rec, rois))

        for b_start in range(0, len(active_queue), self.batch_size):
            b_slice = active_queue[b_start : b_start + self.batch_size]
            self._batch(b_slice, shard_by_aid)
        ordered_rows = [shard_by_aid[x["asset_id"]] for x in s_chunk]
        atomic_write_jsonl(s_file, ordered_rows)
        atomic_write_json(
            m_file,
            {
                "config_fingerprint": self.cfg_fp,
                "step1_chunk_sha256": inp_hash,
                "qwen_model_rev": self.qwen_rev,
                "count": len(ordered_rows),
            },
        )
        for r in ordered_rows:
            self.completed_vrels[r["asset_id"]] = r

        rel_cnt = sum(len(x["relations"]) for x in ordered_rows)
        print(
            f"  [Shard {s_idx + 1}/{self.num_shards}] Lưu {len(ordered_rows)} ảnh "
            f"({len(active_queue)} gửi Qwen -> {rel_cnt} cạnh sạch) -> {s_file.name} ({round(time.time() - t_s, 1)}s)",
            flush=True,
        )

    def _batch(self, b_slice: list[tuple[dict[str, Any], list[dict[str, Any]]]], shard_by_aid: dict[str, dict[str, Any]]) -> None:
        call_items: list[tuple[dict[str, Any], Image.Image, str]] = []
        rois_list: list[list[dict[str, Any]]] = []

        for r_rec, rois in b_slice:
            aid = r_rec["asset_id"]
            pil_im = open_rgb_for_qwen(resolve_blob_path(r_rec["blob_uri"], self.blob_root), max_side=1024)
            if pil_im is None:
                shard_by_aid[aid] = {
                    "asset_id": aid,
                    "qwen_model_rev": self.qwen_rev,
                    "skipped_reason": "UNREADABLE_IMAGE_AT_STEP2",
                    "raw_response": "",
                    "relations": [],
                    "rejected_stats": {},
                    "parse_stats": {"decode_failed_at_step2": 1},
                }
                self.parse_stats["decode_failed_at_step2"] += 1
                continue
            u_prompt = build_vrel_user_prompt(rois)
            call_items.append((r_rec, pil_im, u_prompt))
            rois_list.append(rois)

        if call_items:
            raw_outputs = qwen_generate_with_oom_guard(self.model, self.processor, call_items, device=self.device, max_new_tokens=192)
            for (r_rec, pil_im_ref, _), rois, raw_txt in zip(call_items, rois_list, raw_outputs):
                del pil_im_ref
                aid = r_rec["asset_id"]
                valid_obj_map = {o["local_id"]: o for o in rois}
                item_rej: Counter[str] = Counter()
                item_ps: Counter[str] = Counter()
                item_ps["images_sent_to_qwen"] += 1

                rels = parse_vrel_lines(
                    raw_txt,
                    valid_obj_map=valid_obj_map,
                    img_w=int(r_rec["width"]),
                    img_h=int(r_rec["height"]),
                    model_rev=self.qwen_rev,
                    asset_id=aid,
                    reject_counter=item_rej,
                    parse_stats=item_ps,
                )
                if rels:
                    item_ps["images_with_kept_edges"] += 1

                self.reject_counter.update(item_rej)
                self.parse_stats.update(item_ps)
                shard_by_aid[aid] = {
                    "asset_id": aid,
                    "qwen_model_rev": self.qwen_rev,
                    "skipped_reason": None,
                    "raw_response": nfc(raw_txt),
                    "relations": rels,
                    "rejected_stats": dict(item_rej),
                    "parse_stats": dict(item_ps),
                }
            call_items.clear()


def embed_siglip_and_export(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Chiếu quan hệ sang từng lần xuất hiện và lưu các vector SigLIP."""
    return _SceneExport(*args, **kwargs).run()


@dataclass
class _SceneExport:
    """Chiếu quan hệ sang từng lần xuất hiện và lưu các vector SigLIP."""

    step1_rows: list[dict[str, Any]]
    vrel_map: dict[str, dict[str, Any]]
    occs_all: list[dict[str, Any]]
    doc_rev_map: dict[str, str]
    blob_root: Path
    out_dir: Path
    siglip_batch: int
    skip_siglip: bool
    device: str
    gpu_prof: dict[str, Any]
    qwen_batch_used: int
    cfg_fp: str
    qwen_rev: str
    reject_counter: Counter[str]
    parse_stats: Counter[str]
    sgg_timings: dict[str, float]
    t0_global: float

    def run(self) -> dict[str, Any]:
        t_exp_start = time.time()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._scene_graphs()
        self._occurrences()
        atomic_write_jsonl(self.out_dir / "asset_scene_graphs.jsonl", self.scene_graphs)
        atomic_write_jsonl(self.out_dir / "visual_objects_sql.jsonl", self.sql_visual_objects)
        atomic_write_jsonl(self.out_dir / "visual_relations_sql.jsonl", self.sql_visual_relations)
        atomic_write_jsonl(self.out_dir / "visual_objects.jsonl", self.occ_visual_objects)
        atomic_write_jsonl(self.out_dir / "visual_relations.jsonl", self.occ_visual_relations)
        self.export_tables_sec = round(time.time() - t_exp_start, 2)

        self.siglip_summary: dict[str, Any] = {"enabled": False, "siglip_sec": 0.0}
        self.peak_host_ram_mb = get_host_ram_mb()

        if not self.skip_siglip:
            self._embed()
        return self._receipt()

    def _scene_graphs(self) -> None:
        self.scene_graphs: list[dict[str, Any]] = []
        self.sql_visual_objects: list[dict[str, Any]] = []
        self.sql_visual_relations: list[dict[str, Any]] = []
        self.pred_counter: Counter[str] = Counter()

        for r_rec in self.step1_rows:
            aid = r_rec["asset_id"]
            objs = r_rec["objects"]
            rels = self.vrel_map.get(aid, {}).get("relations", [])
            self.scene_graphs.append(
                {
                    "asset_id": aid,
                    "dino_model_rev": r_rec["dino_model_rev"],
                    "qwen_model_rev": self.qwen_rev,
                    "sha256": r_rec["sha256"],
                    "blob_uri": r_rec["blob_uri"],
                    "width": r_rec["width"],
                    "height": r_rec["height"],
                    "image_status": r_rec.get("image_status", "ok"),
                    "is_usable_image": r_rec.get("is_usable_image", True),
                    "objects": objs,
                    "relations": rels,
                }
            )
            obj_ids_set: set[str] = set()
            for o in objs:
                # Khớp đúng cột bảng SQL semeval.visual_objects (lines 55-65 schema.sql)
                self.sql_visual_objects.append(
                    {
                        "object_id": o["asset_object_id"],
                        "asset_id": aid,
                        "label": o["label"],
                        "bbox": o["bbox_norm"],
                        "score": o["score"],
                        "model_rev": o["model_rev"],
                    }
                )
                obj_ids_set.add(o["asset_object_id"])

            for vr in rels:
                self.pred_counter[vr["predicate"]] += 1
                ub = vr["union_bbox_norm"]
                assert 0.0 <= ub[0] < ub[2] <= 1.0 and 0.0 <= ub[1] < ub[3] <= 1.0, f"Union BBox lỗi: {ub}"
                assert vr["src_asset_object_id"] in obj_ids_set and vr["dst_asset_object_id"] in obj_ids_set
                # Khớp đúng cột bảng SQL semeval.visual_relations (lines 67-79 schema.sql)
                self.sql_visual_relations.append(
                    {
                        "visual_relation_id": vr["asset_vrel_id"],
                        "asset_id": aid,
                        "src_object_id": vr["src_asset_object_id"],
                        "dst_object_id": vr["dst_asset_object_id"],
                        "predicate": vr["predicate"],
                        "score": vr["score"],
                        "model_rev": vr["model_rev"],
                    }
                )

    def _occurrences(self) -> None:
        sg_by_aid = {sg["asset_id"]: sg for sg in self.scene_graphs}
        self.occ_visual_objects: list[dict[str, Any]] = []
        self.occ_visual_relations: list[dict[str, Any]] = []

        for orow in self.occs_all:
            aid = orow["asset_id"]
            if aid not in sg_by_aid:
                continue
            occ_id = orow["occurrence_id"]
            doc_id = orow["doc_id"]
            sec_key = orow["section_key"]
            src_rev = self.doc_rev_map.get(doc_id, "")
            sg = sg_by_aid[aid]

            lid_to_occ_oid: dict[str, str] = {}
            for o in sg["objects"]:
                lid = o["local_id"]
                if o.get("is_full_frame", False):
                    occ_oid = f"vo_{occ_id}_full"
                    occ_lbl = nfc(orow.get("caption") or o["label"] or "toàn cảnh bức ảnh")
                else:
                    occ_oid = stable_id("vo_roi", occ_id, lid, o["asset_object_id"])
                    occ_lbl = o["label"]
                lid_to_occ_oid[lid] = occ_oid
                self.occ_visual_objects.append(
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

            for vr in sg["relations"]:
                occ_vrel_id = stable_id("vrel_occ", occ_id, vr["local_id"], vr["asset_vrel_id"])
                self.occ_visual_relations.append(
                    {
                        "visual_relation_id": occ_vrel_id,
                        "asset_vrel_id": vr["asset_vrel_id"],  # Khóa nối trực tiếp sang siglip_vrel_row_map.jsonl!
                        "asset_id": aid,
                        "src_object_id": lid_to_occ_oid[vr["src_local_id"]],
                        "dst_object_id": lid_to_occ_oid[vr["dst_local_id"]],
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
                )

    def _embed(self) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor
        t_sig = time.time()
        emb_dir = self.out_dir / "embeddings"
        emb_dir.mkdir(parents=True, exist_ok=True)
        print(f"[BƯỚC 2B - SIGLIP REGIONS] Đang nhúng ROI & BBox_union bằng {SIGLIP_MODEL_ID}@{SIGLIP_REVISION[:8]}...", flush=True)
        self.processor = AutoProcessor.from_pretrained(SIGLIP_MODEL_ID, revision=SIGLIP_REVISION)
        self.model = AutoModel.from_pretrained(SIGLIP_MODEL_ID, revision=SIGLIP_REVISION).to(self.device)
        self.model.eval()
        self.siglip_rev = f"{SIGLIP_MODEL_ID}@{SIGLIP_REVISION}"

        # Vector placeholder dành riêng cho nút/cạnh KHÔNG có vùng ảnh (mKG-RAG Mục 3.2.3)
        black_img = Image.new("RGB", (224, 224), (0, 0, 0))
        with torch.inference_mode():
            b_inp = self.processor(images=[black_img], return_tensors="pt").to(self.device)
            b_feat = extract_tensor_from_hf_output(self.model.get_image_features(**b_inp)).float()
            b_feat = b_feat / b_feat.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
            zero_vec = b_feat.cpu().numpy().astype(np.float32)
        np.save(emb_dir / "siglip_zero_placeholder.npy", zero_vec)

        self.roi_meta: list[dict[str, Any]] = []
        self.vrel_meta: list[dict[str, Any]] = []
        self.roi_vecs: list[np.ndarray] = []
        self.vrel_vecs: list[np.ndarray] = []
        self.buf_imgs: list[Image.Image] = []
        self.buf_kinds: list[str] = []
        self.missing_crop_sources = 0
        self._crops()
        self._flush()
        roi_mat = np.stack(self.roi_vecs, axis=0) if self.roi_vecs else np.zeros((0, 768), dtype=np.float32)
        vrel_mat = np.stack(self.vrel_vecs, axis=0) if self.vrel_vecs else np.zeros((0, 768), dtype=np.float32)

        assert np.isfinite(roi_mat).all() and np.isfinite(vrel_mat).all(), "Phát hiện NaN/Inf trong vector SigLIP!"
        assert roi_mat.shape[0] == len(self.roi_meta) and vrel_mat.shape[0] == len(self.vrel_meta)

        np.save(emb_dir / "siglip_roi_embeddings.npy", roi_mat)
        np.save(emb_dir / "siglip_vrel_embeddings.npy", vrel_mat)
        atomic_write_jsonl(emb_dir / "siglip_roi_row_map.jsonl", self.roi_meta)
        atomic_write_jsonl(emb_dir / "siglip_vrel_row_map.jsonl", self.vrel_meta)

        del self.model
        del self.processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.siglip_summary = {
            "enabled": True,
            "siglip_model_rev": self.siglip_rev,
            "roi_embeddings_shape": list(roi_mat.shape),
            "vrel_embeddings_shape": list(vrel_mat.shape),
            "missing_crop_sources": self.missing_crop_sources,
            "siglip_sec": round(time.time() - t_sig, 2),
        }

    def _flush(self) -> None:
        import torch
        if not self.buf_imgs:
            return
        with torch.inference_mode():
            inp = self.processor(images=self.buf_imgs, return_tensors="pt").to(self.device)
            feats = extract_tensor_from_hf_output(self.model.get_image_features(**inp)).float()
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
            arr = feats.cpu().numpy().astype(np.float32)
        for vec, kd in zip(arr, self.buf_kinds):
            if kd == "roi":
                self.roi_vecs.append(vec)
            else:
                self.vrel_vecs.append(vec)
        self.buf_imgs.clear()
        self.buf_kinds.clear()

    def _crops(self) -> None:
        for sg in self.scene_graphs:
            if not sg.get("is_usable_image", True):
                continue
            non_full = [o for o in sg["objects"] if not o.get("is_full_frame", False)]
            rels = sg["relations"]
            if not non_full and not rels:
                continue

            pil_im = open_rgb_full_for_crop(resolve_blob_path(sg["blob_uri"], self.blob_root))
            if pil_im is None:
                # TUYỆT ĐỐI KHÔNG thay bằng ảnh đen mang ID của ROI thật!
                self.missing_crop_sources += 1
                raise RuntimeError(
                    f"Ảnh {sg['asset_id']} ({sg['blob_uri']}) có ROI nhưng không mở lại được khi nhúng SigLIP! "
                    "Kiểm tra lại ổ đĩa giải nén blob_root."
                )

            W, H = pil_im.width, pil_im.height
            for o in non_full:
                nx1, ny1, nx2, ny2 = o["bbox_norm"]
                cx1, cy1 = max(0, min(W - 1, int(round(nx1 * W)))), max(0, min(H - 1, int(round(ny1 * H))))
                cx2, cy2 = max(cx1 + 1, min(W, int(round(nx2 * W)))), max(cy1 + 1, min(H, int(round(ny2 * H))))
                # Thu nhỏ ngay lập tức về 224x224 để giải phóng bộ nhớ pixel ảnh lớn (tránh giữ crop 144MP trong RAM!)
                crop_224 = pil_im.crop((cx1, cy1, cx2, cy2)).resize((224, 224), Image.BICUBIC)
                self.roi_meta.append(
                    {
                        "row_index": len(self.roi_meta),
                        "asset_object_id": o["asset_object_id"],
                        "asset_id": sg["asset_id"],
                        "local_id": o["local_id"],
                        "label": o["label"],
                        "bbox_norm": o["bbox_norm"],
                        "siglip_model_rev": self.siglip_rev,
                    }
                )
                self.buf_imgs.append(crop_224)
                self.buf_kinds.append("roi")
                if len(self.buf_imgs) >= self.siglip_batch:
                    self._flush()

            for vr in rels:
                ux1, uy1, ux2, uy2 = vr["union_bbox_norm"]
                cx1, cy1 = max(0, min(W - 1, int(round(ux1 * W)))), max(0, min(H - 1, int(round(uy1 * H))))
                cx2, cy2 = max(cx1 + 1, min(W, int(round(ux2 * W)))), max(cy1 + 1, min(H, int(round(uy2 * H))))
                ucrop_224 = pil_im.crop((cx1, cy1, cx2, cy2)).resize((224, 224), Image.BICUBIC)
                self.vrel_meta.append(
                    {
                        "row_index": len(self.vrel_meta),
                        "asset_vrel_id": vr["asset_vrel_id"],
                        "asset_id": sg["asset_id"],
                        "local_id": vr["local_id"],
                        "predicate": vr["predicate"],
                        "union_bbox_norm": vr["union_bbox_norm"],
                        "siglip_model_rev": self.siglip_rev,
                    }
                )
                self.buf_imgs.append(ucrop_224)
                self.buf_kinds.append("vrel")
                if len(self.buf_imgs) >= self.siglip_batch:
                    self._flush()

            del pil_im
            self.peak_host_ram_mb = max(self.peak_host_ram_mb, get_host_ram_mb())

    def _receipt(self) -> dict[str, Any]:
        import torch
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
        )
        self.peak_host_ram_mb = max(self.peak_host_ram_mb, get_host_ram_mb())
        sent_qwen = int(self.parse_stats.get("images_sent_to_qwen", 0))
        with_edges = int(self.parse_stats.get("images_with_kept_edges", 0))

        script_sha256 = sha256_str(Path(__file__).read_text(encoding="utf-8"))
        receipt = {
            "status": "STEP2_IMAGE_RELATIONS_AND_G_V_COMPLETED",
            "pipeline_version": PIPELINE_STEP2_VERSION,
            "script_sha256": script_sha256,
            "config_fingerprint": self.cfg_fp,
            "ALL_CHECKS_PASSED": True,
            "hardware": {
                "gpu_name": self.gpu_prof["gpu_name"],
                "vram_gb": self.gpu_prof["vram_gb"],
                "compute_dtype": self.gpu_prof["dtype_name"],
                "quantize_mode_resolved": self.gpu_prof["quantize_resolved"],
                "qwen_batch_size": self.qwen_batch_used,
                "max_new_tokens": 192,
                "peak_vram_mb": peak_vram_mb,
                "peak_host_ram_mb": self.peak_host_ram_mb,
            },
            "qwen_model_rev": self.qwen_rev,
            "dino_model_rev": DINO.identity,
            "revision_lock_sha256": LOCK_SHA256,
            "counts": {
                "unique_assets_total": len(self.scene_graphs),
                "usable_assets_total": sum(1 for sg in self.scene_graphs if sg.get("is_usable_image", True)),
                "eligible_2plus_rois_sent_to_qwen": sent_qwen,
                "images_returned_none": int(self.parse_stats.get("images_returned_none", 0)),
                "images_with_kept_visual_relations": with_edges,
                "edge_yield_rate_among_eligible": round(with_edges / max(1, sent_qwen), 4),
                "malformed_or_truncated_lines": int(self.parse_stats.get("malformed_or_truncated_lines", 0)),
                "truncated_last_lines": int(self.parse_stats.get("truncated_last_lines", 0)),
                "edges_rejected_by_filter": int(self.parse_stats.get("edges_rejected_by_filter", 0)),
                "sql_visual_objects_total": len(self.sql_visual_objects),
                "sql_visual_relations_clean": len(self.sql_visual_relations),
                "occurrence_scoped_visual_objects": len(self.occ_visual_objects),
                "occurrence_scoped_visual_relations": len(self.occ_visual_relations),
            },
            "siglip_embeddings": self.siglip_summary,
            "post_filter_audit": {
                "rejected_non_visual_or_noise_total": sum(self.reject_counter.values()),
                "rejected_breakdown": dict(self.reject_counter.most_common(25)),
                "top_20_visual_predicates": dict(self.pred_counter.most_common(20)),
            },
            "timings_sec": {
                "qwen_load_sec": self.sgg_timings.get("qwen_load_sec", 0.0),
                "qwen_infer_sec": self.sgg_timings.get("qwen_infer_sec", 0.0),
                "export_tables_sec": self.export_tables_sec,
                "siglip_embed_sec": self.siglip_summary.get("siglip_sec", 0.0),
                "total_elapsed_sec": round(time.time() - self.t0_global, 2),
            },
            "samples": [sg for sg in self.scene_graphs if len(sg["relations"]) > 0][:5],
        }
        atomic_write_json(self.out_dir / "STEP2_IMAGE_RELATIONS_RECEIPT.json", receipt)
        return receipt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 2 Only: Extract Visual Relations (SGG) + BBox_union + SigLIP Regions.")
    p.add_argument("--step1-entities-jsonl", type=Path, required=True)
    p.add_argument("--clean-dir", type=Path, required=True)
    p.add_argument("--blob-root", type=Path, required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--subphase", choices=["all", "sgg_only", "export_and_siglip"], default="all")
    p.add_argument("--qwen-model", choices=(QWEN.repo_id,), default=QWEN.repo_id)
    p.add_argument(
        "--quantize-mode",
        choices=["auto", "none", "nf4"],
        default="auto",
        help="auto: tự dùng nf4 4-bit khi VRAM < 20GB (T4) và dùng native bf16 khi VRAM >= 20GB (L4/A100).",
    )
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--shard-size", type=int, default=100)
    p.add_argument("--max-assets", type=int, default=0)
    p.add_argument("--skip-siglip", action="store_true")
    return p.parse_args()


def _inputs(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Đối chiếu revision và giới hạn cùng tập ảnh ở hai bảng."""
    step1_path = args.step1_entities_jsonl.resolve()
    step1_receipt = json.loads(step1_path.with_name("STEP1_IMAGE_ENTITIES_RECEIPT.json").read_text(encoding="utf-8"))
    if (step1_receipt.get("dino_model_rev") != DINO.identity
            or step1_receipt.get("revision_lock_sha256") != LOCK_SHA256
            or step1_receipt.get("image_entities_roi_sha256") != file_sha256(step1_path)):
        raise ValueError("Receipt hoặc dữ liệu ROI không khớp revision đã khóa.")
    step1_rows = load_jsonl(step1_path)
    if any(row.get("dino_model_rev") != DINO.identity for row in step1_rows):
        raise ValueError("Danh sách ROI chứa dữ liệu khác revision Grounding DINO.")
    if not step1_rows:
        raise FileNotFoundError(
            f"Không tìm thấy kết quả Bước 1 tại {args.step1_entities_jsonl}! Hãy chạy Notebook 1 (Extract Entity) trước."
        )

    clean_dir = args.clean_dir.resolve()
    occs_all = load_jsonl(clean_dir / "document_images.jsonl")
    docs_all = load_jsonl(clean_dir / "documents.jsonl")
    doc_rev_map = {d["doc_id"]: str(d.get("source_revision", "")) for d in docs_all}

    if args.max_assets > 0:
        step1_rows = step1_rows[: args.max_assets]
        allowed = {r["asset_id"] for r in step1_rows}
        occs_all = [o for o in occs_all if o["asset_id"] in allowed]
    return step1_rows, occs_all, doc_rev_map


def main() -> None:
    t0 = time.time()
    args = parse_args()

    step1_rows, occs_all, doc_rev_map = _inputs(args)
    gpu_prof = detect_gpu_profile(args.quantize_mode)
    batch_size = args.batch_size if args.batch_size > 0 else gpu_prof["qwen_batch"]

    vrel_map, qwen_rev, cfg_fp, reject_counter, parse_stats, sgg_timings = run_sgg_checkpoints(
        step1_rows=step1_rows,
        blob_root=args.blob_root.resolve(),
        base_ckpt_dir=args.checkpoint_dir.resolve(),
        batch_size=batch_size,
        shard_size=args.shard_size,
        dtype=gpu_prof["dtype"],
        dtype_name=gpu_prof["dtype_name"],
        quantize_resolved=gpu_prof["quantize_resolved"],
        device=gpu_prof["device"],
    )

    if args.subphase == "sgg_only":
        print(json.dumps({"status": "STEP2A_SGG_SHARDS_COMPLETED", "assets": len(vrel_map)}, ensure_ascii=False, indent=2))
        return

    receipt = embed_siglip_and_export(
        step1_rows=step1_rows,
        vrel_map=vrel_map,
        occs_all=occs_all,
        doc_rev_map=doc_rev_map,
        blob_root=args.blob_root.resolve(),
        out_dir=args.output_dir.resolve(),
        siglip_batch=gpu_prof["siglip_batch"],
        skip_siglip=args.skip_siglip,
        device=gpu_prof["device"],
        gpu_prof=gpu_prof,
        qwen_batch_used=batch_size,
        cfg_fp=cfg_fp,
        qwen_rev=qwen_rev,
        reject_counter=reject_counter,
        parse_stats=parse_stats,
        sgg_timings=sgg_timings,
        t0_global=t0,
    )
    print("\n=== HOÀN TẤT BƯỚC 2 (EXTRACT RELATION TRONG HÌNH + G_v) ===", flush=True)
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
