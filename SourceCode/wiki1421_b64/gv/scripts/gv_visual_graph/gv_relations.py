"""Lọc quan hệ theo từ vựng, hình học và giới hạn số cạnh trên từng ảnh."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any

VISUAL_PREDICATE_SYNONYMS: dict[str, str] = {
    "mặc": "mặc",
    "đang_mặc": "mặc",
    "khoác": "mặc",
    "bận": "mặc",
    "wearing": "mặc",
    "wears": "mặc",
    "đội": "đội",
    "đang_đội": "đội",
    "đeo": "đeo",
    "đang_đeo": "đeo",
    "mang": "đeo",
    "cầm": "cầm",
    "đang_cầm": "cầm",
    "cầm_trên_tay": "cầm",
    "nắm": "cầm",
    "giữ": "cầm",
    "holding": "cầm",
    "holds": "cầm",
    "chơi_nhạc_cụ": "chơi_nhạc_cụ",
    "đang_chơi_nhạc_cụ": "chơi_nhạc_cụ",
    "chơi": "chơi_nhạc_cụ",
    "gảy": "chơi_nhạc_cụ",
    "thổi": "chơi_nhạc_cụ",
    "playing": "chơi_nhạc_cụ",
    "gõ": "gõ",
    "đang_gõ": "gõ",
    "đánh": "gõ",
    "đánh_trống": "gõ",
    "chèo": "chèo",
    "đang_chèo": "chèo",
    "lái": "chèo",
    "rowing": "chèo",
    "kéo": "kéo",
    "đang_kéo": "kéo",
    "đẩy": "kéo",
    "rước": "rước",
    "đang_rước": "rước",
    "khiêng": "rước",
    "vác": "rước",
    "carrying": "rước",
    "dâng": "dâng",
    "thắp": "thắp",
    "gói": "chế_biến",
    "nấu": "chế_biến",
    "chế_biến": "chế_biến",
    "dệt": "chế_tác",
    "đan": "chế_tác",
    "nặn": "chế_tác",
    "chế_tác": "chế_tác",
    "biểu_diễn_cùng": "biểu_diễn_cùng",
    "biểu_diễn_cạnh": "biểu_diễn_cạnh",
    "biểu_diễn_trên": "biểu_diễn_trên",
    "biểu_diễn_trước": "đứng_trước",
    "đứng_trước": "đứng_trước",
    "phía_trước": "đứng_trước",
    "nằm_trước": "đứng_trước",
    "in_front_of": "đứng_trước",
    "đứng_sau": "nằm_sau",
    "phía_sau": "nằm_sau",
    "nằm_sau": "nằm_sau",
    "behind": "nằm_sau",
    "đứng_cạnh": "nằm_cạnh",
    "ngồi_cạnh": "nằm_cạnh",
    "bên_cạnh": "nằm_cạnh",
    "nằm_cạnh": "nằm_cạnh",
    "next_to": "nằm_cạnh",
    "beside": "nằm_cạnh",
    "near": "nằm_cạnh",
    "đứng_trên": "đứng_trên",
    "ngồi_trên": "ngồi_trên",
    "riding": "ngồi_trên",
    "sitting_on": "ngồi_trên",
    "đặt_trên": "đặt_trên",
    "bày_trên": "đặt_trên",
    "nằm_trên": "đặt_trên",
    "on": "đặt_trên",
    "on_top_of": "đặt_trên",
    "nằm_dưới": "nằm_dưới",
    "ở_dưới": "nằm_dưới",
    "dưới": "nằm_dưới",
    "under": "nằm_dưới",
    "beneath": "nằm_dưới",
    "treo_trên": "treo_trên",
    "gắn_trên": "treo_trên",
    "hanging_on": "treo_trên",
    "chạm_khắc_trên": "chạm_khắc_trên",
    "trang_trí_trên": "trang_trí_trên",
    "nằm_trong": "nằm_trong",
    "ở_trong": "nằm_trong",
    "bên_trong": "nằm_trong",
    "inside": "nằm_trong",
    "in": "nằm_trong",
    "bao_quanh": "bao_quanh",
    "che_phủ": "che_phủ",
    "nâng_đỡ": "nâng_đỡ",
    "nổi_trên": "nổi_trên",
    "di_chuyển_trên": "di_chuyển_trên",
}

NEGATION_TOKENS: frozenset[str] = frozenset(
    {"không", "khong", "chưa", "chua", "chẳng", "chang", "not", "no", "without", "never", "thiếu", "tránh"}
)

NON_VISUAL_BLACKLIST_SUBSTRINGS: tuple[str, ...] = (
    "năm",
    "thế_kỷ",
    "triều_đại",
    "vua",
    "thờ_phụng",
    "thờ_thần",
    "unesco",
    "công_nhận",
    "di_sản",
    "nguồn_gốc",
    "xuất_xứ",
    "lịch_sử",
    "ý_nghĩa",
    "biểu_tượng",
    "tỉnh",
    "thành_phố",
    "khánh_thành",
    "xây_dựng_vào",
    "sáng_lập",
)

VREL_SYSTEM_PROMPT = (
    "Bạn là bộ trích xuất Đồ thị Cảnh Thị giác (Scene Graph Generation) cho ảnh văn hóa Việt Nam.\n"
    "Chỉ dựa vào bằng chứng nhìn thấy trực tiếp trong ảnh và danh sách đối tượng O1, O2, ... kèm tọa độ chuẩn hóa (x1, y1, x2, y2), "
    "hãy xuất tối đa 8 quan hệ thị giác nhị phân khẳng định, chính xác nhất giữa hai đối tượng khác nhau.\n"
    "QUY TẮC BẮT BUỘC:\n"
    "1. ƯU TIÊN XÉT TƯƠNG TÁC HÀNH ĐỘNG TRƯỚC: Kiểm tra kỹ các cặp người – nhạc cụ, người – trang phục/nón, người – đạo cụ/phương tiện "
    "(mặc, đội, đeo, cầm, chơi_nhạc_cụ, gõ, chèo, kéo, rước, dâng, thắp, chế_biến, chế_tác, biểu_diễn_cùng, biểu_diễn_trên). "
    "Chỉ gán hành động khi nhìn thấy tiếp xúc/thao tác thật; nếu vật chỉ đặt rời bên cạnh thì KHÔNG gán hành động.\n"
    "2. QUAN HỆ KHÔNG GIAN TĨNH (đứng_trước, nằm_sau, nằm_cạnh, ngồi_trên, đứng_trên, đặt_trên, nằm_dưới, treo_trên, chạm_khắc_trên, "
    "trang_trí_trên, nằm_trong, bao_quanh, che_phủ, nâng_đỡ, nổi_trên, di_chuyển_trên): chỉ xuất tối đa 2 cạnh không gian rõ nhất giữa người với người, "
    "KHÔNG liệt kê chuỗi bắc cầu đám đông.\n"
    "3. ĐÚNG KIỂU CHỦ NGỮ – TÂN NGỮ: Chỉ `người` mới được làm chủ ngữ của mặc/đội/đeo/cầm/chơi_nhạc_cụ/gõ/rước; KHÔNG gán `mặc` hay `trang_trí_trên` cho món ăn/người sai nghĩa; KHÔNG sinh câu phủ định.\n"
    "4. Điểm tin cậy là số nguyên từ 5 đến 10 (KHÔNG viết dấu < >, KHÔNG đánh số đầu dòng). Mỗi quan hệ viết trên 1 dòng theo đúng mẫu:\n"
    '("v_rel"|O1|chơi_nhạc_cụ|O2|9)\n'
    '("v_rel"|O3|đặt_trên|O4|8)\n'
    "5. Nếu không có cặp đối tượng nào có quan hệ thị giác rõ ràng, chỉ xuất duy nhất chữ: NONE"
)

LINE_PREFIX_STRIP_RE = re.compile(r"^\s*(?:[-*•]+|\d+[\.\)])\s*")
LINE_VREL_RE = re.compile(
    r"""^\s*\(\s*["']?v_rel["']?\s*\|\s*<?(O\d+)>?\s*\|\s*<?([^|()<>]+?)>?\s*\|\s*<?(O\d+)>?\s*\|\s*<?([+-]?[0-9]+(?:\.[0-9]+)?)>?\s*\)\s*$""",
    re.IGNORECASE,
)

HUMAN_LABELS: frozenset[str] = frozenset({"người", "người biểu diễn / nhân vật"})
PERFORMER_ENTITY_LABELS: frozenset[str] = frozenset({"người", "người biểu diễn / nhân vật", "con rối nước", "đầu lân sư rồng"})
COSTUME_LABELS: frozenset[str] = frozenset({"trang phục truyền thống"})
HEADWEAR_LABELS: frozenset[str] = frozenset({"nón lá", "khăn vấn đầu", "ô lọng truyền thống"})
INSTRUMENT_LABELS: frozenset[str] = frozenset(
    {"nhạc cụ dây dân tộc", "nhạc cụ tre nứa dân tộc", "sáo kèn dân tộc", "trống lễ hội", "cồng chiêng", "nhạc cụ truyền thống"}
)
WEARABLE_ACCESSORY_LABELS: frozenset[str] = (
    COSTUME_LABELS | HEADWEAR_LABELS | INSTRUMENT_LABELS | frozenset({"trang sức cổ truyền", "đèn lồng", "đạo cụ trò chơi dân gian"})
)
HUMAN_AGENT_PREDS: frozenset[str] = frozenset(
    {"mặc", "đội", "đeo", "cầm", "chơi_nhạc_cụ", "gõ", "chèo", "kéo", "rước", "dâng", "thắp", "chế_biến", "chế_tác"}
)
SYMMETRIC_PREDS: frozenset[str] = frozenset({"nằm_cạnh", "biểu_diễn_cùng", "biểu_diễn_cạnh"})
ASYMMETRIC_SPATIAL_PREDS: frozenset[str] = frozenset(
    {"đứng_trước", "nằm_sau", "ngồi_trên", "đứng_trên", "đặt_trên", "nằm_dưới", "treo_trên", "nằm_trong"}
)
ALL_SPATIAL_PREDS: frozenset[str] = ASYMMETRIC_SPATIAL_PREDS | frozenset(
    {"nằm_cạnh", "chạm_khắc_trên", "trang_trí_trên", "bao_quanh", "che_phủ", "nâng_đỡ", "nổi_trên"}
)
CROWD_SPATIAL_PREDS: frozenset[str] = frozenset({"đứng_trước", "nằm_sau", "nằm_cạnh"})


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", (text or "").strip())


def stable_id(prefix: str, *parts: str, length: int = 24) -> str:
    raw = "|".join(nfc(str(p)) for p in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def post_filter_visual_predicate(raw_pred: str) -> tuple[str | None, str]:
    norm = nfc(raw_pred).lower()
    norm = re.sub(r"[\s\-]+", "_", norm).strip("_\"'`.,;:!?()<>")
    if not norm:
        return None, "EMPTY_PREDICATE"

    # 1. Chặn cứng mọi phủ định TRƯỚC TIÊN (tránh biến 'không_cầm' thành 'cầm'!)
    tokens = [t for t in norm.split("_") if t]
    if any(t in NEGATION_TOKENS for t in tokens):
        return None, f"NEGATED_VISUAL_PREDICATE:{norm}"

    # 2. Chặn vị từ phi thị giác / lịch sử / trừu tượng
    for bad in NON_VISUAL_BLACKLIST_SUBSTRINGS:
        if bad in norm:
            return None, f"NON_VISUAL_BLACKLIST:{bad}"

    # 3. CHỈ nhận khớp chính xác trong từ điển vị từ chuẩn & đồng nghĩa đã duyệt (không khớp hậu tố mù!)
    if norm in VISUAL_PREDICATE_SYNONYMS:
        return VISUAL_PREDICATE_SYNONYMS[norm], "OK_EXACT_SYNONYM"

    return None, f"UNRECOGNIZED_NON_WHITELIST:{norm}"


def _box_iou(box_a: list[float], box_b: list[float]) -> float:
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    ab = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = aa + ab - inter
    return inter / denom if denom > 1e-9 else 0.0


def _is_human_obj(obj: dict[str, Any]) -> bool:
    return obj.get("label") in HUMAN_LABELS or obj.get("label_en") == "person"


def validate_semantic_domain_range(sobj: dict[str, Any], pred: str, dobj: dict[str, Any]) -> tuple[bool, str]:
    """Kiểm tra tương thích kiểu Chủ ngữ – Tân ngữ & tọa độ hộp theo Feedback v2 (Mục 3 & 4B)."""
    slbl = sobj["label"]
    dlbl = dobj["label"]
    s_human = _is_human_obj(sobj)
    d_human = _is_human_obj(dobj)
    iou = _box_iou(sobj["bbox_norm"], dobj["bbox_norm"])

    # Chặn cặp hộp bóng ma trùng khít tọa độ (IoU >= 0.88) trừ cặp lồng nhau hợp lệ `người` + `trang phục`
    if iou >= 0.88 and not (s_human and dlbl in COSTUME_LABELS):
        return False, "PHANTOM_DUPLICATE_BOX_ENDPOINT"

    if pred in HUMAN_AGENT_PREDS and not s_human:
        return False, f"DOMAIN_NON_HUMAN_SRC:{pred}"

    if pred == "mặc":
        if dlbl not in COSTUME_LABELS:
            return False, f"RANGE_INVALID_FOR_MAC:{dlbl}"
    if pred == "đội":
        if dlbl not in HEADWEAR_LABELS:
            return False, f"RANGE_INVALID_FOR_DOI:{dlbl}"
        sy1, sy2 = sobj["bbox_norm"][1], sobj["bbox_norm"][3]
        d_cy = 0.5 * (dobj["bbox_norm"][1] + dobj["bbox_norm"][3])
        if (sy2 - sy1) > 0.10 and d_cy > sy1 + 0.68 * (sy2 - sy1):
            return False, "GEOMETRY_INVALID_FOR_DOI_TOO_LOW"
    if pred == "đeo":
        if dlbl not in WEARABLE_ACCESSORY_LABELS or d_human:
            return False, f"RANGE_INVALID_FOR_DEO:{dlbl}"
    if pred in {"chơi_nhạc_cụ", "gõ"}:
        if dlbl not in INSTRUMENT_LABELS:
            return False, f"RANGE_INVALID_FOR_MUSIC:{dlbl}"
    if pred == "cầm":
        if d_human or dlbl in {"mái đao cong", "mái đình chùa", "cổng tam quan", "tháp chùa", "cột gỗ kiến trúc", "sân khấu biểu diễn", "cầu truyền thống", "sân đình lễ hội"}:
            return False, f"RANGE_INVALID_FOR_CAM:{dlbl}"
    return _validate_pair(pred, slbl, dlbl, s_human, d_human)


def _validate_pair(pred: str, slbl: str, dlbl: str, s_human: bool, d_human: bool) -> tuple[bool, str]:
    """Loại quan hệ giữa cặp chủ thể không tương thích."""
    if pred in {"biểu_diễn_cùng", "biểu_diễn_cạnh"}:
        if not ((s_human or slbl in PERFORMER_ENTITY_LABELS) and (d_human or dlbl in PERFORMER_ENTITY_LABELS)):
            return False, f"DOMAIN_RANGE_BIEU_DIEN:{slbl}->{dlbl}"
    if pred in {"đặt_trên", "treo_trên"}:
        if s_human:
            return False, f"HUMAN_CANNOT_BE_PLACED_OR_HUNG:{pred}"
    if pred in {"chạm_khắc_trên", "trang_trí_trên"}:
        if s_human or d_human:
            return False, f"HUMAN_IN_DECORATION_EDGE:{pred}"

    return True, "OK"


def parse_vrel_lines(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Lọc và chuẩn hóa các dòng quan hệ thuộc một ảnh."""
    return _RelationParser(*args, **kwargs).run()


@dataclass
class _RelationParser:
    """Lọc và chuẩn hóa các dòng quan hệ thuộc một ảnh."""

    raw_text: str
    valid_obj_map: dict[str, dict[str, Any]]
    img_w: int
    img_h: int
    model_rev: str
    asset_id: str
    reject_counter: Counter[str]
    parse_stats: Counter[str]

    def run(self) -> list[dict[str, Any]]:
        cleaned = nfc(self.raw_text)
        if not cleaned:
            self.parse_stats["empty_responses"] += 1
            return []

        self.non_empty_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        if len(self.non_empty_lines) == 1 and self.non_empty_lines[0].upper().strip("., ") == "NONE":
            self.parse_stats["images_returned_none"] += 1
            return []

        self.stage1_candidates: list[dict[str, Any]] = []
        self.seen_triples: set[tuple[str, str, str]] = set()

        for line_idx, raw_ln in enumerate(self.non_empty_lines):
            self._candidate(line_idx, raw_ln)
        return self._relations(self._resolve())

    def _candidate(self, line_idx: int, raw_ln: str) -> None:
        ln = LINE_PREFIX_STRIP_RE.sub("", raw_ln).strip()
        if ln.upper().strip("., ") == "NONE":
            return
        m = LINE_VREL_RE.match(ln)
        if m is None:
            is_last_trunc = (line_idx == len(self.non_empty_lines) - 1) and ln.startswith("(") and not ln.endswith(")")
            self.parse_stats["malformed_or_truncated_lines"] += 1
            if is_last_trunc:
                self.parse_stats["truncated_last_lines"] += 1
                self.reject_counter["TRUNCATED_AT_TOKEN_LIMIT"] += 1
            else:
                self.reject_counter["MALFORMED_SYNTAX_LINE"] += 1
            return

        src_lid = m.group(1).upper()
        raw_pred = m.group(2).strip()
        dst_lid = m.group(3).upper()
        try:
            raw_score = float(m.group(4))
        except ValueError:
            self.parse_stats["malformed_or_truncated_lines"] += 1
            self.reject_counter["INVALID_NUMERIC_SCORE"] += 1
            return

        if src_lid == dst_lid or src_lid == "O0" or dst_lid == "O0":
            self.parse_stats["edges_rejected_by_filter"] += 1
            self.reject_counter["SELF_OR_FULLFRAME_ENDPOINT"] += 1
            return
        if src_lid not in self.valid_obj_map or dst_lid not in self.valid_obj_map:
            self.parse_stats["edges_rejected_by_filter"] += 1
            self.reject_counter["UNKNOWN_OBJECT_ID"] += 1
            return

        canon_pred, reason = post_filter_visual_predicate(raw_pred)
        if canon_pred is None:
            self.parse_stats["edges_rejected_by_filter"] += 1
            self.reject_counter[reason] += 1
            return

        if raw_score < 0.0 or raw_score > 10.0:
            self.parse_stats["edges_rejected_by_filter"] += 1
            self.reject_counter["OUT_OF_RANGE_SCORE_0_10"] += 1
            return
        if raw_score < 5.0:
            self.parse_stats["edges_rejected_by_filter"] += 1
            self.reject_counter["LOW_CONFIDENCE_BELOW_5_OF_10"] += 1
            return

        sobj = self.valid_obj_map[src_lid]
        dobj = self.valid_obj_map[dst_lid]

        # Chuẩn hóa `B nằm_sau A` thành `A đứng_trước B` để kiểm tra đồng nhất chiều sâu (Feedback v2 Mục 4C)
        if canon_pred == "nằm_sau":
            src_lid, dst_lid = dst_lid, src_lid
            sobj, dobj = dobj, sobj
            canon_pred = "đứng_trước"

        sem_ok, sem_reason = validate_semantic_domain_range(sobj, canon_pred, dobj)
        if not sem_ok:
            self.parse_stats["edges_rejected_by_filter"] += 1
            self.reject_counter[sem_reason] += 1
            return

        if canon_pred in SYMMETRIC_PREDS and src_lid > dst_lid:
            src_lid, dst_lid = dst_lid, src_lid
            sobj, dobj = dobj, sobj

        triple_key = (src_lid, canon_pred, dst_lid)
        if triple_key in self.seen_triples:
            return
        self.seen_triples.add(triple_key)

        self.stage1_candidates.append(
            {
                "src_lid": src_lid,
                "dst_lid": dst_lid,
                "sobj": sobj,
                "dobj": dobj,
                "predicate": canon_pred,
                "raw_predicate": nfc(raw_pred),
                "score": round(raw_score / 10.0, 4),
            }
        )

    def _resolve(self) -> list[dict[str, Any]]:
        asym_set = {(c["src_lid"], c["predicate"], c["dst_lid"]) for c in self.stage1_candidates if c["predicate"] in ASYMMETRIC_SPATIAL_PREDS}
        contra_keys: set[tuple[str, str, str]] = set()
        for s_id, pr, d_id in asym_set:
            if (d_id, pr, s_id) in asym_set:
                contra_keys.add((s_id, pr, d_id))
                contra_keys.add((d_id, pr, s_id))

        stage2: list[dict[str, Any]] = []
        for c in self.stage1_candidates:
            tk = (c["src_lid"], c["predicate"], c["dst_lid"])
            if tk in contra_keys:
                self.parse_stats["edges_rejected_by_filter"] += 1
                self.reject_counter[f"CONTRADICTORY_OPPOSITE_DIRECTION:{c['predicate']}"] += 1
                continue
            stage2.append(c)

        by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for c in stage2:
            pk = (min(c["src_lid"], c["dst_lid"]), max(c["src_lid"], c["dst_lid"]))
            by_pair.setdefault(pk, []).append(c)

        stage3: list[dict[str, Any]] = []
        for _, clist in by_pair.items():
            actions = sorted([c for c in clist if c["predicate"] not in ALL_SPATIAL_PREDS], key=lambda x: x["score"], reverse=True)
            spatials = sorted([c for c in clist if c["predicate"] in ALL_SPATIAL_PREDS], key=lambda x: x["score"], reverse=True)
            if actions:
                for kept_act in actions[:2]:
                    stage3.append(kept_act)
                for _extra_act in actions[2:]:
                    self.parse_stats["edges_rejected_by_filter"] += 1
                    self.reject_counter["EXCESS_ACTION_SAME_PAIR"] += 1
                for _sp in spatials:
                    self.parse_stats["edges_rejected_by_filter"] += 1
                    self.reject_counter["REDUNDANT_SPATIAL_ON_ACTION_PAIR"] += 1
            elif spatials:
                stage3.append(spatials[0])
                for _extra_sp in spatials[1:]:
                    self.parse_stats["edges_rejected_by_filter"] += 1
                    self.reject_counter["MULTIPLE_SPATIAL_SAME_PAIR"] += 1

        stage3.sort(key=lambda c: (0 if c["predicate"] not in ALL_SPATIAL_PREDS else 1, -c["score"]))
        return stage3

    def _relations(self, stage3: list[dict[str, Any]]) -> list[dict[str, Any]]:
        parsed_rels: list[dict[str, Any]] = []
        hh_spatial_cnt = 0

        for c in stage3:
            sobj, dobj = c["sobj"], c["dobj"]
            canon_pred = c["predicate"]
            if _is_human_obj(sobj) and _is_human_obj(dobj) and canon_pred in CROWD_SPATIAL_PREDS:
                if hh_spatial_cnt >= 2:
                    self.parse_stats["edges_rejected_by_filter"] += 1
                    self.reject_counter["CROWD_HUMAN_SPATIAL_CAP_GT_2"] += 1
                    continue
                hh_spatial_cnt += 1

            src_lid, dst_lid = c["src_lid"], c["dst_lid"]
            union, upx = self._union(sobj, dobj)

            vr_lid = f"VR{len(parsed_rels) + 1}"
            asset_vrel_id = stable_id("vrel_ast", self.asset_id, src_lid, canon_pred, dst_lid)
            parsed_rels.append(
                {
                    "local_id": vr_lid,
                    "asset_vrel_id": asset_vrel_id,
                    "src_local_id": src_lid,
                    "dst_local_id": dst_lid,
                    "src_asset_object_id": sobj["asset_object_id"],
                    "dst_asset_object_id": dobj["asset_object_id"],
                    "predicate": canon_pred,
                    "raw_predicate": c["raw_predicate"],
                    "score": c["score"],
                    "union_bbox_pixel": upx,
                    "union_bbox_norm": union,
                    "model_rev": self.model_rev,
                }
            )
            self.parse_stats["edges_kept"] += 1
            if len(parsed_rels) >= 8:
                break

        return parsed_rels

    def _union(self, sobj: dict[str, Any], dobj: dict[str, Any]) -> tuple[list[float], list[int]]:
        """Giữ ít nhất một pixel ở mỗi chiều sau khi làm tròn."""
        sx1, sy1, sx2, sy2 = sobj["bbox_norm"]
        dx1, dy1, dx2, dy2 = dobj["bbox_norm"]
        ux1, uy1, ux2, uy2 = (
            round(min(sx1, dx1), 6),
            round(min(sy1, dy1), 6),
            round(max(sx2, dx2), 6),
            round(max(sy2, dy2), 6),
        )
        upx = [
            max(0, min(self.img_w - 1, int(round(ux1 * self.img_w)))),
            max(0, min(self.img_h - 1, int(round(uy1 * self.img_h)))),
            max(1, min(self.img_w, int(round(ux2 * self.img_w)))),
            max(1, min(self.img_h, int(round(uy2 * self.img_h)))),
        ]
        if upx[2] <= upx[0]:
            upx[2] = min(self.img_w, upx[0] + 1)
        if upx[3] <= upx[1]:
            upx[3] = min(self.img_h, upx[1] + 1)

        return [ux1, uy1, ux2, uy2], upx
