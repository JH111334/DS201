"""Đối chiếu adapter và training protocol trong plan Confirm96."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .experiments import file_sha256, require, text_sha256, valid_sha

JsonObject = dict[str, Any]


def load_json(path: Path) -> JsonObject:
    """Đọc object JSON với thông báo lỗi nêu đúng file."""
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(value, dict), f"Cần object JSON: {path}")
    return value


def checked_tuning_cohorts(args: argparse.Namespace, actual: JsonObject, actual_sha: str) -> str:
    """TUNE chỉ được thêm cohort độc lập vào bản đã khóa dùng cho P0."""
    base_path = getattr(args, "design_cohorts", None)
    if args.phase != "TUNE":
        require(base_path is None, "Design cohorts chỉ dùng khi thêm DEV_TUNE96")
        return actual_sha
    require(base_path is not None, "TUNE cần cohort thiết kế gốc")
    baseline = load_json(base_path)
    roles = dict(actual["cohorts"])
    require(len(roles.pop("DEV_TUNE96", [])) == 96, "Thiếu 96 câu tuning đã khóa")
    require(actual | {"cohorts": roles} == baseline, "TUNE sửa cohort đã dùng để khóa P0")
    return file_sha256(base_path)


def check_selected_checkpoint(args: argparse.Namespace, protocol_path: Path) -> None:
    """Chỉ mở Confirm96 cho adapter scale đã khóa trên tuning độc lập."""
    policy = load_json(protocol_path).get("continuation_proposal", {}).get("v3_pilot", {})
    decision_path = getattr(args, "tuning_lock", None)
    if policy.get("mode") != "SCALE" or args.phase == "TUNE":
        require(decision_path is None, "Receipt chọn checkpoint chỉ dùng cho CONFIRM của scale")
        return
    require(decision_path is not None, "Confirm96 cần checkpoint đã chọn trên DEV_TUNE96")
    decision = load_json(decision_path)
    selected = decision.get("selected", {})
    require(decision.get("status") == "ADAPTER_FROZEN_ON_DEV_TUNE96" and decision.get("role") == "DEV_TUNE96"
            and decision.get("training_protocol_sha256") == file_sha256(protocol_path)
            and selected.get("adapter_sha256") == args.adapter_b_sha256
            and selected.get("adapter_config_sha256") == args.adapter_b_config_sha256
            and selected.get("train_receipt_sha256") == file_sha256(args.adapter_b_receipt)
            and all(valid_sha(selected.get(key)) for key in ("tuning_plan_sha256", "tuning_scores_sha256")),
            "Checkpoint hoặc provenance tuning không khớp Confirm96")


def confirmation_training_protocol(args: argparse.Namespace) -> Path:
    """Giữ receipt khóa prompt v1 khi child dùng proposal V3 cùng hợp đồng đánh giá."""
    child_path = getattr(args, "training_protocol", None)
    if child_path is None:
        return args.protocol
    require(args.phase in {"CONFIRM", "TUNE"}, "Training protocol chỉ đi cùng plan CONFIRM/TUNE")
    parent, child = load_json(args.protocol), load_json(child_path)
    changed = {key for key in parent.keys() | child.keys() if parent.get(key) != child.get(key)}
    changed_h1 = {key for key in parent["h1_native"].keys() | child["h1_native"].keys()
                  if parent["h1_native"].get(key) != child["h1_native"].get(key)}
    require(child.get("protocol_id") in {"ds201-culturalpangea-rag-continuation-v3", "ds201-culturalpangea-rag-supervision-scale-v1"}
            and child.get("continuation_proposal", {}).get("v3_pilot") is not None
            and changed <= {"protocol_id", "h1_native", "execution_status", "continuation_proposal"}
            and changed_h1 <= {"revision", "index_sha256", "row_map_sha256", "filter_sha256"}
            and all(parent["h1_native"].get(key) is None for key in changed_h1),
            "V3 thay đổi nguyên tắc đánh giá đã khóa")
    evidence_receipt = load_json(args.h1_receipt)["index_identity"]
    require(all(child["h1_native"].get(key) == evidence_receipt["encoder_revision" if key == "revision" else key]
                for key in changed_h1), "H1 V3 lệch index của Confirm96")
    return child_path


def training_receipts(
    args: argparse.Namespace, pins: JsonObject, prompt: str
) -> dict[str, str]:
    """Ghim continuation đã chạy và kiểm cặp B/C giữ cùng dữ liệu."""
    if args.phase not in {"CONFIRM", "TUNE"}:
        require(getattr(args, "training_protocol", None) is None, "Training protocol chỉ đi cùng plan CONFIRM/TUNE")
        return {}
    training_protocol = confirmation_training_protocol(args)
    check_selected_checkpoint(args, training_protocol)
    paths = {"rag": (args.adapter_b_receipt, args.adapter_b_sha256)}
    if args.control:
        paths["closed"] = (args.adapter_c_receipt, args.adapter_c_sha256)
    identities, hashes = {}, {}
    for arm, (path, child) in paths.items():
        require(path is not None, f"Thiếu train receipt của {arm}")
        receipt = load_json(path)
        identity = receipt["identity"]
        require(
            receipt.get("status") == "TRAINED" and receipt.get("child_adapter_sha256") == child,
            f"Sai output adapter cần xác nhận: {arm}",
        )
        require(
            identity.get("arm") == arm
            and identity.get("prompt_sha256") == text_sha256(prompt)
            and identity.get("protocol_sha256") == file_sha256(training_protocol)
            and identity["artifacts"].get("parent_weights") == pins["adapter_model_sha256"]
            and identity["artifacts"].get("parent_config") == pins["adapter_config_sha256"],
            f"Prompt, mô hình cha hoặc config huấn luyện khác plan: {arm}",
        )
        require(
            type(identity.get("optimizer_steps")) is int
            and 0 < identity["optimizer_steps"] == receipt.get("optimizer_updates"),
            f"Receipt không xác nhận số bước đã duyệt: {arm}",
        )
        identities[arm], hashes[arm] = identity, file_sha256(path)
    if args.control:
        a, b = identities["rag"], identities["closed"]
        require(
            all(
                a.get(key) is not None and a[key] == b.get(key)
                for key in (
                    "model",
                    "source_sha256",
                    "seed",
                    "rows",
                    "mixture",
                    "optimizer_steps",
                    "training_arguments",
                )
            )
            and all(
                a["artifacts"].get(key) and a["artifacts"][key] == b["artifacts"].get(key)
                for key in ("training_rows", "train_manifest", "train_answers")
            ),
            "Closed control khác rows, đáp án, seed hoặc optimizer recipe",
        )
    return hashes
