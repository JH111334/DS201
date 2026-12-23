"""Lập plan và chấm các đối chứng CulturalPangea Dev bằng CPU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

from ds201_temporal_learning.ServiceAdapters.wiki1421_device import is_rtx_pro_6000
from ds201_temporal_learning.vqa.a2_experiment_scores import (
    SCORES_SCHEMA,
    attach_metrics,
    compare_arms,
    fit_gate,
    gate_choice,
    gate_features,
    open_a2_scorer,
    question_slice_metrics,
    read_run,
    score_run,
)
from ds201_temporal_learning.vqa.experiments import (
    PLAN_SCHEMA,
    ROLE_CAPS,
    ROLES,
    RUN_SCHEMA,
    STAGE2_PHASES,
    arm_cache_key,
    arms_for,
    file_sha256,
    fingerprint,
    indexed,
    json_bytes,
    limit_packet,
    load_arm_packets,
    normalize_roles,
    read_jsonl,
    require,
    scope_score,
    text_sha256,
    valid_sha,
    validate_plan,
)
from ds201_temporal_learning.vqa.oracle import (
    oracle_packets,
    review_cases,
    supports_rendered_intact,
)
from ds201_temporal_learning.vqa.pangea_cohorts import question_stratum

ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict[str, Any]:
    """Đọc object JSON với thông báo lỗi nêu đúng file."""
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(value, dict), f"Cần object JSON: {path}")
    return value


def write_new_json(path: Path, value: Any) -> None:
    """Chỉ tạo file mới, giữ nguyên các biên nhận đã có."""
    with path.open("xb") as stream:
        stream.write(json_bytes(value))


def stage2_inputs(
    folder: Path,
    args: argparse.Namespace,
    source_ids: list[str],
    h1: dict,
    *,
    role: str = "DEV_A96",
) -> tuple[str, dict[str, dict]]:
    """Kiểm receipt, shortlist và packet của từng nhánh Stage 2."""
    receipt = folder / "receipt.json"
    value = load_json(receipt)
    require(
        value.get("schema_version") == "ds201-wiki1421-stage2-v1"
        and value.get("scope") == "STAGE2_DERIVED_DEV_PACKETS"
        and value.get("status") == "RUN_COMPLETE"
        and value.get("role") == role
        and value.get("ablation") == "none"
        and value.get("routing_policy_sha256") is None
        and value.get("k") == args.k
        and value.get("queries") == len(source_ids)
        and value.get("h1_receipt_sha256") == file_sha256(args.h1_receipt)
        and value.get("rankings_sha256") == file_sha256(args.rankings)
        and value.get("cohorts_sha256") == file_sha256(args.cohorts),
        "Receipt Stage 2 sai cấu hình, scope hoặc lineage H1",
    )
    packets = {}
    for name in ("B0", "B1", "B2", "B3"):
        path = folder / f"{name}.jsonl"
        require(file_sha256(path) == value["artifacts_sha256"][path.name], f"SHA sai: {name}")
        by_id = indexed(read_jsonl(path))
        require(list(by_id) == source_ids, "Stage 2 khác tập hoặc thứ tự cohort")
        depth = 0 if name == "B0" else args.k
        for uid, packet in by_id.items():
            require(
                packet == limit_packet(packet, depth)
                and packet["candidate_doc_ids"] == h1[uid]["candidate_doc_ids"],
                "Packet Stage 2 đổi shortlist hoặc vượt K",
            )
            if name in ("B0", "B1"):
                require(packet == limit_packet(h1[uid], depth), "Đối chứng Stage 2 khác H1")
        packets[name] = by_id
    return file_sha256(receipt), packets


def b64_guard_inputs(
    args: argparse.Namespace,
    source_ids: list[str],
    h1: dict,
    legacy: dict[str, dict],
) -> tuple[str, dict]:
    """Chỉ thêm B4 khi guard thay B3 bằng đúng gói B2 của lượt cùng lineage."""
    original = load_json(args.stage2_run / "receipt.json")
    guard = load_json(args.stage2_guard_run / "receipt.json")
    require(
        original.get("graph_selection") is None
        and guard.get("graph_selection", {}).get("policy") == "stronger_scoped_anchor"
        and all(
            valid_sha(guard["graph_selection"].get(k))
            for k in ("config_sha256", "gv_receipt_sha256")
        ),
        "B64 cần Graph gốc và Graph guard đã ghim config",
    )
    for key in (
        "index_identity",
        "graph_zip_sha256",
        "config_sha256",
        "mapping_sha256",
        "vector_cache_receipt_sha256",
        "renderer_sha256",
        "tokenizer_identity_sha256",
    ):
        require(key in original and original[key] == guard.get(key), f"B64 lệch lineage {key}")
    digest, derived = stage2_inputs(args.stage2_guard_run, args, source_ids, h1, role="DEV_B64")
    require(
        all(derived[arm] == legacy[arm] for arm in ("B0", "B1", "B2"))
        and all(derived["B3"][qid] in (legacy["B2"][qid], legacy["B3"][qid]) for qid in source_ids),
        "Graph guard đổi đối chứng hoặc xuất đoạn ngoài hai packet đã kiểm",
    )
    return digest, derived["B3"]


def baseline_pins(config: dict[str, Any]) -> dict[str, Any]:
    """Chuẩn hóa các pin của protocol; kiểm Pangea parent riêng với Qwen."""
    pins = config.get("reference_pins", config)
    mandatory = (
        "runner_sha256",
        "backend_sha256",
        "scorer_sha256",
        "queries_sha256",
        "splits_sha256",
        "answer_refs_sha256",
        "adapter_model_sha256",
        "adapter_config_sha256",
    )
    require(all(valid_sha(pins.get(name)) for name in mandatory), "Protocol thiếu pin Pangea/A2")
    require(
        isinstance(pins.get("a2_revision"), str) and len(pins["a2_revision"]) == 40,
        "Protocol thiếu revision A2",
    )
    return {key: pins[key] for key in (*mandatory, "a2_revision")}


def load_dev_roles(path: Path) -> dict[str, Any]:
    """Đọc đúng cohort manifest và chuẩn hóa split đã xác nhận từ producer."""
    cohort = load_json(path)
    require(cohort.get("schema_version") == "ds201-pangea-rag-cohorts-v1", "Sai schema cohorts")
    raw = cohort["cohorts"]
    roles = normalize_roles(
        {
            role: [dict(row, split=row.get("split", "validation")) for row in raw[role]]
            for role in ROLES.values()
        }
    )
    return roles


def read_plan(path: Path) -> tuple[dict[str, Any], list[str]]:
    """Đọc plan và kiểm schema, các pin, thứ tự và ma trận trước khi dùng."""
    plan = load_json(path)
    return plan, validate_plan(plan)


def h1_receipt(
    args: argparse.Namespace, role: str, cohorts_sha: str, expected_count: int
) -> dict[str, Any]:
    """Xác minh packet/ranking đến từ cùng lượt H1 query-only đã ghim."""
    receipt = load_json(args.h1_receipt)
    require(
        receipt.get("scope") == "H1_NATIVE_QUERY_ONLY" and receipt.get("status") == "RUN_COMPLETE",
        "H1 chưa có lượt retrieval native hoàn chỉnh",
    )
    expected_role = "DEV_A96" if role == "DEV_PROMPT32" else role
    require(
        receipt.get("role") == expected_role and receipt.get("cohorts_sha256") == cohorts_sha,
        "H1 receipt thuộc cohort hoặc role khác",
    )
    require(receipt.get("queries") == expected_count, "Sai số query trong H1 receipt")
    checksums = receipt["artifacts_sha256"]
    require(
        checksums.get("evidence.jsonl") == file_sha256(args.evidence)
        and checksums.get("rankings.jsonl") == file_sha256(args.rankings),
        "Rankings/evidence không khớp cùng H1 receipt",
    )
    require(valid_sha(receipt.get("source_receipt_sha256")), "Thiếu source receipt H1")
    identity = receipt["index_identity"]
    require(
        all(
            valid_sha(identity.get(key))
            for key in ("corpus_sha256", "index_sha256", "row_map_sha256", "filter_sha256")
        ),
        "Thiếu cache pin H1",
    )
    revision = identity.get("encoder_revision")
    require(
        isinstance(revision, str)
        and len(revision) == 40
        and all(char in "0123456789abcdef" for char in revision),
        "Encoder H1 thiếu immutable revision",
    )
    return identity


def training_receipts(
    args: argparse.Namespace, pins: dict[str, Any], prompt: str
) -> dict[str, str]:
    """Ghim continuation đã chạy và kiểm cặp B/C giữ cùng dữ liệu."""
    if args.phase != "CONFIRM":
        return {}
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
            and identity.get("protocol_sha256") == file_sha256(args.protocol)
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


def _runtime_plan(args: argparse.Namespace) -> tuple[Any, Any, Any, dict[str, str]]:
    """Xác nhận phiên bản bộ sinh và hai prompt trước khi ghép dữ liệu."""
    config, runtime = load_json(args.protocol), load_json(args.runtime)
    pins = baseline_pins(config)
    require(
        runtime.get("generator") == "culturalpangea"
        and runtime.get("dtype") == "float16"
        and runtime.get("max_new_tokens") == 128
        and runtime.get("do_sample") is False,
        "Runtime không khớp CulturalPangea greedy FP16/128",
    )
    require(
        runtime.get("runner_sha256") == pins["runner_sha256"]
        and runtime.get("backend_sha256") == pins["backend_sha256"],
        "Runtime dùng native pin khác",
    )
    require(
        isinstance(runtime.get("packages"), dict) and valid_sha(runtime.get("inference_sha256")),
        "Thiếu pin môi trường và wrapper inference",
    )
    prompt_config = config["prompt"]
    prompts = {
        "P0": prompt_config["p0"],
        "P1": prompt_config.get("p1", prompt_config.get("p1_proposed")),
    }
    require(all(isinstance(text, str) and text.strip() for text in prompts.values()), "Thiếu P0/P1")
    return config, runtime, pins, prompts


def _cohort_inputs(
    args: argparse.Namespace, config: Any, pins: Any,
) -> tuple[str, Any, list[str], str, Any, Any, Any]:
    """Đối chiếu danh sách truy vấn với thứ tự packet và xếp hạng H1."""
    role = ROLES[args.phase]
    roles = load_dev_roles(args.cohorts)
    rows = roles[role]
    ids = [row["query_id"] for row in rows]
    require(len(ids) == ROLE_CAPS[role], f"Cohort {role} chưa đủ kích thước đã khóa")
    cohort_meta = load_json(args.cohorts)
    cohort_pins = cohort_meta.get("input_sha256", {})
    require(
        cohort_pins.get("queries") == pins["queries_sha256"]
        and cohort_pins.get("splits") == pins["splits_sha256"],
        "Cohort chưa xác minh queries/splits từ A2 đã khóa",
    )
    role_sha = file_sha256(args.cohorts)
    h1_role = "DEV_A96" if role == "DEV_PROMPT32" else role
    source_ids = [row["query_id"] for row in roles[h1_role]]
    index_identity = h1_receipt(args, role, role_sha, len(source_ids))
    pins_config = config.get("reference_pins", config)
    expected_corpus = pins_config.get("corpus_sha256", pins_config.get("wiki1421_corpus_sha256"))
    require(index_identity["corpus_sha256"] == expected_corpus, "Corpus H1 khác với protocol")
    packets = indexed(read_jsonl(args.evidence))
    ranking_ids = list(indexed(read_jsonl(args.rankings)))
    require(
        list(packets) == source_ids and ranking_ids == source_ids,
        "H1 rankings/evidence khác tập hoặc thứ tự cohort",
    )
    return role, rows, ids, role_sha, source_ids, index_identity, packets


def _phase_inputs(
    *, args: argparse.Namespace, packets: Any, role: str, role_sha: str, source_ids: Any,
) -> tuple[Any, Any, str | None, Any, str | None]:
    """Kiểm tra policy và các nguồn bằng chứng riêng của từng pha."""
    policy = load_json(args.policy) if args.policy else None
    direct_comparison = args.phase in ("A", *STAGE2_PHASES)
    if not direct_comparison:
        require(
            policy and policy["source"]["roles_sha256"] == role_sha,
            "Cần policy từ EXP-A cùng cohorts",
        )
        require(args.k == policy["k_star"], "K* khác policy đã đóng băng")
    require(not direct_comparison or policy is None, "Pha này dùng đối chứng trực tiếp")
    stage2 = getattr(args, "stage2_run", None)
    require((args.phase in STAGE2_PHASES) == (stage2 is not None), "Sai phạm vi input Stage 2")
    stage2_sha, stage2_packets = (
        stage2_inputs(stage2, args, source_ids, packets, role=role) if stage2 else (None, {})
    )
    guard = getattr(args, "stage2_guard_run", None)
    require((args.phase == "STAGE2_B64") == (guard is not None), "Sai phạm vi guard B64")
    stage2_guard_sha = None
    if guard:
        stage2_guard_sha, stage2_packets["B4"] = b64_guard_inputs(
            args,
            source_ids,
            packets,
            stage2_packets,
        )
    return policy, stage2, stage2_sha, stage2_packets, stage2_guard_sha


class _ArmAdapters(NamedTuple):
    """Ghép từng nhánh với hai mã băm của trọng số và cấu hình."""

    specs: list[Any]
    weights: dict[str, str | None]
    configs: dict[str, str | None]


def _arm_adapters(args: argparse.Namespace, pins: dict[str, str]) -> _ArmAdapters:
    """Kiểm tra tính đầy đủ và độc lập của các adapter."""
    arm_specs = arms_for(args.phase, args.k, args.prompt, args.control)
    adapter_pins = {
        "A": pins["adapter_model_sha256"],
        "B": args.adapter_b_sha256,
        "C": args.adapter_c_sha256,
    }
    adapter_config_pins = {
        "A": pins["adapter_config_sha256"],
        "B": args.adapter_b_config_sha256,
        "C": args.adapter_c_config_sha256,
    }
    require(
        all(
            valid_sha(pins_by_arm[arm.adapter])
            for pins_by_arm in (adapter_pins, adapter_config_pins)
            for arm in arm_specs
        ),
        "Thiếu digest config/weights của từng adapter",
    )
    if args.phase == "CONFIRM":
        selected = [
            adapter_pins[key]
            for key in ("A", "B", "C")
            if any(arm.adapter == key for arm in arm_specs)
        ]
        require(len(set(selected)) == len(selected), "Các adapter confirmation phải riêng biệt")
    return _ArmAdapters(arm_specs, adapter_pins, adapter_config_pins)


def _selected_prompt(args: argparse.Namespace, common: dict[str, str], prompts: dict[str, str]) -> Any:
    """Đối chiếu prompt đã chọn với kế hoạch xác nhận."""
    selection_sha = None
    if args.phase == "CONFIRM":
        require(args.prompt_selection is not None, "CONFIRM cần kết quả khóa prompt từ EXP-P")
        selection = load_json(args.prompt_selection)
        require(
            selection.get("status") == "PROMPT_FROZEN"
            and selection.get("k_star") == args.k
            and selection.get("selected_prompt") == args.prompt
            and selection.get("prompt_sha256") == text_sha256(prompts[args.prompt])
            and selection.get("policy_sha256") == file_sha256(args.policy)
            and all(
                selection["source"][key] == value
                for key, value in common.items()
                if key != "queries_sha256"
            ),
            "Prompt freeze không khớp plan CONFIRM",
        )
        selection_sha = file_sha256(args.prompt_selection)
    return selection_sha


def _publish_plan(
    *, adapters: _ArmAdapters, args: argparse.Namespace, ids: list[str], packets: Any,
    plan: Any, stage2: Any, stage2_packets: Any,
) -> None:
    """Ghi packet và kế hoạch vào cùng thư mục tạm trước khi công bố."""
    arm_specs, adapter_pins, adapter_config_pins = adapters
    require(not args.out.exists(), "Cần thư mục plan mới")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as directory:
        temp = Path(directory) / "plan"
        temp.mkdir()
        packet_hashes = {}
        for depth in sorted({arm.k for arm in arm_specs}) if not stage2 else ():
            target = temp / f"packets-K{depth}.jsonl"
            target.write_bytes(
                b"".join(json_bytes(limit_packet(packets[qid], depth)) for qid in ids)
            )
            packet_hashes[depth] = file_sha256(target)
        arms = []
        for arm in arm_specs:
            row = {
                "name": arm.name,
                "adapter": arm.adapter,
                "k": arm.k,
                "prompt": arm.prompt,
                "adapter_sha256": adapter_pins[arm.adapter],
                "adapter_config_sha256": adapter_config_pins[arm.adapter],
                "prompt_sha256": text_sha256(plan["prompts"][arm.prompt]),
            }
            if stage2:
                row["packet_file"] = f"{arm.name}.jsonl"
                target = temp / row["packet_file"]
                target.write_bytes(
                    b"".join(json_bytes(stage2_packets[arm.name][qid]) for qid in ids)
                )
                row["packets_sha256"] = file_sha256(target)
            else:
                row["packets_sha256"] = packet_hashes[arm.k]
            row["cache_key"] = arm_cache_key(plan["identity"], row)
            arms.append(row)
        plan["arms"] = arms
        validate_plan(plan)
        write_new_json(temp / "plan.json", plan)
        require(not args.out.exists(), "Thư mục plan đã xuất hiện")
        temp.rename(args.out)


def make_plan(args: argparse.Namespace) -> None:
    """Phát hành packet cho từng K và plan Dev bất biến."""
    config, runtime, pins, prompts = _runtime_plan(args)
    role, rows, ids, role_sha, source_ids, index_identity, packets = _cohort_inputs(args, config, pins)
    policy, stage2, stage2_sha, stage2_packets, stage2_guard_sha = _phase_inputs(
        args=args, packets=packets, role=role, role_sha=role_sha, source_ids=source_ids,
    )
    adapters = _arm_adapters(args, pins)
    common = {
        "baseline_pins_sha256": fingerprint(pins),
        "protocol_sha256": file_sha256(args.protocol),
        "runtime_sha256": fingerprint(runtime),
        "queries_sha256": fingerprint(rows),
        "roles_sha256": role_sha,
        "index_identity_sha256": fingerprint(index_identity),
    }
    if stage2_sha:
        common["stage2_receipt_sha256"] = stage2_sha
    if stage2_guard_sha:
        common["stage2_guard_receipt_sha256"] = stage2_guard_sha
    if policy:
        require(
            all(
                policy["source"][key] == common[key]
                for key in (
                    "protocol_sha256",
                    "baseline_pins_sha256",
                    "runtime_sha256",
                    "index_identity_sha256",
                )
            ),
            "Policy dùng protocol/runtime/H1 khác",
        )
    selection_sha = _selected_prompt(args, common, prompts)
    receipts = training_receipts(args, pins, prompts[args.prompt])
    plan = {
        "schema_version": PLAN_SCHEMA,
        "split": "validation",
        "phase": args.phase,
        "role": role,
        "queries": rows,
        "identity": common,
        "baseline_pins": pins,
        "runtime": runtime,
        "prompts": prompts,
        "k_star": args.k,
        "selected_prompt": args.prompt,
        "include_control": args.control,
        "index_identity": index_identity,
        "h1_receipt_sha256": file_sha256(args.h1_receipt),
        "evidence_source_sha256": file_sha256(args.evidence),
        "rankings_sha256": file_sha256(args.rankings),
        "policy_sha256": file_sha256(args.policy) if args.policy else None,
        "prompt_selection_sha256": selection_sha,
        "training_receipts_sha256": receipts,
        "generation_calls_max": len(ids) * len(adapters.specs),
        "new_p1_calls_max": len(ids) * 2 if args.phase == "P" else 0,
    }
    if stage2_sha:
        plan["stage2_receipt_sha256"] = stage2_sha
    if stage2_guard_sha:
        plan["stage2_guard_receipt_sha256"] = stage2_guard_sha
    _publish_plan(
        adapters=adapters, args=args, ids=ids, packets=packets, plan=plan, stage2=stage2,
        stage2_packets=stage2_packets,
    )
    print(args.out / "plan.json")


def read_scores(path: Path, plan_path: Path, plan: dict[str, Any]) -> dict[str, Any]:
    """Ràng buộc bảng điểm với đúng plan và từng receipt arm."""
    value = load_json(path)
    require(
        value.get("schema_version") == SCORES_SCHEMA
        and value.get("plan_sha256") == file_sha256(plan_path),
        "Scores không thuộc plan",
    )
    require(value.get("scores_sha256") == fingerprint(value["scores"]), "Scores sai hash")
    require(set(value["scores"]) == {arm["name"] for arm in plan["arms"]}, "Scores thiếu/thừa arm")
    return value["scores"]


def _score_arms(
    *, all_scores: Any, args: argparse.Namespace, ids: list[str], oracle_complete: Any,
    plan: Any, refs: Any, scorer: Any, summaries: Any,
) -> None:
    """Kiểm tra nguồn bằng chứng đã hiển thị trước khi chấm từng nhánh."""
    for arm in plan["arms"]:
        name = arm["name"]
        folder = args.runs / name
        path = folder / "predictions.jsonl"
        receipt_path = folder / "receipt.json"
        raw = read_run(path, receipt_path, arm, ids)
        if plan["phase"] in STAGE2_PHASES:
            require(
                is_rtx_pro_6000(load_json(receipt_path).get("gpu")),
                f"Receipt {name} thiếu thiết bị RTX PRO 6000",
            )
        if plan["phase"] == "ORACLE" and name == "K0":
            review = plan["oracle_provenance"]
            receipt = load_json(receipt_path)
            require(
                receipt.get("generation_calls") == 0
                and file_sha256(path) == review["closed_subset_predictions_sha256"]
                and receipt.get("reused_receipt_sha256") == review["closed_receipt_sha256"]
                and receipt.get("reused_predictions_sha256")
                == review["closed_source_predictions_sha256"],
                "Oracle Closed phải dùng đúng tập con cache của EXP-A",
            )
        packets = load_arm_packets(args.plan.parent, arm, ids)
        for row, packet in zip(raw, packets, strict=True):
            selected = row.get("input_unit_ids")
            original = [passage["unit_id"] for passage in packet["passages"]]
            require(
                isinstance(selected, list) and selected == original[: len(selected)],
                "Rendered evidence không phải prefix của packet",
            )
            require(
                row.get("candidate_doc_ids") == packet["candidate_doc_ids"],
                "Thứ tự candidate documents thay đổi lúc chạy",
            )
            if (
                plan["phase"] == "ORACLE"
                and name == "ORACLE"
                and supports_rendered_intact(row, packet)
            ):
                oracle_complete.append(row["query_id"])
        all_scores[name], summaries[name] = score_run(scorer, path, raw, ids, refs)


def evaluate(args: argparse.Namespace) -> None:
    """Gọi scorer A2 gốc, tính paired bootstrap và xuất kết quả Dev."""
    plan, ids = read_plan(args.plan)
    scorer, refs = open_a2_scorer(
        args.scorer, plan["baseline_pins"], args.inference, args.evaluator, ids
    )
    all_scores, summaries = {}, {}
    oracle_complete = []
    _score_arms(
        all_scores=all_scores, args=args, ids=ids, oracle_complete=oracle_complete, plan=plan,
        refs=refs, scorer=scorer, summaries=summaries,
    )
    groups = {row["query_id"]: row["image_group_id"] for row in plan["queries"]}
    original_queries = indexed(read_jsonl(args.inference / "queries.jsonl"))
    strata = {qid: question_stratum(original_queries[qid]) for qid in ids}
    compared = compare_arms(plan["phase"], all_scores, groups, 10_000)
    output = {
        "schema_version": SCORES_SCHEMA,
        "plan_sha256": file_sha256(args.plan),
        "score_sources": plan["baseline_pins"],
        "phase": plan["phase"],
        "scores": all_scores,
        "scores_sha256": fingerprint(all_scores),
        "summaries": summaries,
        "contrasts": compared,
        "question_strata": strata,
        "question_strata_sha256": fingerprint(strata),
    }
    if plan["phase"] != "ORACLE":
        output["question_type_slices"] = question_slice_metrics(
            plan["phase"], all_scores, groups, strata
        )
    if plan["phase"] == "CONFIRM":
        ci = compared["B0-A0"]["token_f1"]["ci95"]
        output["closed_retention_lower_bound_over_minus_0_005"] = (
            None if ci is None else ci[0] > -0.005
        )
    if plan["phase"] == "ORACLE":
        output["diagnostic_only"] = True
        output["raw_rendered_packet_contrasts"] = output.pop("contrasts")
        surviving_scores = {
            name: {qid: values[qid] for qid in oracle_complete}
            for name, values in all_scores.items()
        }
        output["reviewed_support_rendering"] = {
            "complete_ids": oracle_complete,
            "complete_n": len(oracle_complete),
            "total_n": len(ids),
            "truncated_or_unverified_ids": [qid for qid in ids if qid not in oracle_complete],
        }
        output["reviewed_support_contrasts"] = (
            compare_arms(
                "ORACLE", surviving_scores, {qid: groups[qid] for qid in oracle_complete}, 10_000
            )
            if oracle_complete
            else None
        )
    write_new_json(args.out, output)
    print(args.out)


def plan_features(
    args: argparse.Namespace, plan: dict[str, Any], ids: list[str]
) -> dict[str, float | None]:
    """Đọc tín hiệu trực tiếp từ rankings đã ghim và packet đã kiểm."""
    require(plan.get("rankings_sha256") == file_sha256(args.rankings), "Rankings sai hash")
    nonempty = max(plan["arms"], key=lambda arm: arm["k"])
    packets = indexed(load_arm_packets(args.plan.parent, nonempty, ids))
    return gate_features(indexed(read_jsonl(args.rankings)), packets, ids)


def policy_command(args: argparse.Namespace) -> None:
    """Fit cổng trên EXP-A hoặc replay duy nhất trên EXP-B."""
    plan, ids = read_plan(args.plan)
    calibrate = args.operation == "fit-gate"
    require(plan["phase"] == ("A" if calibrate else "B"), "Dùng sai vai trò Dev cho gate")
    scores = read_scores(args.scores, args.plan, plan)
    features = plan_features(args, plan, ids)
    common_pins = {
        key: plan["identity"][key]
        for key in (
            "roles_sha256",
            "protocol_sha256",
            "baseline_pins_sha256",
            "runtime_sha256",
            "index_identity_sha256",
        )
    }
    if calibrate:
        source = dict(
            common_pins,
            plan_sha256=file_sha256(args.plan),
            scores_file_sha256=file_sha256(args.scores),
        )
        write_new_json(args.out, fit_gate(scores, features, source))
    else:
        policy = load_json(args.policy)
        require(plan["policy_sha256"] == file_sha256(args.policy), "Dùng policy khác lúc lập EXP-B")
        require(
            all(policy["source"][key] == value for key, value in common_pins.items())
            and policy["k_star"] == plan["k_star"],
            "Policy khác K* hoặc pinned baseline",
        )
        choices = gate_choice(policy, features)
        gated = {qid: scores[arm][qid] for qid, arm in choices.items()}
        groups = {row["query_id"]: row["image_group_id"] for row in plan["queries"]}
        scores_report = load_json(args.scores)
        strata = scores_report["question_strata"]
        require(
            scores_report.get("question_strata_sha256") == fingerprint(strata),
            "Question strata sai SHA của bảng điểm B64",
        )
        metrics = {
            metric: sum(row[metric] for row in gated.values()) / len(gated)
            for metric in ("em", "token_f1", "abstained")
        }
        attach_metrics(metrics, list(gated.values()))
        write_new_json(
            args.out,
            {
                "schema_version": "ds201-pangea-rag-policy-replay-v1",
                "choices": choices,
                "metrics": metrics,
                "virtual_generation_calls": 0,
                "policy_sha256": file_sha256(args.policy),
                "plan_sha256": file_sha256(args.plan),
                "compared_with_closed": compare_arms(
                    "B", {**scores, "gate": gated}, groups, 10_000
                ),
                "question_type_slices": question_slice_metrics(
                    "B", {**scores, "gate": gated}, groups, strata, choices=choices
                ),
            },
        )
    print(args.out)


def reuse_prompt_cache(args: argparse.Namespace) -> None:
    """Chiếu predictions P0 từ A96 xuống PROMPT32 sau kiểm cùng input."""
    source, all_ids = read_plan(args.source_plan)
    target, ids = read_plan(args.plan)
    require(source["phase"] == "A" and target["phase"] == "P", "Sai vai trò khi reuse P0")
    old_identity = {
        key: value for key, value in source["identity"].items() if key != "queries_sha256"
    }
    new_identity = {
        key: value for key, value in target["identity"].items() if key != "queries_sha256"
    }
    require(old_identity == new_identity, "Runtime/cohort/protocol đổi, cache hết hiệu lực")
    old_queries = indexed(source["queries"])
    require(
        all(old_queries.get(row["query_id"]) == row for row in target["queries"]),
        "PROMPT32 không còn cùng image groups và SHA ảnh của A96",
    )
    old_arm = indexed(source["arms"], "name")[args.source_arm]
    new_arm = indexed(target["arms"], "name")[args.arm]
    require(
        new_arm["prompt"] == "P0"
        and all(
            old_arm[key] == new_arm[key]
            for key in ("k", "adapter_sha256", "adapter_config_sha256", "prompt_sha256")
        ),
        "P0/adapter/K khác cache",
    )
    old_packets = indexed(load_arm_packets(args.source_plan.parent, old_arm, all_ids))
    new_packets = load_arm_packets(args.plan.parent, new_arm, ids)
    require(all(old_packets[row["query_id"]] == row for row in new_packets), "Packet P0 khác cache")
    predictions = args.source_run / "predictions.jsonl"
    receipt = args.source_run / "receipt.json"
    rows = indexed(read_run(predictions, receipt, old_arm, all_ids))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    require(not args.out.exists(), "Cần thư mục reuse mới")
    with TemporaryDirectory(dir=args.out.parent) as directory:
        output = Path(directory) / "run"
        output.mkdir()
        path = output / "predictions.jsonl"
        path.write_bytes(b"".join(json_bytes(rows[qid]) for qid in ids))
        write_new_json(
            output / "receipt.json",
            dict(
                schema_version="ds201-pangea-rag-arm-receipt-v1",
                cache_key=new_arm["cache_key"],
                predictions_sha256=file_sha256(path),
                reused_predictions_sha256=file_sha256(predictions),
                reused_receipt_sha256=file_sha256(receipt),
                generation_calls=0,
            ),
        )
        require(not args.out.exists(), "Thư mục reuse đã xuất hiện")
        output.rename(args.out)
    print(args.out / "receipt.json")


def freeze_prompt(args: argparse.Namespace) -> None:
    """Khóa P0/P1 từ đúng màn sàng lọc, dùng hash UTF-8 cho native Train."""
    plan, ids = read_plan(args.plan)
    require(plan["phase"] == "P", "Chỉ khóa prompt từ EXP-P")
    scores = read_scores(args.scores, args.plan, plan)
    k = plan["k_star"]
    means = {name: scope_score(rows, ids) for name, rows in scores.items()}
    gain = means[f"P1_K{k}"] - means[f"P0_K{k}"]
    retention = means["P1_K0"] - means["P0_K0"]
    selected = "P1" if gain >= 0.005 and retention >= -0.005 else "P0"
    out = dict(
        status="PROMPT_FROZEN",
        selected_prompt=selected,
        prompt_sha256=text_sha256(plan["prompts"][selected]),
        k_star=k,
        source=plan["identity"],
        plan_sha256=file_sha256(args.plan),
        policy_sha256=plan["policy_sha256"],
        scores_sha256=file_sha256(args.scores),
        n=len(ids),
        evidence_token_f1_gain=gain,
        empty_token_f1_retention=retention,
        minimum_gain=0.005,
        retention_margin=0.005,
    )
    write_new_json(args.out, out)
    print(args.out)


def _oracle_arms(
    *, all_closed_packets: Any, closed_arm: Any, common: dict[str, str], ids: list[str],
    packets: Any, root: Path,
) -> Any:
    """Dùng lại cache đóng và tạo packet Oracle cho cùng tập truy vấn."""
    packet_sets = {0: [all_closed_packets[qid] for qid in ids], 4: packets}
    arms = []
    for item in arms_for("ORACLE", None, "P0", False):
        path = root / f"packets-K{item.k}.jsonl"
        path.write_bytes(b"".join(json_bytes(row) for row in packet_sets[item.k]))
        arm = dict(closed_arm, name=item.name, k=item.k, packets_sha256=file_sha256(path))
        arm["cache_key"] = arm_cache_key(common, arm)
        arms.append(arm)
    return arms


def _closed_receipt(arms: Any, cached: Any, provenance: Any) -> None:
    """Lưu nguồn cache K0 và xác nhận không phát sinh lượt sinh mới."""
    write_new_json(
        cached / "receipt.json",
        dict(
            schema_version=RUN_SCHEMA,
            cache_key=arms[0]["cache_key"],
            generation_calls=0,
            predictions_sha256=provenance["closed_subset_predictions_sha256"],
            reused_receipt_sha256=provenance["closed_receipt_sha256"],
            reused_predictions_sha256=provenance["closed_source_predictions_sha256"],
        ),
    )


class _ClosedCache(NamedTuple):
    """Các tệp K0 đã được đối chiếu với toàn bộ truy vấn gốc."""

    arm: dict[str, Any]
    packets: dict[str, dict[str, Any]]
    predictions: dict[str, dict[str, Any]]
    receipt_path: Path
    predictions_path: Path


def _closed_inputs(
    args: argparse.Namespace, source: dict[str, Any], source_ids: list[str], ids: list[str]
) -> _ClosedCache:
    """Xác minh cache K0 và packet gốc trước khi chọn tập con."""
    closed_arm = indexed(source["arms"], "name")["K0"]
    all_closed_packets = indexed(load_arm_packets(args.source_plan.parent, closed_arm, source_ids))
    closed_predictions = args.closed_run / "predictions.jsonl"
    closed_receipt = args.closed_run / "receipt.json"
    closed = indexed(read_run(closed_predictions, closed_receipt, closed_arm, source_ids))
    for qid in ids:
        require(
            closed[qid].get("input_unit_ids") == []
            and closed[qid].get("candidate_doc_ids")
            == all_closed_packets[qid]["candidate_doc_ids"],
            "Cache Closed có evidence hoặc candidate khác gốc",
        )
    return _ClosedCache(closed_arm, all_closed_packets, closed, closed_receipt, closed_predictions)


def make_oracle_plan(args: argparse.Namespace) -> None:
    """Tạo một arm chẩn đoán từ span đã duyệt và cache Closed của EXP-A."""
    source, source_ids = read_plan(args.source_plan)
    require(source["phase"] == "A", "Oracle chỉ lấy mẫu từ EXP-A")
    review = load_json(args.review)
    source_sha = file_sha256(args.source_plan)
    corpus_sha = file_sha256(args.corpus)
    require(
        corpus_sha == source["index_identity"].get("corpus_sha256"),
        "Oracle phải dùng corpus H1 đã khóa",
    )
    cases = review_cases(review, source_ids, source_sha, corpus_sha)
    require(
        file_sha256(args.review_protocol) == review["review_protocol_sha256"],
        "Quy trình duyệt khác SHA trong Oracle review",
    )
    ids = list(cases)
    packets = oracle_packets(cases, read_jsonl(args.corpus))
    queries = [row for row in source["queries"] if row["query_id"] in cases]
    cache = _closed_inputs(args, source, source_ids, ids)
    require(not args.out.exists(), "Cần thư mục Oracle plan mới")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as directory:
        root = Path(directory) / "oracle"
        cached = root / "runs" / "K0"
        cached.mkdir(parents=True)
        closed_subset = cached / "predictions.jsonl"
        closed_subset.write_bytes(b"".join(json_bytes(cache.predictions[qid]) for qid in ids))
        review_sha = file_sha256(args.review)
        provenance = {
            "status": "OWNER_REVIEWED",
            "reviewer": review["reviewer"],
            "reviewed_at_utc": review["reviewed_at_utc"],
            "review_sha256": review_sha,
            "review_protocol_sha256": review["review_protocol_sha256"],
            "corpus_sha256": corpus_sha,
            "source_plan_sha256": source_sha,
            "closed_receipt_sha256": file_sha256(cache.receipt_path),
            "closed_source_predictions_sha256": file_sha256(cache.predictions_path),
            "closed_subset_predictions_sha256": file_sha256(closed_subset),
        }
        common = dict(
            source["identity"],
            queries_sha256=fingerprint(queries),
            oracle_provenance_sha256=fingerprint(provenance),
        )
        arms = _oracle_arms(
            all_closed_packets=cache.packets, closed_arm=cache.arm, common=common,
            ids=ids, packets=packets, root=root,
        )
        plan = dict(
            source,
            phase="ORACLE",
            queries=queries,
            identity=common,
            arms=arms,
            generation_calls_max=len(ids),
            cached_only_arms=["K0"],
            oracle_provenance=provenance,
        )
        validate_plan(plan)
        _closed_receipt(arms, cached, provenance)
        write_new_json(root / "plan.json", plan)
        require(not args.out.exists(), "Thư mục Oracle plan đã xuất hiện")
        root.rename(args.out)
    print(args.out / "plan.json")


def parser() -> argparse.ArgumentParser:
    """Khai báo CLI chuẩn bị và chấm, giữ Test ngoài phạm vi."""
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True, dest="operation")
    plan = commands.add_parser("plan")
    plan.add_argument("--phase", choices=("A", "B", "P", "CONFIRM", *STAGE2_PHASES), required=True)
    plan.add_argument(
        "--protocol", type=Path, default=ROOT / "configs/pangea-rag-continuation.json"
    )
    for name in ("runtime", "cohorts", "evidence", "rankings", "h1-receipt", "out"):
        plan.add_argument(f"--{name}", type=Path, required=True)
    plan.add_argument("--policy", type=Path)
    plan.add_argument("--stage2-run", type=Path)
    plan.add_argument("--stage2-guard-run", type=Path)
    plan.add_argument("--prompt-selection", type=Path)
    plan.add_argument("--k", type=int, choices=(1, 2, 4))
    plan.add_argument("--prompt", choices=("P0", "P1"), default="P0")
    plan.add_argument("--control", action="store_true")
    plan.add_argument("--adapter-b-sha256")
    plan.add_argument("--adapter-c-sha256")
    plan.add_argument("--adapter-b-config-sha256")
    plan.add_argument("--adapter-c-config-sha256")
    plan.add_argument("--adapter-b-receipt", type=Path)
    plan.add_argument("--adapter-c-receipt", type=Path)
    ev = commands.add_parser("evaluate")
    for name in ("plan", "runs", "scorer", "inference", "evaluator", "out"):
        ev.add_argument(f"--{name}", type=Path, required=True)
    for mode in ("fit-gate", "replay-gate"):
        gate = commands.add_parser(mode)
        for name in ("plan", "scores", "rankings", "out"):
            gate.add_argument(f"--{name}", type=Path, required=True)
        if mode == "replay-gate":
            gate.add_argument("--policy", type=Path, required=True)
    reuse = commands.add_parser("reuse-p0")
    for name in ("plan", "source-plan", "source-run", "out"):
        reuse.add_argument(f"--{name}", type=Path, required=True)
    reuse.add_argument("--source-arm", required=True)
    reuse.add_argument("--arm", required=True)
    freeze = commands.add_parser("freeze-prompt")
    for name in ("plan", "scores", "out"):
        freeze.add_argument(f"--{name}", type=Path, required=True)
    oracle = commands.add_parser("plan-oracle")
    for name in ("source-plan", "closed-run", "corpus", "review", "review-protocol", "out"):
        oracle.add_argument(f"--{name}", type=Path, required=True)
    return cli


def main() -> int:
    """Thực thi một thao tác CPU và báo lỗi hợp đồng theo exit code."""
    args = parser().parse_args()
    try:
        {
            "plan": make_plan,
            "evaluate": evaluate,
            "fit-gate": policy_command,
            "replay-gate": policy_command,
            "reuse-p0": reuse_prompt_cache,
            "freeze-prompt": freeze_prompt,
            "plan-oracle": make_oracle_plan,
        }[args.operation](args)
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"Dừng: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
