"""Chạy CulturalPangea Dev qua runtime và release đã ghim."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from run_pangea_rag_experiments import load_json, read_plan, write_new_json

from ds201_temporal_learning.ServiceAdapters.wiki1421_device import (
    is_rtx_pro_6000,
    require_rtx_pro_6000,
)
from ds201_temporal_learning.vqa.a2_experiment_scores import read_run
from ds201_temporal_learning.vqa.experiments import (
    RUN_SCHEMA,
    STAGE2_PHASES,
    file_sha256,
    fingerprint,
    indexed,
    json_bytes,
    load_arm_packets,
    require,
)

RELEASE_SCHEMA = "ds201-pangea-diagnostics-release-v1"


@dataclass(frozen=True)
class ArmInputs:
    """Đầu vào đã đối soát và quota của một arm."""

    plan: dict[str, Any]
    arm: dict[str, Any]
    queries: dict[str, Any]
    packets: dict[str, Any]
    quota: float


def runtime_document(runner: Any, backend: Any) -> dict[str, Any]:
    """Mô tả runtime thực để ghim plan trước khi đặt lịch GPU."""
    from ds201_temporal_learning.ServiceAdapters import pangea_continuation

    return dict(
        generator="culturalpangea",
        dtype="float16",
        do_sample=False,
        max_new_tokens=128,
        packages=runner.runtime_signature(),
        python=sys.version.split()[0],
        model_signature=backend.revision_signature(),
        runner_sha256=file_sha256(Path(runner.__file__)),
        backend_sha256=file_sha256(Path(backend.__file__)),
        inference_sha256=file_sha256(Path(__file__)),
        renderer_sha256=file_sha256(Path(pangea_continuation.__file__)),
    )


def validate_release(
    release: dict[str, Any],
    plan: dict[str, Any],
    plan_path: Path,
    name: str,
    id_count: int,
) -> tuple[dict[str, Any], float]:
    """Kiểm release định danh riêng và hạn mức trước khi import CUDA."""
    require(
        release.get("schema_version") == RELEASE_SCHEMA and release.get("decision") == "APPROVED",
        "Chưa có release cho lượt Dev",
    )
    require(
        isinstance(release.get("reviewer"), str) and release["reviewer"].strip(), "Thiếu reviewer"
    )
    require(release.get("plan_sha256") == file_sha256(plan_path), "Release không thuộc plan")
    require(
        release.get("runtime_sha256") == plan["identity"]["runtime_sha256"], "Release sai runtime"
    )
    arms = indexed(plan["arms"], "name")
    keys = release.get("arm_cache_keys")
    require(
        isinstance(keys, dict) and name in keys and set(keys).issubset(arms), "Arm chưa được duyệt"
    )
    require(
        not set(keys).intersection(plan.get("cached_only_arms", ())),
        "Release không được sinh lại arm cần dùng cache",
    )
    require(
        all(arms[key]["cache_key"] == value for key, value in keys.items()), "Release sai cache key"
    )
    maximum = release.get("generation_calls_max")
    require(
        type(maximum) is int and id_count * len(keys) <= maximum <= plan["generation_calls_max"],
        "Release sai quota lượt sinh",
    )
    times = release.get("arm_gpu_seconds_max")
    require(isinstance(times, dict) and set(times) == set(keys), "Thiếu quota GPU cho từng arm")
    quota = times[name]
    require(
        type(quota) in (float, int) and math.isfinite(quota) and quota > 0, "Sai quota giây GPU"
    )
    return arms[name], float(quota)


def execution_arms(
    args: argparse.Namespace, plan: dict[str, Any], release: dict[str, Any], ids: list[str]
) -> list[tuple[dict[str, Any], float]]:
    """Khóa arm, hạn mức và adapter chung trước khi mở lượt sinh."""
    if args.arm != "all":
        return [validate_release(release, plan, args.plan, args.arm, len(ids))]
    phases = {
        "A": ("K0", "K1", "K2", "K4"),
        "STAGE2": ("B0", "B1", "B2", "B3"),
        "STAGE2_B64": ("B0", "B1", "B2", "B3", "B4"),
    }
    names = phases.get(plan["phase"], ())
    require(
        bool(names) and set(indexed(plan["arms"], "name")) == set(names),
        "Chế độ all cần đủ arm của EXP-A hoặc Stage 2",
    )
    arms = [validate_release(release, plan, args.plan, name, len(ids)) for name in names]
    require(
        len({(arm["adapter_sha256"], arm["adapter_config_sha256"]) for arm, _ in arms}) == 1,
        "Các arm phải dùng cùng adapter",
    )
    return arms


def verify_images(dataset: Path, queries: dict[str, Any], image_digests: dict[str, str]) -> None:
    """Xác minh byte ảnh thực và chặn đường dẫn thoát khỏi dataset."""
    root = dataset.resolve()
    seen = {}
    for qid, row in queries.items():
        path = (root / row["image_path"]).resolve()
        require(path.is_relative_to(root), f"Ảnh thoát dataset: {qid}")
        if path not in seen:
            seen[path] = file_sha256(path)
        require(seen[path] == image_digests[qid], f"Ảnh sai SHA-256: {qid}")


def journaled_rows(out: Path, ids: list[str], cache_key: str) -> tuple[list[dict[str, Any]], float]:
    """Resume trên prefix query nguyên vẹn và journal từng lượt đã dùng GPU."""
    work = out / "work"
    work.mkdir(exist_ok=True)
    saved = sorted(work.glob("*.json"))
    require(
        [path.name for path in saved] == [f"{index:06d}.json" for index in range(len(saved))]
        and len(saved) <= len(ids),
        "Journal lỗi thứ tự hoặc vượt plan",
    )
    rows, seconds = [], 0.0
    for qid, path in zip(ids[: len(saved)], saved, strict=True):
        record = load_json(path)
        require(
            record.get("cache_key") == cache_key and record.get("query_id") == qid,
            "Journal không thuộc cache hiện tại",
        )
        row = record["prediction_row"]
        elapsed = record["gpu_seconds"]
        require(
            row.get("query_id") == qid and fingerprint(row) == record.get("row_sha256"),
            "Journal prediction sai hash",
        )
        require(
            type(elapsed) in (float, int) and math.isfinite(elapsed) and elapsed >= 0,
            "Journal thiếu thời gian GPU",
        )
        rows.append(row)
        seconds += float(elapsed)
    return rows, seconds


def persist_journal(out: Path, index: int, record: dict[str, Any]) -> None:
    """Công bố một record hoàn chỉnh theo tên ổn định, bỏ qua temp khi resume."""
    target = out / "work" / f"{index:06d}.json"
    temp = target.with_suffix(".tmp")
    if temp.exists():
        require(temp.is_file(), "Temp journal không phải file")
        temp.unlink()
    write_new_json(temp, record)
    require(not target.exists(), "Journal đã bị ghi bởi lượt khác")
    temp.rename(target)


def load_generator(args: argparse.Namespace, backend: Any) -> tuple[Any, Any]:
    """Nạp CulturalPangea G1 với trọng số đã kiểm và chế độ eval."""
    from peft import PeftModel

    from ds201_temporal_learning.ServiceAdapters.pangea_continuation import (
        load_offline_backend,
        verify_loaded_adapter,
    )

    model, processor = load_offline_backend(
        backend,
        args.llava_source,
        "float16",
        base_snapshot=args.base_snapshot,
        vision_snapshot=args.vision_snapshot,
    )
    model = PeftModel.from_pretrained(
        model, str(args.adapter), is_trainable=False, local_files_only=True
    )
    verify_loaded_adapter(model, args.adapter, trainable=False)
    model.eval()
    return model, processor


def generate_rows(
    args: argparse.Namespace,
    runner: Any,
    load: Callable[[], tuple[Any, Any]],
    inputs: ArmInputs,
    rows: list[dict[str, Any]],
    prior_seconds: float,
) -> None:
    """Sinh bằng prompt đã khóa và lưu bằng chứng render theo query."""
    import torch

    from ds201_temporal_learning.ServiceAdapters.pangea_continuation import (
        check_model_text,
        native_prompt,
        render_evidence,
        validate_packet,
    )

    require(torch.cuda.is_available(), "Chưa có CUDA runtime cho lượt đã duyệt")
    ids = list(inputs.queries)
    arm = inputs.arm
    require(prior_seconds < inputs.quota, "Đã hết quota GPU của arm")
    started = time.monotonic()
    model, processor = load()
    with torch.inference_mode(), native_prompt(runner, inputs.plan["prompts"][arm["prompt"]]):
        for index, qid in enumerate(ids[len(rows) :], len(rows)):
            require(
                prior_seconds + time.monotonic() - started < inputs.quota,
                "Đã hết quota GPU của arm",
            )
            at = time.monotonic()
            row, packet = inputs.queries[qid], inputs.packets[qid]
            check_model_text(row["question"], "question")
            validate_packet(packet["candidate_doc_ids"], packet["passages"])
            evidence = render_evidence(runner, processor.tokenizer, packet["passages"])
            image = runner.open_image(args.dataset, row)
            inflight = args.out / "inflight.json"
            write_new_json(inflight, dict(query_id=qid, cache_key=arm["cache_key"]))
            prediction, generated = processor.generate(
                model, row["question"], image, evidence.text, 128
            )
            prediction_row = dict(
                query_id=qid,
                prediction=prediction,
                abstained=not prediction
                or prediction.rstrip(".!?…").casefold() == "chưa đủ thông tin",
                latency_ms=round((time.monotonic() - at) * 1000, 1),
                candidate_doc_ids=packet["candidate_doc_ids"],
                input_unit_ids=[item["unit_id"] for item in evidence.passages],
                input_sources=[item["source_url"] for item in evidence.passages],
                evidence_tokens=evidence.evidence_token_count,
                rendered_evidence_sha256=hashlib.sha256(
                    evidence.text.replace("<image>", "[ảnh]").encode()
                ).hexdigest(),
                evidence_trace=evidence.trace,
                generated_tokens=generated,
            )
            persist_journal(
                args.out,
                index,
                dict(
                    query_id=qid,
                    cache_key=arm["cache_key"],
                    prediction_row=prediction_row,
                    row_sha256=fingerprint(prediction_row),
                    gpu_seconds=time.monotonic() - started,
                ),
            )
            prior_seconds += time.monotonic() - started
            started = time.monotonic()
            rows.append(prediction_row)
            inflight.unlink()


def execute(args: argparse.Namespace, runner: Any, backend: Any) -> None:
    """Kiểm đầu vào chung trước khi xử lý các arm theo thứ tự khóa."""
    from ds201_temporal_learning.ServiceAdapters.pangea_continuation import verify_snapshot_path
    from ds201_temporal_learning.ServiceAdapters.pangea_release import snapshot_manifest

    plan, ids = read_plan(args.plan)
    release = load_json(args.release)
    arms = execution_arms(args, plan, release, ids)
    gpu_name = (
        require_rtx_pro_6000() if plan["phase"] in STAGE2_PHASES or args.arm == "all" else None
    )
    runtime = runtime_document(runner, backend)
    require(
        fingerprint(runtime) == plan["identity"]["runtime_sha256"], "Runtime thực sai hash plan"
    )
    adapter_identity = arms[0][0]
    require(
        file_sha256(args.adapter / "adapter_model.safetensors")
        == adapter_identity["adapter_sha256"]
        and file_sha256(args.adapter / "adapter_config.json")
        == adapter_identity["adapter_config_sha256"],
        "Adapter thực không khớp plan",
    )
    for snapshot, inventory, pin, revision in (
        (args.base_snapshot, args.base_inventory, "base_inventory_sha256", backend.MODEL_REV),
        (
            args.vision_snapshot,
            args.vision_inventory,
            "vision_inventory_sha256",
            backend.VISION_REV,
        ),
    ):
        require(release.get(pin) == file_sha256(inventory), f"Sai inventory được duyệt: {pin}")
        snapshot_manifest(verify_snapshot_path(snapshot, revision), inventory)
    packets = {
        arm["name"]: indexed(load_arm_packets(args.plan.parent, arm, ids)) for arm, _ in arms
    }
    split = runner.load_queries(args.inference, "validation")
    require(set(ids).issubset(split), "Plan chứa query ngoài validation gốc")
    queries = {qid: split[qid] for qid in ids}
    verify_images(
        args.dataset, queries, {row["query_id"]: row["image_sha256"] for row in plan["queries"]}
    )
    require(
        not args.out.resolve().is_relative_to(args.adapter.resolve()),
        "Output nằm trong adapter cha",
    )

    @cache
    def load() -> tuple[Any, Any]:
        return load_generator(args, backend)

    for arm, quota in arms:
        name = arm["name"]
        output = args.out / name if args.arm == "all" else args.out
        arm_args = argparse.Namespace(**(vars(args) | {"arm": name, "out": output}))
        require(
            not output.resolve().is_relative_to(args.adapter.resolve()),
            "Output của arm nằm trong adapter cha",
        )
        inputs = ArmInputs(plan, arm, queries, packets[name], quota)
        execute_arm(arm_args, runner, load, inputs, gpu_name)


def execute_arm(
    args: argparse.Namespace,
    runner: Any,
    load: Callable[[], tuple[Any, Any]],
    inputs: ArmInputs,
    gpu_name: str | None,
) -> None:
    """Khóa output, resume journal và kiểm receipt riêng của arm."""
    ids = list(inputs.queries)
    arm = inputs.arm
    args.out.mkdir(parents=True, exist_ok=True)
    result, receipt = args.out / "predictions.jsonl", args.out / "receipt.json"
    if receipt.exists():
        read_run(result, receipt, arm, ids)
        if inputs.plan["phase"] in STAGE2_PHASES:
            require(
                is_rtx_pro_6000(load_json(receipt).get("gpu")),
                "Receipt cũ thiếu GPU RTX PRO 6000",
            )
        print(receipt)
        return
    lock = args.out / "run.lock"
    write_new_json(lock, {"pid": os.getpid(), "cache_key": arm["cache_key"]})
    try:
        rows, elapsed = journaled_rows(args.out, ids, arm["cache_key"])
        inflight = args.out / "inflight.json"
        if inflight.exists():
            record = load_json(inflight)
            require(
                bool(rows)
                and record.get("query_id") == rows[-1]["query_id"]
                and record.get("cache_key") == arm["cache_key"],
                "Một lượt sinh trước chưa đối soát được; phục hồi receipt trước khi resume",
            )
            inflight.unlink()
        if len(rows) < len(ids):
            generate_rows(args, runner, load, inputs, rows, elapsed)
        rows, elapsed = journaled_rows(args.out, ids, arm["cache_key"])
        blob = b"".join(json_bytes(row) for row in rows)
        if result.exists():
            require(result.read_bytes() == blob, "Predictions hiện có không khớp journal")
        else:
            partial = args.out / "predictions.tmp"
            partial.write_bytes(blob)
            partial.rename(result)
        write_new_json(
            receipt,
            dict(
                schema_version=RUN_SCHEMA,
                cache_key=arm["cache_key"],
                plan_sha256=file_sha256(args.plan),
                arm=args.arm,
                predictions_sha256=file_sha256(result),
                gpu_seconds=elapsed,
                gpu_seconds_limit=inputs.quota,
                generation_calls=len(rows),
                release_sha256=file_sha256(args.release),
                **({"gpu": gpu_name} if gpu_name is not None else {}),
            ),
        )
    finally:
        lock.unlink()
    print(receipt)


def main() -> int:
    """Mô tả runtime bằng CPU hoặc chạy các arm Dev có release hợp lệ."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    describe = commands.add_parser("describe-runtime")
    describe.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("infer-arm")
    for name in ("plan", "release", "dataset", "inference", "adapter", "llava-source", "out"):
        run.add_argument(f"--{name}", type=Path, required=True)
    for name in ("base-snapshot", "vision-snapshot", "base-inventory", "vision-inventory"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--arm", required=True, help="Tên arm hoặc all cho EXP-A và Stage 2")
    args = parser.parse_args()
    try:
        if args.mode == "infer-arm":
            plan, ids = read_plan(args.plan)
            execution_arms(args, plan, load_json(args.release), ids)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from ds201_temporal_learning.ServiceAdapters.pangea_continuation import native_modules

        runner, backend, _ = native_modules()
        if args.mode == "describe-runtime":
            write_new_json(args.out, runtime_document(runner, backend))
            print(args.out)
        else:
            execute(args, runner, backend)
    except (ImportError, OSError, KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"Dừng: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
