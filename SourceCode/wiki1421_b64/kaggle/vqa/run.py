"""Sinh và chấm năm nhánh CulturalPangea trên DEV_B64 từ các mount riêng."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

OWNER = "qh0205"
ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/b64-vqa")
ARMS = ("B0", "B1", "B2", "B3", "B4")
BUNDLE_SHA = "075968478b9eac81ed7b425166a948b9cdf2c9f2a0ad46269a51f36824304f99"
SOURCE_TREE = "908b0cc7c2af0bf4c7dcc12d0e22ac34683902d1a766a499581261a4813690fe"
PATCHES = (
    "scripts/run_pangea_rag_experiments.py",
    "scripts/run_pangea_rag_inference.py",
    "src/ds201_temporal_learning/vqa/experiments.py",
    "src/ds201_temporal_learning/vqa/a2_experiment_scores.py",
)


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def write(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check(value, message: str) -> None:
    if not value:
        raise ValueError(message)


def mount(kind: str, slug: str) -> Path:
    candidates = (ROOT / kind / OWNER / slug, ROOT / slug)
    found = {path.resolve() for path in candidates if path.is_dir()}
    check(len(found) == 1, f"Cần đúng một mount {kind}/{slug}")
    return found.pop()


def tree_sha(root: Path, folders: tuple[str, ...]) -> str:
    contents = {path.relative_to(root).as_posix(): sha(path)
                for name in folders for path in (root / name).rglob("*") if path.is_file()}
    return hashlib.sha256(json.dumps(contents, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def open_package(mount_root: Path, stem: str, dest: Path, *, members: tuple[str, ...] = ()) -> Path:
    """Dùng được ZIP nguyên bản hoặc thư mục Kaggle đã mở."""
    blob = mount_root / f"{stem}.zip"
    if not blob.is_file():
        expanded = mount_root / stem
        return expanded if expanded.is_dir() else mount_root
    with ZipFile(blob) as archive:
        names = members or tuple(archive.namelist())
        check(len(names) == len(set(names)), "ZIP có member trùng tên")
        check(all((dest / n).resolve().is_relative_to(dest.resolve()) for n in names),
              "ZIP có member ngoài thư mục")
        archive.extractall(dest, names)
    return dest


def ensure_gpu(status: dict) -> None:
    import torch

    check(torch.cuda.is_available(), "Kaggle chưa cấp CUDA")
    info = torch.cuda.get_device_properties(0)
    status.update(gpu=info.name, gpu_memory_mib=info.total_memory // (1024 ** 2),
                  torch=torch.__version__, cuda=torch.version.cuda)
    print(f"GPU: {info.name}", flush=True)
    check("RTX PRO 6000" in info.name.upper() and torch.cuda.get_device_capability(0) == (12, 0),
          "Kaggle cấp GPU khác RTX PRO 6000 Blackwell")
    check(torch.ones(1, device="cuda:0").add(1).item() == 2, "CUDA smoke lỗi")


def materialize(work: Path) -> tuple[Path, Path, Path, Path, dict]:
    """Khóa toàn bộ input nhỏ, trạng thái H1 và code chạy."""
    data = mount("datasets", "ds201-stage2-b64-vqa-20261211")
    zipped = data / "b64-vqa-input.zip"
    if zipped.is_file():
        check(sha(zipped) == BUNDLE_SHA, "ZIP B64 khác SHA đã duyệt")
    packet = open_package(data, "b64-vqa-input", work / "bundle")
    manifest = read(packet / "manifest.json")
    check(manifest["schema_version"] == "ds201-stage2-b64-vqa-input-v1", "Sai schema B64")
    manifest_pin = "429fbe64cf007a8a4d3f5fd85567eea227e5933a751fd1817e6ddb47bb762c71"
    check(sha(packet / "manifest.json") == manifest_pin, "Sai SHA manifest B64")
    for name, digest in manifest["members"].items():
        p = (packet / name).resolve(strict=True)
        check(p.is_relative_to(packet.resolve()) and sha(p) == digest, f"Lệch input {name}")
    h1 = mount("notebooks", "ds201-h1-and-cache-b64-rtx6000") / "h1-b64"
    for name, digest in manifest["native_h1"].items():
        check(sha(h1 / name) == digest, f"Lệch H1 native {name}")
    observed = read(h1 / "run-status.json")
    check(observed["status"] == "B64_H1_CACHE_COMPLETE" and observed["queries"] == 64,
          "H1 native chưa hoàn tất B64")
    source = mount("datasets", "ds201-stage2-a96-code-v2")
    nested = source / "stage2-code"
    if nested.is_dir():
        source = nested
    check(tree_sha(source, ("configs", "mapping", "scripts", "src")) == SOURCE_TREE,
          "Mã nguồn A96 không khớp tree SHA")
    project = work / "project"
    for folder in ("configs", "scripts", "src"):
        shutil.copytree(source / folder, project / folder)
    for name in PATCHES:
        shutil.copyfile(packet / "code" / name, project / name)
    evidence_path = (packet / "verification.json")
    evidence = read(evidence_path)
    check(evidence["k"] == 1 and evidence["queries"] == 64
          and evidence["frozen_index_identity"] == observed["index_identity"]
          and sha(packet / "legacy" / "receipt.json") == evidence["sha256"]["legacy-b64/receipt.json"]
          and sha(packet / "guarded" / "receipt.json") == evidence["sha256"]["guarded-b64/receipt.json"],
          "Hai replay khác H1/index B64 đã duyệt")
    return packet, h1 / "DEV_B64", project, evidence_path, manifest


def input_mounts(work: Path, manifest: dict) -> tuple[Path, Path, Path, Path]:
    """Mở ảnh B64, metadata canonical và các snapshot GPU đã có."""
    a2 = mount("datasets", "ds201-h1-a96-20261210")
    names = ("cohorts.json", "queries.jsonl", "splits.json")
    metadata = open_package(a2, "inputs-a96", work / "a2", members=names)
    images_mount = mount("datasets", "ds201-h1-b64-input-20261211")
    images = open_package(images_mount, "b64-input", work / "images")
    for name, digest in manifest["a2"].items():
        check(sha(metadata / name) == digest, f"Sai SHA của {name}")
    graph = mount("notebooks", "ds201-wiki1421-offline-assets")
    generator = mount("notebooks", "ds201-culturalpangea-offline-assets")
    for directory, files in ((graph, manifest["graph_mount"]), (generator, manifest["generator_mount"])):
        check(read(directory / "stage-receipt.json")["status"] == "STAGED_VERIFIED",
              f"Mount chưa hoàn tất {directory.name}")
        for name, digest in files.items():
            check(sha(directory / name) == digest, f"Mount sai pin {directory.name}/{name}")
    return metadata, images, graph, generator


def _validate_plan(*, status, invoke, planner, protocol, runtime, metadata, packet, h1, env, manifest):
    """Kiểm tra ngân sách và mã băm gói trước suy luận."""
    plan_folder = OUT / "plan"
    status["phase"] = "validate_b64_plan"
    invoke(planner, "plan", {
        "phase": "STAGE2_B64", "prompt": "P1", "k": 1, "protocol": protocol,
        "runtime": runtime, "cohorts": metadata / "cohorts.json", "stage2-run": packet / "legacy",
        "stage2-guard-run": packet / "guarded", "rankings": h1 / "rankings.jsonl",
        "evidence": h1 / "evidence.jsonl", "h1-receipt": h1 / "receipt.json", "out": plan_folder,
    }, env, 120)
    plan_path = plan_folder / "plan.json"
    plan = read(plan_path)
    check(tuple(arm["name"] for arm in plan["arms"]) == ARMS and plan["generation_calls_max"] == 320,
          "Plan vượt 320 lượt sinh")
    expected_packets = manifest["plan_packet_shas"]
    check({arm["name"]: arm["packets_sha256"] for arm in plan["arms"]} == expected_packets,
          "Gói GPU khác CPU preflight")
    return plan_path, plan

def _prepare_environment(*, project, status, work, h1, graph, generator, images, metadata):
    """Chuẩn bị bộ sinh với các đường dẫn tài nguyên đã kiểm."""
    sys.path[:0] = [str(project / "scripts"), str(project / "src")]
    from run_wiki1421_kaggle import StageInputs, invoke, prepare_generator

    offline = dict(os.environ, USE_TF="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_DATASETS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    status["phase"] = "prepare_generator"
    env, model = prepare_generator(StageInputs(project, work, h1, work / "unused-corpus",
                                               graph, generator, OUT, offline))
    model.update(dataset=images, inference=metadata)
    return invoke, env, model

def _describe_runtime(project, invoke, env, packet):
    """Đối chiếu môi trường suy luận với bản đã phê duyệt."""
    planner = project / "scripts/run_pangea_rag_experiments.py"
    inference = project / "scripts/run_pangea_rag_inference.py"
    protocol = project / "configs/pangea-rag-continuation.json"
    scorer = project / "src/ds201_temporal_learning/ServiceAdapters/vcvqa_native/score_vqa.py"
    runtime = OUT / "runtime.json"
    invoke(inference, "describe-runtime", {"out": runtime}, env, 90)
    runtime_info = read(runtime)
    expected = read(packet / "a96-runtime.json")
    expected["inference_sha256"] = sha(inference)
    check(runtime_info == expected, "Runtime khác A96 ngoài cập nhật wrapper cho B64")
    return planner, inference, protocol, scorer, runtime, runtime_info

def _score_generation(status, invoke, planner, plan_path, runs, *, scorer, metadata, graph, env, runtime):
    """Chấm và kiểm tra số lượt sinh của từng nhánh."""
    status["phase"] = "score_a2"
    scores = OUT / "scores.json"
    invoke(planner, "evaluate", {"plan": plan_path, "runs": runs, "scorer": scorer,
                                  "inference": metadata, "evaluator": graph / "evaluator",
                                  "out": scores}, env, 180)
    arm_receipts = {arm: read(runs / arm / "receipt.json") for arm in ARMS}
    check(all(r["generation_calls"] == 64 and r["gpu"] == status["gpu"] for r in arm_receipts.values()),
          "Receipt thiếu dự đoán hoặc sai thiết bị")
    status.update(status="B64_G1_FIVE_ARMS_COMPLETE", phase="complete", queries=64,
                  generation_calls=320, prompt="P1", k=1, scores_sha256=sha(scores),
                  arm_receipts_sha256={arm: sha(runs / arm / "receipt.json") for arm in ARMS},
                  runtime_sha256=sha(runtime))


def _write_release(plan_path, plan, model):
    """Ghi ngân sách đã duyệt cho từng nhánh."""
    release = plan_path.parent / "release.json"
    write(release, {
        "schema_version": "ds201-pangea-diagnostics-release-v1", "decision": "APPROVED",
        "reviewer": "DS201 owner authorized five B64 G1 inference arms in this chat",
        "plan_sha256": sha(plan_path), "runtime_sha256": plan["identity"]["runtime_sha256"],
        "arm_cache_keys": {arm["name"]: arm["cache_key"] for arm in plan["arms"]},
        "generation_calls_max": 320, "arm_gpu_seconds_max": dict.fromkeys(ARMS, 240),
        "base_inventory_sha256": sha(model["base-inventory"]),
        "vision_inventory_sha256": sha(model["vision-inventory"]),
    })
    return release


def run(work: Path, status: dict) -> None:
    ensure_gpu(status)
    status["phase"] = "verify_inputs"
    packet, h1, project, evidence, manifest = materialize(work)
    metadata, images, graph, generator = input_mounts(work, manifest)
    invoke, env, model = _prepare_environment(
        project=project,
        status=status,
        work=work,
        h1=h1,
        graph=graph,
        generator=generator,
        images=images,
        metadata=metadata,
    )
    planner, inference, protocol, scorer, runtime, runtime_info = _describe_runtime(
        project,
        invoke,
        env,
        packet,
    )
    plan_path, plan = _validate_plan(
        status=status,
        invoke=invoke,
        planner=planner,
        protocol=protocol,
        runtime=runtime,
        metadata=metadata,
        packet=packet,
        h1=h1,
        env=env,
        manifest=manifest,
    )
    release = _write_release(plan_path, plan, model)
    status.update(phase="native_generation", input_manifest_sha256=sha(packet / "manifest.json"),
                  evidence_receipt_sha256=sha(evidence), plan_sha256=sha(plan_path),
                  model_revision=runtime_info["model_signature"], release_sha256=sha(release))
    runs = OUT / "runs"
    invoke(inference, "infer-arm", model | {"plan": plan_path, "release": release,
                                             "arm": "all", "out": runs}, env, 1_350)
    _score_generation(
        status, invoke, planner, plan_path, runs, scorer=scorer, metadata=metadata,
        graph=graph, env=env, runtime=runtime,
    )



def main() -> None:
    OUT.mkdir()
    status = {"status": "HOLD", "phase": "accelerator", "role": "DEV_B64",
              "competition": "generalist-gaming-agent", "training_executed": False,
              "launcher_sha256": sha(Path(__file__)), "started_at": datetime.now(timezone.utc).isoformat()}
    try:
        with TemporaryDirectory(prefix="ds201-b64-vqa-") as work:
            run(Path(work), status)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
        status.update(status="FAILED_OR_HOLD", error=str(exc))
        raise
    finally:
        status["ended_at"] = datetime.now(timezone.utc).isoformat()
        write(OUT / "run-status.json", status)
        print(json.dumps(status, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
