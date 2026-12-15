"""Nối H1 DEV_A96, Wiki1421 Stage 2 và chấm CulturalPangea trong một phiên."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ds201_temporal_learning.ServiceAdapters.pangea_continuation import native_modules
from ds201_temporal_learning.vqa.experiments import file_sha256, json_bytes, require

CUDA_SECONDS_PER_ARM = 360


@dataclass(frozen=True)
class StageInputs:
    """Các mount đọc-only, đầu ra và môi trường đã dùng ở H1."""

    project: Path
    h1_input: Path
    h1_run: Path
    corpus: Path
    graph: Path
    generator: Path
    output: Path
    h1_env: dict[str, str]
    cached_components: Path | None = None


def native_notebook(root: Path) -> Path:
    """Chọn duy nhất notebook Flat RAG trong gói đầu vào đã kiểm tra."""
    matches = [p for p in (root / "native").glob(
        "Full_VietCultureVQA_*Best_Flat_RAG_Train_Test.ipynb"
    ) if p.is_file() and not p.is_symlink()]
    if len(matches) != 1:
        raise ValueError(f"Expected one Flat RAG notebook, found {len(matches)}")
    return matches[0]


def invoke(script: Path, operation: str, options: Mapping[str, object],
           env: dict[str, str], timeout: int) -> None:
    """Giữ ranh giới interpreter và thời gian của từng bước."""
    command = [sys.executable, "-B", str(script), operation]
    for key, value in options.items():
        command.extend((f"--{key}", str(value)))
    subprocess.run(command, check=True, env=env, timeout=timeout, stdin=subprocess.DEVNULL)


def read_json(path: Path) -> dict:
    """Đọc một JSON object từ artifact đã ghim."""
    return json.loads(path.read_bytes())


def write_json(path: Path, value: dict) -> Path:
    """Xuất manifest trong thư mục phiên mới."""
    with path.open("xb") as stream:
        stream.write(json_bytes(value))
    return path


def prepare_llava(path: Path, revision: str) -> None:
    """Áp dụng bản vá Q-Former gốc và khóa trạng thái checkout offline."""
    git = ["git", "-C", str(path)]
    head = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True, timeout=30).strip()
    require(head == revision, "Checkout LLaVA sai revision")
    _, backend, _ = native_modules()
    require(backend.LLAVA_REV == revision, "Pin LLaVA của backend khác protocol")
    backend.setup_source(path)
    changed = subprocess.check_output(git + ["diff", "HEAD", "--name-only"],
                                      text=True, timeout=30).splitlines()
    require(changed == [backend.QFORMER]
            and (path / backend.QFORMER).read_text(encoding="utf-8") == backend.qformer_sources(path)[1],
            "Checkout LLaVA phải có đúng bản vá Q-Former")


def prepare_generator(paths: StageInputs) -> tuple[dict[str, str], dict[str, Path]]:
    """Tách Transformers của generator khỏi overlay Jina."""
    overlay = paths.h1_input / "transformers457"
    wheelhouse = paths.graph / "wheels"
    graph_stage = read_json(paths.graph / "stage-receipt.json")
    require(graph_stage["status"] == "STAGED_VERIFIED", "Stage graph chưa đủ đầu vào")
    wheels = graph_stage["staged"]["wheels"]
    require(wheels and all(file_sha256(wheelhouse / item) == sha for item, sha in wheels.items()),
            "Wheelhouse CulturalPangea sai pin")
    subprocess.run(
        [sys.executable, "-m", "pip", "--isolated", "install", "--no-index", "--no-deps",
         "--target", str(overlay), *(str(wheelhouse / item) for item in wheels)],
        check=True, timeout=180,
    )
    llava = paths.h1_input / "llava-source"
    llava_archive = paths.graph / "llava-source.tar"
    require(file_sha256(llava_archive) == graph_stage["staged"]["llava"]["tar_sha256"],
            "Tar LLaVA khác receipt staging")
    with tarfile.open(llava_archive, "r:") as archive:
        archive.extractall(paths.h1_input, filter="data")
    proto = read_json(paths.project / "configs/pangea-rag-continuation.json")
    pins = proto["model"]
    prepare_llava(llava, pins["llava_revision"])
    env = paths.h1_env | {"PYTHONPATH": os.pathsep.join(map(str, (overlay, paths.project / "src")))}
    args = {
        "base-snapshot": paths.generator / "base" / pins["revision"],
        "vision-snapshot": paths.generator / "vision" / pins["vision_revision"],
        "base-inventory": paths.generator / "base-inventory.json",
        "vision-inventory": paths.generator / "vision-inventory.json",
        "llava-source": llava,
        "adapter": paths.generator / "adapter",
        "dataset": paths.h1_input / "selected-A96",
        "inference": paths.h1_input,
    }
    return env, args


def encode(paths: StageInputs, script: Path, env: dict[str, str]) -> Path:
    """Dùng đúng worker và cohort H1 để tạo cache ảnh/chữ Stage 2."""
    h1_receipt = paths.h1_run / "receipt.json"
    release = write_json(paths.output / "encode-release.json", {
        "schema_version": "ds201-wiki1421-stage2-encode-release-v1",
        "decision": "APPROVED_STAGE2_QUERY_ONLY",
        "reviewer": "DS201 owner, approved RTX workflow for DEV_A96",
        "max_gpu_seconds": 480,
        "h1_receipt_sha256": file_sha256(h1_receipt),
        "role": "DEV_A96",
        "queries": 96,
    })
    jina = read_json(h1_receipt)["index_identity"]["encoder_revision"]
    components = paths.output / "components"
    invoke(script, "encode", {
        "h1-run": paths.h1_run, "cohorts": paths.h1_input / "cohorts.json",
        "out": components, "release": release, "dataset": paths.h1_input / "selected-A96",
        "encoder": paths.h1_input / "encoder" / jina,
        "encoder-receipt": paths.h1_input / "DEV_A96-run-input.json",
        "notebook": native_notebook(paths.h1_input),
        "native": paths.h1_input / "native", "hf-cache": paths.h1_input / "hub",
        "transformers-dir": paths.h1_input / "transformers451",
    }, env, 600)
    return components


def inference_release(plan_path: Path, args: dict[str, Path]) -> Path:
    """Ghim release của bốn arm vào plan và hai inventory runtime."""
    plan = read_json(plan_path)
    require(plan["phase"] in ("A", "STAGE2") and plan["role"] == "DEV_A96"
            and len(plan["queries"]) == 96 and len(plan["arms"]) == 4,
            "Release Kaggle chỉ áp dụng bốn arm trên DEV_A96")
    return write_json(plan_path.parent / "release.json", {
        "schema_version": "ds201-pangea-diagnostics-release-v1",
        "decision": "APPROVED",
        "reviewer": "DS201 owner, approved RTX workflow for DEV_A96",
        "plan_sha256": file_sha256(plan_path),
        "runtime_sha256": plan["identity"]["runtime_sha256"],
        "arm_cache_keys": {arm["name"]: arm["cache_key"] for arm in plan["arms"]},
        "arm_gpu_seconds_max": {arm["name"]: CUDA_SECONDS_PER_ARM for arm in plan["arms"]},
        "generation_calls_max": 384,
        "base_inventory_sha256": file_sha256(args["base-inventory"]),
        "vision_inventory_sha256": file_sha256(args["vision-inventory"]),
    })


def run_arms(paths: StageInputs, phase: str, plan_opts: dict[str, object],
             infer_opts: dict[str, Path], env: dict[str, str]) -> tuple[Path, Path]:
    """Lập plan, dùng chung generator cho bốn arm rồi chấm độc lập."""
    planner = paths.project / "scripts/run_pangea_rag_experiments.py"
    inference = paths.project / "scripts/run_pangea_rag_inference.py"
    phase_out = paths.output / phase
    phase_out.mkdir()
    invoke(planner, "plan", plan_opts | {"phase": phase, "out": phase_out / "plan"}, env, 120)
    plan = phase_out / "plan/plan.json"
    release = inference_release(plan, infer_opts)
    runs = phase_out / "runs"
    invoke(inference, "infer-arm", infer_opts | {"plan": plan, "release": release,
           "arm": "all", "out": runs}, env, 4 * CUDA_SECONDS_PER_ARM + 300)
    scores = phase_out / "scores.json"
    invoke(planner, "evaluate", {
        "plan": plan, "runs": runs, "scorer": paths.project / (
            "src/ds201_temporal_learning/ServiceAdapters/vcvqa_native/score_vqa.py"
        ),
        "inference": paths.h1_input, "evaluator": paths.graph / "evaluator", "out": scores,
    }, env, 180)
    return plan, scores


def execute(paths: StageInputs, status: dict) -> None:
    """Chỉ chạy Stage 2 sau khi H1 và chẩn đoán K cho đủ biên nhận."""
    paths.output.mkdir()
    script = paths.project / "scripts/run_wiki1421_stage2.py"
    h1_env = paths.h1_env | {
        "PYTHONPATH": paths.h1_env["PYTHONPATH"] + os.pathsep + str(paths.project / "src")
    }
    status["phase"] = "stage2_query_components"
    components = paths.cached_components or encode(paths, script, h1_env)
    status["phase"] = "dev_a96_budget"
    env, infer_opts = prepare_generator(paths)
    runtime = paths.output / "runtime.json"
    invoke(paths.project / "scripts/run_pangea_rag_inference.py", "describe-runtime",
           {"out": runtime}, env, 90)
    plan_opts = {
        "runtime": runtime, "cohorts": paths.h1_input / "cohorts.json",
        "rankings": paths.h1_run / "rankings.jsonl", "evidence": paths.h1_run / "evidence.jsonl",
        "h1-receipt": paths.h1_run / "receipt.json",
    }
    plan, scores = run_arms(paths, "A", plan_opts, infer_opts, env)
    policy = paths.output / "policy-a96.json"
    invoke(paths.project / "scripts/run_pangea_rag_experiments.py", "fit-gate", {
        "plan": plan, "scores": scores, "rankings": plan_opts["rankings"], "out": policy,
    }, env, 90)
    k_star = read_json(policy)["k_star"]
    require(k_star in (1, 2, 4), "Chưa khóa được K trên DEV_A96")
    status.update(phase="stage2_cpu_replay", k_star=k_star)
    replay = paths.output / "replay"
    invoke(script, "retrieve", {
        "bundle": paths.graph / "payload/full_crawl_mkg_gi_v1",
        "bundle-receipt": paths.graph / "bundle-receipt.json",
        "mapping": paths.project / "mapping/provenance-mapping.jsonl",
        "mapping-receipt": paths.project / "mapping/provenance-mapping-receipt.json",
        "corpus": paths.corpus, "h1-run": paths.h1_run, "cohorts": plan_opts["cohorts"],
        "components": components, "tokenizer": infer_opts["base-snapshot"], "k": k_star,
        "out": replay,
    }, env, 360)
    status["phase"] = "stage2_g1_answers"
    _, scores = run_arms(paths, "STAGE2", plan_opts | {"stage2-run": replay, "k": k_star,
                         "prompt": "P1"}, infer_opts, env)
    status.update(phase="complete", status="DEV_A96_E2E_COMPLETE",
                  stage2_scores_sha256=file_sha256(scores))
