"""Chạy H1 DEV_A96 từ các nguồn riêng tư đã ghim trên Kaggle."""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

BUNDLE_SHA = "b7473ce6cdc4224aadc2126c91590eff9bc5051215a7ea6f4d452229fc956089"
BUNDLE_TREE_SHA = "e7e45f50aa192cc5b451a17fc294054da1da3fc897665c5ead6713f8f6ddf7ab"
PREFLIGHT_ONLY = False
STAGE2_SOURCE_SHA = '908b0cc7c2af0bf4c7dcc12d0e22ac34683902d1a766a499581261a4813690fe'
STAGE2_DATASET = "ds201-stage2-a96-code-v2"
RESUME_SOURCE = ('ds201-wiki1421-a96-e2e', '9e426baf8e1192d736a19ed6c9c3d2b3952019ed8a90d85d9a490c0843dc8eac', '202798b76b8cb2ae304eb06a4a8e020a076890db5810930fed61c9746a73bb55', '7bc8cec9cb7588ffbb91f933cf868d48e1c8308facb5e40df511d65f191686a1')
INPUT_ROOT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working") / "h1-dev-a96"
ROLE = "DEV_A96"
MAX_QUERIES = 96
MAX_H1_SECONDS = 480
KERNEL = "qh0205/ds201-wiki1421-a96-resume"
OWNER = "qh0205"
INPUT_DATASET = "ds201-h1-a96-20261210"
ASSETS_KERNEL = "ds201-h1-a96-offline-assets"

# Mỗi wheel ghim theo SHA-256 công bố trong metadata PyPI.
WHEELS = (
    ("transformers-4.51.3-py3-none-any.whl",
     "fd3279633ceb2b777013234bbf0b4f5c2d23c4626b05497691f00cfda55e8a83"),
    ("tokenizers-0.21.4-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
     "51b7eabb104f46c1c50b486520555715457ae833d5aee9ff6ae853d1130506ff"),
    ("huggingface_hub-0.36.2-py3-none-any.whl",
     "48f0c8eac16145dfce371e9d2d7772854a4f591bcb56c9cf548accf531d54270"),
    ("timm-1.0.31-py3-none-any.whl",
     "5bd50f7d0fe6d09bf9285ac2523234a1b7e6bf075c0be3e7aed09139fcb617c7"),
    ("einops-0.8.2-py3-none-any.whl",
     "54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193"),
    ("ftfy-6.3.1-py3-none-any.whl",
     "7c70eb532015cd2f9adb53f101fb6c7945988d023a085d127d1573dc49dd0083"),
    ("pyvi-0.1.1-py2.py3-none-any.whl",
     "e5e9e0e40ea1a556af12646c6b754f065342c86f1dfe84785ba926e1190c0bb7"),
    ("sklearn_crfsuite-0.5.0-py2.py3-none-any.whl",
     "9cb7a881969b6426d28ada69ada7eff4c789a3c508eafc32d39c0d078ce3bebc"),
    ("python_crfsuite-0.9.12-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
     "9f1641b9263c3cd1190711d0383d871b002ad325aa800fcf3c8583ef36f0bb07"),
)


def native_notebook(root: Path) -> Path:
    """Chọn duy nhất notebook Flat RAG trong gói đầu vào đã kiểm tra."""
    matches = [p for p in (root / "native").glob(
        "Full_VietCultureVQA_*Best_Flat_RAG_Train_Test.ipynb"
    ) if p.is_file() and not p.is_symlink()]
    if len(matches) != 1:
        raise ValueError(f"Expected one Flat RAG notebook, found {len(matches)}")
    return matches[0]


def file_sha(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def mounted_dir(*candidates: Path) -> Path:
    """Chấp nhận layout cũ và mới khi chúng trỏ cùng một mount."""
    found = {path.resolve(strict=True) for path in candidates if path.is_dir()}
    if len(found) != 1:
        raise ValueError(f"Kaggle cần đúng một mount: {candidates}")
    return found.pop()


def checked_input(root: Path) -> Path:
    """Xác minh ZIP gốc hoặc cây tệp Kaggle đã tự giải nén."""
    dataset = mounted_dir(root / INPUT_DATASET, root / "datasets" / OWNER / INPUT_DATASET)
    package = dataset / "inputs-a96.zip"
    if package.is_file():
        if file_sha(package) != BUNDLE_SHA:
            raise ValueError("Sai SHA-256 của inputs-a96.zip")
        return package
    expanded = dataset / "inputs-a96"
    members = {}
    for path in expanded.rglob("*"):
        if not path.is_file():
            continue
        if not path.resolve().is_relative_to(expanded.resolve()):
            raise ValueError("Tệp A96 trỏ ra ngoài dataset")
        members[path.relative_to(expanded).as_posix()] = file_sha(path)
    payload = json.dumps(members, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(payload).hexdigest() != BUNDLE_TREE_SHA:
        raise ValueError("Sai cây tệp đã ghim của inputs-a96")
    return expanded


def extract_bundle(package: Path, work: Path):
    """Đưa snapshot đã kiểm vào thư mục làm việc riêng."""
    if package.is_dir():
        shutil.copytree(package, work, dirs_exist_ok=True)
    else:
        with zipfile.ZipFile(package) as archive:
            if any(not (work / info.filename).resolve().is_relative_to(work)
                   for info in archive.infolist()):
                raise ValueError("Unexpected path in A96 bundle")
            archive.extractall(work)
    spec = importlib.util.spec_from_file_location("h1_a96_helpers", work / "launch_a96.py")
    if spec is None or spec.loader is None:
        raise ImportError("A96 launcher helpers are unavailable")
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    return helpers


def bind_weight(assets: Path, snapshot: Path, helpers) -> str:
    weight = (assets / "jina" / helpers.WEIGHT).resolve(strict=True)
    if weight.stat().st_size != helpers.WEIGHT_BYTES:
        raise ValueError("Sai kích thước của trọng số Jina")
    digest = file_sha(weight)
    if digest != helpers.WEIGHT_SHA:
        raise ValueError("Sai SHA-256 của trọng số Jina")
    (snapshot / helpers.WEIGHT).symlink_to(weight)
    return digest


def offline_overlay(assets: Path, overlay: Path) -> dict[str, str]:
    paths = [assets / "wheels" / filename for filename, _ in WHEELS]
    for path, (_, digest) in zip(paths, WHEELS, strict=True):
        if file_sha(path) != digest:
            raise ValueError(f"Sai SHA-256 của wheel: {path.name}")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--isolated", "--no-index",
         "--no-deps", "--no-cache-dir", "--disable-pip-version-check",
         "--target", str(overlay), *map(str, paths)],
        check=True, timeout=210,
    )
    expected = {
        name.replace("_", "-"): version
        for name, version, _ in (path.name.split("-", 2) for path in paths)
    }
    observed = {
        re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower(): dist.version
        for dist in importlib.metadata.distributions(path=[str(overlay)])
    }
    if observed != expected:
        raise ValueError("Môi trường wheel offline khác phiên bản đã ghim")
    return observed


def native_args(work: Path, payload: Path, snapshot: Path, overlay: Path) -> list[str]:
    return [
        "--role", ROLE,
        "--protocol", str(work / "protocol.json"),
        "--notebook", str(native_notebook(work)),
        "--native", str(work / "native"),
        "--cohorts", str(work / "cohorts.json"),
        "--selection", str(work / "DEV_A96.json"),
        "--dataset", str(work / "selected-A96"),
        "--queries", str(work / "queries.jsonl"),
        "--splits", str(work / "splits.json"),
        "--corpus", str(payload / "corpus-wiki1421.jsonl"),
        "--index", str(payload / "corpus-vectors.npy"),
        "--row-map", str(work / "row_map.json"),
        "--filter-receipt", str(work / "filter_receipt.json"),
        "--encoder", str(snapshot),
        "--hf-cache", str(work / "hub"),
        "--transformers-dir", str(overlay),
    ]


def release(work: Path, witness: Path, preflight: dict, inputs: dict, helpers) -> tuple[Path, Path]:
    if preflight["index_provenance"] != "RECONSTRUCTED_D2":
        raise ValueError("A96 preflight resolved an unexpected index lineage")
    owner = "DS201 owner in current Codex chat, conditional H1 DEV_A96 approval"
    approval = work / "index-review.json"
    helpers.write(approval, {
        "schema_version": "ds201-h1-derived-index-review-v1",
        "decision": "FROZEN_DERIVED_INDEX_REVIEWED",
        "scope": "H1_TRAIN_DEV_PROSPECTIVE",
        "role": ROLE,
        "reviewer": owner,
        "index_identity": preflight["index_identity"],
        "reproduction_witness_sha256": file_sha(witness),
    })
    approved = work / "DEV_A96-run-input.json"
    helpers.write(approved, inputs | {
        "compute_release": "APPROVED_H1_QUERY_ONLY",
        "reviewer": owner,
        "max_gpu_seconds": MAX_H1_SECONDS,
        "index_approval_sha256": file_sha(approval),
    })
    for path in (approval, approved):
        shutil.copyfile(path, OUTPUT / path.name)
    return approved, approval


def verify_accelerator(receipt: dict) -> None:
    """Xác nhận CUDA trên đúng thiết bị trước khi xử lý đầu vào."""
    import torch

    receipt["phase"] = "accelerator"
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle did not assign CUDA")
    gpu = torch.cuda.get_device_properties(0)
    receipt.update(gpu=gpu.name, gpu_memory_mib=gpu.total_memory // (1024 ** 2),
                   torch=torch.__version__, torch_cuda=torch.version.cuda,
                   bf16=torch.cuda.is_bf16_supported())
    print(f"Kaggle GPU: {gpu.name} ({receipt['gpu_memory_mib']} MiB)", flush=True)
    if "RTX PRO 6000" not in gpu.name.upper():
        raise RuntimeError("Kaggle assigned a different GPU than NvidiaRtxPro6000")
    if torch.ones(1, device="cuda:0").add(1).item() != 2:
        raise RuntimeError("CUDA smoke sai kết quả")


def stage2_mounts(work: Path, helpers) -> tuple[Path, Path, Path]:
    """Ghim source của Stage 2 và receipts CPU trước khi bắt đầu H1."""
    dataset = mounted_dir(INPUT_ROOT / STAGE2_DATASET,
                          INPUT_ROOT / "datasets" / OWNER / STAGE2_DATASET)
    nested = dataset / "stage2-code"
    source = nested if nested.is_dir() else dataset
    directories = ("configs", "mapping", "scripts", "src")
    members = {path.relative_to(source).as_posix(): file_sha(path)
               for key in directories for path in (source / key).rglob("*") if path.is_file()}
    tree = json.dumps(members, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(tree).hexdigest() != STAGE2_SOURCE_SHA:
        raise ValueError("Sai SHA cây source Stage 2")
    project = work / "stage2-code"
    for key in directories:
        shutil.copytree(source / key, project / key)
    mounts = [project]
    for slug in ("ds201-wiki1421-offline-assets", "ds201-culturalpangea-offline-assets"):
        mount = mounted_dir(INPUT_ROOT / slug, INPUT_ROOT / "notebooks" / OWNER / slug)
        if helpers.read(mount / "stage-receipt.json").get("status") != "STAGED_VERIFIED":
            raise ValueError(f"Chưa đủ asset: {slug}")
        mounts.append(mount)
    return tuple(mounts)


def continue_stage2(work: Path, payload: Path, mounts: tuple[Path, Path, Path],
                    env: dict[str, str], receipt: dict, prior: Path | None = None) -> None:
    """Nối H1 native sang Stage 2 và lưu kết quả dưới cùng phiên Kaggle."""
    project, graph, generator = mounts
    sys.path[:0] = [str(project / "scripts"), str(project / "src")]
    from run_wiki1421_kaggle import StageInputs, execute

    h1_run = OUTPUT / "h1-a96" if prior is None else prior / "h1-a96"
    components = None if prior is None else prior / "stage2/components"
    execute(StageInputs(project, work, h1_run, payload / "corpus-wiki1421.jsonl",
                        graph, generator, OUTPUT / "stage2", env, components), receipt)


def resume_stage2(work: Path, payload: Path, helpers, receipt: dict) -> None:
    """Kiểm hai receipt native của lượt trước trước khi dùng lại cache."""
    slug, run_digest, h1_digest, component_digest = RESUME_SOURCE
    previous = mounted_dir(INPUT_ROOT / slug, INPUT_ROOT / "notebooks" / OWNER / slug) / "h1-dev-a96"
    for relative, expected in (("run-status.json", run_digest), ("h1-a96/receipt.json", h1_digest),
                              ("stage2/components/receipt.json", component_digest)):
        if file_sha(previous / relative) != expected:
            raise ValueError(f"Receipt dùng lại sai SHA: {relative}")
    component_root = previous / "stage2/components"
    component = helpers.read(component_root / "receipt.json")
    if any(file_sha(component_root / name) != component["artifacts_sha256"][name]
           for name in ("image.npy", "text.npy")):
        raise ValueError("Cache Jina từ lượt trước sai SHA")
    receipt.update(status="H1_COMPLETE_STAGE2_PENDING", phase="stage2_resume",
                   native_receipt_sha256=h1_digest, component_receipt_sha256=component_digest,
                   resumed_from=f"{OWNER}/{slug}/1", queries=MAX_QUERIES)
    env = dict(os.environ, USE_TF="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_DATASETS_OFFLINE="1", PYTHONPATH="")
    continue_stage2(work, payload, stage2_mounts(work, helpers), env, receipt, previous)


def preflight_stage2(work: Path, payload: Path, mounts: tuple[Path, Path, Path],
                     env: dict[str, str]) -> None:
    """Kiểm code, graph, renderer và nguồn scorer trên Kaggle CPU."""
    project, graph, generator = mounts
    sys.path[:0] = [str(project / "scripts"), str(project / "src")]
    from ds201_temporal_learning.vqa.a2_experiment_scores import open_a2_scorer
    from run_wiki1421_kaggle import StageInputs, invoke, prepare_generator, read_json

    corpus = payload / "corpus-wiki1421.jsonl"
    paths = StageInputs(project, work, OUTPUT / "h1-a96", corpus, graph, generator, OUTPUT, env)
    generator_env, generator_inputs = prepare_generator(paths)
    llava_env = generator_env | {"PYTHONPATH": os.pathsep.join(
        (str(generator_inputs["llava-source"]), generator_env["PYTHONPATH"]))}
    subprocess.run([sys.executable, "-B", "-c", "from llava.model.language_model.llava_qwen import "
                    "LlavaQwenConfig, LlavaQwenForCausalLM"], env=llava_env, check=True, timeout=90)
    invoke(project / "scripts/run_wiki1421_stage2.py", "preflight", {
        "bundle": graph / "payload/full_crawl_mkg_gi_v1",
        "bundle-receipt": graph / "bundle-receipt.json", "corpus": corpus,
        "mapping": project / "mapping/provenance-mapping.jsonl",
        "mapping-receipt": project / "mapping/provenance-mapping-receipt.json",
    }, generator_env, 240)
    invoke(project / "scripts/run_pangea_rag_inference.py", "describe-runtime",
           {"out": OUTPUT / "stage2-runtime.json"}, generator_env, 90)
    ids = [row["query_id"] for row in read_json(work / "cohorts.json")["cohorts"]["DEV_A96"]]
    protocol = read_json(project / "configs/pangea-rag-continuation.json")
    open_a2_scorer(project / "src/ds201_temporal_learning/ServiceAdapters/vcvqa_native/score_vqa.py",
                   protocol, work, graph / "evaluator", ids)


def execute(work: Path, receipt: dict) -> None:
    """Kiểm runtime và đóng receipt trước khi mở H1 đã được duyệt."""
    if not PREFLIGHT_ONLY:
        verify_accelerator(receipt)
    receipt["phase"] = "input_bundle"
    package = checked_input(INPUT_ROOT)
    helpers = extract_bundle(package, work)
    unapproved = work / "DEV_A96-preflight-input.json"
    inputs = helpers.read(unapproved)
    if not (
        inputs["role"] == ROLE and inputs["max_queries"] == MAX_QUERIES
        and inputs["compute_release"] == "HOLD" and inputs["encoder_revision"] == helpers.REV
        and inputs["encoder_files"][helpers.WEIGHT] == helpers.WEIGHT_SHA
    ):
        raise ValueError("Payload differs from approved H1 DEV_A96 scope")
    receipt.update(bundle_sha256=BUNDLE_SHA, encoder_revision=helpers.REV,
                   bundle_form="EXPANDED_TREE" if package.is_dir() else "ZIP")
    if RESUME_SOURCE is not None:
        resume_stage2(work, package.parent, helpers, receipt)
        return

    receipt["phase"] = "weight_sha256"
    snapshot = work / "encoder" / helpers.REV
    assets = mounted_dir(INPUT_ROOT / ASSETS_KERNEL, INPUT_ROOT / "notebooks" / OWNER / ASSETS_KERNEL)
    receipt["encoder_weight_sha256"] = bind_weight(assets, snapshot, helpers)
    receipt["encoder_weight_bytes"] = helpers.WEIGHT_BYTES
    print(f"Jina SHA-256 verified: {receipt['encoder_weight_sha256']}", flush=True)

    receipt["phase"] = "dependency_overlay"
    overlay = work / "transformers451"
    receipt["libraries"] = offline_overlay(assets, overlay)
    env = dict(os.environ, USE_TF="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_DATASETS_OFFLINE="1", PYTHONPATH=str(overlay))
    subprocess.run([sys.executable, "-B", "-c",
                    "import transformers, pyvi; assert transformers.__version__=='4.51.3'"],
                   env=env, check=True, timeout=45)

    receipt["phase"] = "preflight"
    launcher = [sys.executable, "-B", str(work / "scripts/prepare_pangea_h1_evidence.py")]
    args = native_args(work, package.parent, snapshot, overlay)
    preflight = work / "preflight"
    subprocess.run(launcher + ["preflight", *args, "--receipt", str(unapproved),
                                "--out", str(preflight)], check=True, env=env, timeout=240)
    witness = preflight / "receipt.json"
    result = helpers.publish_outputs(preflight, OUTPUT / "preflight", "INPUTS_CHECKED_NO_GPU")
    receipt["preflight_receipt_sha256"] = file_sha(witness)
    print(f"Preflight passed for {result['queries']} queries", flush=True)
    stage2 = None
    if STAGE2_SOURCE_SHA is not None:
        receipt["phase"] = "stage2_mounts"
        stage2 = stage2_mounts(work, helpers)
    if PREFLIGHT_ONLY:
        if stage2 is not None:
            preflight_stage2(work, package.parent, stage2, env)
            receipt["stage2_runtime_sha256"] = file_sha(OUTPUT / "stage2-runtime.json")
        receipt.update(status="INPUTS_CHECKED_NO_GPU", queries=result["queries"])
        return

    receipt["phase"] = "native_h1_a96"
    approved, approval = release(work, witness, result, inputs, helpers)
    native = work / "native-output"
    subprocess.run(launcher + ["run", *args, "--receipt", str(approved), "--out", str(native),
                                "--index-approval", str(approval), "--index-witness", str(witness)],
                   check=True, env=env, timeout=MAX_H1_SECONDS + 90)
    output = helpers.publish_outputs(native, OUTPUT / "h1-a96", "RUN_COMPLETE")
    receipt.update(status="RUN_COMPLETE", phase="complete", queries=output["queries"],
                   index_provenance=output["index_provenance"],
                   runtime_seconds=output["runtime_seconds"],
                   native_receipt_sha256=file_sha(OUTPUT / "h1-a96/receipt.json"))
    if stage2 is not None:
        receipt.update(status="H1_COMPLETE_STAGE2_PENDING")
        continue_stage2(work, package.parent, stage2, env, receipt)


def main() -> None:
    if not OUTPUT.parent.is_dir() or not INPUT_ROOT.is_dir():
        raise RuntimeError("This launcher must run in Kaggle")
    OUTPUT.mkdir(exist_ok=False)
    receipt = {
        "status": "FAILED_OR_HOLD", "phase": "setup", "role": ROLE, "provider": "Kaggle",
        "kernel": KERNEL, "accelerator_requested": None if PREFLIGHT_ONLY else "NvidiaRtxPro6000",
        "internet_enabled": False, "competition": None if PREFLIGHT_ONLY else "generalist-gaming-agent",
        "asset_source": f"{OWNER}/{ASSETS_KERNEL}",
        "launcher_sha256": file_sha(Path(__file__)) if "__file__" in globals() else None,
        "python": sys.version.split()[0], "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_executed": False,
    }
    try:
        with tempfile.TemporaryDirectory(prefix="ds201-h1-a96-", dir="/tmp") as temp:
            execute(Path(temp), receipt)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        receipt["error"] = str(exc)
    finally:
        receipt["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        result = json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
        (OUTPUT / "run-status.json").write_text(result, encoding="utf-8")
        print(result, flush=True)


if __name__ == "__main__":
    main()
