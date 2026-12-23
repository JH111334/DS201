"""Chạy H1 query-only trên 64 nhóm ảnh Train đã khóa."""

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

INPUT_ROOT = Path("/kaggle/input")

OUTPUT = Path("/kaggle/working") / "h1-b64"


ROLE = "DEV_B64"

MAX_QUERIES = 64

MAX_H1_SECONDS = 480

KERNEL = "qh0205/ds201-h1-b64-rtx6000"

OWNER = "qh0205"

INPUT_DATASET = "ds201-h1-a96-20261210"

ASSETS_KERNEL = "ds201-h1-a96-offline-assets"

STAGE2_TREES = ('db36e06e7fa6ed9124e760d6287527f6cf1067ba452082252e148fa437b40ba7', '908b0cc7c2af0bf4c7dcc12d0e22ac34683902d1a766a499581261a4813690fe')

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

def native_args(work: Path, payload: Path, snapshot: Path, overlay: Path, train: Path) -> list[str]:
    return [
        "--role", ROLE,
        "--protocol", str(work / "protocol.json"),
        "--notebook", str(native_notebook(work)),
        "--native", str(work / "native"),
        "--cohorts", str(work / "cohorts.json"),
        "--selection", str(train / "selection.json"),
        "--dataset", str(train),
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

TRAIN_TREE_SHA = '95546441b529088d8d2f6788f74da2f9056633e53d3ff1b753d3646db25d6773'

B64_ZIP_SHA = "73d75f0464ea4df5861ddee768e1049fdd87d21954f2305fb92be86c2f3299c5"

TRAIN_DATASET = "ds201-h1-b64-input-20261211"


def b64_mount(work: Path) -> Path:
    """Kiểm đúng cây 64 ảnh và manifest Train trong dataset riêng."""
    root = mounted_dir(INPUT_ROOT / TRAIN_DATASET, INPUT_ROOT / "datasets" / OWNER / TRAIN_DATASET)
    archive = root / "b64-input.zip"
    path = root / "b64-input" if (root / "b64-input").is_dir() else root
    if archive.is_file():
        if file_sha(archive) != B64_ZIP_SHA:
            raise ValueError("B64 ZIP SHA mismatch")
        path = work / "selected-B64"
        with zipfile.ZipFile(archive) as package:
            if any(not (path / item).resolve().is_relative_to(path.resolve())
                   for item in package.namelist()):
                raise ValueError("B64 ZIP contains an invalid path")
            package.extractall(path)
    files = {
        item.relative_to(path).as_posix(): file_sha(item)
        for item in path.rglob("*") if item.is_file()
    }
    raw = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != TRAIN_TREE_SHA:
        raise ValueError("Cây B64 khác selection và ảnh đã ghim")
    return path


def publish(source: Path, status: str, label: str) -> dict:
    """Đọc lại artifact trước và sau khi ghi vào output riêng tư."""
    receipt = json.loads((source / "receipt.json").read_bytes())
    if (receipt["status"], receipt["role"], receipt["queries"]) != (status, ROLE, MAX_QUERIES):
        raise ValueError("Receipt chạy khác phạm vi B64")
    target = OUTPUT / label
    target.mkdir()
    shutil.copy2(source / "receipt.json", target / "receipt.json")
    allowed = ("queries.jsonl", "rankings.jsonl", "evidence.jsonl", "components.jsonl", "query_vectors.npy")
    for name, digest in receipt["artifacts_sha256"].items():
        if name not in allowed or file_sha(source / name) != digest:
            raise ValueError(f"Đầu ra H1 sai pin hoặc ngoài phạm vi: {name}")
        shutil.copy2(source / name, target / name)
        if file_sha(target / name) != digest:
            raise ValueError(f"Đầu ra H1 đổi byte sau ghi: {name}")
    return receipt


def run_h1(work: Path, status: dict) -> None:
    """Chạy preflight rồi cấp witness riêng cho native H1 B64."""
    verify_accelerator(status)
    status["phase"] = "mount"
    package = checked_input(INPUT_ROOT)
    helpers = extract_bundle(package, work)
    train = b64_mount(work)
    inputs = helpers.read(train / "input-receipt.json")
    if (
        inputs.get("role") != ROLE or inputs.get("max_queries") != MAX_QUERIES
        or inputs.get("compute_release") != "HOLD" or inputs["encoder_revision"] != helpers.REV
        or inputs["encoder_files"][helpers.WEIGHT] != helpers.WEIGHT_SHA
    ):
        raise ValueError("Receipt đầu vào khác H1 B64")
    status["phase"] = "assets"
    snapshot = work / "encoder" / helpers.REV
    assets = mounted_dir(INPUT_ROOT / ASSETS_KERNEL, INPUT_ROOT / "notebooks" / OWNER / ASSETS_KERNEL)
    status["encoder_weight_sha256"] = bind_weight(assets, snapshot, helpers)
    overlay = work / "transformers451"
    status["libraries"] = offline_overlay(assets, overlay)
    env = dict(os.environ, USE_TF="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_DATASETS_OFFLINE="1", PYTHONPATH=str(overlay))
    native = [sys.executable, "-B", str(work / "scripts/prepare_pangea_h1_evidence.py")]
    args = native_args(work, package.parent, snapshot, overlay, train)
    status["phase"] = "preflight"
    out = work / "preflight"
    subprocess.run(native + ["preflight", *args, "--receipt", str(train / "input-receipt.json"),
                             "--out", str(out)], check=True, env=env, timeout=240)
    result = publish(out, "INPUTS_CHECKED_NO_GPU", "preflight")
    witness = out / "receipt.json"
    status["preflight_receipt_sha256"] = file_sha(witness)
    if result["index_provenance"] != "RECONSTRUCTED_D2":
        raise ValueError("Preflight không khớp lineage D2 đã khóa")

    owner = "DS201 owner approved DEV_B64 evidence preparation in current chat"
    approval = OUTPUT / "index-review.json"
    helpers.write(approval, {
        "schema_version": "ds201-h1-derived-index-review-v1",
        "decision": "FROZEN_DERIVED_INDEX_REVIEWED",
        "scope": "H1_TRAIN_DEV_PROSPECTIVE",
        "role": ROLE, "reviewer": owner, "index_identity": result["index_identity"],
        "reproduction_witness_sha256": file_sha(witness),
    })
    released = OUTPUT / "h1-run-input.json"
    helpers.write(released, inputs | {"compute_release": "APPROVED_H1_QUERY_ONLY",
                  "reviewer": owner, "max_gpu_seconds": MAX_H1_SECONDS,
                  "index_approval_sha256": file_sha(approval)})
    status["phase"] = "h1_query_only"
    out = work / "output"
    subprocess.run(native + ["run", *args, "--receipt", str(released), "--out", str(out),
                             "--index-approval", str(approval), "--index-witness", str(witness)],
                   check=True, env=env, timeout=MAX_H1_SECONDS + 90)
    result = publish(out, "RUN_COMPLETE", "DEV_B64")
    status.update(status="H1_COMPLETE", phase="stage2_cache", queries=result["queries"],
                  index_identity=result["index_identity"], runtime_seconds=result["runtime_seconds"],
                  h1_receipt_sha256=file_sha(OUTPUT / "DEV_B64" / "receipt.json"))
    encode_cache(work, snapshot, overlay, train, released, env, status)


def encode_cache(work, snapshot, overlay, selected, encoder_receipt, env, status):
    """Tạo cache ảnh/chữ cho đúng 64 query H1 đã sinh."""
    slug = "ds201-stage2-a96-code"
    mount = mounted_dir(INPUT_ROOT / slug, INPUT_ROOT / "datasets" / OWNER / slug)
    project = mount / "stage2-code" if (mount / "stage2-code").is_dir() else mount
    tree = {p.relative_to(project).as_posix(): file_sha(p)
            for branch in ("configs", "mapping", "scripts", "src")
            for p in (project / branch).rglob("*") if p.is_file()}
    digest = hashlib.sha256(json.dumps(tree, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest not in STAGE2_TREES:
        raise ValueError(f"Stage 2 tree SHA mismatch: {digest}")
    native = OUTPUT / ROLE
    cache = OUTPUT / "components"
    release = OUTPUT / "encode-release.json"
    release.write_text(json.dumps({"schema_version": "ds201-wiki1421-stage2-encode-release-v1",
        "decision": "APPROVED_STAGE2_QUERY_ONLY", "reviewer": "DS201 owner authorization in current chat",
        "max_gpu_seconds": 480, "role": ROLE, "queries": MAX_QUERIES,
        "h1_receipt_sha256": file_sha(native / "receipt.json")}), encoding="utf-8")
    args = {"h1-run": native, "cohorts": work / "cohorts.json", "out": cache,
        "release": release, "dataset": selected, "encoder": snapshot,
        "encoder-receipt": encoder_receipt, "notebook": native_notebook(work),
        "native": work / "native", "hf-cache": work / "hub", "transformers-dir": overlay}
    argv = [v for k, p in args.items() for v in (f"--{k}", str(p))]
    subprocess.run([sys.executable, "-B", str(project / "scripts/run_wiki1421_stage2.py"),
        "encode", *argv], check=True, timeout=590,
        env=env | {"PYTHONPATH": os.pathsep.join((str(overlay), str(project / "src")))})
    receipt = json.loads((cache / "receipt.json").read_bytes())
    if receipt["status"] != "RUN_COMPLETE" or receipt["h1_receipt_sha256"] != file_sha(native / "receipt.json"):
        raise ValueError("B64 cache receipt mismatch")
    for name, sha in receipt["artifacts_sha256"].items():
        if file_sha(cache / name) != sha:
            raise ValueError(f"Cache SHA mismatch: {name}")
    status.update(status="B64_H1_CACHE_COMPLETE", phase="complete", stage2_source_sha256=digest,
                  cache_receipt_sha256=file_sha(cache / "receipt.json"))


def main() -> None:
    """Ghi rõ thiết bị thật, nguồn và trạng thái kể cả lúc dừng sớm."""
    OUTPUT.mkdir()
    status = {"status": "FAILED_OR_HOLD", "phase": "accelerator", "role": ROLE,
              "kernel": KERNEL, "training_executed": False, "competition": "generalist-gaming-agent",
              "started_at": datetime.now(timezone.utc).isoformat(),
              "launcher_sha256": file_sha(Path(__file__)), "train_tree_sha256": TRAIN_TREE_SHA}
    try:
        with tempfile.TemporaryDirectory(prefix="ds201-h1-b64-") as folder:
            run_h1(Path(folder), status)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
        status["error"] = str(exc)
    finally:
        status["ended_at"] = datetime.now(timezone.utc).isoformat()
        raw = json.dumps(status, ensure_ascii=False, indent=2) + "\n"
        (OUTPUT / "run-status.json").write_text(raw, encoding="utf-8")
        print(raw, flush=True)


if __name__ == "__main__":
    main()
