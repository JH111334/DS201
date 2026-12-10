"""Chuẩn bị graph Wiki1421 và môi trường CulturalPangea trên Kaggle CPU."""

import hashlib
import json
import os
import stat
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile, ZipInfo

ROOT = Path("/kaggle/working")
GRAPH_ID = "1ajVlFMacEt1QIJWyiaUebKp6EJFcuUc9"
GRAPH_BYTES = 512_094_849
GRAPH_SHA = "a340d14a7c4420da7a3930e260a25d39444950149585c19f80348eae3c1ec28e"
GRAPH_SIGNATURE = "229794693ec08bd4a1d4092159672f8d7abba22004d8703a4a1c106d4547262a"
GRAPH_PAYLOAD_BYTES = 1_256_544_124
CORPUS_SHA = "f34fa1f1faad20a977ccec229483a4209b79d38ea91944abecf0f36d6d52d422"
A2_ID = "1uu-MNCffIBgfNT0TDdFEkx4ivTs5nx-W"
A2_BYTES = 27_917_669
A2_SHA = "72178c7c4cec38ac03b12e69ab2fba72064d89fc87d2832c4410355611caeae7"
A2_REFS_SHA = "e17eebf23521ab19e9418ec679d7a55dc60b01dc1914f737ea0580c353eed392"
LLAVA_URL = "https://github.com/LLaVA-VL/LLaVA-NeXT.git"
LLAVA_REV = "bce12e479bc4dfee2b9c50c88137b01ff51bd483"
QFORMER_SHA = "bca4dbbc24bb2914abdf6b8620a6431b95e7842c2acde7efbd6ef325544bc85d"

# PyPI công bố SHA-256 và kích thước từng wheel. Torch giữ từ image Kaggle.
WHEELS = (
    ("transformers-4.57.6-py3-none-any.whl", 11_993_498,
     "4c9e9de11333ddfe5114bc872c9f370509198acf0b87a832a0ab9458e2bd0550"),
    ("tokenizers-0.22.2-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl", 3_274_982,
     "369cc9fc8cc10cb24143873a0d95438bb8ee257bb80c71989e3ee290e8d72c67"),
    ("peft-0.17.1-py3-none-any.whl", 504_896,
     "3d129d64def3d74779c32a080d2567e5f7b674e77d546e3585138216d903f99e"),
    ("accelerate-1.12.0-py3-none-any.whl", 380_935,
     "3e2091cd341423207e2f084a6654b1efcd250dc326f2a37d6dde446e07cabb11"),
    ("huggingface_hub-0.36.2-py3-none-any.whl", 566_395,
     "48f0c8eac16145dfce371e9d2d7772854a4f591bcb56c9cf548accf531d54270"),
    ("pillow-11.3.0-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.whl", 7_639_094,
     "f0f5d8f4a08090c6d6d578351a2b91acf519a54986c055af27e7a93feae6d3f1"),
)

GRAPH_FILES = {
    "full_crawl_mkg_gi_v1/graph/bge_m3_chunk_ids.json":
        "89b4e733a272caaf10688f3788c4310086950f8ce185ba384ea6c327855d97f5",
    "full_crawl_mkg_gi_v1/graph/bge_m3_chunk_row_map.jsonl":
        "688ba7c53f9868977fed82d72b326c4467d9d4507a978e39bf78a951cabff134",
    "full_crawl_mkg_gi_v1/graph/decisions/edge_decisions.jsonl":
        "2dc4173acdfd7584e149b68badbab0a318c8bd5c59d913e7df4bab716f263487",
    "full_crawl_mkg_gi_v1/graph/decisions/edge_decisions_qwen.jsonl":
        "2dc4173acdfd7584e149b68badbab0a318c8bd5c59d913e7df4bab716f263487",
    "full_crawl_mkg_gi_v1/graph/decisions/proposition_groups.jsonl":
        "e8b6bcf5abeb73113b78cd3133c65177292f3803f4bf7710609b5e0377cdd783",
    "full_crawl_mkg_gi_v1/graph/evidence_alignments.jsonl":
        "f59e31557bd6a9b0628be0d6c22a2c17d7e8f92c824d168285e5eeb39783d27e",
    "full_crawl_mkg_gi_v1/graph/graph_build_manifest.json":
        "f4d5feb1262f821ee30c2c0bc7aebc3d84f81d670eec54898cad32b882632e83",
    "full_crawl_mkg_gi_v1/graph/jinaclip_v2_gi_entity_row_map.jsonl":
        "243f363797339efeab076628b104f4098c0ccd002fde7dbbad11ca06c992bf74",
    "full_crawl_mkg_gi_v1/graph/jinaclip_v2_gi_relation_row_map.jsonl":
        "89c1ddbe93ed3a13bac45bec9328f852bd66d33a408ca87288b06f88eb320ae7",
    "full_crawl_mkg_gi_v1/graph/kg_entities.jsonl":
        "5b40f1b8ce4ae958a6c7fbb726cbec4617c54ebfa18419355cf904d9459628f0",
    "full_crawl_mkg_gi_v1/graph/kg_evidence.jsonl":
        "aae399d4d4f77bf116561b5cfbfffe01a3310d16a2d07766d1f3cab48f5efca6",
    "full_crawl_mkg_gi_v1/graph/kg_relations.jsonl":
        "2f865b324d5c0512b4c0a132709abbaa5db87b00f5ca7dfd63f65bb71e5297cf",
    "full_crawl_mkg_gi_v1/graph/siglip_roi_row_map.jsonl":
        "92f03b2c388dec8825a698b639516265e9b5fd3103a2570faca794046b28011b",
    "full_crawl_mkg_gi_v1/graph/siglip_row_map.jsonl":
        "9e3372776d42fd2aa8072e5948f6a0c077426ec7bbef75f2bf5b3a6f7a2d4c7b",
    "full_crawl_mkg_gi_v1/graph/siglip_vrel_row_map.jsonl":
        "db81e2a0e817b22c658e425fd993e3c6f32018a4b8b66c2b88881e330aab19ad",
    "full_crawl_mkg_gi_v1/graph/visual_object_vector_map.jsonl":
        "15180abfb72315f36c13661fceb64b0f4a774240045333be9831ced10344a7ec",
    "full_crawl_mkg_gi_v1/graph/visual_objects.jsonl":
        "a7f7901a5434f65d35794e5346a38a4e40bbd1f84f8a6df9fd78fe63442b744c",
    "full_crawl_mkg_gi_v1/graph/visual_relation_vector_map.jsonl":
        "bee709604dbe30c7b2922766bb2830c41b4aa226069bd2a22b4f4b80b5a776e0",
    "full_crawl_mkg_gi_v1/graph/visual_relations.jsonl":
        "b174161f0dc5d2f15649e678ed2bf10ffcef756081adc54d69abfc0eeaea6bef",
    "full_crawl_mkg_gi_v1/graph/vrel_trel_alignments.jsonl":
        "4ca55c5344c0228093a7c242f7fd8c20847f6b761c1466d077bd289c09abd584",
    "full_crawl_mkg_gi_v1/per_doc_graphs/gi_doc_index.json":
        "473d4ec0e8d9432b81f24080659aaa97815e4e1ba2579b5cde7ce6d7ea1b62cd",
    "full_crawl_mkg_gi_v1/per_doc_graphs/gi_subgraphs.jsonl":
        "8fb1d9a3659722495d848b5e1e9c5541e0e0e849f3eca31691f90b69f4b6df98",
    "full_crawl_mkg_gi_v1/embeddings/EMBEDDING_A4_RECEIPT.json":
        "e3a55123079be88c908eb0cc4b90edc27e006034aac9aa71f01ebf086c11765f",
    "full_crawl_mkg_gi_v1/embeddings/jinaclip_v2_gi_entity_embeddings.npy":
        "2da2f6f787a1afa399d79662be276e57d255b35b96df19360a6d6a2356a680c7",
    "full_crawl_mkg_gi_v1/embeddings/jinaclip_v2_gi_relation_embeddings.npy":
        "c3d627db3a87f6dba92fa92c9c7512c4269d7a677043d642a6fb302733f639f8",
    "full_crawl_mkg_gi_v1/embeddings/vector_manifest.json":
        "e3a55123079be88c908eb0cc4b90edc27e006034aac9aa71f01ebf086c11765f",
    "full_crawl_mkg_gi_v1/audit/HANDOVER_RELEASE_RECEIPT.json":
        "a73f16785f6d6f3ed0695a800e197888ec441a46a91980e42880821d713defe2",
    "full_crawl_mkg_gi_v1/audit/VERIFY_GI_OFFLINE_RECEIPT.json":
        "f5a85eaeb0fe53b00300654e08e714f444392b76102f4a103b5bc2c831ffc918",
    "full_crawl_mkg_gi_v1/audit/VERIFY_STAGE2_HANDOVER_RECEIPT.json":
        "ac0ccf5681bd9aae3b0c51cedbeaad635a09553dfdbe9c2d06ca9b3bfbebce5c",
    "full_crawl_mkg_gi_v1/audit/d2_article_topic_entities.jsonl":
        "12cf1179cc1953f2f7615878d94e48f782dbb1b505575be7cb6001b04a1db9ed",
    "full_crawl_mkg_gi_v1/audit/d2_local_mentions.jsonl":
        "ea103ece2738a87832dc2512abe41de2425c2bbcbca3fe56e8d35c0220ccc57b",
    "full_crawl_mkg_gi_v1/audit/d2_section_entity_mentions.jsonl":
        "98c4331c02c53a76c78679e39f9c60927098835e5e0d1c8484070714502812cf",
    "full_crawl_mkg_gi_v1/m0_matching/M0_MATCHING_SUMMARY.json":
        "6b220b3e80ef3ceeaed6043eb0ba62ea8db943efd88d8420dedee0218da70e89",
    "full_crawl_mkg_gi_v1/m0_matching/m0_occurrence_worklist.jsonl":
        "56029a9c649cc90c89927168423988fc9d1a41a250f605c1118ad2df63cac78a",
    "full_crawl_mkg_gi_v1/a1_output/A1_MATCHING_SUMMARY.json":
        "7b41c0d6d50cd0f773918fe6bab2a33c0dbb30bc858c971b39a72c8c4e719700",
    "full_crawl_mkg_gi_v1/A3_ASSEMBLY_RECEIPT.json":
        "f4d5feb1262f821ee30c2c0bc7aebc3d84f81d670eec54898cad32b882632e83",
}


def sha(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def download(url: str, path: Path, size: int, digest: str) -> None:
    """Đối soát byte nguồn trước khi mở archive hoặc công bố wheel."""
    subprocess.run(
        ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
         "--connect-timeout", "20", "--max-time", "450", "--retry-max-time", "900",
         "--max-filesize", str(size), "--output", str(path), url],
        timeout=940, check=True,
    )
    if path.stat().st_size != size or sha(path) != digest:
        raise ValueError(f"Sai byte hoặc SHA-256 của {path.name}")


def drive_url(file_id: str) -> str:
    return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"


def members(archive: ZipFile) -> dict[str, ZipInfo]:
    """Từ chối đường dẫn thoát, liên kết, tệp đặc biệt và tên trùng."""
    result: dict[str, ZipInfo] = {}
    normalized: set[str] = set()
    for info in archive.infolist():
        name = info.orig_filename.rstrip("/")
        path = PurePosixPath(name)
        mode = stat.S_IFMT(info.external_attr >> 16)
        if (
            not name or path.is_absolute() or any(part in ("", ".", "..") for part in name.split("/"))
            or "\\" in name or ":" in name or "\0" in name or name.casefold() in normalized
            or mode not in (0, stat.S_IFREG, stat.S_IFDIR)
        ):
            raise ValueError(f"Tệp ZIP không hợp lệ: {name}")
        normalized.add(name.casefold())
        if not info.is_dir():
            result[name] = info
    return result


def extract_verified(archive: ZipFile, info: ZipInfo, dest: Path, digest: str | None) -> str:
    """Giải nén đúng một thành phần đã chọn và tính SHA trong lúc ghi."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    observed = hashlib.sha256()
    with archive.open(info) as source, dest.open("xb") as target:
        while block := source.read(1024 * 1024):
            observed.update(block)
            target.write(block)
    found = observed.hexdigest()
    if dest.stat().st_size != info.file_size or (digest is not None and digest != found):
        raise ValueError(f"Tệp giải nén sai SHA-256 hoặc kích thước: {dest.name}")
    return found


def stage_graph(root: Path, work: Path) -> dict:
    archive_path = work / "graph.zip"
    download(drive_url(GRAPH_ID), archive_path, GRAPH_BYTES, GRAPH_SHA)
    target = work / "payload"
    with ZipFile(archive_path) as archive:
        info = members(archive)
        if sum(info[name].file_size for name in GRAPH_FILES) != GRAPH_PAYLOAD_BYTES:
            raise ValueError("Kích thước payload Wiki1421 khác biên nhận")
        for name, digest in GRAPH_FILES.items():
            extract_verified(archive, info[name], target / name, digest)
    target.rename(root / "payload")
    receipt = {
        "status": "KAGGLE_CPU_GRAPH_BYTES_VERIFIED",
        "drive_zip_file_id": GRAPH_ID,
        "zip_sha256": GRAPH_SHA,
        "build_run_signature": GRAPH_SIGNATURE,
        "staged_files_sha256": GRAPH_FILES,
        "h1_quote_audit": {"corpus_sha256": CORPUS_SHA},
    }
    write_json(root / "bundle-receipt.json", receipt)
    return {"bytes": GRAPH_PAYLOAD_BYTES, "files": len(GRAPH_FILES), "zip_sha256": GRAPH_SHA,
            "bundle_receipt_sha256": sha(root / "bundle-receipt.json")}


def stage_wheels(root: Path, work: Path) -> dict:
    """Chuẩn bị wheel cho Python 3.13 Linux. Giữ Torch của image GPU."""
    from urllib.request import urlopen

    target = work / "wheels"
    target.mkdir()
    result = {}
    for name, size, digest in WHEELS:
        distribution, version, _ = name.split("-", 2)
        with urlopen(f"https://pypi.org/pypi/{distribution}/{version}/json", timeout=25) as response:
            metadata = json.load(response)
        item = next(entry for entry in metadata["urls"] if entry["filename"] == name)
        if item["digests"]["sha256"] != digest or item["size"] != size:
            raise ValueError(f"Pin wheel khác PyPI: {name}")
        download(item["url"], target / name, size, digest)
        result[name] = digest
    target.rename(root / "wheels")
    return result


def stage_llava(root: Path, work: Path) -> dict:
    """Ghim checkout sạch và giữ metadata Git để backend kiểm revision."""
    checkout = work / "llava-source"
    checkout.mkdir()
    argv = ["git", "-C", str(checkout)]
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for args in (("init", "--quiet"), ("fetch", "--quiet", "--depth", "1", LLAVA_URL, LLAVA_REV),
                 ("checkout", "--quiet", "--detach", "FETCH_HEAD")):
        subprocess.run(argv + list(args), env=env, check=True, timeout=300)
    revision = subprocess.check_output(argv + ["rev-parse", "HEAD"], text=True, timeout=30).strip()
    qformer = checkout / "llava/model/multimodal_resampler/qformer.py"
    if revision != LLAVA_REV or sha(qformer) != QFORMER_SHA:
        raise ValueError("Checkout hoặc Q-Former LLaVA-NeXT khác pin")
    path = work / "llava-source.tar"
    with tarfile.open(path, "w") as archive:
        archive.add(checkout, arcname=checkout.name)
    path.rename(root / path.name)
    return {"revision": revision, "pristine_qformer_sha256": QFORMER_SHA,
            "tar_sha256": sha(root / path.name)}


def stage_evaluator(root: Path, work: Path) -> dict:
    """Chỉ xuất dữ liệu và manifest mà scorer A2 cần để chấm Dev."""
    archive_path = work / "a2.zip"
    download(drive_url(A2_ID), archive_path, A2_BYTES, A2_SHA)
    target = work / "evaluator"
    result = {}
    with ZipFile(archive_path) as archive:
        info = members(archive)
        for filename in ("answer_refs.jsonl", "scope.json", "FILES.json"):
            matches = [item for name, item in info.items()
                       if PurePosixPath(name).parts[-2:] == ("evaluator", filename)]
            if len(matches) != 1:
                raise ValueError(f"A2 cần đúng một evaluator/{filename}")
            digest = A2_REFS_SHA if filename == "answer_refs.jsonl" else None
            result[filename] = extract_verified(archive, matches[0], target / filename, digest)
    expected = {row["file"]: row["sha256"]
                for row in json.loads((target / "FILES.json").read_bytes())["files"]}
    if any(expected.get(name) != result[name] for name in ("answer_refs.jsonl", "scope.json")):
        raise ValueError("Manifest evaluator A2 không khớp")
    target.rename(root / "evaluator")
    return {"archive_sha256": A2_SHA, "files": result}


def main() -> None:
    if not ROOT.is_dir():
        raise ValueError("Cần runtime Kaggle CPU")
    receipt = {"status": "FAILED", "gpu_used": False, "staged": {}, "errors": {}}
    stages = {"graph": stage_graph, "wheels": stage_wheels, "llava": stage_llava,
              "evaluator": stage_evaluator}
    for key, stage in stages.items():
        try:
            with TemporaryDirectory(prefix=f".stage-{key}-", dir=ROOT) as temp:
                receipt["staged"][key] = stage(ROOT, Path(temp))
        except (OSError, ValueError, KeyError, StopIteration, BadZipFile, subprocess.SubprocessError) as error:
            receipt["errors"][key] = str(error)
        print(f"{key}: {'FAIL' if key in receipt['errors'] else 'PASS'}", flush=True)
    if receipt["staged"]:
        receipt["status"] = "PARTIAL_STAGING" if receipt["errors"] else "STAGED_VERIFIED"
    write_json(ROOT / "stage-receipt.json", receipt)
    print(json.dumps(receipt, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
