"""Chỉ mục BM25 gốc được đóng gói trước khi khởi chạy GPU."""

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    """Băm tệp nhị phân trong gói bất biến."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(root: Path, index: tuple, corpus_sha: str) -> None:
    """Lưu đúng thứ tự posting, không tuần tự hóa đối tượng Python."""
    count, terms = index
    cache = root / "bm25.npz"
    offsets = np.cumsum([0] + [len(ids) for ids, _ in terms.values()], dtype=np.int64)
    ids, scores = zip(*terms.values())
    np.savez(cache, offsets=offsets, ids=np.concatenate(ids), scores=np.concatenate(scores))
    metadata = dict(rows=count, terms=list(terms), sha256=digest(cache), corpus=corpus_sha)
    (root / "bm25.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf8")


def load(root: Path, count: int, corpus_sha: str) -> tuple:
    """Xác thực đầu vào và giữ nguyên số thực FP32 của notebook."""
    cache = root / "bm25.npz"
    meta = json.loads((root / "bm25.json").read_bytes())
    if meta["rows"] != count or meta["corpus"] != corpus_sha or digest(cache) != meta["sha256"]:
        raise ValueError("Chỉ mục BM25 không khớp corpus")
    with np.load(cache, allow_pickle=False) as data:
        offsets, ids, scores = data["offsets"], data["ids"], data["scores"]
    if (ids.dtype != np.int32 or scores.dtype != np.float32 or len(ids) != len(scores)
            or offsets[0] != 0 or offsets[-1] != len(ids) or not np.all(np.diff(offsets) > 0)):
        raise ValueError("Sai định dạng chỉ mục BM25")
    terms = {key: (ids[a:b], scores[a:b])
             for key, a, b in zip(meta["terms"], offsets[:-1], offsets[1:], strict=True)}
    if len(terms) != len(meta["terms"]):
        raise ValueError("Trùng từ khóa BM25")
    return count, terms


def build(root: Path) -> None:
    """Dựng trên CPU và so sánh toàn bộ chỉ mục sau khi đọc lại."""
    import prepare_pangea_h1_evidence as native

    source = root / "native"
    notebook = source / "Full_VietCultureVQA_CS406_Best_Flat_RAG_Train_Test.ipynb"
    corpus = root / "corpus-wiki1421.jsonl"
    pins = root / "DEV_A96-preflight-input.json"
    protocol = root / "protocol.json"
    native._checked_sha(pins, "e0f92c611fde365ad50ab0cda145d84ccfbb19ca56bac355694ef59ce91ab154")
    native._checked_sha(protocol, "08c00d23e6b22a89e0c4a229d176efb334fabfdde013a3ede44544bfad1fa97a")
    spec = json.loads(protocol.read_bytes())["h1_native"]
    corpus_sha = json.loads(pins.read_bytes())["corpus_sha256"]
    native._checked_sha(corpus, corpus_sha)
    native._checked_sha(notebook, spec["notebook_sha256"])
    native._checked_sha(source / "vcvqa_core.py", spec["core_sha256"])
    sys.path.insert(0, str(source))
    import vcvqa_core as core

    helpers, _ = native.native_stage(json.loads(notebook.read_bytes()))
    scope = dict(np=np, math=math, Counter=Counter, raw_text_vi=core.raw_text_vi,
                 VietnameseBM25Retriever=core.VietnameseBM25Retriever)
    exec(compile(helpers, str(notebook), "exec"), scope)
    index = scope["build_fast_bm25_index"](native._jsonl(corpus))
    save(root, index, corpus_sha)
    count, orig = index
    _, check = load(root, count, corpus_sha)
    if orig.keys() != check.keys() or any(
        x.dtype != y.dtype or x.tobytes() != y.tobytes()
        for key in orig for x, y in zip(orig[key], check[key], strict=True)
    ):
        raise ValueError("Sai khác chỉ mục sau khi đóng gói")
    print("BM25 verified", count, len(check), digest(root / "bm25.npz"), flush=True)


if __name__ == "__main__":
    build(Path("/models"))
