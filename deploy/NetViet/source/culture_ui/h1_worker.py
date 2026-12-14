"""Mã hóa truy vấn và truy xuất H1 trong tiến trình Transformers 4.51 riêng."""

from __future__ import annotations

import base64
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def normalized(v: Any) -> np.ndarray:
    """Chuẩn hóa từng vector giống notebook H1."""
    if hasattr(v, "detach"):
        v = v.detach().float().cpu().numpy()
    value = np.asarray(v, dtype=np.float32)
    if value.shape != (1, 1024) or not np.isfinite(value).all():
        raise ValueError("Jina trả vector không hợp lệ")
    return value / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1e-8)


def combine(image: np.ndarray, text: np.ndarray, generic: bool) -> np.ndarray:
    """Trộn ảnh và câu hỏi theo trọng số H1."""
    weight = 0.75 if generic else 0.70
    return normalized(weight * image + (1.0 - weight) * text)


class Hybrid:
    """Giữ Jina và chỉ mục BM25 cho toàn bộ phiên."""

    def __init__(self, root: Path) -> None:
        import prepare_pangea_h1_evidence as native
        import torch
        import transformers

        if transformers.__version__ != "4.51.3" or not torch.cuda.is_available():
            raise RuntimeError("H1 cần Transformers 4.51.3 và CUDA")
        sources = root / "native"
        pins = root / "DEV_A96-preflight-input.json"
        protocol = root / "protocol.json"
        native._checked_sha(pins, "e0f92c611fde365ad50ab0cda145d84ccfbb19ca56bac355694ef59ce91ab154")
        native._checked_sha(protocol, "08c00d23e6b22a89e0c4a229d176efb334fabfdde013a3ede44544bfad1fa97a")
        receipt = json.loads(pins.read_bytes())
        spec = json.loads(protocol.read_bytes())
        cfg = spec["h1_native"]
        notebook = sources / "Full_VietCultureVQA_CS406_Best_Flat_RAG_Train_Test.ipynb"
        native._checked_sha(notebook, cfg["notebook_sha256"])
        native._checked_sha(sources / "vcvqa_core.py", cfg["core_sha256"])
        native._checked_sha(sources / "vcvqa_eval_and_rag.py", cfg["eval_rag_sha256"])
        native._checked_sha(sources / "vcvqa_data_builder.py",
                            "7785cfb668be68771a91f16028efa7a0667887c90072626b3528d10125358e10")
        native._checked_sha(root / "corpus-wiki1421.jsonl", receipt["corpus_sha256"])
        native._checked_sha(root / "corpus-vectors.npy", receipt["index_sha256"])
        native._checked_sha(root / "row_map.json", receipt["row_map_sha256"])
        native._checked_sha(root / "filter_receipt.json", receipt["filter_sha256"])
        native._check_hf_cache(root / "hub", receipt["hf_dependencies"])
        encoder = root / "encoder" / receipt["encoder_revision"]
        native._snapshot_verified(encoder, receipt["encoder_files"])
        sys.path.insert(0, str(sources))
        import vcvqa_core as core
        import vcvqa_eval_and_rag as fusion

        self.core, self.fusion = core, fusion
        self.params = spec["inference_reference"]
        corpus = native._jsonl(root / "corpus-wiki1421.jsonl")
        self.by_id = native._unique(corpus, "id")
        native._check_row_map(corpus, native._json(root / "row_map.json"), spec)
        native._check_filter(corpus, native._json(root / "filter_receipt.json"), spec, receipt)
        vectors = native._read_index(root / "corpus-vectors.npy", len(corpus), 1024, normalized=True)
        self.index = torch.from_numpy(vectors.copy()).to("cuda:0")
        self.blocked = native._sha_indices(corpus)
        scope = dict(np=np, math=math, Counter=Counter, torch=torch, WIKI_CORPUS=corpus,
                     raw_text_vi=core.raw_text_vi, VietnameseBM25Retriever=core.VietnameseBM25Retriever,
                     SHA_TO_CORPUS_IDX={k: np.asarray(v, dtype=np.int32) for k, v in self.blocked.items()})
        helpers, _ = native.native_stage(json.loads(notebook.read_bytes()))
        exec(compile(helpers, str(notebook), "exec"), scope)
        self.root = root
        self.viqm = None
        self.rows = corpus
        self.bm25 = scope["run_fast_bm25"]
        self.build_sparse = scope["build_fast_bm25_index"]
        self.sparse = None
        self.corpus_sha = receipt["corpus_sha256"]
        old = json.JSONEncoder.default
        json.JSONEncoder.default = lambda obj, val: str(val).removeprefix("torch.") if isinstance(
            val, torch.dtype) else old(obj, val)
        revision = receipt["hf_dependencies"]["jinaai/jina-clip-implementation"]["revision"]
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = transformers.AutoModel.from_pretrained(
            str(encoder), trust_remote_code=True, local_files_only=True, code_revision=revision,
            torch_dtype=dtype,
        ).to("cuda:0").eval()

    def query(self, request: dict) -> dict:
        """Tính hai bảng xếp hạng, lọc tự khớp và hợp nhất RRF."""
        import torch
        query = request["query"]
        image = Image.open(io.BytesIO(base64.b64decode(request["png"]))).convert("RGB")
        prompts = self.core.raw_text_vi([query], "query")
        generic = self.core.is_generic_question_vi(prompts[0])
        with torch.inference_mode():
            text = normalized(self.model.encode_text(prompts, task="retrieval.query"))
            visual = normalized(self.model.encode_image([image]))
            fused = combine(visual, text, generic)
            scores = torch.from_numpy(fused).to("cuda:0") @ self.index.T
            blocked = self.blocked.get(query["image_sha256"], [])

        def rank(values: Any, k: int) -> list:
            if blocked:
                values[0, blocked] = -torch.inf
            vals, ids = torch.topk(values[0], k=k, sorted=True)
            return [{"id": self.rows[i]["id"], "doc_id": self.rows[i]["doc_id"], "score": v}
                    for v, i in zip(vals.tolist(), ids.tolist(), strict=True) if math.isfinite(v)]

        if "q3_image" in request:
            from culture_ui.viqm import ViQM, fuse
            if self.viqm is None:
                self.viqm = ViQM(self.root, self.core, len(self.rows))
            hits = fuse(self.fusion, rank(self.viqm.scores(request), 50), rank(scores, 50))
        else:
            dense = rank(scores, 20)
            if self.sparse is None:
                if (self.root / "bm25.json").exists():
                    from culture_ui.bm25_cache import load
                    self.sparse = load(self.root, len(self.rows), self.corpus_sha)
                else:
                    self.sparse = self.build_sparse(self.rows)
            sparse = self.bm25(*self.sparse, [query], top_k=20)[0]
            key = "w_bm25_generic" if self.core.is_generic_question_vi(query["question"]) else "w_bm25_entity"
            hits = self.fusion.reciprocal_rank_fusion(
                [sparse, dense], weights=[self.params[key], self.params["w_jina"]], rrf_k=60, top_k=20,
            )
        qid = query["query_id"]
        row = {"query_id": qid, "hits": hits}
        packet = self.fusion.export_flatten_evidence_packets(
            [qid], {qid: row}, self.by_id, passage_limit=4, max_candidate_docs=10,
        )[0]
        return dict(row=row, packet=packet, image=visual.tolist(), text=text.tolist())


if __name__ == "__main__":
    output = sys.stdout
    sys.stdout = sys.stderr
    engine = Hybrid(Path(sys.argv[1]))
    for line in sys.stdin:
        print(json.dumps(engine.query(json.loads(line)), allow_nan=False), file=output, flush=True)
