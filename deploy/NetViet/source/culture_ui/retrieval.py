"""Nối truy vấn ảnh trực tiếp với H1 và bộ xếp hạng Wiki1421."""

from __future__ import annotations

import atexit
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import numpy as np
from PIL import Image


def _request(image: Image.Image, question: str) -> dict:
    """Giữ SHA ảnh gốc để loại kết quả tự khớp trước khi thu nhỏ."""
    if not question.strip():
        raise ValueError("Thiếu câu hỏi")
    rgb = image.convert("RGB")
    digest = image.info.get("image_sha256") or hashlib.sha256(rgb.tobytes()).hexdigest()
    rgb.thumbnail((512, 512), Image.Resampling.BICUBIC)
    data = io.BytesIO()
    rgb.save(data, format="PNG")
    qid = hashlib.sha256((digest + question).encode()).hexdigest()
    query = {"query_id": qid, "id": qid, "image_sha256": digest, "question": question}
    return {"query": query, "png": base64.b64encode(data.getvalue()).decode("ascii")}


class Retriever:
    """Nạp một lần mỗi bộ truy xuất, giữ nguyên bộ sinh giữa các lượt."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.process: subprocess.Popen | None = None
        self.lock = Lock()
        self.graph = None
        self.last_id = None
        self.last_result: dict = {}
        atexit.register(self.close)

    def close(self) -> None:
        """Thu hồi tiến trình GPU kể cả khi hết thời gian chờ."""
        proc, self.process = self.process, None
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
            proc.stdin.close()
            proc.stdout.close()

    def _launch(self) -> subprocess.Popen:
        """Cô lập thư viện của Jina khỏi phiên bản dành cho LLaVA."""
        root = self.root
        overlay = root / "transformers451"
        if not (overlay / "transformers/__init__.py").is_file():
            raise FileNotFoundError("Thiếu môi trường Jina 4.51.3")
        env = os.environ | dict(
            PYTHONPATH=os.pathsep.join([str(overlay), *filter(None, sys.path)]),
            HF_HUB_CACHE=str(root / "hub"), TRANSFORMERS_CACHE=str(root / "hub"),
            HF_MODULES_CACHE=str(root / "hf_modules"), USE_TF="0",
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
        )
        return subprocess.Popen(
            [sys.executable, "-B", "-u", str(Path(__file__).with_name("h1_worker.py")), str(root)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True, encoding="utf8",
        )

    def _h1(self, request: dict) -> dict:
        """Gửi một câu hỏi qua pipe riêng với giới hạn thời gian."""
        qid = request["query"]["query_id"]
        key = (qid, "q3_image" in request)
        if self.last_id == key:
            return self.last_result
        if self.process is None or self.process.poll() is not None:
            self.close()
            self.process = self._launch()
        proc = self.process
        with ThreadPoolExecutor(1) as reader:
            try:
                proc.stdin.write(json.dumps(request) + "\n")
                proc.stdin.flush()
                line = reader.submit(proc.stdout.readline).result(timeout=600)
                if not line:
                    raise RuntimeError("Tiến trình truy xuất H1 đã dừng")
                result = json.loads(line)
                if result["row"]["query_id"] != qid or result["packet"]["query_id"] != qid:
                    raise ValueError("Kết quả truy xuất sai truy vấn")
            except Exception:
                self.close()
                raise
        self.last_result, self.last_id = result, key
        return result

    def _ready_graph(self) -> object:
        """Chỉ dùng gói đã đối chiếu trong ảnh Modal tương ứng."""
        from culture_ui.graph_cache import load
        return load(self.root, (self.root / "ready-graph.sha256").read_text("ascii"))

    def _load(self, ready: object | None = None) -> None:
        """Kiểm tra quan hệ giữa corpus, graph, tokenizer và ánh xạ nguồn."""
        import run_wiki1421_stage2 as s

        config = s.stage_config(self.root / "wiki1421-stage2.json")
        base = self.root / "graphdata"
        mapping = base / "source-map-v2"
        args = SimpleNamespace(
            bundle=base / "payload/full_crawl_mkg_gi_v1",
            bundle_receipt=base / "staging-receipt.json",
            corpus=base / "canonical/corpus_wiki1421.jsonl",
            mapping=mapping / "provenance-mapping.jsonl",
            mapping_receipt=mapping / "provenance-mapping-receipt.json",
        )
        if s.file_sha256(args.corpus) != s.file_sha256(self.root / "corpus-wiki1421.jsonl"):
            raise ValueError("Corpus của H1 và Stage 2 không khớp")
        self.fusion, self.settings = s.replay_settings("none", config)
        self.corpus = s.indexed(s.read_jsonl(args.corpus), "id")
        self.image_units: dict[str, set[str]] = {}
        for uid, unit in self.corpus.items():
            if key := unit.get("image_sha256"):
                self.image_units.setdefault(key, set()).add(uid)
        self.runner = s.native_modules()[0]
        self.tokenizer = s.verified_tokenizer(self.root / "tokenizer" / config["tokenizer"]["revision"], config)
        self.graph = ready if ready is not None else s.checked_loader(args, config)

    def _rerank(self, mode: str, query: dict, result: dict) -> list[dict]:
        """Áp dụng nhánh thực thể hoặc đồ thị rồi kiểm tra giới hạn bằng chứng."""
        import run_wiki1421_stage2 as s

        if self.graph is None:
            self._load()
        graph = self.graph
        digest = query["image_sha256"]
        vectors = s.fuse_queries(np.asarray(result["image"], dtype=np.float32),
                                 np.asarray(result["text"], dtype=np.float32), **self.fusion)
        baseline = s.limit_packet(result["packet"], 4)
        candidates = s.shortlist(result["row"], baseline, self.corpus, query)
        ranking = graph.index.select(
            candidates, query["question"], vectors.entity[0], vectors.relation[0],
            config=self.settings, unit_entities=graph.unit_entities,
            blocked_units=self.image_units.get(digest, ()),
        )
        variants, _ = s.packet_variants(
            baseline, [c.unit_id for c in candidates], ranking, self.corpus, graph.evidence,
            k=4, render=lambda rows: s.render_evidence(self.runner, self.tokenizer, rows),
            closed_route=False, query_image_sha256=digest,
        )
        return s.limit_packet(variants[mode.upper()], 4)["passages"]

    def retrieve(self, mode: str, image: Image.Image, question: str, *, rrf: bool = False) -> list[dict]:
        """Trả đúng các đoạn bằng chứng của nhánh đã chọn."""
        if mode == "closed" and not rrf:
            return []
        if mode not in {"closed", "b1", "b2", "b3"}:
            raise ValueError("Sai chế độ truy xuất")
        request = _request(image, question)
        if rrf:
            full = io.BytesIO()
            image.convert("RGB").save(full, format="PNG", compress_level=1)
            request["q3_image"] = base64.b64encode(full.getvalue()).decode("ascii")
        with self.lock:
            if (mode in ("b2", "b3") and self.graph is None
                    and (self.root / "ready-graph.json").is_file()):
                with ThreadPoolExecutor(1) as pool:
                    pending = pool.submit(self._ready_graph)
                    result = self._h1(request)
                    self._load(pending.result())
            else:
                result = self._h1(request)
            if mode in ("b1", "closed"):
                return result["packet"]["passages"][:4]
            return self._rerank(mode, request["query"], result)
