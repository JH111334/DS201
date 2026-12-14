"""Điều phối một truy vấn trực tiếp, không truy cập nhãn hay dự đoán Test."""

from __future__ import annotations

import base64
import hashlib
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from PIL import Image, ImageOps

MODES = {"closed": "Closed", "b1": "RAG", "b2": "RAG + Entity", "b3": "Graph + Entity"}
LIMIT = 12 * 1024 * 1024
STATIC = Path(__file__).parent / "static"


def image_bytes(blob: str) -> bytes:
    """Chỉ nhận dữ liệu nhị phân đóng gói từ trình duyệt."""
    if not isinstance(blob, str) or len(blob) > LIMIT * 4 // 3 + 128:
        raise ValueError("Ảnh vượt quá 12 MB.")
    try:
        data = base64.b64decode(blob.partition(",")[2], validate=True)
    except ValueError as exc:
        raise ValueError("Không đọc được dữ liệu ảnh.") from exc
    if not 0 < len(data) <= LIMIT:
        raise ValueError("Hãy chọn ảnh có dung lượng tối đa 12 MB.")
    return data


def decode(data: bytes) -> Image.Image:
    """Giới hạn kích thước trước khi giải nén và giữ mã băm gốc."""
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as src:
            if src.width * src.height > 24000000 or getattr(src, "n_frames", 1) != 1:
                raise ValueError("Hãy chọn ảnh tĩnh tối đa 24 megapixel.")
            image = ImageOps.exif_transpose(src).convert("RGB")
    except (Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError("Không đọc được ảnh. Hãy chọn JPG, PNG hoặc WebP.") from exc
    image.info = {"image_sha256": hashlib.sha256(data).hexdigest()}
    return image


class Engine:
    """Chia sẻ trọng số và tuần tự hóa thao tác chuyển adapter."""

    def __init__(self, root: Path | None) -> None:
        self.root = root
        self.lock = threading.Lock()
        self.generator: Any = None
        self.retriever: Any = None

    def ask(self, payload: dict) -> dict:
        """Xử lý đúng một ảnh, một câu hỏi và một chế độ."""
        mode = payload.get("mode")
        question = payload.get("question")
        rrf = payload.get("rrf", False)
        if type(rrf) is not bool:
            raise ValueError("Tùy chọn truy xuất không hợp lệ.")
        if not isinstance(mode, str) or mode not in MODES:
            raise ValueError("Chế độ không hợp lệ.")
        if not isinstance(question, str) or not 0 < len(question.strip()) <= 500:
            raise ValueError("Hãy nhập câu hỏi từ 1 đến 500 ký tự.")
        question = question.strip()
        image = decode(image_bytes(payload.get("image", "")))
        if self.root is None:
            raise ValueError("Chưa kết nối GPU. Mở ứng dụng trong phiên Kaggle để nhận câu trả lời.")
        with self.lock:
            if self.generator is None:
                from culture_ui.generator import Generator
                self.generator = Generator(self.root)
            passages = []
            if mode != "closed" or rrf:
                if self.retriever is None:
                    from culture_ui.retrieval import Retriever
                    self.retriever = Retriever(self.root)
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        loading = pool.submit(self.generator.warmup)
                        passages = self.retriever.retrieve(mode, image, question, rrf=rrf)
                        loading.result()
                else:
                    passages = self.retriever.retrieve(mode, image, question, rrf=rrf)
                if not 1 <= len(passages) <= 4:
                    raise RuntimeError("invalid evidence budget")
            answer = self.generator.answer(mode, image, question, [] if mode == "closed" else passages)
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError("empty generation")
            sources = []
            for p in passages:
                url = p.get("source_url") or ""
                parsed = urlparse(url)
                valid = parsed.scheme == "https" and (parsed.hostname or "").endswith(".wikipedia.org")
                sources.append({"text": p["text"], "url": url if valid else ""})
            return {"answer": answer, "sources": sources, "mode": mode, "rrf": rrf,
                    "used_evidence": mode != "closed"}


def respond(engine: Engine, request: dict) -> dict:
    """Không đưa đường dẫn, dấu vết thực thi hoặc đầu vào vào thông báo lỗi."""
    import logging
    try:
        return engine.ask(request)
    except ValueError as exc:
        if exc.__traceback__ and exc.__traceback__.tb_next:
            frame = exc.__traceback__.tb_next
            while frame.tb_next:
                frame = frame.tb_next
            if frame.tb_frame.f_code.co_filename == __file__:
                return {"error": str(exc)}
    except Exception:
        logging.exception("Không thể xử lý truy vấn")
    return {"error": "Không thể tạo câu trả lời. Hãy kiểm tra mô hình và bộ truy xuất trong phiên GPU."}
