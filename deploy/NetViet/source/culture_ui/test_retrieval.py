"""Kiểm tra truy vấn H1 và định tuyến bốn chế độ trên CPU."""

import base64
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from culture_ui.h1_worker import combine
from culture_ui.retrieval import Retriever, _request


class RetrievalTest(unittest.TestCase):
    """Khóa quy tắc H1 và ảnh đi vào nhánh truy xuất."""

    def test_sparse(self) -> None:
        """Kiểm tra tải lại, sai corpus và hỏng tệp."""
        from culture_ui.bm25_cache import load, save

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pair = np.array([0, 2], np.int32), np.array([0.7, 0.3], np.float32)
            save(root, (3, {"lúa": pair, "ruộng": pair}), "sha")
            loaded = load(root, 3, "sha")
            for key in ("lúa", "ruộng"):
                for a, b in zip(pair, loaded[1][key], strict=True):
                    self.assertEqual(a.tobytes(), b.tobytes())
            with self.assertRaises(ValueError):
                load(root, 3, "invalid")
            (root / "bm25.npz").write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                load(root, 3, "sha")

    def test_mix(self) -> None:
        """Câu hỏi chung và cụ thể có trọng số ảnh khác nhau."""
        image, text = np.eye(2, 1024, dtype=np.float32)[:, None]
        for generic, weight in ((False, .70), (True, .75)):
            out = combine(image, text, generic)
            self.assertAlmostEqual(float(np.linalg.norm(out)), 1., places=5)
            self.assertAlmostEqual(float(out[0, 0] / out[0, 1]), weight / (1 - weight), places=5)

    def test_request(self) -> None:
        """Giữ SHA gốc và thu nhỏ ảnh theo cấu hình Jina."""
        image = Image.new("RGBA", (1024, 256))
        image.info["image_sha256"] = "9" * 64
        req = _request(image, "Ảnh gì?")
        with Image.open(io.BytesIO(base64.b64decode(req["png"]))) as rgb:
            self.assertEqual((rgb.mode, rgb.size), ("RGB", (512, 128)))
        self.assertEqual(req["query"]["image_sha256"], image.info["image_sha256"])
        self.assertNotEqual(req["query"], _request(image, "Lễ gì?")["query"])

    def test_branches(self) -> None:
        """Đổi chế độ không trộn packet cũ hoặc tự hạ xuống baseline."""
        with tempfile.TemporaryDirectory() as tmp:
            engine = Retriever(Path(tmp))
            image = Image.new("RGB", (32, 32))
            def ask(mode: str) -> list[dict]:
                return engine.retrieve(mode, image, "Đây là gì?")
            self.assertEqual(ask("closed"), [])
            with self.assertRaises(ValueError):
                ask("other")
            with self.assertRaises(FileNotFoundError):
                ask("b1")
            packet = {"packet": {"passages": [{"text": str(i)} for i in range(5)]}}
            with patch.object(engine, "_h1", return_value=packet), patch.object(
                engine, "_rerank", side_effect=lambda m, *_: [{"text": m}]
            ):
                for mode in ("b1", "b2", "b3", "b1"):
                    expected = packet["packet"]["passages"][:4] if mode == "b1" else [{"text": mode}]
                    self.assertEqual(ask(mode), expected)
