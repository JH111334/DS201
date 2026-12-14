"""Kiểm đường đi từ ảnh người dùng đến bộ sinh mà không khởi tạo GPU."""

import io
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

from culture_ui.live import Engine, respond
from culture_ui.notebook import direct


class QueryTest(unittest.TestCase):
    """Không dùng dự đoán mẫu cho các kiểm tra điều phối."""

    def setUp(self) -> None:
        """Tạo ảnh nhỏ trong bộ nhớ."""
        stream = io.BytesIO()
        Image.new("RGB", (17, 11)).save(stream, "PNG")
        self.image = stream.getvalue()
        self.engine = Engine(Path("."))
        self.engine.generator = Mock()
        self.engine.retriever = Mock()

    def test_route(self) -> None:
        """Đảm bảo ảnh thật và câu hỏi tự do đến đúng nhánh."""
        ask = direct(self.engine)
        question = "Địa điểm này có gì đặc biệt?"
        for mode in ("closed", "b1", "b2", "b3", "b1", "closed"):
            docs = [{"text": mode, "source_url": "https://vi.wikipedia.org/wiki/Test"}]
            self.engine.retriever.retrieve.return_value = docs
            self.engine.generator.answer.return_value = mode
            result = ask(self.image, question, mode)
            key, image, text, payload = self.engine.generator.answer.call_args.args
            self.assertEqual((key, image.size, text), (mode, (17, 11), question))
            self.assertEqual(payload, [] if key == "closed" else docs)
            self.assertEqual(result["answer"], mode)
            self.assertEqual(len(result["sources"]), len(payload))
        self.assertEqual(self.engine.retriever.retrieve.call_count, 4)

    def test_retriever_switch(self) -> None:
        """Closed chỉ hiển thị tư liệu, ba chế độ còn lại dùng tư liệu để trả lời."""
        ask = direct(self.engine)
        for mode in ("closed", "b1", "b2", "b3"):
            for rrf in (False, True, False):
                self.engine.retriever.reset_mock()
                self.engine.generator.answer.return_value = "Đáp án"
                docs = [{"text": "Tư liệu"}]
                self.engine.retriever.retrieve.return_value = docs
                result = ask(self.image, "Ở đâu?", mode, rrf=rrf)
                self.assertEqual(result["rrf"], rrf)
                self.assertEqual(result["used_evidence"], mode != "closed")
                self.assertEqual(bool(result["sources"]), rrf or mode != "closed")
                self.assertEqual(self.engine.generator.answer.call_args.args[3], [] if mode == "closed" else docs)
                if rrf or mode != "closed":
                    call = self.engine.retriever.retrieve.call_args
                    self.assertEqual((call.args[0], call.kwargs["rrf"]), (mode, rrf))
                else:
                    self.engine.retriever.retrieve.assert_not_called()
        self.assertIn("error", ask(self.image, "?", "b2", rrf="false"))

    def test_validation(self) -> None:
        """Chặn ảnh sai, chế độ lạ và câu hỏi trống."""
        ask = direct(self.engine)
        for image, question, mode in [(b"wrong", "?", "b2"), (self.image, " ", "closed"),
                                      (self.image, "?", "b0")]:
            self.assertIn("error", ask(image, question, mode))
        self.engine.generator.answer.assert_not_called()
        self.engine.retriever.retrieve.assert_not_called()

    def test_no_fallback(self) -> None:
        """Không đưa dữ liệu nội bộ lên giao diện nếu không thể suy luận."""
        self.engine.generator.answer.side_effect = ValueError("internal-failure")
        result = direct(self.engine)(self.image, "Đây là gì?", "closed")
        self.assertNotIn("internal-failure", str(result))
        self.assertNotIn("answer", result)
        self.assertIn("error", respond(Engine(None), {}))
