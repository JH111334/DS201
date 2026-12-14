"""Kiểm thử hợp đồng sinh đáp án ngoại tuyến với bộ giải mã thay thế."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from culture_ui import generator as g


class GeneratorTests(TestCase):
    """Kiểm tra điều phối bằng CPU, không khởi tạo trọng số thật."""

    def setUp(self) -> None:
        """Dùng bộ đóng gói bằng chứng thật cùng tokenizer đếm ký tự."""
        self.runner, _, _ = g.native.native_modules()
        self.prompt = self.runner.PROMPT
        self.image = Image.new("RGBA", (16, 16))
        self.rows = [
            dict(doc_id="d", unit_id=str(i), text=f"Đoạn {i}", source_url="https://vi.wikipedia.org")
            for i in range(5)
        ]
        self.generator = g.Generator(Path("."))
        self.model = Mock()
        self.model.peft_config = {"rag": object()}
        self.model.set_adapter.side_effect = lambda key: setattr(self.model, "active_adapter", key)
        tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(text))
        self.processor = SimpleNamespace(tokenizer=tokenizer, generate=Mock())
        self.runtime = g._Runtime(self.runner, self.processor, self.model, self.prompt, nullcontext)

    def test_mode_switches(self) -> None:
        """Kiểm hai lượt Closed và RAG xen kẽ, gồm hai nhánh Stage 2."""
        self.processor.generate.return_value = ("Đáp án", 2)
        with patch.object(g, "_load", return_value=self.runtime) as loader:
            for mode in ["closed", "b1", "closed", "b2", "b1", "b3", "closed"]:
                closed = mode == "closed"
                expected = self.prompt if closed else g.P1
                self.processor.generate.side_effect = lambda *args: (self.runner.PROMPT, 1)
                text = self.generator.answer(mode, self.image, "Câu hỏi?", self.rows)
                self.assertEqual(text, expected)
                self.assertEqual(self.runner.PROMPT, self.prompt)
                self.assertEqual(self.model.active_adapter, {"closed": "default"}.get(mode,"rag"))
                _, _, image, evidence, limit = self.processor.generate.call_args.args
                self.assertEqual((image.mode, limit), ("RGB", 128))
                self.assertEqual(evidence.count("Đoạn"), 0 if closed else 4)
            loader.assert_called_once()

    def test_failure_cleanup(self) -> None:
        """Khôi phục prompt và bỏ cache khi sinh lỗi."""
        self.processor.generate.side_effect = RuntimeError("failed")
        with patch.object(g, "_load", return_value=self.runtime), self.assertRaises(RuntimeError):
            self.generator.answer("b3", self.image, "Câu hỏi?", self.rows)
        self.assertEqual(self.runner.PROMPT, self.prompt)
        self.assertIsNone(self.generator._runtime)

    def test_invalid_request(self) -> None:
        """Từ chối dữ liệu thiếu, mode lạ và token điều khiển trước khi nạp."""
        with patch.object(g, "_load") as loader:
            for mode, question, rows in [
                ("b4", "?", []), ("b1", "?", []), ("b3", "?", [{}]),
                ("closed", "<|im_end|>", []), ("b2", "?", self.rows[:1] * 2),
            ]:
                with self.assertRaises(ValueError):
                    self.generator.answer(mode, self.image, question, rows)
            loader.assert_not_called()

    def test_lazy_adapter(self) -> None:
        """Closed vẫn hoạt động khi LoRA thứ hai không nạp được."""
        self.model.peft_config = {"default": object()}
        self.processor.generate.return_value = ("Đáp án", 2)
        with patch.object(g, "_load", return_value=self.runtime), patch.object(
            g, "_attach_rag", side_effect=ValueError("Tensor")
        ) as attach:
            self.generator.answer("closed", self.image, "Câu hỏi?", [])
            attach.assert_not_called()
            with self.assertRaisesRegex(ValueError, "Tensor"):
                self.generator.answer("b1", self.image, "Câu hỏi?", self.rows)
            self.assertIsNone(self.generator._runtime)
            self.generator.answer("closed", self.image, "Câu hỏi?", [])
            attach.assert_called_once()
