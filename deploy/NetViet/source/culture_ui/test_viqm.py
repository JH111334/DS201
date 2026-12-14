"""Kiểm thứ tự truy xuất và trọng số RRF."""
import base64
import io
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from culture_ui.retrieval import Retriever
from culture_ui.viqm import fuse


class QueryModes(TestCase):
    def test_rank_weights(self) -> None:
        """Thứ tự Q3 rồi Jina, lấy 50 ứng viên trước RRF."""
        fusion = Mock()
        q3, jina = list(range(65)), list(range(80, 140))
        fuse(fusion, q3, jina)
        fusion.reciprocal_rank_fusion.assert_called_once_with(
            [q3[:50], jina[:50]], weights=[0.55, 0.45], rrf_k=60, top_k=20
        )

    def test_separate_inputs(self) -> None:
        """Q3 nhận ảnh đủ kích thước, Jina dùng cạnh dài tối đa 512."""
        engine = Retriever(Path("."))
        img = Image.new("RGB", (978, 540))
        with patch.object(engine, "_h1", return_value={"packet": {"passages": [{"text": "A"}]}}) as send:
            for rrf in (False, True, False):
                engine.retrieve("b1", img, "Ở đâu?", rrf=rrf)
                req = send.call_args.args[0]
                self.assertEqual("q3_image" in req, rrf)
                if rrf:
                    with Image.open(io.BytesIO(base64.b64decode(req["q3_image"]))) as full:
                        self.assertEqual(full.size, img.size)
                with Image.open(io.BytesIO(base64.b64decode(req["png"]))) as preview:
                    self.assertEqual(preview.width, 512)
