"""Kiểm thử hợp đồng trên mã thật và các ví dụ vi phạm độc lập."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.check_architecture import CONTRACT, ROOT, Contract, check, rank


class ArchitectureTest(unittest.TestCase):
    """Kiểm tra phân tầng mà không nhập các thư viện của mô hình."""

    def setUp(self) -> None:
        """Đọc lại hợp đồng để mỗi ca có dữ liệu riêng."""
        self.contract: Contract = json.loads(CONTRACT.read_bytes())

    def test_repository(self) -> None:
        """Bao phủ cả thư mục con và phát hiện cấu hình cục bộ đã cũ."""
        self.assertEqual(self.contract["script_import_root"], "SourceCode")
        modules, edges = check(ROOT, self.contract)
        self.assertGreater(modules, 0)
        self.assertGreater(edges, 0)
        installed = ROOT / ".agents" / CONTRACT.name
        if installed.exists():
            self.assertEqual(json.loads(installed.read_bytes()), self.contract)

    def test_boundaries(self) -> None:
        """Các tầng chính phải tách biệt kể cả khi không có import ngược."""
        chain = (
            "SourceCode.errors",
            "SourceCode.encoders.text_encoder",
            "SourceCode.contracts",
            "SourceCode.preprocessing.wiki_ingest_contracts",
            "SourceCode.baseline.flat_hybrid_search",
            "SourceCode.development.topk_graph_search",
            "SourceCode.pipeline_orchestrator",
            "SourceCode.preprocessing.data_processor",
            "SourceCode.app",
            "scripts.check_architecture",
            "tests.test_architecture",
        )
        ranks = [rank(name, self.contract["layers"]) for name in chain]
        self.assertEqual(ranks, sorted(set(ranks)))

    def test_unclassified_and_ambiguous(self) -> None:
        """Phát hiện mô-đun bỏ sót hoặc bị hai quy tắc cùng nhận."""
        layers = self.contract["layers"]
        with self.assertRaises(ValueError):
            rank("SourceCode.unknown", layers)
        with self.assertRaises(ValueError):
            rank("SourceCode.app", [*layers, {"rank": 0, "globs": ["SourceCode.*"]}])

    def test_import_direction(self) -> None:
        """Chấp nhận chiều hợp lệ, từ chối cả import ngược bên trong hàm."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "SourceCode"
            source.mkdir()
            core = source / "contracts.py"
            app = source / "app.py"
            core.write_text("", encoding="utf-8")
            app.write_text("import SourceCode.contracts\n", encoding="utf-8")
            self.assertEqual(check(root, self.contract), (2, 1))
            for statement in (
                "import SourceCode.app",
                "from . import app",
                "def load():\n    import app",
            ):
                with self.subTest(statement=statement):
                    core.write_text(statement + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, " -> SourceCode.app"):
                        check(root, self.contract)

    def test_nested_source_root(self) -> None:
        """Tên gói rút gọn vẫn phải tuân thủ phân tầng trong bản chạy riêng."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "SourceCode/ragaware_final/runtime/project/src/ds201_temporal_learning"
            inner = package / "graph/wiki1421_retrieval.py"
            outer = package / "evidence/wiki1421_packets.py"
            for path in (inner, outer):
                path.parent.mkdir(parents=True, exist_ok=True)
            inner.write_text("", encoding="utf-8")
            outer.write_text("import ds201_temporal_learning.graph.wiki1421_retrieval\n", encoding="utf-8")
            self.assertEqual(check(root, self.contract), (2, 1))
            inner.write_text("import ds201_temporal_learning.evidence.wiki1421_packets\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, " -> "):
                check(root, self.contract)
