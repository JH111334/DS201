"""Kiểm giao tiếp Stage 2 giữa điều phối, xếp hạng và renderer."""

from __future__ import annotations

import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from ds201_temporal_learning.evidence.wiki1421_packets import native_passage, packet_variants
from ds201_temporal_learning.graph.wiki1421_queries import fuse_queries
from ds201_temporal_learning.graph.wiki1421_retrieval import (
    Candidate,
    Edge,
    Entity,
    RetrievalIndex,
    Scope,
)
from ds201_temporal_learning.ServiceAdapters.pangea_continuation import (
    native_modules,
    render_evidence,
)
from ds201_temporal_learning.ServiceAdapters.wiki1421_device import require_rtx_pro_6000
from ds201_temporal_learning.vqa.experiments import arms_for, file_sha256, json_bytes


class Tokenizer:
    """Mô phỏng ID ký tự để dùng cùng đường gọi renderer."""

    def encode(self, text: str, **_: object) -> list[int]:
        """Trả một ID cho mỗi ký tự."""
        return list(map(ord, text))

    def decode(self, ids: list[int], **_: object) -> str:
        """Khôi phục chuỗi từ ID fixture."""
        return "".join(map(chr, ids))


class Wiki1421PipelineTests(unittest.TestCase):
    """Chạy query hai modality qua bốn packet native."""

    def test_device_gate_refuses_t4_and_checks_cuda_zero(self) -> None:
        """Chặn cả CPU và T4 trước khi backend nạp model."""
        cuda = Mock()
        runtime = SimpleNamespace(cuda=cuda)
        cuda.is_available.return_value = False
        with self.assertRaisesRegex(ValueError, "chưa có CUDA"):
            require_rtx_pro_6000(runtime)
        cuda.get_device_name.assert_not_called()
        cuda.is_available.return_value = True
        cuda.get_device_name.return_value = "Tesla T4"
        with self.assertRaisesRegex(ValueError, "Tesla T4"):
            require_rtx_pro_6000(runtime)
        cuda.get_device_name.return_value = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
        self.assertIn("RTX PRO 6000", require_rtx_pro_6000(runtime))
        cuda.get_device_name.assert_called_with(0)

    def test_image_changes_both_fusions(self) -> None:
        """Cùng chữ và khác ảnh phải tác động tới hai biểu diễn."""
        image = np.asarray([[0, 1], [0, -1]], dtype=np.float32)
        text = np.asarray([[1, 0], [1, 0]], dtype=np.float32)
        q = fuse_queries(image, text, entity_image_weight=0.7, relation_image_weight=0.3)
        self.assertFalse(np.allclose(q.entity[0], q.entity[1]))
        self.assertFalse(np.allclose(q.relation[0], q.relation[1]))
        np.testing.assert_allclose(np.linalg.norm(q.entity, axis=1), [1, 1])

    def test_plan_reader_checks_each_arm_and_parent(self) -> None:
        """Planner tiêu thụ bốn file và từ chối shortlist bị sửa."""
        import sys
        from unittest.mock import patch

        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        with patch.object(sys, "path", [scripts, *sys.path]):
            from run_pangea_rag_experiments import stage2_inputs

        with TemporaryDirectory() as directory:
            root = Path(directory)
            h1, rankings, cohorts = (root / name for name in ("h1", "rankings", "cohorts"))
            for path in (h1, rankings, cohorts):
                path.write_bytes(path.name.encode())
            args = Namespace(k=1, h1_receipt=h1, rankings=rankings, cohorts=cohorts)
            artifacts = {}
            packet = {"query_id": "q", "candidate_doc_ids": ["d"], "passages": []}
            for name in ("B0", "B1", "B2", "B3"):
                path = root / f"{name}.jsonl"
                path.write_bytes(json_bytes(packet))
                artifacts[path.name] = file_sha256(path)
            receipt = {
                "schema_version": "ds201-wiki1421-stage2-v1",
                "scope": "STAGE2_DERIVED_DEV_PACKETS",
                "status": "RUN_COMPLETE",
                "role": "DEV_A96",
                "ablation": "none",
                "k": 1,
                "queries": 1,
                "h1_receipt_sha256": file_sha256(h1),
                "rankings_sha256": file_sha256(rankings),
                "cohorts_sha256": file_sha256(cohorts),
                "artifacts_sha256": artifacts,
            }
            manifest = root / "receipt.json"
            manifest.write_bytes(json_bytes(receipt))
            self.assertEqual(len(stage2_inputs(root, args, ["q"], {"q": packet})[1]), 4)
            graph = root / "B3.jsonl"
            graph.write_bytes(json_bytes({**packet, "candidate_doc_ids": ["other"]}))
            artifacts[graph.name] = file_sha256(graph)
            manifest.write_bytes(json_bytes(receipt))
            with self.assertRaisesRegex(ValueError, "shortlist"):
                stage2_inputs(root, args, ["q"], {"q": packet})

    def test_scope_renderer_fallback_and_mode_replay(self) -> None:
        """Evidence mới phải lọt renderer và lọc ảnh trùng trước budget."""
        scope = Scope("d", "r")
        span = "Lễ hội được tổ chức vào mùa xuân."
        units = {}
        for uid, text in (("u", "Giới thiệu lễ hội."), ("g", span)):
            units[uid] = dict(
                doc_id="d",
                revision_id="r",
                section_id="s",
                section_title="Thời điểm",
                title="Lễ hội",
                source_url="https://example.org/wiki",
                text=text,
            )
        quote = dict(
            doc_id="d",
            source_revision="r",
            section_key="s",
            quote=span,
            evidence_id="e",
            relation_id="rel",
            unit_ids=("g",),
            segments=[dict(unit_id="g", start=0, end=len(span))],
        )
        baseline = dict(
            query_id="q",
            candidate_doc_ids=["d"],
            passages=[native_passage("u", units["u"])],
        )
        vector = np.asarray([1, 0], dtype=np.float32)
        index = RetrievalIndex(
            [Entity("fest", ("Lễ hội",), (scope,), 0)],
            [Edge("rel", "fest", "lit_gi_1", scope, "e", ("g",), 0, verified=True)],
            vector[None, :],
            vector[None, :],
        )
        runner, _, _ = native_modules()
        tokenizer = Tokenizer()

        def render(rows):
            return render_evidence(runner, tokenizer, rows)

        outputs = []
        for blocked in (set(), {"g"}, set()):
            result = index.select(
                [Candidate("u", scope)], "Lễ hội", vector, vector, blocked_units=blocked
            )
            packets, trace = packet_variants(
                baseline,
                ["u"],
                result,
                units,
                {"e": quote},
                k=1,
                render=render,
            )
            outputs.append(packets)
            self.assertEqual(packets["B1"], packets["B2"])
            if blocked:
                self.assertEqual(packets["B2"], packets["B3"])
            else:
                self.assertTrue(trace["graph_sources"][0]["outside_h1_top20"])
                self.assertIn("Thời điểm: " + span, render(packets["B3"]["passages"]).text)
        self.assertEqual(outputs[0], outputs[2])
        self.assertEqual(
            [a.name for a in arms_for("STAGE2", 1, "P1", False)], ["B0", "B1", "B2", "B3"]
        )

    def test_guarded_k1_replaces_only_with_stronger_scoped_anchor(self) -> None:
        """Replay ưu tiên alias, giữ Flat khi đồng hạng hoặc thiếu nguồn hợp lệ."""
        scope = Scope("d", "r")
        unit = dict(
            doc_id="d",
            revision_id="r",
            section_id="s",
            title="",
            source_url="https://example.org/wiki",
        )
        span = "Lễ hội được tổ chức vào mùa xuân."
        units = {
            "u": {**unit, "text": "Giới thiệu lễ hội."},
            "g": {**unit, "text": span, "image_sha256": "matched"},
        }
        source = dict(
            doc_id="d",
            source_revision="r",
            section_key="s",
            quote=span,
            evidence_id="e",
            relation_id="rel",
            unit_ids=("g",),
            segments=[dict(unit_id="g", start=0, end=len(span))],
        )
        baseline = dict(
            query_id="q", candidate_doc_ids=["d"], passages=[native_passage("u", units["u"])]
        )
        vector = np.asarray([1, 0], dtype=np.float32)
        ranker = RetrievalIndex(
            [Entity("fest", ("Lễ hội",), (scope,), 0)],
            [Edge("rel", "fest", "literal", scope, "e", ("g",), 0, verified=True)],
            vector[None, :],
            vector[None, :],
        )
        runner, _, _ = native_modules()
        tokenizer = Tokenizer()
        for question, mentions, image_sha, expected in (
            ("Khi nào?", {}, None, "NO_SCOPED_GRAPH_ANCHOR"),
            ("Lễ hội diễn ra khi nào?", {"u": {"fest"}}, None, "FLAT_ANCHOR_AT_LEAST_AS_STRONG"),
            ("Lễ hội diễn ra khi nào?", {}, "matched", "NO_GRAPH_PASSAGE_FITS"),
            ("Lễ hội diễn ra khi nào?", {}, None, "STRONGER_SCOPED_GRAPH_ANCHOR"),
        ):
            with self.subTest(expected=expected):
                result = ranker.select([Candidate("u", scope)], question, vector, vector)
                packets, trace = packet_variants(
                    baseline,
                    ["u"],
                    result,
                    units,
                    {"e": source},
                    k=1,
                    render=lambda rows: render_evidence(runner, tokenizer, rows),
                    guarded_unit_entities=mentions,
                    query_image_sha256=image_sha,
                )
                self.assertEqual(trace["graph_selection"]["decision"], expected)
                self.assertEqual(packets["B1"], packets["B2"])
                self.assertEqual(packets["B3"] != packets["B2"], expected.startswith("STRONGER"))

    def test_gv_parity_rejects_mismatched_row_map_and_projection(self) -> None:
        """Chặn witness khác row map hoặc thiếu một dòng projection."""
        import sys
        from unittest.mock import patch

        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        with patch.object(sys, "path", [scripts, *sys.path]):
            from wiki1421_stage2_io import verify_gv_parity

        tables = {
            "visual_objects.jsonl": "object-hash",
            "visual_relations.jsonl": "relation-hash",
            "siglip_roi_row_map.jsonl": "roi-hash",
            "siglip_vrel_row_map.jsonl": "vrel-hash",
        }
        graph = {
            "build_run_signature": "build",
            "table_sha256": tables,
            "counts": {"visual_objects_total": 19, "visual_relations_total": 2},
        }
        receipt = {
            "status": "GV_CURATED_CPU_REPLAY_MATCHES_ACTIVE_GI_VISUAL_PROJECTION",
            "gi_build_signature": "build",
            "gi_zip_sha256_drive_and_config_match": "zip",
            "gi_visual_projection_comparison": {
                name: {"all_gi_fields_equal": True, "rows": count, "gi_sha256": tables[name]}
                for name, count in (("visual_objects.jsonl", 19), ("visual_relations.jsonl", 2))
            },
            "siglip_row_maps_three_way_match": {k: v for k, v in tables.items() if "row_map" in k},
        }
        verify_gv_parity(receipt, graph, "zip")
        wrong = json.loads(json.dumps(receipt))
        wrong["siglip_row_maps_three_way_match"]["siglip_vrel_row_map.jsonl"] = "changed"
        with self.assertRaisesRegex(ValueError, "Row map"):
            verify_gv_parity(wrong, graph, "zip")
        receipt["gi_visual_projection_comparison"]["visual_objects.jsonl"]["rows"] = 18
        with self.assertRaisesRegex(ValueError, "Projection"):
            verify_gv_parity(receipt, graph, "zip")


if __name__ == "__main__":
    unittest.main()
