"""Kiểm CPU cho hợp đồng Dev, scorer A2, cache và bootstrap CulturalPangea."""

from __future__ import annotations

import hashlib
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ds201_temporal_learning.vqa.a2_experiment_scores import (
    compare_arms,
    fit_gate,
    gate_choice,
    gate_features,
    open_a2_scorer,
    paired_cluster_bootstrap,
    question_slice_metrics,
    read_run,
)
from ds201_temporal_learning.vqa.experiments import (
    PLAN_SCHEMA,
    RUN_SCHEMA,
    arm_cache_key,
    arms_for,
    file_sha256,
    fingerprint,
    json_bytes,
    limit_packet,
    load_arm_packets,
    normalize_roles,
    text_sha256,
    validate_plan,
)
from ds201_temporal_learning.vqa.oracle import (
    oracle_packets,
    review_cases,
    supports_rendered_intact,
)

ROOT = Path(__file__).resolve().parents[1]
SCORER = ROOT / "src/ds201_temporal_learning/ServiceAdapters/vcvqa_native/score_vqa.py"


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def query(qid: str, group: str, split: str = "validation") -> dict:
    return {"query_id": qid, "image_group_id": group, "image_sha256": digest(group), "split": split}


def packet(qid: str = "q1") -> dict:
    return {
        "query_id": qid,
        "candidate_doc_ids": ["d2", "d1"],
        "passages": [
            {"unit_id": "u2", "doc_id": "d2", "text": "Huế", "source_url": "https://example.com/2"},
            {
                "unit_id": "u1",
                "doc_id": "d1",
                "text": "Nhạc cung đình",
                "source_url": "https://example.com/1",
            },
        ],
    }


def scores(*values: float) -> dict:
    return {
        f"q{index}": {"token_f1": number, "em": int(number == 1.0)}
        for index, number in enumerate(values, 1)
    }


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_bytes(b"".join(json_bytes(row) for row in rows))


def oracle_review(source_sha: str, corpus_sha: str, content: str, qid: str = "q2") -> dict:
    return {
        "schema_version": "ds201-pangea-oracle-review-v1",
        "status": "OWNER_REVIEWED",
        "reviewer": "fixture-only reviewer",
        "reviewed_at_utc": "2026-12-09T00:00:00Z",
        "review_protocol_sha256": digest("fixture rubric"),
        "source_plan_sha256": source_sha,
        "corpus_sha256": corpus_sha,
        "cases": [
            {
                "query_id": qid,
                "supports": [
                    {
                        "unit_id": "canonical",
                        "start_utf8": 0,
                        "end_utf8": len(content.encode()),
                        "span_sha256": digest(content),
                    }
                ],
            }
        ],
    }


class OracleTests(unittest.TestCase):
    def test_owner_review_requires_pins_and_contains_no_answer_fields(self) -> None:
        a, corpus = digest("A"), digest("corpus")
        row = oracle_review(a, corpus, "Phủ của triều đình")
        self.assertEqual(list(review_cases(row, ["q2", "q1"], a, corpus)), ["q2"])
        with self.assertRaisesRegex(ValueError, "phụ trách"):
            review_cases({**row, "status": "WAITING_HUMAN_REVIEW"}, ["q2"], a, corpus)
        with self.assertRaisesRegex(ValueError, "corpus khác"):
            review_cases(row, ["q2"], a, digest("wrong"))
        with self.assertRaisesRegex(ValueError, "ngoài DEV_A96"):
            review_cases(row, ["q3"], a, corpus)
        row["cases"][0]["gold_answer"] = "fixture label"
        with self.assertRaisesRegex(ValueError, "chỉ chứa"):
            review_cases(row, ["q2"], a, corpus)

    def test_oracle_scope_rejects_thirteen_queries(self) -> None:
        a, corpus = digest("A"), digest("corpus")
        review = oracle_review(a, corpus, "reviewed")
        supports = review["cases"][0]["supports"]
        ids = [f"q{i}" for i in range(13)]
        review["cases"] = [{"query_id": qid, "supports": supports} for qid in ids]
        with self.assertRaisesRegex(ValueError, "12 query"):
            review_cases(review, ids, a, corpus)

    def test_utf8_span_origin_and_renderer_trace_must_match(self) -> None:
        text = "Huế là nguồn fixture."
        a, corpus = digest("A"), digest("corpus")
        row = oracle_review(a, corpus, text)
        cases = review_cases(row, ["q2"], a, corpus)
        sources = [
            {
                "id": "canonical",
                "doc_id": "d31",
                "text": text + " Phần ngoài span.",
                "source_url": "https://example.com/nguon",
            }
        ]
        packet_out = oracle_packets(cases, sources)[0]
        self.assertEqual(packet_out["passages"][0]["text"], text)
        self.assertEqual(set(packet_out), {"query_id", "candidate_doc_ids", "passages"})
        trace = {
            "unit_id": "canonical",
            "doc_id": "d31",
            "source_url": sources[0]["source_url"],
            "truncated": False,
            "rendered_text_sha256": digest(text),
        }
        self.assertTrue(supports_rendered_intact({"evidence_trace": [trace]}, packet_out))
        self.assertFalse(
            supports_rendered_intact({"evidence_trace": [{**trace, "truncated": True}]}, packet_out)
        )
        self.assertFalse(
            supports_rendered_intact(
                {"evidence_trace": [{**trace, "rendered_text_sha256": digest("Hu")}]}, packet_out
            )
        )
        self.assertFalse(supports_rendered_intact({}, packet_out))
        cases["q2"]["supports"][0]["span_sha256"] = digest("incorrect")
        with self.assertRaisesRegex(ValueError, "Sai SHA"):
            oracle_packets(cases, sources)

    def test_oracle_plan_reuses_two_closed_rows_without_charging_them(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exp_a = root / "A"
            exp_a.mkdir()
            corpus = root / "corpus.jsonl"
            content = "Nguồn fixture trước và sau."
            write_rows(
                corpus,
                [
                    {
                        "id": "canonical",
                        "doc_id": "d31",
                        "text": content,
                        "source_url": "https://example.com/nguon",
                    }
                ],
            )
            corpus_sha = file_sha256(corpus)
            source_path = exp_a / "plan.json"
            rows = [query(f"q{i}", f"img{i}") for i in (1, 2, 3)]
            pins = {"adapter_model_sha256": digest("parent")}
            runtime = {"generator": "synthetic runtime"}
            index_identity = {"corpus_sha256": corpus_sha}
            common = dict(
                queries_sha256=fingerprint(rows),
                runtime_sha256=fingerprint(runtime),
                index_identity_sha256=fingerprint(index_identity),
                baseline_pins_sha256=fingerprint(pins),
                protocol_sha256=digest("protocol"),
                roles_sha256=digest("roles"),
            )
            source = dict(
                schema_version=PLAN_SCHEMA,
                phase="A",
                role="DEV_A96",
                split="validation",
                queries=rows,
                identity=common,
                baseline_pins=pins,
                runtime=runtime,
                index_identity=index_identity,
                h1_receipt_sha256=digest("H1 fixture"),
                include_control=False,
                k_star=None,
                selected_prompt="P0",
                prompts={"P0": "base"},
            )
            arms = []
            for item in arms_for("A", None, "P0", False):
                path = exp_a / f"packets-K{item.k}.jsonl"
                write_rows(path, [limit_packet(packet(row["query_id"]), item.k) for row in rows])
                arm = dict(
                    name=item.name,
                    k=item.k,
                    adapter="A",
                    prompt="P0",
                    prompt_sha256=text_sha256("base"),
                    adapter_sha256=digest("parent"),
                    adapter_config_sha256=digest("cfg"),
                    packets_sha256=file_sha256(path),
                )
                arm["cache_key"] = arm_cache_key(common, arm)
                arms.append(arm)
            source["arms"] = arms
            source_path.write_bytes(json_bytes(source))
            closed = root / "closed"
            closed.mkdir()
            pred = closed / "predictions.jsonl"
            write_rows(
                pred,
                [
                    dict(
                        query_id=row["query_id"],
                        candidate_doc_ids=["d2", "d1"],
                        input_unit_ids=[],
                        prediction="fixture",
                        abstained=False,
                    )
                    for row in rows
                ],
            )
            (closed / "receipt.json").write_bytes(
                json_bytes(
                    dict(
                        schema_version=RUN_SCHEMA,
                        cache_key=arms[0]["cache_key"],
                        predictions_sha256=file_sha256(pred),
                    )
                )
            )
            rubric = root / "rubric.md"
            rubric.write_text("fixture rubric", encoding="utf-8")
            review_path = root / "review.json"
            review = oracle_review(file_sha256(source_path), corpus_sha, content, "q3")
            review["cases"].append(dict(review["cases"][0], query_id="q2"))
            review_path.write_bytes(json_bytes(review))
            module = runpy.run_path(str(ROOT / "scripts/run_pangea_rag_experiments.py"))
            out = root / "oracle"
            module["make_oracle_plan"](
                SimpleNamespace(
                    source_plan=source_path,
                    closed_run=closed,
                    corpus=corpus,
                    review=review_path,
                    review_protocol=rubric,
                    out=out,
                )
            )
            oracle = json.loads((out / "plan.json").read_bytes())
            ids = validate_plan(oracle)
            self.assertEqual(ids, ["q2", "q3"])
            self.assertEqual(oracle["generation_calls_max"], 2)
            self.assertEqual(oracle["cached_only_arms"], ["K0"])
            self.assertEqual(
                len(
                    read_run(
                        out / "runs/K0/predictions.jsonl",
                        out / "runs/K0/receipt.json",
                        oracle["arms"][0],
                        ids,
                    )
                ),
                2,
            )


class ExperimentContractTests(unittest.TestCase):
    def test_stage2_batch_checks_release_before_loading_once(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
                script = runpy.run_path(str(ROOT / "scripts/run_pangea_rag_inference.py"))
            context = script["execute"].__globals__
            args = SimpleNamespace(
                arm="all", plan=root / "plan.json", release=root / "release.json",
                adapter=root / "adapter", out=root / "out", inference=root / "inference",
                dataset=root / "dataset", base_snapshot=root / "base",
                vision_snapshot=root / "vision", base_inventory=root / "base.json",
                vision_inventory=root / "vision.json",
            )
            args.plan.write_bytes(b"plan")
            arms = [
                dict(name=f"B{i}", cache_key=digest(f"B{i}"), adapter_sha256="sha",
                     adapter_config_sha256="sha") for i in range(4)
            ]
            plan = dict(phase="STAGE2", arms=arms, identity={"runtime_sha256": fingerprint({})},
                        generation_calls_max=4, queries=[{"query_id": "q1", "image_sha256": "sha"}])
            release = dict(
                schema_version=script["RELEASE_SCHEMA"], decision="APPROVED", reviewer="reviewer",
                plan_sha256=file_sha256(args.plan), runtime_sha256=fingerprint({}),
                arm_cache_keys={arm["name"]: arm["cache_key"] for arm in arms},
                arm_gpu_seconds_max={arm["name"]: 60 for arm in arms}, generation_calls_max=4,
                base_inventory_sha256="sha", vision_inventory_sha256="sha",
            )
            wrong_release = release | {
                "arm_cache_keys": {"B0": arms[0]["cache_key"]},
                "arm_gpu_seconds_max": {"B0": 60},
            }
            with self.assertRaisesRegex(ValueError, "Arm chưa được duyệt"):
                script["execution_arms"](args, plan, wrong_release, ["q1"])
            arms[3]["adapter_sha256"] = "different"
            with self.assertRaisesRegex(ValueError, "cùng adapter"):
                script["execution_arms"](args, plan, release, ["q1"])
            arms[3]["adapter_sha256"] = "sha"

            def capture(arm_args, _runner, load, inputs, _gpu):
                self.assertEqual(arm_args.out, args.out / inputs.arm["name"])
                self.assertIs(load(), generator)

            generator = object()
            run_arm = Mock(side_effect=capture)
            with (
                patch.dict(context, {
                    "read_plan": Mock(return_value=(plan, ["q1"])),
                    "load_json": Mock(return_value=release),
                    "require_rtx_pro_6000": Mock(return_value="RTX PRO 6000"),
                    "runtime_document": Mock(return_value={}),
                    "file_sha256": Mock(side_effect=lambda path: (
                        release["plan_sha256"] if path == args.plan else "sha"
                    )),
                    "load_arm_packets": Mock(return_value=[{"query_id": "q1"}]),
                    "verify_images": Mock(),
                    "execute_arm": run_arm,
                    "load_generator": Mock(return_value=generator),
                }),
                patch("ds201_temporal_learning.ServiceAdapters.pangea_release.snapshot_manifest"),
                patch("ds201_temporal_learning.ServiceAdapters.pangea_continuation.verify_snapshot_path"),
            ):
                runner = SimpleNamespace(load_queries=Mock(return_value={"q1": {}}))
                script["execute"](args, runner, SimpleNamespace(MODEL_REV="base", VISION_REV="vision"))
                context["load_generator"].assert_called_once()
            self.assertEqual([call.args[0].arm for call in run_arm.call_args_list], ["B0", "B1", "B2", "B3"])

    def test_prompt_subset_and_image_overlap(self) -> None:
        selected = {
            "DEV_A96": [query("a", "ia")],
            "DEV_B64": [query("b", "ib")],
            "DEV_CONFIRM96": [query("c", "ic")],
            "DEV_PROMPT32": [query("a", "ia")],
        }
        self.assertEqual(normalize_roles(selected), selected)
        with self.assertRaisesRegex(ValueError, "Overlap"):
            normalize_roles(dict(selected, DEV_B64=[query("b", "ia")]))
        with self.assertRaisesRegex(ValueError, "tập con"):
            normalize_roles(dict(selected, DEV_PROMPT32=[query("c", "ic")]))
        with self.assertRaisesRegex(ValueError, "validation"):
            normalize_roles(dict(selected, DEV_B64=[query("b", "ib", "test")]))

    def test_packet_contract_refuses_judgment_and_duplicate_ids(self) -> None:
        raw = packet()
        self.assertEqual(limit_packet(raw, 0)["candidate_doc_ids"], ["d2", "d1"])
        self.assertEqual(limit_packet(raw, 1)["passages"][0]["unit_id"], "u2")
        raw["passages"][0]["relevance_grade"] = 2
        with self.assertRaisesRegex(ValueError, "schema đoạn"):
            limit_packet(raw, 1)
        raw = packet()
        raw["passages"][1]["unit_id"] = "u2"
        with self.assertRaisesRegex(ValueError, "trùng"):
            limit_packet(raw, 1)

    def test_matrix_has_no_test_path(self) -> None:
        self.assertEqual([arm.k for arm in arms_for("A", None, "P0", False)], [0, 1, 2, 4])
        self.assertEqual(len(arms_for("CONFIRM", 2, "P1", True)), 6)
        self.assertEqual(len(arms_for("P", 2, "P0", False)), 4)
        for args in (("TEST", 2, "P0", False), ("A", 2, "P0", False), ("B", 2, "P1", False)):
            with self.assertRaises(ValueError):
                arms_for(*args)

    def test_cache_changes_with_runtime_prompt_weights_and_adapter_config(self) -> None:
        arm = {
            "packets_sha256": digest("packet"),
            "adapter_sha256": digest("adapter"),
            "adapter_config_sha256": digest("config"),
            "prompt_sha256": digest("P0"),
        }
        identity = {"runtime_sha256": digest("runtime"), "queries_sha256": digest("query")}
        original = arm_cache_key(identity, arm)
        for field in arm:
            self.assertNotEqual(
                original, arm_cache_key(identity, {**arm, field: digest("different")})
            )
        for field in identity:
            self.assertNotEqual(
                original, arm_cache_key({**identity, field: digest("different")}, arm)
            )

    def test_validated_run_cannot_reorder_or_reuse_stale_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            predictions = root / "predictions.jsonl"
            receipt = root / "receipt.json"
            write_rows(predictions, [{"query_id": "q1"}, {"query_id": "q2"}])
            receipt.write_bytes(
                json_bytes(
                    {
                        "schema_version": RUN_SCHEMA,
                        "cache_key": digest("key"),
                        "predictions_sha256": file_sha256(predictions),
                    }
                )
            )
            arm = {"cache_key": digest("key")}
            self.assertEqual(len(read_run(predictions, receipt, arm, ["q1", "q2"])), 2)
            with self.assertRaisesRegex(ValueError, "thứ tự"):
                read_run(predictions, receipt, arm, ["q2", "q1"])
            with self.assertRaisesRegex(ValueError, "cache"):
                read_run(predictions, receipt, {"cache_key": digest("stale")}, ["q1", "q2"])
            predictions.write_bytes(b"{}\n")
            with self.assertRaisesRegex(ValueError, "SHA predictions"):
                read_run(predictions, receipt, arm, ["q1", "q2"])

    def test_packet_file_order_and_content_are_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / "packets-K1.jsonl"
            write_rows(file, [limit_packet(packet("q1"), 1), limit_packet(packet("q2"), 1)])
            arm = {"k": 1, "packets_sha256": file_sha256(file)}
            self.assertEqual(len(load_arm_packets(root, arm, ["q1", "q2"])), 2)
            with self.assertRaisesRegex(ValueError, "thứ tự"):
                load_arm_packets(root, arm, ["q2", "q1"])


class A2StatisticsTests(unittest.TestCase):
    def test_recognition_proxy_slice_preserves_paired_scores_and_route_rate(self) -> None:
        values = {"K0": scores(1, 0, 1), "K2": scores(0, 1, 1), "gate": scores(1, 1, 1)}
        stats = question_slice_metrics(
            "B",
            values,
            {"q1": "g1", "q2": "g2", "q3": "g3"},
            {"q1": "generic_heuristic", "q2": "generic_heuristic", "q3": "recognition"},
            choices={"q1": "K0", "q2": "K2", "q3": "K2"},
            replicates=64,
        )
        proxy = stats["slices"]["generic_heuristic_recognition_proxy"]
        self.assertEqual(
            (proxy["n"], proxy["routed_with_evidence_n"], proxy["route_rate"]), (2, 1, 0.5)
        )
        self.assertEqual(proxy["paired_contrasts"]["gate-K0"]["token_f1"]["estimate"], 0.5)
        self.assertEqual(proxy["paired_contrasts"]["gate-K0"]["em"]["estimate"], 0.5)
        self.assertEqual(stats["slices"]["other"]["route_rate"], 1)

    def test_cluster_bootstrap_resamples_whole_image_and_is_reproducible(self) -> None:
        diffs = {"a": 0.5, "b": 0.5, "c": -0.5}
        groups = {"a": "same-image", "b": "same-image", "c": "other"}
        result = paired_cluster_bootstrap(diffs, groups, 128)
        self.assertEqual(result, paired_cluster_bootstrap(diffs, groups, 128))
        self.assertEqual(result["ci95"], [-0.5, 0.5])
        self.assertEqual(result["image_groups"], 2)
        self.assertAlmostEqual(result["estimate"], 1 / 6)
        self.assertIsNone(paired_cluster_bootstrap(diffs, dict.fromkeys(diffs, "same"), 4)["ci95"])

    def test_interaction_and_conditioning_use_paired_query_effects(self) -> None:
        values = {
            "A0": scores(0.5, 0.5),
            "A1": scores(0.5, 0.5),
            "B0": scores(0.5, 0.5),
            "B1": scores(1.0, 0.0),
            "C0": scores(0.5, 0.5),
            "C1": scores(0.25, 0.25),
        }
        result = compare_arms("CONFIRM", values, {"q1": "i1", "q2": "i2"}, 64)
        self.assertEqual(result["evidence_utility"]["token_f1"]["estimate"], 0.0)
        self.assertEqual(result["evidence_utility"]["token_f1"]["ci95"], [-0.5, 0.5])
        self.assertEqual(result["conditioning_specific"]["token_f1"]["estimate"], 0.25)
        self.assertEqual(result["B1-A0"]["em_rescue"], {"n": 1, "denominator": 2})

    def test_gate_fits_on_a_and_uses_only_ranking_signal(self) -> None:
        value = {
            "K0": scores(1, 0, 0),
            "K1": scores(0, 1, 1),
            "K2": scores(0, 1, 1),
            "K4": scores(0, 1, 1),
        }
        features = {"q1": 0.0, "q2": 0.6, "q3": 0.8}
        policy = fit_gate(value, features, {"synthetic": True})
        self.assertEqual(policy["k_star"], 1)
        self.assertEqual(policy["calibration_mean_f1"], 1.0)
        choices = gate_choice(policy, {"tie": policy["threshold"], "empty": None, "clear": 0.9})
        self.assertEqual(choices, {"tie": "K0", "empty": "K0", "clear": "K1"})

    def test_rank_margin_uses_distinct_doc_and_valid_packet(self) -> None:
        choices = {
            "q1": {
                "hits": [
                    {"id": "u2", "doc_id": "d2", "score": 0.03},
                    {"id": "u3", "doc_id": "d2", "score": 0.02},
                    {"id": "u1", "doc_id": "d1", "score": 0.01},
                ]
            }
        }
        self.assertAlmostEqual(gate_features(choices, {"q1": packet()}, ["q1"])["q1"], 0.02)
        self.assertIsNone(gate_features(choices, {"q1": limit_packet(packet(), 0)}, ["q1"])["q1"])
        with self.assertRaisesRegex(ValueError, "không khớp"):
            gate_features({"q1": {"hits": choices["q1"]["hits"][:1]}}, {"q1": packet()}, ["q1"])

    def test_a2_scorer_is_byte_pinned_and_stays_validation(self) -> None:
        expected = "63e79fabde6d6198e181273d4868739b072570a3980f0c1c0c98acd5f02fc558"
        self.assertEqual(file_sha256(SCORER), expected)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inf, ev = root / "inference", root / "eval"
            inf.mkdir()
            ev.mkdir()
            write_rows(inf / "queries.jsonl", [{"query_id": name} for name in ("q1", "x1")])
            (inf / "splits.json").write_bytes(
                json_bytes({"query_ids": {"validation": ["q1"], "test": ["x1"]}})
            )
            write_rows(
                ev / "answer_refs.jsonl",
                [{"query_id": "q1", "answer": "Huế"}, {"query_id": "x1", "answer": "khóa"}],
            )
            pins = {
                "scorer_sha256": expected,
                "a2_revision": "synthetic",
                "queries_sha256": file_sha256(inf / "queries.jsonl"),
                "splits_sha256": file_sha256(inf / "splits.json"),
                "answer_refs_sha256": file_sha256(ev / "answer_refs.jsonl"),
            }
            (ev / "scope.json").write_bytes(
                json_bytes(
                    {
                        "source_revision": "synthetic",
                        "queries_sha256": pins["queries_sha256"],
                        "splits_sha256": pins["splits_sha256"],
                    }
                )
            )
            (ev / "FILES.json").write_bytes(
                json_bytes(
                    {
                        "files": [
                            {"file": name, "sha256": file_sha256(ev / name)}
                            for name in ("scope.json", "answer_refs.jsonl")
                        ]
                    }
                )
            )
            scorer, refs = open_a2_scorer(SCORER, pins, inf, ev, ["q1"])
            self.assertEqual(set(refs), {"q1"})
            self.assertEqual(scorer.answer_scores("  HUẾ… ", "Huế", False), (1, 1.0))
            self.assertEqual(scorer.answer_scores("Huế", "Huế", True), (0, 0.0))
            with self.assertRaisesRegex(ValueError, "validation"):
                open_a2_scorer(SCORER, pins, inf, ev, ["x1"])
