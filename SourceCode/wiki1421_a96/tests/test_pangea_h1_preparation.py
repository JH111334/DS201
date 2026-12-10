from __future__ import annotations

import ast
import gzip
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


lineage = load_script("build_pangea_image_lineage")
h1 = load_script("prepare_pangea_h1_evidence")


class H1PreparationTests(unittest.TestCase):
    def test_query_only_worker_removes_corpus_encode_before_runtime(self) -> None:
        source = """
def main():
    model = AutoModel.from_pretrained('jinaai/jina-clip-v2', trust_remote_code=True)
    c_out = Path(job['corpus_vec_out'])
    if not c_out.is_file():
        encode_corpus()
    output_queries()
"""
        worker = h1.query_only_worker(source)
        self.assertIn("local_files_only=True", worker)
        self.assertIn("code_revision=job.get('encoder_code_revision')", worker)
        self.assertIn("output_queries()", worker)
        self.assertNotIn("encode_corpus()", worker)
        self.assertNotIn("corpus_vec_out", worker)
        self.assertIsInstance(ast.parse(worker), ast.Module)
        with self.assertRaises(ValueError):
            h1.query_only_worker(source.replace("jinaai/jina-clip-v2", "another/model"))

    def test_inventory_and_lineage_cross_split(self) -> None:
        paths = ["images/train/a.jpg", "images/validation/b.jpg", "images/test/c.jpg"]
        original = {
            "revision": "fixture",
            "files": [
                {"path": rel, "sha256": ("a" if i < 2 else "b") * 64, "source_checksum_match": True}
                for i, rel in enumerate(paths)
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "inventory.json.gz"
            data = gzip.compress(json.dumps(original).encode())
            p.write_bytes(data)
            hashes = lineage.verified_inventory(p, hashlib.sha256(data).hexdigest(), "fixture")
            with self.assertRaises(ValueError):
                lineage.verified_inventory(p, "0" * 64, "fixture")
        sample = {
            "a": {"image_path": paths[0]},
            "b": {"image_path": paths[1]},
            "c": {"image_path": paths[2]},
        }
        _, receipt = lineage.build_lineage(
            sample,
            {"train": ["a"], "validation": ["b"], "test": ["c"]},
            hashes.__getitem__,
        )
        self.assertEqual(receipt["cross_split_sha_groups"], 1)
        self.assertEqual(receipt["train_overlap"]["validation"]["records_with_train_sha"], 1)
        self.assertEqual(receipt["train_overlap"]["test"]["records_with_train_sha"], 0)

    def test_partner_row_map_and_filter_check_full_coverage(self) -> None:
        image_sha = "a" * 64
        corpus = [{"id": "u", "doc_id": "d", "image": "a.jpg", "image_sha256": image_sha}]
        protocol = {
            "h1_native": {"corpus_rows": 1, "corpus_docs": 1, "vector_dimension": 2},
            "wiki_release": "wiki",
            "corpus_sha256": "c" * 64,
        }
        receipt = {
            "index_provenance": h1._RECONSTRUCTED,
            "index_sha256": "b" * 64,
            "row_map_sha256": "d" * 64,
        }
        row_map = {
            "schema": h1._PARTNER_ROW_MAP,
            "release_id": "wiki",
            "corpus_sha256": protocol["corpus_sha256"],
            "total_rows": 1,
            "total_documents": 1,
            "unit_ids_in_row_order": ["u"],
            "rows": [
                {
                    "row": 0,
                    "unit_id": "u",
                    "doc_id": "d",
                    "image": "a.jpg",
                    "image_sha256": image_sha,
                }
            ],
        }
        h1._check_row_map(corpus, ["u"], protocol)
        h1._check_row_map(corpus, row_map, protocol)
        row_map["rows"][0]["row"] = 1
        with self.assertRaisesRegex(ValueError, "hàng 0"):
            h1._check_row_map(corpus, row_map, protocol)

        policy = {
            "exclude_exact_self_match": True,
            "corpus_sha256_to_row_indices": {image_sha: [0]},
        }
        filter_ = {
            "schema": h1._PARTNER_FILTER,
            "corpus": {"sha256": protocol["corpus_sha256"], "release_id": "wiki", "units": 1},
            "index": {"sha256": receipt["index_sha256"], "shape": [1, 2], "dtype": "float32"},
            "row_map": {"sha256": receipt["row_map_sha256"], "total_rows": 1},
            "filter_policy": policy,
        }
        self.assertEqual(h1._check_filter(corpus, filter_, protocol, receipt), h1._RECONSTRUCTED)
        with self.assertRaisesRegex(ValueError, "lineage"):
            h1._check_filter(corpus, filter_, protocol, {"index_provenance": h1._ORIGINAL})
        policy["corpus_sha256_to_row_indices"] = {image_sha: []}
        with self.assertRaisesRegex(ValueError, "mask SHA"):
            h1._check_filter(corpus, filter_, protocol, receipt)

    def test_derived_compute_requires_distinct_approval(self) -> None:
        protocol = {"corpus_sha256": "a" * 64}
        receipt = dict.fromkeys(h1._INDEX_KEYS, "b" * 64)
        receipt["compute_release"] = "APPROVED_H1_QUERY_ONLY"
        args = Namespace(index_approval=None, index_witness=None)
        with self.assertRaisesRegex(ValueError, "phê duyệt riêng"):
            h1._check_compute_release(args, protocol, receipt, h1._RECONSTRUCTED)
        with tempfile.TemporaryDirectory() as directory:
            args.index_approval = Path(directory) / "review.json"
            args.index_witness = Path(directory) / "preflight.json"
            witness = {
                "status": "INPUTS_CHECKED_NO_GPU",
                "scope": "H1_NATIVE_QUERY_ONLY",
                "index_provenance": h1._RECONSTRUCTED,
                "index_identity": h1._index_identity(protocol, receipt),
            }
            args.index_witness.write_text(json.dumps(witness), encoding="utf-8")
            approval = {
                "schema_version": "ds201-h1-derived-index-review-v1",
                "decision": "FROZEN_DERIVED_INDEX_REVIEWED",
                "scope": "H1_TRAIN_DEV_PROSPECTIVE",
                "reviewer": "fixture-reviewer",
                "index_identity": h1._index_identity(protocol, receipt),
                "reproduction_witness_sha256": h1.sha256(args.index_witness),
            }
            args.index_approval.write_text(json.dumps(approval), encoding="utf-8")
            receipt["index_approval_sha256"] = h1.sha256(args.index_approval)
            h1._check_compute_release(args, protocol, receipt, h1._RECONSTRUCTED)
            with self.assertRaisesRegex(ValueError, "SHA lineage"):
                h1._check_compute_release(
                    args, {"corpus_sha256": "d" * 64}, receipt, h1._RECONSTRUCTED
                )
            args.index_witness.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sai SHA"):
                h1._check_compute_release(args, protocol, receipt, h1._RECONSTRUCTED)

    def test_dependency_cache_rejects_changed_refs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            revision = "a" * 40
            dependencies = {}
            for repo, names in h1._DEPENDENCY_FILES.items():
                base = root / ("models--" + repo.replace("/", "--"))
                snapshot = base / "snapshots" / revision
                snapshot.mkdir(parents=True)
                ref = base / "refs" / "main"
                ref.parent.mkdir()
                ref.write_text(revision, encoding="utf-8")
                files = {}
                for name in names:
                    p = snapshot / name
                    p.write_text(name, encoding="utf-8")
                    files[name] = h1.sha256(p)
                dependencies[repo] = {"revision": revision, "files": files}
            h1._check_hf_cache(root, dependencies)
            ref.write_text("b" * 40, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "refs/main"):
                h1._check_hf_cache(root, dependencies)

    def test_matrix_checked_on_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "fixture.npy"
            np.save(p, np.array([[0.2, 0.3]], dtype=np.float32), allow_pickle=False)
            self.assertEqual(h1._read_index(p, 1, 2).shape, (1, 2))
            with self.assertRaisesRegex(ValueError, "L2"):
                h1._read_index(p, 1, 2, normalized=True)
            with self.assertRaisesRegex(ValueError, "dtype"):
                h1._read_index(p, 1, 3)
            np.save(p, np.array([[float("nan"), 0.3]], dtype=np.float32), allow_pickle=False)
            with self.assertRaisesRegex(ValueError, "NaN/Inf"):
                h1._read_index(p, 1, 2)


if __name__ == "__main__":
    unittest.main()
