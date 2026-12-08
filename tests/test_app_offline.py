"""Tests for offline DS201 demo UI and fail-closed vector ranking guards."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from SourceCode.app import compute_hsv_512, decode_rgb_image, rank_vectors

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "SourceCode" / "app.py"


class OfflineAppTests(unittest.TestCase):
    """Verify offline demo helpers, fail-closed metric checks, and Streamlit AppTest render."""

    def test_hsv_encoder_and_metric_mode_transitions(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (180, 90, 40)).save(buf, format="JPEG")
        img = decode_rgb_image(buf.getvalue(), max_edge=256)
        vec = compute_hsv_512(img)
        self.assertEqual(vec.shape, (512,))
        self.assertAlmostEqual(float(np.sum(vec)), 1.0, places=4)

        mat = np.eye(3, dtype=np.float32)
        q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        res_cos = rank_vectors(mat, q, metric="cosine", top_k=2)
        res_euc = rank_vectors(mat, q, metric="euclidean", top_k=2)
        res_cos_2 = rank_vectors(mat, q, metric="cosine", top_k=2)
        self.assertEqual(res_cos[0][0], 0)
        self.assertEqual(res_euc[0][0], 0)
        self.assertEqual(res_cos, res_cos_2)

        with self.assertRaisesRegex(ValueError, "UNSUPPORTED_SEARCH_METRIC"):
            rank_vectors(mat, q, metric="l1_invalid", top_k=2)

    def test_streamlit_app_renders_cleanly_offline(self) -> None:
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        self.assertEqual(list(app.exception), [])
        self.assertGreaterEqual(len(app.metric), 4)
        self.assertGreaterEqual(len(app.dataframe), 2)


if __name__ == "__main__":
    unittest.main()
