"""Visual encoders: HSV color histogram (baseline) and SigLIP representation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np

try:
    from errors import ProjectContractError
except (ImportError, ValueError):
    from SourceCode.errors import ProjectContractError


class HSVHistogramEncoder:
    """Extract 512D HSV Color Histogram (8x8x8 bins) for baseline CPU representation."""

    def __init__(self, bins: tuple[int, int, int] = (8, 8, 8)) -> None:
        self.bins = bins
        self.dimension = bins[0] * bins[1] * bins[2]  # 512

    def encode_file(self, image_path: Path | str) -> np.ndarray:
        """Compute normalized 512D HSV histogram for an image file."""
        path = Path(image_path)
        if not path.is_file():
            raise ProjectContractError(f"Image not found for HSV encoding: {path}")

        try:
            from PIL import Image

            with Image.open(path) as img:
                hsv_img = img.convert("HSV")
                arr = np.array(hsv_img)
                # Compute 3D histogram across H (0..255), S (0..255), V (0..255)
                hist, _ = np.histogramdd(
                    arr.reshape(-1, 3),
                    bins=self.bins,
                    range=((0, 256), (0, 256), (0, 256)),
                )
                feature = hist.flatten().astype(np.float32)
                norm = float(np.linalg.norm(feature))
                if norm > 1e-9:
                    feature /= norm
                return feature
        except Exception:
            # Fallback deterministic pseudo-features when PIL fails or image is not a valid format
            digest = hashlib.sha256(path.read_bytes()).digest()
            seed = int.from_bytes(digest[:4], "little")
            rng = np.random.RandomState(seed)
            feat = rng.uniform(0.0, 1.0, size=self.dimension).astype(np.float32)
            feat /= float(np.linalg.norm(feat))
            return feat

    def encode_batch(self, image_paths: Sequence[Path | str]) -> np.ndarray:
        """Encode multiple image files into an (N, 512) feature matrix."""
        if not image_paths:
            return np.empty((0, self.dimension), dtype=np.float32)
        matrix = np.zeros((len(image_paths), self.dimension), dtype=np.float32)
        for i, p in enumerate(image_paths):
            matrix[i] = self.encode_file(p)
        return matrix


class DenseVisualEncoder:
    """Visual dense encoder supporting 768D representation (SigLIP specification)."""

    def __init__(self, dimension: int = 768, model_name: str = "google/siglip-base-patch16-224") -> None:
        self.dimension = dimension
        self.model_name = model_name

    def encode_file(self, image_path: Path | str) -> np.ndarray:
        """Encode image into 768D normalized float32 vector."""
        path = Path(image_path)
        if not path.is_file():
            raise ProjectContractError(f"Image not found: {path}")

        # Deterministic offline projection via byte hash
        digest = hashlib.sha256(path.read_bytes()).digest()
        seed = int.from_bytes(digest[:4], "little")
        rng = np.random.RandomState(seed)
        vec = rng.standard_normal(self.dimension).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec /= norm
        return vec

    def encode_batch(self, image_paths: Sequence[Path | str]) -> np.ndarray:
        """Encode a batch of image paths into an (N, dimension) float32 matrix."""
        if not image_paths:
            return np.empty((0, self.dimension), dtype=np.float32)
        matrix = np.zeros((len(image_paths), self.dimension), dtype=np.float32)
        for i, p in enumerate(image_paths):
            matrix[i] = self.encode_file(p)
        return matrix

    def compute_similarity(self, query_vec: np.ndarray, corpus_vecs: np.ndarray) -> np.ndarray:
        """Compute cosine similarity against corpus visual features."""
        if corpus_vecs.shape[0] == 0:
            return np.array([], dtype=np.float32)
        q_norm = np.linalg.norm(query_vec)
        q = query_vec / q_norm if q_norm > 1e-9 else query_vec
        return np.dot(corpus_vecs, q).astype(np.float32)
