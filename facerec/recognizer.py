"""Face recognizers: Eigenfaces (PCA + nearest neighbor) and LBPH (OpenCV).

Both expose the same interface:
    fit(images: list[np.ndarray(H,W) uint8], labels: list[int])
    predict(image) -> (label, distance)     # lower distance = better match

`distance` lets the pipeline apply an open-set threshold ("not in database").
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np
from sklearn.decomposition import PCA


class EigenfaceRecognizer:
    """Classic Eigenfaces: PCA subspace + 1-NN in eigenspace (Euclidean)."""

    def __init__(self, n_components: int = 40) -> None:
        self.n_components = n_components
        self.pca: PCA | None = None
        self.mean_: np.ndarray | None = None
        self._proj: np.ndarray | None = None
        self._labels: np.ndarray | None = None
        self.image_shape: Tuple[int, int] | None = None

    def _flatten(self, images: List[np.ndarray]) -> np.ndarray:
        return np.stack([im.astype(np.float32).ravel() for im in images])

    def fit(self, images: List[np.ndarray], labels: List[int]) -> "EigenfaceRecognizer":
        self.image_shape = images[0].shape
        X = self._flatten(images)
        n_comp = min(self.n_components, X.shape[0] - 1, X.shape[1])
        self.pca = PCA(n_components=n_comp, whiten=False, random_state=0).fit(X)
        self.mean_ = self.pca.mean_
        self._proj = self.pca.transform(X)
        self._labels = np.asarray(labels)
        return self

    def predict(self, image: np.ndarray) -> Tuple[int, float]:
        q = self.pca.transform(image.astype(np.float32).reshape(1, -1))
        dists = np.linalg.norm(self._proj - q, axis=1)
        i = int(np.argmin(dists))
        return int(self._labels[i]), float(dists[i])

    def eigenfaces(self, k: int = 8) -> np.ndarray:
        """Top-k eigenfaces reshaped to image dimensions (for visualization)."""
        comps = self.pca.components_[:k]
        return comps.reshape(-1, *self.image_shape)

    def mean_face(self) -> np.ndarray:
        return self.mean_.reshape(self.image_shape)


class LBPHRecognizer:
    """Local Binary Patterns Histograms recognizer (OpenCV contrib)."""

    def __init__(self) -> None:
        self._model = cv2.face.LBPHFaceRecognizer_create()

    def fit(self, images: List[np.ndarray], labels: List[int]) -> "LBPHRecognizer":
        self._model.train([im.astype(np.uint8) for im in images], np.asarray(labels))
        return self

    def predict(self, image: np.ndarray) -> Tuple[int, float]:
        label, confidence = self._model.predict(image.astype(np.uint8))
        return int(label), float(confidence)   # LBPH confidence is a distance


def accuracy(recognizer, images: List[np.ndarray], labels: List[int]) -> float:
    correct = sum(recognizer.predict(im)[0] == lbl for im, lbl in zip(images, labels))
    return correct / len(labels)
