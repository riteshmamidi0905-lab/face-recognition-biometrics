"""End-to-end recognition pipeline with an open-set 'not in database' gate.

Framed as the original VIT project: a criminal-record face-matching system.
Enroll known identities, then for a query image: detect → align → recognize →
return the matched identity, or flag it as not in the database when the best
match distance exceeds a threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .detect import detect_faces, align_face


@dataclass
class MatchResult:
    matched: bool
    name: str
    label: Optional[int]
    distance: float

    def as_dict(self) -> dict:
        return {"matched": self.matched, "name": self.name,
                "label": self.label, "distance": round(self.distance, 3)}


class FaceRecognitionSystem:
    def __init__(self, recognizer, threshold: float, image_size: int = 64) -> None:
        self.recognizer = recognizer
        self.threshold = threshold
        self.image_size = image_size
        self.names: Dict[int, str] = {}

    def enroll(self, images: List[np.ndarray], labels: List[int],
               names: Dict[int, str] | List[str]) -> "FaceRecognitionSystem":
        aligned = [self._prepare(im) for im in images]
        self.recognizer.fit(aligned, labels)
        if isinstance(names, dict):
            self.names = dict(names)
        else:
            self.names = {i: n for i, n in enumerate(names)}
        return self

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        box = detect_faces(image)[0]
        return align_face(image, box, self.image_size)

    def identify(self, image: np.ndarray) -> MatchResult:
        face = self._prepare(image)
        label, distance = self.recognizer.predict(face)
        if distance <= self.threshold:
            return MatchResult(True, self.names.get(label, str(label)), label, distance)
        return MatchResult(False, "NOT IN DATABASE", None, distance)
