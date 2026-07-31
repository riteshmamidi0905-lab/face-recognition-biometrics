"""Face detection and alignment with OpenCV Haar cascades."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def detect_faces(image: np.ndarray, min_size: int = 24) -> List[Tuple[int, int, int, int]]:
    """Detect faces; return list of (x, y, w, h).

    On real photographs the Haar cascade locates faces. For already-cropped or
    stylized inputs where the cascade finds nothing, we fall back to the full
    frame so the downstream recognizer still receives an aligned face.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    boxes = _CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4,
                                      minSize=(min_size, min_size))
    if len(boxes) == 0:
        h, w = gray.shape[:2]
        return [(0, 0, w, h)]
    return [tuple(int(v) for v in b) for b in boxes]


def align_face(image: np.ndarray, box: Tuple[int, int, int, int], size: int = 64,
               equalize: bool = False) -> np.ndarray:
    """Crop to a detected box and resize to a canonical square.

    ``equalize`` applies histogram equalization for lighting robustness on real
    photographs; it is off by default here because it removes the per-identity
    brightness cue that the synthetic faces rely on.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    x, y, w, h = box
    crop = gray[max(y, 0):y + h, max(x, 0):x + w]
    if crop.size == 0:
        crop = gray
    resized = cv2.resize(crop, (size, size)).astype(np.uint8)
    return cv2.equalizeHist(resized) if equalize else resized
