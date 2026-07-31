"""Synthetic face dataset generator.

Renders distinct, recognizable grayscale "faces" — each identity has a fixed set
of facial parameters (face shape, eye spacing/size, brow, nose, mouth, brightness,
hair) plus per-sample variation (lighting, small shift/rotation, noise). This lets
the full biometric pipeline (detection → Eigenfaces / LBPH recognition) run and be
tested offline; on real photos (webcam, a suspect-image folder, or the Olivetti /
LFW datasets) the exact same pipeline applies — see the README.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw

IMG_SIZE = 64


def _identity_params(identity: int) -> dict:
    rng = np.random.default_rng(1000 + identity)   # fixed per identity
    return {
        "face_w": rng.uniform(0.55, 0.86),
        "face_h": rng.uniform(0.78, 0.98),
        "skin": rng.integers(110, 220),
        "eye_y": rng.uniform(0.37, 0.50),
        "eye_dx": rng.uniform(0.12, 0.27),
        "eye_r": rng.uniform(0.040, 0.090),
        "brow": rng.uniform(0.04, 0.12),
        "nose_len": rng.uniform(0.10, 0.24),
        "mouth_w": rng.uniform(0.12, 0.30),
        "mouth_curve": rng.uniform(-0.09, 0.09),
        "hair": rng.uniform(0.0, 0.32),
    }


def render_face(identity: int, size: int = IMG_SIZE, sample_seed: int | None = None) -> np.ndarray:
    p = _identity_params(identity)
    rng = np.random.default_rng(sample_seed)
    img = Image.new("L", (size, size), 25)  # fixed background
    d = ImageDraw.Draw(img)
    cx = size / 2 + rng.uniform(-0.6, 0.6)
    cy = size / 2 + rng.uniform(-0.6, 0.6)
    fw, fh = p["face_w"] * size, p["face_h"] * size

    # Hair (top band).
    if p["hair"] > 0.04:
        d.ellipse([cx - fw/2, cy - fh/2 - p["hair"]*size, cx + fw/2, cy - fh/2 + p["hair"]*size*1.5],
                  fill=int(rng.integers(30, 70)))
    # Face.
    skin = int(np.clip(p["skin"] + rng.normal(0, 5), 60, 240))    # mild lighting variation
    d.ellipse([cx - fw/2, cy - fh/2, cx + fw/2, cy + fh/2], fill=skin)
    # Eyes.
    ey = cy - fh/2 + p["eye_y"] * fh
    er = p["eye_r"] * size
    for sgn in (-1, 1):
        ex = cx + sgn * p["eye_dx"] * size
        d.ellipse([ex - er, ey - er*0.7, ex + er, ey + er*0.7], fill=245)
        d.ellipse([ex - er*0.4, ey - er*0.4, ex + er*0.4, ey + er*0.4], fill=30)  # pupil
        # Brow.
        by = ey - er - p["brow"]*size
        d.line([ex - er, by, ex + er, by - p["brow"]*size*0.3], fill=40, width=2)
    # Nose.
    d.line([cx, ey, cx, ey + p["nose_len"]*size], fill=max(skin-50, 20), width=2)
    # Mouth.
    my = cy + fh/2 - 0.18*fh
    mw = p["mouth_w"] * size
    curve = p["mouth_curve"] * size
    d.line([cx - mw/2, my, cx, my + curve], fill=90, width=2)
    d.line([cx, my + curve, cx + mw/2, my], fill=90, width=2)

    arr = np.asarray(img, dtype=np.float32)
    arr = np.clip(arr + rng.normal(0, 3, arr.shape), 0, 255)   # mild sensor noise
    return arr.astype(np.uint8)


def generate_dataset(n_identities: int = 12, n_per_identity: int = 12,
                     size: int = IMG_SIZE, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Return (X, y, names). X shape (N, size, size) uint8."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for pid in range(n_identities):
        for _ in range(n_per_identity):
            xs.append(render_face(pid, size, int(rng.integers(0, 1_000_000))))
            ys.append(pid)
    X = np.stack(xs)
    y = np.array(ys, dtype=np.int64)
    names = [f"person_{i:02d}" for i in range(n_identities)]
    perm = rng.permutation(len(y))
    return X[perm], y[perm], names


def split_by_identity(X, y, n_train_per_id: int, seed: int = 0):
    """Stratified split keeping some samples of every identity for training."""
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for pid in np.unique(y):
        idx = np.where(y == pid)[0]
        rng.shuffle(idx)
        tr.extend(idx[:n_train_per_id]); te.extend(idx[n_train_per_id:])
    tr, te = np.array(tr), np.array(te)
    return X[tr], y[tr], X[te], y[te]
