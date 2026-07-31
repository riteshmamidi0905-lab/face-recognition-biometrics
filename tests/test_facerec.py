import numpy as np
import pytest

from facerec import (
    generate_dataset, split_by_identity, detect_faces, align_face,
    EigenfaceRecognizer, LBPHRecognizer, accuracy,
    FaceRecognitionSystem, render_face,
)


@pytest.fixture(scope="module")
def data():
    X, y, names = generate_dataset(n_identities=10, n_per_identity=12, seed=0)
    return X, y, names


def _aligned(X):
    return [align_face(im, detect_faces(im)[0], 64) for im in X]


def test_dataset_shapes(data):
    X, y, names = data
    assert X.shape[1:] == (64, 64)
    assert X.dtype == np.uint8
    assert len(names) == 10
    assert set(np.bincount(y)) == {12}


def test_detect_and_align():
    face = render_face(3, sample_seed=1)
    boxes = detect_faces(face)
    assert len(boxes) >= 1
    aligned = align_face(face, boxes[0], 64)
    assert aligned.shape == (64, 64)
    assert aligned.dtype == np.uint8


def test_eigenfaces_accuracy_and_viz(data):
    X, y, names = data
    Xtr, ytr, Xte, yte = split_by_identity(X, y, n_train_per_id=8, seed=0)
    rec = EigenfaceRecognizer(n_components=30).fit(_aligned(Xtr), ytr.tolist())
    assert accuracy(rec, _aligned(Xte), yte.tolist()) > 0.8
    assert rec.mean_face().shape == (64, 64)
    assert rec.eigenfaces(5).shape == (5, 64, 64)


def test_lbph_accuracy(data):
    X, y, names = data
    Xtr, ytr, Xte, yte = split_by_identity(X, y, n_train_per_id=8, seed=0)
    rec = LBPHRecognizer().fit(_aligned(Xtr), ytr.tolist())
    assert accuracy(rec, _aligned(Xte), yte.tolist()) > 0.8


def test_open_set_genuine_accept_and_impostor_reject():
    # Enroll identities 0..9; identities 10,11 are impostors (never enrolled).
    X, y, names = generate_dataset(n_identities=12, n_per_identity=14, seed=0)
    enrolled = y < 10
    Xtr, ytr, Xte, yte = split_by_identity(X[enrolled], y[enrolled], 10, seed=0)
    rec = EigenfaceRecognizer(n_components=50).fit(_aligned(Xtr), ytr.tolist())

    genuine = np.array([rec.predict(im)[1] for im in _aligned(Xte)])
    threshold = float(np.percentile(genuine, 90))
    impostors = _aligned(X[y >= 10])
    imp_dist = np.array([rec.predict(im)[1] for im in impostors])

    gar = (genuine <= threshold).mean()          # genuine acceptance rate
    irr = (imp_dist > threshold).mean()           # impostor rejection rate
    assert gar >= 0.85
    assert irr >= 0.80
    assert imp_dist.mean() > genuine.mean()       # impostors are farther on average
