"""Full biometric pipeline: enroll, compare recognizers, open-set eval, visuals.

    python examples/run.py
"""

from pathlib import Path

import numpy as np

from facerec import (
    generate_dataset, split_by_identity, EigenfaceRecognizer, LBPHRecognizer,
    accuracy, FaceRecognitionSystem, detect_faces, align_face,
)
from facerec import viz

ROOT = Path(__file__).resolve().parent.parent


def align(images):
    return [align_face(im, detect_faces(im)[0], 64) for im in images]


def main() -> None:
    # 12 identities; 10 enrolled, identities 10 & 11 held out as impostors.
    X, y, names = generate_dataset(n_identities=12, n_per_identity=14, seed=0)
    enrolled = y < 10
    Xtr, ytr, Xte, yte = split_by_identity(X[enrolled], y[enrolled], n_train_per_id=10, seed=0)
    print(f"Enrolled identities: 10 | train {len(ytr)}, test {len(yte)}")

    Xtr_a, Xte_a = align(Xtr), align(Xte)
    eig = EigenfaceRecognizer(n_components=50).fit(Xtr_a, ytr.tolist())
    lbph = LBPHRecognizer().fit(Xtr_a, ytr.tolist())
    print(f"Eigenfaces test accuracy: {accuracy(eig, Xte_a, yte.tolist()):.3f}")
    print(f"LBPH       test accuracy: {accuracy(lbph, Xte_a, yte.tolist()):.3f}")

    # Open-set evaluation (genuine vs impostor distances).
    genuine = np.array([eig.predict(im)[1] for im in Xte_a])
    imp_imgs = align(X[y >= 10])
    imp_dist = np.array([eig.predict(im)[1] for im in imp_imgs])
    threshold = float(np.percentile(genuine, 90))
    gar = float((genuine <= threshold).mean())
    irr = float((imp_dist > threshold).mean())
    print(f"\nOpen-set @ threshold={threshold:.0f}: "
          f"genuine-accept {gar*100:.0f}% · impostor-reject {irr*100:.0f}%")

    system = FaceRecognitionSystem(eig, threshold=threshold)
    system.enroll(Xtr, ytr.tolist(), {i: names[i] for i in range(10)})

    # Montage: 3 enrolled (clearly under threshold) + 2 impostors (clearly over).
    good = [Xte[i] for i in np.argsort(genuine)[:3]]
    good_t = [names[yte[i]] for i in np.argsort(genuine)[:3]]
    imp_raw = X[y >= 10]
    bad = [imp_raw[i] for i in np.argsort(imp_dist)[::-1][:2]]
    q, t = good + bad, good_t + ["NOT IN DATABASE", "NOT IN DATABASE"]
    for img in bad:
        print(f"Impostor -> {system.identify(img).as_dict()}")

    # Confusion matrix on enrolled test set.
    pred = np.array([eig.predict(im)[0] for im in Xte_a])
    cm = np.zeros((10, 10), dtype=int)
    for tr, pr in zip(yte, pred):
        cm[tr, pr] += 1

    (ROOT / "docs").mkdir(exist_ok=True)
    viz.plot_identity_grid(X, y, names, ROOT / "docs" / "identities.png")
    viz.plot_eigenfaces(eig, ROOT / "docs" / "eigenfaces.png")
    viz.plot_confusion(cm, names[:10], ROOT / "docs" / "confusion.png")
    viz.plot_distance_hist(genuine, imp_dist, threshold, ROOT / "docs" / "open_set.png")
    viz.plot_recognition_montage(system, q, t, ROOT / "docs" / "montage.png")
    print("\nWrote visuals to docs/")


if __name__ == "__main__":
    main()
