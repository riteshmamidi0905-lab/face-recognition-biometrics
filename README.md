# Criminal Face Recognition System — Biometrics (`facerec`)

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![OpenCV](https://img.shields.io/badge/opencv-Haar%20%2B%20LBPH-5C3EE8)
![Tests](https://img.shields.io/badge/tests-5%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

A **face-recognition biometric pipeline**: detect a face, recognize it against an
enrolled database with **two classic recognizers (Eigenfaces & LBPH)**, and — the
part that matters for a criminal-records system — **flag faces that are *not* in
the database** with an open-set threshold.

> **Reconstruction of my VIT M.Tech project** *"Criminal Information Based Face
> Recognition System"* (Biometric Systems, SWE1015) — rebuilt as clean, tested,
> reproducible code.

```
image → Haar face detection → align → Eigenfaces / LBPH → matched identity  OR  "NOT IN DATABASE"
```

![recognition results](docs/montage.png)

## Highlights

- **Two recognizers, compared** — **Eigenfaces** (PCA subspace + nearest neighbour,
  implemented on scikit-learn) and **LBPH** (OpenCV). On the held-out set:
  **Eigenfaces 97.5%**, LBPH 87.5%.
- **Open-set recognition** — the real biometric challenge. A distance threshold
  separates enrolled ("genuine") from unknown ("impostor") faces, evaluated the
  way biometric systems are: **90% genuine-accept, 96% impostor-reject**.
- **The iconic Eigenfaces** — mean face + top principal components, visualized.
- **OpenCV Haar detection** with a full-frame fallback, so the pipeline runs on
  real photographs *and* on the bundled synthetic set.
- **Fully offline & reproducible** — a parametric face generator (12 distinct
  identities) drives the demo and tests; the same pipeline runs on webcam
  captures or the **Olivetti / LFW** face datasets (see below).

## The open-set gate

<p>
  <img src="docs/open_set.png" width="52%">
  <img src="docs/eigenfaces.png" width="47%">
</p>

Genuine (enrolled) faces cluster at small nearest-neighbour distances; unknown
faces sit far away. The threshold (genuine 90th percentile) is the operating
point — exactly the FAR/FRR trade-off a real access-control or watchlist system
tunes.

## Results (seeded run)

```
Enrolled identities: 10 | train 100, test 40
Eigenfaces test accuracy: 0.975
LBPH       test accuracy: 0.875
Open-set @ threshold=1186: genuine-accept 90% · impostor-reject 96%
Impostor -> {'matched': False, 'name': 'NOT IN DATABASE', 'distance': 1951.0}
```

## Quickstart

```bash
git clone https://github.com/riteshmamidi0905-lab/face-recognition-biometrics.git
cd face-recognition-biometrics
pip install -e ".[dev]"

python examples/run.py     # enroll, compare recognizers, open-set eval, write docs/*.png
pytest -q                  # 5 passing tests
```

Use it as a library:

```python
from facerec import generate_dataset, EigenfaceRecognizer, FaceRecognitionSystem

X, y, names = generate_dataset(n_identities=10)
system = FaceRecognitionSystem(EigenfaceRecognizer(40), threshold=1186)
system.enroll(X, y.tolist(), names)
print(system.identify(some_face).as_dict())
# {'matched': True, 'name': 'person_03', 'distance': 210.4}   ... or 'NOT IN DATABASE'
```

## Run on real faces

The pipeline is image-agnostic. Point it at a folder of suspect photos, webcam
frames, or the **Olivetti faces** dataset:

```python
from sklearn.datasets import fetch_olivetti_faces   # 40 people × 10 images
d = fetch_olivetti_faces()
imgs = (d.images * 255).astype("uint8")             # (400, 64, 64)
# enroll imgs / d.target exactly as above; enable align_face(..., equalize=True)
```

For real photographs, enable `align_face(..., equalize=True)` for lighting
robustness (it's off for the synthetic demo, which encodes identity in brightness).

## Project layout

```
facerec/
  data.py        # parametric synthetic-face generator (distinct identities)
  detect.py      # OpenCV Haar detection + alignment
  recognizer.py  # EigenfaceRecognizer (PCA+1-NN) and LBPHRecognizer (OpenCV)
  pipeline.py    # enroll / identify with the open-set 'NOT IN DATABASE' gate
  viz.py         # eigenfaces, identity grid, confusion, open-set histogram, montage
examples/run.py
tests/           # 5 passing tests
```

## License

MIT © Ritesh Mamidi
