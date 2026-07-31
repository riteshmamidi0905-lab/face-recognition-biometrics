"""facerec — face detection + recognition (Eigenfaces & LBPH) biometric pipeline.

Reconstruction of a VIT M.Tech project ("Criminal Information Based Face
Recognition System", Biometric Systems). OpenCV Haar detection, Eigenfaces
(PCA + 1-NN) and LBPH recognizers, and an open-set 'not in database' gate.
"""

from .data import generate_dataset, render_face, split_by_identity, IMG_SIZE
from .detect import detect_faces, align_face
from .recognizer import EigenfaceRecognizer, LBPHRecognizer, accuracy
from .pipeline import FaceRecognitionSystem, MatchResult

__all__ = [
    "generate_dataset", "render_face", "split_by_identity", "IMG_SIZE",
    "detect_faces", "align_face",
    "EigenfaceRecognizer", "LBPHRecognizer", "accuracy",
    "FaceRecognitionSystem", "MatchResult",
]
__version__ = "0.1.0"
