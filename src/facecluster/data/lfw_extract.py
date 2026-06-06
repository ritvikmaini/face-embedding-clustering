"""LFW face extraction -> ArcFace embeddings -> L2-normalized lfw.npy + identity labels.

Requires the optional [lfw] extra (insightface, onnxruntime, opencv, scikit-image). All heavy
imports are LAZY (inside the functions) so the package installs and CI runs without these deps.
Download-on-demand: LFW via sklearn, the buffalo_l model via insightface on first use.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from ..contract import l2_normalize, validate_embeddings

_HELP = ("LFW extraction needs the optional extra. Install with:\n"
         '    pip install -e ".[lfw]"\n'
         "(brings in insightface, onnxruntime, opencv-python-headless, scikit-image).")


def _require_insightface():
    try:
        from insightface.app import FaceAnalysis
        return FaceAnalysis
    except Exception as e:  # ImportError or any load failure
        raise ImportError(_HELP) from e


def extract_lfw(out_dir, max_people: int = 100, min_faces_per_person: int = 10,
                det_size: int = 320, random_state: int = 42) -> tuple[Path, Path]:
    """Download LFW, embed each aligned face with ArcFace (buffalo_l), write lfw.npy + lfw.labels.npy.

    Returns (embeddings_path, labels_path). Output meets the strict embedding contract
    (float64, unit-norm rows). buffalo_l's normed_embedding is re-L2-normalized for safety (L-021).
    """
    FaceAnalysis = _require_insightface()
    import cv2
    from sklearn.datasets import fetch_lfw_people

    lfw = fetch_lfw_people(min_faces_per_person=min_faces_per_person, color=True, resize=1.0)
    images = (lfw.images * 255).astype("uint8")   # (N, H, W, 3) RGB
    targets = lfw.target
    keep_ids = np.unique(targets)[:max_people]
    mask = np.isin(targets, keep_ids)
    images, targets = images[mask], targets[mask]

    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(det_size, det_size))

    embs, labels = [], []
    for img, t in zip(images, targets):
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        faces = app.get(bgr)
        if not faces:
            continue
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        embs.append(np.asarray(face.normed_embedding, dtype=np.float64))
        labels.append(int(t))

    if not embs:
        raise RuntimeError("No faces detected in the selected LFW subset.")
    X = l2_normalize(np.vstack(embs))
    _, y = np.unique(np.array(labels), return_inverse=True)  # dense 0..K-1
    validate_embeddings(X)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xp = out_dir / "lfw.npy"
    yp = out_dir / "lfw.labels.npy"
    np.save(xp, X)
    np.save(yp, y.astype(np.int64))
    return xp, yp
