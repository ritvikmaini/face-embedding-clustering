"""Synthetic identity blobs on the unit sphere. Deterministic; emits ground-truth labels.

Each 'identity' is a random unit-vector center; samples are the center plus small Gaussian
jitter, then re-projected to the unit sphere. Mirrors the real contract: float64, L2-unit-norm.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from ..contract import l2_normalize, validate_embeddings
from ..rng import make_rng

def make_synthetic(
    n_identities: int = 50,
    per_identity: int = 30,
    dim: int = 512,
    spread: float = 0.08,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y): X is (n_identities*per_identity, dim) float64 unit-norm; y is int labels."""
    rng = make_rng(random_state)
    centers = l2_normalize(rng.normal(size=(n_identities, dim)))
    blocks, labels = [], []
    for k in range(n_identities):
        jitter = rng.normal(scale=spread, size=(per_identity, dim))
        samples = centers[k] + jitter
        blocks.append(samples)
        labels.append(np.full(per_identity, k, dtype=np.int64))
    X = l2_normalize(np.vstack(blocks))
    y = np.concatenate(labels)
    # shuffle rows so order carries no label information
    perm = rng.permutation(X.shape[0])
    X, y = X[perm], y[perm]
    validate_embeddings(X)
    return X, y

def save_synthetic(out_dir, name: str = "synthetic", **kwargs) -> tuple[Path, Path]:
    """Generate and persist X to <out_dir>/<name>.npy and labels to <name>.labels.npy."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    X, y = make_synthetic(**kwargs)
    xp = out / f"{name}.npy"
    yp = out / f"{name}.labels.npy"
    np.save(xp, X)
    np.save(yp, y)
    return xp, yp
