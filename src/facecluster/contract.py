"""The embedding contract: (n, d) float64, finite, strict L2 unit-norm rows."""
from __future__ import annotations
import numpy as np

NORM_RTOL = 1e-10
NORM_ATOL = 1e-10

class ContractError(ValueError):
    pass

def validate_embeddings(X: np.ndarray) -> None:
    """Raise ContractError unless X meets the embedding contract."""
    if not isinstance(X, np.ndarray):
        raise ContractError("embeddings must be a numpy array")
    if X.ndim != 2:
        raise ContractError(f"embeddings must be 2D (n, d); got shape {X.shape}")
    if X.dtype != np.float64:
        raise ContractError(f"embeddings must be dtype float64; got {X.dtype}")
    if X.shape[0] < 1 or X.shape[1] < 1:
        raise ContractError(f"embeddings must be non-empty; got shape {X.shape}")
    if not np.isfinite(X).all():
        raise ContractError("embeddings must be finite (no NaN/Inf)")
    norms = np.linalg.norm(X, axis=1)
    if np.any(norms == 0.0):
        raise ContractError("embeddings contain zero-norm rows")
    if not np.allclose(norms, 1.0, rtol=NORM_RTOL, atol=NORM_ATOL):
        max_dev = float(np.max(np.abs(norms - 1.0)))
        raise ContractError(
            f"embeddings must have unit norm rows (max |norm-1| = {max_dev:.3e})"
        )

def l2_normalize(X: np.ndarray) -> np.ndarray:
    """Return a float64 copy with strict unit-norm rows; raises on zero/non-finite rows."""
    X = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0.0):
        raise ContractError("cannot L2-normalize: zero or non-finite row norm")
    return X / norms
