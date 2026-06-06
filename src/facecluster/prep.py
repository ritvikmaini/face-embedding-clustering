"""prep_for_clustering: align embeddings + metric to the reduction method."""
from __future__ import annotations
import numpy as np

def prep_for_clustering(X: np.ndarray, metric: str, method: str):
    """UMAP -> standardize axes + euclidean; PCA/raw + cosine -> row-normalize."""
    X = np.asarray(X, dtype=np.float64)
    if method == "umap":
        X = (X - X.mean(0)) / np.clip(X.std(0), 1e-12, None)
        return X, "euclidean"
    if metric == "cosine":
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / np.clip(norms, 1e-12, None)
    return X, metric
