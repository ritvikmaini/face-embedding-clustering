"""Basic Hopkins statistic — seeded. H~1 clustered, H~0.5 random, H<0.5 anti-clustered.

Convention: H = w / (u + w), where
  w = sum of distances from synthetic null points to the nearest REAL point,
  u = sum of distances from sampled real points to their nearest OTHER real point.
Clustered data => real points cluster tightly (u small) while null points sit far from them
(w large) => H -> 1. Random data => H ~ 0.5. This convention is used package-wide.

Geometry-aware: unit-norm data uses cosine + sphere-uniform null; else euclidean + cube-uniform.
"""
from __future__ import annotations
import numpy as np
from sklearn.neighbors import NearestNeighbors
from ..rng import derive_seed

def hopkins(X, sample_fraction: float = 0.05, max_samples: int = 5000,
            random_state: int = 42) -> float:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 3 or not np.all(np.isfinite(X)):
        return float("nan")
    n, d = X.shape
    norms = np.linalg.norm(X, axis=1)
    use_cosine = (np.mean(np.abs(norms - 1.0) < 1e-3) > 0.9) and d >= 3
    metric = "cosine" if use_cosine else "euclidean"
    Xu = X / (norms[:, None] + 1e-12) if use_cosine else X
    m = min(max_samples, max(10, int(sample_fraction * n)), n - 1)
    # Derive the internal RNG from random_state so the null sampler is decorrelated from any
    # data generated with the SAME nominal seed (a cube-uniform null drawn with the caller's
    # data seed otherwise aliases the data's own rows => w~0 => spurious H~0). Still fully
    # deterministic: identical random_state => identical derived seed => identical result.
    rng = np.random.default_rng(derive_seed(random_state, "hopkins_null"))
    algo = "brute" if (d > 50 or metric == "cosine") else "auto"

    if use_cosine:
        Z = rng.normal(size=(m, d))
        Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
        synth = Z
    else:
        synth = rng.uniform(low=Xu.min(0), high=Xu.max(0), size=(m, d))

    nn1 = NearestNeighbors(n_neighbors=1, metric=metric, algorithm=algo).fit(Xu)
    w = nn1.kneighbors(synth, return_distance=True)[0].sum()
    idx = rng.choice(n, size=m, replace=False)
    nn2 = NearestNeighbors(n_neighbors=2, metric=metric, algorithm=algo).fit(Xu)
    u = nn2.kneighbors(Xu[idx], return_distance=True)[0][:, 1].sum()
    denom = u + w
    return float(w / denom) if denom > 0 else float("nan")
