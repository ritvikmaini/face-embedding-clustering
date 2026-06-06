"""Rigorous Hopkins significance: two complementary p-values plus multi-seed medians.
For the showcase (R-008), NOT the Tier-1 gate.

Same H = w/(u+w) convention as the basic estimator (H > 0.5 => clustered).

TWO p-values are reported:
  - `p_gauss`  : whitened-Gaussian null (faithful to the source thesis). Assumes the
                 whitened marginals are approximately Gaussian, so it is UNRELIABLE for
                 bounded / uniform / normalized data — the unbounded N(0,I) null points
                 exceed the data's bounded support and inflate H, causing false positives.
  - `p_shuffle`: per-column permutation null (assumption-free). Shuffling each column
                 preserves the marginals while destroying joint / cluster structure, so it
                 needs no distributional assumption. This is the PRIMARY clusterability
                 verdict — trust it over `p_gauss`.
"""
from __future__ import annotations
import numpy as np
from sklearn.neighbors import NearestNeighbors
from .hopkins import hopkins
from ..rng import derive_seed

def _whiten(X, eps: float = 1e-6):
    Xc = X - X.mean(0, keepdims=True)
    C = np.cov(Xc, rowvar=False)
    vals, vecs = np.linalg.eigh(C)
    vals = np.clip(vals, eps, None)
    W = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
    return Xc @ W

def _hopkins_custom_null(X, null_sampler, m, metric, rng):
    n, d = X.shape
    algo = "brute" if (d > 50 or metric == "cosine") else "auto"
    nn1 = NearestNeighbors(n_neighbors=1, metric=metric, algorithm=algo).fit(X)
    synth = null_sampler(m, d, rng)
    w = nn1.kneighbors(synth, return_distance=True)[0].sum()
    idx = rng.choice(n, size=m, replace=False)
    nn2 = NearestNeighbors(n_neighbors=2, metric=metric, algorithm=algo).fit(X)
    u = nn2.kneighbors(X[idx], return_distance=True)[0][:, 1].sum()
    denom = u + w
    return float(w / denom) if denom > 0 else np.nan

def _base_seeded(X, m, seed):
    # reuse the geometry-aware basic estimator at a given seed and effective sample size m
    return hopkins(X, sample_fraction=m / max(len(X), 1), max_samples=m, random_state=seed)

def _shuffle_null(X, m, seed):
    """Hopkins of per-column-shuffled X (marginals preserved, joint structure destroyed)."""
    r = np.random.default_rng(seed)
    Xs = X.copy()
    for j in range(X.shape[1]):
        r.shuffle(Xs[:, j])
    return _base_seeded(Xs, m, seed)

def significance_check(X, runs: int = 15, sample_fraction: float = 0.05,
                       max_samples: int = 5000, mc_pvalue_sims: int = 200,
                       random_state: int = 0) -> dict:
    nan_result = {"H_base": np.nan, "H_gauss": np.nan, "p_gauss": np.nan,
                  "H_shuffle": np.nan, "p_shuffle": np.nan}
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] < 1 or not np.all(np.isfinite(X)):
        return dict(nan_result)
    if np.allclose(X.std(axis=0), 0.0):  # all-constant: no structure to test (Minor robustness guard)
        return dict(nan_result)
    n, d = X.shape
    m = min(max_samples, max(10, int(sample_fraction * n)), n - 1)

    base = [_base_seeded(X, m, s) for s in range(random_state, random_state + runs)]
    H_base = float(np.nanmedian(base))

    # Gaussian/whitened null (faithful to the thesis; assumes ~Gaussian whitened marginals,
    # so p_gauss is unreliable for bounded/normalized data — see p_shuffle for the trustworthy verdict).
    Xw = _whiten(X)

    def gauss_null(m_, d_, rng_):
        return rng_.normal(size=(m_, d_))

    gauss = [_hopkins_custom_null(Xw, gauss_null, m, "euclidean", np.random.default_rng(s))
             for s in range(random_state, random_state + runs)]
    H_gauss = float(np.nanmedian(gauss))

    rng0 = np.random.default_rng(random_state)
    gauss_sims = np.array([
        _hopkins_custom_null(rng0.normal(size=(n, d)), gauss_null, m, "euclidean",
                             np.random.default_rng(b + 12345))
        for b in range(mc_pvalue_sims)
    ], dtype=float)
    p_gauss = float((1.0 + np.sum(gauss_sims >= H_gauss)) / (mc_pvalue_sims + 1.0))

    # Permutation null (assumption-free; PRIMARY verdict): per-column shuffle preserves marginals
    # and destroys joint/cluster structure. p_shuffle = P(null Hopkins >= observed H_base).
    shuf_sims = np.array([_shuffle_null(X, m, derive_seed(random_state, "shuffle", b))
                          for b in range(mc_pvalue_sims)], dtype=float)
    H_shuffle = float(np.nanmedian(shuf_sims))
    p_shuffle = float((1.0 + np.sum(shuf_sims >= H_base)) / (mc_pvalue_sims + 1.0))

    return {"H_base": H_base, "H_gauss": H_gauss, "p_gauss": p_gauss,
            "H_shuffle": H_shuffle, "p_shuffle": p_shuffle}

def classify(h: float) -> str:
    if not np.isfinite(h):
        return "INVALID"
    if h >= 0.75:
        return "GOOD"
    if h >= 0.60:
        return "MEDIUM"
    return "BAD"
