"""PCA + UMAP reduction with source preprocessing and JSON sidecars.

Preprocess: float64 -> drop near-constant columns (VarianceThreshold 1e-10) -> mean-center.
Every output array gets a sidecar: {detector, method, dim, params}. UMAP is seeded (R-007).
"""
from __future__ import annotations
from pathlib import Path
import warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from .io import write_array_with_sidecar, stem_for

def preprocess(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    X = VarianceThreshold(threshold=1e-10).fit_transform(X)
    X = StandardScaler(with_mean=True, with_std=False).fit_transform(X)
    return X

def reduce_all(src_npy, out_dir, cfg: dict, random_state: int = 42) -> list[Path]:
    src_npy = Path(src_npy)
    detector = src_npy.stem
    out_dir = Path(out_dir)
    X = preprocess(np.load(src_npy))
    written: list[Path] = []
    rc = cfg["reduce"]

    # PCA
    pca = rc.get("pca", {})
    for dim in pca.get("dimensions", []):
        if X.shape[1] <= dim:
            red = X
        else:
            red = PCA(n_components=dim, svd_solver=pca.get("svd_solver", "full"),
                      random_state=random_state).fit_transform(X)
        params = {"svd_solver": pca.get("svd_solver", "full")}
        stem = stem_for(detector, "pca", {"dim": dim, **params})
        meta = {"detector": detector, "method": "pca", "dim": int(red.shape[1]), "params": params}
        written.append(write_array_with_sidecar(out_dir / f"{stem}.npy", red, meta))

    # UMAP (imported lazily; heavier dep)
    um = rc.get("umap", {})
    if um.get("dimensions"):
        import umap
        for dim in um["dimensions"]:
            for nn in um["n_neighbors"]:
                for md in um["min_dist"]:
                    reducer = umap.UMAP(
                        n_components=dim, n_neighbors=nn, min_dist=md,
                        metric=um.get("metric", "cosine"), init="random",
                        force_approximation_algorithm=um.get("force_approximation_algorithm", True),
                        random_state=random_state, verbose=False,
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        red = reducer.fit_transform(X)
                    params = {"n_neighbors": nn, "min_dist": md, "metric": um.get("metric", "cosine")}
                    stem = stem_for(detector, "umap", {"dim": dim, **params})
                    meta = {"detector": detector, "method": "umap", "dim": int(dim), "params": params}
                    written.append(write_array_with_sidecar(out_dir / f"{stem}.npy", red, meta))
    return written
