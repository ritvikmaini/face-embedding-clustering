from __future__ import annotations
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import normalize
from ..prep import prep_for_clustering

def run_agglomerative(X, params: dict, method: str, random_state: int = 42) -> np.ndarray:
    Xp, metric = prep_for_clustering(X, params.get("metric", "cosine"), method)
    if metric == "cosine":
        Xp = normalize(Xp, norm="l2", axis=1)
    labels = AgglomerativeClustering(
        n_clusters=None, distance_threshold=params["threshold"],
        linkage=params["linkage"], metric=metric,
    ).fit_predict(Xp)
    return labels.astype(np.int32)
