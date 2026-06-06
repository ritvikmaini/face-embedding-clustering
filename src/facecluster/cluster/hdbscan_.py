from __future__ import annotations
import numpy as np
import hdbscan
from ..prep import prep_for_clustering

def run_hdbscan(X, params: dict, method: str, random_state: int = 42) -> np.ndarray:
    Xp, metric = prep_for_clustering(X, params.get("metric", "euclidean"), method)
    labels = hdbscan.HDBSCAN(
        min_cluster_size=params["min_cluster_size"],
        min_samples=params.get("min_samples"),
        metric=metric,
        algorithm="generic",  # required for cosine compatibility
        cluster_selection_method=params.get("cluster_selection_method", "eom"),
        cluster_selection_epsilon=params.get("cluster_selection_epsilon", 0.0),
        allow_single_cluster=params.get("allow_single_cluster", False),
        core_dist_n_jobs=-1,
    ).fit_predict(Xp)
    return labels.astype(np.int32)
