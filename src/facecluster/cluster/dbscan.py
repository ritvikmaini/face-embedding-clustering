from __future__ import annotations
import numpy as np
from sklearn.cluster import DBSCAN
from ..prep import prep_for_clustering

def run_dbscan(X, params: dict, method: str, random_state: int = 42) -> np.ndarray:
    Xp, metric = prep_for_clustering(X, params.get("metric", "cosine"), method)
    labels = DBSCAN(eps=params["eps"], min_samples=params["min_samples"],
                    metric=metric, n_jobs=-1).fit_predict(Xp)
    return labels.astype(np.int32)
