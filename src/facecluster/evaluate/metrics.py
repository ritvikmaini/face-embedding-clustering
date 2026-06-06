"""Cluster-quality metrics: base counts, sklearn indices, TRUE DBCV, hand-rolled Dunn/geometry.

DBCV is the real density-based validity index from hdbscan.validity (R-010) — no proxy.
Note (W1): silhouette uses metric="cosine" on the stored reduced arrays — including
UMAP outputs that were euclidean-prepped for clustering. This matches the source thesis intent
(silhouette is computed in cosine space on the reduced representation) and is intentional.
DBI, Calinski-Harabasz, Dunn, and the geometry metrics use Euclidean distance, so the composite
mixes a cosine-space silhouette with euclidean-space indices — matching the source thesis.
"""
from __future__ import annotations
import json
import warnings
import numpy as np
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, pairwise_distances)


def base_metrics(X, labels) -> dict:
    n = len(X)
    uniq, counts = np.unique(labels, return_counts=True)
    n_clusters = int(np.sum(uniq != -1))
    noise = int(counts[uniq == -1][0]) if -1 in uniq else 0
    size_dist = {int(k): int(v) for k, v in zip(uniq[uniq != -1], counts[uniq != -1])}
    return {"number_of_clusters": n_clusters, "number_of_noise_points": noise,
            "noise_fraction": noise / n if n else 0.0,
            "cluster_size_distribution": json.dumps(size_dist, sort_keys=True)}


def sklearn_indices(X, labels, silhouette_sample=10000, random_state=42) -> dict:
    if len(np.unique(labels[labels != -1])) <= 1:
        return {"silhouette_coefficient": None, "davies_bouldin_index": None,
                "calinski_harabasz_index": None}
    ss = min(silhouette_sample, len(X))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sil = float(silhouette_score(X, labels, metric="cosine", sample_size=ss,
                                     random_state=random_state))
        db = float(davies_bouldin_score(X, labels))
        ch = float(calinski_harabasz_score(X, labels))
    return {"silhouette_coefficient": sil, "davies_bouldin_index": db,
            "calinski_harabasz_index": ch}


def dbcv_score(X, labels) -> dict:
    if len(np.unique(labels[labels != -1])) <= 1:
        return {"dbcv_score": None}
    try:
        from hdbscan.validity import validity_index
        return {"dbcv_score": float(validity_index(X.astype(np.float64), labels, metric="euclidean"))}
    except Exception:
        return {"dbcv_score": None}


def geometric_metrics(X, labels) -> dict:
    clusters = sorted(c for c in np.unique(labels) if c != -1)
    if len(clusters) < 2:
        return {"mean_intra_cluster_distance": None, "mean_inter_cluster_distance": None,
                "separation_cohesion_ratio": None}
    Xc, lc = X[labels != -1], labels[labels != -1]
    intra = [pairwise_distances(Xc[lc == k]).mean() for k in clusters if (lc == k).sum() > 1]
    inter = []
    for i, c1 in enumerate(clusters):
        for c2 in clusters[i + 1:]:
            inter.append(pairwise_distances(Xc[lc == c1], Xc[lc == c2]).mean())
    mi = float(np.mean(intra)) if intra else None
    me = float(np.mean(inter)) if inter else None
    ratio = (me / mi) if (mi and me and mi > 1e-9) else None
    return {"mean_intra_cluster_distance": mi, "mean_inter_cluster_distance": me,
            "separation_cohesion_ratio": ratio}


def dunn_index(X, labels) -> dict:
    clusters = sorted(c for c in np.unique(labels) if c != -1)
    if len(clusters) < 2:
        return {"dunn_index": None}
    Xc, lc = X[labels != -1], labels[labels != -1]
    max_diam = 0.0
    for k in clusters:
        sub = Xc[lc == k]
        if len(sub) > 1:
            max_diam = max(max_diam, pairwise_distances(sub).max())
    min_sep = float("inf")
    for i, c1 in enumerate(clusters):
        for c2 in clusters[i + 1:]:
            min_sep = min(min_sep, pairwise_distances(Xc[lc == c1], Xc[lc == c2]).min())
    return {"dunn_index": float(min_sep / max_diam) if max_diam > 1e-9 else None}
