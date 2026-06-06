"""Chinese Whispers clustering — from scratch (no clustering library).

Builds a kNN or radius graph in cosine space, weight = max(0, 1 - cosine_dist), symmetrized
by max. Weighted max-label voting in a seeded-random node order each iteration; early stop
when no label changes; final relabel to 0..C-1. Deterministic given random_state (R-007).
"""
from __future__ import annotations
import numpy as np
from sklearn.neighbors import NearestNeighbors, radius_neighbors_graph
from ..prep import prep_for_clustering
from ..rng import derive_seed

def _knn_graph(X, k):
    nbrs = NearestNeighbors(n_neighbors=k, metric="cosine").fit(X)
    dist, ind = nbrs.kneighbors(return_distance=True)
    n = len(X)
    W = {i: {} for i in range(n)}
    for i in range(n):
        for d, j in zip(dist[i], ind[i]):
            if i == j:
                continue
            w = max(0.0, 1.0 - float(d))
            if w == 0.0:
                continue
            W[i][j] = max(W[i].get(j, 0.0), w)
            W[j][i] = max(W[j].get(i, 0.0), w)
    return W

def _threshold_graph(X, dth):
    G = radius_neighbors_graph(X, radius=dth, metric="cosine", mode="distance", include_self=False)
    G.data = 1.0 - G.data
    G.eliminate_zeros()
    G = G.maximum(G.T)
    n = G.shape[0]
    W = {i: {} for i in range(n)}
    coo = G.tocoo()
    for i, j, w in zip(coo.row, coo.col, coo.data):
        W[i][j] = max(W[i].get(j, 0.0), float(w))
    return W

def run_chinese_whispers(X, params: dict, method: str, random_state: int = 42) -> np.ndarray:
    """Run Chinese Whispers and return integer labels (0..C-1).

    The graph is ALWAYS built in cosine space, regardless of `method` — faithful to the
    source thesis implementation. `prep_for_clustering` is applied for its coordinate
    transform (e.g. standardizing UMAP axes), but its returned metric is intentionally
    discarded here (unlike the library clusterers, which honor it).
    """
    X, _ = prep_for_clustering(X, metric="cosine", method=method)
    n = len(X)
    if params["graph_type"] == "knn":
        W = _knn_graph(X, params["knn_k"])
    else:
        W = _threshold_graph(X, params["distance_threshold"])

    rng = np.random.default_rng(derive_seed(random_state, "cw", params["graph_type"]))
    labels = np.arange(n, dtype=np.int64)
    max_iter = int(params.get("iterations", 20))
    for _ in range(max_iter):
        changed = 0
        order = rng.permutation(n)
        for node in order:
            neigh = W[int(node)]
            if not neigh:
                continue
            scores: dict[int, float] = {}
            for j, w in neigh.items():
                lj = int(labels[j])
                scores[lj] = scores.get(lj, 0.0) + w
            new_label = max(scores.items(), key=lambda kv: kv[1])[0]
            if new_label != labels[node]:
                changed += 1
                labels[node] = new_label
        if changed == 0:
            break
    _, relabeled = np.unique(labels, return_inverse=True)
    return relabeled.astype(np.int32)
