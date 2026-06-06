import numpy as np
from sklearn.metrics import adjusted_rand_score
from facecluster.data.synthetic import make_synthetic
from facecluster.cluster.chinese_whispers import run_chinese_whispers

def test_recovers_blobs():
    X, y = make_synthetic(n_identities=8, per_identity=25, dim=64, spread=0.04, random_state=1)
    labels = run_chinese_whispers(X, {"graph_type": "knn", "knn_k": 10, "iterations": 20},
                                  method="pca", random_state=0)
    assert adjusted_rand_score(y, labels) > 0.9

def test_deterministic():
    X, _ = make_synthetic(n_identities=6, per_identity=20, dim=48, spread=0.05, random_state=2)
    p = {"graph_type": "knn", "knn_k": 10, "iterations": 20}
    a = run_chinese_whispers(X, p, method="pca", random_state=7)
    b = run_chinese_whispers(X, p, method="pca", random_state=7)
    assert np.array_equal(a, b)

def test_threshold_graph_runs():
    X, _ = make_synthetic(n_identities=5, per_identity=15, dim=32, spread=0.05, random_state=3)
    labels = run_chinese_whispers(X, {"graph_type": "threshold", "distance_threshold": 0.4,
                                      "iterations": 20}, method="pca", random_state=0)
    assert labels.shape[0] == X.shape[0]

def test_threshold_graph_deterministic():
    X, _ = make_synthetic(n_identities=5, per_identity=15, dim=32, spread=0.05, random_state=3)
    p = {"graph_type": "threshold", "distance_threshold": 0.4, "iterations": 20}
    a = run_chinese_whispers(X, p, method="pca", random_state=4)
    b = run_chinese_whispers(X, p, method="pca", random_state=4)
    assert np.array_equal(a, b)

def test_umap_path_runs_and_deterministic():
    # The S9 pipeline runs CW on UMAP-reduced arrays; lock that code path's shape + determinism.
    X, _ = make_synthetic(n_identities=6, per_identity=20, dim=48, spread=0.05, random_state=2)
    p = {"graph_type": "knn", "knn_k": 10, "iterations": 20}
    a = run_chinese_whispers(X, p, method="umap", random_state=1)
    b = run_chinese_whispers(X, p, method="umap", random_state=1)
    assert a.shape[0] == X.shape[0]
    assert np.array_equal(a, b)
