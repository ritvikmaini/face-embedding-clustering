import numpy as np
from facecluster.evaluate.metrics import (base_metrics, dunn_index, geometric_metrics,
                                          dbcv_score, sklearn_indices)


def _two_blobs():
    a = np.zeros((10, 3)) + [0, 0, 0]
    b = np.zeros((10, 3)) + [10, 0, 0]
    X = np.vstack([a, b]) + np.random.default_rng(0).normal(scale=0.01, size=(20, 3))
    labels = np.array([0] * 10 + [1] * 10)
    return X, labels


def test_base_metrics_counts():
    X, labels = _two_blobs()
    labels = labels.copy()
    labels[0] = -1  # one noise point
    m = base_metrics(X, labels)
    assert m["number_of_clusters"] == 2
    assert m["number_of_noise_points"] == 1
    assert 0 < m["noise_fraction"] < 0.1


def test_dunn_and_geometry():
    X, labels = _two_blobs()
    assert dunn_index(X, labels)["dunn_index"] > 1.0   # well separated
    g = geometric_metrics(X, labels)
    assert g["mean_inter_cluster_distance"] > g["mean_intra_cluster_distance"]


def test_dbcv_valid_and_single():
    X, labels = _two_blobs()
    assert dbcv_score(X, labels)["dbcv_score"] is not None
    assert dbcv_score(X, np.zeros(len(X), int))["dbcv_score"] is None


def test_sklearn_indices_present():
    X, labels = _two_blobs()
    idx = sklearn_indices(X, labels)
    assert idx["silhouette_coefficient"] is not None
    assert idx["davies_bouldin_index"] is not None
    assert idx["calinski_harabasz_index"] is not None
