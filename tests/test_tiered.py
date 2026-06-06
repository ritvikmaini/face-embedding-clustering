import numpy as np
from facecluster.evaluate.tiered import evaluate_one


def test_tier1_filters_few_clusters():
    X = np.random.default_rng(0).normal(size=(30, 4))
    labels = np.zeros(30, int)  # 1 cluster
    rec = evaluate_one(X, labels, hopkins_value=0.9)
    assert rec["filtered_at"] == "tier1" and "number_of_clusters" in rec


def test_tier1_filters_low_hopkins():
    X = np.random.default_rng(0).normal(size=(60, 4))
    labels = np.array([0, 1, 2] * 20)
    rec = evaluate_one(X, labels, hopkins_value=0.3)
    assert rec["filtered_at"] == "tier1"


def test_survivor_has_tier3_keys():
    from facecluster.data.synthetic import make_synthetic
    X, y = make_synthetic(n_identities=6, per_identity=30, dim=16, spread=0.03, random_state=1)
    rec = evaluate_one(X, y, hopkins_value=0.9, random_state=0)
    assert rec["filtered_at"] is None
    assert "dbcv_score" in rec and "dunn_index" in rec and "silhouette_coefficient" in rec


def test_evaluate_directory_attaches_label_params(tmp_path):
    # R-026: the eval record must carry the label sidecar's params so a winning config is nameable.
    from facecluster.evaluate.tiered import evaluate_directory
    from facecluster.io import write_array_with_sidecar
    from facecluster.data.synthetic import make_synthetic
    X, y = make_synthetic(n_identities=6, per_identity=30, dim=16, spread=0.03, random_state=1)
    reduced = tmp_path / "reduced"
    clusters = tmp_path / "clusters"
    stem = "synthetic_pca_dim16"
    write_array_with_sidecar(reduced / f"{stem}.npy", X,
                             {"detector": "synthetic", "method": "pca", "dim": 16, "params": {}})
    params = {"eps": 0.4, "min_samples": 5, "metric": "cosine"}
    write_array_with_sidecar(clusters / "dbscan" / stem / "dbscan_eps0.4.npy",
                             y.astype("int32"), {"algorithm": "dbscan", "params": params})
    out = tmp_path / "results.json"
    results = evaluate_directory(reduced, clusters, out, cfg={}, random_state=0)
    assert len(results) == 1
    assert results[0]["params"] == params
    assert results[0]["algorithm"] == "dbscan"


def test_exhaustive_scores_even_subgate(tmp_path):
    # exhaustive has NO gates: it records even a 1-cluster (would-be-filtered) result.
    from facecluster.evaluate.exhaustive import evaluate_directory as exhaustive_eval
    from facecluster.io import write_array_with_sidecar
    from facecluster.data.synthetic import make_synthetic
    X, _ = make_synthetic(n_identities=6, per_identity=20, dim=16, spread=0.03, random_state=1)
    reduced = tmp_path / "reduced"
    clusters = tmp_path / "clusters"
    stem = "synthetic_pca_dim16"
    write_array_with_sidecar(reduced / f"{stem}.npy", X,
                             {"detector": "synthetic", "method": "pca", "dim": 16, "params": {}})
    write_array_with_sidecar(clusters / "dbscan" / stem / "dbscan_x.npy",
                             np.zeros(len(X), "int32"), {"algorithm": "dbscan", "params": {"eps": 9.0}})
    out = tmp_path / "all.json"
    results = exhaustive_eval(reduced, clusters, out, random_state=0)
    assert len(results) == 1                      # recorded despite being a single cluster
    assert results[0]["params"] == {"eps": 9.0}


def test_resume_skips_filtered_pairs(tmp_path, monkeypatch):
    # B8 regression: filtered pairs (not just survivors) must be skipped on resume.
    import facecluster.evaluate.tiered as T
    from facecluster.io import write_array_with_sidecar
    from facecluster.data.synthetic import make_synthetic
    X, y = make_synthetic(n_identities=6, per_identity=30, dim=16, spread=0.03, random_state=1)
    reduced = tmp_path / "reduced"
    clusters = tmp_path / "clusters"
    stem = "synthetic_pca_dim16"
    write_array_with_sidecar(reduced / f"{stem}.npy", X,
                             {"detector": "synthetic", "method": "pca", "dim": 16, "params": {}})
    write_array_with_sidecar(clusters / "dbscan" / stem / "good.npy", y.astype("int32"),
                             {"algorithm": "dbscan", "params": {"eps": 0.4}})
    write_array_with_sidecar(clusters / "dbscan" / stem / "bad.npy", np.zeros(len(X), "int32"),
                             {"algorithm": "dbscan", "params": {"eps": 9.0}})  # 1 cluster -> tier1 filtered
    out = tmp_path / "results.json"
    calls = {"n": 0}
    real = T.evaluate_one
    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)
    monkeypatch.setattr(T, "evaluate_one", counting)
    T.evaluate_directory(reduced, clusters, out, cfg={}, random_state=0)
    first = calls["n"]
    T.evaluate_directory(reduced, clusters, out, cfg={}, random_state=0)
    assert first == 2          # survivor + filtered both evaluated on first run
    assert calls["n"] - first == 0  # resume re-evaluates NOTHING (filtered pair persisted in .seen.json)
