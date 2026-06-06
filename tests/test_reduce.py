import numpy as np
from facecluster.reduce import preprocess, reduce_all
from facecluster.data.synthetic import make_synthetic
from facecluster.io import discover_arrays

def test_preprocess_drops_constant_column():
    X = np.random.default_rng(0).normal(size=(50, 6))
    X[:, 2] = 1.0  # constant
    Xp = preprocess(X)
    assert Xp.shape[1] == 5
    assert np.allclose(Xp.mean(0), 0.0, atol=1e-9)  # mean-centered

def test_reduce_writes_sidecars(tmp_path):
    X, _ = make_synthetic(n_identities=8, per_identity=10, dim=40, random_state=1)
    np.save(tmp_path / "synthetic.npy", X)
    out = tmp_path / "reduced"
    reduce_all(tmp_path / "synthetic.npy", out, cfg=_small_cfg(), random_state=1)
    metas = [m for _, m in discover_arrays(out)]
    methods = sorted(m["method"] for m in metas)
    assert "pca" in methods and "umap" in methods
    pca = [m for m in metas if m["method"] == "pca"][0]
    assert pca["dim"] in (16, 32)

def _small_cfg():
    return {"reduce": {
        "pca": {"dimensions": [16], "svd_solver": "full"},
        "umap": {"dimensions": [8], "n_neighbors": [10], "min_dist": [0.0],
                 "metric": "cosine", "force_approximation_algorithm": True}}}

def test_umap_reproducible(tmp_path):
    X, _ = make_synthetic(n_identities=6, per_identity=10, dim=40, random_state=2)
    np.save(tmp_path / "s.npy", X)
    reduce_all(tmp_path / "s.npy", tmp_path / "r1", cfg=_small_cfg(), random_state=5)
    reduce_all(tmp_path / "s.npy", tmp_path / "r2", cfg=_small_cfg(), random_state=5)
    a = np.load(sorted((tmp_path / "r1").glob("*umap*.npy"))[0])
    b = np.load(sorted((tmp_path / "r2").glob("*umap*.npy"))[0])
    assert np.allclose(a, b)
