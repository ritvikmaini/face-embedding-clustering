import pytest
from facecluster.data.synthetic import make_synthetic
from facecluster.cluster import RUNNERS
from facecluster.grid import param_grid
from facecluster.config import load_config

@pytest.fixture
def easy():
    return make_synthetic(n_identities=6, per_identity=20, dim=32, spread=0.04, random_state=1)

@pytest.mark.parametrize("algo", ["dbscan", "hdbscan", "agglomerative", "chinese_whispers"])
def test_runs_and_shapes(algo, easy):
    X, y = easy
    cfg = load_config()
    params = next(param_grid(cfg, algo))
    method = "pca"
    labels = RUNNERS[algo](X, params, method=method, random_state=0)
    assert labels.shape == (X.shape[0],)
    assert labels.dtype.kind == "i"

def test_hdbscan_flat_config_no_crash(easy):
    # Regression for L-004: flat hdbscan must expand & run without .values() crash.
    X, _ = easy
    cfg = load_config()
    for params in param_grid(cfg, "hdbscan"):
        labels = RUNNERS["hdbscan"](X, params, method="pca", random_state=0)
        assert labels.shape[0] == X.shape[0]
