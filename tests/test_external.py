import numpy as np
from facecluster.evaluate.external import external_metrics

def test_perfect():
    y = np.array([0, 0, 1, 1, 2, 2])
    m = external_metrics(y, y.copy())
    assert abs(m["ari"] - 1.0) < 1e-9 and abs(m["nmi"] - 1.0) < 1e-9
    assert m["coverage"] == 1.0

def test_random_low():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, size=500)
    pred = rng.integers(0, 5, size=500)
    m = external_metrics(y, pred)
    assert m["ari"] < 0.1

def test_noise_excluded_and_coverage():
    y = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([0, 0, 1, 1, -1, -1])  # last cluster all noise
    m = external_metrics(y, pred)
    assert m["coverage"] == 4 / 6
    assert m["n_evaluated"] == 4
