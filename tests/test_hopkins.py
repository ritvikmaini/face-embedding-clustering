import numpy as np
from facecluster.evaluate.hopkins import hopkins
from facecluster.evaluate.hopkins_significance import significance_check
from facecluster.data.synthetic import make_synthetic

def test_uniform_near_half():
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(2000, 10))
    h = hopkins(X, random_state=0)
    assert 0.4 < h < 0.6

def test_clustered_high():
    X, _ = make_synthetic(n_identities=10, per_identity=50, dim=16, spread=0.03, random_state=1)
    h = hopkins(X, random_state=0)
    assert h > 0.75

def test_seeded_identical():
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(500, 8))
    assert hopkins(X, random_state=3) == hopkins(X, random_state=3)

def test_significance_separates():
    X, _ = make_synthetic(n_identities=10, per_identity=50, dim=16, spread=0.03, random_state=2)
    res = significance_check(X, runs=5, mc_pvalue_sims=50, random_state=0)
    assert res["p_shuffle"] < 0.05            # primary, assumption-free verdict: clustered
    assert res["H_shuffle"] < res["H_base"]

def test_permutation_null_uniform_not_significant():
    rng = np.random.default_rng(5)
    X = rng.uniform(size=(800, 12))
    res = significance_check(X, runs=5, mc_pvalue_sims=50, random_state=0)
    assert res["p_shuffle"] > 0.05            # permutation null correctly NOT significant

def test_nulls_agree_on_moderate_dim_uniform():
    # At moderate/high dim the whitened-Gaussian null is well-calibrated: both nulls agree
    # that uniform data is unstructured.
    rng = np.random.default_rng(5)
    X = rng.uniform(size=(800, 12))
    res = significance_check(X, runs=5, mc_pvalue_sims=100, random_state=0)
    assert res["p_gauss"] > 0.05
    assert res["p_shuffle"] > 0.05

def test_gaussian_null_overrejects_low_dim_uniform():
    # Documented limitation (L-032): at LOW dim the whitened-Gaussian null OVER-REJECTS bounded
    # data (false positive), while the permutation null stays correct. Pins the verified contrast.
    rng = np.random.default_rng(5)
    X = rng.uniform(size=(800, 5))
    res = significance_check(X, runs=5, mc_pvalue_sims=100, random_state=0)
    assert res["p_gauss"] < 0.05              # over-rejection (the limitation)
    assert res["p_shuffle"] > 0.05            # the permutation fix works
