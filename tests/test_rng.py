import numpy as np
from facecluster.rng import make_rng, derive_seed

def test_make_rng_is_generator_and_seeded():
    a = make_rng(0).normal(size=5)
    b = make_rng(0).normal(size=5)
    assert isinstance(make_rng(0), np.random.Generator)
    assert np.array_equal(a, b)

def test_derive_seed_deterministic():
    assert derive_seed(42, "reduce", 3) == derive_seed(42, "reduce", 3)

def test_derive_seed_decorrelates_prefix_tags():
    # Regression for the truncation bug: prefix-sharing tags must NOT collide.
    seeds = {
        derive_seed(42, "reduce"),
        derive_seed(42, "reducer"),
        derive_seed(42, "step1"),
        derive_seed(42, "step2"),
        derive_seed(42, "clusterA"),
        derive_seed(42, "clusterB"),
    }
    assert len(seeds) == 6  # all distinct

def test_derive_seed_int_str_distinct():
    assert derive_seed(0, 97) != derive_seed(0, "a")

def test_derive_seed_varies_with_master():
    assert derive_seed(1, "x") != derive_seed(2, "x")
