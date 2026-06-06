import numpy as np
from facecluster.contract import validate_embeddings
from facecluster.data.synthetic import make_synthetic

def test_satisfies_contract():
    X, y = make_synthetic(n_identities=10, per_identity=20, dim=64, random_state=42)
    validate_embeddings(X)
    assert X.shape == (200, 64)
    assert y.shape == (200,)
    assert len(np.unique(y)) == 10

def test_seed_reproducible():
    a, ya = make_synthetic(n_identities=5, per_identity=8, dim=32, random_state=7)
    b, yb = make_synthetic(n_identities=5, per_identity=8, dim=32, random_state=7)
    assert np.array_equal(a, b) and np.array_equal(ya, yb)

def test_seed_varies():
    a, _ = make_synthetic(n_identities=5, per_identity=8, dim=32, random_state=7)
    b, _ = make_synthetic(n_identities=5, per_identity=8, dim=32, random_state=8)
    assert not np.array_equal(a, b)

def test_blobs_are_recoverable():
    # Intra-identity cosine similarity should exceed inter-identity on average.
    X, y = make_synthetic(n_identities=8, per_identity=25, dim=128,
                          spread=0.05, random_state=1)
    S = X @ X.T
    same = y[:, None] == y[None, :]
    np.fill_diagonal(same, False)
    intra = S[same].mean()
    inter = S[~same].mean()
    assert intra > inter + 0.2
