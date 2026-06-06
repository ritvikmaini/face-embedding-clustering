import numpy as np
import pytest
from facecluster.contract import validate_embeddings, ContractError

def _unit(rng, n=20, d=8):
    X = rng.normal(size=(n, d))
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float64)

def test_valid_passes(rng):
    X = _unit(rng)
    validate_embeddings(X)  # no raise

def test_float32_rejected(rng):
    X = _unit(rng).astype(np.float32)
    with pytest.raises(ContractError, match="float64"):
        validate_embeddings(X)

def test_non_unit_norm_rejected(rng):
    X = _unit(rng) * 2.0
    with pytest.raises(ContractError, match="unit norm"):
        validate_embeddings(X)

def test_nan_rejected(rng):
    X = _unit(rng)
    X[0, 0] = np.nan
    with pytest.raises(ContractError, match="finite"):
        validate_embeddings(X)

def test_zero_row_rejected(rng):
    X = _unit(rng)
    X[0] = 0.0
    with pytest.raises(ContractError):
        validate_embeddings(X)
