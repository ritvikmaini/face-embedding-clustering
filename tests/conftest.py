import numpy as np
import pytest

@pytest.fixture
def rng():
    return np.random.default_rng(0)

@pytest.fixture
def tmp_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("FACECLUSTER_DATA", str(tmp_path))
    return tmp_path
