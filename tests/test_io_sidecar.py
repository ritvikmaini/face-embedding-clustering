import numpy as np
from facecluster.io import write_array_with_sidecar, read_sidecar, discover_arrays

def test_sidecar_roundtrip(tmp_path):
    X = np.zeros((3, 4))
    meta = {"detector": "synthetic", "method": "pca", "dim": 4, "params": {"svd_solver": "full"}}
    p = write_array_with_sidecar(tmp_path / "synthetic_pca_dim4.npy", X, meta)
    assert p.exists() and p.with_suffix(".json").exists()
    got = read_sidecar(p)
    assert got["method"] == "pca" and got["dim"] == 4

def test_discover_uses_sidecars(tmp_path):
    for name, m in [("a", {"method": "pca", "dim": 2}), ("b", {"method": "umap", "dim": 2})]:
        write_array_with_sidecar(tmp_path / f"{name}.npy", np.zeros((2, 2)), m)
    found = {meta["method"] for _, meta in discover_arrays(tmp_path)}
    assert found == {"pca", "umap"}
