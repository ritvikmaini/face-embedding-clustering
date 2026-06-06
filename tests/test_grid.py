from facecluster.grid import param_grid, grid_size
from facecluster.config import load_config

def test_flat_hdbscan_no_crash():
    cfg = load_config()
    grids = list(param_grid(cfg, "hdbscan"))
    assert len(grids) == 2  # min_cluster_size [5,10] x rest singletons
    assert grids[0]["min_samples"] is None  # null preserved

def test_dbscan_cartesian():
    cfg = load_config()
    grids = list(param_grid(cfg, "dbscan"))
    assert len(grids) == 2 * 2 * 1  # eps x min_samples x metric

def test_documented_counts():
    cfg = load_config()
    counts = {a: grid_size(cfg, a) for a in cfg["clustering"]}
    # Fresh public grid (R-012): exact counts, NOT "496"
    assert counts == {"dbscan": 4, "hdbscan": 2, "agglomerative": 2, "chinese_whispers": 2}
