def test_import_and_config():
    import facecluster
    from facecluster.config import load_config
    cfg = load_config()
    assert facecluster.__version__
    assert cfg["random_state"] == 42
    assert "hdbscan" in cfg["clustering"]
    # R-006: flat hdbscan — values are lists, not nested phase dicts
    assert isinstance(cfg["clustering"]["hdbscan"]["min_cluster_size"], list)
