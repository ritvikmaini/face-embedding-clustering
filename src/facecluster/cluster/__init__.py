"""Clusterer registry: name -> runner(X, params, method, random_state) -> int labels."""
from .dbscan import run_dbscan
from .hdbscan_ import run_hdbscan
from .agglomerative import run_agglomerative
from .chinese_whispers import run_chinese_whispers

RUNNERS = {
    "dbscan": run_dbscan,
    "hdbscan": run_hdbscan,
    "agglomerative": run_agglomerative,
    "chinese_whispers": run_chinese_whispers,
}
