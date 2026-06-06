"""Hyperparameter grid expansion. FLAT for every algorithm (R-006) — Cartesian product."""
from __future__ import annotations
import itertools

def param_grid(cfg: dict, algo: str):
    algo_cfg = cfg["clustering"][algo]
    keys = list(algo_cfg.keys())
    for values in itertools.product(*(algo_cfg[k] for k in keys)):
        yield dict(zip(keys, values))

def grid_size(cfg: dict, algo: str) -> int:
    n = 1
    for v in cfg["clustering"][algo].values():
        n *= len(v)
    return n
