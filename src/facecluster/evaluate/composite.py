"""Composite score: min-max normalize each term ACROSS the valid set, then weighted sum.

composite = 0.35*sil + 0.15*dbcv + 0.20*(1-noise) + 0.10*(1-dbi) + 0.20*hopkins
(1-noise) and (1-dbi) invert those terms so LOW noise and LOW Davies-Bouldin score HIGH.
A record is 'valid' if silhouette and DBI are both present (excludes single-cluster collapses).

IMPORTANT: this is a WHOLE-SET post-pass — normalization is across all valid records, so it
must be called ONCE after every evaluation record exists, never per-record.

Missing-value policy (faithful to the source thesis `fillna(0)`): a VALID record (silhouette and
DBI present) whose dbcv_score or hopkins_statistic is None/NaN receives 0 credit on that term —
i.e. a missing term is treated as the WORST, not excluded/renormalized. In the tiered pipeline
survivors always have hopkins (it is gated), so in practice only dbcv can be missing (0.15 weight).
"""
from __future__ import annotations
import math
import numpy as np

DEFAULT_WEIGHTS = {"silhouette": 0.35, "dbcv": 0.15, "noise": 0.20, "dbi": 0.10, "hopkins": 0.20}


def _minmax(vals):
    arr = np.array([v if (v is not None and not (isinstance(v, float) and math.isnan(v))) else np.nan
                    for v in vals], dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.full(arr.shape, np.nan)
    mn, mx = finite.min(), finite.max()
    if mn == mx:
        return np.where(np.isfinite(arr), 0.5, np.nan)
    return (arr - mn) / (mx - mn)


def compute_composite(records: list[dict], weights: dict | None = None) -> list[dict]:
    w = weights or DEFAULT_WEIGHTS

    def valid(r):
        return r.get("silhouette_coefficient") is not None and r.get("davies_bouldin_index") is not None

    idx = [i for i, r in enumerate(records) if valid(r)]
    if not idx:
        for r in records:
            r["composite_score"] = None
        return records

    def g(key):
        return [records[i].get(key) for i in idx]

    n_sil = _minmax(g("silhouette_coefficient"))
    n_dbcv = _minmax(g("dbcv_score"))
    n_noise = _minmax(g("noise_fraction"))
    n_dbi = _minmax(g("davies_bouldin_index"))
    n_hop = _minmax(g("hopkins_statistic"))
    for j, i in enumerate(idx):
        records[i]["composite_score"] = float(
            w["silhouette"] * np.nan_to_num(n_sil[j], nan=0.0)
            + w["dbcv"] * np.nan_to_num(n_dbcv[j], nan=0.0)
            + w["noise"] * (1.0 - np.nan_to_num(n_noise[j], nan=0.0))
            + w["dbi"] * (1.0 - np.nan_to_num(n_dbi[j], nan=0.0))
            + w["hopkins"] * np.nan_to_num(n_hop[j], nan=0.0)
        )
    for r in records:
        r.setdefault("composite_score", None)
    return records
