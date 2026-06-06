"""External (supervised) validation vs ground-truth identity labels.

The headline upgrade the source thesis lacked: with ground truth (synthetic built-in labels, or
the LFW identity sidecar) we can score clustering with ARI / NMI / homogeneity / completeness /
v-measure. Noise points (pred == -1) are excluded by default, and `coverage` reports the clustered
fraction the metrics were computed on — so a clusterer that marks most points as noise and scores
high on the few it kept is exposed (low coverage) rather than flattered.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
)


def external_metrics(y_true, y_pred, exclude_noise: bool = True) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_total = len(y_true)
    mask = (y_pred != -1) if exclude_noise else np.ones(n_total, bool)
    yt, yp = y_true[mask], y_pred[mask]
    n_eval = int(mask.sum())
    if n_eval == 0:
        return {"ari": None, "nmi": None, "homogeneity": None, "completeness": None,
                "v_measure": None, "coverage": 0.0, "n_evaluated": 0, "n_total": n_total}
    hom, comp, v = homogeneity_completeness_v_measure(yt, yp)
    return {
        "ari": float(adjusted_rand_score(yt, yp)),
        "nmi": float(normalized_mutual_info_score(yt, yp)),
        "homogeneity": float(hom), "completeness": float(comp), "v_measure": float(v),
        "coverage": n_eval / n_total, "n_evaluated": n_eval, "n_total": n_total,
    }
