"""Clusterability-significance figure: observed Hopkins vs TWO null distributions.

Primary verdict = the permutation (shuffle) null -> p_shuffle (assumption-free). The whitened-
Gaussian null -> p_gauss is shown as a faithful-to-thesis contrast (it over-rejects bounded data
at low dimension, see L-032). Generated on clustered data where both nulls honestly agree.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .style import apply_theme, plt
from ..evaluate.hopkins_significance import (
    significance_check, _hopkins_custom_null, _shuffle_null,
)
from ..rng import derive_seed

def plot_hopkins_null(X, out_png, runs: int = 15, mc_pvalue_sims: int = 200,
                      random_state: int = 0) -> Path:
    apply_theme()
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    res = significance_check(X, runs=runs, mc_pvalue_sims=mc_pvalue_sims, random_state=random_state)
    m = min(5000, max(10, int(0.05 * n)), n - 1)

    # permutation null distribution (primary, compared against observed H_base)
    shuf = np.array([_shuffle_null(X, m, derive_seed(random_state, "shuffle", b))
                     for b in range(mc_pvalue_sims)], dtype=float)
    # whitened-Gaussian null distribution (secondary, compared against H_gauss); the Gaussian
    # MC null mirrors significance_check's p_gauss construction (raw normals, not the whitened X).
    rng0 = np.random.default_rng(random_state)

    def gauss_null(m_, d_, r_):
        return r_.normal(size=(m_, d_))

    gauss = np.array([_hopkins_custom_null(rng0.normal(size=(n, d)), gauss_null, m, "euclidean",
                                           np.random.default_rng(b + 12345))
                      for b in range(mc_pvalue_sims)], dtype=float)

    out_png = Path(out_png)
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.hist(shuf, bins=30, density=True, alpha=0.75, color="#4C72B0", label="permutation null")
    ax.hist(gauss, bins=30, density=True, alpha=0.45, color="#C44E52", label="Gaussian null")
    ax.axvline(res["H_base"], color="#1a1a1a", lw=2.4, label=f"observed H = {res['H_base']:.3f}")
    ax.axvline(res["H_gauss"], color="#C44E52", lw=1.4, ls="--", alpha=0.9,
               label=f"whitened H = {res['H_gauss']:.3f}")
    txt = (f"p_shuffle = {res['p_shuffle']:.3g}   (primary)\n"
           f"p_gauss   = {res['p_gauss']:.3g}")
    ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", ha="left", fontsize=10,
            family="monospace", bbox=dict(boxstyle="round", fc="white", ec="#888888", alpha=0.92))
    ax.set_xlabel("Hopkins statistic")
    ax.set_ylabel("density")
    ax.set_title("Clusterability significance: observed H vs null distributions")
    ax.legend(loc="upper right")
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
