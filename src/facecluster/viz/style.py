"""Shared visual theme. Importing this sets the Agg backend (headless/CI-safe) and exposes a
configured pyplot. Call apply_theme() at the top of every plotting function for consistency."""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

_APPLIED = False

def apply_theme() -> None:
    global _APPLIED
    if _APPLIED:
        return
    sns.set_theme(context="notebook", style="whitegrid", palette="deep")
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 170,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "legend.framealpha": 0.9,
    })
    _APPLIED = True
