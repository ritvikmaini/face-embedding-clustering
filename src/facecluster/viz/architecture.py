"""Render the pipeline architecture diagram as a PNG (pure matplotlib; deterministic)."""
from __future__ import annotations
from pathlib import Path
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from .style import apply_theme, plt

STAGES = ["Embeddings\n(synthetic / LFW)", "Dedup\n(content hash)", "Reduce\n(PCA / UMAP)",
          "Cluster\n(DBSCAN / HDBSCAN /\nAgglom / Chinese W.)", "Evaluate\n(3-tier + Hopkins)",
          "Composite +\nExternal (ARI / NMI)"]

def render_architecture(out_png) -> Path:
    apply_theme()
    fig, ax = plt.subplots(figsize=(13, 2.8))
    ax.axis("off")
    w, gap, x = 1.7, 0.55, 0.2
    edges = []
    for s in STAGES:
        box = FancyBboxPatch((x, 0.6), w, 1.3, boxstyle="round,pad=0.06",
                             fc="#eef3fb", ec="#3b6ea5", lw=1.6)
        ax.add_patch(box)
        ax.text(x + w / 2, 1.25, s, ha="center", va="center", fontsize=9.5)
        edges.append((x + w, x + w + gap))
        x += w + gap
    for a, b in edges[:-1]:
        ax.add_patch(FancyArrowPatch((a, 1.25), (b, 1.25), arrowstyle="-|>",
                                     mutation_scale=15, color="#3b6ea5", lw=1.4))
    ax.set_xlim(0, x)
    ax.set_ylim(0, 2.5)
    fig.savefig(Path(out_png))
    plt.close(fig)
    return Path(out_png)
