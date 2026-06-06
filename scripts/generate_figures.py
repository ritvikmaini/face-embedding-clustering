"""Regenerate the committed showcase figures in docs/ from a REAL seeded synthetic pipeline run.

    python scripts/generate_figures.py

Deterministic. Writes docs/{synthetic_projection,hopkins_null,composite_boxplot,architecture}.png
The data/ workspace it uses is gitignored; only the docs/*.png are committed.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from facecluster.pipeline import run_pipeline
from facecluster.viz.projection import plot_projection
from facecluster.viz.hopkins_null import plot_hopkins_null
from facecluster.viz.comparison import plot_composite_boxplot
from facecluster.viz.architecture import render_architecture

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
DATA = REPO / "data" / "figgen"  # gitignored

def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    out = run_pipeline(random_state=0, data_root=DATA,
                       n_identities=12, per_identity=40, dim=64, spread=0.05)
    results = json.loads(out["results_file"].read_text())
    best = max((r for r in results if r.get("composite_score") is not None),
               key=lambda r: r["composite_score"])
    # Hero: project the ORIGINAL embeddings to 2D, colored by the best clustering's labels.
    X_raw = np.load(DATA / "embeddings" / "synthetic.npy")
    labels = np.load(best["labels_file"])
    plot_projection(X_raw, labels, DOCS / "synthetic_projection.png", method="umap",
                    random_state=0,
                    title=f"Recovered identities — {best['algorithm']} (synthetic)")
    # Hopkins significance at an HONEST dimension (whitened-Gaussian null in its calibrated regime),
    # so BOTH the permutation and Gaussian nulls agree the clustered data is significant. The
    # divergence/over-rejection of the Gaussian null at other dimensions is taught in notebook 03.
    from facecluster.data.synthetic import make_synthetic
    X_hop, _ = make_synthetic(n_identities=10, per_identity=50, dim=16, spread=0.03, random_state=0)
    plot_hopkins_null(X_hop, DOCS / "hopkins_null.png", runs=15, mc_pvalue_sims=200, random_state=0)
    plot_composite_boxplot(results, DOCS / "composite_boxplot.png")
    render_architecture(DOCS / "architecture.png")
    print("wrote:", *(p.name for p in sorted(DOCS.glob("*.png"))))

if __name__ == "__main__":
    main()
