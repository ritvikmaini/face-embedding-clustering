import matplotlib
matplotlib.use("Agg")
import numpy as np
from facecluster.data.synthetic import make_synthetic
from facecluster.viz.projection import plot_projection
from facecluster.viz.hopkins_null import plot_hopkins_null
from facecluster.viz.comparison import (plot_composite_boxplot, plot_quality_vs_coverage,
                                        plot_best_scores, plot_cluster_size_hist)
from facecluster.viz.architecture import render_architecture

def _recs():
    return [{"algorithm": a, "composite_score": s, "silhouette_coefficient": s,
             "noise_fraction": 1 - s}
            for a in ["dbscan", "chinese_whispers"] for s in (0.2, 0.5, 0.8)]

def test_projection(tmp_path):
    X, y = make_synthetic(n_identities=6, per_identity=20, dim=32, spread=0.05, random_state=1)
    out = plot_projection(X, y, tmp_path / "proj.png", method="pca", random_state=0)
    assert out.exists() and out.stat().st_size > 0

def test_projection_with_noise(tmp_path):
    X, y = make_synthetic(n_identities=5, per_identity=15, dim=24, spread=0.05, random_state=1)
    y = y.copy()
    y[:5] = -1
    out = plot_projection(X, y, tmp_path / "proj2.png", method="pca", random_state=0)
    assert out.exists() and out.stat().st_size > 0

def test_hopkins_null(tmp_path):
    X, _ = make_synthetic(n_identities=6, per_identity=20, dim=16, spread=0.04, random_state=1)
    out = plot_hopkins_null(X, tmp_path / "null.png", runs=3, mc_pvalue_sims=30, random_state=0)
    assert out.exists() and out.stat().st_size > 0

def test_composite_boxplot(tmp_path):
    out = plot_composite_boxplot(_recs(), tmp_path / "box.png")
    assert out.exists() and out.stat().st_size > 0

def test_quality_vs_coverage(tmp_path):
    out = plot_quality_vs_coverage(_recs(), tmp_path / "qc.png")
    assert out.exists() and out.stat().st_size > 0

def test_best_scores(tmp_path):
    out = plot_best_scores(_recs(), tmp_path / "best.png")
    assert out.exists() and out.stat().st_size > 0

def test_cluster_size_hist(tmp_path):
    labels = np.array([0] * 10 + [1] * 5 + [2] * 8 + [-1] * 3)
    out = plot_cluster_size_hist(labels, tmp_path / "hist.png")
    assert out.exists() and out.stat().st_size > 0

def test_architecture(tmp_path):
    out = render_architecture(tmp_path / "arch.png")
    assert out.exists() and out.stat().st_size > 0

def test_projection_comparison(tmp_path):
    from facecluster.viz.projection import plot_projection_comparison
    X, y = make_synthetic(n_identities=6, per_identity=20, dim=32, spread=0.05, random_state=1)
    pred = y.copy()
    pred[:10] = -1  # some noise in the predicted panel
    out = plot_projection_comparison(X, pred, y, tmp_path / "pair.png", method="pca",
                                     random_state=0, ari=0.87)
    assert out.exists() and out.stat().st_size > 0
