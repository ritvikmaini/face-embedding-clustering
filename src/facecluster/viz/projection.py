"""2D projection of clusters (UMAP or PCA to 2D), colored by label — the 'it found identities' visual."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from matplotlib.colors import ListedColormap
import seaborn as sns
from .style import apply_theme, plt


def to_2d(X, method="umap", random_state=42):
    if method == "umap":
        import umap
        return umap.UMAP(n_components=2, metric="cosine", init="random",
                         random_state=random_state).fit_transform(X)
    from sklearn.decomposition import PCA
    return PCA(n_components=2, random_state=random_state).fit_transform(X)


def _scatter_2d(ax, Z, labels) -> int:
    """Scatter a 2D embedding colored by label (noise == -1 in light gray). Returns cluster count."""
    labels = np.asarray(labels)
    noise = labels == -1
    if noise.any():
        ax.scatter(Z[noise, 0], Z[noise, 1], s=10, c="#cccccc", linewidths=0, alpha=0.6,
                   label="noise")
    pts = ~noise
    uniq = np.unique(labels[pts])
    if pts.any():
        palette = sns.color_palette("husl", max(len(uniq), 1))
        remap = {c: i for i, c in enumerate(uniq)}
        colors = np.array([remap[c] for c in labels[pts]])
        ax.scatter(Z[pts, 0], Z[pts, 1], s=16, c=colors, cmap=ListedColormap(palette),
                   linewidths=0, alpha=0.85)
    ax.set_xticks([])
    ax.set_yticks([])
    return len(uniq)


def plot_projection(X, labels, out_png, method="umap", random_state=42, title=None) -> Path:
    apply_theme()
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    Z = to_2d(X, method=method, random_state=random_state)
    out_png = Path(out_png)
    fig, ax = plt.subplots(figsize=(6.6, 5.8))
    n_clusters = _scatter_2d(ax, Z, labels)
    ax.set_title(title or f"2D {method.upper()} projection — {n_clusters} clusters")
    ax.set_xlabel(f"{method.upper()}-1")
    ax.set_ylabel(f"{method.upper()}-2")
    if (labels == -1).any():
        ax.legend(loc="best")
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def plot_projection_comparison(X, pred_labels, true_labels, out_png, method="umap",
                               random_state=42, ari=None, title=None) -> Path:
    """Two-panel 2D projection (shared embedding): left = predicted clusters, right = true identities."""
    apply_theme()
    Z = to_2d(np.asarray(X, dtype=float), method=method, random_state=random_state)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8), sharex=True, sharey=True)
    npred = _scatter_2d(axes[0], Z, pred_labels)
    ntrue = _scatter_2d(axes[1], Z, true_labels)
    axes[0].set_title(f"Predicted clusters ({npred})")
    axes[1].set_title(f"True identities ({ntrue})")
    for ax in axes:
        ax.set_xlabel(f"{method.upper()}-1")
    axes[0].set_ylabel(f"{method.upper()}-2")
    sup = title or "External validation: clusters vs identities"
    if ari is not None:
        sup += f"   (best ARI = {ari:.3f})"
    fig.suptitle(sup, fontsize=14, fontweight="bold")
    out_png = Path(out_png)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
