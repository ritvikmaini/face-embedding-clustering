"""Comparison plots reimplemented from the thesis (no proprietary data)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
from .style import apply_theme, plt

def _df(records):
    return pd.DataFrame(records)

def plot_composite_boxplot(records, out_png) -> Path:
    apply_theme()
    df = _df(records).dropna(subset=["composite_score"])
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    sns.boxplot(data=df, x="algorithm", y="composite_score", ax=ax)
    sns.stripplot(data=df, x="algorithm", y="composite_score", ax=ax, color="#222222",
                  size=3, alpha=0.5)
    ax.set_title("Composite score by algorithm")
    ax.set_xlabel("")
    ax.set_ylabel("composite score")
    ax.tick_params(axis="x", rotation=20)
    fig.savefig(Path(out_png))
    plt.close(fig)
    return Path(out_png)

def plot_quality_vs_coverage(records, out_png) -> Path:
    apply_theme()
    df = _df(records).dropna(subset=["silhouette_coefficient", "noise_fraction"])
    df = df.assign(coverage=(1 - df["noise_fraction"]) * 100)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    sns.scatterplot(data=df, x="coverage", y="silhouette_coefficient", hue="algorithm",
                    s=45, alpha=0.8, ax=ax)
    ax.set_xlabel("% of points clustered (coverage)")
    ax.set_ylabel("silhouette coefficient")
    ax.set_title("Cluster quality vs coverage")
    fig.savefig(Path(out_png))
    plt.close(fig)
    return Path(out_png)

def plot_best_scores(records, out_png) -> Path:
    apply_theme()
    df = _df(records).dropna(subset=["composite_score"])
    best = df.groupby("algorithm")["composite_score"].max().reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    sns.barplot(data=best, x="algorithm", y="composite_score", ax=ax)
    ax.set_title("Best composite score per algorithm")
    ax.set_xlabel("")
    ax.set_ylabel("best composite score")
    ax.tick_params(axis="x", rotation=20)
    fig.savefig(Path(out_png))
    plt.close(fig)
    return Path(out_png)

def plot_cluster_size_hist(labels, out_png) -> Path:
    apply_theme()
    labels = np.asarray(labels)
    labels = labels[labels != -1]
    _, counts = np.unique(labels, return_counts=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.hist(counts, bins=min(30, max(5, len(counts))), color="#4C72B0", edgecolor="white")
    ax.set_xlabel("cluster size (points)")
    ax.set_ylabel("frequency")
    ax.set_title("Cluster-size distribution")
    fig.savefig(Path(out_png))
    plt.close(fig)
    return Path(out_png)
