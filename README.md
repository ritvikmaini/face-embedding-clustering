[![CI](https://github.com/ritvikmaini/face-embedding-clustering/actions/workflows/ci.yml/badge.svg)](https://github.com/ritvikmaini/face-embedding-clustering/actions/workflows/ci.yml)

# face-embedding-clustering

**Unsupervised identity grouping of face embeddings — with an evaluation methodology you can trust.**

Given face embeddings with *no labels and no known number of people*, this project groups them into identities and then rigorously asks whether the groups are real: clusterability **significance** testing, a three-tier **gated evaluation**, a **from-scratch** graph clusterer, content-hash **deduplication**, and — validated end to end against ground truth — **external** metrics (ARI / NMI / homogeneity / completeness).

![Predicted clusters vs. true LFW identities](docs/lfw_projection.png)

*Predicted clusters (left) vs. true LFW identities (right) on a shared 2D embedding — the illustrative 25-identity case. The full, harder benchmark is in [Results](#results--lfw-external-validation).*

## What this is (and isn't)

The embeddings come from a **pre-trained ArcFace** model (InsightFace `buffalo_l`). ArcFace is **not** the contribution — it is treated as a black-box feature extractor. The contribution is everything *after* the embedding:

- **unsupervised grouping** with no known identity count, across four clustering algorithms;
- a **rigorous evaluation methodology** — Hopkins clusterability *with significance*, a three-tier gated metric pipeline, a composite score, and honest external validation against ground truth.

Two data paths ship with it: a deterministic **synthetic generator** (for CI and reproducibility) and a real **LFW showcase** (optional, download-on-demand).

## Results — LFW external validation

Harder benchmark: **80 LFW identities** (each with ≥5 images, so some are sparse), ArcFace embeddings, the public grid below. Best configuration per algorithm, scored against ground-truth identities:

| algorithm | ARI | NMI | coverage | clusters (true = 80) |
|---|---:|---:|---:|---:|
| DBSCAN | 0.999 | 0.998 | 1.00 | 78 |
| HDBSCAN | 0.999 | 0.996 | 0.90 | 56 |
| Chinese Whispers | 0.998 | 0.997 | 1.00 | 77 |
| Agglomerative | 0.998 | 0.995 | 1.00 | 75 |

Across the whole grid the external score spans **ARI 0.19 → 0.999** — the framework discriminates good configurations from bad. The algorithm differences are interpretable: HDBSCAN's minimum-cluster-size sends the sparsest identities to noise (fewer clusters, coverage < 1), while DBSCAN / Agglomerative / Chinese Whispers recover 75–78 of the 80 identities at full coverage.

**Honest framing.** Distinct, well-photographed identities are an *easy* regime for modern ArcFace (1-NN identity purity 100%; mean intra-/inter-identity cosine ≈ 0.67 / 0.01), so the best configurations score near-perfectly. Genuinely hard numbers would come from the long tail (thousands of single-image identities), which is out of scope here. The point is the methodology and the external-validation capability, not a headline accuracy.

## How it works

![Pipeline architecture](docs/architecture.png)

```
embeddings → dedup → reduce (PCA/UMAP) → cluster (×4) → 3-tier gated evaluation → composite + external metrics
```

Every reduced array and label set carries a JSON **sidecar** — metadata is never parsed from filenames. One `random_state` threads through every stochastic step, so runs are reproducible.

## The four differentiators

Full treatment in **[docs/methodology.md](docs/methodology.md)**.

1. **Content-hash dedup** — jitter-tolerant `blake2b` over rounded, L2-normalized vectors, with a reject-reason taxonomy and post-dedup integrity guarantees.
2. **Hopkins clusterability *with significance*** — not just "looks clustered." A permutation-null p-value (assumption-free, the primary verdict) is reported alongside a whitened-Gaussian null; the latter's low-dimension over-rejection is diagnosed and corrected rather than hidden.
3. **Three-tier gated evaluation + composite** — cheap gates (cluster count, noise, Hopkins) before medium (silhouette / Davies–Bouldin / Calinski–Harabasz) before expensive (true DBCV, geometry, Dunn); results combine into a min-max-normalized composite score.
4. **From-scratch Chinese Whispers** — graph clustering (kNN / radius graph in cosine space, weighted label propagation, convergence) implemented without any clustering library.

External validation (`external.py`) always reports **coverage** alongside ARI/NMI, so a clusterer that marks most points as noise and scores high on the rest is exposed, not flattered.

| clusterability significance | composite by algorithm |
|---|---|
| ![Hopkins significance](docs/hopkins_null.png) | ![Composite by algorithm](docs/composite_boxplot.png) |

## Quickstart (synthetic — no downloads)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -c "from facecluster.pipeline import run_pipeline; run_pipeline(random_state=0)"
pytest
```

The public grid is deliberately small for fast CI: **10 clustering configurations × 4 reductions = 40 evaluations** per embedding set. Widen any list in `src/facecluster/config.yaml` to search deeper; counts are computed by `facecluster.grid.grid_size`, never hard-coded.

![Synthetic projection](docs/synthetic_projection.png)

## LFW showcase (real faces)

```bash
pip install -e ".[lfw]"   # InsightFace + onnxruntime; downloads the ArcFace model on first use
python -c "from facecluster.data.lfw_extract import extract_lfw; extract_lfw('data/lfw/embeddings', max_people=25, min_faces_per_person=20)"
python -c "from facecluster.pipeline import run_pipeline; run_pipeline(source='lfw', data_root='data/lfw', random_state=0)"
```

## Notebooks

- **01 · synthetic walkthrough** — the whole pipeline on fabricated data (executed in CI).
- **02 · LFW showcase** — real faces and external validation.
- **03 · Hopkins significance** — clusterability significance, and why the permutation null is the trustworthy verdict.
- **04 · results** — consolidated results, the grid, and honest limitations.

## Reproducibility

Deterministic given `random_state` (synthetic generation, UMAP, Chinese Whispers, all subsampling, all Hopkins). CI runs the full synthetic pipeline and executes notebook 01 on every push.

## Limitations

- The LFW accuracy headline reflects ArcFace on distinct identities, not the difficulty of the long-tail problem.
- The composite score is a within-run min-max ranking, not an absolute quality number.
- The grid is intentionally small for CI; widen it for a deeper search.

## Credits

Based on the author's bachelor thesis at **Hochschule Darmstadt (h_da)**, graded **1.0** and nominated for **Dissertation des Jahres 2025**. This repository is a clean public re-implementation of the thesis's evaluation methodology; the original production data source and any proprietary code are not included.

- 📄 [Thesis (PDF)](docs/thesis.pdf)
- 🎓 [Defense presentation (PDF)](docs/presentation.pdf)

## License

MIT — see [LICENSE](LICENSE).
