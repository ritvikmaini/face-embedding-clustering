# Methodology

The public value of this project is the evaluation methodology, not the face embeddings. The embeddings are produced by a pre-trained ArcFace model and treated as a black box; everything below operates on embeddings and is independent of how they were produced. Four ideas carry the weight, followed by the external-validation layer and the reproducibility contract.

## 1. Content-hash deduplication (`dedup.py`)

Real embedding collections contain exact and near-exact duplicates (the same face exported twice, re-encoded with floating-point jitter). Deduplicating *by content* — not by any upstream identifier — keeps the pipeline self-contained.

- **Hash.** Each vector is L2-normalized, rounded to a fixed number of decimals (to collapse sub-rounding jitter), and digested with `blake2b`. Vectors that are identical up to that jitter map to one group.
- **Negative-zero canonicalization.** Rounding preserves the IEEE sign of zero, so `-0.0` and `+0.0` would serialize to different bytes and split a genuine duplicate whose component straddles zero. The rounded array is canonicalized so the two map together.
- **Reject taxonomy.** Inputs that can't be used are classified — not 1-D, non-finite, zero/invalid norm, unparseable — so failures are auditable rather than silent.
- **Integrity guarantee.** The unique set is validated against the embedding contract (float64, finite, strict unit norm) before it is returned, and the audit satisfies `ok_rows == n_groups + duplicates_collapsed`.

The representative of each group is its first occurrence, re-normalized. The pipeline does pure-embedding dedup only; any identifier-based union from the original system is intentionally out of scope.

## 2. Hopkins clusterability — with significance (`hopkins.py`, `hopkins_significance.py`)

Most pipelines cluster first and ask questions later. Here, clusterability is assessed *before* clustering, and — crucially — with a significance test rather than a single number.

- **Basic Hopkins (the gate).** `H = w / (u + w)`, where `w` sums distances from synthetic null points to the nearest real point and `u` sums real-to-real nearest-neighbour distances. `H ≈ 0.5` means random, `H → 1` means clustered. It is geometry-aware (a sphere-uniform null for unit-norm data, a hypercube-uniform null otherwise) and seeded; it serves as the cheap Tier-1 gate.
  - A subtle trap, fixed here: if the internal null sampler is seeded with the same value used to *generate* the data, the null can alias the data's own rows and report a spurious near-zero statistic. The null seed is therefore derived from — but decorrelated from — the caller's seed, preserving determinism without aliasing.
- **Significance (the showcase).** `significance_check` reports two p-values:
  - **`p_shuffle`** — a per-column permutation null that preserves marginals while destroying joint structure. It makes no distributional assumption and is the **primary verdict**.
  - **`p_gauss`** — a whitened-Gaussian (Mahalanobis-respecting) null with a Monte-Carlo p-value. This is faithful to the original thesis.

  **Diagnosis and correction, not a buried caveat.** The Gaussian null assumes the whitened marginals are approximately Gaussian. They are not for bounded or normalized data, and at low dimension its unbounded null over-reaches the data's support and *over-rejects* — it flags truly-random uniform data as clustered (a false positive), while being well-calibrated at higher dimension. The permutation null is correct at every dimension. Reporting both, naming the failure mode, and defaulting to the assumption-free verdict is the rigorous version of the test. The committed significance figure is generated at a dimension where both nulls agree, and notebook 03 walks through the contrast.

## 3. Three-tier gated evaluation and the composite score (`metrics.py`, `tiered.py`, `composite.py`)

Cluster-validity metrics differ by orders of magnitude in cost. The evaluator spends compute in proportion to promise.

- **Tier 1 (cheap):** cluster count, noise fraction, and the seeded Hopkins gate.
- **Tier 2 (medium):** silhouette, Davies–Bouldin, Calinski–Harabasz — with a silhouette gate.
- **Tier 3 (expensive, survivors only):** **true** DBCV (the real density-based validity index — no proxy), hand-rolled Dunn index, and cohesion/separation geometry.

Evaluation is incremental and resumable: every `(embedding, labels)` pair that is scored — survivor or filtered — is recorded, so a re-run repeats no work, while the results file itself holds only survivors.

**The composite score** combines five min-max-normalized terms across the valid set:

```
0.35·silhouette + 0.15·DBCV + 0.20·(1 − noise) + 0.10·(1 − DBI) + 0.20·Hopkins
```

It is a whole-set post-pass (normalization is across all valid records), computed once after every record exists. The `(1 − noise)` and `(1 − DBI)` inversions make low noise and low Davies–Bouldin score high.

**Missing-value handling, named honestly.** A valid record whose DBCV or Hopkins term is missing receives zero credit on that term — i.e. *missing is treated as worst*. This is a deliberate, thesis-faithful choice, not an oversight; it is documented in the project ledger. Because the composite is a derived ranking signal, the raw per-metric components are kept in every record so a consumer can apply a different policy (exclude-and-renormalize, impute) without re-running anything.

## 4. From-scratch Chinese Whispers (`cluster/chinese_whispers.py`)

Chinese Whispers is implemented directly, with no clustering library — only nearest-neighbour search for graph construction.

- Build a kNN or radius graph in cosine-similarity space; edge weight is `max(0, 1 − cosine distance)`, symmetrized.
- Propagate labels by weighted majority vote in a seeded-random node order, updating in place, until no label changes (or an iteration cap).
- Relabel to a dense `0..C-1` range.

It is deterministic given `random_state`, and ships alongside DBSCAN, HDBSCAN, and Agglomerative behind one uniform runner interface so cross-algorithm comparison is built in.

## External validation — and why coverage matters (`external.py`)

The original unsupervised pipeline had no ground truth, so it could only report *internal* metrics. With ground-truth identities (the synthetic generator emits them; LFW supplies them), the methodology can be validated *externally*: ARI, NMI, homogeneity, completeness, v-measure.

Every external report also includes **coverage** — the fraction of points the metric was computed on. Noise points are excluded by default, so a clusterer that marks 95% of points as noise and scores a perfect ARI on the remaining 5% is exposed by a low coverage number rather than flattered by the high ARI. This pairing — external score *and* coverage — is what makes the comparison honest.

## Reproducibility

- **One `random_state`** threads through synthetic generation, UMAP, Chinese Whispers, and every subsampling and Hopkins computation. Same seed in, same numbers out.
- **JSON sidecars** carry the metadata for every reduced array and label set; nothing downstream parses filenames, which removes a whole class of brittle naming bugs.
- **Two data paths.** The synthetic generator is deterministic and runs in CI; the LFW path is the real-data showcase, gated behind an optional install and never run in CI.

Every claim above is exercised by the test suite and, where it is a non-obvious decision or a fixed gotcha, recorded in the project ledger.
