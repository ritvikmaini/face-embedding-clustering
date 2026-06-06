"""Manual (NOT CI): regenerate the LFW showcase figure + cleaned benchmark JSON.

Requires the [lfw] extra and prior extraction + pipeline runs:

    pip install -e ".[lfw]"
    python -c "from facecluster.data.lfw_extract import extract_lfw; \
               extract_lfw('data/lfw/embeddings', max_people=25, min_faces_per_person=20)"
    python -c "from facecluster.pipeline import run_pipeline; \
               run_pipeline(source='lfw', data_root='data/lfw', random_state=0)"
    python -c "from facecluster.data.lfw_extract import extract_lfw; \
               extract_lfw('data/lfw_hard/embeddings', max_people=80, min_faces_per_person=5)"
    python -c "from facecluster.pipeline import run_pipeline; \
               run_pipeline(source='lfw', data_root='data/lfw_hard', random_state=0)"
    python scripts/generate_lfw_figure.py

Writes docs/lfw_projection.png (readable 25-identity hero) and docs/lfw_results.json (the harder
80-identity benchmark, with local paths stripped to repo-relative). LFW is a public dataset, so
both artifacts are leak-safe.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from facecluster.viz.projection import plot_projection_comparison

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
READABLE = REPO / "data" / "lfw"        # 25 identities -> readable projection
BENCHMARK = REPO / "data" / "lfw_hard"  # 80 identities -> credible benchmark with spread


def _ari(rec) -> float:
    return (rec.get("external") or {}).get("ari") or -1.0


def _relativize(s: str) -> str:
    s = str(s)
    i = s.find("/data/")
    return s[i + 1:] if i >= 0 else s


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)

    # Readable hero: 25 distinct identities, best config, predicted vs true on a shared 2D embedding.
    results = json.loads((READABLE / "results" / "evaluation_metrics.json").read_text())
    best = max(results, key=_ari)
    X = np.load(READABLE / "embeddings" / "lfw.npy")
    y_true = np.load(READABLE / "embeddings" / "lfw.labels.npy")
    pred = np.load(best["labels_file"])
    plot_projection_comparison(
        X, pred, y_true, DOCS / "lfw_projection.png", method="umap", random_state=0,
        ari=_ari(best),
        title=f"LFW external validation — {best['algorithm']} ({len(np.unique(y_true))} identities)",
    )

    # Credible benchmark JSON (harder 80-identity set, paths relativized) for notebook 02 / README.
    bench = json.loads((BENCHMARK / "results" / "evaluation_metrics.json").read_text())
    for rec in bench:
        for k in ("embedding_file", "labels_file"):
            if k in rec:
                rec[k] = _relativize(rec[k])
    (DOCS / "lfw_results.json").write_text(json.dumps(bench, indent=2))
    print(f"hero: {best['algorithm']} ARI={_ari(best):.3f} -> docs/lfw_projection.png")
    print(f"benchmark: {len(bench)} survivors -> docs/lfw_results.json")


if __name__ == "__main__":
    main()
