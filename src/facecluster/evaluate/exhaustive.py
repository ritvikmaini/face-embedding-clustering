"""Exhaustive evaluation: score every (embedding, labels) pair with NO gating.

The unfiltered comparison view for the results notebook (contrast with tiered.py, which keeps
only survivors). Records carry the label sidecar's params (R-026).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .hopkins import hopkins
from .metrics import base_metrics, sklearn_indices, dbcv_score, geometric_metrics, dunn_index
from ..io import read_sidecar


def _label_params(lbl_path: Path):
    side = lbl_path.with_suffix(".json")
    if side.exists():
        meta = read_sidecar(lbl_path)
        return meta.get("algorithm"), meta.get("params", {})
    return None, {}


def evaluate_directory(reduced_dir, clusters_dir, out_file, random_state=42) -> list[dict]:
    reduced_dir, clusters_dir, out_file = Path(reduced_dir), Path(clusters_dir), Path(out_file)
    results: list[dict] = []
    for algo_dir in sorted(p for p in clusters_dir.iterdir() if p.is_dir()):
        for emb_dir in sorted(p for p in algo_dir.iterdir() if p.is_dir()):
            emb_path = reduced_dir / f"{emb_dir.name}.npy"
            if not emb_path.exists():
                continue
            X = np.load(emb_path)
            emb_meta = read_sidecar(emb_path) if emb_path.with_suffix(".json").exists() else {}
            for lbl in sorted(emb_dir.glob("*.npy")):
                labels = np.load(lbl)
                rec = {**base_metrics(X, labels),
                       "hopkins_statistic": hopkins(X, random_state=random_state)}
                rec.update(sklearn_indices(X, labels, random_state=random_state))
                rec.update(dbcv_score(X, labels))
                rec.update(geometric_metrics(X, labels))
                rec.update(dunn_index(X, labels))
                algo, params = _label_params(lbl)
                rec.update({"algorithm": algo or algo_dir.name, "params": params,
                            "embedding_meta": emb_meta,
                            "embedding_file": str(emb_path), "labels_file": str(lbl)})
                results.append(rec)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2))
    return results
