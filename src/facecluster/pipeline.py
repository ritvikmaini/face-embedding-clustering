"""End-to-end orchestrator: synthetic|provided embeddings -> reduce -> cluster -> tiered evaluate
-> external validation (where ground truth exists) -> composite -> final write.
Deterministic given random_state. CI exercises this on tiny synthetic params only.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
from .config import load_config
from .data.synthetic import save_synthetic
from .reduce import reduce_all
from .grid import param_grid
from .cluster import RUNNERS
from .io import discover_arrays, write_array_with_sidecar, stem_for
from .evaluate.tiered import evaluate_directory
from .evaluate.composite import compute_composite
from .evaluate.external import external_metrics

def run_pipeline(random_state=42, data_root=None, cfg=None,
                 n_identities=50, per_identity=30, dim=512, spread=0.08,
                 source="synthetic") -> dict:
    cfg = cfg or load_config()
    root = Path(data_root) if data_root else Path("data")
    emb_dir = root / "embeddings"
    red_dir = root / "reduced"
    clu_dir = root / "clusters"
    res_dir = root / "results"

    # 1. data
    if source == "synthetic":
        xp, yp = save_synthetic(emb_dir, name="synthetic", n_identities=n_identities,
                                per_identity=per_identity, dim=dim, spread=spread,
                                random_state=random_state)
        y_true = np.load(yp)
    else:
        xp = emb_dir / f"{source}.npy"
        yp = emb_dir / f"{source}.labels.npy"
        y_true = np.load(yp) if yp.exists() else None

    # 2. reduce (writes sidecars)
    reduce_all(xp, red_dir, cfg=cfg, random_state=random_state)

    # 3. cluster: every reduced array x every algorithm x grid; write label sidecars (R-026)
    for npy, meta in discover_arrays(red_dir):
        X = np.load(npy)
        for algo, runner in RUNNERS.items():
            out_emb_dir = clu_dir / algo / npy.stem
            for params in param_grid(cfg, algo):
                labels = runner(X, params, method=meta["method"], random_state=random_state)
                stem = stem_for(algo, "p", params)
                write_array_with_sidecar(out_emb_dir / f"{stem}.npy", labels,
                                         {"algorithm": algo, "params": params})

    # 4. tiered evaluation (incremental + .seen.json resume)
    res_dir.mkdir(parents=True, exist_ok=True)
    results_file = res_dir / "evaluation_metrics.json"
    results = evaluate_directory(red_dir, clu_dir, results_file, cfg=cfg, random_state=random_state)

    # 5. external validation where ground truth length matches
    if y_true is not None:
        for r in results:
            labels = np.load(r["labels_file"])
            if len(labels) == len(y_true):
                r["external"] = external_metrics(y_true, labels)

    # 6. composite (whole-set post-pass) then final write
    results = compute_composite(results)
    results_file.write_text(json.dumps(results, indent=2))
    return {"results_file": results_file, "n_records": len(results)}
