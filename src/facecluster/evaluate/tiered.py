"""Three-tier gated evaluation with incremental, resumable JSON output.

Tier1 (cheap): cluster count, noise fraction, seeded basic Hopkins gate.
Tier2 (medium): silhouette/DBI/CH; silhouette gate.
Tier3 (slow, survivors only): true DBCV + geometry + Dunn.
Only survivors (filtered_at is None) are appended to the output (intentional). Records carry the
label sidecar's params (R-026) so a winning config can be named.

Resumable: ALL evaluated (embedding,labels) keys — survivors and filtered — are persisted to
`<out_file>.seen.json`, so a resume re-evaluates nothing already seen. The results file itself
holds survivors only.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .hopkins import hopkins
from .metrics import base_metrics, sklearn_indices, dbcv_score, geometric_metrics, dunn_index
from ..io import read_sidecar

TIER1 = {"min_clusters": 3, "max_noise_fraction": 0.80, "min_hopkins": 0.60}
TIER2 = {"min_silhouette": 0.10}


def evaluate_one(X, labels, hopkins_value=None, tier1=None, tier2=None,
                 silhouette_sample=10000, random_state=42) -> dict:
    t1 = {**TIER1, **(tier1 or {})}
    t2 = {**TIER2, **(tier2 or {})}
    rec = {"filtered_at": None}
    rec.update(base_metrics(X, labels))
    if rec["number_of_clusters"] < t1["min_clusters"]:
        rec["filtered_at"] = "tier1"
        return rec
    if rec["noise_fraction"] > t1["max_noise_fraction"]:
        rec["filtered_at"] = "tier1"
        return rec
    h = hopkins(X, random_state=random_state) if hopkins_value is None else hopkins_value
    rec["hopkins_statistic"] = float(h) if h is not None else None
    if rec["hopkins_statistic"] is not None and rec["hopkins_statistic"] < t1["min_hopkins"]:
        rec["filtered_at"] = "tier1"
        return rec
    rec.update(sklearn_indices(X, labels, silhouette_sample, random_state))
    sil = rec.get("silhouette_coefficient")
    if sil is not None and sil < t2["min_silhouette"]:
        rec["filtered_at"] = "tier2"
        return rec
    rec.update(dbcv_score(X, labels))
    rec.update(geometric_metrics(X, labels))
    rec.update(dunn_index(X, labels))
    return rec


def _key(emb_path, lbl_path):
    return f"{emb_path}::{lbl_path}"


def _label_params(lbl_path: Path):
    side = lbl_path.with_suffix(".json")
    if side.exists():
        meta = read_sidecar(lbl_path)
        return meta.get("algorithm"), meta.get("params", {})
    return None, {}


def evaluate_directory(reduced_dir, clusters_dir, out_file, cfg=None, random_state=42) -> list[dict]:
    reduced_dir, clusters_dir, out_file = Path(reduced_dir), Path(clusters_dir), Path(out_file)
    seen_file = out_file.parent / (out_file.name + ".seen.json")
    cfg = cfg or {}
    sample = cfg.get("evaluate", {}).get("silhouette_sample", 10000)
    t1 = cfg.get("evaluate", {}).get("tier1")
    t2 = cfg.get("evaluate", {}).get("tier2")
    results: list[dict] = []
    seen: set[str] = set()
    if out_file.exists():
        results = json.loads(out_file.read_text())
        seen |= {_key(r["embedding_file"], r["labels_file"]) for r in results if "labels_file" in r}
    if seen_file.exists():
        # persisted keys for ALL prior evaluations (survivors AND filtered) -> true resume
        seen |= set(json.loads(seen_file.read_text()))
    for algo_dir in sorted(p for p in clusters_dir.iterdir() if p.is_dir()):
        for emb_dir in sorted(p for p in algo_dir.iterdir() if p.is_dir()):
            emb_path = reduced_dir / f"{emb_dir.name}.npy"
            if not emb_path.exists():
                continue
            X = np.load(emb_path)
            emb_meta = read_sidecar(emb_path) if emb_path.with_suffix(".json").exists() else {}
            for lbl in sorted(emb_dir.glob("*.npy")):
                key = _key(str(emb_path), str(lbl))
                if key in seen:
                    continue
                labels = np.load(lbl)
                rec = evaluate_one(X, labels, tier1=t1, tier2=t2,
                                   silhouette_sample=sample, random_state=random_state)
                algo, params = _label_params(lbl)
                rec.update({"algorithm": algo or algo_dir.name, "params": params,
                            "embedding_meta": emb_meta,
                            "embedding_file": str(emb_path), "labels_file": str(lbl)})
                if rec["filtered_at"] is None:
                    results.append(rec)
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_text(json.dumps(results, indent=2))
                seen.add(key)
                seen_file.parent.mkdir(parents=True, exist_ok=True)
                seen_file.write_text(json.dumps(sorted(seen)))
    return results
