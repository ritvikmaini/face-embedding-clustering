"""Project paths, resolved relative to the package — no hardcoded usernames, no credentials."""
from __future__ import annotations
import os
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PKG_ROOT.parents[1]  # src/facecluster -> src -> repo root

def data_root() -> Path:
    """Return the data dir path; override with FACECLUSTER_DATA env var. Not created — call ensure()."""
    root = Path(os.environ.get("FACECLUSTER_DATA", REPO_ROOT / "data"))
    return root

def embeddings_dir() -> Path:
    return data_root() / "embeddings"

def reduced_dir() -> Path:
    return data_root() / "reduced"

def clusters_dir() -> Path:
    return data_root() / "clusters"

def results_dir() -> Path:
    return data_root() / "results"

def ensure(*dirs: Path) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
