"""Array + JSON sidecar IO. Downstream code reads metadata from sidecars, never filenames."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

def write_array_with_sidecar(npy_path, arr: np.ndarray, meta: dict) -> Path:
    npy_path = Path(npy_path)
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy_path, arr)
    npy_path.with_suffix(".json").write_text(json.dumps(meta, indent=2, sort_keys=True))
    return npy_path

def read_sidecar(npy_path) -> dict:
    return json.loads(Path(npy_path).with_suffix(".json").read_text())

def discover_arrays(directory):
    """Yield (npy_path, meta) for every .npy that has a sidecar in `directory`."""
    directory = Path(directory)
    for npy in sorted(directory.glob("*.npy")):
        side = npy.with_suffix(".json")
        if side.exists():
            yield npy, json.loads(side.read_text())

def stem_for(detector: str, method: str, params: dict) -> str:
    """Human-readable, collision-free stem. Parsing is via sidecar, not this string."""
    parts = [detector, method]
    for k in sorted(params):
        v = params[k]
        if v is None:
            continue
        parts.append(f"{k}{v}")
    return "_".join(parts)
