"""Load config.yaml into a plain dict with a packaged default and optional override path."""
from __future__ import annotations
from pathlib import Path
import yaml
from .paths import PKG_ROOT

DEFAULT_CONFIG = PKG_ROOT / "config.yaml"

def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else DEFAULT_CONFIG
    return yaml.safe_load(p.read_text())
