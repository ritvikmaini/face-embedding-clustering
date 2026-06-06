"""Single source of seeded randomness. Every stochastic step derives from one random_state."""
from __future__ import annotations
import hashlib

import numpy as np

def make_rng(random_state: int) -> np.random.Generator:
    return np.random.default_rng(random_state)

def derive_seed(random_state: int, *tags: int | str) -> int:
    """Deterministically derive a child seed from the master seed and string/int tags.
    Used so independent steps (per-file, per-param) are reproducible yet decorrelated."""
    h = np.random.SeedSequence([int(random_state), *(_tag_to_int(t) for t in tags)])
    return int(h.generate_state(1, dtype=np.uint32)[0])

def _tag_to_int(tag) -> int:
    if isinstance(tag, (int, np.integer)):
        return int(tag)
    return int.from_bytes(hashlib.blake2b(str(tag).encode("utf-8"), digest_size=8).digest(), "little")
