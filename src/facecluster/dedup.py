"""Content-hash deduplication of embeddings — reimplemented BQ-free.

hash = blake2b( round( L2normalize(v), 7 ).tobytes() ).  Collapses float jitter so identical
vectors (and near-identical within rounding) map to one group. Returns the unique array, an
audit dict, and a per-input rowmap with a reject-reason taxonomy. The BigQuery metadata-union
path from the source is intentionally NOT ported (boundary rule B-002): pure-embedding dedup only.
"""
from __future__ import annotations
import hashlib
from collections import Counter
import numpy as np
from .contract import l2_normalize, validate_embeddings

class RejectReason:
    OK = ""
    NOT_1D = "not_1d"
    NAN_OR_INF = "nan_or_inf"
    ZERO_OR_INVALID_NORM = "zero_or_invalid_norm"
    UNPARSEABLE = "unparseable"

def hash_embedding(v: np.ndarray, decimals: int = 7) -> str:
    v = l2_normalize(np.asarray(v, dtype=np.float64).reshape(1, -1))[0]
    # +0.0 canonicalizes negative zero (-0.0 -> 0.0) so sign-of-zero never splits duplicates
    q = np.round(v, decimals=decimals) + 0.0
    return hashlib.blake2b(q.tobytes(), digest_size=16).hexdigest()

def _validate_one(x) -> tuple[str, np.ndarray | None, str | None]:
    try:
        v = np.asarray(x, dtype=np.float64)
    except (ValueError, TypeError):
        return ("rejected", None, RejectReason.UNPARSEABLE)
    if v.ndim != 1:
        return ("rejected", None, RejectReason.NOT_1D)
    if not np.isfinite(v).all():
        return ("rejected", None, RejectReason.NAN_OR_INF)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n == 0.0:
        return ("rejected", None, RejectReason.ZERO_OR_INVALID_NORM)
    return ("ok", v, None)

def dedupe(rows) -> tuple[np.ndarray, dict, list[dict]]:
    """Deduplicate a sequence of embedding vectors by content hash.

    Returns (unique_embeddings, audit, rowmap):
      unique_embeddings : (n_groups, d) float64 unit-norm, group order = first-seen
      audit             : counts dict
      rowmap            : per-input {row, status, reject_reason, group_id|None, hash|None}
    """
    rowmap: list[dict] = []
    seen: dict[str, int] = {}
    reps: list[np.ndarray] = []
    n_groups = 0
    ok = 0
    for i, x in enumerate(rows):
        status, v, reason = _validate_one(x)
        if status != "ok":
            rowmap.append({"row": i, "status": "rejected", "reject_reason": reason,
                           "group_id": None, "hash": None})
            continue
        ok += 1
        h = hash_embedding(v)
        if h not in seen:
            seen[h] = n_groups
            reps.append(l2_normalize(v.reshape(1, -1))[0])
            n_groups += 1
        rowmap.append({"row": i, "status": "ok", "reject_reason": RejectReason.OK,
                       "group_id": seen[h], "hash": h})

    unique = np.vstack(reps) if reps else np.empty((0, 0), dtype=np.float64)
    group_sizes = Counter(r["group_id"] for r in rowmap if r["status"] == "ok")
    hist = Counter(min(max(s, 1), 10) for s in group_sizes.values())
    audit = {
        "total_rows": len(rowmap),
        "ok_rows": ok,
        "rejected_rows": len(rowmap) - ok,
        "n_groups": n_groups,
        "duplicates_collapsed": ok - n_groups,
        "group_size_histogram_head": {int(k): int(v) for k, v in sorted(hist.items())},
    }
    if unique.size:
        validate_embeddings(unique)  # integrity guarantee
    return unique, audit, rowmap
