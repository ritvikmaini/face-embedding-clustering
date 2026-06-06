import numpy as np
from facecluster.dedup import hash_embedding, dedupe, RejectReason
from facecluster.contract import validate_embeddings

def _u(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)

def test_exact_duplicates_collapse():
    a = _u([1.0, 2.0, 3.0])
    rows = [a, a.copy(), _u([3.0, 1.0, 2.0])]
    unique, audit, rowmap = dedupe(rows)
    assert audit["n_groups"] == 2
    assert audit["duplicates_collapsed"] == 1
    validate_embeddings(unique)

def test_jitter_within_rounding_collapses():
    a = _u([1.0, 2.0, 3.0])
    b = a + 1e-9  # below the 7-decimal rounding floor after normalize
    unique, audit, _ = dedupe([a, b])
    assert audit["n_groups"] == 1

def test_distinct_survive():
    rows = [_u([1, 0, 0]), _u([0, 1, 0]), _u([0, 0, 1])]
    unique, audit, _ = dedupe(rows)
    assert audit["n_groups"] == 3

def test_reject_taxonomy():
    rows = [
        _u([1.0, 1.0, 1.0]),          # ok
        np.array([[1.0, 2.0]]),        # not_1d
        np.array([np.nan, 1.0, 1.0]),  # nan_or_inf
        np.array([0.0, 0.0, 0.0]),     # zero_or_invalid_norm
        "garbage",                     # unparseable
    ]
    unique, audit, rowmap = dedupe(rows)
    reasons = [r["reject_reason"] for r in rowmap]
    assert RejectReason.NOT_1D in reasons
    assert RejectReason.NAN_OR_INF in reasons
    assert RejectReason.ZERO_OR_INVALID_NORM in reasons
    assert RejectReason.UNPARSEABLE in reasons
    assert audit["rejected_rows"] == 4 and audit["ok_rows"] == 1

def test_hash_stable_under_jitter():
    a = _u([0.1, 0.2, 0.3])
    assert hash_embedding(a) == hash_embedding(a + 1e-9)

def test_sign_of_zero_hashes_equal():
    # -0.0 and 0.0 components must hash identically (regression: real dups must not split).
    assert hash_embedding(_u([1.0, 0.0, 0.0])) == hash_embedding(_u([1.0, -0.0, 0.0]))

def test_opposite_sign_near_zero_jitter_collapses():
    base = _u([1.0, 0.0, 0.0])
    a = base.copy()
    a[1] = 3e-9
    b = base.copy()
    b[1] = -3e-9
    _, audit, _ = dedupe([a, b])
    assert audit["n_groups"] == 1

def test_empty_and_all_rejected_inputs():
    u, audit, rm = dedupe([])
    assert audit["n_groups"] == 0 and audit["ok_rows"] == 0 and rm == []
    _, audit2, _ = dedupe(["x", None, np.array([[1.0, 2.0]])])
    assert audit2["n_groups"] == 0 and audit2["rejected_rows"] == 3

def test_rowmap_group_ids_and_first_occurrence():
    x = _u([1.0, 2.0, 3.0])
    y = _u([3.0, 1.0, 2.0])
    u, _, rm = dedupe([x, y, x.copy()])
    assert [r["group_id"] for r in rm] == [0, 1, 0]
    assert np.allclose(u[0], x)
