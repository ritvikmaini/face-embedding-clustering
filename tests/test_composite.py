from facecluster.evaluate.composite import compute_composite, DEFAULT_WEIGHTS


def test_weights_sum_to_one():
    assert abs(sum(DEFAULT_WEIGHTS.values()) - 1.0) < 1e-9


def test_formula_two_rows():
    recs = [
        {"silhouette_coefficient": 0.0, "dbcv_score": 0.0, "noise_fraction": 1.0,
         "davies_bouldin_index": 2.0, "hopkins_statistic": 0.0},
        {"silhouette_coefficient": 1.0, "dbcv_score": 1.0, "noise_fraction": 0.0,
         "davies_bouldin_index": 0.0, "hopkins_statistic": 1.0},
    ]
    out = compute_composite(recs)
    # row 0 worst on every term -> 0; row 1 best on every term -> 1.0
    assert abs(out[0]["composite_score"] - 0.0) < 1e-9
    assert abs(out[1]["composite_score"] - 1.0) < 1e-9


def test_inversions_low_noise_low_dbi_score_high():
    # A row with low noise + low DBI but mediocre others should still get positive credit
    # from the inverted terms.
    recs = [
        {"silhouette_coefficient": 0.5, "dbcv_score": 0.5, "noise_fraction": 0.0,
         "davies_bouldin_index": 0.0, "hopkins_statistic": 0.5},
        {"silhouette_coefficient": 0.5, "dbcv_score": 0.5, "noise_fraction": 1.0,
         "davies_bouldin_index": 2.0, "hopkins_statistic": 0.5},
    ]
    out = compute_composite(recs)
    assert out[0]["composite_score"] > out[1]["composite_score"]


def test_missing_dbcv_treated_as_worst():
    # Faithful-to-thesis: a missing dbcv on a valid record gets 0 credit (== worst), not excluded.
    recs = [
        {"silhouette_coefficient": 0.5, "dbcv_score": None, "noise_fraction": 0.5,
         "davies_bouldin_index": 1.0, "hopkins_statistic": 0.5},   # dbcv MISSING
        {"silhouette_coefficient": 0.5, "dbcv_score": 0.0, "noise_fraction": 0.5,
         "davies_bouldin_index": 1.0, "hopkins_statistic": 0.5},   # dbcv worst (min finite)
        {"silhouette_coefficient": 0.5, "dbcv_score": 1.0, "noise_fraction": 0.5,
         "davies_bouldin_index": 1.0, "hopkins_statistic": 0.5},   # dbcv best (max finite)
    ]
    out = compute_composite(recs)
    assert abs(out[0]["composite_score"] - out[1]["composite_score"]) < 1e-9  # missing ties worst
    assert out[2]["composite_score"] > out[0]["composite_score"]              # best beats missing
