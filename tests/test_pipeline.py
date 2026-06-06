import json
from facecluster.pipeline import run_pipeline

def test_end_to_end_synthetic(tmp_data_dir):
    out = run_pipeline(random_state=0, n_identities=6, per_identity=12, dim=24,
                       spread=0.04, data_root=tmp_data_dir)
    results = json.loads(out["results_file"].read_text())
    assert len(results) >= 1
    assert any(r.get("composite_score") is not None for r in results)
    assert any("external" in r for r in results)          # ground truth attached
    assert any(r.get("params") for r in results)          # R-026 end-to-end: label params present

def test_idempotent_rerun(tmp_data_dir):
    a = run_pipeline(random_state=0, n_identities=6, per_identity=12, dim=24,
                     spread=0.04, data_root=tmp_data_dir)
    b = run_pipeline(random_state=0, n_identities=6, per_identity=12, dim=24,
                     spread=0.04, data_root=tmp_data_dir)
    assert a["results_file"] == b["results_file"]
