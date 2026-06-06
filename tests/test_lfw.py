import os
import importlib.util
import numpy as np
import pytest

HAS_LFW = importlib.util.find_spec("insightface") is not None
RUN = os.environ.get("RUN_LFW") == "1"

def test_module_imports_lazily():
    # The module must import even without the [lfw] extra (lazy heavy imports).
    from facecluster.data import lfw_extract
    assert hasattr(lfw_extract, "extract_lfw")

@pytest.mark.skipif(HAS_LFW, reason="only meaningful when the [lfw] extra is NOT installed")
def test_clear_error_without_extra():
    from facecluster.data.lfw_extract import extract_lfw
    with pytest.raises(ImportError, match=r"\[lfw\]"):
        extract_lfw("/tmp/does_not_matter")

@pytest.mark.skipif(not (HAS_LFW and RUN), reason="requires the [lfw] extra and RUN_LFW=1 (manual)")
def test_extract_small(tmp_path):
    from facecluster.data.lfw_extract import extract_lfw
    from facecluster.contract import validate_embeddings
    xp, yp = extract_lfw(tmp_path, max_people=5, min_faces_per_person=3, random_state=0)
    X = np.load(xp)
    y = np.load(yp)
    validate_embeddings(X)
    assert X.shape[0] == y.shape[0] and len(np.unique(y)) >= 2
