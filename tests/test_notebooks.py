from pathlib import Path
import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

def test_synthetic_notebook_runs():
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "01_synthetic_walkthrough.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    client = nbclient.NotebookClient(
        nb, timeout=600, resources={"metadata": {"path": str(nb_path.parent)}})
    client.execute()
