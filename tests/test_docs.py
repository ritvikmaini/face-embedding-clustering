from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_docs_present():
    for rel in [
        "README.md", "LICENSE", "LEDGER.md", "CONTRIBUTING.md",
        "docs/methodology.md", "docs/architecture.png",
        "docs/synthetic_projection.png", "docs/hopkins_null.png",
        "docs/composite_boxplot.png", "docs/lfw_projection.png",
    ]:
        assert (ROOT / rel).exists(), f"missing {rel}"


def test_readme_references_hero_and_architecture():
    readme = (ROOT / "README.md").read_text()
    assert "lfw_projection.png" in readme   # leads with the LFW hero
    assert "architecture.png" in readme
    assert "LFW" in readme


def test_readme_reports_own_grid_not_legacy_count():
    # R-012 / R-021: report this rebuild's own grid counts, never the legacy thesis figure.
    assert "496" not in (ROOT / "README.md").read_text()
