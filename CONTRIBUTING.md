# Contributing

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # core + dev tools (pytest, ruff, nbclient)
pytest                          # full suite
ruff check src tests scripts    # lint
```

The optional real-data showcase needs the `[lfw]` extra (`pip install -e ".[lfw]"`); it pulls in InsightFace and onnxruntime and is never required for CI or the core test suite.

## Workflow

- **Test-driven.** Write the failing test first, watch it fail, then implement the minimum to pass. Every module here landed that way; new code should too.
- **Proportional review.** A change is safe to verify directly when it is small, localized, and fully covered by a test that would fail without it. Reach for a deeper, independent review when the change is broad or cross-cutting, when its correctness can't be captured by a single happy-path test (statistical code, for example), or when you're unsure the test covers the neighbouring failure modes.
- **Determinism.** Anything stochastic takes a `random_state` and must be reproducible. Don't introduce unseeded randomness.
- **Keep CI fast and green.** CI installs the core + dev tools only (never the heavy showcase extra), runs lint, the test suite, and executes the first notebook. The grid is small on purpose.

## Boundary rules (read before committing)

This is a clean public re-implementation. It must contain **no** private data, **no** credentials, and **no** proprietary identifiers (internal project/dataset/table names, internal hostnames, credential env-var names or filename patterns).

- **Never commit data.** Embeddings, downloaded datasets, and pipeline outputs live under the gitignored `data/` directory. Notebook scratch goes there too.
- **Notebooks keep curated outputs**, but those outputs must use only relative paths — never an absolute home-directory path, and never a proprietary identifier.
- **The secret guard enforces this.** `tests/test_no_secrets.py` scans every *tracked* file (via `git ls-files`, skipping binaries) for the proprietary identifier tokens and for absolute home-directory path prefixes. The literal tokens it looks for live only inside that test; describing them verbatim anywhere else — even in documentation — would trip the guard, so describe the boundary generically. The guard runs in CI on every push.

If you find yourself wanting to name a forbidden identifier to explain something, paraphrase it instead.

## The knowledge ledger

`LEDGER.md` is the project's decision and gotcha log. Three entry kinds, never renumbered:

- **R-NNN** — a locked requirement or decision.
- **L-NNN** — a lesson or technical gotcha (often a fixed bug worth remembering).
- **B-NNN** — a boundary / never-carry rule for proprietary safety.

When a change embodies a non-obvious decision, fixes a subtle bug, or touches the boundary, append an entry at the next sequential id in the same commit as the change. New ids continue from the highest existing number; don't reuse or renumber.

## Pull requests

Keep commits focused and the suite green. A PR should explain what changed and why, link any ledger entries it adds, and confirm `ruff` and `pytest` pass.
