import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# The employer's proprietary identifier tokens (lowercase). The ONLY file allowed to contain
# these is this file (its own list), which the scan skips. Generic GCP terms like
# "service-account" are intentionally NOT here (a generic credential .gitignore uses them and
# the real credential is caught via its project token + contents anyway).
FORBIDDEN = [
    "tb-bi-prod",
    "tb_pimcore_data",
    "face_embeddings",
    "multimethod_face_embedding",
    "img.tbint.net",
    "pimcore",
    "google_application_credentials",
]

BINARY_SUFFIXES = {".npy", ".npz", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf",
                   ".so", ".pyc", ".woff", ".woff2", ".ttf", ".zip", ".gz", ".pkl"}

def _tracked_files():
    out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True)
    return [REPO / line for line in out.stdout.splitlines() if line]

def test_no_proprietary_tokens_in_tracked_files():
    hits = []
    for path in _tracked_files():
        if path.name == "test_no_secrets.py":
            continue
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue
        for token in FORBIDDEN:
            if token in text:
                hits.append(f"{path.relative_to(REPO)}: {token}")
    assert not hits, "Forbidden proprietary tokens in tracked files:\n" + "\n".join(hits)


def test_no_absolute_home_paths_in_tracked_files():
    # Kept notebook outputs (R-023) must not embed local absolute paths. Scan tracked text files.
    bad = ("/users/", "/home/")
    hits = []
    for path in _tracked_files():
        if path.name == "test_no_secrets.py":
            continue
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue
        for token in bad:
            if token in text:
                hits.append(f"{path.relative_to(REPO)}: {token}")
    assert not hits, "Absolute home paths in tracked files:\n" + "\n".join(hits)
