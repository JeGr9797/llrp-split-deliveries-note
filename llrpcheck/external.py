"""The repository of the ITOR paper (instances, released ILS code and results).

It is not redistributed here: it is cloned at a fixed commit so that every
script reads exactly the files that were evaluated in the note.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

ORIG_URL = "https://github.com/JeGr9797/The-Latency-Location-Routing-Problem-with-Split-Deliveries.git"
ORIG_COMMIT = "4ba6944253b7d645201c7ee1b7357aa7e954a2c3"
DEFAULT_PATH = Path("external") / "The-Latency-Location-Routing-Problem-with-Split-Deliveries"


def _head(path: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def ensure_original_repo(path: Path, clone: bool, log=print) -> Path:
    """Return the path of the original repository, cloning it at ORIG_COMMIT if asked."""
    path = Path(path)
    if not path.exists():
        if not clone:
            raise SystemExit(f"{path} not found. Run with --clone, or clone {ORIG_URL} there "
                             f"and check out {ORIG_COMMIT[:7]}.")
        path.parent.mkdir(parents=True, exist_ok=True)
        log(f"cloning {ORIG_URL} into {path}")
        subprocess.run(["git", "clone", "--quiet", ORIG_URL, str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--quiet", ORIG_COMMIT], check=True)
    head = _head(path)
    if head is None:
        log(f"warning: {path} is not a git checkout; cannot confirm it is commit {ORIG_COMMIT[:7]}")
    elif head != ORIG_COMMIT:
        log(f"warning: {path} is at {head[:7]}, but the note evaluated commit {ORIG_COMMIT[:7]}; "
            f"run 'git -C {path} checkout {ORIG_COMMIT}' to reproduce the note exactly")
    return path.resolve()
