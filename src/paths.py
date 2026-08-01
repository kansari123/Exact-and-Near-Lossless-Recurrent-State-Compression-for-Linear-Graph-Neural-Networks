"""Repository-local paths used by the command-line tools."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
PAPER_DIR = ROOT / "figs"
LABEL_CACHE_DIR = RESULTS_DIR / "labels"


def ensure_runtime_dirs() -> None:
    """Create writable runtime directories without depending on the CWD."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
