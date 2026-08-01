"""Download the public Cora, Pubmed, and LastFM files used by CPU runs.

No experiment silently downloads data. Run this script once, inspect its
summary, and then execute an experiment command. Existing files are retained
unless ``--force`` is supplied.
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from paths import DATA_DIR

PLANETOID_BASE = "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data"
PLANETOID_PARTS = ("x", "y", "tx", "ty", "allx", "ally", "graph", "test.index")
LASTFM_URL = "https://snap.stanford.edu/data/lastfm_asia.zip"
LASTFM_FILES = (
    "lastfm_asia_edges.csv",
    "lastfm_asia_features.json",
    "lastfm_asia_target.csv",
)


def _download(url: str, destination: Path, force: bool) -> None:
    if destination.exists() and not force:
        print(f"exists  {destination.name}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        print(f"fetch   {url}")
        request = urllib.request.Request(url, headers={"User-Agent": "gnn-mor-release/0.19"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as out:
            shutil.copyfileobj(response, out)
        if temporary.stat().st_size == 0:
            raise RuntimeError(f"downloaded an empty file from {url}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def download_planetoid(name: str, data_dir: Path, force: bool) -> None:
    for part in PLANETOID_PARTS:
        filename = f"ind.{name}.{part}"
        _download(f"{PLANETOID_BASE}/{filename}", data_dir / filename, force)


def download_lastfm(data_dir: Path, force: bool) -> None:
    if all((data_dir / filename).exists() for filename in LASTFM_FILES) and not force:
        for filename in LASTFM_FILES:
            print(f"exists  {filename}")
        return
    with tempfile.TemporaryDirectory() as temporary_dir:
        archive = Path(temporary_dir) / "lastfm_asia.zip"
        _download(LASTFM_URL, archive, force=True)
        with zipfile.ZipFile(archive) as zip_file:
            names = set(zip_file.namelist())
            for filename in LASTFM_FILES:
                candidates = [name for name in names if Path(name).name == filename]
                if len(candidates) != 1:
                    raise RuntimeError(f"archive does not contain exactly one {filename}")
                target = data_dir / filename
                if target.exists() and not force:
                    continue
                with zip_file.open(candidates[0]) as source, target.open("wb") as out:
                    shutil.copyfileobj(source, out)
                if target.stat().st_size == 0:
                    raise RuntimeError(f"extracted an empty {filename}")
                print(f"wrote   {filename}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datasets",
        nargs="*",
        choices=("cora", "pubmed", "lastfm"),
        default=("cora", "pubmed", "lastfm"),
        help="datasets to fetch (default: all three)",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--force", action="store_true", help="replace existing files")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        if dataset in {"cora", "pubmed"}:
            download_planetoid(dataset, args.data_dir, args.force)
        else:
            download_lastfm(args.data_dir, args.force)
    print(f"data directory: {args.data_dir.resolve()}")


if __name__ == "__main__":
    main()
