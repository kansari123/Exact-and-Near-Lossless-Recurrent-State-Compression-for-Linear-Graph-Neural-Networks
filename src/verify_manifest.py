#!/usr/bin/env python3
"""Cross-platform SHA-256 manifest verifier for the release package."""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path, PurePosixPath

LINE_RE = re.compile(r"^([0-9a-fA-F]{64})  (.+)$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="directory against which manifest paths are resolved",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    manifest = args.manifest
    if not manifest.is_absolute():
        manifest = (Path.cwd() / manifest).resolve()

    failures: list[str] = []
    seen: set[str] = set()
    checked = 0
    for line_number, raw in enumerate(
        manifest.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw.strip():
            continue
        match = LINE_RE.match(raw)
        if not match:
            failures.append(f"line {line_number}: malformed manifest entry")
            continue
        expected, relative = match.groups()
        posix = PurePosixPath(relative)
        if posix.is_absolute() or ".." in posix.parts:
            failures.append(f"line {line_number}: unsafe path {relative!r}")
            continue
        normalized = posix.as_posix()
        if normalized in seen:
            failures.append(f"line {line_number}: duplicate path {relative!r}")
            continue
        seen.add(normalized)
        target = root.joinpath(*posix.parts)
        try:
            target.resolve().relative_to(root)
        except ValueError:
            failures.append(f"line {line_number}: path escapes root: {relative!r}")
            continue
        if not target.is_file():
            failures.append(f"missing: {relative}")
            continue
        observed = sha256_file(target)
        if observed.lower() != expected.lower():
            failures.append(
                f"checksum mismatch: {relative}\n"
                f"  expected {expected.lower()}\n"
                f"  observed {observed.lower()}"
            )
        checked += 1

    if failures:
        print("Manifest verification FAILED:")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print(f"Manifest verification passed for {checked} files: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
