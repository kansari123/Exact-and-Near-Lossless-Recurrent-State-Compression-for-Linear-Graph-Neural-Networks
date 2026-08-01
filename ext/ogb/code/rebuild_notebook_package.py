#!/usr/bin/env python3
"""Build the neutral, licensed OGB GPU notebook package deterministically."""
from __future__ import annotations

import zipfile
from pathlib import Path

OGB_ROOT = Path(__file__).resolve().parents[1]
RELEASE_ROOT = OGB_ROOT.parents[1]
OUTPUT = OGB_ROOT / "raw_packages" / "gnn_mor_ogb_gpu_notebook_package.zip"
ENTRIES = (
    (OGB_ROOT / "code" / "gnn_mor_ogb_gpu.ipynb", "gnn_mor_ogb_gpu.ipynb"),
    (OGB_ROOT / "code" / "gnn_mor_ogb_gpu_export.py", "gnn_mor_ogb_gpu_export.py"),
    (OGB_ROOT / "code" / "RUN-INSTRUCTIONS.md", "RUN-INSTRUCTIONS.md"),
    (OGB_ROOT / "code" / "requirements.txt", "requirements.txt"),
    (OGB_ROOT / "code" / "requirements_handoff.txt", "requirements_handoff.txt"),
    (RELEASE_ROOT / "LICENSE", "LICENSE"),
    (RELEASE_ROOT / "NOTICE.md", "NOTICE.md"),
)


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w") as archive:
        for path, arcname in ENTRIES:
            if not path.is_file():
                raise FileNotFoundError(path)
            info = zipfile.ZipInfo(arcname, date_time=(2026, 7, 30, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(
                info,
                path.read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    print(f"wrote notebook package {OUTPUT}")


if __name__ == "__main__":
    main()
