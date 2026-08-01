"""Generate supplementary CPU sweep figures from archived results."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import PAPER_DIR, RESULTS_DIR

records = {
    name: json.loads((RESULTS_DIR / f"{name}_r1.json").read_text(encoding="utf-8"))
    for name in ("cora", "lastfm")
}

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for axis, (name, record) in zip(axes, records.items()):
    sweep = record["h2"]["sweep"]
    axis.plot(
        [entry["r"] for entry in sweep],
        [100 * entry["test_acc"] for entry in sweep],
        "o-",
        label="train then reduce",
    )
    sweep_b = record["h2b"]["sweep"]
    axis.plot(
        [entry["r"] for entry in sweep_b],
        [100 * entry["test_acc"] for entry in sweep_b],
        "s-",
        label="reduce then train (PCA-32)",
    )
    axis.axhline(100 * record["sgc"]["test"], linestyle="--", linewidth=1, label="full SGC")
    axis.axhline(100 * record["sgc_p32"]["test"], linestyle=":", linewidth=1, label="SGC-P32")
    axis.set_title(f"{name}: n={record['n']}, selected numerical rank={record['h1']['rank']}")
    axis.set_xlabel("reduced dimension r")
    axis.set_ylabel("test accuracy (%)")
    axis.legend(fontsize=7)
fig.tight_layout()
PAPER_DIR.mkdir(parents=True, exist_ok=True)
out = PAPER_DIR / "fig_cpu_sweeps.png"
fig.savefig(out, dpi=170)
print(f"wrote {out}")
