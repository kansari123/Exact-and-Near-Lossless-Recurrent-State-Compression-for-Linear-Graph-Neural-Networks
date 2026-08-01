# Regeneration note

All derivatives in this active folder are deterministically regenerated from
`ogbn_products_independent_results.json` by:

```bash
python code/build_paper_update_artifacts.py
```

The canonical JSON records the reported ogbn-products experiment and
is the sole source for the paper's reported OGB exactness, accuracy, truncation,
and certificate claims. Earlier scale records are stored at the release root
and are used only for the teleport-family experiment. Historical uploaded ZIPs
are preserved under `archive/incomplete_raw_packages`; the active run ZIPs are
complete reconstructed packages.
