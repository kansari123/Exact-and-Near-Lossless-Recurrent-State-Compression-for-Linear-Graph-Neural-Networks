# Results provenance

## Main OGB evidence

The paper's reported OGB exactness, accuracy, truncation, and certificate values are
derived from the canonical records:

```text
source_records/ogbn-arxiv/ogbn_arxiv_independent_source.json
source_records/ogbn-products/ogbn_products_independent_source.json
```

`code/normalize_ogb_records.py` creates the publication-facing canonical files:

```text
results/runs/ogbn-arxiv/ogbn_arxiv_independent_results.json
results/runs/ogbn-products/ogbn_products_independent_results.json
```

The normalization does not recompute measured values. It renames historical
fields and separates strict stored-value bound flags from the original
roundoff-aware execution flags. Full numerical-rank rows are excluded from
bound validation because both the singular tail and residual are at the
floating-point floor.

## Run ZIPs

The originally uploaded ogbn-arxiv ZIP advertised derivative files that were
absent. Its exact bytes are preserved as:

```text
archive/incomplete_raw_packages/ogbn_arxiv_K2_20260729T171358Z_ORIGINAL_UPLOAD.zip
```

The active ZIPs in `raw_packages/` are complete reconstructed packages created
from the canonical OGB records. Each contains the full JSON,
checkpoint, rank sweep, singular spectrum in CSV and NPY formats, four figures,
provenance, and internal SHA-256 checksums.

## Earlier OGB scale records

Earlier scale records are outside this extension under
`../../results/teleport_sources/`. They are used only for the teleport-family
approximation and operator-count experiment and are not mixed into the reported OGB
exactness or truncation results.
