# Deterministic large-benchmark stress extension

This extension contains one fresh, deterministic synthetic stress test at the
node/class scale of ogbn-arxiv. Its purpose is to exercise the singular-tail
lower bound, Galerkin truncation, and nodewise certificate at large `n` without
claiming a result on the actual OGB dataset.

Current ogbn-arxiv and ogbn-products evidence is preserved separately
under `../ogb/`. Historical preliminary audit files are isolated under
`archive/` and are not canonical.

## Current evidence

- `results/stress_ogbn_arxiv_scale_realistic.json`: canonical stress record.
- `results/fresh_arxiv_scale_certificate_sweep.csv`: regenerated sweep table.
- `figures/fresh_certificate_vs_rank.png`: regenerated certificate figure.
- `BENCHMARK-REPORT.md`: current interpretation and exact reproduction command.
- `src/run_scale_stress.py`: stress generator.
- `src/make_stress_report.py`: deterministic derivative/report generator.
- `results/theory_checks.txt`: recorded companion-theory check output.

## Validate

```bash
python src/make_stress_report.py
./VERIFY_EXTENSION.sh
```
