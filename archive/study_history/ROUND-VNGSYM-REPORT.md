# ROUND-VNGSYM-REPORT

Registered in ROUND-VNGSYM-REGISTRATION.md before any number below.
Gate G0: PASSED, all 21 native cells recomputed from the cached final
labels reproduce the archived acc, agreement, and relF to 1e-9 (two
harness bugs on my side were caught by the gate and fixed before any
symmetric number existed: local-index labels against the global label
vector, and the full-model reference computed in the wrong operation
order; both are recorded here).

## Result table (test agreement %, native vs symmetric; accuracy %)

| graph | m | agree nat | agree sym | delta pp | acc nat | acc sym |
|---|---:|---:|---:|---:|---:|---:|
| cora | 9 | 78.30 | 77.10 | -1.20 | 70.50 | 69.30 |
| cora | 15 | 75.70 | 74.40 | -1.30 | 66.00 | 65.10 |
| cora | 18 | 76.60 | 75.10 | -1.50 | 67.20 | 65.90 |
| cora | 28 | 82.00 | 81.00 | -1.00 | 72.60 | 72.00 |
| cora | 36 | 82.80 | 81.50 | -1.30 | 74.10 | 74.00 |
| cora | 55 | 82.80 | 81.80 | -1.00 | 75.00 | 74.10 |
| cora | 136 | 85.20 | 85.00 | -0.20 | 76.80 | 77.00 |
| lastfm | 26 | 95.77 | 95.73 | -0.04 | 72.99 | 72.98 |
| lastfm | 41 | 95.55 | 95.48 | -0.07 | 72.71 | 72.71 |
| lastfm | 51 | 95.79 | 95.73 | -0.06 | 73.01 | 73.01 |
| lastfm | 77 | 96.07 | 96.03 | -0.04 | 73.08 | 73.05 |
| lastfm | 102 | 96.25 | 96.23 | -0.01 | 73.37 | 73.45 |
| lastfm | 153 | 96.29 | 96.37 | +0.07 | 73.30 | 73.40 |
| lastfm | 382 | 97.24 | 97.52 | +0.28 | 73.63 | 73.73 |
| pubmed | 3 | 77.20 | 77.00 | -0.20 | 68.00 | 67.90 |
| pubmed | 5 | 78.80 | 78.80 | +0.00 | 69.50 | 69.30 |
| pubmed | 6 | 81.60 | 81.60 | +0.00 | 71.60 | 71.80 |
| pubmed | 12 | 83.40 | 83.50 | +0.10 | 73.50 | 73.60 |
| pubmed | 198 | 89.10 | 88.90 | -0.20 | 74.50 | 74.90 |
| pubmed | 395 | 90.70 | 90.70 | +0.00 | 75.70 | 75.70 |
| pubmed | 986 | 91.70 | 91.80 | +0.10 | 76.80 | 76.50 |

## Verdicts against the registration

- P1 (symmetric >= native agreement in >= 15 of 21 cells): FAIL.
  7 of 21 cells.
- P2 (LastFM m_match(sym) <= 102): PASS. m_match is 102 under both
  conventions; Cora and Pubmed match under neither within the sweep.
- P3 (adaptation-failure line): TRIGGERED. Median agreement delta
  -0.059 pp across the 21 cells, i.e. the adaptation is marginally
  harmful on net.

## Reading

The audited structural handicap is real as a matter of operator algebra
and turns out to be immaterial at these scales and splits: the missing
test-to-stored-to-test term is small, and its cluster-quotient
approximation injects slightly more error than the signal it restores at
coarse m (it starts to help only at the finest sizes, LastFM m=382,
+0.28 pp, the best cell). The original clause verdicts stand unchanged,
now under both serving conventions: the LastFM C-A1 failure (agreement
above the predicted 95 ceiling at r0) also persists symmetrically
(95.73 at m=51). Files: results/h2h_vngsym.json, src/h2h_vngsym.py.
