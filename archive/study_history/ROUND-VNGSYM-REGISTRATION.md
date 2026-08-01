# ROUND-VNGSYM: symmetric-VNG head-to-head repair round

Registered 2026-07-29 06:05 UTC, before any symmetric-serving number is
computed. Purpose: remove the audited operator handicap. The native VNG
serving convention computes three of the four two-hop terms at test
ports; the symmetric adaptation adds the fourth,
A_TS A_ST Z_T approximated as avr (E (A_ST Z_T)), with E the same
degree-weighted aggregator the method uses for virtual features and avr
the same test-to-virtual adjacency. Everything else is unchanged: same
trained W, same splits, same cached k-means labels, same seed 434343,
same sweep M and metrics as REGISTRATION-H2H.md, arena A only, graphs
Cora, LastFM Asia, Pubmed.

Disclosures fixed in advance: this is NOT native VNG; the added term and
the choice of E-aggregation for the incoming test signal are this
round's design decisions; native VNG serving never forms that
aggregation. Original clause verdicts (C-A1, C-A2, C-A3) stay frozen;
this round's table is additive and labeled.

Gate G0 (hard): recomputing the NATIVE cells from the cached final
labels must reproduce the archived acc, agreement, and relF at every
(graph, m) to 1e-9. On any mismatch: stop, report, no symmetric numbers.

Advance predictions:
- P1: symmetric agreement >= native agreement in at least 15 of 21
  cells.
- P2: LastFM m_match(symmetric) <= 102 under the C-A2 criterion
  (test accuracy >= full - 1.0 pp).
- P3 (adaptation-failure line): if the median agreement delta across
  the 21 cells is negative, the adaptation is reported as harmful at
  equal prominence.

Outputs: results/h2h_vngsym.json, ROUND-VNGSYM-REPORT.md, paper edits as
a labeled v0.9 round.
