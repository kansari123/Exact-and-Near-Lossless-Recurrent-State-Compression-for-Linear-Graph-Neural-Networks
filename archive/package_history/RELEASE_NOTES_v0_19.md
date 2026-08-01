# Release notes: v0.19 audited repair

## Manuscript

- Promoted v0.19 to the sole canonical manuscript.
- Rewrote the abstract, introduction, interpretation, limitations, and
  conclusion around repeated operator/filter queries rather than one frozen
  logit lookup.
- Scoped minimality to complete finite-horizon moment reproduction within the
  channel-shared recurrence class.
- Restricted exact polynomial-filter claims to degree at most `K`.
- Distinguished algebraic rank from the numerical `1e-10` rank rule.
- Added the `O(n r C)` cost of all-node decoding and clarified that `n/r` is a
  state-dimension ratio, not an operator/storage compression ratio.
- Disclosed that both official OGB L-BFGS runs reached their 300-iteration caps.
- Replaced the former ladder headline with corrected 2.7x-3.9x sparse-operator
  accounting and removed any scale-free or wall-clock implication.
- Removed every invalid ConvMatch-lite v1 table cell and conclusion.
- Corrected the 0.34 percentage-point arxiv value, LastFM rounding language,
  softmax-head assumptions, grammar, and bibliography metadata.

## Code

- Removed machine-specific `/home/claude/...` paths.
- Added root-relative path handling and explicit `--data-dir`, `--results-dir`,
  and cache arguments.
- Added an explicit public-data downloader; experiments never download data
  silently.
- Exposed optimizer status and iteration counts.
- Fixed CG accounting so a zero initial guess does not incur `M @ 0`.
- Added complete reduced-setup accounting: basis expansion plus `A @ V`.
- Made legacy and v0.19 accounting records interoperable without double
  subtraction.
- Fixed ConvMatch-lite's stale lazy-priority-queue acceptance and replaced the
  random disconnected fallback with deterministic nearest-signal merging.
- Fixed the gate reporter's short-circuit behavior so all datasets are printed
  even when an earlier clause fails.

## Tests and derived artifacts

- Added deterministic tests for exact reconstruction, CG counting, numerical
  rank handling, the ConvMatch four-node counterexample, disconnected fallback,
  sanitized release summaries, and legacy/current accounting compatibility.
- Regenerated `results/h2h_release_v0_19.json` without invalid v1 cells.
- Regenerated `results/ladder_accounting_v0_19.json` and `.csv`.
- Regenerated current scale, head-to-head, and CPU-sweep figures.
- Rebuilt the LaTeX paper with no unresolved references, overfull boxes, or
  LaTeX warnings after the final pass.

## Packaging

- Separated superseded papers, study reports, registrations, notebooks, and the
  original audit under `archive/`.
- Repaired nested official-OGB documentation and manifests.
- Added root and nested checksum verifiers.
- Removed build caches and LaTeX intermediates from the deliverable.

## Deliberately unchanged evidence

No benchmark number was fabricated or silently substituted. Corrected
ConvMatch-lite v2 was not rerun on the real graphs, so it has no paper result.
The uploaded official OGB runs remain single executions whose optimizer caps
and unaudited GPU determinism are explicitly reported.
