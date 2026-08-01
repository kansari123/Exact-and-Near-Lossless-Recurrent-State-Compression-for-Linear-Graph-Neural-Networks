# Audit report: `gnn_mor_handoff_full (2).zip`

**Audit date:** 2026-07-29  
**Latest manuscript reviewed:** `paper/gnn_mor_exact_v0_18.tex` / `.pdf`  
**Scope:** archive integrity, canonical-file/version consistency, LaTeX build and visual PDF review, mathematical claims and proofs, result-to-paper consistency, source-code review, deterministic checks, reproducibility, and bibliography.

## Verdict

The central finite-horizon block-Krylov construction appears mathematically sound within its explicitly defined simulator class, and the supplied deterministic theory checks pass. I found no counterexample to the exact moment-reproduction identity, the finite-horizon lower bound, generic tightness, quasi-optimality bound, or certificate theorem.

The package is nevertheless **not release-ready**. There are release-blocking packaging failures, an implementation bug in ConvMatch-lite, several headline claims that are broader than the proved/query model, inconsistent ladder accounting, and omitted optimizer nonconvergence.

## Release blockers

### B1. The canonical unversioned manuscript is stale

- `paper/gnn_mor_exact.pdf` is a **9-page old manuscript**, while the declared current paper, `paper/gnn_mor_exact_v0_18.pdf`, is 14 pages.
- `paper/gnn_mor_exact.tex` and `paper/gnn_mor_abstract_arxiv.txt` are also stale and differ materially from v0.18.
- The stale abstract still says 5.2–5.9x, says theory predicts an n-independent ratio, and says no head-to-head comparison is claimed.
- `HANDOFF.md:222-230` still presents the old unversioned/v0.2 files as the deliverable map.

**Risk:** a user, arXiv uploader, or reviewer opening the natural filename gets the wrong paper.

**Fix:** make the reviewed release the unversioned canonical `.tex`, `.pdf`, and abstract; move older versions under `archive/`; update `HANDOFF.md`; regenerate all hashes.

### B2. Both relevant integrity workflows fail

**Top-level manifest:** `sha256sum -c SHA256SUMS` reports two missing files:

- `figures/fig1_acc_vs_r.png` (`SHA256SUMS:113`)
- `figures/fig2_ladder.png` (`SHA256SUMS:114`)

**Official-OGB verifier:** `ext/official-ogb/VERIFY_HANDOFF.sh` exits nonzero because its 129-entry manifest references **50 absent files**, mainly under `current_manuscript/`, `legacy/`, and two missing raw-package ZIPs. This contradicts `HANDOFF.md:150`, which says the manifest verified 129/129.

**Fix:** decide whether the omitted material belongs in the release. Either restore it or regenerate the nested manifest and verifier against the actual shipped tree.

### B3. The advertised quickstart is not portable or executable as shipped

Hard-coded `/home/claude/gnn-mor/...` paths occur in:

- `src/run_all.py:125,130`
- `src/gates.py:8`
- `src/figures.py:6,25,50`
- `src/run_scale.py:89,94`
- `src/h2h.py:237,375,383`
- `src/h2h_vngsym.py:5,11,48-49,85`
- `src/build_notebook.py:495`

From the unpacked release root:

- `python src/run_all.py` fails looking for `/home/claude/gnn-mor/data/ind.cora.x`.
- `python src/gates.py` fails looking for `/home/claude/gnn-mor/results/cora_run.json`.
- `python src/figures.py` fails looking for `/home/claude/gnn-mor/results/cora_r1.json`.
- `python src/build_notebook.py` writes outside the package to `/home/claude/gnn-mor/gnn_mor_scale_colab.ipynb`.

The data are not shipped, and the release has no data-download script. `HANDOFF.md:276-284` therefore is not a working clean-room quickstart.

**Fix:** use `pathlib.Path(__file__).resolve()` or CLI/config paths, add deterministic download/checksum commands, and add a smoke test that runs from an arbitrary extraction directory.

### B4. ConvMatch-lite has a stale-priority-queue correctness bug

In `src/h2h.py:126-141`, heap entries record versions of the **original endpoints** `a,b`. After merging root `u` into root `v`, only `ver[v]` is incremented. An old entry whose endpoint has become a child can therefore pass `ver[a] == va`, get mapped by `find(a)` to a different current root, and be accepted using its stale pre-merge cost.

A deterministic four-node chain counterexample was constructed:

- first merge: `1 -> 2` at cost `0.481574`;
- an old `(0,1)` entry then maps to current roots `(0,2)`;
- stored cost: `1.632055`; correct current cost: `2.527540`;
- the shipped code accepts the stale value and returns partition `{0,1,2}|{3}`;
- a corrected stale check returns `{0}|{1,2,3}`.

The minimal correction is to reject entries whenever an endpoint is no longer its stored root (`find(a) != a` or `find(b) != b`), or to version/invalidate both merged roots and recompute current-root costs.

**Risk:** the ConvMatch-lite rows do not reliably implement the stated Ward-style greedy contraction. It is not proven that every archived real-data row changed, but all such rows require rerunning after the fix.

## Major scientific and claim-calibration issues

### M1. The opening serving-cost claim is false for the frozen transductive model

The abstract says even the simplest deployed linear model “touch[es] all n nodes per query” (`v0_18.tex:25-27`). But for the exact frozen graph, features, weights, and filter considered here, logits can be computed once and cached; the paper itself acknowledges that a logit table is smaller than the dense decoder (`v0_18.tex:805-810`).

The actual useful object is a reusable reduced realization for **multiple filters, teleport values, or other same-block queries**, not faster serving of one frozen prediction table. The abstract and introduction should say that directly.

### M2. “Minimal” is only proved for the complete moment trajectory, not final logits

Proposition 3 defines a realization that must reproduce every moment `A^k Z0` for `0 <= k <= K` (`v0_18.tex:309-322`). That theorem is sound for this query class.

It does **not** prove minimum dimension for serving only the final logits `L=A^K Z0`. For final output alone, choose a basis `D` for `range(L)`, set `B=I`, and choose `E` with `DE=L`; this uses at most `rank(L) <= C` dimensions and need not reproduce earlier moments.

The abstract’s “We prove the dimension minimal among linear simulators treating the class channels alike” needs the missing qualifier: **minimal for the complete finite-horizon moment family among channel-shared recurrent realizations**.

### M3. Exact polynomial reuse is overstated

The actual corollary proves exactness only for polynomials of degree at most `K` (`v0_18.tex:255-258`). Yet the paper later says:

- “every filter applied to the same block” (`290-295`), and
- “any polynomial” (`505-507`).

Those statements require either a degree-`<=K` qualifier or a demonstrated block-grade saturation condition. The companion note contains a saturation proposition, but the main paper does not establish saturation for these datasets.

### M4. The n-free query-cost wording omits the decoder

`v0_18.tex:505-510` says further queries have arithmetic in `r` “with no n in it.” That is only true for the latent solve or a fixed single-node row lookup. Producing all-node outputs applies the `n x r` decoder and costs at least `O(n r C)` arithmetic/touches, as the paper correctly admits at `284-287`, `510-513`, and `805-810`.

Use: “the graph-propagation core is n-free after preprocessing; whole-graph decoding remains n-dependent.”

### M5. Numerical rank is being blended with exact algebraic minimality

The theorem proves exact minimal order at the **exact algebraic rank**. The experiments declare rank by `s > 1e-10*s[0]` in `src/core.py:65-68`. The companion note explicitly warns that tolerance-defined numerical rank is only a proxy (`ext/minimality/...tex:223`).

Saved spectra with an 11–12 order gap make the numerical choice convincing, but they are not a formal algebraic-rank certificate. Claims should read: “minimal at the exact snapshot rank; numerically resolved at ranks 6–126 with explicit float64 errors.”

There is also a direct contradiction:

- `v0_18.tex:270-280` correctly says four rank shortfalls are structurally forced by the softmax gauge;
- `v0_18.tex:342-347` says the shortfalls are numerical and “not a structural phenomenon.”

The latter paragraph must be rewritten.

### M6. The “objective, not basis search” conclusion is not proved

`v0_18.tex:559-561` infers from a 2.25x quasi-optimality factor in aggregate moment Frobenius error that the objective, rather than basis search, is what fails. The theorem does not imply that conclusion for classification accuracy or margins. A task-aware basis can behave differently even if the snapshot-energy basis is near-optimal for its own surrogate.

Use the narrower statement: the basis is provably near-optimal for the declared aggregate moment-error objective; this does not rule out task-aware alternatives.

## Ladder-comparison errors and inconsistencies

### L1. The abstract, body, and figure use different accounting

The archived figure is generated from raw registered ratios and displays **5.2–5.9x** (`src/fig_scale.py:18,34-40`). The abstract says corrected **5.0–5.5x**. The body also gives an “as-executed” **2.8–4.0x** range.

Independent recount from the shipped JSON and code gives:

| Dataset | Raw/registered | Corrected/registered | Raw/as executed | Corrected/as executed |
|---|---:|---:|---:|---:|
| Cora | 5.1667 | 4.9583 | 3.0780 | 2.9539 |
| LastFM | 5.5509 | 5.3426 | 3.0013 | 2.8886 |
| Pubmed | 5.2500 | 5.0417 | 4.0213 | 3.8617 |
| ogbn-arxiv | 5.3969 | 5.1885 | 2.8265 | 2.7174 |
| ogbn-products | 5.9131 | 5.4965 | 3.4524 | 3.2091 |

“Corrected” subtracts the avoidable `M @ 0` initialization product once per CG solve. “As executed” adds the uncounted `A @ V` projection build (`basis_matvecs_measured + r`). Thus the cumulative fair as-executed range is approximately **2.7–3.9x**, not 2.8–4.0x. The paper’s 2.8–4.0x range uses the uncorrected CG numerator.

### L2. The CG stopping rule is described incorrectly

`v0_18.tex:654-656` says each column is run to “its own accuracy.” The code instead passes the same **per-rung aggregate relative Frobenius error** `relF` to every column (`src/run_all.py:100-108`). That is stricter than an aggregate block stopping rule and favors GNN-MOR.

State the implemented rule exactly and add an aggregate-stopping block/shifted comparator.

### L3. The figure overclaims scale invariance

The figure title says “Ladder cost advantage is scale-free,” and the caption says the flat ratio is “as shift-invariance predicts.” Shift invariance explains reuse across shifts, not invariance of iteration counts or cost ratios across graph size. The prose at `v0_18.tex:667-671` correctly admits the flatness is empirical. The figure/title should match that caveat.

### L4. The headline is a matvec-count comparison, not an end-to-end speedup

Dense `r x r` solves, decoder application, wall-clock time, and memory traffic are excluded. Multi-shift and shifted-block Krylov baselines are also unbenchmarked. Keep all claims explicitly in “full-graph sparse matvec count” units.

## Experimental and implementation issues

### E1. Both official OGB classifiers hit the iteration limit

The official JSON files record for both datasets:

- `success: false`
- status `1`
- `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`
- 300 iterations

The nested handoff itself says a convergence-stability rerun should precede final submission (`ext/official-ogb/START_HERE.md:55`), but the manuscript only states the nominal 300-iteration setting and omits that both runs stopped at the cap.

This does not invalidate exact realization of the returned fixed weights, but it does affect the stability of classifier accuracy, learned score-block rank, and truncation conclusions. Disclose it and rerun with a larger cap/convergence diagnostic.

### E2. The softmax-gauge proposition needs the exact model scope

The code uses a bias-free classifier. Proposition 2 should explicitly say “bias-free head as used here,” or specify a centered/gauge-fixed treatment of an intercept.

### E3. Already disclosed baseline deviations remain material

- “HEC” binarizes weights before sorting, so it is unweighted edge contraction, not heavy-edge contraction.
- ConvMatch-lite’s exhausted-candidate fallback is random-root merging rather than the registered nearest-signal rule.
- Arena B trains GNN-MOR on all original rows, so it is a representation comparison, not training compression.

The manuscript discloses these, which is good, but they prevent strong general claims about partition/coarsening methods. The newly found stale-heap bug is additional and not currently disclosed.

### E4. Engineering gaps

- no automated test suite;
- no license;
- both shipped notebooks are unexecuted;
- no clean-room data acquisition;
- unpivoted QR deflation is numerically fragile;
- the core trainer ignores `res.success`.

## Concrete manuscript errors and editorial corrections

1. **0.33 vs 0.34 percentage points:** abstract/introduction use 0.33 (`45`, `119`), while the fresh official table and prose report 0.34 (`581`, `604`). Use 0.34 or distinguish archived from official.
2. **150x vs 149x:** the headline range starts at 150x, but LastFM is `7624/51 = 149.49` and the table prints 149x. Use “about 150x” or 149x.
3. **Abstract grammar:** “class-score block; block and its…” needs “that block”; “the largest the Open Graph Benchmark’s…” needs “the largest being…”.
4. **Accidental emphasis:** `EQUAL` at `274` should not be all caps.
5. **Figure terminology:** `n/r` is a state-dimension ratio, not a storage-compression ratio. Prefer “state-dimension reduction.”
6. **First SGC mention lacks its citation:** `wu2019sgc` is present in the bibliography but never cited.

## Bibliography errors

1. `hashemi2024survey` (`894-900`) is assigned arXiv `2401.11720`, but that ID belongs to Gao et al.’s *Graph Condensation: A Survey*. Hashemi et al.’s graph-reduction survey is arXiv `2402.03358`.
2. IFGC (`906-908`) has incorrect initials. The authors are Yangxin Fan, Haolai Che, and Yinghui Wu, so the entry should be `Y. Fan, H. Che, Y. Wu`.
3. The key `amsel2024` (`954-956`) points to the 2023 Chen–Greenbaum–Cameron Musco–Christopher Musco paper. The rendered entry is essentially right, but the key/source bookkeeping is misleading and should be renamed.
4. `wu2019sgc` is unused.

## Checks that passed

- ZIP compressed-data integrity: pass; no unsafe paths found.
- Latest v0.18 LaTeX: compiles twice with `pdflatex`, 14 pages, no LaTeX warnings, undefined references, or overfull boxes.
- Visual PDF review: no clipping, overlap, broken glyphs, or missing figures; figures are readable.
- Python syntax: all shipped `.py` files compile.
- JSON/IPYNB syntax: all 37 JSON/notebook files parse.
- Deterministic minimality checks: all pass, including exactness, generic tightness, quasi-optimality, certificate, time-varying extension, and port-Hankel rank.
- `ext/minimality` manifest: pass.
- `ext/large-benchmark` manifest: pass.
- Stored exact-reduction table values match the archived JSONs.
- Fresh official OGB table values match the official JSONs, including 0.34/0.04 pp cuts and certificate coverage.
- H2H table values checked against stored result JSONs; no transcription mismatch found.
- No undefined or duplicate bibliography keys/LaTeX labels.

## Recommended repair order

1. Replace stale canonical manuscript/abstract files and repair both manifests.
2. Fix headline query-model wording, moment-family minimality scope, degree limit, decoder cost, numerical-rank qualification, and structural-rank contradiction.
3. Fix ConvMatch-lite heap invalidation and rerun every ConvMatch-lite result.
4. Rebuild the ladder figure and table under one explicit accounting convention; add aggregate/block and multi-shift baselines.
5. Rerun official classifiers to convergence and report stability.
6. Remove hard-coded paths, add data fetch/checksums and smoke tests, then run from a fresh extraction directory.
7. Correct numerical, grammar, and bibliography issues and regenerate the final PDF/abstract/checksums.
