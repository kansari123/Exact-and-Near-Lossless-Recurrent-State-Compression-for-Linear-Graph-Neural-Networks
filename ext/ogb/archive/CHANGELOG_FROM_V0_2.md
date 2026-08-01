# Scientific changelog from manuscript v0.2

## Added

- structured finite-horizon minimality theorem;
- canonical minimal decoder-subspace consequence;
- softmax common-shift lemma and `(K+1)(C-1)` ceiling;
- universal singular-tail lower bound for rank-constrained trajectory approximation;
- Galerkin quasi-optimality theorem;
- nodewise full-model argmax-preservation certificate;
- fresh official ogbn-arxiv and ogbn-products runs;
- complete singular spectra and rank sweeps;
- certificate coverage and precision results;
- explicit frozen-logit storage baseline;
- corrected optimality-ratio plots excluding the numerical-floor point;
- closest-prior-work analysis and bibliography entries.

## Reframed

- block-Krylov exactness is now attributed rather than claimed as new;
- “minimal” is restricted to a channel-shared finite-horizon realization interface;
- the application is framed as reusable multi-query realization, not one-output storage compression;
- official OGB results become the central empirical evidence.

## Demoted or flagged

- VNG/state-dimension comparison, because it is not a byte-matched native serving comparison;
- ConvMatch-lite conclusions, because it is not the authors' implementation;
- teleport ladder, because the mechanism is established shifted-system machinery and distracts from the stronger certificate story;
- operator-compression ratios, because they omit the dense decoder.

## New required caveats

- numerical rank versus algebraic rank;
- L-BFGS 300-iteration cap;
- one-seed experiments;
- offline graph-dependent certification;
- no graph-free multi-query latency result;
- Products tie-sensitive argmax behavior for the identity polynomial query.
