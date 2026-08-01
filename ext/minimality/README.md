# GNN-MOR minimality extension

This extension supplies the companion proofs and deterministic checks used by the canonical v0.28 paper at `../../paper/gnn_mor_exact.pdf`.

## Main result

For the shared degree-`K` propagation family, define

`K_K = [Z0 | A Z0 | ... | A^K Z0]` and `r_K = rank(K_K)`.

Among all linear **channel-shared** recurrent realizations

`D B^k E = A^k Z0`, for `k = 0,...,K`,

the minimum latent node dimension is exactly `r_K`. The Krylov projection attains it. This holds for nonsymmetric and directed operators.

The restriction is deliberate: it describes GNN-like dynamics that apply the same node operator to every class channel and respect arbitrary right-side recombinations of those channels. It is not a claim that one frozen output has no smaller storage representation.

## Extensions proved

1. **Generic tightness:** for generic symmetric `A` and generic `Z0`, `r_K = min(n,(K+1)C)`. The elementary upper bound is therefore worst-case optimal.
2. **Approximate lower bound:** every order-`m` realization has aggregate moment error at least the tail singular-value energy of the snapshot matrix.
3. **Galerkin quasi-optimality:** the top-`m` snapshot SVD followed by Galerkin projection is within an explicit horizon factor of that lower bound.
4. **Filter-aware basis:** a weighted snapshot SVD minimizes a filter-specific projection surrogate.
5. **Nodewise classification certificate:** an elementwise residual recursion produces intervals that certify when a truncated model has the same argmax as the full model, without labels or full logits at certification time.
6. **Directed/layer-varying extension:** the exact and minimal fixed-decoder result survives arbitrary sequences of linear graph operators.
7. **Fixed-port serving extension:** a reachable-observable quotient/Ho-Kalman realization removes the `n x r` decoder for a fixed set of target outputs, though the resulting order may still grow with `n`.

## Files

- `paper/gnn_mor_minimality_extensions.pdf`: polished 9-page theorem and strategy note.
- `paper/gnn_mor_minimality_extensions.tex`: editable LaTeX source.
- `src/theory_checks.py`: deterministic numerical checks for every main identity.
- `theory_checks_output.txt`: recorded passing output.
- `VERIFY_EXTENSION.sh`: theory, syntax, and checksum verifier.

## Critical positioning

The exact block-polynomial identity is prior art. Block grade and minimal realization are also classical. The defensible contribution is the post-training class-width GNN specialization plus the combined structured-minimality, truncation-certificate, and fixed-port serving program.

The strongest next experiment is the nodewise certificate. For every truncation size, report certified coverage, empirical agreement, and certificate precision. The fixed-port experiment is the best route to an actual end-to-end memory result.
