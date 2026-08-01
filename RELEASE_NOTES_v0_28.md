# GNN-MOR v0.28 release notes

v0.28 refines the publication presentation without changing the theorem or any
benchmark measurement.

## Manuscript changes

- The abstract now reports the full node dimension and recurrent-state
  dimension for every dataset: 18/2,708 on Cora, 51/7,624 on LastFM, 6/19,717
  on Pubmed, 117/169,343 on ogbn-arxiv, and 126/2,449,029 on ogbn-products.
- It reports the corresponding reductions individually: 150.4-fold,
  149.5-fold, 3,286.2-fold, 1,447.4-fold, and 19,436.7-fold.
- Audit-style wording about a “main” or “later independent” OGB run has been
  removed from the paper. The manuscript simply reports the ogbn-arxiv and
  ogbn-products experiments and separately discloses the 300-iteration cap.
- The abstract and comparison section now give the full-model accuracies,
  GNN-MOR's first successful tested accuracies, and each alternative's best
  tested accuracy gap.
- The comparison table now separates first tested success from best tested
  accuracy and gives the actual sampled dimension for every reported point.

## Comparison results now stated explicitly

- Full-model accuracy is 79.5%, 74.19%, and 77.9% on Cora, LastFM, and Pubmed.
- GNN-MOR first enters the one-percentage-point band at dimensions 15, 41, and
  5, with accuracies 78.6%, 73.46%, and 77.7%.
- VNG's best tested gaps are 2.7, 0.56, and 1.1 points. It enters the band only
  on LastFM, first at dimension 102.
- Feature k-means' best tested gaps are 2.8, 18.48, and 1.2 points.
- Random partitioning's best tested gaps are 47.6, 52.82, and 37.2 points.
- Edge contraction's best tested gaps are 44.5, 51.48, and 32.4 points.

All earlier code, numerical-bound, rank-detection, teleport-accounting,
licensing, and archive-completeness fixes remain in place.
