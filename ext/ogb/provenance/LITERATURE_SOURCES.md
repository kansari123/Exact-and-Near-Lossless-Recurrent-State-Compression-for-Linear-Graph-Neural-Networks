# Literature sources used for the novelty/reframing update

Checked on 2026-07-29. Prefer the primary paper pages when verifying final bibliographic formatting.

1. Jiaqing Xie and Yuxin Wang, **Eigenbasis-Independent Learnable Spectral Positional Encodings for Directed Graphs via Hermitian Block Krylov Subspaces**, arXiv:2607.07032 (2026). The paper states a block polynomial exactness lemma of the form `Q p(T) Q^H R = p(A) R`.
2. Jin-Duk Park and Won-Yong Shin, **Memory Is No Longer a Bottleneck: Memory-Efficient Graph Filtering for Scalable Collaborative Filtering**, arXiv:2606.21540 (2026). Mem-GF uses Krylov representations for polynomial graph filters and analyzes the dimension needed for lossless approximation.
3. Keke Huang, Wencai Cao, Hoang Ta, Xiaokui Xiao, and Pietro Liò, **Optimizing Polynomial Graph Filters: A Novel Adaptive Krylov Subspace Approach**, WWW 2024, 1057-1068, DOI 10.1145/3589334.3645705.
4. Jeroen Bollen, Jasper Steegmans, Jan Van den Bussche, and Stijn Vansummeren, **Learning Graph Neural Networks using Exact Compression**, GRADES-NDA at SIGMOD 2023, 8:1-8:9.
5. S. Si, F. Yu, A. S. Rawat, C.-J. Hsieh, and S. Kumar, **Serving Graph Compression for Graph Neural Networks**, ICLR 2023.
6. Yangxin Fan, Haolai Che, and Yinghui Wu, **Inference-Friendly Graph Compression for Graph Neural Networks**, PVLDB 18(9):3203-3215 (2025), DOI 10.14778/3746405.3746438.
7. Weihua Hu et al., **Open Graph Benchmark: Datasets for Machine Learning on Graphs**, NeurIPS 2020.

## Positioning consequence

The exact block-polynomial identity, polynomial graph filtering through Krylov spaces, and broad exact GNN compression are all prior art. The revised paper should claim the combination of post-training class-score reduction, structured finite-horizon order characterization, centered class-width sharpening, certified truncation, and large-scale OGB evidence.
