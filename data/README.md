# Dataset directory

The public benchmark files are intentionally not redistributed in this archive.
From the repository root, run:

```bash
python src/download_data.py
```

The script downloads Planetoid Cora and Pubmed files from the original
Planetoid repository and LastFM Asia files from SNAP. Experiment scripts do not
perform hidden network access and accept `--data-dir` for an alternate location.
