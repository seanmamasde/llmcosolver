# Data for a search or training run

Use [the download steps](inference.md#download-data) to set `EXTREMAL_DATA_DIR` to a directory outside the code checkouts. [The Hub inventory](https://huggingface.co/datasets/rl-bandit-lab/extremal/tree/a8a6ed758b704ccfbc6344fbdd9e8dc468f31f70) contains three primary tables and separate training and evaluation files. The [verifier guide](https://github.com/seanmamasde/extremal/blob/publication-review-20261213/docs/verification.md) explains the exact checks.

| Task | Primary file | Optional files |
| --- | --- | --- |
| Salem-Spencer | `salem_spencer.parquet` | `gemma4_ssset/` contains rules, frontier roots, repairs and repair exclusions |
| Kissing number | `kissing_number.parquet` | `gemma4_kissing/` contains Gram teachers and four held-out starts. Its `exchange/` subdirectory holds the separate patch curriculum and transfer cases. See [geometry policies](geometry.md). |
| Equiangular lines | `equiangular_lines.parquet` | `gemma4_equiangular/` contains sign teachers, repair cycles, held-out probes and frontier cases |

Use `extremal.load_witnesses` for primary tables. Use the task's own environment and parser for action streams. Keep stored demonstrations out of on-policy updates. A candidate pool, a primary witness, and a replayable policy trajectory serve different purposes. The same witness may have many presentations. Group by source before train/validation/test splits and record normalization, deduplication, counts and revisions. A finite search cannot establish that every feasible construction has been collected.

[Collector commands](../solvers/README.md) · [Generic witness training](witness_training.md) · [New problem walkthrough](new-problem.md)
