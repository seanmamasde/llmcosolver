# LLMCoSolver

LLMCoSolver explores trees of feasible edits using language models and [extremal](https://github.com/seanmamasde/extremal/tree/publication-review-20261213). It retains the best construction seen anywhere in the tree.

[Run inference](docs/inference.md) · [Train on a new problem](docs/new-problem.md) · [Submit a result](CONTRIBUTING.md) · [Instructions for agents](AGENTS.md)

## Choose a problem

| Problem | Search objective | Available data | Model route |
| --- | --- | --- | --- |
| [Salem-Spencer sets](docs/inference.md#salem-spencer-sets) | Maximize the size of a set in 1 through n with no three-term arithmetic progression | 32,275 sets across 115 intervals | [Gemma 4 rule and RL adapters](https://huggingface.co/rl-bandit-lab/gemma4_ssset/tree/publication-review-20261213) |
| [Kissing numbers](docs/inference.md#kissing-numbers) | Maximize the number of unit vectors with pairwise dot products at most 1/2 | 8 starter constructions, 1,957 Gram and 2,471 exchange trajectories | [Gemma 4 Gram and exchange adapters](https://huggingface.co/rl-bandit-lab/gemma4_kissing/tree/publication-review-20261213) |
| [Equiangular lines](docs/inference.md#equiangular-lines) | Maximize the number of real lines at a common angle | 4,411 records across 4,385 geometries | [Gemma 4 sign and repair adapters](https://huggingface.co/rl-bandit-lab/gemma4_equiangular/tree/publication-review-20261213) |

The [dataset](https://huggingface.co/datasets/rl-bandit-lab/extremal/tree/publication-review-20261213) and model repositories require access. The [CPU walkthrough](docs/inference.md#cpu-check) runs all three problems without downloads of data or weights.

## Reading the evidence

| Published evaluation | What the files show |
| --- | --- |
| [Kissing Gram checkpoint 700](https://huggingface.co/rl-bandit-lab/gemma4_kissing/blob/publication-review-20261213/eval_results/round-700.json) | All 16 dimension-4 cases reached 24. The eight dimension-5 cases stayed at 40. [Verify and train](docs/geometry.md) |
| [Equiangular checkpoint 625](https://huggingface.co/rl-bandit-lab/gemma4_equiangular/blob/publication-review-20261213/eval_results/round-625.json) | Eight of 52 fixed held-out searches improved the starting size. None exceeded the published comparison used in that evaluation. |

A feasible witness establishes a lower bound. A gain over a starting configuration is a local result. Check the current literature, the unrestricted objective and any finite-pool or angle restrictions before describing a new record.

[Data formats](docs/datasets.md) · [Witness training](docs/witness_training.md) · [Search conventions](docs/search.md) · [Native collectors](solvers/README.md) · [License](LICENSE)
