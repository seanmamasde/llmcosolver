# LLMCoSolver

LLMCoSolver explores trees of feasible edits using language models and [extremal](https://github.com/seanmamasde/extremal/tree/main). It retains the best construction seen anywhere in the tree.

[Run inference](docs/inference.md) · [Train on a new problem](docs/new-problem.md) · [Submit a result](CONTRIBUTING.md) · [Instructions for agents](AGENTS.md)

## Construction results

The three tables cover **987 entries**. Select a problem to see its full table or a linked value to open the witness. [Export a geometry witness](docs/geometry.md#export-a-witness) from a new search or a saved result. The construction archive and the training examples below come from separate experiments.

**Kissing numbers.** The witnesses exceed the cited lower bounds in 20 of [22 dimensions](examples/gemma4_kissing/README.md#construction-results). The [32D](examples/gemma4_kissing/witnesses/d32.npz) and [41D](examples/gemma4_kissing/witnesses/d41.npz) counts match [Cohn's table](https://cohn.mit.edu/kissing-numbers/) (last compared: 24 Dec 2026).

| Results and witnesses | Entries | Example | Comparison | This work | Change |
| --- | ---: | --- | ---: | ---: | ---: |
| [Salem-Spencer sets](examples/gemma4_ssset/README.md#construction-results) | 672 | 886 integers | 21,788 | [20,303](examples/gemma4_ssset/witnesses/k886.json) | 1,485 fewer positions |
| [Kissing numbers](examples/gemma4_kissing/README.md#construction-results) | 22 | Dimension 40 | 1,205,680 | [1,212,400](examples/gemma4_kissing/witnesses/d40.npz) | +6,720 points |
| [Equiangular lines](examples/gemma4_equiangular/README.md#construction-results) | 293 | Dimension 68 | 344 | [378](examples/gemma4_equiangular/witnesses/d68.npz) | +34 lines |

For sets, smaller inclusive width is better at fixed cardinality. For points and lines, larger cardinality is better at fixed dimension. These are attainable constructions. Priority and optimality require separate evidence.

Other kissing witnesses include [197,600 points in 25D](examples/gemma4_kissing/witnesses/d25.npz) and [840,980 in 39D](examples/gemma4_kissing/witnesses/d39.npz). The [full comparison](examples/gemma4_kissing/README.md#construction-results) keeps every witness, including those that match or fall below the cited bound.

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
