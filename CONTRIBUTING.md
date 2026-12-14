# Contribute code, models or results

[Run a search](docs/inference.md) · [Add a problem](docs/new-problem.md) · [Agent instructions](AGENTS.md)

## Choose a destination

| Contribution | Review location |
| --- | --- |
| Search, prompting, training, evaluation or a small reproduction | A pull request in this GitHub repository |
| Mathematical definition, exact verifier, reference or collector | [extremal on GitHub](https://github.com/seanmamasde/extremal/blob/publication-review-20261213/CONTRIBUTING.md) |
| Licensed witness shard or teacher split | [Dataset on Hugging Face](https://huggingface.co/datasets/rl-bandit-lab/extremal/tree/publication-review-20261213) |
| Adapter or compact evaluation | [Salem-Spencer](https://huggingface.co/rl-bandit-lab/gemma4_ssset/tree/publication-review-20261213), [kissing numbers](https://huggingface.co/rl-bandit-lab/gemma4_kissing/tree/publication-review-20261213) or [equiangular lines](https://huggingface.co/rl-bandit-lab/gemma4_equiangular/tree/publication-review-20261213) on Hugging Face |

For a change spanning repositories, cross-link the reviews and state which verifier commit the solver requires. Ask the maintainers for repository access if needed. Do not bypass an access gate by posting the files elsewhere.

## Make the result reviewable

1. Give the problem, parameters, direction of improvement, previous result, source URL and date. Distinguish a better start, a finite-pool or fixed-angle gain, and an unrestricted record. For fixed cardinality report inclusive width. For global cardinality compare sizes at the same parameter.
2. Provide a complete machine-readable witness or deterministic generator. Include the metric, exact angle, field and any fixed exterior. Supply a command that calls `extremal` and recomputes feasibility and objective. The [verification examples](docs/inference.md#cpu-check) include a trace replay command.
3. Include input and output SHA-256 values, repository commits, dataset revision, base model, SFT merge dtype, adapter revision, seed, effective budgets, stopping condition and software versions. Describe the starting point, how alternatives were generated and which moves were forced. Identify every credited model edit and keep the full tree, siblings, prompts, token IDs and scores available to reviewers.
4. State what was rerun, what was only replayed, and any failures or incomplete cases. A stored-score replay cannot establish a fresh model match. Keep sensitive inputs, local paths, tokens, full base weights and bulk logs outside Git.

## GitHub review

From this checkout after [installing both projects](docs/inference.md#install-both-packages), create a topic branch. Use a fork if you lack write access.

```bash
git switch -c contribution/short-description
python -m pip install -e '.[dev]'
python -m pytest -q tests
git diff --check
git add -p
git diff --cached --stat
```

Stage new files explicitly. Run the [collector tests](solvers/README.md#setup) for native changes. Include relevant optional dependencies and report skipped tests. Inspect the staged diff, commit it and push the topic branch to your fork. Open a pull request against the agreed review base. Include the reproduction and checks above. Leave merging to the maintainer.

## Hugging Face review

Create a new directory such as `eval_results/my-run/` with a short README, exact witness, checksum file and metrics. Use a new checkpoint path for adapters. State access and redistribution terms. A model upload needs its base revision, adapter configuration and loading order. Exclude training state unless a maintainer specifically asks for a trusted resume artifact.

After reviewing the file list, use the Hub's **Community** tab to open a pull request, or use `hf upload` with `--create-pr`. The example assumes a reviewed `submission/` directory that contains only the intended files.

```bash
hf auth whoami
hf upload rl-bandit-lab/gemma4_ssset submission/ eval_results/my-run --repo-type model --create-pr
```

Change the destination for line results. Use the [dataset procedure](https://github.com/seanmamasde/extremal/blob/publication-review-20261213/CONTRIBUTING.md#hugging-face-review) for witnesses. Share the PR link with the corresponding code review. Download the proposed revision to a fresh location and rerun the checks before requesting acceptance.
