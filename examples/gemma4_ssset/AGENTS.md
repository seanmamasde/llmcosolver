# Experiment guide

Read the [solver runbook](../../AGENTS.md). Use [the one-GPU example](../../docs/inference.md#salem-spencer-sets) for a first check. Verify predecessor inputs and final sets, preserve the original menu protocol, and include the exact budgets in any [contribution](../../CONTRIBUTING.md).

- Keep this example thin: commands and experiment setup only.
- Mathematical state/actions belong in extremal; training/search in llmcosolver.
- Preserve the budget-best-v1 protocol and existing checkpoint parameter names.
- Keep models, environments, datasets and generated outputs outside Git.
- Historical artifacts may be hardlinked. Use new output directories for new runs.
- Use English with ASCII quotes and dashes.
