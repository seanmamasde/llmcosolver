# Research code guide

- Problem feasibility, representations and bounds belong in `extremal`.
- Keep the environment/policy API small; no problem-name branches in search or loss.
- Keep synthetic/replay data out of PPO. Never invent behavior logprobs.
- Preserve true action budgets, path-local visits, best-seen witnesses and
  continuation-vs-prefix separation for transpositions.
- Distributed losses normalize global action tokens once; gradients sum once.
  Preserve globally-unused `grad=None`. Do not mix manual reduction with DDP.
- Keep trainable adapters/Adam FP32. A model/reference/data change must be visible
  across resume; model stopping tokens are part of the policy contract.
- No weights, environments, datasets, caches or machine-specific job IDs in Git.
- Use tiny CPU models and exact geometric fixtures for tests.
- Write documentation and code in English with ASCII quotes and dashes.
- Keep protocol-specific compatibility code separate from the generic API.
- Primary witnesses enter through extremal.load_witnesses. Build explicit episodes
  and teachers rather than treating final certificates as on-policy trajectories.
- Record mathematical search scope, angle configuration and size cutoffs explicitly.
