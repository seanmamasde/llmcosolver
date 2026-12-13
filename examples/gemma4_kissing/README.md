# Kissing-number Gram repair

`llmcosolver.kissing_gram.environment(row)` accepts rational unit columns in
dimensions 1 through 5, with denominators up to 65,536. Its finite proposal
menu does not restrict the legal ADD actions. `llmcosolver.kissing_exchange`
uses a different action space: a placement evicts its blockers within a fixed
finite patch. Patch scores alone do not certify a full spherical configuration.

For the full-row model baseline and exact result checks, see the [inference guide](../../docs/inference.md#kissing-numbers). To download the separate teacher files after authenticating, run this from the solver checkout.

```sh
export EXTREMAL_DATA_DIR="$PWD/../data"
hf download seanmamasde/extremal --repo-type dataset --revision 90e281713ce480779ba8de535b71ff68e8cd8a0e \
  --include 'gemma4_kissing/*' --local-dir "$EXTREMAL_DATA_DIR"
```

The `gemma4_kissing/` directory contains
expert actions and trajectories in dimensions 1-3 (train) and 4 (validation).
All target sizes are classical optima. To check the action stream against the
exact environment without loading a model:

```sh
python examples/gemma4_kissing/verify_training.py "$EXTREMAL_DATA_DIR/gemma4_kissing"
```

For single-action imitation use `llmcosolver.kissing_gram:environment` and
`evaluation_splits: ["validation"]`. These examples have no behavior logprobs.
