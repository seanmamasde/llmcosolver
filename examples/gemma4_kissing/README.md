# Kissing-number Gram repair

`llmcosolver.kissing_gram.environment(row)` accepts rational unit columns in
dimensions 1 through 5, with denominators up to 65,536. Its finite proposal
menu does not restrict the legal ADD actions. `llmcosolver.kissing_exchange`
uses a different action space: a placement evicts its blockers within a fixed
finite patch. Patch scores alone do not certify a full spherical configuration.

The `gemma4_kissing/` directory in the separate training archive contains
expert actions and trajectories in dimensions 1-3 (train) and 4 (validation).
All target sizes are classical optima. To check the action stream against the
exact environment without loading a model:

```sh
python examples/gemma4_kissing/verify_training.py "$EXTREMAL_DATA_DIR/gemma4_kissing"
```

For single-action imitation use `llmcosolver.kissing_gram:environment` and
`evaluation_splits: ["validation"]`. These examples have no behavior logprobs.
