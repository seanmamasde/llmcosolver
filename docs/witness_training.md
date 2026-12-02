# Witness-driven training

The same entry point loads primary witnesses, chooses a size-balanced instance,
builds an exact construction teacher, searches, and updates the model:

```python
from extremal import get_problem, load_witnesses
from llmcosolver import inspect_training, train

name = "kissing_number"
row = next(load_witnesses(name, verify=True))
problem = get_problem(name, **row["parameters"])
assert problem.verify(row["solution"])
assert problem.objective(row["solution"]) == row["objective"]

config = "examples/configs/kissing_number.json"
print(inspect_training(name, None, config))
# train(name, None, config, model="/path/to/base", output="outputs/kissing")
```

`data=None` uses the staged `extremal` corpus. An explicit directory, JSONL/gzip
stream or supported parquet can be passed instead. Loading is lazy; training
indexes the selected corpus to sample uniformly over n/dimension, then over its
witnesses. A dimension with 1,000 rows does not receive 1,000 times the root exposure.

## Commands

```bash
llmcosolver train --problem kissing_number \
  --config examples/configs/kissing_number.json --inspect
llmcosolver train --problem equiangular_lines \
  --config examples/configs/equiangular_lines.json \
  --model /path/to/base --output outputs/lines --rounds 100
```

Replace the problem name and corresponding data/config for Salem-Spencer.
The supplied configurations are explicit starting points, not tuned performance
claims. They use low-to-high parameter splits; choose the cutoffs for your study.
The configured evaluation range must start above the training range.

## Actions and teachers

- Salem: ADD/REMOVE stable integer-pool IDs, plus STOP.
- Kissing: ADD a full row of exact rational inner products, REMOVE a point, or STOP.
- Equiangular: ADD a full row of Seidel signs at an explicitly configured angle,
  REMOVE a line, or STOP. This represents a full Gram row through `G=I+alpha*S`.

One ADD costs one turn. A 28-line construction requires 28 ADDs plus STOP, rather
than 406 sign/commit actions. Invalid proposals consume a turn and leave feasibility
intact. Episode reward is improvement over the best cardinality already seen.
The small finite baseline proposal list is not the complete geometric action space.
Neural policies may propose any row accepted by the exact grammar/verifier.

The default teacher recipe chooses empty roots or valid prefixes of a witness;
it does not silently reinterpret old repair records as construction data. Permuting
the witness is augmentation and is not counted as a new geometric object.
Teachers are replayed exactly and used only for imitation. Sampled policy tokens
carry their actual behavior logprobs into PPO.

Equiangular training uses only witness angles in `episode.angle_grid`. For evaluation,
choose angles from the declared configuration/search procedure independently of
held-out answers. A fixed-angle run remains a restricted search for the global N(d)
goal; report that restriction. The same applies to rational-Gram or cardinality caps.

## Budgets and resume

Full rows and full matrices can be long. Set `rollout.new_tokens`, `rollout.context`,
`search.horizon`, and `episode.max_points` explicitly. Teacher budget overflow is an
error, not silent truncation. Geometry currently uses rational Gram entries or the
exact supported Seidel angle representations; decimal approximations do not certify rank.
For scale, the 240-point E8 Gram prompt uses about169,400 tokens with the supplied
Gemma tokenizer. The kissing example therefore allows262,144 context tokens;
its training dimensions1-4 use much shorter actual sequences. Large-dimension
evaluation needs a model/backend and memory budget that support the configured context.

The default optimizer loop is two RL updates and one separate expert IL update.
Setting `training.rl_updates=0` enables expert-only warmup. Trainable parameters and
Adam moments remain FP32. `torchrun` uses the generic trainer's token-normalized
gradient reduction; do not additionally wrap the model in DDP.

`--resume outputs/run/latest.pt` resumes this generic format. Explicit dataset ID/path,
size counts, splits, episode/rollout configuration and grammar version are checked.
Keep data fixed across resume and change `dataset_id` when intentionally replacing it.
There are no source/file-hash audits.

Historical Salem LoRA/Adam directories use the separate `ssset` compatibility profile
and [Gemma4 example](../examples/gemma4_ssset/README.md). Cross-task adapter warm starts
and continuation of the same optimizer/protocol are different operations.
