# Witness-driven training

Follow [installation and data download](inference.md#install-both-packages) first. Keep `EXTREMAL_DATA_DIR` set to the absolute path of the downloaded tables. Run the examples on this page from the `llmcosolver` checkout. For training, also follow [model setup](inference.md#model-setup) from the parent directory and keep `BASE` set to the local model path.

The same entry point loads primary witnesses, chooses a size-balanced instance, builds an exact construction teacher, searches and updates the model.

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

Check the training ranges, menu grammar, budgets and witness counts on CPU. `--inspect` replays one teacher for each sampled size. Use the corresponding line on its own if you downloaded only one table.

```bash
llmcosolver train --problem salem_spencer --config examples/configs/salem_spencer.json --inspect
llmcosolver train --problem kissing_number --config examples/configs/kissing_number.json --inspect
llmcosolver train --problem equiangular_lines --config examples/configs/equiangular_lines.json --inspect
```

For a first training run, choose one recipe and a fresh output directory on a suitable GPU host. The example here trains full Seidel rows. The [published line adapter](inference.md#equiangular-lines) uses a different sign-by-sign protocol.

```bash
llmcosolver train --problem equiangular_lines \
  --config examples/configs/equiangular_lines.json \
  --model "$BASE" --output ../runs/lines-train --rounds 1
tail -n 1 ../runs/lines-train/metrics.jsonl
```

Check `config.json` for the selected split and witness counts. Each completed round adds one JSON line with `search`, `samples` and `updates`. Inspect the best objective per root, number of samples with nonzero advantages and optimizer steps. These are training measurements. `eval_size_range` reserves larger instances and does not automatically run an evaluation. Use a separate search on held-out instances and check its [exact output](inference.md#cpu-check).

For an exported inference adapter, the [Sidon example](new-problem.md#train-and-monitor) shows how to save the trained model. The generic command writes `latest.pt` for resuming training.

## Actions and teachers

- Salem: ADD/REMOVE stable integer-pool IDs, plus STOP.
- Kissing: ADD a full row of exact rational inner products, REMOVE a point, or STOP.
- Equiangular: ADD a full row of Seidel signs at an explicitly configured angle,
  REMOVE a line, or STOP. This represents a full Gram row through `G=I+alpha*S`.

One ADD costs one turn. A 28-line construction from an empty root requires 28 ADDs plus STOP. Invalid proposals consume a turn and leave feasibility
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
`search.horizon` and `episode.max_points` explicitly. Training rejects a teacher that exceeds the budget. Geometry uses rational Gram entries or exact supported Seidel angles. Decimal approximations cannot certify rank.

For scale, the 240-point E8 Gram prompt uses about 169,400 tokens with the supplied Gemma tokenizer. The kissing example allows 262,144 context tokens. Training in dimensions 1 through 4 uses much shorter sequences. Check model context and memory limits before evaluating larger dimensions.

The default optimizer loop has two RL updates and one separate expert imitation update. Setting `training.rl_updates=0` enables expert-only warmup. Trainable parameters and Adam moments remain FP32. The distributed trainer already normalizes gradients by token count. Do not wrap the model in DDP.

To run one additional round while keeping the original checkpoint, supply a trusted `latest.pt` and a new output path.

```bash
llmcosolver train --problem equiangular_lines \
  --config examples/configs/equiangular_lines.json --model "$BASE" \
  --resume ../runs/lines-train/latest.pt --output ../runs/lines-resumed --rounds 1
```

Keep the base, adapter, data, number of ranks and configuration fixed. The trainer compares the dataset identifier, counts, splits, episode settings and grammar version. Record file hashes separately and change `dataset_id` when intentionally replacing the data.

Historical Salem LoRA/Adam directories use the separate `ssset` compatibility profile
and [Gemma4 example](../examples/gemma4_ssset/README.md). Cross-task adapter warm starts
and continuation of the same optimizer/protocol are different operations.
