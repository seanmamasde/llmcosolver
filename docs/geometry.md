# Reproduce the Gemma geometry experiments

Follow [installation](inference.md#install-both-packages) and keep the parent of both checkouts as the working directory. Use Python 3.12. Sign in with an approved account. The dataset and models are private. `extremal` on Hugging Face holds all the training inputs. Model repositories hold the adapters, recipes, optimizer states and saved evaluation results. For Salem-Spencer see the [SSSet setup and continuation](../examples/gemma4_ssset/README.md).

## Download and check the snapshots

The full downloads below use about 13 GB before the pretrained model and scratch space. Skip either model if unused. Keep the subdirectories intact. These commands work with a fresh destination.

```bash
hf auth login
export EXTREMAL_DATA_DIR="$PWD/data"
hf download rl-bandit-lab/extremal --repo-type dataset --revision a8a6ed758b704ccfbc6344fbdd9e8dc468f31f70 --local-dir data
hf download rl-bandit-lab/gemma4_kissing --revision 0e0efb868eb62ee2fb5f31c4fcc0e2761337e9cb --local-dir assets/kissing
hf download rl-bandit-lab/gemma4_equiangular --revision 77fcabf43cddcc8ad877e86512fcd82edf40c8af --local-dir assets/lines
(cd data && sha256sum -c SHA256SUMS)
(cd assets/kissing && sha256sum -c SHA256SUMS)
(cd assets/lines && sha256sum -c SHA256SUMS)
```

For CPU checking use the two installed projects plus `python -m pip install -e './llmcosolver[eql]'`. Each check reads the SFT splits, verifies their hashes, checks sample prompts, initializes the training sampler and verifies saved results against fixed roots. Allow several GB of host RAM for the line demonstration rows. Use a compute host.

```bash
python llmcosolver/examples/geometry_policy.py gram verify --models assets/kissing --data data/gemma4_kissing
python llmcosolver/examples/geometry_policy.py exchange verify --models assets/kissing/exchange --data data/gemma4_kissing/exchange
python llmcosolver/examples/geometry_policy.py lines verify --models assets/lines --data data/gemma4_equiangular
```

| Task | SFT steps | Latest RL | Default evaluated checkpoint | Expected checks |
| --- | ---: | ---: | ---: | --- |
| `gram` | 390 | 733 | 700 | 16/16 validation cases reached 24, 0/8 held-out cases reached 41 |
| `exchange` | 365 | 49 | 48 | 5/6 validation targets and 5/8 transfer targets, including recovery tasks |
| `lines` | 4,558 | 874 | 800 | 32 fixed and 16 frontier dimension-18 cases stayed at 57 |

The `exchange` checker validates the finite patch. For transfer cases it also [reconstructs and verifies the complete signed-layer construction](../examples/gemma4_kissing/README.md#restore-a-complete-transfer-witness) using the matching stock. The dimension-33 archived result reaches 370,549 from 370,528 at rounds 0, 24 and 48. This is a comparison with the historical input. It establishes neither a current record nor an RL gain. The line study changed evaluation cohorts and budgets. Use `--checkpoint 625` for the earlier mixed-dimension evaluation. `--checkpoint 733`, `49` or `874` selects the last saved adapter for its respective task, with no fixed evaluation claimed for those steps.

## Run a model

Use [the pinned Gemma base](inference.md#model-setup) and the [GPU requirements](../examples/gemma4_equiangular/requirements-gpu.txt). Set `BASE` to the downloaded raw base. Select a compute host with sufficient host memory for a CPU merge and GPU memory for inference. Reserve at least 120 GiB free under `/tmp` before each new merge. Choose a separate, empty staging directory per policy. Each task merges its own FP32 SFT into a BF16 base, then applies exactly one matching FP32 RL adapter. The commands below are alternatives.

```bash
python llmcosolver/examples/geometry_policy.py gram infer --models assets/kissing --data data/gemma4_kissing \
  --base "$BASE" --scratch "$(mktemp -d /tmp/gram.XXXXXXXX)" --checkpoint 700 --case 0 --expansions 8 --out runs/gram.json
python llmcosolver/examples/geometry_policy.py exchange infer --models assets/kissing/exchange --data data/gemma4_kissing/exchange \
  --base "$BASE" --scratch "$(mktemp -d /tmp/exchange.XXXXXXXX)" --checkpoint 48 --case 0 --expansions 8 --out runs/exchange.json
python llmcosolver/examples/geometry_policy.py lines infer --models assets/lines --data data/gemma4_equiangular \
  --base "$BASE" --scratch "$(mktemp -d /tmp/lines.XXXXXXXX)" --checkpoint 800 --case 0 --expansions 8 --out runs/signs.json
```

`--case` is a zero-based index into the saved probe bank. Omit `--expansions` for the original call budget. The single-case example uses Transformers sampling. For the historical line evaluator with vLLM use [the full evaluation procedure](inference.md#equiangular-lines). Backend, hardware, batch and sampling differences can change the tree.

The output includes `case`, `checkpoint`, `summary.solution`, `summary.initial_objective`, `summary.best_objective`, `summary.stop_reason` and `trace.index`. Check the winning witness alongside the scope and budget. The Gram result can be replayed directly.

```bash
INDEX=$(python -c 'import json; print(json.load(open("runs/gram.json"))["trace"]["index"])')
python -m llmcosolver.inspect_search_trace "$INDEX" --environment-factory llmcosolver.kissing_gram:environment
```

## Train or extend a policy

The model's `recipes/sft.json` and `recipes/rl.json` contain the observed seeds, batch sizes, group decisions, loss settings and budgets. Each stage uses eight ranks on one node. For RL use one Slurm step with all eight GPUs visible to `torchrun` and the allocation job ID in the step cgroup. Keep `--seconds` within the allocation time remaining. The trainer reserves 600 seconds for shutdown plus admission time for scheduled evaluations. Use separate fresh outputs for each task. This entry point writes local metrics with online tracking disabled.

```bash
TASK=gram
MODELS="$PWD/assets/kissing"
DATA="$PWD/data/gemma4_kissing"
SCRATCH=$(mktemp -d /tmp/gram-train.XXXXXXXX)
torchrun --standalone --nproc_per_node=8 llmcosolver/examples/geometry_policy.py "$TASK" sft \
  --models "$MODELS" --data "$DATA" --base "$BASE" --out runs/gram-sft --steps 390 --seconds 14400
torchrun --standalone --nproc_per_node=8 llmcosolver/examples/geometry_policy.py "$TASK" rl \
  --models "$MODELS" --data "$DATA" --base "$BASE" --out runs/gram-rl --steps 733 --seconds 86400 \
  --sft runs/gram-sft/adapter --scratch "$SCRATCH"
```

Check `finished.json` for completion before starting the next stage. Omit `--sft` to start fresh RL from the published SFT. For the other two tasks use the exact model and data paths shown under `verify`, adjust the two step counts using the table and choose fresh paths. SFT uses full batches after a seeded shuffle. The final partial batch is omitted. For exchange the supervised and group RL action formats use patch-local IDs. For lines the first 559 rounds sample strict-jammed trajectories from `sft/`, then use `repair_cycles/` through round 874. The portable run uses the final dimension-18 evaluation schedule. The historical evaluation settings at rounds 420, 470, 559, 599, 676 and 765 are preserved separately under `probes/history/`. They change comparisons and runtime. Online rollouts are sampled again during training. Only the final two rotating slots per rank survived in these geometry runs.

Monitor `tail -f runs/gram-rl/metrics.jsonl`. Check `groups/complete`, `groups/informative`, `samples/policy_examples`, `teacher/selected_actions` and `update*/optimizer_steps`. Inspect `checkpoint.json`, `adapter/` and `probes/` separately. To continue your own interrupted RL run, use the same output, base, SFT, data, settings and scratch path with a higher absolute round limit. Use `latest.pt` only from a trusted run. Historical `training_state/` archives retain Adam moments and trainable tensors. Machine paths have been normalized. The original runtime and reference identity checks still apply, so moving these archives into a fresh run directory is not a supported automatic resume. Use the exported adapters for inference and the [new-problem walkthrough](new-problem.md) for custom training.

## Additional data

[Regenerate the kissing inputs](../examples/gemma4_kissing/README.md) from `gemma4_kissing/sources/` and the exchange stocks. For lines, `prepare_jammed_data.py` takes `old-data/`, `corpus/equiangular_lines.jsonl` and `sources/papers/witnesses.jsonl`. `prepare_repair_cycles.py` takes the first teacher bank and the round-540 probe manifest. Preserve the source splits and use fresh destinations. The `extensions/` archives are optional data for new experiments. See the [source and reuse notes](https://huggingface.co/datasets/rl-bandit-lab/extremal/blob/publication-review-20261213/SOURCES.md). Never include downloaded payloads in a GitHub contribution.
