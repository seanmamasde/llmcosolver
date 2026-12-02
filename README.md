# llmcosolver

**Budgeted LLM tree search and action-token learning over `extremal` environments.**

Problem mathematics belongs in the companion [`extremal`](https://github.com/seanmamasde/extremal) package.
This package supplies search, policy adapters, and learning. Models and datasets
stay outside Git.

Extract the matching training archive outside both checkouts. Set
`EXTREMAL_DATA_DIR` to its top-level `training-data` directory; its three primary
Parquet tables can then be read with `extremal.load_witnesses`. See
[datasets](docs/datasets.md) for the split and replay conventions.

For the common primary-witness workflow, see [witness-driven training](docs/witness_training.md).
`llmcosolver train --problem NAME --config CONFIG --inspect` checks the selected
data, grammar and budgets before loading a model.

## Install and run on CPU

```bash
pip install -e ../extremal -e '.[dev]'
llmcosolver search --problem salem_spencer --n 25 --expansions 64
llmcosolver search --problem kissing_number --dimension 4 --expansions 32
llmcosolver search --problem equiangular_lines --mode seidel \
  --dimension 3 --alpha '1/3' --max-lines 8 --expansions 32
python examples/add_problem.py
pytest -q
```

The built-in coordinate demos are integrity examples, not difficult benchmarks.
Use a collected pool specification for nontrivial selection/repair:

```bash
llmcosolver search --pool /path/to/pools/POOL_ID.json.gz --expansions 960
llmcosolver validate-data /path/to/dataset
```

## Small API

```python
from extremal import make_env
from llmcosolver import RandomPolicy, SearchConfig, search

env = make_env(n=50, horizon=192)
env.reset(seed=17)
result = search(env, RandomPolicy(), SearchConfig(expansions=960), seed=17)
assert env.domain.problem.verify(result.solution)
print(result.summary())
```

One `Proposal` carries an encoded action, response text, origin, and, for neural
samples, the exact prompt/action token IDs and behavior logprobs.
`RandomPolicy`, `GreedyPolicy`, and `CallablePolicy` support immediate CPU/API
experiments. They do **not** fabricate neural logprobs for PPO.

### Extend to another problem

1. Register a strict mathematical `Problem` in extremal and supply an explicit
   hereditary `Pool`, or define a new construction grammar/environment.
2. The environment provides `clone`, `key`, `mask`, `step`, `info`, `limit_budget`,
   `messages`, `parse_action`, `action_dict`, `best_solution`, and immutable state
   exposing `remaining`/`terminated`.
3. Pass it to the same `search` or `Trainer`. No trainer edits are needed.

`examples/add_problem.py` demonstrates this with a Sidon-set problem. Custom CLI
factories can be loaded with `--factory mylab:make_environment`; the callable
receives `seed` and `horizon`. Treat problem/pool objects as immutable: clones
share their geometry and retain independent episode state/RNG.

## Search semantics

Defaults map to the original research configuration:

| Original | API | Default |
|---|---|---:|
| H | `horizon` |192|
| L | `lookahead` |80|
| K | `children` |8|
| E | `expansions` |960|
| R | `resamples` |2|

- UCB selection, bounded lookahead/resampling, exhaustion backtracking and a hard
  node budget. The action horizon is reflected in observations.
- Best-seen root/internal witnesses, not just leaves; actual objective gain plus
  a small efficiency bonus on positive gains. No greedy-completion reward.
- Max backup separates path-prefix credit from shared continuation values.
  Transpositions use complete environment keys; visits remain path-local.
- Genuine policy siblings yield centered/std-normalized advantages.
  Synthetic exploration edges can receive positive weighted imitation only.
- `result.trace()` exposes nodes, parent/canonical links, actions, sample origin and
  credit; `deadline=` bounds wall-clock work between proposal calls.

The generic API uses stable pool IDs, complete environment keys and sequential
per-tree policy requests. The separate `llmcosolver.ssset` profile preserves the
menu-index `budget-best-v1` protocol, batched vLLM requests, SFT/RL losses and
LoRA/Adam checkpoint format. See [docs/ssset.md](docs/ssset.md).

The [Gemma4 experiment example](examples/gemma4_ssset/README.md) provides SFT,
RL, and evaluation commands with local model/data/checkpoint paths.

## Local neural policies and training

```bash
pip install -e '.[train]'
llmcosolver search --pool /path/to/pool.json.gz --model /path/to/local/base \
  --adapter /path/to/lora_adapter --context 8192
```

`load_lora` supports ordinary causal LMs and Gemma4 conditional generation, retaining
the original sorted expert-dispatch optimization. Trainable adapters are FP32;
GPU base/forward use BF16. No weights are downloaded unless explicitly requested.
Gemma4 needs a Transformers version with its native implementation.

`TransformersPolicy` uses temperature1/full-support sampling and preserves the
model's EOS/end-of-turn IDs. `VllmPolicy` wraps a caller-owned engine; training with
it requires an adapter synchronization callback. For co-located training, enable
vLLM sleep mode and `manage_sleep=True`: the adapter is exported before wake,
training CUDA cache is released, and the engine is parked before optimization.
Pass model-specific additional stop IDs where needed. Prompt overflow is reported,
not silently truncated through the state/action boundary.

```python
from llmcosolver.backends import TransformersPolicy
from llmcosolver.models import load_lora
from llmcosolver.training import Trainer
import torch

model, tokenizer = load_lora('/path/to/local/base')
optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=3e-6)
trainer = Trainer(model, optimizer, TransformersPolicy(model, tokenizer), tokenizer=tokenizer)
# metrics = trainer.step(root_environments, experts=verified_expert_examples)
```

`examples/train.py` is a complete local-model example, including dataset sharding,
stream-cursor resume, optional plugin registration and checkpoints:

```bash
python examples/train.py --model /path/to/base --dataset /path/to/dataset \
  --output outputs/pilot --rounds 100
# Within an allocation:
torchrun --standalone --nproc_per_node=8 examples/train.py \
  --model /path/to/base --dataset /path/to/dataset --output outputs/pilot
```

The default loop performs2 RL updates and1 expert IL update. PPO uses asymmetric
clipping and k3 KL to a frozen reference; imitation is a separate objective.
Normalization is over global action-token counts. Distributed operation uses
explicit gradient SUM, supports empty/ragged ranks and preserves `grad=None` for
globally-unused parameters. Do not wrap the model in DDP as well.

Checkpoints contain trainable weights, Adam state, round/configuration, PEFT
configuration/scaling and caller data state. Keep the frozen base artifact fixed;
an external KL model requires a stable reference revision/content ID. No full
base-model copies are saved. The example resumes its global stream position;
keep the dataset and sharding configuration fixed across resume.

## Exact training data

```bash
python scripts/collect_geometry.py --problem kissing_number --dimensions 3 4 6 8 \
  --out datasets/kissing --instances 16 --episodes 32
python scripts/collect_geometry.py --problem equiangular_lines --dimensions 4 5 \
  --require-jammed --out datasets/lines-hard --instances 16 --episodes 32
```

The collector uses exact construction/metric-Householder pools and verified
improving teacher witnesses. Output is bounded by time, disk budget and free-space
floor. `data.repair_record` provides the same IL contract for
any new hereditary pool. Replay data is always off-policy imitation, never PPO.

References distinguish global, fixed-angle and pool optima. Construction-lineage
splits are made before augmentation; shared small subconfigurations can remain.
See [`docs/datasets.md`](docs/datasets.md) for the actual pilot counts and limitations.

## Layout and validation

- `api/search/policies`:generic budgeted search and proposal contract.
- `backends/models/moe`:optional local-model integration.
- `learning/training`:action-token objectives, optimizer loop and resume.
- `data/pools`:verified trajectories and optional geometric benchmark generation.

Tests cover all three problems, Seidel search, budgets/transpositions, invalid
proposals, token alignment, real two-process CPU normalization, unused AdamW
parameters, adapter scaling/cursor resume, model EOS handling and expert-dispatch
gradients. Full-size neural GPU training of the generic API has not been benchmarked.

Version 0.1.0.
