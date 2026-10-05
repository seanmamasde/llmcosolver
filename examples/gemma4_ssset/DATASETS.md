# Offline training datasets

The published data lives in
[seanmamasde/extremal](https://huggingface.co/datasets/seanmamasde/extremal).
`generate_data.py` is this example's CPU generation entry point; the reusable
implementation is `llmcosolver.ssset.data.training`.

## Download or regenerate

From `examples/gemma4_ssset`, install the sibling packages and the CPU data extra:

```bash
python -m pip install -e ../../../extremal -e ../.. -e '.[data]'
git xet install
git clone git@hf.co:datasets/seanmamasde/extremal data/hf
python generate_data.py \
  --witnesses data/hf/salem_spencer.parquet \
  --exclusions data/hf/gemma4_ssset/repair_exclusions.parquet \
  --out data/generated --workers 4
```

The installed equivalent is `python -m gemma4_ssset data` with the same arguments.
Generation needs Python 3.12, the two project packages and PyArrow; it does not load
a model. Choose a new output directory. The generator preserves witness ordering,
uses deterministic seeds, and validates every expert action by replay. Worker count
does not change the generated records.

The input witness file is the public grouped `n/solutions` Parquet. The legacy
flat `n/elements` representation is also supported. The exclusion input is a small
public reference table; it fixes the historical expert bank's filtering decisions.
It can alternatively be supplied as the original probe-manifest JSON, whose host
metadata is discarded. Indexed exclusions must match the regenerated root states.

## Published configurations

All paths below are relative to the HF dataset repository.

| HF configuration | Split | File | Records |
|---|---|---|---:|
| `salem_spencer` (default) | `train` | `salem_spencer.parquet` | 115 grouped instances / 32,275 sets |
| `gemma4_ssset_rules` | `train` | `gemma4_ssset/rules/train.parquet` | 1,536 single-action examples |
| `gemma4_ssset_rules` | `validation` | `gemma4_ssset/rules/val.parquet` | 192 single-action examples |
| `gemma4_ssset_roots` | `train` | `gemma4_ssset/roots/train.parquet` | 179,208 starting states |
| `gemma4_ssset_repairs` | `train` | `gemma4_ssset/repairs/train.parquet` | 1,568 trajectories / 25,148 actions |
| `gemma4_ssset_repair_exclusions` | `reference` | `gemma4_ssset/repair_exclusions.parquet` | 64 probe roots / 63 symmetry orbits |

```python
from datasets import load_dataset

rules = load_dataset("seanmamasde/extremal", "gemma4_ssset_rules", split="train")
roots = load_dataset("seanmamasde/extremal", "gemma4_ssset_roots", split="train")
repairs = load_dataset("seanmamasde/extremal", "gemma4_ssset_repairs", split="train")
```

Generation writes these same relative subpaths under `--out`, plus a
`manifest.json` containing recipe parameters and counts. Defaults reproduce the
historical offline data. Changing seeds, n ranges, limits or exclusions defines a
different dataset. Preserve source row order when reproducing the historical root
indices and seeded expert selection.

## What each record means

### Rule SFT

Fields: `n`, `state`, `turns_remaining`, `demonstrated_kind`, and `messages`.
Messages contain system/user prompts followed by one assistant action JSON.
States are randomly generated legal sets; optimal witnesses are not used to
choose the demonstrated action. ADD, REMOVE and DONE each have 512 training and
64 validation examples. Training n values are 5..120 excluding multiples of 8;
validation uses those multiples. Seeds are 20260913 and 20260913 + 10000000.

These are the full generated pools. The released SFT adapter stopped after
32 updates and actually saw 256 unique training examples, with a 96-example
validation gate. Pool size is not a claim that every row trained that adapter.

### Frontier RL roots

For each target n=5..120, select the largest k<n with `r3(k)=r3(n)-1`. Use every
stored optimal witness of k, crossed with shifts `0..n-k`. The recipe uses 19,942
source witnesses at 27 frontier k values. Every root has a cardinality gap of 1;
4,010 have an immediately legal ADD and 175,198 are jammed and require repair.
For example, n=120 uses the 29-element witnesses at k=113, shifted by 0..7.

Fields: `n`, `state`, `optimal_size`, `seed_size`, `len`, `cls`,
`required_removals`, `remaining_gap`, `shift`, `source_k`, `has_add`.
`required_removals=-1` means unknown for jammed roots. Row position is the
`root_index` referenced by repair trajectories. These are augmented starting-state
rows, not 179,208 independent optimal GT sets or a log of every sampled RL root.

### Expert repairs

Fields: `n`, `root_index`, `initial`, `target`, `horizon`, `moves`.
Each move contains `messages`, action JSON in `action`, the integer `value`,
the current `state`, and `remaining` turns. Only the budget observation is retimed
to 192; states, action IDs, target witnesses and trajectory order are preserved.

For each n, candidates are shuffled with seed `20260915+n`. Target witnesses of
the required size are translated/reflected into the interval. The closest target
by symmetric difference supplies REMOVE-extra then ADD-missing demonstrations.
At most 16 trajectories per n are retained after symmetry deduplication, exclusion
and the original action-budget checks (at most 40 moves). A repair is shortest to
its selected target, not necessarily to any possible optimum.

These are off-policy expert examples for imitation loss. They are not PPO samples
and have no fabricated behavior log-probabilities. The original JSONL bank and the
published trajectory Parquet are both accepted by `RepairReplay`, with identical
trajectory/action sampling. The historical sampler chooses n, then a trajectory,
then an action; flattening the file and sampling actions uniformly changes it.

The 64 exclusion rows contain `n`, `state`, `root_index`, and `cohort`
(`original_probe` or `n_balanced`). Their 63 translation/reflection orbits are
excluded only from the expert bank. They were present in the RL root pool and
do not define an independent held-out RL test split.

## Use the downloaded files for training

In a configured GPU environment, the dataset arguments are:

```bash
torchrun --standalone --nproc_per_node=8 -m gemma4_ssset sft \
  --model artifacts/models/gemma-4-26B-A4B \
  --data data/hf/gemma4_ssset/rules --out outputs/sft

torchrun --standalone --nproc_per_node=8 -m gemma4_ssset rl \
  --model outputs/sft/merged \
  --roots data/hf/gemma4_ssset/roots/train.parquet \
  --repair data/hf/gemma4_ssset/repairs/train.parquet \
  --fresh --output outputs/rl
```

Replace `data/hf/gemma4_ssset` with `data/generated` to use regenerated files.
Actual training also generates online tree-search trajectories from the current
policy. Those dynamic rollouts are not an offline dataset generated by this script.
