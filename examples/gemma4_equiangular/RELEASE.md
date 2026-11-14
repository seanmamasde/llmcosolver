# Published EQL checkpoints and evaluation handoff

This is the strict-jammed Gemma4 EQL experiment, with fresh SFT followed by RL
and the repeated-repair curriculum. The completed training run ended at round632
and Adam step1716. Its last evaluated checkpoints are600 and625. Checkpoint632
is available for the next evaluation; its performance has not yet been measured.

Like the Salem-Spencer release, GitHub contains the implementation and commands,
Hugging Face contains data and adapters, and the raw upstream model is downloaded
separately. `release.json` pins immutable Hugging Face revisions.

## Clone and download

Run these commands from a new parent directory, using Python3.12. The matching
`eql-eval-20261115` tags pin the code as well as the Hub artifacts:

First request access on the existing
[dataset page](https://huggingface.co/datasets/seanmamasde/extremal) and have the
repository owner approve it. This dataset uses a manual access gate. Log in with
your own read token from that approved account; the model repository is ungated.

```bash
git clone --branch eql-eval-20261115 https://github.com/seanmamasde/extremal.git
git clone --branch eql-eval-20261115 https://github.com/seanmamasde/llmcosolver.git
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install './extremal[data]' './llmcosolver[eql]'
hf auth login
python -m llmcosolver.equiangular_eval download \
  --release llmcosolver/examples/gemma4_equiangular/release.json \
  --out artifacts/eql
python -m llmcosolver.equiangular_eval verify \
  --models artifacts/eql/models \
  --data artifacts/eql/data/gemma4_equiangular --cohorts ood
```

The CPU verification checks artifact SHA256s, exact feasibility and strict
jamming of every selected root. The default fixed OOD bank is26 geometries,
two seeds each:32/10/10 attempts in d18/19/20. No training state is loaded.
Use the regular installation shown above when running from the parent directory;
an editable install can be shadowed by the outer clone directories of the same names.

Dataset: https://huggingface.co/datasets/seanmamasde/extremal

Adapters: https://huggingface.co/seanmamasde/gemma4_equiangular

## Rebuild the frozen SFT reference

Use a CUDA12.9 environment matching `requirements-gpu.txt`. The historical
reference used8 H200 GPUs, one worker per GPU. A single H200 also runs the
evaluator with fewer concurrent cases. The current backend keeps both the HF
model and a vLLM engine on each GPU; do not assume it fits an80GB GPU.

```bash
python -m pip install -r llmcosolver/examples/gemma4_equiangular/requirements-gpu.txt
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('google/gemma-4-26B-A4B',
    revision='24548b62aa021d562695c04aaf7758a1ea47990b',
    local_dir='models/gemma-4-26B-A4B')
PY
python -m llmcosolver.equiangular_eval prepare \
  --base models/gemma-4-26B-A4B --models artifacts/eql/models \
  --local-root /tmp/eql-reference
```

Prepare performs the same CPU merge as training: load the raw base in BF16,
load the SFT adapter in FP32, then use PEFT safe_merge. Both the SFT and RL
adapters in this release are FP32; this differs from the SSSET SFT adapter.
The merged reference is written under node-local `/tmp`; staging requires
120GiB free scratch and sufficient host RAM for the model. Run prepare once
on each evaluation node. Never apply the RL adapter directly to the raw base.

The stage manifest checks the base revision, tokenizer, SFT weights and config.
Its local reference ID changes when paths change. Numerical backends can also
change low-order merge/inference bits; matching seeds is not a bitwise replay
guarantee across machines. Preserve the pinned software, precision and budgets.

## Evaluate the latest checkpoint

Inside an allocated GPU job, from the same parent directory:

```bash
torchrun --standalone --nproc_per_node=8 -m llmcosolver.equiangular_eval run \
  --models artifacts/eql/models --data artifacts/eql/data/gemma4_equiangular \
  --model /tmp/eql-reference/merged_sft --checkpoint 632 --cohorts ood \
  --out outputs/eql-632-fixed --cache /tmp/eql-eval-632
```

Use `--nproc_per_node=1` for one GPU. Use an independent output and cache path
for each concurrent experiment. Output must be a new directory; historical
results are never overwritten. To compare weights, repeat with checkpoint580,
600 or625 while keeping the cohorts, frontier slot and worker count fixed.

The fixed OOD cases always receive2048 expansion calls,8 proposals/call,
resamples4 and32768 nodes. All use the192 charged-turn path budget,96-line
capacity,8192-token context and32-token generations. There is no evaluation
walltime cap and no stop at a local target or published record. Reserve enough
allocation time and output disk for the full run; the original52-case trace
archives alone were about7.3GB compressed per checkpoint. A killed attempt
retains written traces; this entry point starts a new attempt rather than
resuming an in-tree execution stack.

Add `--cohorts ood ood_frontier --frontier-slot 0` for the extra20 frontier
attempts. Slots0..3 rotate only the added d18/d20 starts; the original52 OOD
cases stay fixed. Slot0 matches the round600 frontier, slot1 matches625.
Use `--cohorts train validation ood ood_frontier` for the120-case full suite;
train/validation keep1024 calls. Changing cohorts or slots does not change the
per-case protocols of retained cases. Results record those protocol hashes.

Every attempt saves complete compressed trees, prompts, generations, source
snapshots, adapter identity and per-rank results under `probes/traces/`.
`finished.json` is written only after all ranks finish and aggregate successfully.
Neither this entry point nor its preflight constructs an optimizer.

To share a completed evaluation using an account with repository write access:

```bash
hf upload seanmamasde/gemma4_equiangular \
  outputs/eql-632-fixed/probes/latest.json eval_results/YOUR_RUN/summary.json
```

Also retain or publish the corresponding immutable `results.json`, manifest and
full traces if another researcher needs case-level replay. Use a unique run path.

## Interpret results

Primary OOD success is
`probe_ood_fixed/published_lower_bound_improvement_fraction`: exceed57/72/90
in d18/19/20, meaning at least58/73/91. The roots' historical `target_size` and
jammed-improvement metrics describe local repair, not a published-bound advance.
Report the original fixed bank separately from frontier starts.

Published compact results include rounds580/600/625 and the frozen580 control
under the latest search protocol. Round625 has8/52 local repairs and no new
lower bound. It has one cardinality win,50 ties and one loss against600. The
full historical traces are retained in the original research archive; these
compact HF result files do not claim to include them.

## Data and checkpoint layout

- `equiangular_lines.parquet`:4411 exact primary witness records, compatible
  with `extremal.load_witnesses`.
- `gemma4_equiangular/sft/`: the original strict-jammed train/validation action
  JSONL/gzip, trajectory banks, Parquet views and checksummed generation manifests.
  SFT completed4558 updates on145882 training examples, dropping the final26
  examples outside the last full global batch. Validation has15704 actions.
- `gemma4_equiangular/repair_cycles/`: the latest train-only staged repair bank,
  geometry-disjoint validation and OOD roots. Expert actions are not PPO data.
- `gemma4_equiangular/probes/`: master168-case manifest and the exact round600
  and625 subsets. The master contains every frontier rotation slot.
- `gemma4_equiangular/frontier/`:20666 independently exact-verified solver starts,
  selected probe roots and generation metadata. They are evaluation-only.
- Model `sft/` and `rl/checkpoint-{580,600,625,632}/`: PEFT adapters/tokenizers.
- Model `training_state/checkpoint-632.pt`: optional full final adapter/Adam
  state. This is an optimizer-resume artifact, not an evaluation requirement.
  A training restart must explicitly preserve/rebind its model/data identities;
  the historical launcher paths inside that state are provenance, not portable
  paths to execute on another machine.

SFT Parquet keeps `messages` as a native message list and serializes other
structured fields as JSON strings. Trajectory Parquet exposes dimension/source
metadata and the lossless `trajectory_json`. The native gzip files preserve
the exact records and ordering expected by the original training code. Historical
paths in generation manifests are provenance only. See each release.json for
file sizes and SHA256s; no runtime depends on those old directories.
