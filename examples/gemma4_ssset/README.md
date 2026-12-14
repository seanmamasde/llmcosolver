# Gemma4 Salem-Spencer example

The `budget-best-v1` experiment uses rule SFT, online tree-search RL and a
separate expert imitation update. See [the protocol](../../docs/ssset.md) and
[dataset schemas and regeneration](DATASETS.md).

For single-GPU inference, see the [menu example](../../docs/inference.md#salem-spencer-sets). For the older eight-shard evaluation, obtain a merged SFT model, an RL adapter, and a seed JSON object with a `sets` list of valid predecessor sets. Read [the protocol](../../docs/ssset.md) before comparing runs.

## Setup

With sibling `extremal` and `llmcosolver` checkouts, from this directory:

```sh
python -m pip install -e '../../../extremal[data]' -e ../.. -e .
python -m gemma4_ssset --help
```

For GPU runs use Python 3.12, a CUDA 13-compatible host and
`python -m pip install -r requirements-gpu.txt`. The Torch/vLLM versions are a
matched pair. The historical CUDA 12.9 runs used a different backend; recheck
model logprobs and adapter compatibility before continuing an experiment.
Load trusted local models and checkpoints only: the Accelerate sharded-index
[advisory](https://github.com/advisories/GHSA-4j2p-28q2-5m79) has no confirmed patched release.

## Training

Follow [the download instructions](DATASETS.md) and set `EXTREMAL_DATA_DIR` to
`$DATA`. Set `BASE_MODEL` to a trusted local base model. Run the following
commands inside a GPU allocation.

```sh
torchrun --standalone --nproc_per_node=8 -m gemma4_ssset sft \
  --model "$BASE_MODEL" --data "$EXTREMAL_DATA_DIR/gemma4_ssset/rules" --max_steps 32 --out outputs/sft
torchrun --standalone --nproc_per_node=8 -m gemma4_ssset rl \
  --model outputs/sft/merged --fresh \
  --roots "$EXTREMAL_DATA_DIR/gemma4_ssset/roots/train.parquet" \
  --repair "$EXTREMAL_DATA_DIR/gemma4_ssset/repairs/train.parquet" --output outputs/rl --steps 1060
```

Use `gemma4-ssset eval --help` for evaluation options. Checkpoint, output and
seed paths must point to your own files. The published
[adapters](https://huggingface.co/rl-bandit-lab/gemma4_ssset/tree/publication-review-20261213) are separate from
the dataset. Merge the SFT adapter into the pinned raw base before using RL adapters.

## Resume a published checkpoint

Run from this directory with the [base model and data](../../docs/inference.md) staged in absolute paths. Set `BASE_MODEL` to the pinned raw base. The Hub contains steps 200, 449, 910 and 1060. The recorded SSSet SFT adapter is BF16. Use the archived SFT weights to recover the historical reference. A fresh training run with the current FP32 training code can differ.

```bash
export M="$PWD/../../../assets/ssset"
export STEP=1060
hf download rl-bandit-lab/gemma4_ssset --revision 2e68b1a8949dc7ec6525fcb3c8f98819180876cd --local-dir "$M"
(cd "$M" && sha256sum -c SHA256SUMS)
REF=$(mktemp -d /tmp/ssset.XXXXXXXX)
python infer.py --base "$BASE_MODEL" --adapters "$M" --merge-out "$REF/merged"
mkdir "$REF/state"
cp "$M/training_state/checkpoint-$STEP/"{train_step.json,optimizer.pt} "$REF/state/"
ln -s "$M/rl/checkpoint-$STEP" "$REF/state/lora_adapter"
torchrun --standalone --nproc_per_node=8 -m gemma4_ssset rl \
  --model "$REF/merged" --resume-from "$REF/state" --steps "$((STEP+1))" \
  --roots "$EXTREMAL_DATA_DIR/gemma4_ssset/roots/train.parquet" \
  --repair "$EXTREMAL_DATA_DIR/gemma4_ssset/repairs/train.parquet" --output outputs/continued
```

Use a trusted snapshot and a GPU host with enough local storage for the merged base. The command requests one additional training step. Inspect `outputs/continued/metrics.jsonl` and `outputs/continued/resume_state/train_step.json`. The difficulty moving average restarts. For timed evaluation use `gemma4_ssset/evaluation/910-n145/seed.json`, its `settings.json` target list and `gemma4_ssset/evaluation/bridges/` as the predecessor inputs. The `original/` directory preserves the earlier rule tables, ungrouped source sets, frontier roots and the expert bank before and after retiming. Use the released `repairs/train.parquet` for the 192-turn run.
