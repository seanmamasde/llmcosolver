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
  --model "$BASE_MODEL" --data "$EXTREMAL_DATA_DIR/gemma4_ssset/rules" --out outputs/sft
torchrun --standalone --nproc_per_node=8 -m gemma4_ssset rl \
  --model outputs/sft/merged --fresh \
  --roots "$EXTREMAL_DATA_DIR/gemma4_ssset/roots/train.parquet" \
  --repair "$EXTREMAL_DATA_DIR/gemma4_ssset/repairs/train.parquet" --output outputs/rl
```

Use `gemma4-ssset eval --help` for evaluation options. Checkpoint, output and
seed paths must point to your own files. The published
[adapters](https://huggingface.co/seanmamasde/gemma4_ssset) are separate from
the dataset; merge the SFT adapter into the pinned raw base before using RL adapters.
