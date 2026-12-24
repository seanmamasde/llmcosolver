# Coordinate search in dimensions 55-68

Use `--dimension 68 --extension` for the **344 to 348** experiment. Use `--dimension 68` for a search starting at **378**. The two inputs have different supports and metrics. The Taylor system has a different angle as well.

## Starting systems

| Ambient dimension | Lines | Rank | Absolute cosine | Input |
| --- | ---: | ---: | ---: | --- |
| 55 | 344 | 43 | 1/7 | [d55.npz](witnesses/d55.npz) |
| 56 | 344 | 43 | 1/7 | [d56.npz](witnesses/d56.npz) |
| 57 | 344 | 43 | 1/7 | [d57.npz](witnesses/d57.npz) |
| 58 | 344 | 43 | 1/7 | [d58.npz](witnesses/d58.npz) |
| 59 | 344 | 43 | 1/7 | [d59.npz](witnesses/d59.npz) |
| 60 | 344 | 43 | 1/7 | [d60.npz](witnesses/d60.npz) |
| 61 | 344 | 43 | 1/7 | [d61.npz](witnesses/d61.npz) |
| 62 | 344 | 43 | 1/7 | [d62.npz](witnesses/d62.npz) |
| 63 | 344 | 43 | 1/7 | [d63.npz](witnesses/d63.npz) |
| 64 | 344 | 43 | 1/7 | [d64.npz](witnesses/d64.npz) |
| 65 | 344 | 43 | 1/7 | [d65.npz](witnesses/d65.npz) |
| 66 | 344 | 43 | 1/7 | [d66.npz](witnesses/d66.npz) |
| 67 | 364 | 67 | 1/9 | [d67.npz](witnesses/d67.npz) |
| 68 | 378 | 68 | 1/9 | [d68.npz](witnesses/d68.npz) |
| 68, extension only | 344 | 68 | 1/9 | [d68-parent.npz](witnesses/d68-parent.npz) |

The first twelve inputs embed one [Taylor system](https://arxiv.org/abs/1801.04502). The unused axes allow lifts. Group these inputs together for data splits. The rank-67 example is the section of the rank-68 [plane construction](https://github.com/seanmamasde/extremal/blob/b4e20a5d5efbd600b2782d60e85fbd12621a4df1/extremal/problems/equiangular_lines/README.md#plane-construction) with the last coordinate zero. These are available starting sizes. The [results table](README.md#construction-results) counts gains over historical comparisons separately.

## CPU check and extension

Install both Python 3.12 packages using the [setup guide](../../docs/inference.md#install-both-packages). The verifier checkout used here is `b4e20a5d5efbd600b2782d60e85fbd12621a4df1`. Run the following commands from the **llmcosolver checkout** with the environment active. Each `--out` must be a new directory.

```bash
export PYTHONPATH="$PWD:$PWD/../extremal${PYTHONPATH:+:$PYTHONPATH}"
E=examples/gemma4_equiangular
python "$E/coordinate_search.py" --dimension 68 --extension --mode greedy --out runs/eql-greedy
python "$E/coordinate_search.py" --dimension 55 --mode check --out runs/eql-check55
python "$E/coordinate_search.py" --dimension 67 --mode check --out runs/eql-check67
python "$E/coordinate_search.py" --dimension 68 --mode check --out runs/eql-check68
```

The deterministic extension check starts from `d68-parent.npz` alone. It generates 64 legal additions and 86 alternatives requiring removals. Greedy ADD reaches 348, rank 68, with all 60,378 pairs checked. The [348-line example](witnesses/d68-extension.npz) is a separate certificate. A search can return different lines. A 348-line outcome stays below the 378-line construction.

[coordinate_inputs.py](coordinate_inputs.py) can regenerate the input directory, using the included 68D plane files as seeds. The default checked-in inputs are also available in the [Hub dataset](https://huggingface.co/datasets/rl-bandit-lab/extremal/tree/161882f083ca37b65a8cd8ee2f5bccd79b3e46f5/extensions/equiangular_lines/coordinates). Use `--inputs PATH` to choose an input directory. Preserve the supplied metric, as coordinate width can exceed rank.

```bash
python "$E/coordinate_inputs.py" runs/eql-inputs
python "$E/verify_witness.py" runs/eql-inputs/*.npz
```

## Run the model

Use the [coordinate/tune72 adapter](https://huggingface.co/rl-bandit-lab/gemma4_equiangular/tree/03436fe36a636516b68f97355510108d2cd7be24/coordinate/tune72) directly on the [raw Gemma 4 26B A4B base](https://huggingface.co/google/gemma-4-26B-A4B/tree/24548b62aa021d562695c04aaf7758a1ea47990b). This is a single FP32 LoRA on a BF16 base. It uses the A-L menu grammar and needs no prior adapter merge. The sign-by-sign JSON policy has its own [instructions](README.md#sign-construction-and-repair). `BlockPolicy` here supplies a shared letter scorer. The runner checks both coordinate adapter files before loading weights.

On a compatible CUDA host install [the GPU dependencies](requirements-gpu.txt) in a compatible environment. Use an account with access to the lab model. If the base is already present, set `GEMMA_BASE` to that snapshot and skip its download.

```bash
E=examples/gemma4_equiangular
export GEMMA_BASE="$PWD/assets/gemma4-base"
export TUNE72="$PWD/assets/eql/coordinate/tune72"
hf download google/gemma-4-26B-A4B --revision 24548b62aa021d562695c04aaf7758a1ea47990b --local-dir "$GEMMA_BASE"
hf download rl-bandit-lab/gemma4_equiangular --revision 03436fe36a636516b68f97355510108d2cd7be24 --include 'coordinate/tune72/*' --local-dir assets/eql
python "$E/coordinate_search.py" --dimension 68 --extension --mode model \
  --base "$GEMMA_BASE" --adapter "$TUNE72" --seed 681414 \
  --horizon 128 --batch-size 64 --expansions 4096 --seconds 1200 --out runs/eql-344
```

The [Slurm template](coordinates.sbatch) uses the same defaults. Submit from the checkout after exporting both paths. Set your site's account and partition as needed. Choose a smaller batch when memory is limited. Changing the batch can change the tree.

```bash
sbatch examples/gemma4_equiangular/coordinates.sbatch --dimension 68 --extension
```

For ordinary search, omit `--extension` and choose any dimension from 55 to 68. Each model call ranks one menu of up to 12 legal actions. The search covers all root actions, expands up to 12 siblings and charges one turn for each ADD, REMOVE or STOP. The context limit is 4,096 tokens. `pool.json.gz` stores the seeded finite bank and selected IDs. Model mode also records `events.jsonl.gz`. Each run writes `result.json` with the best coordinates, rank, metric, angle and search settings. The separate `witness.npz` contains only the integer coordinate certificate. Check it with `python examples/gemma4_equiangular/verify_witness.py runs/eql-greedy/witness.npz` from the solver checkout. See [NPZ export](../../docs/geometry.md#export-a-witness) to convert an earlier result. Keep the other run outputs in your working directory.

## Candidate scope

[coordinate_candidates.py](coordinate_candidates.py) builds a fresh finite bank for each seed. The ordinary route uses sign perturbations, signed quartets, sign masks in the binary kernel of sampled product constraints and equal-norm lifts. Taylor lifts use three spare coordinates. Plane lifts use the weighted coordinate system and keep the final coordinate zero at dimension 67. The specialized extension route uses the repeated columns of each eight-line block, balanced cuts, exact covers and additional sign changes. That construction requires the indicated 68D parent. All routes use `extremal.Pool` for legality and the exact verifier for the final system. A finite bank can miss useful directions. The examples make no claim of a new record or a model advantage.
