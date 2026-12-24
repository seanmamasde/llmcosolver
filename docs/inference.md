# Run a search and check the answer

Choose [Salem-Spencer sets](#salem-spencer-sets), [kissing numbers](#kissing-numbers) or [equiangular lines](#equiangular-lines). The three CPU examples can run together. For model inference, download only the files for the problem you chose. An agent should also read [AGENTS.md](../AGENTS.md).

## Install both packages

Use Python 3.12 on Linux. Run all commands on this page from the **parent of the two checkouts**, in the same shell. Use an allocated compute host for builds, training or large runs. Use an account with access to the repositories. If GitHub asks for authentication, run `gh auth login` and `gh auth setup-git` first.

```bash
export REV=main
git clone --branch "$REV" https://github.com/seanmamasde/extremal.git extremal
git clone --branch "$REV" https://github.com/seanmamasde/llmcosolver.git llmcosolver
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e './extremal[data]' -e ./llmcosolver
export PYTHONPATH="$PWD/extremal:$PWD/llmcosolver${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import extremal, llmcosolver; print(extremal.__file__, llmcosolver.__file__)'
mkdir -p runs assets
```

The printed paths should point into these checkouts. Give every subsequent run its own output path. `extremal` owns the mathematical test. `llmcosolver` owns model calls, budgets, tree traversal and logs.

## CPU check

These small deterministic controls use `greedy`. They require no credentials after checkout. Run any subset of the three commands.

```bash
llmcosolver search --problem salem_spencer --n 25 --policy greedy \
  --expansions 16 --children 3 --horizon 24 --seed 17 --output runs/sets.json
llmcosolver search --problem kissing_number --dimension 4 --mode gram --max-points 24 \
  --policy greedy --expansions 16 --children 3 --horizon 24 --seed 17 --output runs/kissing.json
llmcosolver search --problem equiangular_lines --dimension 3 --mode seidel --alpha 1/3 \
  --max-lines 8 --policy greedy --expansions 16 --children 3 --horizon 24 --seed 17 \
  --trace-dir runs/line-traces --output runs/lines.json
```

Each file contains `summary`, `nodes` and an optional `trace` pointer. `summary.solution` is the best witness. `initial_objective` and `best_objective` measure size. `calls`, the numeric `summary.nodes`, `max_depth` and `stop_reason` describe the search. A top-level `nodes` array describes the branches. A stop due to budget only describes this run.

```bash
python - <<'PY'
import json
from pathlib import Path
from extremal import get_problem
cases = [('sets', 'salem_spencer', dict(n=25)),
         ('kissing', 'kissing_number', dict(dimension=4)),
         ('lines', 'equiangular_lines', dict(dimension=3, alpha='1/3'))]
for stem, name, params in cases:
    path = Path('runs', stem + '.json')
    if not path.exists():
        continue
    result = json.loads(path.read_text())['summary']
    problem = get_problem(name, **params)
    witness = result['solution']
    assert problem.verify(witness) and problem.objective(witness) == result['best_objective']
    print(stem, result['best_objective'], result['stop_reason'])
PY
```

On the small examples the observed sizes were 10, 9 and 4, respectively. The line example fixes the cosine to 1/3. To replay the recorded line tree, run the following after the third command. Replay reconstructs edges and checks recorded scores. An independent model rescore requires the original weights, tokenization, batching and runtime.

```bash
INDEX=$(python -c 'import json; print(json.load(open("runs/lines.json"))["trace"]["index"])')
python -m llmcosolver.inspect_search_trace "$INDEX" --environment-factory llmcosolver.cli:environment_from_root
```

## Download data

Sign in with an account that has read access to the private `rl-bandit-lab` [dataset](https://huggingface.co/datasets/rl-bandit-lab/extremal/tree/publication-review-20261213) and the [SSSet](https://huggingface.co/rl-bandit-lab/gemma4_ssset/tree/publication-review-20261213), [kissing](https://huggingface.co/rl-bandit-lab/gemma4_kissing/tree/publication-review-20261213) or [line adapters](https://huggingface.co/rl-bandit-lab/gemma4_equiangular/tree/publication-review-20261213) you need. Use the pinned review revisions below. On a 401 or 403 check `hf auth whoami`, organization membership, token permissions and the revision. Keep credentials outside config files and Git.

```bash
hf auth login
export EXTREMAL_DATA_DIR="$PWD/data"
hf download rl-bandit-lab/extremal salem_spencer.parquet kissing_number.parquet equiangular_lines.parquet \
  --repo-type dataset --revision 161882f083ca37b65a8cd8ee2f5bccd79b3e46f5 --local-dir "$EXTREMAL_DATA_DIR"
python - <<'PY'
from extremal import load_witnesses
for name in ('salem_spencer', 'kissing_number', 'equiangular_lines'):
    row = next(load_witnesses(name, verify=True))
    print(name, row['parameters'], row['objective'], row['global_status'])
PY
```

You may omit unused filenames and their corresponding loop entries. This verifies one witness per table. The [verifier guide](https://github.com/seanmamasde/extremal/blob/main/docs/verification.md) covers checking the full corpus. The CPU controls use built-in environments. Downloading a table does not silently change a search root.

## Model setup

Use a CUDA host with enough RAM and VRAM for the model and the requested context. Download the pinned **pretrained** Gemma base once. Its weights alone are about 52 GB. Check the upstream terms and available storage. The optional evaluator for lines also needs vLLM and space for a merged reference. Use the matched [GPU requirements](../examples/gemma4_equiangular/requirements-gpu.txt) for that route on a CUDA 13-compatible host.

```bash
python -m pip install -e './llmcosolver[train]' 'transformers>=5'
export BASE="$PWD/assets/gemma"
hf download google/gemma-4-26B-A4B --revision 24548b62aa021d562695c04aaf7758a1ea47990b --local-dir "$BASE"
```

For the line evaluator, install its pinned requirements in a separate environment or use its pinned versions from the outset. The shared base download can be reused.

Each policy uses its own action format. Merge the matching supervised adapter into the pinned pretrained base before applying a single RL adapter. Keep separate reference directories for Salem-Spencer, Gram columns, patch exchange and line signs. [Training and extension guide](geometry.md)

## Salem-Spencer sets

The [single-GPU example](../examples/gemma4_ssset/infer.py) uses a menu of legal edits. Choose `n` from 2 through 116. The initial set comes from the primary table for `n-1`.

```bash
hf download rl-bandit-lab/gemma4_ssset \
  sft/adapter_config.json sft/adapter_model.safetensors \
  sft/tokenizer.json sft/tokenizer_config.json sft/chat_template.jinja \
  rl/checkpoint-910/adapter_config.json rl/checkpoint-910/adapter_model.safetensors \
  --revision fbac53d0ec82b09fb9c4c120ac360983d41bd7d5 --local-dir assets/ssset
python llmcosolver/examples/gemma4_ssset/infer.py --base "$BASE" --adapters assets/ssset \
  --checkpoint 910 --n 9 --expansions 8 --seed 17 --out runs/ssset-model.json
```

This short evaluation uses menu IDs and disables synthetic additions and removals. The [historical distributed protocol](../examples/gemma4_ssset/README.md) has different sampling and timing. Never compare two checkpoints without reporting these settings. The separate `--input` command minimizes width at fixed cardinality. It expects a different decoder.

## Kissing numbers

Start with [the released kissing model](https://huggingface.co/rl-bandit-lab/gemma4_kissing/tree/publication-review-20261213). The [geometry walkthrough](geometry.md) covers downloading the Gram and exchange adapters, replaying the saved cases, inference with the correct SFT merge, and training. Use Gram round 700 for the archived low-dimensional evaluation and exchange round 48 for patch decisions. The latest available rounds are 733 and 49 respectively.

The optional baseline below uses the untuned local base with a different grammar. It generates an entire Gram row at once. Each reduced rational entry may contain up to 512 characters, including the sign and slash. The whole row must fit the configured token budget. An untuned base may emit invalid actions. Only pass `--adapter` here for your own compatible full-row policy.

```bash
llmcosolver search --problem kissing_number --mode gram --dimension 3 --max-points 12 \
  --model "$BASE" --new-tokens 128 --context 4096 --children 2 --expansions 8 --horizon 24 \
  --seed 17 --output runs/kissing-model.json --trace-dir runs/kissing-traces
python - <<'PY'
import json
from extremal import get_problem
r = json.load(open('runs/kissing-model.json'))['summary']
p = get_problem('kissing_number', dimension=3)
assert p.verify(r['solution']) and p.objective(r['solution']) == r['best_objective']
print(r['best_objective'], r['stop_reason'])
PY
```

For training data, the [kissing example](../examples/gemma4_kissing/README.md) replays the supplied Gram repair demonstrations. Its offline teacher grammar is distinct from the full-row baseline above. For your own exact coordinate pool, see [repair and action budgets](search.md).

## Equiangular lines

For whole-line ADD and REMOVE menus in dimensions 55 through 68, see the [coordinate guide](../examples/gemma4_equiangular/COORDINATES.md). It includes the 344 to 348 example, per-dimension inputs and a separate coordinate adapter. The sign policy below uses a different action space.

Use the [release manifest](../examples/gemma4_equiangular/release.json). The `code` field records historical experiment commits. The `data` and `models` pins select the matching lab releases. `download` fetches the full evaluation bundle, including the archived training state. The evaluator checks file hashes and does not load the optimizer. The following command verifies the 52 fixed held-out cases from 26 unique roots on CPU.

```bash
python -m pip install -r llmcosolver/examples/gemma4_equiangular/requirements-gpu.txt
python -m llmcosolver.equiangular_eval download --release llmcosolver/examples/gemma4_equiangular/release.json --out assets/eql
python -m llmcosolver.equiangular_eval verify --models assets/eql/models --data assets/eql/data/gemma4_equiangular --cohorts ood
```

On the compute host choose a fresh local staging directory under `/tmp` with at least 120 GiB free. `prepare` reconstructs the BF16 reference with the FP32 SFT adapter. `run` loads checkpoint 625 on that reference. The full suite is substantially more expensive than the CPU check.

```bash
STAGE=$(mktemp -d /tmp/eql.XXXXXXXX)
python -m llmcosolver.equiangular_eval prepare --base "$BASE" --models assets/eql/models --local-root "$STAGE"
python -m llmcosolver.equiangular_eval run --model "$STAGE/merged_sft" --models assets/eql/models \
  --data assets/eql/data/gemma4_equiangular --checkpoint 625 --cohorts ood \
  --cache "$STAGE/cache" --out runs/eql-625
```

Inspect `runs/eql-625/manifest.json` for cases and budgets, `probes/` for saved results and traces, and `finished.json` for completion and aggregate metrics. Compare each `best_size` with its `initial_size` and separately with its `global_lower`. Keep incomplete cases visible. A fixed-angle search establishes feasibility at that angle only.

## Equiangular certificates

If you already downloaded the evaluation bundle, skip the two downloads below. For a new run set `RESULTS=runs/eql-625/probes/slot0.json` in place of the archived path. The master manifest supplies the exact dimension and angle for each case.

```bash
hf download rl-bandit-lab/gemma4_equiangular eval_results/round-625.json \
  --revision 03436fe36a636516b68f97355510108d2cd7be24 --local-dir assets/eql/models
hf download rl-bandit-lab/extremal gemma4_equiangular/probes/master.json --repo-type dataset \
  --revision 161882f083ca37b65a8cd8ee2f5bccd79b3e46f5 --local-dir assets/eql/data
RESULTS=assets/eql/models/eval_results/round-625.json
python - "$RESULTS" <<'PY'
import json, sys
from extremal import get_problem
master = json.load(open('assets/eql/data/gemma4_equiangular/probes/master.json'))
cases = {c['id']: c for c in master['cases'] if c['cohort'] == 'ood'}
rows = [r for r in json.load(open(sys.argv[1]))['results'] if r['cohort'] == 'ood']
assert len(rows) == len(cases) and {r['id'] for r in rows} == set(cases)
verified = improved = above_bound = 0
for row in rows:
    if not row['complete']:
        continue
    case = cases[row['id']]
    problem = get_problem('equiangular_lines', **case['root']['parameters'])
    assert problem.verify(row['solution'])
    size = problem.objective(row['solution'])
    assert size == row['best_size']
    verified += 1
    improved += size > case['initial_size']
    above_bound += size > case['global_lower']
print(verified, len(rows) - verified, improved, above_bound)
PY
```

Expect `52 0 8 0` for the archived held-out cases. The four counts are verified results, incomplete cases, gains over the starting size and gains over the historical published bound. The 20 frontier cases in the archive form a separate comparison. See [how to contribute results](../CONTRIBUTING.md).
