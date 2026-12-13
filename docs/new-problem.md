# Train a policy for a new problem

Use the [two-checkout setup](inference.md#install-both-packages). Keep running commands from the parent of both repositories. A Sidon set is a small example of a new problem. The goal is to choose as many integers in `1..n` as possible with distinct unordered pair sums, including equal summands.

## Prepare a verified teacher

Read [the verifier and collection guide](https://github.com/seanmamasde/extremal/blob/publication-review-20261213/docs/new-problem.md) for finding sources, checking rights and creating splits. Run its [record example](https://github.com/seanmamasde/extremal/blob/publication-review-20261213/docs/new-problem.md#4-exchange-records-with-llmcosolver) once to create `data/sidon.jsonl`, or use the same single record below in a fresh directory. The [Sidon problem](../examples/add_problem.py) registers `sidon_demo` and builds a finite pool. The [training script](../examples/train_sidon.py) uses the public `Trainer` API. The generic `train --problem` command has predefined episode recipes for the three built-in tasks. An external plugin needs its own teacher conversion.

```bash
mkdir -p data
python - <<'PY'
import json
from pathlib import Path
path = Path('data/sidon.jsonl')
if not path.exists():
    with path.open('x') as out:
        print(json.dumps(dict(schema='extremal.witness.v1', problem='sidon_demo',
                              parameters={'n': 8}, solution=[1, 2, 5, 7], objective=4,
                              source='worked example')), file=out)
PY
python llmcosolver/examples/add_problem.py
python llmcosolver/examples/train_sidon.py --data data/sidon.jsonl --inspect
```

The first command runs a small search and verifies the best set. The second reports a file hash, row count, action count and held-out size. The example should give one row and four teacher actions. A set member v corresponds to ID `v-1` in this particular pool. The program checks each prefix before encoding its action. Every training instance must have `1 <= n < 20`. Evaluation uses n = 20. A single row is an integration check and cannot demonstrate generalization.

## Train and monitor

Install the [model dependencies](inference.md#model-setup) and set `BASE` to a local, trusted pretrained model directory. Use a GPU allocation sized for the model. Start with one round in a fresh output directory.

```bash
python llmcosolver/examples/train_sidon.py --data data/sidon.jsonl --model "$BASE" \
  --rounds 1 --out runs/sidon-train
```

The example uses a short search with two children, eight expansion calls and a 24-turn path. Each round performs a policy update when there are eligible on-policy tokens, followed by an expert imitation update. `Trainer` saves the trainable tensors, optimizer, configuration and data identity to `latest.pt`. The finished run exports `adapter/` separately. An optimizer file cannot be passed to `--adapter`.

```bash
tail -n 1 runs/sidon-train/metrics.jsonl
```

Check `round`, `samples.policy_examples`, `samples.nonzero_advantages`, `updates[].optimizer_steps`, `updates[].imitation_tokens` and `search[].best_objective`. Zero policy examples can indicate invalid JSON, too little matched search effort or no eligible siblings. Inspect the prompts and legal actions before increasing the budget. A completed imitation update alone does not establish an RL gain. Use `tail -f` during a longer run and stop the viewer with Ctrl-C.

## Infer and check a held-out instance

The CLI imports `make_environment` from the example. That import registers the verifier. Keep the same base and load the exported adapter. Compare to the same search command without `--adapter`, keeping seeds and budgets fixed.

```bash
export PYTHONPATH="$PWD/llmcosolver/examples${PYTHONPATH:+:$PYTHONPATH}"
llmcosolver search --factory add_problem:make_environment --model "$BASE" \
  --adapter runs/sidon-train/adapter --context 2048 --new-tokens 32 --horizon 24 \
  --children 2 --expansions 8 --seed 17 --trace-dir runs/sidon-trees --output runs/sidon.json
python - <<'PY'
import json
from add_problem import Sidon
p = Sidon(20)
r = json.load(open('runs/sidon.json'))['summary']
assert p.verify(r['solution']) and p.objective(r['solution']) == r['best_objective']
print(r['solution'], r['best_objective'], r['stop_reason'])
PY
INDEX=$(python -c 'import json; print(json.load(open("runs/sidon.json"))["trace"]["index"])')
python -m llmcosolver.inspect_search_trace "$INDEX" --environment-factory add_problem:make_environment
```

Record any synthetic actions exposed by the generic search. For a model-only comparison use the Python API with `SearchConfig(force_kinds=())` for both arms. The teacher example disables forced kinds during training.

## Adapt the example

Replace the problem, pool and teacher conversion together. Keep the environment in `extremal` and the prompt, policy, traces and learning loop in `llmcosolver`. For a non-hereditary task implement an explicit environment and test `clone`, `key`, `step`, STOP and truncation. Keep mathematical feasibility independent of proposed moves. Sample only training rows and verify a separate validation split. Never assign fabricated behavior probabilities to demonstrations or heuristic actions. Save the tokenizer, frozen base revision, verification version, seed, split manifest and hashes with every adapter.

For a custom resume driver instantiate the same model, optimizer and `Trainer`, then call `trainer.load(path)` on a trusted matching checkpoint. Check `trainer.data_state` against the current manifest before taking another step. The short example deliberately starts fresh. The built-in recipes have their own [resume command](witness_training.md). See [contributing](../CONTRIBUTING.md) for packaging a result.
