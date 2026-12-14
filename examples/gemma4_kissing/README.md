# Gemma 4 for kissing numbers

[Download, verify, train and run inference](../../docs/geometry.md) · [Model](https://huggingface.co/rl-bandit-lab/gemma4_kissing/tree/publication-review-20261213) · [Inputs](https://huggingface.co/datasets/rl-bandit-lab/extremal/tree/publication-review-20261213/gemma4_kissing)

## Two independent policies

The first model learns to add and remove points encoded by rational Gram columns in dimensions 1 through 3. It uses a fixed basis with Gram matrix B. Given two inner-product columns y and z, their inner product is `y^T B^-1 z`. A finite menu suggests columns. The exact environment accepts compatible reduced columns with denominators through 65,536. The held-out dimension-4 target is 24. The four dimension-5 roots each start at 40.

The separate `exchange/` model works in a finite patch. PLACE evicts its blockers, DROP removes a direction and STOP ends the path. Training dimensions are 3, 4, 6, 7, 9, 10, 13, 14 and 15. Validation uses 5, 8 and 16. The transfer stock uses 32 through 35. Counts include a fixed exterior. Check the full construction before claiming a global result.

## Replay and regenerate

From the solver checkout, point `K` to the downloaded `gemma4_kissing` folder and run `python -m pip install -e '.[eql]'` for the graph dependency. The exchange generator imports the [Python clique solver](../../solvers/clique.py). The two packaged training sets already contain the final teacher rows. Run generation only on an allocated compute host. Use a new path each time.

```bash
export K="$EXTREMAL_DATA_DIR/gemma4_kissing"
python examples/gemma4_kissing/verify_training.py "$K"
python examples/gemma4_kissing/prepare.py --source "$K/sources/kissing_number.jsonl.gz" \
  --bounds "$K/cohn_bounds.json" --workers 2 --out ../runs/gram-teachers
python examples/gemma4_kissing/exchange_data.py --source "$K/sources/kissing_number.jsonl.gz" \
  --workers 2 --out ../runs/exchange-teachers
python examples/gemma4_kissing/exchange_cases.py "$K/exchange/codes" ../runs/cases.json --count 8
```

`verify_training.py` compares all serialized supervised Gram examples to exact trajectory replays. Compare regenerated JSON after decompression because gzip headers can differ. The local clique search can vary with the runtime. The historical exchange case bank has 64 cases. Only 8 of them are selected for the fixed transfer evaluation. The 6 validation probes use separate examples.

## Restore a complete transfer witness

The `exchange verify` and `exchange infer` commands perform this check for transfer cases. For a transfer case in the original `cases_v1.json`, match the case ID, `stock_sha256` and patch ID to the saved result. The `released` indices refer to the original explicit stock. `exchange_cases.materialize(code, case, env)` restores the unmodified exterior plus selected patch directions. Use `extremal.problems.kissing_number.layers.load_layers` and `verify_layers` for these signed-layer stocks. Retain the exact input, full solution and computed size. A successful recovery can merely restore the starting construction. [Contribution checklist](../../CONTRIBUTING.md)
