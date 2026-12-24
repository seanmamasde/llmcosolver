# Kissing numbers

[All three problems](../../README.md#construction-results) · [Read and check a witness](witnesses/README.md) · [Checksums](witnesses/SHA256SUMS) · [Gemma 4 policies](#two-independent-policies)

## Construction results

Each linked count opens the numerical witness for that dimension. For unit vectors the largest **signed** inner product between distinct vectors must be at most 1/2. More points give a stronger lower bound. The earlier column preserves the comparison used when the result was recorded. A witness establishes feasibility, with no guarantee of optimality or priority.

### Dimensions covered by Cohn

The comparisons use the lower bounds recorded from [Henry Cohn's table](https://cohn.mit.edu/kissing-numbers/) on the dates shown. Cite the [MIT archive](https://dspace.mit.edu/handle/1721.1/153312) for the table. See [sources and notices](witnesses/SOURCES.md) for the construction references.

| Dimension | Earlier | Points and witness | Gain | Comparison date |
| ---: | ---: | ---: | ---: | --- |
| 25 | 197,595 | [197,600](witnesses/d25.npz) | +5 | 24 Dec 2026 |
| 32 | 352,992 | [353,024](witnesses/d32.npz) | +32 | 14 Dec 2026 |
| 33 | 375,484 | [375,736](witnesses/d33.npz) | +252 | 24 Dec 2026 |
| 34 | 403,960 | [404,216](witnesses/d34.npz) | +256 | 24 Dec 2026 |
| 35 | 456,236 | [456,344](witnesses/d35.npz) | +108 | 24 Dec 2026 |
| 36 | 536,664 | [537,496](witnesses/d36.npz) | +832 | 24 Dec 2026 |
| 37 | 593,512 | [594,440](witnesses/d37.npz) | +928 | 24 Dec 2026 |
| 38 | 681,864 | [685,512](witnesses/d38.npz) | +3,648 | 24 Dec 2026 |
| 39 | 834,464 | [840,980](witnesses/d39.npz) | +6,516 | 24 Dec 2026 |
| 40 | 1,205,680 | [1,212,400](witnesses/d40.npz) | +6,720 | 24 Dec 2026 |
| 41 | 1,460,066 | [1,460,070](witnesses/d41.npz) | +4 | 14 Dec 2026 |

Cohn cites [A. Kravatskiy](https://github.com/alexlegeartis/KissingNumbers) for 32 and 41, and [P. Carder](https://doi.org/10.5281/zenodo.25144720) for 39.

### Dimensions 49-59

Cohn's table ends at 48. The final two columns use [Kravatskiy's results at commit 503be79](https://github.com/alexlegeartis/KissingNumbers/blob/503be7909b8fbc948c4c4d1db8b5f3afd015ee9c/README.md#results-and-construction-history), checked on 14 December 2026. All eleven counts exceed that source. Earlier comparisons sometimes incorporated stronger deductions, so both differences are shown. For example, retaining a single tail line of the earlier 50D construction gives 52,431,661 in 49D.

Each dimension file uses the [shared P48p shell](witnesses/p48.npz). Download both files and follow the [reconstruction instructions](witnesses/README.md#dimensions-49-59).

| Dimension | Earlier | This work and witness | Gain then | Kravatskiy | Difference |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 49 | 52,431,661 | [52,432,344](witnesses/d49.npz) | +683 | 52,431,658 | +686 |
| 50 | 52,462,983 | [52,464,245](witnesses/d50.npz) | +1,262 | 52,462,983 | +1,262 |
| 51 | 52,509,966 | [52,512,473](witnesses/d51.npz) | +2,507 | 52,509,956 | +2,517 |
| 52 | 52,603,843 | [52,608,839](witnesses/d52.npz) | +4,996 | 52,603,839 | +5,000 |
| 53 | 52,728,825 | [52,737,088](witnesses/d53.npz) | +8,263 | 52,728,778 | +8,310 |
| 54 | 52,978,119 | [53,001,789](witnesses/d54.npz) | +23,670 | 52,978,100 | +23,689 |
| 55 | 53,396,089 | [53,436,866](witnesses/d55.npz) | +40,777 | 53,396,038 | +40,828 |
| 56 | 54,268,095 | [54,342,652](witnesses/d56.npz) | +74,557 | 54,267,873 | +74,779 |
| 57 | 54,767,288 | [54,860,051](witnesses/d57.npz) | +92,763 | 54,766,981 | +93,070 |
| 58 | 56,282,293 | [56,422,636](witnesses/d58.npz) | +140,343 | 56,281,695 | +140,941 |
| 59 | 56,969,856 | [57,127,570](witnesses/d59.npz) | +157,714 | 56,969,166 | +158,404 |

## Gemma 4 for kissing numbers

The following instructions cover the training and evaluation examples. The construction tables above include separate research runs. Their witnesses can be checked without loading Gemma.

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

## Export a certificate

Use [`--witness PATH.npz`](../../docs/geometry.md#export-a-witness) with `gram infer` or `exchange infer`. This exports the best complete point set in the integer coordinate format. For transfer, the patch and the fixed exterior must both be available. The [standalone checker](verify_points.py) verifies the exported directions and reports their count.

## Local exchanges on a coordinate file

Use [the coordinate exchange example](../../docs/geometry.md#local-exchanges-on-explicit-points) to release a small group of rows from an integer NPZ and supply new directions. Wide coordinates and unequal row norms are supported. The model sees local candidate IDs and blocker counts. The fixed exterior stays in the full result.

## Restore a complete transfer witness

The `exchange verify` and `exchange infer` commands perform this check for transfer cases. For a transfer case in the original `cases_v1.json`, match the case ID, `stock_sha256` and patch ID to the saved result. The `released` indices refer to the original explicit stock. `exchange_cases.materialize(code, case, env)` restores the unmodified exterior plus selected patch directions. Use `extremal.problems.kissing_number.layers.load_layers` and `verify_layers` for these signed-layer stocks. Retain the exact input, full solution and computed size. A successful recovery can merely restore the starting construction. [Contribution checklist](../../CONTRIBUTING.md)
