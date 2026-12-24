# Search conventions

Start with the [runnable examples](inference.md). The CLI's JSON file contains `summary`, an array of `nodes`, and a pointer to any saved `trace`. Standard output prints the summary fields directly. The winner can occur at the root or an internal node. A later removal cannot erase that witness.

## Budgets

`--horizon` limits charged turns on a path. `--lookahead` limits one focus window by both turns and inference calls. `--children` limits fresh siblings per expansion before any configured forced actions. `--expansions` limits calls for the entire tree. `SearchConfig` also exposes `max_nodes`, `resamples` and `overgenerate` in Python. The generic command defaults to 64 calls. The Python configuration defaults to 960 calls. Both have a 12,288-node default. Record the effective settings, seed and stop reason with a result.

`TreeSearch` uses UCB selection, bounded resampling and max backup. Transpositions share continuation values while visits and prefix rewards remain path-local. Only sampled actions with real token log probabilities enter policy loss. Heuristics and teachers are separate. `--trace-dir` keeps complete traces even without improvement. The [trace inspector](../llmcosolver/inspect_search_trace.py) checks saved decisions, prompts and legal transitions.

## Coordinate repair

Use a `Pool.to_spec()` document with a `selected` list of stable IDs. Each selected item is removable. The exact pair mask and, for lines, an exact span check govern additions. A pool describes one finite domain. Include any fixed exterior explicitly if it must be verified.

```bash
python - <<'PY'
import json
from extremal import Pool
from extremal.constructions import kissing
p, vectors = kissing(4)
spec = Pool(p, vectors).to_spec()
spec['selected'] = list(range(20))
with open('runs/d4-pool.json', 'x') as out:
    json.dump(spec, out)
PY
llmcosolver search --mode repair --pool runs/d4-pool.json --policy greedy --children 3 \
  --horizon 12 --expansions 12 --seed 17 --output runs/repair.json
```

The small pool includes an entire known configuration. It tests the interface. For discoveries, track exactly how alternatives were generated and which IDs were initially selected. In a pool of m items, `0..m-1` adds, `m..2m-1` removes and `2m` stops. `--jitter 8` adds seeded kissing directions at setup. Quadratic directions use two coefficient blocks and a positive nonsquare `radicand`.

With a compatible next-letter checkpoint the repair policy scores at most twelve legal menu entries. Default v2 handles supplied frontiers. `--coordinated-repair` uses v5 to reserve an exchange slot. `--exchange-repair` uses v6 raw top-k after screening blockers and disallows a supplied frontier. The published EQL sign adapter uses a different grammar. The separate [streaming engine](../llmcosolver/long_search.py) accepts an explicit candidate generator, timer, scorer and event sink. It can score every root action on disjoint pages. Deeper menus and retained branches are sampled.

### Streaming exchanges and early stopping

For a fresh `RepairEnv`, pass `progress=Progress(env, seconds=window)` to `long_search.run` using [`llmcosolver.long_exchange.Progress`](../llmcosolver/long_exchange.py). This enables both `SWAP` proposals and adaptive stopping. Omit `progress` for ordinary single-edit menus. The pool must be geometric with no additional rank constraint. Start with the first `n` items selected and preserve their IDs as the generator appends candidates. Candidate groups are sampled, so exhaustion does not prove optimality.

A `SWAP` is one scored decision. Removing two items and adding three spends five turns of `horizon` at one level of `depth`. For a pool of size `m`, action `2*m+1+i` refers to `swaps[i]` in the expansion event. Each chosen exchange records the primitive `edits` in order. With `full_root=True`, the pages cover all legal single actions and proposed exchanges exactly once, subject to the run budgets.

The first completed window sets the discovery rate for distinct patterns of up to three original blockers. A window is quiet if that rate falls to at most 20% of the first rate and there is no increase in best size, restorable size or substitution peaks. After two consecutive quiet windows, the engine can stop with `stop_reason='stagnation'` once the queued root branches have been visited. The event sink receives `progress` records between batches. `restored` estimates the size after adding all currently free original items, even if the remaining budget is smaller. Only the executed edits contribute to the returned best witness.

Optionally, set `pool.focus_items` to a set of candidate IDs to prioritize. The menu labels the count of these additions as `outside`. Two experimental controls are off by default. `pool.progress_items` restricts which new items count toward substitution peaks. `progress.swap_penalty(env, edits)` can reduce the queue priority of a size-neutral exchange. Neither changes model scores, rewards or the edit budget.

## Fixed cardinality

`llmcosolver search --problem salem_spencer --input SET.json` minimizes the inclusive width `max(x)-min(x)+1` at fixed size. Supply a list or an object with a `root` list. `--credits` counts primitive edits across branches. `best_width`, `width_gain` and `best_path_edits` describe the returned set. See [the specialized profile](ssset.md) for this separate protocol.
