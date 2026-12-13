# Budget-best-v1 profile

`llmcosolver.ssset` preserves the menu-index Salem-Spencer protocol for existing
LoRA/Adam checkpoints. Incremental AP feasibility lives in
`extremal.problems.salem_spencer.state`. The historical state/action/prompt
adapters and feature policy live in `llmcosolver.ssset.domain`.

## Entry points

- `python -m llmcosolver.ssset.data.rules --out data/rules`: one-move rule data.
- `python -m llmcosolver.ssset.train.rules_sft --help`: rule SFT and merged base.
- `python -m llmcosolver.ssset.train.cli --help`: 8-rank RL preset.
- `python -m llmcosolver.ssset.eval.cli --help`: 8-shard timed evaluation.

Install the optional `ssset` and `vllm` dependencies in a compatible GPU environment.
Model, roots, repair bank and checkpoint paths are explicit arguments.
For a first run see [single-GPU inference](inference.md#salem-spencer-sets).

The historical `ssset.eval.results publish` command writes to the target model's
`main` branch. The refinement driver and coverage runs configured with `hf_repo`
can invoke it automatically. For a review use the local inference example and
[submit a separate Hub pull request](../CONTRIBUTING.md#hugging-face-review).

## Protocol

- H=192, L=80, K=8, E=960, R=2, 24 raw proposals, max backup, UCB=0.4.
- Cardinality gain plus 0.25 efficiency bonus on positive gains.
- Temperature=1, top_p=1, top_k=-1, 24 output tokens, 4096-token context.
- Global roots=32, microbatch=4/rank, learning rate=3e-6.
- Two RL updates followed by one separate IL update on the same Adam optimizer.
- PPO clipping=0.2/0.30, KL=0.02, tree imitation=0.1, at most 256 RL examples/rank.
- Expert IL uses 64 actions/rank, coefficient=1, KL=0, advantage=0.
- BF16 base/forward, FP32 trainable adapters and Adam moments.
- Training caps both menus at 32 displayed rows. Evaluation displays all REMOVE
  rows while retaining ADD cap32. IDs always refer to the full sorted menus.
- SFT learns action JSON and first EOS. RL scores action tokens only.
- Node-local vLLM pools use one engine/rank, 8 GiB KV cache and 0.55 utilization.

## Checkpoints and evaluation

`--resume-from` takes a directory containing `train_step.json`, `optimizer.pt`
and `lora_adapter/`. It reads that checkpoint directly; subsequent saves go to
the new output directory. The format and parameter names are preserved.
Difficulty EMA is reinitialized on resume, as specified by this protocol.
Probes run before updates, so a probe logged at round s evaluates policy s-1.

Evaluation uses four trees per shard per batch, deterministic request seeds,
sequential seed propagation, CPU augmentation and prior results for skipped n.
Each target runs its full time window even if its reference is reached early.
Generation traces, complete trees and 120-second live snapshots are compressed.
An accepted allocation-tail window is reported separately as partial.

The generic `search`/`Trainer` API has different prompts, stable pool IDs and state
keys. Use this profile when compatibility with menu-index checkpoints is required.

## Fixed-cardinality width repair

This is a separate policy contract. Given a JSON list of integer coordinates (or
`{"root": [...]}`), keep exactly the input cardinality and minimize
`max(points) - min(points) + 1`. The original coordinates are preserved. Use a
width-trained Gemma adapter, not the historical cardinality-only JSON decoder:

```sh
python -m llmcosolver.ssset.width_cli --base /local/base --adapter /local/width-adapter \
  --input root.json --output new-result.json
```

Pass `--heuristic` instead of the two model paths for the deterministic closure-first
control. The solver retains its starting witness if no improvement is found.
`best`, `width`, `path` and `states` describe the returned exact-k witness, while
`trace` includes temporary underfilled states. The coordinate checksum uses a compact
JSON array plus one LF. The default tree uses at most 25 expanded states, ten edits
per path, beam three, three children, the original interval, and a deficit at most
three. This is a bounded forward repair search, not an optimality certificate.

`width_data` mines interleaved one-point repairs. Reserve construction families and
seeds before mining; reject a trajectory if **any** state, including its unlabeled
terminal, matches a held-out start after translation, reflection or dilation. The
one-token policy is trained with supervised cross-entropy on the legal letter menu.
Expert scores are never PPO data. Changing the SFT bank on resume requires an
explicit curriculum transition that records both data hashes, the source adapter
hash and the admission evidence; the Adam and sampler states are restored.

For a new private SFT run, invoke `python -m llmcosolver.ssset.width_lm --base BASE
--adapter ORIGINAL_LORA --config run.json`. Set `data` (teacher JSONL), `heldout_files`
(all reserved root JSONLs), a new `out` directory, `seed`, `lr`, `batch`, `until`
(absolute optimizer step) and `save` (checkpoint step list). Add `resume` pointing to
a checkpoint to restore both its weights and optimizer; keep `--adapter` pointing to
the original parent for the lineage check.

### Block displacement and primitive repair

`gemma4-ssset blocks --base BASE --adapter BLOCK_ADAPTER --input root.json --output new.json`
runs the joint policy. Its `seat` token specifies a cut rank, the side to move,
whether to reflect that side, and an inward displacement in the supplied coordinates.
The solver tests cross-block progressions exactly, with a bounded deletion-cover
search when sites conflict. The next policy call can choose another placement,
remove a point, or insert a legally available point. Only an exact-cardinality
witness can shorten the reported inclusive width. `path` supplies the individual
physical edits, `trace` supplies charged branches, and `solver` counts the screened
placements and cover nodes. `--credits` limits all applied primitive edits across
the tree; moving an arm costs the symmetric difference between the two states.
`--depth`, `--windows`, `--offsets`, `--cover-nodes`, `--expansions` and `--branch`
independently limit search. Use `--geometry-only` for deterministic tree scoring,
and `--primitive-only` for the one-point ablation.

`--reconstruct-policy` offers up to three **restore** actions. Each combines an
ordinary removal or block displacement with an insertion already verified in the
one-fill mask. The trace records the intermediate set, inserted coordinate, both
physical legs and their full cost. `--reconstruct` uses the same menu and gives
priority to a strict exact-k improvement or a legal one-insertion finish. The raw
model logits and the source of each priority are logged separately. `--edge-rebuild`
also permits two checked endpoint removals and two insertions, with an explicit
pair/probe budget and trace. All modes take only the supplied integer set and
return an exact-k witness in its coordinate system.

The reconstruction modes run the domain menu through `llmcosolver.search.TreeSearch`
by default. `--shared-search` also selects it for the original menu; `--profile-tree`
explicitly selects the historical block-profile traversal. `--control-walk` runs a
non-tree greedy displacement-and-closure walk with the selected menu and costs.
The shared engine records all native proposals, transition costs, path-local visits,
transpositions, incumbent updates and model scores, including failed searches. `--trace-dir` sets
the private journal path. `--lookahead` is measured in physical edits; reconstruction
defaults to 16. `--path-edits` sets the physical path budget separately from
`--credits`, which charges edits across all siblings. The result includes the
journal index and the lossless geometry screen for each expanded state. The
non-tree displacement-and-closure walk used in comparisons is `repair_control.displacement_walk`.

### Prospective donor choice

`gemma4-ssset donors --base BASE --adapter BLOCK_ADAPTER --input case.json --budget budget.json --output new.json`
uses the joint language model to choose two alternatives before any mixed-arm
placement is screened. The input includes `id`, `family`, `wave`, `root`, and a
list of `options`. Each option supplies sorted `coordinates` of equal cardinality
and initial width, `initial_cut`, `left_rank`, `right_rank`, `right_reflect` and a
stable `root_shape`. The donor score uses the two isolated spans, outer-ray
occupancies, guaranteed separated width and physical switch cost. The subsequent
block tree uses the chosen geometry. Pass `--geometry-only` for the matched
reference. `--budget` specifies `windows`, `offsets`, `cover_nodes`, `depth`,
`expansions`, `branch`, and `floor`. Each donor receives `4*k + 32` physical
credits, including the initial switch. The intersection of consecutive states must
have at least `floor` elements to guarantee that every primitive prefix retains
that cardinality. Results include the choices, charged edges and exact-k witnesses.
