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
