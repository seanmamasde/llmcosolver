# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false
"""Accelerate training loop. Pin rank-local CUDA before importing torch."""

from __future__ import annotations

from .bootstrap import _bootstrap_rank_local_cuda_for_vllm, _vllm_truthy

_bootstrap_rank_local_cuda_for_vllm()

import os
import random
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
from accelerate import (
    Accelerator,
    DistributedDataParallelKwargs,
    InitProcessGroupKwargs,
)
from accelerate.utils import gather_object

import llmcosolver.ssset.train.policy.model as policy
from llmcosolver.ssset.config import (
    DistConfig,
    LossConfig,
    RewardConfig,
    RolloutConfig,
    TrainConfig,
    TreeConfig,
    require_mars_backup,
)
from extremal.problems.salem_spencer.search.env import TreeEnvState
from extremal.problems.salem_spencer.search.solver import greedy_fill
from llmcosolver.ssset.train.batch import UpdateContext, build_flat_batch, update_policy
from llmcosolver.ssset.train.checkpointing import (
    CheckpointContext,
    _save_adapter_pretrained,
    enable_universal_load,
    load_resume_state,
    load_universal_resume_state,
    merge_and_save_hf,
    save_resume_state,
    save_universal_resume_state,
)
from llmcosolver.ssset.train.logging import (
    TreeRunLogger,
    aggregate_root_metrics,
    config_dict,
    summarize_rollouts,
    tree_content_samples,
    tree_full_dump,
)
from llmcosolver.ssset.train.runtime import (
    RuntimeConfig,
    configure_deepspeed_micro_batch,
)
from llmcosolver.ssset.train.tree.search import (
    MoveSample,
    TreeNode,
    best_seen_node,
    rollout_tree,
    rollout_trees_batched,
)

from .roots import (
    RootMeta,
    _curriculum_active_indices,
    _per_class_delta_ratio,
    _root_difficulty_gap,
    _select_probe_indices,
    _signal_prior,
    _weighted_root_draw,
    load_roots,
    load_roots_with_meta,
)

__all__ = [
    "RootMeta",
    "RuntimeConfig",
    "TreeGrpoTrainer",
    "load_roots",
    "load_roots_with_meta",
    "main",
]


class TreeGrpoTrainer:
    """Roll out UCB trees, update the LoRA policy with masked GRPO, and save checkpoints."""

    def __init__(
        self,
        *,
        train_cfg: TrainConfig,
        tree_cfg: TreeConfig,
        rollout_cfg: RolloutConfig,
        loss_cfg: LossConfig,
        runtime_cfg: RuntimeConfig,
        dist_cfg: DistConfig | None = None,
        reward_cfg: RewardConfig | None = None,
    ) -> None:
        self.train_cfg = train_cfg
        self.tree_cfg = tree_cfg
        self.rollout_cfg = rollout_cfg
        self.loss_cfg = loss_cfg
        self.runtime_cfg = runtime_cfg
        self.dist_cfg = dist_cfg or DistConfig()
        self.reward_cfg = reward_cfg or RewardConfig()
        if _vllm_truthy(os.environ.get("TG_ASYNC_ROLLOUT")):
            raise ValueError(
                "Async rollouts are disabled: stale-policy token log-probabilities are not retained."
            )
        require_mars_backup(self.tree_cfg)
        self._rho0 = float(self.reward_cfg.rho0)
        self._rho0_ema_decay = 0.9
        _set_global_seed(runtime_cfg.seed)
        print(
            f"[init] pid={os.getpid()} rank={os.environ.get('RANK', '?')} "
            f"local_rank={os.environ.get('LOCAL_RANK', '?')} zero_stage={self.dist_cfg.zero_stage} "
            f"use_vllm={self.runtime_cfg.use_vllm}",
            flush=True,
        )
        self.accelerator = Accelerator(
            kwargs_handlers=[
                InitProcessGroupKwargs(timeout=timedelta(hours=2)),
                DistributedDataParallelKwargs(broadcast_buffers=False),
            ]
        )
        print(
            f"[init] accelerator ready rank={self.accelerator.process_index} device={self.accelerator.device}",
            flush=True,
        )
        print(
            f"[init] rank={self.accelerator.process_index} entering load_policy",
            flush=True,
        )
        model, self.tokenizer = policy.load_policy(train_cfg)
        print(
            f"[init] rank={self.accelerator.process_index} finished load_policy",
            flush=True,
        )
        _prepare_model_for_training(model)
        self.optimizer = torch.optim.AdamW(
            [param for param in model.parameters() if param.requires_grad],
            lr=float(loss_cfg.lr),
        )
        self._universal_resume = bool(
            runtime_cfg.universal_ckpt
            and runtime_cfg.resume
            and enable_universal_load(self.accelerator, runtime_cfg.output_dir)
        )
        configure_deepspeed_micro_batch(
            self.accelerator, int(self.train_cfg.micro_batch_size)
        )
        print(
            f"[init] rank={self.accelerator.process_index} entering accelerator.prepare",
            flush=True,
        )
        self.model, self.optimizer = self.accelerator.prepare(model, self.optimizer)
        print(
            f"[init] rank={self.accelerator.process_index} finished accelerator.prepare",
            flush=True,
        )
        self.checkpoints = CheckpointContext(
            accelerator=self.accelerator,
            model=self.model,
            optimizer=self.optimizer,
            tokenizer=self.tokenizer,
            dist_cfg=self.dist_cfg,
        )
        if self._universal_resume:
            self.start_step = load_universal_resume_state(
                self.checkpoints, runtime_cfg.output_dir
            )
        elif runtime_cfg.resume:
            self.start_step = load_resume_state(
                self.checkpoints, runtime_cfg.resume_from or runtime_cfg.output_dir
            )
        else:
            self.start_step = 0
        self.update_ctx = UpdateContext(
            accelerator=self.accelerator,
            model=self.model,
            optimizer=self.optimizer,
            tokenizer=self.tokenizer,
            loss_cfg=self.loss_cfg,
            dist_cfg=self.dist_cfg,
            micro_batch_size=int(self.train_cfg.micro_batch_size),
            max_grad_norm=float(self.runtime_cfg.max_grad_norm),
        )
        self.repair_replay = None
        if runtime_cfg.repair_manifest is not None:
            from .repair import RepairReplay

            self.repair_replay = RepairReplay(runtime_cfg.repair_manifest)
        root_options = (
            {}
            if runtime_cfg.root_action_horizon is None
            else {"action_horizon": runtime_cfg.root_action_horizon}
        )
        self.roots, self._root_meta = load_roots_with_meta(
            runtime_cfg.manifest_path, train_cfg, **root_options
        )
        self._root_signal: list[float] = [
            _signal_prior(meta) for meta in self._root_meta
        ]
        indices_by_n: dict[int, list[int]] = {}
        for index, meta in enumerate(self._root_meta):
            indices_by_n.setdefault(meta.n, []).append(index)
        self._indices_by_n: dict[int, list[int]] = indices_by_n
        open_boost = float(os.environ.get("TG_OPEN_BOOST", "1.0"))
        self._row_scale: list[float] = [
            (open_boost if meta.cls.endswith("_open") else 1.0)
            / len(indices_by_n[meta.n])
            for meta in self._root_meta
        ]
        self._local_root_indices: list[int] = []
        self._probe_indices: tuple[int, ...] = _select_probe_indices(
            self._root_meta, int(train_cfg.probe_num_roots)
        )
        self._probe_classes: tuple[str, ...] = tuple(
            sorted({meta.cls for meta in self._root_meta})
        )
        self.logger = TreeRunLogger(
            jsonl_path=runtime_cfg.resolved_log_path(),
            project=train_cfg.wandb_project,
            run_name=runtime_cfg.run_name,
            enabled=self.accelerator.is_main_process,
            wandb_enabled=runtime_cfg.wandb_enabled,
        )
        print(
            f"[init] rank={self.accelerator.process_index} entering logger.init",
            flush=True,
        )
        self.logger.init(
            config_dict(
                train_cfg,
                tree_cfg,
                rollout_cfg,
                loss_cfg,
                self.reward_cfg,
                runtime_cfg,
                self.dist_cfg,
            )
        )
        print(
            f"[init] rank={self.accelerator.process_index} finished logger.init",
            flush=True,
        )
        self.vllm = None
        self._vllm_pool = os.environ.get("TG_VLLM_POOL", "0").strip() == "1"
        self._batch_expansion = os.environ.get(
            "TG_BATCH_EXPANSION", "1"
        ).strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        if self.runtime_cfg.use_vllm:
            if int(self.dist_cfg.zero_stage) != 3 and not self.dist_cfg.fsdp:
                print(
                    "[init] WARNING: --use_vllm with unsharded DDP -- requires "
                    "model replica + vLLM engine to fit one GPU (H200-class).",
                    flush=True,
                )
            _set_per_rank_compile_caches(self.accelerator.process_index)
            print(
                f"[vllm-dev] rank={self.accelerator.process_index} "
                f"orig_local_rank={os.environ.get('TG_ORIGINAL_LOCAL_RANK')} "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
                f"cuda_current={torch.cuda.current_device()}",
                flush=True,
            )
            print(
                f"[init] rank={self.accelerator.process_index} entering VllmRollout init",
                flush=True,
            )
            _empty_cuda_cache()
            from llmcosolver.ssset.train.policy.rollout import VllmRollout

            self.vllm = VllmRollout(
                train_cfg=self.train_cfg,
                rollout_cfg=self.rollout_cfg,
                tokenizer=self.tokenizer,
                max_model_len=int(self.runtime_cfg.vllm_max_model_len),
                kv_cache_gib=float(self.runtime_cfg.vllm_kv_cache_gib),
                gpu_memory_utilization=float(
                    self.runtime_cfg.vllm_gpu_memory_utilization
                ),
            )
            print(
                f"[init] rank={self.accelerator.process_index} finished VllmRollout init",
                flush=True,
            )
            self.vllm.sleep()
            _empty_cuda_cache()
            self.accelerator.wait_for_everyone()

    def train(self) -> Path | None:
        """Run all configured GRPO steps and optionally merge the final LoRA adapter."""
        self.runtime_cfg.output_dir.mkdir(parents=True, exist_ok=True)
        final_merged_dir: Path | None = None
        stopped_early = False
        try:
            for step in range(self.start_step + 1, int(self.train_cfg.total_steps) + 1):
                from .control import stop_requested

                if stop_requested(self.accelerator, self.runtime_cfg.stop_file):
                    if self.runtime_cfg.universal_ckpt:
                        save_universal_resume_state(
                            self.checkpoints, self.runtime_cfg.output_dir, step - 1
                        )
                    else:
                        save_resume_state(
                            self.checkpoints, self.runtime_cfg.output_dir, step - 1
                        )
                    if self.repair_replay is not None:
                        self._snapshot_repair_adapter(step - 1)
                    if self.accelerator.is_main_process:
                        import json

                        (self.runtime_cfg.output_dir / "stopped.json").write_text(
                            json.dumps(
                                {
                                    "completed_step": step - 1,
                                    "reason": "user_stop_file",
                                    "time": time.time(),
                                }
                            )
                        )
                        print(
                            f"TRAINING_STOPPED_AT_BOUNDARY step={step - 1}", flush=True
                        )
                    stopped_early = True
                    break
                step_start = time.perf_counter()
                _set_global_seed(self.runtime_cfg.seed + 10_003 * step)
                self.model.eval()
                phase_t = {}
                t0 = time.perf_counter()
                step_reward_cfg = replace(self.reward_cfg, rho0=self._rho0)
                if (
                    self.repair_replay is not None
                    and step <= self.runtime_cfg.repair_warmup_until
                ):
                    metrics = self._repair_update(step)
                    metrics.update(
                        step_seconds=time.perf_counter() - step_start,
                        **{"repair/il_only": 1.0},
                    )
                    if self.accelerator.is_main_process:
                        self.logger.log(step, metrics)
                        print(
                            f"REPAIR_IL step={step} ce={metrics['repair/imitation_loss']:.6f} "
                            f"examples={metrics['repair/imitation_examples_used']:.0f} "
                            f"seconds={metrics['step_seconds']:.1f}",
                            flush=True,
                        )
                    if (
                        self.train_cfg.save_freq > 0
                        and step % self.train_cfg.save_freq == 0
                    ):
                        save_resume_state(
                            self.checkpoints, self.runtime_cfg.output_dir, step
                        )
                        self._snapshot_repair_adapter(step)
                    _empty_cuda_cache()
                    continue
                if self.vllm is not None:
                    adapter_dir = self._export_vllm_lora_adapter(step)
                    _empty_cuda_cache()
                    phase_t["t_export_adapter"] = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    self.vllm.wake()
                    self.vllm.reload_lora(adapter_dir)
                    if self._vllm_pool:
                        self.accelerator.wait_for_everyone()
                    phase_t["t_wake_reload"] = time.perf_counter() - t0
                try:
                    t0 = time.perf_counter()
                    root_nodes, probe_local, _ = self._generate_step(
                        step, step_reward_cfg
                    )
                    phase_t["t_search_and_probe"] = time.perf_counter() - t0
                    if self.vllm is not None and self._vllm_pool:
                        self.accelerator.wait_for_everyone()
                finally:
                    if self.vllm is not None:
                        t0 = time.perf_counter()
                        self.vllm.sleep()
                        _empty_cuda_cache()
                        phase_t["t_sleep"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                probe_metrics = self._probe_reduce(probe_local)
                if probe_metrics:
                    probe_metrics["probe_train_fixed/policy_completed_round"] = float(
                        step - 1
                    )
                self._rho0 = self._update_rho0(root_nodes)
                class_delta_ratios = self._update_root_difficulty(root_nodes)
                rows = [summarize_rollouts([root]) for root in root_nodes]
                if self.accelerator.num_processes > 1:
                    rows = gather_object(rows)
                rollout_metrics = aggregate_root_metrics(rows)
                flat_batch = build_flat_batch(self.tokenizer, root_nodes)
                phase_t["t_metrics_batch"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                update_metrics = update_policy(self.update_ctx, flat_batch)
                if self.repair_replay is not None:
                    update_metrics.update(self._repair_update(step))
                    update_metrics["repair/il_only"] = 0.0
                phase_t["t_update"] = time.perf_counter() - t0
                metrics = {
                    **phase_t,
                    **rollout_metrics,
                    **update_metrics,
                    **class_delta_ratios,
                    **probe_metrics,
                    "learning_rate": float(self.loss_cfg.lr),
                    "achieved_ratio_ema": float(self._rho0),
                    "root_difficulty_signal_mean": float(
                        sum(self._root_signal) / len(self._root_signal)
                    ),
                    "root_difficulty_signal_max": float(max(self._root_signal)),
                    "step_seconds": time.perf_counter() - step_start,
                }
                if self.accelerator.is_main_process:
                    self.logger.log(step, metrics)
                    print(
                        f"step={step} examples={metrics['training_examples_used']:.0f} "
                        f"grpo_loss={metrics['policy_surrogate_loss']:.6f} "
                        f"imitation_ce={metrics['imitation_loss']:.6f} "
                        f"best_gap={metrics['search/quality/best_seen_gap_mean_over_roots']:.4f} "
                        f"{metrics['step_seconds']:.1f}s",
                        flush=True,
                    )
                if step == 1 or step % 5 == 0:
                    self._log_sampled_tree(step, root_nodes)
                did_save = (
                    self.train_cfg.save_freq > 0
                    and step % int(self.train_cfg.save_freq) == 0
                )
                if did_save:
                    if self.runtime_cfg.universal_ckpt:
                        save_universal_resume_state(
                            self.checkpoints, self.runtime_cfg.output_dir, step
                        )
                    else:
                        save_resume_state(
                            self.checkpoints, self.runtime_cfg.output_dir, step
                        )
                    if self.repair_replay is not None:
                        self._snapshot_repair_adapter(step)
                _empty_cuda_cache()
                if did_save:
                    self.accelerator.wait_for_everyone()
            if self.runtime_cfg.merge_final and not stopped_early:
                final_merged_dir = (
                    self.runtime_cfg.output_dir
                    / f"step_{self.train_cfg.total_steps:06d}_merged"
                )
                merge_and_save_hf(
                    self.checkpoints, final_merged_dir, self.runtime_cfg.max_shard_size
                )
        finally:
            if self.vllm is not None:
                self.vllm.close()
            self.logger.finish()
        return final_merged_dir

    def _repair_update(self, step: int) -> dict[str, float]:
        """Separate globally token-normalized expert CE; never an on-policy sample."""
        assert self.repair_replay is not None
        runtime = self.runtime_cfg
        items = self.repair_replay.batch(
            self.tokenizer,
            runtime.repair_examples_per_rank,
            step,
            self.accelerator.process_index,
            runtime.repair_origin_step,
            length_cap=runtime.repair_length_cap,
        )
        ctx = replace(
            self.update_ctx,
            loss_cfg=replace(
                self.loss_cfg,
                ppo_epochs=1,
                kl_coef=0.0,
                imitation_coef=runtime.repair_coef,
                max_train_examples_per_rank=0,
            ),
        )
        metrics = update_policy(ctx, items)
        return {
            **{f"repair/{key}": value for key, value in metrics.items()},
            "repair/length_cap": float(
                runtime.repair_length_cap
                if runtime.repair_length_cap is not None
                else self.repair_replay.length_cap(step, runtime.repair_origin_step)
            ),
        }

    def _snapshot_repair_adapter(self, step: int) -> None:
        import json
        import shutil

        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            root = self.runtime_cfg.output_dir
            target = root / "snapshots" / f"step_{step:06d}"
            temporary = target.with_name(target.name + ".tmp")
            if temporary.exists():
                shutil.rmtree(temporary)
            shutil.copytree(root / "resume_state/lora_adapter", temporary / "adapter")
            metadata = json.loads((root / "resume_state/train_step.json").read_text())
            metadata.update(
                repair_origin_step=self.runtime_cfg.repair_origin_step,
                repair_warmup_until=self.runtime_cfg.repair_warmup_until,
            )
            (temporary / "train_step.json").write_text(json.dumps(metadata))
            if not target.exists():
                temporary.rename(target)
            else:
                shutil.rmtree(temporary)
        self.accelerator.wait_for_everyone()

    def _generate_step(
        self, step: int, step_reward_cfg: RewardConfig
    ) -> tuple[list[TreeNode], torch.Tensor | None, list[int]]:
        with torch.no_grad():
            local_roots = self._sample_local_roots(step)
            local_indices = list(self._local_root_indices)
            if self.vllm is not None and self._batch_expansion:
                root_nodes = rollout_trees_batched(
                    self.vllm.generate_actions_batch,
                    local_roots,
                    self.tree_cfg,
                    step_reward_cfg,
                    normalize_advantage_std=self.loss_cfg.normalize_advantage_by_std,
                )
            else:
                root_nodes = [
                    rollout_tree(
                        self._propose,
                        root,
                        self.tree_cfg,
                        step_reward_cfg,
                        normalize_advantage_std=self.loss_cfg.normalize_advantage_by_std,
                    )
                    for root in local_roots
                ]
            probe_local = self._probe_local(step, step_reward_cfg)
        return root_nodes, probe_local, local_indices

    def _propose(self, messages: list[dict[str, str]], k: int) -> Sequence[MoveSample]:
        if self.vllm is not None:
            return self.vllm.generate_actions(messages, k)
        unwrapped = self.accelerator.unwrap_model(self.model)
        with policy.gathered_params(unwrapped, self.dist_cfg):
            return policy.generate_actions(
                unwrapped, self.tokenizer, [messages], k, self.rollout_cfg
            )[0]

    def _log_sampled_tree(self, step: int, roots: list[TreeNode]) -> None:
        """Uniformly select one global training root, not the largest rank-0 root."""
        counts = (
            self.accelerator.gather(
                torch.tensor([len(roots)], device=self.accelerator.device)
            )
            .cpu()
            .tolist()
        )
        if sum(counts) == 0:
            return
        pick = random.Random(self.runtime_cfg.seed + step).randrange(sum(counts))
        offset = sum(counts[: self.accelerator.process_index])
        local = []
        if offset <= pick < offset + len(roots):
            root = roots[pick - offset]
            dump = tree_full_dump(root)
            dump["source_rank"] = self.accelerator.process_index
            local = [(tree_content_samples([root], 1), dump)]
        selected = gather_object(local) if self.accelerator.num_processes > 1 else local
        if self.accelerator.is_main_process:
            samples, dump = selected[0]
            self.logger.log_tree_samples(step, samples, [dump])

    def _export_vllm_lora_adapter(self, step: int) -> Path:
        """Write the current LoRA adapter (only) to a fresh dir for vLLM hot-reload."""
        import shutil
        from contextlib import nullcontext

        adapters_root = self.runtime_cfg.output_dir / "vllm_adapters"
        adapter_dir = adapters_root / f"step_{step:06d}"
        unwrapped = self.accelerator.unwrap_model(self.model)
        trainable_params = [
            param for param in unwrapped.parameters() if param.requires_grad
        ]
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process and adapters_root.exists():
            shutil.rmtree(adapters_root)
        self.accelerator.wait_for_everyone()
        if int(self.dist_cfg.zero_stage) == 3:
            import deepspeed

            gather_ctx: Any = deepspeed.zero.GatheredParameters(
                trainable_params, modifier_rank=0, enabled=True
            )
        elif (
            self.dist_cfg.fsdp
            and hasattr(unwrapped, "unshard")
            and hasattr(unwrapped, "reshard")
        ):
            unwrapped.unshard()
            gather_ctx = _FSDPReshardContext(unwrapped)
        else:
            gather_ctx = nullcontext()
        with gather_ctx:
            if self.accelerator.is_main_process:
                adapter_dir.mkdir(parents=True, exist_ok=True)
                _save_adapter_pretrained(unwrapped, self.tokenizer, adapter_dir)
                self.tokenizer.save_pretrained(adapter_dir)
        self.accelerator.wait_for_everyone()
        return adapter_dir

    def _active_root_indices(self, step: int) -> tuple[int, ...]:
        """Curriculum-eligible root indices for ``step`` (pure, rank-deterministic)."""
        return _curriculum_active_indices(step, self._root_meta, self.train_cfg)

    def _sample_local_roots(self, step: int) -> list[TreeEnvState]:
        rng = random.Random(self.runtime_cfg.seed + 1_009 * step)
        group_size = max(1, int(self.train_cfg.group_size_G))
        active = self._active_root_indices(step)
        allowed = frozenset(active)
        if self.train_cfg.difficulty_aware_roots:
            indices = _weighted_root_draw(
                rng,
                self._root_signal,
                float(self.train_cfg.root_difficulty_floor),
                group_size,
                allowed=allowed,
                scale=self._row_scale,
            )
        else:
            indices = [active[rng.randrange(len(active))] for _ in range(group_size)]
        num_ranks = max(1, int(self.accelerator.num_processes))
        costs = {index: 64 + self.roots[index].n for index in indices}
        bins: list[list[int]] = [[] for _ in range(num_ranks)]
        loads = [0] * num_ranks
        for index in sorted(indices, key=lambda i: costs[i], reverse=True):
            target = min(range(num_ranks), key=lambda r: loads[r])
            bins[target].append(index)
            loads[target] += costs[index]
        local_indices = bins[int(self.accelerator.process_index)]
        self._local_root_indices = local_indices
        return [self.roots[index] for index in local_indices]

    def _is_probe_step(self, step: int) -> bool:
        """Pure in ``step`` (rank-identical, no RNG): probe at step 1 and every interval."""
        interval = int(self.train_cfg.probe_interval)
        if interval <= 0 or not self._probe_indices:
            return False
        return step == self.start_step + 1 or step % interval == 0

    def _probe_local(
        self, step: int, step_reward_cfg: RewardConfig
    ) -> torch.Tensor | None:
        """Roll out THIS rank's share of the fixed probe roots; NO collective in here."""
        if not self._is_probe_step(step):
            return None
        rank = int(self.accelerator.process_index)
        num_ranks = max(1, int(self.accelerator.num_processes))
        local_indices = [
            index
            for position, index in enumerate(self._probe_indices)
            if position % num_ranks == rank
        ]
        class_offset = {
            cls: 2 * position for position, cls in enumerate(self._probe_classes)
        }
        accum = torch.zeros(2 * len(self._probe_classes) + 4, dtype=torch.float32)
        overall = 2 * len(self._probe_classes)
        with torch.no_grad():
            if self.vllm is not None and self._batch_expansion:
                probe_roots = rollout_trees_batched(
                    self.vllm.generate_actions_batch,
                    [self.roots[index] for index in local_indices],
                    self.tree_cfg,
                    step_reward_cfg,
                    normalize_advantage_std=self.loss_cfg.normalize_advantage_by_std,
                )
                probe_pairs = list(zip(local_indices, probe_roots, strict=True))
            else:
                probe_pairs = [
                    (
                        index,
                        rollout_tree(
                            self._propose,
                            self.roots[index],
                            self.tree_cfg,
                            step_reward_cfg,
                            normalize_advantage_std=self.loss_cfg.normalize_advantage_by_std,
                        ),
                    )
                    for index in local_indices
                ]
            for index, root in probe_pairs:
                root_state = self.roots[index]
                optimal = max(1, int(root_state.optimal_size))
                best = best_seen_node(root)
                best_set = tuple(best.state.solver.current)
                best_len = len(best_set)
                best_ratio = best_len / optimal
                phi_ratio = len(greedy_fill(root_state.n, best_set)) / optimal
                offset = class_offset[self._root_meta[index].cls]
                accum[offset] += best_ratio
                accum[offset + 1] += 1.0
                accum[overall] += best_ratio
                accum[overall + 1] += 1.0
                accum[overall + 2] += phi_ratio
                accum[overall + 3] += 1.0 if best_len >= optimal else 0.0
        return accum.to(self.accelerator.device)

    def _probe_reduce(self, local: torch.Tensor | None) -> dict[str, float]:
        """Symmetric gather of the probe accumulators (every rank calls it on probe steps -- ``_is_probe_step`` is pure in ``step`` -- so it cannot deadlock)."""
        if local is None:
            return {}
        width = int(local.shape[0])
        gathered = (
            self.accelerator.gather(local).detach().cpu().reshape(-1, width).sum(dim=0)
        )
        metrics: dict[str, float] = {}
        for position, cls in enumerate(self._probe_classes):
            ratio_sum = float(gathered[2 * position].item())
            count = float(gathered[2 * position + 1].item())
            if count > 0.0:
                metrics[f"probe_train_fixed/best_seen_ratio_{cls}"] = ratio_sum / count
        overall = 2 * len(self._probe_classes)
        count = float(gathered[overall + 1].item())
        if count > 0.0:
            metrics["probe_train_fixed/best_seen_ratio_mean"] = (
                float(gathered[overall].item()) / count
            )
            metrics["probe_train_fixed/best_seen_gap_mean"] = (
                1.0 - float(gathered[overall].item()) / count
            )
            metrics["probe_train_fixed/greedy_completed_ratio_mean"] = (
                float(gathered[overall + 2].item()) / count
            )
            metrics["probe_train_fixed/target_reached_fraction"] = (
                float(gathered[overall + 3].item()) / count
            )
            metrics["probe_train_fixed/roots_evaluated_global"] = count
        return metrics

    def _update_rho0(self, root_nodes: list[TreeNode]) -> float:
        """EMA-advance the frontier center from this step's achieved feasible ratios."""
        local_sum = 0.0
        local_count = 0.0
        for root in root_nodes:
            node = best_seen_node(root)
            local_sum += len(node.state.solver.current) / node.state.optimal_size
            local_count += 1.0
        pair = torch.tensor(
            [local_sum, local_count],
            device=self.accelerator.device,
            dtype=torch.float32,
        )
        gathered = self.accelerator.gather(pair).detach().cpu().reshape(-1, 2)
        total_sum = float(gathered[:, 0].sum().item())
        total_count = float(gathered[:, 1].sum().item())
        if total_count <= 0.0:
            return self._rho0
        batch_mean = total_sum / total_count
        decay = self._rho0_ema_decay
        return decay * self._rho0 + (1.0 - decay) * batch_mean

    def _update_root_difficulty(self, root_nodes: list[TreeNode]) -> dict[str, float]:
        """EMA-update the per-root difficulty signal from THIS step's rollouts."""
        num_roots = len(self.roots)
        device = self.accelerator.device
        gap_mode = self.train_cfg.difficulty_gap_mode
        gap_sum = torch.zeros(num_roots, device=device, dtype=torch.float32)
        gap_count = torch.zeros(num_roots, device=device, dtype=torch.float32)
        for index, root in zip(self._local_root_indices, root_nodes, strict=True):
            leaf_lens = [len(best_seen_node(root).state.solver.current)]
            gap = _root_difficulty_gap(
                leaf_lens,
                self.roots[index].optimal_size,
                self.roots[index].seed_size,
                gap_mode,
            )
            if gap is None:
                continue
            gap_sum[index] += gap
            gap_count[index] += 1.0
        total_sum = (
            self.accelerator.gather(gap_sum)
            .detach()
            .cpu()
            .reshape(-1, num_roots)
            .sum(dim=0)
        )
        total_count = (
            self.accelerator.gather(gap_count)
            .detach()
            .cpu()
            .reshape(-1, num_roots)
            .sum(dim=0)
        )
        decay = float(self.train_cfg.root_difficulty_decay)
        sampled_indices: list[int] = []
        observed_ratios: list[float] = []
        n_gap_sum: dict[int, float] = {}
        n_gap_count: dict[int, float] = {}
        for i in (total_count > 0).nonzero().flatten().tolist():
            count = float(total_count[i].item())
            new_gap = float(total_sum[i].item()) / count
            sampled_indices.append(i)
            observed_ratios.append(1.0 - new_gap)
            n = self._root_meta[i].n
            n_gap_sum[n] = n_gap_sum.get(n, 0.0) + float(total_sum[i].item())
            n_gap_count[n] = n_gap_count.get(n, 0.0) + count
        if self.train_cfg.difficulty_aware_roots:
            for n, gap_total in n_gap_sum.items():
                new_gap = gap_total / n_gap_count[n]
                for i in self._indices_by_n[n]:
                    self._root_signal[i] = (
                        decay * self._root_signal[i] + (1.0 - decay) * new_gap
                    )
        return _per_class_delta_ratio(
            sampled_indices, observed_ratios, self._root_meta, gap_mode
        )


def _prepare_model_for_training(model: Any) -> None:
    if hasattr(model, "config"):
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


class _FSDPReshardContext:
    def __init__(self, model: Any) -> None:
        self._model = model

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self._model.reshard()
        return False


def _set_global_seed(seed: int) -> None:
    clean_seed = int(seed)
    random.seed(clean_seed)
    os.environ["PYTHONHASHSEED"] = str(clean_seed)
    try:
        from transformers import set_seed as hf_set_seed
    except ImportError:
        return
    hf_set_seed(clean_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(clean_seed)


def _empty_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _set_per_rank_compile_caches(rank: int) -> None:
    """Give each colocated per-rank vLLM engine its OWN compile caches."""
    for var, default in (
        ("TRITON_CACHE_DIR", ".cache/triton"),
        ("TORCHINDUCTOR_CACHE_DIR", ".cache/inductor"),
        ("VLLM_CACHE_ROOT", ".cache/vllm"),
    ):
        base = os.environ.get(var) or default
        per_rank = os.path.join(base, f"rank{rank}")
        os.makedirs(per_rank, exist_ok=True)
        os.environ[var] = per_rank


def main() -> None:
    from llmcosolver.ssset.train.cli import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
