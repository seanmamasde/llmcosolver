"""One witness-driven training entry point for the three mathematical problems."""

import json
import os
import random
from dataclasses import asdict
from functools import wraps
from pathlib import Path

from .api import SearchConfig
from .episodes import EpisodeConfig, WitnessSampler, build_episode
from .learning import LossConfig, encode_teacher
from .training import TrainConfig, Trainer


def configuration(problem, data, config):
    config = (
        json.loads(Path(config).read_text())
        if isinstance(config, (str, Path))
        else dict(config)
    )
    allowed = {
        "train_size_range",
        "eval_size_range",
        "episode",
        "search",
        "loss",
        "training",
        "rollout",
        "roots_per_rank",
        "expert_actions_per_rank",
        "lr",
        "dataset_id",
        "statuses",
    }
    if set(config) - allowed:
        raise ValueError(f"unknown configuration keys: {sorted(set(config) - allowed)}")
    if "train_size_range" not in config:
        raise ValueError(
            "set train_size_range explicitly for small-to-large generalization"
        )
    train_range = config["train_size_range"]
    eval_range = config.get("eval_size_range")
    if eval_range and (
        len(eval_range) != 2
        or eval_range[0] <= train_range[1]
        or eval_range[0] > eval_range[1]
    ):
        raise ValueError("evaluation range must lie strictly above the training range")
    search = SearchConfig(**config.get("search", {}))
    episode_options = dict(config.get("episode", {}))
    if "horizon" in episode_options and episode_options["horizon"] != search.horizon:
        raise ValueError("episode horizon must match the search horizon")
    episode_options["horizon"] = search.horizon
    episode_options["angle_grid"] = tuple(episode_options.get("angle_grid", ()))
    recipe = EpisodeConfig(**episode_options)
    if problem == "equiangular_lines" and not recipe.angle_grid:
        raise ValueError(
            "set episode.angle_grid explicitly before loading equiangular data"
        )
    statuses = config.get(
        "statuses",
        [
            "globally_optimal",
            "matches_published_lower_bound",
            "improves_published_lower_bound",
        ],
    )
    sampler = WitnessSampler(
        problem, data, train_range, angle_grid=recipe.angle_grid, statuses=statuses
    )
    maximum = max(r["objective"] for rows in sampler.groups.values() for r in rows)
    required_horizon = maximum + 1 if recipe.empty_probability else max(2, maximum)
    if search.horizon < required_horizon:
        raise ValueError(
            f"teacher recipe requires horizon >= {required_horizon}, including STOP"
        )
    if problem != "salem_spencer" and recipe.max_points < maximum:
        raise ValueError("max_points cannot represent the selected witnesses")
    roots = int(config.get("roots_per_rank", 1))
    experts = int(config.get("expert_actions_per_rank", 64))
    if min(roots, experts) < 1:
        raise ValueError("positive root and expert counts required")
    rollout = {
        "context": 8192,
        "new_tokens": 24 if problem == "salem_spencer" else 1024,
        **config.get("rollout", {}),
    }
    if (
        set(rollout) - {"context", "new_tokens", "candidate_limit"}
        or not 0 < rollout["new_tokens"] < rollout["context"]
    ):
        raise ValueError("invalid rollout configuration")
    return (
        config,
        sampler,
        recipe,
        search,
        LossConfig(**config.get("loss", {})),
        TrainConfig(**config.get("training", {})),
        rollout,
    )


def inspect_training(problem, data, config):
    config, sampler, recipe, search, loss, training, rollout = configuration(
        problem, data, config
    )
    # Probe a complete teacher per size before any model is loaded.
    for size in sampler.sizes:
        episode = build_episode(sampler.groups[size][0], recipe, seed=17)
        list(episode.teacher_states())
    return {
        **sampler.summary(),
        "train_size_range": config["train_size_range"],
        "eval_size_range": config.get("eval_size_range"),
        "grammar": "stable_pool_ids"
        if problem == "salem_spencer"
        else "full_seidel_row"
        if problem == "equiangular_lines"
        else "full_gram_row",
        "episode": asdict(recipe),
        "search": asdict(search),
        "loss": asdict(loss),
        "training": asdict(training),
        "rollout": rollout,
    }


def _cleanup_owned_process_group(function):
    @wraps(function)
    def run(*args, **kwargs):
        import torch.distributed as dist

        existed = dist.is_initialized()
        try:
            return function(*args, **kwargs)
        finally:
            if not existed and dist.is_initialized():
                dist.destroy_process_group()

    return run


@_cleanup_owned_process_group
def train(
    problem,
    data,
    config,
    *,
    model,
    output,
    rounds=100,
    resume=None,
    adapter=None,
    tokenizer=None,
    policy=None,
    optimizer=None,
):
    """Train a local model or a caller-owned model with the same witness workflow.

    Angle grids and size splits come from configuration. Dataset identity is an
    explicit run setting, not a file hash. Historical ssset checkpoints use their
    separate compatibility entry point.
    """
    config, sampler, recipe, search, loss, training, rollout = configuration(
        problem, data, config
    )
    if rounds < 1:
        raise ValueError("rounds must be positive")
    if resume is not None and Path(resume).is_dir():
        raise ValueError(
            "generic resume expects a checkpoint file; use the ssset profile for historical directories"
        )
    import torch
    import torch.distributed as dist
    from .backends import TransformersPolicy, ensure_chat_template
    from .models import load_lora

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local}" if torch.cuda.is_available() else "cpu"
    if device != "cpu":
        torch.cuda.set_device(local)
    owns_group = world > 1 and not dist.is_initialized()
    if owns_group:
        dist.init_process_group("nccl" if device != "cpu" else "gloo")
    if dist.is_initialized():
        rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(training.seed)
    if isinstance(model, (str, Path)):
        model, tokenizer = load_lora(str(model), adapter_path=adapter, device=device)
    if tokenizer is None:
        raise ValueError("a tokenizer is required for a caller-owned model")
    ensure_chat_template(tokenizer)
    if optimizer is None:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(config.get("lr", 3e-6)),
        )
    if policy is None:
        policy = TransformersPolicy(model, tokenizer, **rollout)
    trainer = Trainer(
        model,
        optimizer,
        policy,
        tokenizer=tokenizer,
        search_config=search,
        loss_config=loss,
        train_config=training,
    )
    identity = json.loads(
        json.dumps(
            {
                "problem": problem,
                "dataset_id": config.get(
                    "dataset_id",
                    str(Path(data).resolve())
                    if data is not None
                    else f"extremal:{problem}:staged",
                ),
                "config": config,
                "effective_episode": asdict(recipe),
                "effective_rollout": rollout,
                "witnesses_per_size": sampler.summary()["witnesses_per_size"],
                "world_size": world,
                "grammar_version": "full-row-v1",
            }
        )
    )
    if resume:
        trainer.load(resume)
        if trainer.data_state != identity:
            raise ValueError(
                "dataset, split, episode grammar or run configuration changed across resume"
            )
    trainer.data_state = identity
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        (output / "config.json").write_text(
            json.dumps({**identity, **sampler.summary()}, indent=2)
        )
    metrics = None
    try:
        for _ in range(rounds):
            seed = training.seed + (trainer.round + 1) * 100003 + rank * 997
            episodes = [
                build_episode(sampler.sample(seed + i), recipe, seed=seed + i)
                for i in range(int(config.get("roots_per_rank", 1)))
            ]
            steps = [
                (episode, index)
                for episode in episodes
                for index in range(len(episode.actions))
            ]
            count = int(config.get("expert_actions_per_rank", 64))
            choices = random.Random(seed).choices(steps, k=count)
            multiplicity = {}
            for episode, index in choices:
                key = id(episode), index
                multiplicity[key] = multiplicity.get(key, 0) + 1
            experts = []
            for episode in episodes:
                for index, (state, text) in enumerate(episode.teacher_states()):
                    copies = multiplicity.get((id(episode), index), 0)
                    item = encode_teacher(tokenizer, state.messages(), text)
                    if (
                        len(item.token_ids) > rollout["new_tokens"]
                        or len(item.prompt_ids) + len(item.token_ids)
                        > rollout["context"]
                    ):
                        raise ValueError(
                            "teacher exceeds action/context budget; increase rollout.new_tokens/context"
                        )
                    experts.extend([item] * copies)
            metrics = trainer.step([e.env for e in episodes], experts=experts)
            if rank == 0:
                with (output / "metrics.jsonl").open("a") as handle:
                    handle.write(json.dumps(metrics) + "\n")
            trainer.save(output / "latest.pt")
    finally:
        if owns_group:
            dist.destroy_process_group()
    return {
        "round": trainer.round,
        "metrics": metrics,
        "checkpoint": str(output / "latest.pt"),
    }
