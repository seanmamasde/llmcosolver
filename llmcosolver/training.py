"""A small2RL+1IL research loop; problem-specific logic belongs in extremal."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

from .api import SearchConfig
from .learning import LossConfig, examples_from_tree, update
from .search import LEGACY_SEARCH_SEMANTICS, SEARCH_SEMANTICS, search


def adapter_signature(model):
    def encode(value):
        if isinstance(value, set):
            return sorted(value)
        if hasattr(value, "value"):
            return value.value
        raise TypeError(f"unsupported adapter metadata: {type(value)}")

    configs = getattr(model, "peft_config", {})
    return json.loads(
        json.dumps(
            {name: config.to_dict() for name, config in configs.items()},
            default=encode,
            sort_keys=True,
        )
    )


@dataclass(frozen=True)
class TrainConfig:
    rl_updates: int = 2
    expert_updates: int = 1
    expert_coefficient: float = 1.0
    max_policy_examples: int = 256
    seed: int = 17
    expert_train_mode: bool = False
    informative_only: bool = False

    def __post_init__(self):
        if (
            min(self.rl_updates, self.expert_updates) < 0
            or self.rl_updates + self.expert_updates < 1
        ):
            raise ValueError("at least one nonnegative update count is required")
        if self.max_policy_examples < 1 or self.expert_coefficient < 0:
            raise ValueError("invalid training configuration")


class Trainer:
    def __init__(
        self,
        model,
        optimizer,
        policy,
        *,
        tokenizer=None,
        reference_model=None,
        reference_id=None,
        search_config=SearchConfig(),
        loss_config=LossConfig(),
        train_config=TrainConfig(),
    ):
        self.model, self.optimizer, self.policy = model, optimizer, policy
        self.tokenizer, self.reference_model = tokenizer, reference_model
        if reference_model is not None and loss_config.kl and not reference_id:
            raise ValueError(
                "external reference requires a stable reference_id (revision or content hash)"
            )
        self.reference_id = reference_id
        self.data_state = {}
        self.evaluation_state = {}
        self.pending_probe = None
        self.search_migrations = []
        self.search_config, self.loss_config, self.config = (
            search_config,
            loss_config,
            train_config,
        )
        self.round = 0
        self._trace_context = None
        from .learning import _distributed

        dist = _distributed()
        if dist:
            # Some HF models register rotary buffers by iterating a Python set.
            # Hash-randomized registration order must never determine NCCL order.
            parameters = sorted(model.named_parameters())
            buffers = sorted(model.named_buffers())
            signature = [(name, tuple(value.shape), str(value.dtype)) for name, value in parameters+buffers]
            signatures = [None]*dist.get_world_size()
            dist.all_gather_object(signatures, signature)
            if any(value != signature for value in signatures):
                raise ValueError("distributed model parameter/buffer signatures differ")
            for _, p in parameters:
                dist.broadcast(p.data, src=0)
            for _, b in buffers:
                dist.broadcast(b, src=0)
            if reference_model is not None:
                for _, p in sorted(reference_model.named_parameters()):
                    dist.broadcast(p.data, src=0)
            dist.barrier()

    def step(self, environments, *, experts=(), deadline=None, on_result=None):
        import random

        external = getattr(self.policy, "external", False)
        if external:
            self.model.eval()
            self.optimizer.zero_grad(set_to_none=True)
            sync = getattr(self.policy, "sync", None)
            if sync is None:
                raise ValueError(
                    "External inference needs a weight synchronization callback before every round"
                )
            begin = getattr(self.policy, "begin_rollout", None)
            begin(self.model) if begin else sync(self.model)
        self.round += 1
        try:
            results = []
            if self.config.rl_updates:
                for i, env in enumerate(environments):
                    context = self._trace_context(i, env) if self._trace_context else nullcontext()
                    with context as trace:
                        results.append(search(env, self.policy, self.search_config, trace=trace,
                                              seed=self.config.seed + 100003 * self.round + i, deadline=deadline))
        finally:
            if external and callable(getattr(self.policy, "end_rollout", None)):
                self.policy.end_rollout()
        if on_result is not None:
            for result in results:
                on_result(result)
        samples = [
            sample
            for result in results
            for sample in examples_from_tree(result, self.tokenizer)
        ]
        if self.config.informative_only:
            samples = [x for x in samples if x.imitation_weight or abs(x.advantage) > 1e-8]
        if len(samples) > self.config.max_policy_examples:
            samples = random.Random(self.config.seed + self.round).sample(
                samples, self.config.max_policy_examples
            )
        pad = getattr(self.tokenizer, "pad_token_id", 0) or 0
        updates = [
            update(
                self.model,
                self.optimizer,
                samples,
                self.loss_config,
                reference_model=self.reference_model,
                pad_id=pad,
            )
            for _ in range(self.config.rl_updates)
        ]
        for _ in range(self.config.expert_updates):
            updates.append(
                update(
                    self.model,
                    self.optimizer,
                    list(experts),
                    replace(
                        self.loss_config,
                        kl=0.0,
                        imitation=self.config.expert_coefficient,
                    ),
                    pad_id=pad,
                    train_mode=self.config.expert_train_mode,
                )
            )
        return {
            "round": self.round,
            "search": [r.summary() for r in results],
            "updates": updates,
            "samples": {
                "policy_examples": sum(not x.imitation_weight for x in samples),
                "nonzero_advantages": sum(not x.imitation_weight and abs(x.advantage) > 1e-8 for x in samples),
                "synthetic_examples": sum(bool(x.imitation_weight) for x in samples),
            },
        }

    def save(self, path):
        import torch
        from .learning import _distributed

        dist = _distributed()
        if dist:
            dist.barrier()
        if dist and dist.get_rank() != 0:
            dist.barrier()
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        trainable = {
            name: p.detach().cpu()
            for name, p in self.model.named_parameters()
            if p.requires_grad
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {
                "round": self.round,
                "trainable_state": trainable,
                "optimizer": self.optimizer.state_dict(),
                "search_config": asdict(self.search_config),
                "search_semantics": SEARCH_SEMANTICS,
                "search_migrations": self.search_migrations,
                "loss_config": asdict(self.loss_config),
                "train_config": asdict(self.config),
                "base_model": getattr(
                    getattr(self.model, "config", None), "_name_or_path", None
                ),
                "adapter_config": adapter_signature(self.model),
                "reference_id": self.reference_id,
                "data_state": self.data_state,
                "evaluation_state": self.evaluation_state,
                "pending_probe": self.pending_probe,
                "format": "llmcosolver.resume.v1",
            },
            temporary,
        )
        temporary.replace(path)
        if dist:
            dist.barrier()

    def load(self, path, *, migrate_search_from=None):
        import torch

        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["format"] != "llmcosolver.resume.v1":
            raise ValueError("unsupported checkpoint")
        previous_search = state.get("search_semantics", LEGACY_SEARCH_SEMANTICS)
        migrating = previous_search != SEARCH_SEMANTICS
        if migrating and not (previous_search == migrate_search_from == LEGACY_SEARCH_SEMANTICS):
            raise ValueError("search semantics changed; an explicit migration is required")
        state["train_config"].setdefault("expert_train_mode", False)
        state["train_config"].setdefault("informative_only", False)
        state["search_config"].setdefault("policy_prior", False)
        state["search_config"].setdefault("frontier_from_root", False)
        state["search_config"].setdefault("repair_planning", False)
        state["search_config"].setdefault("follow_proposal_order", False)
        for key, config in (
            ("search_config", self.search_config),
            ("loss_config", self.loss_config),
            ("train_config", self.config),
        ):
            if state[key] != asdict(config):
                raise ValueError(f"{key} changed across resume")
        base = getattr(getattr(self.model, "config", None), "_name_or_path", None)
        if state["base_model"] != base:
            raise ValueError("base model identifier changed")
        if state["adapter_config"] != adapter_signature(self.model):
            raise ValueError("adapter configuration changed")
        if state["reference_id"] != self.reference_id:
            raise ValueError("KL reference identifier changed")
        parameters = dict(self.model.named_parameters())
        expected = {name for name, p in parameters.items() if p.requires_grad}
        if expected != set(state["trainable_state"]):
            raise ValueError("adapter parameter set differs")
        with torch.no_grad():
            for name, value in state["trainable_state"].items():
                parameters[name].copy_(value)
        self.optimizer.load_state_dict(state["optimizer"])
        self.round = state["round"]
        self.data_state = state["data_state"]
        self.evaluation_state = state.get("evaluation_state", {})
        self.pending_probe = state.get("pending_probe")
        self.search_migrations = state.get("search_migrations", [])
        if migrating:
            self.search_migrations.append(dict(from_semantics=previous_search, to_semantics=SEARCH_SEMANTICS,
                                               at_round=self.round))
            if self.evaluation_state:
                self.evaluation_state = {**self.evaluation_state, "search_semantics": SEARCH_SEMANTICS}
