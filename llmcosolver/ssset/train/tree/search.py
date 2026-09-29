"""Budgeted UCB search with path-local edges and shared continuation values.

Transpositions alias only (n, set, remaining actions) within one root. Prompts and
transitions are history-independent. Continuation values exclude prefix rewards;
each arrival combines them with its own best-so-far credit. Visits remain local
to the traversed path. Synthetic edges are imitation targets, never GRPO samples.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from llmcosolver.ssset.config import RewardConfig, TreeConfig
from extremal.problems.salem_spencer.search.action import (
    ADD,
    REMOVE,
    Action,
    done_allowed,
    validate_action,
)
from extremal.problems.salem_spencer.search.env import (
    AnchorKey,
    TreeEnvState,
    anchor_key,
    is_ancestor_cycle,
    legal_actions,
    step_json,
)
from extremal.problems.salem_spencer.search.prompt import build_messages
from extremal.problems.salem_spencer.search.solver import greedy_fill

from .advantage import local_advantages
from .backup import backup
from .metrics import MetricValue, RolloutStats
from .reward import leaf_reward

type Messages = list[dict[str, str]]
type _SampleKey = tuple[str, int | None] | tuple[str, str]
type _PhiCache = dict[tuple[int, tuple[int, ...]], int]


class MoveSample(Protocol):
    """One policy-generated action, supplied by a model or a test proposer."""

    action: Action | None
    logp_old: float
    text: str
    parse_error: str | None


@dataclass(slots=True)
class _ForcedMoveSample:
    """Solver-generated exploration proposal with no behavior-policy probability."""

    text: str
    action: Action
    logp_old: float = 0.0
    parse_error: str | None = None


type ProposeFn = Callable[[Messages, int], Sequence[MoveSample]]
type ProposeBatchFn = Callable[[list[Messages], int], list[Sequence[MoveSample]]]


@dataclass(slots=True, eq=False)
class TreeNode:
    """One path arrival; canonical links share continuations, not incoming-edge stats."""

    state: TreeEnvState
    parent: TreeNode | None = None
    children: list[TreeNode] = field(default_factory=list)
    sampled_action: Action | None = None
    sampled_action_text: str = ""
    logp_old: float = 0.0
    n_visits: int = 0
    value_sum: float = 0.0
    q_value: float = 0.0
    advantage: float | None = None
    imitation_weight: float = 0.0
    credit: float = 0.0
    own_value: float = 0.0
    continuation_value: float = 0.0
    path_value: float = 0.0
    terminal: bool = False
    invalid: bool = False
    noop: bool = False
    forced: bool = False
    leaf_reason: str = ""
    depth: int = 0
    transposition: bool = False
    canonical: TreeNode | None = None
    expanded: bool = False
    exhausted: bool = False
    expansion_attempts: int = 0
    cutoff_reason: str = ""
    last_metrics: dict[str, MetricValue] = field(default_factory=dict)


@dataclass(slots=True)
class _RolloutRuntime:
    tree_cfg: TreeConfig
    reward_cfg: RewardConfig
    cache: dict[AnchorKey, TreeNode]
    all_nodes: list[TreeNode]
    stats: RolloutStats = field(default_factory=RolloutStats)
    phi_cache: _PhiCache = field(default_factory=dict)
    stop_reason: str = ""
    focus: TreeNode | None = None
    focus_until_depth: int = 0


def rollout_tree(
    propose: ProposeFn,
    root_state: TreeEnvState,
    tree_cfg: TreeConfig,
    reward_cfg: RewardConfig = RewardConfig(),  # noqa: B008
    normalize_advantage_std: bool = True,
) -> TreeNode:
    """Run the same session used by batched training and evaluation."""
    from .session import TreeSearchSession

    session = TreeSearchSession(
        root_state, tree_cfg, reward_cfg, normalize_advantage_std
    )
    while (request := session.next_request()) is not None:
        session.consume(request, propose(request.messages, request.request_k))
    return session.root


def rollout_trees_batched(
    propose_batch: ProposeBatchFn,
    root_states: Sequence[TreeEnvState],
    tree_cfg: TreeConfig,
    reward_cfg: RewardConfig = RewardConfig(),  # noqa: B008
    normalize_advantage_std: bool = True,
) -> list[TreeNode]:
    """Batch one pending request per independent tree without changing search semantics."""
    from .session import TreeSearchSession

    sessions = [
        TreeSearchSession(s, tree_cfg, reward_cfg, normalize_advantage_std)
        for s in root_states
    ]
    while True:
        pending = [(s, r) for s in sessions if (r := s.next_request()) is not None]
        if not pending:
            break
        batches = propose_batch(
            [r.messages for _, r in pending], pending[0][1].request_k
        )
        if len(batches) != len(pending):
            raise ValueError("proposer returned the wrong number of action batches")
        for (session, request), samples in zip(pending, batches, strict=True):
            session.consume(request, samples)
    return [s.root for s in sessions]


def collect_tree_nodes(root: TreeNode) -> list[TreeNode]:
    """Walk occurrence edges in preorder; do not traverse canonical aliases twice."""
    nodes: list[TreeNode] = []
    stack = [root]
    while stack:
        node = stack.pop()
        nodes.append(node)
        stack.extend(reversed(node.children))
    return nodes


def best_seen_node(root: TreeNode) -> TreeNode:
    """Largest valid set encountered, then earliest action depth and preorder."""
    return max(
        (n for n in collect_tree_nodes(root) if not n.invalid and not n.noop),
        key=lambda n: (len(n.state.solver.current), -n.depth),
        default=root,
    )


def _preexisting_terminal_reason(state: TreeEnvState) -> str:
    return "budget_exhausted" if state.steps_remaining <= 0 else ""


def _can_resample(node: TreeNode, cfg: TreeConfig) -> bool:
    if node.expansion_attempts >= cfg.max_expansions_per_node:
        return False
    seen = {c.sampled_action for c in node.children if not c.invalid and not c.noop}
    return bool(set(legal_actions(node.state)) - seen)


def _select(root: TreeNode, runtime: _RolloutRuntime) -> TreeNode | None:
    """Backtrack across exhausted subtrees; periodically widen sampled action groups."""
    cfg = runtime.tree_cfg
    if len(runtime.all_nodes) >= cfg.max_nodes_per_tree:
        runtime.stop_reason = "node_budget"
        return None
    focus = runtime.focus
    runtime.focus = None
    if focus is not None and not (
        focus.terminal
        or focus.invalid
        or focus.noop
        or focus.transposition
        or focus.exhausted
    ):
        if (
            focus.depth < min(runtime.focus_until_depth, cfg.max_depth_H)
            and focus.state.steps_remaining > 0
        ):
            runtime.stats.lookahead_calls += 1
            return focus

    def visit(node: TreeNode) -> TreeNode | None:
        if (
            node.terminal
            or node.invalid
            or node.noop
            or node.transposition
            or node.exhausted
        ):
            return None
        if node.depth >= cfg.max_depth_H or node.state.steps_remaining <= 0:
            node.exhausted = True
            node.cutoff_reason = (
                "depth_budget" if node.depth >= cfg.max_depth_H else "action_budget"
            )
            return None
        retry = _can_resample(node, cfg)
        if not node.expanded or (retry and node.n_visits >= 2**node.expansion_attempts):
            return node
        for child in sorted(
            node.children, key=lambda c: _ucb(c, node, cfg), reverse=True
        ):
            if (selected := visit(child)) is not None:
                return selected
        if retry:
            return node
        node.exhausted = True
        node.cutoff_reason = "sampled_frontier_exhausted"
        return None

    selected = visit(root)
    if selected is not None:
        runtime.focus_until_depth = min(
            cfg.max_depth_H, selected.depth + cfg.lookahead_depth
        )
    if selected is None:
        runtime.stop_reason = "sampled_frontier_exhausted"
    return selected


def _ucb(child: TreeNode, parent: TreeNode, tree_cfg: TreeConfig) -> float:
    exploration = math.sqrt(math.log(parent.n_visits + 1) / (child.n_visits + 1))
    return child.q_value + tree_cfg.c_ucb * exploration


def _build_expansion_request(
    node: TreeNode, runtime: _RolloutRuntime
) -> tuple[Messages, int]:
    return (
        build_messages(node.state.solver, turns_remaining=node.state.steps_remaining),
        runtime.tree_cfg.k_children * runtime.tree_cfg.overgenerate_factor,
    )


def _expand_with_samples(
    node: TreeNode, samples: list[MoveSample], runtime: _RolloutRuntime
) -> list[TreeNode]:
    """Add unseen proposals; real observations can replace synthetic samples."""
    stats, cfg = runtime.stats, runtime.tree_cfg
    stats.total_proposed += len(samples)
    stats.invalid_json_samples += sum(s.action is None for s in samples)
    existing = {_sample_key(c): c for c in node.children}
    stats.duplicate_samples += len(samples) - len(
        {_sample_key(s) for s in samples} - existing.keys()
    )
    fresh: list[MoveSample] = []
    for sample in samples:
        old = existing.get(_sample_key(sample))
        if old is not None:
            if old.forced:
                old.forced = False
                old.sampled_action_text = sample.text
                old.logp_old = sample.logp_old
            continue
        fresh.append(sample)
    selected = _dedup_samples(fresh, cfg)
    if cfg.force_action_diversity:
        selected = _ensure_action_diversity(
            selected, fresh, node.state, cfg, runtime.phi_cache
        )
    new_children = []
    for sample in selected:
        if _sample_key(sample) in existing and cfg.require_unique_actions:
            continue
        if len(runtime.all_nodes) >= cfg.max_nodes_per_tree:
            break
        child = _make_child(node, sample, runtime)
        node.children.append(child)
        runtime.all_nodes.append(child)
        new_children.append(child)
        if cfg.require_unique_actions:
            existing[_sample_key(sample)] = child
    stats.expansion_calls += 1
    stats.resample_calls += int(node.expansion_attempts > 0)
    stats.empty_expansions += int(not new_children)
    node.expansion_attempts += 1
    node.expanded = True
    return new_children


def _dedup_samples(samples: Sequence[MoveSample], cfg: TreeConfig) -> list[MoveSample]:
    selected: list[MoveSample] = []
    seen = set()
    for sample in samples:
        key = _sample_key(sample)
        if cfg.require_unique_actions and key in seen:
            continue
        seen.add(key)
        selected.append(sample)
        if len(selected) >= cfg.k_children:
            break
    return selected


def _sample_key(sample: MoveSample | TreeNode) -> _SampleKey:
    action = sample.sampled_action if isinstance(sample, TreeNode) else sample.action
    raw = sample.sampled_action_text if isinstance(sample, TreeNode) else sample.text
    return ("INVALID", raw) if action is None else (action.kind, action.id)


def _phi_of_set(n: int, current: tuple[int, ...], cache: _PhiCache) -> int:
    key = (n, current)
    if key not in cache:
        cache[key] = len(greedy_fill(n, current))
    return cache[key]


def _phi(state: TreeEnvState, cache: _PhiCache) -> int:
    return _phi_of_set(state.n, tuple(state.solver.current), cache)


def _forced_sample(
    state: TreeEnvState, kind: str, cache: _PhiCache
) -> _ForcedMoveSample:
    options = (
        state.solver.add_options() if kind == ADD else state.solver.remove_options()
    )
    current = tuple(state.solver.current)

    def rank(item: tuple[int, int]) -> tuple[int, int, int]:
        menu_id, value = item
        post = (
            tuple(sorted((*current, value)))
            if kind == ADD
            else tuple(x for x in current if x != value)
        )
        return (
            int(post not in state.path_set_hashes),
            _phi_of_set(state.n, post, cache),
            -menu_id,
        )

    menu_id, _ = max(enumerate(options), key=rank)
    return _ForcedMoveSample(
        f'{{"action":"{kind}","id":{menu_id}}}', Action(kind, menu_id)
    )


def _ensure_action_diversity(
    selected: list[MoveSample],
    raw_samples: Sequence[MoveSample],
    state: TreeEnvState,
    tree_cfg: TreeConfig,
    phi_cache: _PhiCache,
) -> list[MoveSample]:
    """Prefer observed missing action kinds; synthesize only if none were proposed."""
    add_len, remove_len = (
        len(state.solver.add_options()),
        len(state.solver.remove_options()),
    )

    def legal_kind(sample: MoveSample) -> str | None:
        action = sample.action
        if action is None:
            return None
        valid, _ = validate_action(action, add_len, remove_len, done_allowed(add_len))
        return action.kind if valid else None

    result = list(selected)
    for kind, count, force in (
        (ADD, add_len, tree_cfg.force_add_synthetic),
        (REMOVE, remove_len, tree_cfg.force_remove_synthetic),
    ):
        kinds = [legal_kind(s) for s in result]
        if not count or kind in kinds:
            continue
        observed = next((s for s in raw_samples if legal_kind(s) == kind), None)
        if observed is not None:
            victim = _diversity_swap_index(kinds)
            if victim is None:
                result.append(observed)
            else:
                result[victim] = observed
        elif force:
            result.append(_forced_sample(state, kind, phi_cache))
    return result


def _diversity_swap_index(kinds: list[str | None]) -> int | None:
    counts = Counter(kinds)
    return next(
        (i for i, kind in enumerate(kinds) if kind is None or counts[kind] > 1), None
    )


def _make_child(
    node: TreeNode, sample: MoveSample, runtime: _RolloutRuntime
) -> TreeNode:
    if sample.action is None:
        from dataclasses import replace

        state = replace(
            node.state,
            solver=node.state.solver.clone(),
            steps_remaining=node.state.steps_remaining - 1,
        )
        child = TreeNode(
            state,
            parent=node,
            terminal=True,
            invalid=True,
            leaf_reason=f"invalid_json:{sample.parse_error}",
        )
    else:
        outcome = step_json(node.state, sample.action)
        child = TreeNode(
            outcome.state,
            parent=node,
            terminal=outcome.terminal,
            invalid=outcome.invalid,
            noop=outcome.noop,
            leaf_reason=outcome.reason,
        )
        runtime.stats.parsed_actions += 1
        runtime.stats.remove_actions += int(sample.action.kind == REMOVE)
        runtime.stats.noop_actions += int(outcome.noop)
        runtime.stats.done_while_addable += int(outcome.reason == "done_while_addable")
        runtime.stats.ancestor_revisits += int(is_ancestor_cycle(outcome.state))
    child.depth = node.depth + 1
    child.sampled_action = sample.action
    child.sampled_action_text = sample.text
    child.logp_old = sample.logp_old
    child.forced = isinstance(sample, _ForcedMoveSample)
    child.n_visits = 1
    runtime.stats.created_children += 1
    runtime.stats.forced_children += int(child.forced)
    if not (child.terminal or child.invalid or child.noop):
        key = anchor_key(child.state)
        if key in runtime.cache:
            child.canonical = runtime.cache[key]
            child.transposition = True
            child.cutoff_reason = "transposition"
        else:
            runtime.cache[key] = child
    return child


def _node_leaf_reward(
    node: TreeNode, cfg: RewardConfig, phi_cache: _PhiCache | None = None
) -> float:
    root = node
    while root.parent is not None:
        root = root.parent
    cache = phi_cache if phi_cache is not None else {}
    use_phi = cfg.reward_mode == "phi" and not node.invalid and not node.noop
    return leaf_reward(
        node.state.n,
        node.state.solver.current,
        invalid=node.invalid or node.noop,
        cfg=cfg,
        seed_size=root.state.seed_size,
        optimum=node.state.optimal_size,
        phi_leaf=_phi(node.state, cache) if use_phi else None,
        phi_root=_phi(root.state, cache) if use_phi else None,
        steps_used=node.depth,
        horizon=root.state.steps_remaining,
    )


def _backprop_path(node: TreeNode, rep_value: float) -> None:
    """Record only actual traversal traffic; value synchronization never adds visits."""
    while node is not None:
        node.n_visits += 1
        node.value_sum += rep_value
        node = node.parent


def _assign_credit(
    root: TreeNode,
    tree_cfg: TreeConfig,
    reward_cfg: RewardConfig,
    phi_cache: _PhiCache | None = None,
) -> None:
    """Back up continuations by depth, then combine each arrival's prefix incumbent."""
    nodes = collect_tree_nodes(root)
    levels: dict[int, list[TreeNode]] = {}
    for node in nodes:
        node.own_value = _node_leaf_reward(node, reward_cfg, phi_cache)
        previous = node.parent.path_value if node.parent is not None else node.own_value
        node.path_value = max(previous, node.own_value)
        levels.setdefault(node.depth, []).append(node)

    def edge_value(child: TreeNode) -> float:
        cost = (
            reward_cfg.remove_step_cost
            if child.sampled_action and child.sampled_action.kind == REMOVE
            else 0.0
        )
        return child.continuation_value - cost

    for depth in sorted(levels, reverse=True):
        for node in levels[depth]:
            if node.canonical is not None:
                continue
            downstream = [edge_value(child) for child in node.children]
            node.continuation_value = (
                max(
                    node.own_value,
                    backup(downstream, tree_cfg.backup_rule, tree_cfg.gamma),
                )
                if downstream
                else node.own_value
            )
        for node in levels[depth]:
            if node.canonical is not None:
                node.continuation_value = node.canonical.continuation_value
            value = edge_value(node)
            if reward_cfg.reward_mode == "budget" and not (node.invalid or node.noop):
                value = max(node.path_value, value)
            node.credit = node.q_value = value


def _assign_advantages(
    root: TreeNode, runtime: _RolloutRuntime, normalize_std: bool = True
) -> None:
    """GRPO compares observed actions only; improved synthetic actions get weighted CE."""
    stats = runtime.stats
    stats.advantage_groups = stats.zero_variance_groups = 0
    for node in collect_tree_nodes(root):
        node.advantage = None
        node.imitation_weight = 0.0
    for node in collect_tree_nodes(root):
        if not node.children:
            continue
        group = [c for c in node.children if not c.forced and not c.noop]
        if group:
            stats.advantage_groups += 1
            advantages = local_advantages(
                [c.credit for c in group], normalize_std=normalize_std
            )
            if runtime.reward_cfg.shape_lambda:
                _assign_shaped_group(node, group, advantages, runtime)
            elif advantages is None:
                stats.zero_variance_groups += 1
            else:
                for child, value in zip(group, advantages, strict=True):
                    child.advantage = value
        baseline = max(
            node.path_value,
            sum(c.credit for c in group) / len(group) if group else node.path_value,
        )
        for child in node.children:
            if child.forced and not (child.invalid or child.noop):
                child.imitation_weight = min(1.0, max(0.0, child.credit - baseline))


def _assign_shaped_group(
    node: TreeNode,
    group: list[TreeNode],
    terminal: list[float] | None,
    runtime: _RolloutRuntime,
) -> None:
    """Historical opt-in Phi shaping; not permitted with the budget objective."""
    values = [_phi(c.state, runtime.phi_cache) for c in group]
    if terminal is None and len(set(values)) == 1:
        runtime.stats.zero_variance_groups += 1
        return
    mean = sum(values) / len(values)
    denominator = max(1, node.state.optimal_size - node.state.seed_size)
    for i, child in enumerate(group):
        child.advantage = (
            terminal[i] if terminal else 0.0
        ) + runtime.reward_cfg.shape_lambda * (values[i] - mean) / denominator
