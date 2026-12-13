"""Environment-independent budgeted UCB search.

Path-local visits and prefix rewards are separate from shared continuation values.
All proposals retain their origin; synthetic edges never acquire fake logprobs.
"""

import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass, field, replace

from .api import Proposal, SearchConfig
from .policies import action_candidates
from .repair_planning import observe, set_context

SEARCH_SEMANTICS = "call_bounded_focus_matched_returns_v2"
LEGACY_SEARCH_SEMANTICS = "turn_focus_final_credit_v1"


@dataclass(eq=False)
class Node:
    env: object
    parent: "Node | None" = None
    proposal: Proposal | None = None
    children: list = field(default_factory=list)
    canonical: "Node | None" = None
    depth: int = 0
    visits: int = 1
    attempts: int = 0
    own: float = 0.0
    prefix: float = 0.0
    continuation: float = 0.0
    credit: float = 0.0
    invalid: bool = False
    terminal: bool = False
    exhausted: bool = False
    advantage: float = 0.0
    imitation_weight: float = 0.0
    sample_count: int = 0
    local_calls: int = 0
    return_history: list = field(default_factory=list)
    training_credit: float | None = None
    comparison_calls: int | None = None
    advantage_ready: bool = False
    planning: dict = field(default_factory=dict)
    geometry_history: dict = field(default_factory=dict, repr=False)
    geometry: bytes | None = field(default=None, repr=False)
    repair_allocated: bool = False


def matched_returns(children):
    """Compare path-local evidence at equal inference effort; unsearched is unknown."""
    if len(children) < 2:
        return None
    continuing = [c for c in children if not c.terminal]
    budget = min((c.local_calls for c in continuing), default=0)
    if continuing and not budget:
        return None
    values = []
    for child in children:
        value = next(value for calls, value in reversed(child.return_history) if calls <= budget)
        values.append(value if child.invalid else max(child.prefix, value))
    return budget, values


def assign_advantages(nodes):
    for node in nodes:
        node.advantage = node.imitation_weight = 0.0
        node.training_credit = node.comparison_calls = None
        node.advantage_ready = False
    for node in nodes:
        observed = [c for c in node.children if c.proposal.origin == "policy"]
        comparison = matched_returns(observed)
        if comparison is not None:
            budget, values = comparison
            mean = sum(values)/len(values)
            std = math.sqrt(sum((v-mean)**2 for v in values)/len(values))
            for child, value in zip(observed, values, strict=True):
                child.training_credit, child.comparison_calls = value, budget
                child.advantage_ready = True
                child.advantage = (value-mean)/(std+1e-8) if std else 0.0
        for child in node.children:
            if child.proposal.origin != "synthetic" or child.invalid:
                continue
            comparison = matched_returns([*observed, child])
            if comparison is not None:
                budget, values = comparison
                baseline = max(node.prefix, sum(values[:-1])/len(values[:-1]))
                child.training_credit, child.comparison_calls = values[-1], budget
                child.imitation_weight = min(1.0, max(0.0, values[-1]-baseline))


@dataclass
class SearchResult:
    root: Node
    best: Node
    nodes: list[Node]
    calls: int
    stop_reason: str
    raw_proposals: int
    duplicate_proposals: int
    best_by_calls: dict = field(default_factory=dict)
    planning_stats: dict = field(default_factory=dict)

    @property
    def solution(self):
        return self.best.env.best_solution()

    def summary(self):
        info = self.root.env.info()
        return {
            "best_objective": self.best.env.info()["best_objective"],
            "initial_objective": self.root.env.info()["best_objective"],
            "calls": self.calls,
            "nodes": len(self.nodes),
            "max_depth": max(n.depth for n in self.nodes),
            "stop_reason": self.stop_reason,
            "raw_proposals": self.raw_proposals,
            "duplicate_proposals": self.duplicate_proposals,
            "best_size_by_calls": self.best_by_calls,
            "planning_stats": self.planning_stats,
            "search_semantics": SEARCH_SEMANTICS,
            "solution": self.solution,
            "search_scope": info.get(
                "search_scope", (info.get("reference") or {}).get("scope")
            ),
            "reference": info.get("reference"),
            "problem_reference": info.get("problem_reference"),
        }

    def trace(self):
        index = {id(n): i for i, n in enumerate(self.nodes)}
        return [
            {
                "id": index[id(n)],
                "parent": index.get(id(n.parent)),
                "canonical": index.get(id(n.canonical)),
                "depth": n.depth,
                "remaining": n.env.state.remaining,
                "action": n.proposal.text if n.proposal else None,
                "origin": n.proposal.origin if n.proposal else None,
                "objective": n.env.info()["objective"],
                "credit": n.credit,
                "advantage": n.advantage,
                "imitation_weight": n.imitation_weight,
                "sample_count": n.sample_count,
                "local_calls": n.local_calls,
                "return_history": n.return_history,
                "training_credit": n.training_credit,
                "comparison_calls": n.comparison_calls,
                "advantage_ready": n.advantage_ready,
                "invalid": n.invalid,
            }
            for n in self.nodes
        ]


class TreeSearch:
    def __init__(self, config=SearchConfig()):
        self.config = config

    def run(self, env, policy, *, seed=17, deadline=None, trace=None, on_incumbent=None):
        import time

        cfg = self.config
        rng = random.Random(seed)
        initial = env.clone()
        initial.limit_budget(cfg.horizon)  # The true budget is also visible in prompts.
        horizon = initial.state.remaining
        seed_size = initial.info()["best_objective"]
        root = Node(initial, terminal=initial.state.terminated or not horizon, return_history=[(0, 0.0)])
        if cfg.repair_planning:
            root.planning, root.geometry_history, root.geometry = observe(initial,{})
            if not root.planning:
                raise ValueError("repair planning requires environment planning information")
        nodes = [root]
        cache = {initial.key(): root}
        focus = None
        focus_until = 0
        focus_call_limit = 0
        incumbent = seed_size
        best_by_calls = {"0":seed_size}
        jam_actions = Counter()
        visited_jams = set()
        incumbent_jam_actions = Counter()
        incumbent_jams = set()
        return_edges = 0
        completion_focus = False
        jammed_seen = {root.geometry} if cfg.repair_planning else set()
        repair_frontier = []
        calls = raw_count = duplicates = 0
        stop = "expansion_budget"
        node_ids = {root: 0}
        selection = []
        if trace is not None:
            trace("search_start", config=asdict(cfg), seed=seed, deadline=deadline, horizon=horizon,
                  search_semantics=SEARCH_SEMANTICS)
            trace.snapshot(nodes)

        def used(node):
            # Turns spent, not tree depth: some environments make sub-decisions free.
            return horizon - node.env.state.remaining

        def promising(node):
            bound = node.planning.get("completion_lower_bound")
            return (bound is not None and bound > incumbent and not node.planning.get("no_progress_return")
                    and bound-node.planning["current_size"] <= node.env.state.remaining)

        def repair_choice():
            candidates = [n for n in nodes if not n.attempts and not n.terminal and not n.exhausted and promising(n)]
            if candidates:
                return max(candidates,key=lambda n:(n.planning["completion_lower_bound"],n.credit,n.sample_count))
            for candidate in repair_frontier:
                if not candidate.repair_allocated and not candidate.exhausted:
                    candidate.repair_allocated = True
                    chosen = visit(candidate)
                    if chosen is not None:
                        return chosen
            return visit(root)

        def resample(node):
            if not getattr(node.env, "action_exhaustive", True):
                return node.attempts < cfg.resamples
            seen = {c.proposal.action for c in node.children if not c.invalid}
            return node.attempts < cfg.resamples and any(
                a not in seen for a in action_candidates(node.env)
            )

        def visit(node):
            if (
                node.terminal
                or node.invalid
                or node.canonical is not None
                or node.exhausted
            ):
                return None
            if not node.env.state.remaining:
                node.exhausted = True
                return None
            retry = resample(node)
            unexpanded = any(not c.attempts and not c.terminal and c.canonical is None
                             for c in node.children)
            if not node.attempts or retry and not unexpanded and node.visits >= 2**node.attempts:
                return node
            total = sum(c.sample_count + 1 for c in node.children)
            def score(c):
                return (
                    c.credit
                    + cfg.exploration
                    * ((c.sample_count + 1) / total * math.sqrt(node.visits + 1) / (c.visits + 1)
                       if cfg.policy_prior else math.sqrt(math.log(node.visits + 1) / (c.visits + 1)))
                )
            # A prior is not evidence against a child that has never been searched.
            ranked = sorted(node.children, key=lambda c: (c.attempts == 0, score(c)), reverse=True)
            if trace is not None:
                selection.append(dict(node=node_ids[node], retry=retry,
                                      ranked=[dict(node=node_ids[c], unexpanded=c.attempts == 0,
                                                   score=score(c)) for c in ranked]))
            for child in ranked:
                found = visit(child)
                if found is not None:
                    return found
            if retry:
                return node
            node.exhausted = True
            return None

        def backup():
            # Free sub-decisions can reach a transposition at a different depth.
            done, active, stack = set(), set(), [(root, False)]
            while stack:
                node, ready = stack.pop()
                if node in done:
                    continue
                dependencies = [node.canonical] if node.canonical else node.children
                if not ready:
                    if node in active:
                        raise ValueError("environment keys produced a continuation cycle")
                    active.add(node)
                    stack.append((node, True))
                    stack.extend((child, False) for child in dependencies if child not in done)
                    continue
                node.continuation = (node.canonical.continuation if node.canonical else
                                     max([node.own, *[c.continuation for c in node.children]]))
                node.credit = node.own if node.invalid else max(node.prefix, node.continuation)
                active.remove(node)
                done.add(node)

        while calls < cfg.expansions:
            if deadline is not None and time.time() >= deadline:
                stop = "walltime_budget"
                break
            if len(nodes) >= cfg.max_nodes:
                stop = "node_budget"
                break
            node = focus
            previous_focus = node_ids.get(focus)
            selection = []
            focus = None
            if (cfg.repair_planning and node is not None and not node.terminal and promising(node)
                    and (calls >= focus_call_limit or used(node) >= focus_until)):
                focus_until = min(horizon,used(node)+cfg.lookahead)
                focus_call_limit = min(cfg.expansions,calls+cfg.lookahead)
                completion_focus = True
                if trace is not None:
                    selection.append(dict(node=node_ids[node],order="certified_completion_continuation"))
            if (
                node is None
                or node.terminal
                or node.canonical is not None
                or used(node) >= focus_until
                or calls >= focus_call_limit
                or cfg.repair_planning and completion_focus and not promising(node)
            ):
                # Keep deep partial constructions, but switch to another frontier at the call cap.
                alternatives = ([] if cfg.frontier_from_root else
                                [c for c in nodes if c is not node and not c.attempts
                                 and not c.terminal and c.canonical is None and not c.exhausted])
                switched = previous_focus is not None and alternatives
                if cfg.repair_planning:
                    node = repair_choice()
                else:
                    node = (max(alternatives, key=lambda c: (c.credit, c.env.info()["objective"],
                                                            c.depth, c.sample_count if cfg.policy_prior else 0))
                            if switched else visit(root))
                if node is None:
                    stop = "sampled_frontier_exhausted"
                    break
                focus_until = min(horizon, used(node) + cfg.lookahead)
                focus_call_limit = calls + cfg.lookahead
                completion_focus = cfg.repair_planning and promising(node)
                if trace is not None and switched:
                    selection.append(dict(frontier=[node_ids[c] for c in alternatives], chosen=node_ids[node],
                                          order="credit,objective,depth,sample_count"))
            proposal_seed = rng.randrange(2**31)
            if cfg.repair_planning:
                context = set_context(node.env,node.planning,remaining=cfg.expansions-calls,
                    budget_kind="search_expansions",attempt=node.attempts,incumbent=incumbent)
                if trace is not None:
                    trace("planning_context",node=node_ids[node],context=context)
            if trace is not None:
                trace("selection", call=calls, node=node_ids[node], previous_focus=previous_focus,
                      focus_until=focus_until, focus_call_limit=focus_call_limit,
                      used=used(node), traversal=selection, seed=proposal_seed)
            raw = list(
                policy.propose(
                    node.env, cfg.children * cfg.overgenerate, proposal_seed
                )
            )
            if trace is not None:
                trace("proposals", call=calls, node=node_ids[node], proposals=raw)
            raw_count += len(raw)
            if (cfg.repair_planning and node.planning.get("jammed") and not node.planning.get("proven_optimum")
                    and not node.planning.get("no_progress_return") and node.geometry!=root.geometry):
                visited_jams.add(node.geometry)
                at_incumbent=node.planning["current_size"]>=incumbent
                if at_incumbent:incumbent_jams.add(node.geometry)
                for sample in raw:
                    action=node.env.parse_action(sample.text)
                    kind=(node.env.action_dict(action)["action"] if action is not None and action==sample.action
                          and node.env.is_legal(action) else "INVALID")
                    jam_actions[str(kind)]+=1
                    if at_incumbent:incumbent_jam_actions[str(kind)]+=1
            seen = {
                c.proposal.action
                if c.proposal.action is not None
                else c.proposal.text: c
                for c in node.children
            }
            fresh = []
            counts = Counter()
            for sample in raw:
                if (
                    sample.action is not None
                    and node.env.parse_action(sample.text) != sample.action
                ):
                    sample = replace(sample, action=None)
                key = sample.action if sample.action is not None else sample.text
                counts[key] += 1
                if key in seen:
                    duplicates += 1
                    old = seen[key]
                    if (
                        isinstance(old, Node)
                        and old.proposal.origin == "synthetic"
                        and sample.origin == "policy"
                    ):
                        old.proposal = sample
                    continue
                seen[key] = sample
                fresh.append(sample)
            for child in node.children:
                key = child.proposal.action if child.proposal.action is not None else child.proposal.text
                child.sample_count += counts[key]
            selected = fresh[: cfg.children]
            selection_reasons = ["fresh_prefix"]*len(selected)
            legal = action_candidates(node.env)
            for kind in cfg.force_kinds:
                options = [
                    a for a in legal if node.env.action_dict(a)["action"] == kind
                ]

                def has_kind(sample):
                    if sample.action in options:
                        return True
                    return (
                        sample.action is not None
                        and not getattr(node.env, "action_exhaustive", True)
                        and node.env.is_legal(sample.action)
                        and node.env.action_dict(sample.action)["action"] == kind
                    )

                if any(has_kind(s) for s in selected):
                    continue
                observed = next((s for s in fresh if has_kind(s)), None)
                if observed is not None:
                    selected.append(observed)
                    selection_reasons.append("forced_kind_observed")
                else:
                    choices = [
                        a
                        for a in options
                        if not any(c.proposal.action == a for c in node.children)
                    ]
                    if choices:
                        a = choices[0]
                        selected.append(
                            Proposal(
                                a,
                                json.dumps(
                                    node.env.action_dict(a), separators=(",", ":")
                                ),
                                "synthetic",
                            )
                        )
                        selection_reasons.append("forced_kind_synthetic")
            if trace is not None:
                trace("filter", call=calls, node=node_ids[node], fresh=fresh, selected=selected,
                      selection_reasons=selection_reasons, candidate_actions=legal,
                      action_exhaustive=getattr(node.env, "action_exhaustive", True),
                      counts=[dict(key=key, count=count) for key, count in counts.items()])
            new = []
            for sample in selected:
                if len(nodes) >= cfg.max_nodes:
                    break
                child_env = node.env.clone()
                _, reward, terminated, truncated, info = child_env.step(
                    sample.action if sample.action is not None else -1
                )
                invalid = bool(info["invalid_action"])
                child = Node(
                    child_env,
                    parent=node,
                    proposal=sample,
                    depth=node.depth + 1,
                    invalid=invalid,
                    terminal=invalid or terminated or truncated,
                    sample_count=counts[sample.action if sample.action is not None else sample.text],
                )
                gain = max(0, info["objective"] - seed_size)
                if info["best_objective"] > incumbent:
                    incumbent = info["best_objective"]
                    if on_incumbent is not None:
                        on_incumbent(child_env, incumbent, calls+1)
                child.own = (
                    cfg.invalid_reward
                    if invalid
                    else gain
                    + (
                        cfg.efficiency_bonus * (horizon - used(child)) / horizon
                        if gain
                        else 0
                    )
                )
                child.prefix = max(node.prefix, child.own)
                child.return_history = [(0, child.own)]
                if cfg.repair_planning:
                    child.planning, child.geometry_history, child.geometry = observe(child_env,node.geometry_history)
                    return_edges+=int(not child.terminal and child.planning.get("no_progress_return",False))
                    geometry = child.geometry
                    if (not child.terminal and child.planning.get("jammed") and not child.planning.get("proven_optimum")
                            and geometry not in jammed_seen):
                        jammed_seen.add(geometry)
                        repair_frontier.append(child)
                # Global inference budget and path history affect the new prompt, so its nodes do not alias.
                if not child.terminal and not cfg.repair_planning:
                    key = child_env.key()
                    if key in cache:
                        child.canonical = cache[key]
                    else:
                        cache[key] = child
                nodes.append(child)
                node_ids[child] = len(nodes)-1
                node.children.append(child)
                new.append(child)
                if trace is not None:
                    trace("transition", call=calls, parent=node_ids[node], child=node_ids[child],
                          action=sample.action, reward=reward, terminated=terminated, truncated=truncated, info=info)
            calls += 1
            if calls & (calls-1) == 0:
                best_by_calls[str(calls)] = incumbent
            node.attempts += 1
            backup()
            observed_return = max((c.own for c in new), default=node.own)
            current = node
            while current is not None:
                current.visits += 1
                current.local_calls += 1
                if observed_return > current.return_history[-1][1]:
                    current.return_history.append((current.local_calls, observed_return))
                current = current.parent
            viable = [c for c in new if not c.terminal and c.canonical is None]
            if viable:
                if cfg.repair_planning:
                    focus = max(viable,key=lambda c:(promising(c), not c.planning["no_progress_return"], c.credit,
                        c.planning["completion_lower_bound"] if promising(c) else 0,
                        c.sample_count if cfg.policy_prior else 0))
                    completion_focus = completion_focus or promising(focus)
                elif cfg.follow_proposal_order:
                    focus = viable[0]
                else:
                    focus = max(viable, key=lambda c: (c.credit, c.env.info()["objective"],
                                                         c.sample_count if cfg.policy_prior else 0))
            elif (cfg.repair_planning and node.planning.get("jammed") and not node.planning.get("proven_optimum")
                    and not node.planning.get("no_progress_return") and resample(node)):
                focus = node
            if trace is not None:
                trace.snapshot(nodes)
                trace("expansion_end", call=calls-1, node=node_ids[node],
                      new_nodes=[node_ids[c] for c in new], next_focus=node_ids.get(focus))
        backup()
        assign_advantages(nodes)
        best = max(
            (n for n in nodes if not n.invalid),
            key=lambda n: (n.env.info()["best_objective"], -n.depth),
        )
        best_by_calls[str(calls)] = incumbent
        planning_stats=(dict(non_root_jam_geometries=len(visited_jams),non_root_jam_actions=dict(jam_actions),
                             incumbent_jam_geometries=len(incumbent_jams),incumbent_jam_actions=dict(incumbent_jam_actions),
                             no_progress_return_edges=return_edges) if cfg.repair_planning else {})
        result = SearchResult(root, best, nodes, calls, stop, raw_count, duplicates,best_by_calls,planning_stats)
        if trace is not None:
            trace.snapshot(nodes)
            trace("search_end", best=node_ids[best], summary=result.summary())
        return result


def search(env, policy, config=SearchConfig(), **kwargs):
    return TreeSearch(config).run(env, policy, **kwargs)
