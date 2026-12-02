"""Independent, equal-budget on-policy trajectories with group-relative returns."""

import math
import random
import time

from .learning import Example
from .repair_planning import observe, set_context

COLLECTOR_SEMANTICS = "independent_group_returns_certified_stop_v2"


def collect_group(env, policy, *, group_size=8, decisions=256, seed=17, deadline=None):
    if type(group_size) is not int or group_size < 2 or type(decisions) is not int or decisions < 1:
        raise ValueError("at least two trajectories and a positive decision budget are required")
    envs = [env.clone() for _ in range(group_size)]
    rng = random.Random(seed)
    streams = [random.Random(rng.randrange(2**31)) for _ in envs]
    paths = [[] for _ in envs]
    histories = [{} for _ in envs]
    reasons = [None]*group_size
    initial = env.info()["best_objective"]
    upper = env.info().get("reference", {}).get("upper")
    if upper is not None and initial >= upper:
        reasons = ["certified_upper"]*group_size
    for decision in range(decisions):
        if deadline is not None and time.time() >= deadline:
            for i in range(group_size):
                if reasons[i] is None:
                    reasons[i] = "walltime_budget"
            break
        active = [i for i, e in enumerate(envs) if reasons[i] is None
                  and not e.state.terminated and e.state.remaining > 0]
        if not active:
            break
        seeds = [streams[i].randrange(2**31) for i in active]
        contexts = {}
        for i in active:
            status, histories[i], _ = observe(envs[i], histories[i])
            contexts[i] = set_context(envs[i],status,remaining=decisions-decision,budget_kind="trajectory_decisions")
        batch = getattr(policy, "propose_batch", None)
        samples = (batch([envs[i] for i in active], seeds) if batch is not None else
                   [policy.propose(envs[i], 1, s)[0] for i, s in zip(active, seeds, strict=True)])
        for i, sample, sample_seed in zip(active, samples, seeds, strict=True):
            if sample.origin != "policy":
                raise ValueError("group trajectories require actual policy samples")
            state = envs[i].state
            action = envs[i].parse_action(sample.text)
            if action != sample.action:
                action = None
            _, reward, terminated, truncated, info = envs[i].step(action if action is not None else -1)
            paths[i].append(dict(proposal=sample, seed=sample_seed, state=state, reward=reward,
                                  info=info, terminated=terminated, truncated=truncated))
            if contexts[i] is not None:
                paths[i][-1]["planning_context"] = contexts[i]
            if info["invalid_action"]:
                reasons[i] = "invalid_action"
            elif upper is not None and info["best_objective"] >= upper:
                reasons[i] = "certified_upper"
            elif terminated:
                reasons[i] = "terminal"
            elif truncated:
                reasons[i] = "environment_budget"
    reasons = [reason or ("terminal" if e.state.terminated else "environment_budget"
                          if not e.state.remaining else "decision_budget")
               for reason, e in zip(reasons, envs, strict=True)]
    returns = [e.info()["best_objective"]-initial for e in envs]
    # Invalid syntax/legality must not gain an advantage by ending an unproductive path early.
    returns = [value-1.0 if reason == "invalid_action" else float(value)
               for value, reason in zip(returns, reasons, strict=True)]
    complete = "walltime_budget" not in reasons
    mean = sum(returns)/group_size
    std = math.sqrt(sum((value-mean)**2 for value in returns)/group_size)
    advantages = [(value-mean)/(std+1e-8) if complete and std else 0.0 for value in returns]
    examples = []
    for path, advantage in zip(paths, advantages, strict=True):
        if not advantage:
            continue
        for row in path:
            proposal = row["proposal"]
            if proposal.token_ids and proposal.old_logprobs:
                examples.append(Example(proposal.prompt_ids, proposal.token_ids,
                                        proposal.old_logprobs, advantage))
    return dict(format=COLLECTOR_SEMANTICS, seed=seed, decisions=decisions, group_size=group_size,
                complete=complete, initial_size=initial, returns=returns, advantages=advantages,
                paths=paths, reasons=reasons, examples=examples,
                solutions=[e.best_solution() for e in envs],
                best_sizes=[e.info()["best_objective"] for e in envs])
