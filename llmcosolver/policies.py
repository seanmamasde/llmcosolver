"""Small policy interface; CPU baselines never fabricate neural behavior logprobs."""

import json
import random

import numpy as np

from .api import Proposal


def action_candidates(env):
    if callable(getattr(env, "candidate_actions", None)):
        return env.candidate_actions()
    return [int(a) for a in np.flatnonzero(env.mask())]


class RandomPolicy:
    def propose(self, env, count, seed):
        legal = action_candidates(env)
        if not legal:
            return []
        rng = random.Random(seed)
        return [
            Proposal(
                a, json.dumps(env.action_dict(a), separators=(",", ":")), "baseline"
            )
            for a in rng.choices(legal, k=count)
        ]


class GreedyPolicy:
    """One-step feasible growth and remaining action diversity, without target access."""

    def propose(self, env, count, seed):
        rng = random.Random(seed)
        ranked = []
        for a in action_candidates(env):
            child = env.clone()
            _, _, _, _, info = child.step(a)
            ranked.append(
                (info["objective"], len(action_candidates(child)), rng.random(), a)
            )
        ranked.sort(reverse=True)
        actions = [r[-1] for r in ranked[:count]]
        return [
            Proposal(
                a, json.dumps(env.action_dict(a), separators=(",", ":")), "baseline"
            )
            for a in actions
        ]


class CallablePolicy:
    """Wrap a local/remote text proposer. No sampling probabilities means IL-only."""

    def __init__(self, generate):
        self.generate = generate

    def propose(self, env, count, seed):
        return [
            Proposal(env.parse_action(text), text, "baseline")
            for text in self.generate(env.messages(), count, seed)
        ]
