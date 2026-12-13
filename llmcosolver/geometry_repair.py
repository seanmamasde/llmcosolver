"""Single-item repair in a fixed coordinate pool, with a bounded next-token menu."""

import json
import math
import random

from extremal import ConstructionEnv

from .api import Proposal
from .backends import ContextBudgetExceeded
from .ssset.width_search import LETTERS


class RepairEnv(ConstructionEnv):
    """Keep opening progress and the last edit local to each branch."""

    def reset(self, **kwargs):
        self.opened = False
        self.last_edit = None
        return super().reset(**kwargs)

    def step(self, action):
        result = super().step(action)
        if not result[-1]['invalid_action'] and action != 2 * self.size:
            self.last_edit = int(action) % self.size
            if not self.opened and action < self.size and hasattr(self, 'repair_frontier'):
                held = set(self.state.selected).intersection(self.repair_frontier)
                self.opened = len(held) >= self.frontier_min
        return result

    def key(self):
        return super().key(), self.opened, self.last_edit


def open_exchange(env, rng):
    """Screen for the cheapest entrants outside this branch's current and best sets."""
    state = env.state
    if not env.size or env.rank_mask is not None or state.remaining < 2:
        return None
    costs = env.blocker_counts(range(env.size))
    costs[list(state.selected)] = costs[list(state.best)] = env.size + 1
    cost = int(costs.min())
    if cost > env.size or cost >= state.remaining:
        return None
    candidates = (costs == cost).nonzero()[0].tolist()
    if not cost:
        # Only restores need screening. All free newcomers are already eligible.
        offered = set(env.candidate_actions())
        restores = offered.intersection(state.best)
        if restores:
            newcomers = sum(1 << i for i in candidates)
            for i in restores:
                if env.domain.conflicts(i) & newcomers:
                    offered.remove(i)
        return offered
    rng.shuffle(candidates)
    held = sum(1 << i for i in state.selected)
    forbidden = 0
    for i in candidates:
        if not (forbidden >> i & 1):
            forbidden |= env.domain.conflicts(i)
            if (forbidden & held).bit_count() >= len(LETTERS):
                break
    moves = {env.size + i for i in state.selected if forbidden >> i & 1}
    if len(moves) < 3:
        choices = [env.size + i for i in state.selected if env.size + i not in moves]
        moves.update(rng.sample(choices, min(len(choices), 3 - len(moves))))
    return moves or None


def opening_moves(env, rng):
    """Expose the blockers of the nearest requested alternatives before refilling."""
    if getattr(env, 'repair_version', None) == 6:
        return open_exchange(env, rng)
    frontier = getattr(env, 'repair_frontier', ())
    if not frontier or getattr(env, 'opened', False):
        return None
    held = set(env.state.selected).intersection(frontier)
    if len(held) >= env.frontier_min:
        return None
    forbidden = 0
    for i in held:
        forbidden |= env.domain.conflicts(i)
    ids = [i for i in frontier if not (forbidden >> i & 1)] if forbidden else frontier
    if not ids:
        return None
    counts = env.blocker_counts(ids)
    cost = counts.min()
    if cost >= env.state.remaining:
        return None
    choices = [ids[j] for j in (counts == cost).nonzero()[0]]
    if not cost:
        if env.rank_mask is None:
            return set(choices)
        allowed = {i for i in choices if env.rank_mask[i]}
        if allowed:
            return allowed
        # Clearing a used coordinate drops the rank by at least one, even for a dependent selection.
        cuts = []
        for j in range(len(env.domain.items[0])):
            cut = {i for i in env.state.selected if env.domain.items[i][j]}
            if cut and cut.isdisjoint(held) and len(cut) < env.state.remaining:
                cuts.append(cut)
        if not cuts:
            return None
        rng.shuffle(cuts)
        return {env.size+i for i in min(cuts, key=len)}
    blockers = env.domain.conflicts(rng.choice(choices))
    return {env.size + i for i in env.state.selected if blockers >> i & 1}


def _exchange_size(env, group):
    # A greedy singleton may conflict with every member of a compatible pair.
    kept = seen = 0
    pair = False
    for i in group:
        conflicts = env.domain.conflicts(i)
        if not conflicts & kept:
            kept |= 1 << i
        if env.repair_version == 5 and not pair:
            pair = bool(seen & ~conflicts)
            seen |= 1 << i
    return max(kept.bit_count(), 2 if pair else 0)


def exchange_slot(env, single, double, adds, drops, nadd, ndrop):
    """Reserve one branch for compatible replacements sharing the same blockers."""
    # A suppressed legal entrant needs no setup. Version 3 tried removals first.
    entrant = max(adds[nadd:], key=lambda r: r[1], default=None) if nadd else None
    if entrant and entrant[1] <= adds[nadd - 1][1]:
        entrant = None
    if env.state.remaining >= 3 and ndrop and (not entrant or env.repair_version == 3):
        selected = sum(1 << i for i in env.state.selected)
        groups = {}
        pending = single | (double if env.state.remaining >= 4 else 0)
        while pending:
            bit = pending & -pending
            pending ^= bit
            i = bit.bit_length() - 1
            mask = env.domain.conflicts(i)
            blockers = mask & selected
            groups.setdefault(blockers, []).append(i)
        scores = {}
        for blockers, group in groups.items():
            if len(group) >= 2:
                size = _exchange_size(env, group)
                if size >= 2:
                    scores[blockers] = (size - blockers.bit_count(), size)
        if scores:
            blockers = max(scores, key=scores.get)
            for row in drops:
                if blockers >> (row[-2] - env.size) & 1:
                    if row not in drops[:ndrop]:
                        drops[ndrop - 1] = row
                    return row[-2]
    if entrant:
        adds[nadd - 1] = entrant
        return entrant[-2]
    return None


def menu(env, seed):
    return scored_menu(env, seed)[:2]


def scored_menu(env, seed):
    pool, state = env.domain, env.state
    if not pool.geometric:
        raise ValueError('repair requires a geometric pool')
    rng = random.Random(seed)
    free, single, double = env.blockers()
    best = set(state.best)
    opening = opening_moves(env, rng)
    adds, drops = [], []
    actions = env.candidate_actions() if opening is None else sorted(opening)
    previous = getattr(env, 'last_edit', None)
    if previous is not None:
        forward = [a for a in actions if a != 2 * env.size and a % env.size != previous]
        if not forward and opening is not None and getattr(env, 'repair_version', None) == 6:
            forward = [a for a in env.candidate_actions() if a != 2 * env.size and a % env.size != previous]
        if forward:
            actions = forward
    for action in actions:
        if action == 2 * env.size:
            continue
        item = action % env.size
        conflicts = pool.conflicts(item)
        if action < env.size:
            lost = (conflicts & free).bit_count() - 1
            adds.append((item in best, lost, rng.random(), action, f'ADD {item} lost={lost} restore={int(item in best)}'))
        else:
            unlock = (conflicts & single).bit_count()
            shared = (conflicts & double).bit_count()
            drops.append((-unlock, -shared, rng.random(), action, f'REMOVE {item} unlock={unlock} shared={shared}'))
    adds.sort()
    drops.sort()
    stop = not free or env.allow_early_stop
    slots = len(LETTERS) - int(stop)
    # Even with legal additions, leave room for coordinated removals.
    nadd = min(len(adds), max(slots - len(drops), slots * 2 // 3))
    reserved = None
    if opening is None and getattr(env, 'repair_version', 1) in (3, 4, 5):
        reserved = exchange_slot(env, single, double, adds, drops, nadd, slots - nadd)
    rows = [r[-2:] for r in adds[:nadd] + drops[:slots-nadd]]
    if stop:
        rows.append((2 * env.size, 'STOP'))
    rng.shuffle(rows)
    prompt = (f'Maximize {pool.problem.name} size in dimension {pool.problem.dimension}. '
              f'Current {len(state.selected)}, best {len(state.best)}, turns left {state.remaining}. '
              'All moves are legal. ADD loses other open choices. Restore returns a prior best item. '
              'REMOVE unlocks new choices and shares blocks requiring one more removal. '
              'Choose one letter.\n' + '\n'.join(f'{c} {row}' for c, (_, row) in zip(LETTERS, rows)) + '\nAnswer:')
    return prompt, [a for a, _ in rows], reserved


def proposal_order(env, actions, scores, count, reserved):
    order = sorted(range(len(actions)), key=scores.__getitem__, reverse=True)[:count]
    if reserved is None or len(order) < 2:
        return order
    index = actions.index(reserved)
    if index not in order:
        order[-1] = index
    # Equal-credit siblings are visited in proposal order. Keep the first model
    # choice unless the only free addition reverses the previous removal.
    if env.repair_version in (4, 5) and index != order[0]:
        undo_only = env.last_edit is not None and env.blockers()[0] == 1 << env.last_edit
        order.remove(index)
        order.insert(0 if undo_only else 1, index)
    return order


class GeometryPolicy:
    """Rank legal menu entries once. These top-k decisions carry no PPO logprobs."""

    def __init__(self, scorer, context=4096):
        self.scorer = scorer
        self.context = context

    def propose(self, env, count, seed):
        import torch

        prompt, actions, reserved = scored_menu(env, seed)
        ids = self.scorer.encode_text(prompt)
        if len(ids) + 1 > self.context:
            raise ContextBudgetExceeded('geometry menu exceeds the model context')
        with torch.inference_mode():
            logits = self.scorer.logits([ids], [len(actions)])[0, :len(actions)].tolist()
        if not all(map(math.isfinite, logits)):
            raise ValueError('nonfinite geometry menu scores')
        letters = self.scorer.letters[:len(actions)].tolist()
        order = proposal_order(env, actions, logits, count, reserved)
        if getattr(self, 'trace', None) is not None:
            self.trace('geometry_menu', prompt=prompt, prompt_ids=ids, actions=actions, logits=logits,
                       letter_ids=letters, order=order, adapter_sha256=getattr(self, 'adapter_sha256', None))
        return [Proposal(actions[i], json.dumps(env.action_dict(actions[i]), separators=(',', ':')),
                         'policy', tuple(ids), (letters[i],)) for i in order]
