"""Full-support geometry proposals and batched next-letter evidence."""

import math
import random

from .backends import ContextBudgetExceeded
from .ssset.width_search import LETTERS


def _joint_blockers(env, best, rng):
    """Target one blocker group, combining compatible cheap newcomers when possible."""
    held = sum(1 << i for i in env.state.selected)
    counts = env.blocker_counts(range(env.size))
    counts[list(best | set(env.state.selected))] = 0
    positive = counts[counts > 0]
    if not len(positive):
        return 0
    cost = positive.min()
    # Occasionally explore past the cheapest group. Shuffled drops break ties
    # even when a single target needs more removals than fit on the menu.
    explore = positive.max() > cost and rng.randrange(4) == 0
    candidates = (counts > cost if explore else counts == cost).nonzero()[0].tolist()
    if explore or cost > 3:
        return env.domain.conflicts(rng.choice(candidates)) & held
    forbidden = 0
    for item in rng.sample(candidates, min(24, len(candidates))):
        if forbidden >> item & 1:
            continue
        combined = forbidden | env.domain.conflicts(item)
        cuts = (combined & held).bit_count()
        if cuts <= 3:
            forbidden = combined
        if cuts == 3:
            break
    return forbidden & held


def prepare(env, seed):
    return next(_menus(env, seed))


def pages(env, seed):
    """Return the prepared menu followed by disjoint menus for every other legal action."""
    return list(_menus(env, seed))


def _menus(env, seed):
    pool, state, size = env.domain, env.state, env.size
    if not pool.geometric:
        raise ValueError('repair requires a geometric pool')
    legal = env.mask().nonzero()[0].tolist()
    if not legal:
        raise ValueError('no legal geometry actions')
    rng = random.Random(seed)
    free, single, double = env.blockers()
    best = set(state.best)

    def lost(i):
        return (pool.conflicts(i) & free).bit_count() - 1

    def gains(i):
        conflicts = pool.conflicts(i)
        return (conflicts & single).bit_count(), (conflicts & double).bit_count()

    if len(legal) <= len(LETTERS):
        actions = legal
    else:
        # Four unconditional draws, then independent exploration within each edit type.
        rng.shuffle(legal)
        actions = legal[:4]
        adds = [a for a in legal[4:] if a < size]
        drops = [a for a in legal[4:] if size <= a < 2 * size]
        for group in (adds, drops):
            if group:
                actions.append(group.pop())
        slots = len(LETTERS) - len(actions)
        nadd = min(len(adds), max(slots - len(drops), slots // 2))
        # Bound new conflict-row work on large open pools, sampling after the shuffle.
        adds.sort(key=best.__contains__)
        choices = sorted(adds[:48], key=lambda i: (i in best, lost(i)))
        joint = _joint_blockers(env, best, rng) if drops else 0

        def priority(action):
            i = action - size
            return (joint >> i & 1, *gains(i))

        drops.sort(key=priority, reverse=True)
        actions.extend(choices[:nadd])
        actions.extend(drops[:slots - nadd])
    rng.shuffle(actions)

    def describe(action):
        if action < size:
            return f'ADD {action} lost={lost(action)} restore={int(action in best)}'
        if action == 2 * size:
            return 'STOP'
        item = action - size
        unlock, shared = gains(item)
        return f'REMOVE {item} unlock={unlock} shared={shared}'

    header = (f'Maximize {pool.problem.name} size in dimension {pool.problem.dimension}. '
              f'Current {len(state.selected)}, best {len(state.best)}, turns left {state.remaining}. '
              'All moves are legal. ADD loses other open choices. Restore returns a prior best item. '
              'REMOVE unlocks new choices and shares blocks requiring one more removal. '
              'Choose one letter.\n')

    def render(moves):
        rows = '\n'.join(f'{c} {describe(a)}' for c, a in zip(LETTERS, moves))
        return header + rows + '\nAnswer:', moves

    yield render(actions)
    used = set(actions)
    remaining = [a for a in legal if a not in used]
    rng.shuffle(remaining)
    for start in range(0, len(remaining), len(LETTERS)):
        yield render(remaining[start:start + len(LETTERS)])


def score_batch(scorer, prompts, actions, context):
    """Score prepared menus with BlockPolicy, retaining only unpadded evidence."""
    import torch

    if len(prompts) != len(actions):
        raise ValueError('geometry batch length mismatch')
    if not prompts:
        return []
    counts = [len(row) for row in actions]
    for row in actions:
        if (not 1 <= len(row) <= len(LETTERS) or any(type(a) is not int or a < 0 for a in row)
                or len(set(row)) != len(row)):
            raise ValueError('invalid geometry actions')
    ids = [scorer.encode_text(prompt) for prompt in prompts]
    letters = scorer.letters.tolist()
    for row in [letters, *ids]:
        if not row or any(type(i) is not int or i < 0 for i in row):
            raise ValueError('invalid geometry token IDs')
    if len(letters) != len(LETTERS) or len(set(letters)) != len(letters):
        raise ValueError('invalid geometry letter vocabulary')
    if type(context) is not int or any(len(row) + 1 > context for row in ids):
        raise ContextBudgetExceeded('geometry menu exceeds the model context')
    with torch.inference_mode():
        scores = scorer.logits(ids, counts)
        if scores.shape != (len(prompts), len(LETTERS)):
            raise ValueError('geometry logits shape mismatch')
        rows = scores.tolist()
    result = []
    for prompt, moves, tokens, row in zip(prompts, actions, ids, rows, strict=True):
        logits = row[:len(moves)]
        if not all(map(math.isfinite, logits)):
            raise ValueError('nonfinite geometry menu scores')
        result.append(dict(prompt=prompt, actions=list(moves), prompt_ids=list(tokens),
                           letter_ids=letters[:len(moves)], logits=logits))
    return result
