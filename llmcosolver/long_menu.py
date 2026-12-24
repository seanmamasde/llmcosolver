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


def distinguish_swaps(labels, edits):
    """Show only edit positions that distinguish otherwise identical menu rows."""
    groups = {}
    for i, label in enumerate(labels):
        if label.startswith('SWAP '):
            groups.setdefault(label, []).append(i)
    for group in groups.values():
        if len(group) < 2:
            continue
        count = 1
        for pos, column in enumerate(zip(*(edits(i) for i in group), strict=True), 1):
            distinct = len({(labels[i], edit) for i, edit in zip(group, column)})
            if distinct > count:
                for i, edit in zip(group, column):
                    labels[i] += f' edit{pos}={edit}'
                count = distinct
                if count == len(group):
                    break
    return labels


def prepare(env, seed, swaps=()):
    return next(_menus(env, seed, swaps))


def pages(env, seed, swaps=()):
    """Return disjoint menus covering all primitive actions and proposed exchanges."""
    return list(_menus(env, seed, swaps))


def _menus(env, seed, swaps):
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

    first_swap = 2 * size + 1
    if swaps:
        rng.shuffle(legal)
        adds = [a for a in legal if a < size]
        drops = [a for a in legal if size <= a < 2 * size]
        joint = _joint_blockers(env, best, rng) if drops else 0
        # Keep a random representative of each edit type alongside the exchanges.
        adds[1:] = sorted(adds[1:], key=lambda i: (i in best, lost(i)))
        drops[1:] = sorted(drops[1:], key=lambda a: (joint >> (a - size) & 1, *gains(a - size)),
                           reverse=True)
        actions = list(range(first_swap, first_swap + min(4, len(swaps))))
        if 2 * size in legal and (len(legal) + len(swaps) <= len(LETTERS) or rng.randrange(8) == 0):
            actions.append(2 * size)
        slots = len(LETTERS) - len(actions)
        nadd = min(len(adds), max(slots - len(drops), slots // 2))
        actions.extend(adds[:nadd])
        actions.extend(drops[:slots - nadd])
    elif len(legal) <= len(LETTERS):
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
    focus = getattr(pool, 'focus_items', None)
    context = getattr(pool, 'removal_context', ())

    def describe(action):
        if action < size:
            tag = f' outside={int(action in focus)}' if focus is not None else ''
            return f'ADD {action} lost={lost(action)} restore={int(action in best)}{tag}'
        if action == 2 * size:
            return 'STOP'
        if action >= first_swap:
            seq = swaps[action - first_swap]
            add = [i for i in seq if i < size]
            remove = len(seq) - len(add)
            tag = f' outside={sum(i in focus for i in add)}' if focus is not None else ''
            return (f'SWAP {remove}->{len(add)} add={add[0]} gain={len(add) - remove} '
                    f'restore={sum(i in best for i in add)}{tag}')
        item = action - size
        unlock, shared = gains(item)
        extra = context[item] if item < len(context) else ''
        return f'REMOVE {item} unlock={unlock} shared={shared}{extra}'

    header = (f'Maximize {pool.problem.name} size in dimension {pool.problem.dimension}. '
              f'Current {len(state.selected)}, best {len(state.best)}, turns left {state.remaining}. '
              'All moves are legal. ADD loses other open choices. Restore returns a prior best item. '
              'REMOVE unlocks new choices and shares blocks requiring one more removal. ')
    if swaps:
        header += 'SWAP removes blockers then adds compatible items. '
    if focus is not None:
        header += 'outside counts additions in the designated focus set. '
    header += 'Choose one letter.\n'

    def render(moves):
        def edits(i):
            for a in swaps[moves[i] - first_swap]:
                yield f'+{a}' if a < size else f'-{a - size}'

        labels = [describe(a) for a in moves]
        if swaps:
            distinguish_swaps(labels, edits)
        rows = '\n'.join(f'{c} {label}' for c, label in zip(LETTERS, labels))
        return header + rows + '\nAnswer:', moves

    yield render(actions)
    used = set(actions)
    remaining = [a for a in legal if a not in used]
    remaining.extend(first_swap + i for i in range(4, len(swaps)))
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
        result.append({'prompt': prompt, 'actions': list(moves), 'prompt_ids': list(tokens),
                       'letter_ids': letters[:len(moves)], 'logits': logits})
    return result
