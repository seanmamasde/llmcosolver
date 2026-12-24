"""Optional multi-edit decisions and progress tracking for rank-free coordinate trees."""

import math
import random
from bisect import bisect_left


def indices(bits):
    while bits:
        bit = bits & -bits
        yield bit.bit_length() - 1
        bits ^= bit


def improving_group(blocks, conflicts, remaining):
    """Find compatible entrants outnumbering their blockers. Large groups are heuristic."""
    # A blocker occurring only once can be stripped from any minimal gain.
    seen = shared = 0
    for mask in blocks.values():
        shared |= seen & mask
        seen |= mask
    viable = {i: mask for i, mask in blocks.items()
              if not mask & ~shared and 2 * mask.bit_count() + 1 <= remaining}
    # Every blocker of a minimal gain needs two mutually compatible owners.
    owners = {}
    for i, mask in viable.items():
        bit = 1 << i
        for j in indices(mask):
            owners[j] = owners.get(j, 0) | bit
    eligible = []
    for i, mask in viable.items():
        bad = conflicts(i) | (1 << i)
        if all(owners[j] & ~bad for j in indices(mask)):
            eligible.append(i)
    group = _match(eligible, viable, conflicts, remaining)
    if group:
        return group
    if len(eligible) <= 12:
        # A conflicting early choice can hide a gain. Resolve small residuals exactly.
        def extend(todo, cut, taken):
            if len(taken) > cut.bit_count():
                return taken
            while len(todo) + len(taken) > cut.bit_count():
                i, *todo = todo
                holes = cut | viable[i]
                if 2 * holes.bit_count() + 1 <= remaining:
                    bad = conflicts(i)
                    result = extend([j for j in todo if not bad >> j & 1], holes, taken + (i,))
                    if result:
                        return result
            return ()

        return extend(eligible, 0, ())
    # Explore connected trades before isolated substitutions on the second pass.
    linked = sorted(eligible, key=lambda i: viable[i].bit_count() == 1)
    return _match(linked, viable, conflicts, remaining) if linked != eligible else ()


def _match(ordered, blocks, conflicts, remaining):
    matched = {}
    forbidden = 0
    for first in ordered:
        if forbidden >> first & 1:
            continue
        # A failed augmenting path identifies a whole profitable subset.
        parents = {first: None}
        pending = [first]
        visited = 0
        while pending:
            i = pending.pop()
            for j in indices(blocks[i] & ~visited):
                visited |= 1 << j
                if j not in matched:
                    while True:
                        matched[j] = i
                        if parents[i] is None:
                            break
                        i, j = parents[i]
                    forbidden |= conflicts(first)
                    break
                other = matched[j]
                parents[other] = i, j
                pending.append(other)
            else:
                continue
            break
        else:
            if len(parents) + visited.bit_count() <= remaining:
                return tuple(parents)
    return ()


def proposals(env, seed, old_size):
    """Bundle compatible entrants and their exact union of current blockers."""
    n, size = env.state.initial_size, env.size
    remaining = env.state.remaining
    if remaining < 2 or n == size:
        return ()
    pool = env.domain
    if not pool.geometric or not pool._rank_free:
        raise ValueError('exchanges require a rank-free geometric pool')
    rng = random.Random(seed)
    held = sum(1 << i for i in env.state.selected)
    counts = env._counts
    ids = [n + i for i in (counts[n:] <= 8).nonzero()[0].tolist() if not held >> (n + i) & 1]
    plans = {}
    fresh = [i for i in ids if i >= old_size][:9]

    def exchange(group, cut, entrants):
        edits = tuple(size + i for i in indices(cut)) + tuple(sorted(group))
        plans[edits] = (len(group) - cut.bit_count(), entrants)
        return edits

    # Price a whole joint proposal before greedy sampling can split it up.
    packet = None
    if size - old_size >= 2:
        newcomers = ((1 << size) - (1 << old_size)) & ~held
        forbidden = 0
        for i in indices(newcomers):
            if forbidden >> i & 1:
                break
            forbidden |= pool.conflicts(i)
        else:
            cut = forbidden & held
            k = newcomers.bit_count()
            if k >= 2 and cut.bit_count() <= 2 * k and k + cut.bit_count() <= remaining:
                packet = exchange(tuple(indices(newcomers)), cut, k)
    scan_all = remaining == env.horizon or seed % 64 == 0
    if size - old_size >= 2 or scan_all:
        ordered = list(range(old_size, size)) + [i for i in ids if i < old_size]
        if scan_all:
            ordered.extend(i for i in range(n, old_size) if counts[i] > 8)
        blocks = {i: pool.conflicts(i) & held for i in ordered if counts[i] and not held >> i & 1}
        group = improving_group(blocks, pool.conflicts, remaining)
        if group:
            cut = 0
            for i in group:
                cut |= blocks[i]
            exchange(group, cut, len(group))

    focus = getattr(pool, 'focus_items', ())
    # A partial return to the incumbent can close the gap while retaining new sites.
    if focus and len(env.state.selected) + 1 == len(env.state.best) and remaining >= 3:
        missing = [i for i in env.state.best if not held >> i & 1]
        if len(missing) >= 3 and all(counts[i] for i in missing):
            blocks = {i: pool.conflicts(i) & held for i in missing}
            group = _match(missing, blocks, pool.conflicts, remaining)
            if group and len(group) < len(missing):
                cut = 0
                for i in group:
                    cut |= blocks[i]
                exchange(group, cut, 0)

    # Page all initial focus moves at the root. Below it keep one on the short menu.
    openings = []
    if focus and focus.isdisjoint(env.state.selected):
        candidates = [i for i in focus if 0 < counts[i] < remaining]
        for i in sorted(candidates, key=lambda j: (counts[j], rng.random())):
            cut = pool.conflicts(i) & held
            move = tuple(size + j for j in indices(cut)) + (i,)
            if not openings:
                packet = move
                plans[move] = (1 - cut.bit_count(), 1)
            if remaining != env.horizon:
                break
            openings.append(move)
    if not ids:
        return tuple(dict.fromkeys([*plans, *openings]))
    sample = rng.sample(ids, min(32, len(ids)))
    cheap = sorted(sample, key=counts.__getitem__)
    options = list(dict.fromkeys(fresh + cheap[:16] + sample[:8]))
    conflicts = {i: pool.conflicts(i) for i in options}
    blocks = {i: mask & held for i, mask in conflicts.items()}
    free = sum(1 << i for i in (counts[:n] == 0).nonzero()[0].tolist())
    for first in dict.fromkeys(fresh + cheap[:3] + sample[:2]):
        chosen, forbidden, cut = [first], conflicts[first], blocks[first]
        while True:
            if cut and len(chosen) + cut.bit_count() <= remaining:
                drops = tuple(size + i for i in indices(cut))
                adds = tuple(sorted(chosen))
                # Charge each restored item against the remaining horizon.
                free_old = free & ~forbidden
                after = len(env.state.selected) + len(adds) - len(drops)
                if after + free_old.bit_count() > len(env.state.best):
                    room = remaining - len(drops) - len(adds)
                    adds += tuple(indices(free_old))[:room]
                plans[drops + adds] = (len(adds) - len(drops), len(chosen))
            if len(chosen) >= 9 or len(chosen) + cut.bit_count() >= remaining:
                break
            possible = [i for i in options if not forbidden >> i & 1 and
                        (cut | blocks[i]).bit_count() <= min(8, remaining - len(chosen) - 1)]
            if not possible:
                break
            nxt = min(possible, key=lambda i: ((blocks[i] & ~cut).bit_count(), -(blocks[i] & cut).bit_count()))
            chosen.append(nxt)
            forbidden |= conflicts[nxt]
            cut |= blocks[nxt]
    ranked = sorted(plans, key=plans.get, reverse=True)
    # Keep room for a coordinated trade even when a single entrant looks cheaper.
    if len(ranked) > 4:
        big = packet or max(ranked, key=lambda seq: (plans[seq][1], plans[seq][0]))
        if big not in ranked[:3]:
            ranked[3] = big
    return tuple(dict.fromkeys(ranked[:4] + openings))


def apply(env, edits):
    """Execute one decision on a working branch, charging every primitive action."""
    if not edits or len(edits) > env.state.remaining:
        raise ValueError('exchange exceeds remaining edit budget')
    reward = 0.0
    for action in edits:
        _, gain, terminal, cut, info = env.step(action)
        if info['invalid_action']:
            raise ValueError('illegal exchange edit')
        reward += gain
    return reward, terminal, cut


class Progress:
    """Calibrate discovery rate over one window, then track consecutive quiet windows."""

    def __init__(self, env, seconds=3600):
        self.n = env.state.initial_size
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('expected a positive finite window')
        if (not env.domain.geometric or not env.domain._rank_free or
                env.state.selected != tuple(range(self.n))):
            raise ValueError('expected a rank-free geometric pool with an initial prefix')
        self.seconds = seconds
        self.original = (1 << self.n) - 1
        self.patterns = set()
        self.peaks = {k: 0 for k in (0, 1, 2, 4, 8)}
        self.recovered = -1
        self.stale = self.swaps = self.multi = self.edits = 0
        self.windows = []
        self.best = self.n
        self.advanced = False

    def observe(self, child, edits):
        self.edits += len(edits)
        if len(edits) > 1:
            self.swaps += 1
            self.multi += sum(i < child.size for i in edits) >= 2
        for i in edits:
            if self.n <= i < child.size:
                pattern = child.domain.conflicts(i) & self.original
                if pattern.bit_count() <= 3:
                    self.patterns.add(pattern)
        if len(child.state.best) > self.best:
            self.best = len(child.state.best)
            self.advanced = True
        selected = child.state.selected
        held = len(selected) - bisect_left(selected, self.n)
        if not held:
            return
        # This estimates restoration potential. Only actual edits can improve best.
        restored = len(selected) + int((child._counts[:self.n] == 0).sum())
        if restored > self.recovered:
            self.recovered = restored
            self.advanced = True
        tracked = getattr(child.domain, 'progress_items', None)
        if tracked is not None:
            held = sum(i in tracked for i in selected[-held:])
        for gap, peak in self.peaks.items():
            if held > peak and restored >= self.n - gap:
                self.peaks[gap] = held
                self.advanced = True

    def checkpoint(self, elapsed, calls):
        previous = self.windows[-1] if self.windows else {'elapsed': 0, 'calls': 0, 'patterns': 0}
        duration = elapsed - previous['elapsed']
        if duration < self.seconds or calls == previous['calls']:
            return None
        new = len(self.patterns) - previous['patterns']
        rate = new / duration
        quiet = bool(self.windows) and not self.advanced and rate * 5 <= self.windows[0]['rate']
        self.stale = self.stale + 1 if quiet else 0
        row = dict(elapsed=elapsed, calls=calls, new_patterns=new, rate=rate,
                   advanced=self.advanced, **self.summary())
        self.windows.append(row)
        self.advanced = False
        return row

    def summary(self):
        return {
            'best': self.best, 'restored': self.recovered if self.recovered >= 0 else None,
            'patterns': len(self.patterns), 'peaks': self.peaks.copy(), 'stale': self.stale,
            'swaps': self.swaps, 'multi': self.multi, 'edits': self.edits,
        }
