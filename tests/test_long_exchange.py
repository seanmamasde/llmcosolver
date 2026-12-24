import random
from itertools import combinations

import pytest
from extremal import Pool, get_problem

from llmcosolver import long_search
from llmcosolver.geometry_repair import RepairEnv
from llmcosolver.long_exchange import Progress, apply, improving_group, proposals
from llmcosolver.long_menu import pages, prepare


def instance(horizon=32):
    # Two perpendicular originals. Four compatible directions replace them.
    rows = [[1, 0, 0, 0], [0, 1, 0, 0], [4, 0, 5, 0], [4, 0, -5, 0], [0, 4, 0, 5], [0, 4, 0, -5]]
    env = RepairEnv(Pool(get_problem('kissing_number', dimension=4), rows), horizon=horizon)
    env.reset(seed=2, options={'selected': [0, 1]})
    return env


def test_different_swaps_show_the_deciding_edits_and_keep_action_ids():
    env = instance(8)
    env.domain.focus_items = frozenset([2, 3])
    swaps = ((6, 7, 2, 4), (6, 7, 2, 5), (6, 7, 3, 4), (6, 7, 3, 5))
    text, actions = prepare(env, 15, swaps)
    assert sorted(actions) == [6, 7, 12, 13, 14, 15, 16]
    labels = [line[2:] for line in text.splitlines()[1:-1]]
    assert len(set(labels)) == len(actions)
    for j, seq in enumerate(swaps):
        row = labels[actions.index(13 + j)]
        assert f'edit4=+{seq[-1]}' in row and 'outside=1' in row
    text, actions = prepare(env, 31, swaps[:1])
    assert 'edit4=' not in text
    assert 'SWAP 2->2 add=2 gain=0 restore=0 outside=1' in text
    assert env.state.selected == (0, 1) and env.state.remaining == 8


def test_grouped_replacement_and_budget():
    env = instance(6)
    swaps = proposals(env, 4, 2)
    seq = (6, 7, 2, 3, 4, 5)
    assert seq in swaps and len(swaps) <= 4
    prompt, moves = prepare(env, 1, swaps)
    assert 'SWAP 2->4' in prompt and 13 + swaps.index(seq) in moves
    assert sorted(m for _, row in pages(env, 1, swaps) for m in row) == [6, 7, 12, *range(13, 13 + len(swaps))]
    child = env.clone()
    assert apply(child, seq) == (2.0, False, True) and child.state.remaining == 0
    assert child.state.selected == (2, 3, 4, 5) and child.domain.feasible(child.state.best)
    assert env.state.selected == (0, 1) and env.state.remaining == 6
    env.limit_budget(5)
    assert all(len(s) <= 5 for s in proposals(env, 4, 2))
    with pytest.raises(ValueError, match='budget'):
        apply(env, seq)
    assert env.state.remaining == 5
    env.limit_budget(1)
    assert not proposals(env, 4, 2)


@pytest.mark.parametrize('n', [4, 6, 8, 10])
@pytest.mark.parametrize('tails', [(-1, 1), (-2, -1, 1, 2)])
def test_connected_gain_with_conflicting_decoys(n, tails):
    # Only the longer negative tail permits a shorter gain using the chord.
    roots = [[int(k == i) for k in range(12)] for i in range(n)]
    items = [[int(k in (i, (i + 1) % n)) + (-1)**i * int(k == 10) for k in range(12)]
             for i in range(n)]
    items.append([int(k in (0, n // 2, 11)) for k in range(12)])
    items.extend([15 * int(k == i) + sign * int(k == 11) for k in range(12)]
                 for i in range(n) for sign in tails)
    for seed in range(20):
        shuffled = items.copy()
        random.Random(seed + 1024).shuffle(shuffled)
        pool = Pool(get_problem('kissing_number', dimension=12), roots + shuffled)
        env = RepairEnv(pool, horizon=2 * n + 1)
        env.reset(seed=seed, options={'selected': range(n)})
        moves = proposals(env, seed, env.size)
        assert moves
        child = env.clone()
        apply(child, moves[0])
        assert len(child.state.selected) == n + 1
        assert child.state.remaining == 2 * n + 1 - len(moves[0])
        if -2 not in tails:
            assert child.state.remaining == 0
        assert pool.problem.verify(child.best_solution())
        env.limit_budget(2 * n)
        assert all(len(move) <= 2 * n for move in proposals(env, seed, env.size))


def test_small_exchanges_match_exhaustive_search():
    rng = random.Random(2541)
    for _ in range(80):
        blocks = {i: rng.randrange(16) for i in range(8)}
        bad = [1 << i for i in blocks]
        for i, j in combinations(blocks, 2):
            if rng.random() < .3:
                bad[i] |= 1 << j
                bad[j] |= 1 << i
        remaining = rng.randint(1, 11)

        def valid(group, bad=bad, blocks=blocks, remaining=remaining):
            chosen = cut = 0
            for i in group:
                if bad[i] & chosen:
                    return False
                chosen |= 1 << i
                cut |= blocks[i]
            return cut.bit_count() < len(group) <= remaining - cut.bit_count()

        result = improving_group(blocks, bad.__getitem__, remaining)
        possible = any(valid(group) for k in range(1, 9) for group in combinations(blocks, k))
        assert bool(result) == possible and (not result or valid(result))


def test_outside_candidate_survives_neutral_trades():
    roots = [[int(i == j) for i in range(12)] for j in range(10)]
    rows = roots + [[12 * x for x in v[:10]] + [1, 0] for v in roots]
    rows += [[1, 1] + [0] * 10]
    pool = Pool(get_problem('kissing_number', dimension=12), rows)
    pool.focus_items = frozenset([20])
    env = RepairEnv(pool, horizon=24)
    env.reset(seed=99, options={'selected': range(10)})
    moves = proposals(env, 39, env.size)
    assert (21, 22, 20) in moves
    assert 'outside=1' in prepare(env, 49, moves)[0]
    apply(env, (21, 22, 20))
    assert pool.problem.verify(pool.decode(env.state.selected))
    assert pool.focus_items.intersection(env.state.selected) == {20}


def test_root_pages_include_every_focus_exchange():
    roots = [[int(i == j) for i in range(12)] for j in range(10)]
    options = [[int(i in (j, k)) for i in range(12)] for j in range(6) for k in range(j + 1, 7)]
    pool = Pool(get_problem('kissing_number', dimension=12), roots + options)
    pool.focus_items = frozenset(range(len(roots), len(pool.items)))
    env = RepairEnv(pool, horizon=24)
    env.reset(seed=729, options={'selected': range(10)})
    swaps = proposals(env, 103, env.size)
    assert len(set(swaps)) == len(swaps)
    assert {move[-1] for move in swaps if len(move) == 3} == pool.focus_items
    grouped = pages(env, 54, swaps)
    assert all(0 < len(menu) <= 12 for _, menu in grouped)
    assert sorted(i for _, menu in grouped for i in menu) == env.candidate_actions() + [
        2 * env.size + 1 + i for i in range(len(swaps))]


def test_partial_return_keeps_the_changed_site_and_charges_all_edits():
    rows = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 5]]
    pool = Pool(get_problem('kissing_number', dimension=3), rows)
    pool.focus_items = frozenset([3])
    env = RepairEnv(pool, horizon=8)
    env.reset(seed=7, options={'selected': range(3)})
    apply(env, (5, 6, 7, 3, 4))
    seq = (8, 0, 1)
    plans = proposals(env, 11, env.size)
    assert seq in plans and 'restore=2' in prepare(env, 11, plans)[0]
    child = env.clone()
    assert apply(child, seq) == (0.0, False, True)
    assert child.state.selected == (0, 1, 4) and child.state.best == (0, 1, 2)
    assert child.state.remaining == 0 and pool.feasible(child.state.selected)
    env.limit_budget(2)
    assert seq not in proposals(env, 11, env.size)


def test_progress_requires_a_valid_window_and_rank_free_prefix():
    env = instance()
    for seconds in (0, -1, float('inf'), float('nan')):
        with pytest.raises(ValueError, match='window'):
            Progress(env, seconds)
    env.reset(options={'selected': [1]})
    with pytest.raises(ValueError, match='prefix'):
        Progress(env)
    problem = get_problem('equiangular_lines', dimension=2, alpha='1/3')
    env = RepairEnv(Pool(problem, [[1, 1, 1], [1, 1, -1], [1, -1, 1]]))
    env.reset(options={'selected': [0, 1]})
    with pytest.raises(ValueError, match='rank-free'):
        Progress(env)
    with pytest.raises(ValueError, match='rank-free'):
        proposals(env, 4, 2)


def test_progress_rate_threshold_and_empty_intervals():
    progress = Progress(instance(), 1)
    progress.patterns.add(1)
    assert progress.checkpoint(1, 1)['rate'] == 1
    assert progress.checkpoint(3, 1) is None
    progress.patterns.add(2)
    assert progress.checkpoint(6, 2)['stale'] == 1
    progress.patterns.add(3)
    assert progress.checkpoint(10, 3)['stale'] == 0


def test_progress_and_restoration():
    env = instance()
    progress = Progress(env, 1)
    assert progress.checkpoint(0.5, 1) is None
    apply(env, (6, 7, 2))
    progress.observe(env, (6, 7, 2))
    assert progress.recovered == 2 and progress.peaks[0] == 1 and len(progress.patterns) == 1
    assert progress.checkpoint(1, 10)['advanced']
    assert progress.checkpoint(2, 20)['stale'] == 1
    apply(env, (3,))
    progress.observe(env, (3,))
    assert progress.checkpoint(3, 30)['stale'] == 0 and progress.recovered == 3
    assert progress.checkpoint(4, 40)['stale'] == 1 and progress.checkpoint(5, 50)['stale'] == 2
    assert progress.windows[0]['peaks'][0] == 1


def test_progress_filter_keeps_actual_sizes_and_charged_edits():
    env = instance()
    env.domain.progress_items = frozenset([3])
    progress = Progress(env, 1)
    apply(env, (6, 2))
    progress.observe(env, (6, 2))
    assert progress.recovered == 2 and progress.peaks[0] == 0
    assert progress.checkpoint(1, 1)['advanced']
    apply(env, (7, 4))
    progress.observe(env, (7, 4))
    assert progress.checkpoint(7, 2)['stale'] == 1
    apply(env, (3,))
    progress.observe(env, (3,))
    assert progress.checkpoint(8, 3)['stale'] == 0
    assert progress.best == progress.recovered == 3 and progress.peaks[0] == 1
    assert progress.edits == 5 and env.state.remaining == 27
    assert progress.patterns == {1, 2}


def test_root_swaps_replay_and_rotation(monkeypatch):
    env = instance(64)
    progress = Progress(env, 1)
    events, roots, visited = [], {}, set()

    def score(_, prompts, menus, context):
        return [{'actions': row, 'logits': [float(a) for a in row]} for row in menus]

    def emit(event):
        events.append(event)
        if event['type'] == 'progress':
            return
        if event['node'] == 0:
            for edge in event['children']:
                if 'edits' in edge:
                    child = env.clone()
                    apply(child, edge['edits'])
                    roots[edge['node']] = child.state
        elif event['node'] in roots:
            mask = int.from_bytes(bytes.fromhex(event['mask']), 'little')
            assert mask >> 6 & 63 == sum(1 << i for i in roots[event['node']].selected)
            visited.add(event['node'])

    def supply(e, drops, seed):
        assert set(drops).isdisjoint(e.state.selected) and len(drops) == len(set(drops))
        assert set(range(2)) - set(e.state.selected) <= set(drops)
        return e, {}

    monkeypatch.setattr(long_search, 'score_batch', score)
    result = long_search.run(env, None, supply, emit, seed=4, seconds=1000, horizon=64,
                             expansions=2000, max_nodes=None, k_children=12, batch_size=8,
                             clock=lambda: len(events) / 50, full_root=True, progress=progress)
    assert roots and visited == roots.keys() and result['best'] == 4
    assert result['stop_reason'] == 'stagnation' and progress.stale == 2 and progress.multi > 0
    assert len([e for e in events if e['type'] == 'progress']) == len(progress.windows)
    assert progress.edits > result['nodes'] - 1
