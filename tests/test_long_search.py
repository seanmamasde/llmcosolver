import pytest
from extremal import Pool, get_problem

from llmcosolver import long_search
from llmcosolver.geometry_repair import RepairEnv
from llmcosolver.long_exchange import Progress

AXES = [[1, 0], [0, 1], [-1, 0], [0, -1]]


def root(rows, horizon, selected=()):
    env = RepairEnv(Pool(get_problem('kissing_number', dimension=2), rows), horizon=horizon)
    env.reset(seed=1, options={'selected': selected})
    return env


def score(scorer, prompts, actions, context):
    assert context == 4096
    return [{'prompt': text, 'actions': moves, 'logits': [scorer(a) for a in moves],
             'prompt_ids': [1], 'letter_ids': list(range(len(moves)))}
            for text, moves in zip(prompts, actions, strict=True)]


def search(monkeypatch, env, emit, **kwargs):
    monkeypatch.setattr(long_search, 'score_batch', score)
    options = {'seed': 19, 'seconds': None, 'horizon': env.horizon, 'expansions': None,
               'max_nodes': None, 'k_children': 12, 'batch_size': 4,
               'scorer': float, 'supply': lambda e, drops, seed: (e, {})}
    options.update(kwargs)
    return long_search.run(env, emit=emit, **options)


def test_fresh_short_gain_can_reuse_a_recent_id(monkeypatch):
    def priorities(moves):
        env = root(AXES, 6, [0, 1, 2])
        env.domain.focus_items = frozenset([2])
        events = []
        search(monkeypatch, env, events.append, expansions=len(moves), k_children=1, batch_size=1,
               scorer=lambda a: float(a == moves[len(events)]))
        edges = [event['children'][0] for event in events]
        assert [e['action'] for e in edges] == moves
        return [e['priority'] for e in edges]

    # Direct undo and a longer loop both return to the initial selection.
    assert priorities([4, 0])[-1] == 4 * 2 + 4 * 3 + 3 + 2 - 44
    assert priorities([4, 3, 7, 0])[-1] == 4 * 4 + 4 * 3 + 3 + 2 - 12
    # The intervening insertion of 3 makes restoring 0 a new four-point set.
    assert priorities([4, 3, 0])[-1] == 4 * 3 + 4 * 4 + 4 + 2


@pytest.mark.parametrize('focus, expected', [({3, 4, 5}, 0), ({3, 4}, 44)])
def test_top_exchange_replacing_one_focus_with_two_new_ones(monkeypatch, focus, expected):
    axes = [[int(i == j) for i in range(5)] for j in range(5)]
    rows = axes[:4] + [[-t for t in row] for row in axes[:4]] + [axes[4]]
    seq = tuple(range(9, 13)) + tuple(range(4, 9))
    monkeypatch.setattr(long_search, 'proposals', lambda e, seed, old: (seq,) if old < e.size else ())
    problem = get_problem('kissing_number', dimension=5)
    env = RepairEnv(Pool(problem, rows[:4]), horizon=12)
    env.reset(seed=1, options={'selected': range(3)})
    env.domain.focus_items = frozenset([3])

    def supply(e, drops, seed):
        if e.state.remaining == 12:
            return e, {}
        extended = RepairEnv(Pool(problem, rows), horizon=12)
        extended.reset(seed=1, options={'selected': range(4)})
        extended.domain.focus_items = frozenset(focus)
        extended.state, extended.last_edit = e.state, e.last_edit
        return extended, {}

    events = []
    result = search(monkeypatch, env, events.append, expansions=2, k_children=1,
                    batch_size=1, progress=Progress(env), supply=supply,
                    scorer=lambda a: float(a in (3, 19)))
    edge = events[1]['children'][0]
    assert edge['edits'] == seq and edge['priority'] == 8 + 4 * 5 + 5 + 2 - expected
    assert result['progress']['edits'] == 10 and result['best'] == 5


def test_neutral_swap_cost_only_changes_queue_priority(monkeypatch):
    env = root(AXES, 8, [0, 1])
    move = (4, 2)
    monkeypatch.setattr(long_search, 'proposals', lambda *args: (move,))
    events = []
    progress = Progress(env)
    seen = []

    def cost(base, edits):
        seen.append((base.state.selected, edits))
        return 12

    progress.swap_penalty = cost
    search(monkeypatch, env, events.append, expansions=1, batch_size=1, progress=progress)
    event, = events
    assert seen == [((0, 1), move)]
    leader, *others = event['children']
    assert leader['edits'] == move and leader['reward'] == 0 and leader['priority'] == 4 + 8 + 2 - 12
    assert leader['swap_penalty'] == 12 and leader['frontier'] != 'active'
    assert any(edge['frontier'] == 'active' for edge in others)
    assert all('swap_penalty' not in edge for edge in others)
    assert progress.edits == len(others) + 2


def test_single_root_past_horizon_and_old_node_limit(monkeypatch):
    env = root(AXES, 128)
    original = env.state

    def forbid_reset(*args, **kwargs):
        raise AssertionError('second reset')

    monkeypatch.setattr(RepairEnv, 'reset', forbid_reset)
    pending = {0}
    batch = -1
    width = cuts = evictions = 0

    def check(event):
        nonlocal batch, width, cuts, evictions
        pending.remove(event['node'])
        if event['batch'] != batch:
            batch, width = event['batch'], 0
        width += 1
        assert width <= 4
        assert event['depth'] < env.horizon
        actions = [edge['action'] for edge in event['children']]
        assert actions == sorted(event['actions'], reverse=True)
        for edge in event['children']:
            cuts += edge['cut']
            if edge['frontier']:
                pending.add(edge['node'])
        for node in event['evicted']:
            pending.remove(node)
            evictions += 1
        assert len(pending) <= 1024 + 4

    result = search(monkeypatch, env, check, expansions=3500)
    assert result['calls'] == 3500 > env.horizon * 4
    assert result['nodes'] > 12288 and result['max_depth'] == env.horizon
    assert cuts and evictions and batch < 3500 // 2
    assert env.state == original and result['stop_reason'] == 'expansions'


def test_stop_only_and_add_only(monkeypatch):
    for rows in ([], AXES[:1]):
        events = []
        result = search(monkeypatch, root(rows, 1), events.append)
        assert result['calls'] == 1 and result['nodes'] == 2
        assert result['stop_reason'] == 'exhausted'
        event, = events
        edge, = event['children']
        assert event['actions'] == [0] and event['order'] == [0]
        assert edge['terminal'] == (not rows) and edge['cut'] == bool(rows)
        assert event['witness'] == result['witness'] == rows


def test_inventory_supply_cannot_spend_a_turn_in_place(monkeypatch):
    def supply(env, drops, seed):
        env.step(0)
        return env, {}

    env = root(AXES, 3)
    original = env.state
    events = []
    with pytest.raises(ValueError, match='changed the branch state'):
        search(monkeypatch, env, events.append, supply=supply)
    assert env.state == original and not events


def test_inventory_supply_preserves_original_item_ids(monkeypatch):
    def supply(env, drops, seed):
        return root(AXES[::-1], 3, [0]), {}

    events = []
    with pytest.raises(ValueError, match='item IDs'):
        search(monkeypatch, root(AXES, 3, [0]), events.append, supply=supply, expansions=1)
    assert not events


def test_inventory_drops_and_stop_siblings(monkeypatch):
    events, histories = [], []

    def supply(env, drops, seed):
        histories.append(drops)
        if env.size == 1 and drops:
            assert env.state.selected == () and drops == (0,)
            extended = RepairEnv(Pool(env.domain.problem, AXES[:2]), horizon=env.horizon)
            extended.state = env.state
            extended.last_edit, extended.opened = env.last_edit, env.opened
            return extended, {'seed': seed}
        return env, {}

    result = search(monkeypatch, root(AXES[:1], 3, [0]), events.append, supply=supply)
    first, second, *last = events
    stop, remove = first['children']
    assert stop['terminal'] and remove['action'] == 1 and remove['frontier'] == 'active'
    assert second['node'] == remove['node'] and second['old_size'] == 1
    assert second['metadata'] == {'seed': second['generator_seed']}
    assert second['appended'] == [[0, 1]] and histories == [(), (0,), (0,), ()]
    assert len(last) == 2 and last[0]['batch'] == last[1]['batch']
    assert result['best'] == 2 and result['witness'] == AXES[:2]
    assert last[0]['witness'] == result['witness'] and last[1]['witness'] is None


def test_full_root_pages_once_across_batches(monkeypatch):
    rows = [[100, i] for i in range(26)]
    env = root([], 2)
    extended = root(rows, 2)
    events = []

    def supply(parent, drops, seed):
        if parent.state.remaining == 2:
            assert not events and not drops
            return extended, {'seed': seed}
        return parent, {}

    result = search(monkeypatch, env, events.append, batch_size=2, full_root=True, supply=supply)
    pages, rest = events[:3], events[3:]
    assert [e['batch'] for e in pages] == [0, 0, 1]
    assert [e['page'] for e in pages] == [0, 1, 2]
    assert all(e['pages'] == 3 and e['node'] == 0 for e in pages)
    assert len({(e['generator_seed'], e['menu_seed']) for e in pages}) == 1
    assert pages[0]['appended'] == [list(row) for row in extended.domain.items]
    assert all(not e['appended'] and not e['metadata'] for e in pages[1:])
    assert sorted(a for e in pages for a in e['actions']) == list(range(26))
    assert sorted(e['node'] for e in rest) == list(range(1, 27))
    assert all(e['parent'] == 0 and e['source'] == 'root' for e in rest)
    assert result['calls'] == 29 and result['nodes'] == 1 + 26 + 52


def test_stable_ties_node_cap_and_deadline(monkeypatch):
    events = []
    env = root(AXES, 5)
    result = search(monkeypatch, env, events.append, max_nodes=8, scorer=lambda a: 0.0)
    assert result['nodes'] == 8 and result['stop_reason'] == 'max_nodes'
    for event in events:
        assert event['order'] == list(range(len(event['actions'])))
        assert [e['action'] for e in event['children']] == event['actions'][:len(event['children'])]
    events.clear()
    result = search(monkeypatch, env, events.append, clock=lambda: len(events), seconds=1)
    assert result['calls'] == 1 and result['stop_reason'] == 'deadline'
