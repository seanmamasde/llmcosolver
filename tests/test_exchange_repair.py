import json
import random
from unittest.mock import patch

import pytest
from extremal import Pool, get_problem
from llmcosolver import cli
from llmcosolver.cli import environment_from_root
from llmcosolver.pools import jitter_kissing
from llmcosolver.geometry_repair import open_exchange, proposal_order, scored_menu


def exchange(rows, selected, *, lines=False, dimension=2, horizon=10):
    problem = get_problem('equiangular_lines', dimension=dimension, alpha='1/2') if lines else get_problem(
        'kissing_number', dimension=dimension)
    spec = dict(Pool(problem, rows).to_spec(), selected=selected)
    return environment_from_root(dict(mode='repair', repair_version=6, pool_spec=spec, seed=7, horizon=horizon))


def check(env):
    before = env.key(), env.blocker_counts(range(env.size))
    prompt, actions, reserved = scored_menu(env, 17)
    assert (prompt, actions, reserved) == scored_menu(env, 17)
    assert reserved is None and len(set(actions)) == len(actions) <= 12
    assert (2 * env.size in actions) == env.is_legal(2 * env.size)
    assert proposal_order(env, actions, list(range(len(actions))), 2, reserved) == list(range(len(actions)))[::-1][:2]
    for a in actions:
        child = env.clone()
        assert env.is_legal(a) and not child.step(a)[-1]['invalid_action']
        assert child.state.remaining == env.state.remaining - 1
        assert child.domain.feasible(child.state.selected)
    assert env.key() == before[0] and (env.blocker_counts(range(env.size)) == before[1]).all()
    return set(actions)


@pytest.mark.parametrize('lines', [False, True])
def test_empty_stop_and_sole_undo(lines):
    empty = exchange([], [], lines=lines)
    assert check(empty) == {0} and empty.step(0)[2]
    env = exchange([(1, 0)], [0], lines=lines)
    assert check(env) == {1, 2}
    env.step(1)
    assert check(env) == {0}


@pytest.mark.parametrize('lines,rows', [
    (False, [(2, 3), (2, -3), (1, 0)]),
    (True, [(1, 1, 0), (1, 0, 1), (2, 1, 0)]),
])
def test_exchange_skips_inverse_when_other_additions_exist(lines, rows):
    env = exchange(rows, [0, 1], lines=lines, dimension=len(rows[0]))
    for action in (3, 4, 2, 5):
        assert action in check(env)
        env.step(action)
    assert check(env) == {0, 1}


def test_exchange_rank_guard_and_release():
    env = exchange([(1, 1, 0, 0), (1, 0, 1, 0), (1, 0, 0, 1), (0, 1, -1, 0)], [0, 1], lines=True)
    assert env.blocker_counts([2])[0] == 0 and env.rank_mask is not None
    assert open_exchange(env, random.Random(0)) is None
    assert 2 not in check(env) and 3 in check(env)
    env.step(3)
    env.step(5)
    assert 2 not in check(env)
    env.step(7)
    assert env.rank_mask is None and 2 in check(env)


def test_exchange_scans_only_free_restores_before_scoring():
    n = 64
    rows = [[int(i == j) for j in range(n)] for i in range(n)]
    env = exchange(rows, [], dimension=n)
    with patch.object(env.domain, 'conflicts', wraps=env.domain.conflicts) as calls:
        scored_menu(env, 3)
        assert calls.call_count == n
    env = exchange(rows, [0, 1], dimension=n)
    env.step(n)
    env.step(n + 1)
    with patch.object(env.domain, 'conflicts', wraps=env.domain.conflicts) as calls:
        assert open_exchange(env, random.Random(3)) == set(range(n))
        assert sorted(c.args[0] for c in calls.call_args_list) == [0, 1]


def test_exchange_does_not_use_target_or_open_beyond_budget():
    rows = [(2, 3), (2, -3), (1, 0)]
    env = exchange(rows, [0, 1], horizon=3)
    spec = dict(env.domain.to_spec(), selected=[0, 1], target=[2])
    other = environment_from_root(dict(mode='repair', repair_version=6, pool_spec=spec, seed=7, horizon=3))
    assert scored_menu(env, 3) == scored_menu(other, 3)
    assert open_exchange(env, random.Random(3)) == {3, 4}
    env.limit_budget(2)
    assert open_exchange(env, random.Random(3)) is None
    assert check(env) == {3, 4, 6}


def test_exchange_refuses_ambiguous_roots():
    spec = dict(Pool(get_problem('kissing_number', dimension=2), [(1, 0)]).to_spec(), selected=[])
    root = dict(mode='repair', seed=7, horizon=4, pool_spec=spec)
    for version in ('exchange', 6.0, True, 7):
        with pytest.raises(ValueError, match='repair_version'):
            environment_from_root(dict(root, repair_version=version))
    spec['frontier'] = [0]
    with pytest.raises(ValueError, match='frontier'):
        environment_from_root(dict(root, repair_version=6))


@pytest.mark.parametrize('params,row', [({}, [1, 0]), ({'radicand': 2}, [1, 0, 0, 1])])
def test_jitter_cli_and_public_root(tmp_path, params, row):
    pool = Pool(get_problem('kissing_number', dimension=2, **params), [row, [-x for x in row]])
    spec = dict(pool.to_spec(), selected=[0])
    path = tmp_path / 'pool.json'
    path.write_text(json.dumps(spec))
    args = ['llmcosolver', 'search', '--mode', 'repair', '--pool', str(path), '--model', 'unused',
            '--jitter', '8', '--seed', '87']
    expected = jitter_kissing(spec, seed=87, scale=8)
    for version, flags in [(2, []), (5, ['--coordinated-repair']), (6, ['--exchange-repair'])]:
        with patch('sys.argv', args + flags), patch.object(cli, 'environment_from_root', side_effect=StopIteration) as load:
            with pytest.raises(StopIteration):
                cli.main()
        root = json.loads(json.dumps(load.call_args.args[0]))
        assert root['repair_version'] == version and root['seed'] == 87
        if version == 6:
            expected.pop('frontier')
            path.unlink()
        assert root['pool_spec'] == expected
        env = environment_from_root(root)
        assert hasattr(env, 'repair_frontier') == (version != 6)
        if version == 6:
            assert 1 in check(env)  # An original row can enter before any generated row.


@pytest.mark.parametrize('priority', [{'frontier': [1]}, {'frontier_min': 1}])
def test_exchange_checks_input_before_generating_jitter(tmp_path, priority):
    path = tmp_path / 'pool.json'
    path.write_text(json.dumps(dict(problem='kissing_number', selected=[0], **priority)))
    with patch('sys.argv', ['llmcosolver', 'search', '--mode', 'repair', '--pool', str(path),
                            '--model', 'unused', '--exchange-repair', '--jitter', '8']), \
            patch('llmcosolver.pools.jitter_kissing') as generate:
        with pytest.raises(ValueError, match='frontier'):
            cli.main()
        generate.assert_not_called()
