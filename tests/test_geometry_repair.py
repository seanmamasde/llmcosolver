import json

import pytest
from extremal import Pool, get_problem
from llmcosolver import Proposal, SearchConfig, search
from llmcosolver.cli import environment_from_root
from llmcosolver.geometry_repair import menu, proposal_order, scored_menu
from llmcosolver.pools import jitter_kissing


def repair_root(name, rows, selected, **params):
    spec = Pool(get_problem(name, **params), rows).to_spec()
    spec['selected'] = selected
    return dict(pool_spec=spec, mode='repair', horizon=8, seed=27)


@pytest.mark.parametrize('name,params,rows', [
    ('kissing_number', dict(dimension=2), [[1, 0], [4, 5], [4, -5]]),
    ('equiangular_lines', dict(dimension=3, alpha='1/3'), [[1, 0, 0], [1, 1, 1], [1, 1, -1]]),
])
def test_repair_menu_unlocks_two_and_keeps_ids(name, params, rows):
    env = environment_from_root(repair_root(name, rows, [0], **params))
    text, actions = menu(env, seed=22)
    assert 'REMOVE 0 unlock=2' in text and set(actions) == {3, 6}
    child = env.clone()
    child.step(3)
    text, actions = menu(child, seed=22)
    assert 'ADD 0 lost=2 restore=1' in text and set(actions) == {0, 1, 2}
    assert child.step(1)[-1]['objective'] == 1 and child.step(2)[1] == 1
    assert env.state.selected == (0,) and env.domain.problem.verify(child.best_solution())


def test_rank_restricted_pool_cannot_bypass_exact_add_checks():
    root = repair_root('equiangular_lines', [[1, 1, 1], [1, 1, -1], [1, -1, 1]],
                       [0, 1], dimension=2, alpha='1/3')
    root['pool_spec']['frontier'] = [2]
    env = environment_from_root(root)
    assert not env.is_legal(2) and not env.blockers()[0] & 4
    assert menu(env, 17)[1] and 2 not in menu(env, 17)[1]
    child = env.clone()
    child.step(3)
    assert child.is_legal(2) and menu(child, 17)[1] == [2]
    child.step(2)
    assert not child.is_legal(0) and not env.is_legal(2)
    assert child.domain.problem.verify(child.domain.decode(child.state.selected))


def test_jitter_reaches_every_original_and_reentry_is_branch_local():
    root = repair_root('kissing_number', [[1, 0], [0, 1], [-1, 0], [0, -1]],
                       [0, 1, 2, 3], dimension=2)
    before = root['pool_spec']
    spec = jitter_kissing(before, seed=17, scale=8)
    assert spec == jitter_kissing(before, seed=17, scale=8)
    assert spec['items'][:4] == before['items'] and len(before['items']) == 4
    assert set(spec['jitter']['sources']) == {0, 1, 2, 3}
    env = environment_from_root(dict(root, pool_spec=spec))
    for i, j in zip(spec['jitter']['sources'], spec['frontier'], strict=True):
        if j not in spec['jitter']['small_steps']:
            continue
        branch = env.clone()
        assert not branch.is_legal(j)
        for a in (env.size+i, j, env.size+j, i):
            assert branch.is_legal(a) and branch.step(a)[1] == 0
        assert branch.state.selected == env.state.selected == (0, 1, 2, 3)
        assert branch.blockers() == env.blockers() and env.state.remaining == 8


@pytest.mark.parametrize('metric', [None, [[2, 1], [1, 3]]])
def test_jitter_can_replace_one_original_with_two(metric):
    root = repair_root('kissing_number', [[1, 0]], [0], dimension=2, metric=metric)
    spec = jitter_kissing(root['pool_spec'], seed=87, scale=5)
    env = environment_from_root(dict(root, pool_spec=spec))
    split = sorted(set(spec['frontier']) - set(spec['jitter']['small_steps']))
    assert len(split) == 2 and all(not env.is_legal(i) for i in split)
    for a in [env.size, *split]:
        assert not env.step(a)[-1]['invalid_action']
    assert env.state.best == tuple(split) and env.domain.problem.verify(env.best_solution())


@pytest.mark.parametrize('row', [[1, 0, 0, 1], [0, 0, 0, 0, 0, -2], [1, 2, 3, -3, 0, 2]])
def test_quadratic_jitter_uses_paired_coefficients(row):
    root = repair_root('kissing_number', [row], [0], dimension=len(row)//2, radicand=2)
    spec = jitter_kissing(root['pool_spec'], seed=25, scale=8)
    env = environment_from_root(dict(root, pool_spec=spec))
    assert spec['jitter']['sources'] == [0, 0, 0]
    assert spec['jitter']['small_steps'] == [1] and env.size == 4
    assert all(not env.is_legal(i) for i in [1, 2, 3])
    branch = env.clone()
    for a in (4, 1, 5, 0):
        assert not branch.step(a)[-1]['invalid_action']
    for a in (4, 2, 3):
        assert not env.step(a)[-1]['invalid_action']
    assert env.state.best == (2, 3) and env.domain.problem.verify(env.best_solution())


def test_frontier_holds_refill_until_two_blockers_are_out():
    root = repair_root('kissing_number', [[1, 0, 1], [-1, 0, 1], [0, 0, 1]],
                       [0, 1], dimension=3)
    root['pool_spec']['frontier'] = [2]
    env = environment_from_root(root)
    assert set(menu(env, 3)[1]) == {3, 4, 6}
    env.step(3)
    assert env.is_legal(0) and menu(env, 3)[1] == [4]
    env.step(4)
    assert menu(env, 3)[1] == [2]
    env.step(2)
    assert env.state.remaining == 5 and env.state.best == (0, 1)
    for ids in ([True], [0], [3], [2, 2], []):
        root['pool_spec']['frontier'] = ids
        with pytest.raises(ValueError, match='frontier'):
            environment_from_root(root)


def test_frontier_is_an_opening_and_does_not_force_perpetual_reentry():
    root = repair_root('kissing_number', [[1, 0], [0, 1], [8, 1]], [0, 1], dimension=2)
    root['repair_version'] = 2
    root['pool_spec']['frontier'] = [2]
    env = environment_from_root(root)
    child = env.clone()
    for a in [3, 2]:
        assert a in menu(child, 1)[1]
        child.step(a)
    assert child.opened and not env.opened
    assert child.is_legal(5) and 5 not in menu(child, 1)[1]
    child.step(4)
    child.step(5)
    assert 0 in menu(child, 1)[1]
    assert not env.opened and env.state.selected == (0, 1)


def test_ordered_removals_get_past_immediate_refill():
    root = repair_root('kissing_number', [[1, 0, 1], [-1, 0, 1], [0, 0, 1]],
                       [0, 1], dimension=3)
    env = environment_from_root(root)
    assert 'shared=1' in menu(env, 1)[0]

    class Ordered:
        def propose(self, env, count, seed):
            actions = { (0, 1): [3], (1,): [4, 0], (): [2] }.get(env.state.selected, [])
            return [Proposal(a, json.dumps(env.action_dict(a)), 'baseline') for a in actions]

    cfg = SearchConfig(children=2, expansions=3, force_kinds=(), follow_proposal_order=True)
    tree = search(env, Ordered(), cfg)
    assert tree.nodes[-1].env.state.selected == (2,)
    assert tree.nodes[-1].env.state.remaining == 5
    assert tree.solution == env.best_solution()


@pytest.mark.parametrize('name,params,rows', [
    ('kissing_number', dict(dimension=3), [[1,0,0], [0,1,0], [5,5,5], [5,5,-5]]),
    ('equiangular_lines', dict(dimension=3, alpha='1/3'),
     [[1,0,0], [1,2,2], [1,1,1], [1,1,-1]]),
])
def test_exchange_keeps_ordinary_first_and_continues_past_undo(name, params, rows):
    root = repair_root(name, rows, [0, 1], **params)
    old = environment_from_root(dict(root, repair_version=2))
    env = environment_from_root(dict(root, repair_version=4))
    _, actions, reserved = scored_menu(env, 18)
    assert set(actions) == set(menu(old, 18)[1]) == {4, 5, 8}
    assert scored_menu(old, 18)[2] is None and reserved in (4, 5)
    scores = [0 if a == reserved else 1 if a == 8 else 2 for a in actions]
    order = proposal_order(env, actions, scores, 2, reserved)
    assert [actions[i] for i in order] == [9 - reserved, reserved]
    assert proposal_order(env, actions, scores, 1, reserved) == order[:1]
    child = env.clone()
    child.step(reserved)
    assert child.is_legal(reserved - 4)
    assert scored_menu(child, 18)[1:] == ([9 - reserved], 9 - reserved)
    for a in (9 - reserved, 2, 3):
        assert a in menu(child, 18)[1] and not child.step(a)[-1]['invalid_action']
    assert child.state.remaining == 4 and child.domain.feasible(child.state.selected)
    assert env.state.selected == (0, 1)


def test_coordinated_menu_exposes_suppressed_add_without_forcing_it():
    rows = [[int(i == j) for i in range(12)] for j in range(12)]
    rows.append([1, 1, 1] + [0]*9)
    root = repair_root('kissing_number', rows, [], dimension=12)
    old = environment_from_root(dict(root, repair_version=2))
    env = environment_from_root(dict(root, repair_version=3))
    ordinary = menu(old, 11)[1]
    _, actions, reserved = scored_menu(env, 11)
    assert reserved == 12 and reserved not in ordinary and reserved in actions
    assert len(set(ordinary) & set(actions)) == len(ordinary) - 1
    assert all(env.is_legal(a) for a in actions)


def test_exchange_tie_order_and_undo_priority_keep_the_other_siblings():
    rows = [[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 1, 0], [1, 1, -1, 0], [0, 0, 0, 1]]
    root = repair_root('kissing_number', rows, [0, 1, 4], dimension=4)
    for version in (3, 4, 5):
        env = environment_from_root(dict(root, repair_version=version))
        _, actions, reserved = scored_menu(env, 42)
        scores = [0 if a == reserved else 1 for a in actions]
        order = proposal_order(env, actions, scores, 3, reserved)
        assert actions[order[2 if version == 3 else 1]] == reserved
        env.step(reserved)
        _, actions, reserved = scored_menu(env, 42)
        assert set(actions) == {reserved, 9}
        scores = [int(a == 9) for a in actions]
        order = proposal_order(env, actions, scores, 2, reserved)
        assert [actions[i] for i in order] == ([9, reserved] if version == 3 else [reserved, 9])


@pytest.mark.parametrize('name,params,anchors,decoy,pair', [
    ('kissing_number', dict(dimension=2), [[1, 0], [-1, 0]], [10, 1], [[4, 5], [4, -5]]),
    ('equiangular_lines', dict(dimension=8, alpha='1/2'),
     [[1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]], [0, 1, 1, 0, 1, 0, 1, 0],
     [[0, 1, 1, 0, 1, 1, 0, 0], [0, 1, 1, 0, 0, 0, 1, 1]]),
])
def test_pair_behind_conflicting_first_row(name, params, anchors, decoy, pair):
    for pos in range(3):
        rows = anchors + pair[:pos] + [decoy] + pair[pos:]
        root = repair_root(name, rows, [0, 1], **params)
        for version in (2, 3, 4, 5):
            env = environment_from_root(dict(root, horizon=3, repair_version=version))
            _, actions, reserved = scored_menu(env, 18)
            expect_pair = version == 5 or (version in (3, 4) and pos != 0)
            assert reserved == (5 if expect_pair else None)
            scores = [{6: 2, 10: 1, 5: 0}[a] for a in actions]
            order = proposal_order(env, actions, scores, 2, reserved)
            assert [actions[i] for i in order] == [6, 5 if expect_pair else 10]
        for a in [5, rows.index(pair[0]), rows.index(pair[1])]:
            assert a in menu(env, 18)[1] and not env.step(a)[-1]['invalid_action']
        assert len(env.state.best) == 3 and env.domain.problem.verify(env.best_solution())
