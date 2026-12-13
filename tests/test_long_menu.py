import json

import pytest
from extremal import Pool, get_problem

from llmcosolver.backends import ContextBudgetExceeded
from llmcosolver.geometry_repair import RepairEnv, menu
from llmcosolver.long_menu import pages, prepare, score_batch


def kissing(rows, selected, early=False):
    env = RepairEnv(Pool(get_problem('kissing_number', dimension=len(rows[0])), rows),
                    allow_early_stop=early)
    env.reset(options={'selected': selected})
    env.repair_version = 6
    return env


def test_exact_v6_prompt_features_and_terminal_mask():
    env = kissing([[1, 0], [4, 5], [4, -5]], [0])
    text, actions = prepare(env, 1)
    assert set(actions) == {3, 6}
    assert text.split('\n')[0] == menu(env, 1)[0].split('\n')[0]
    assert 'REMOVE 0 unlock=2 shared=0' in text and 'STOP' in text
    env.step(3)
    text, actions = prepare(env, 1)
    assert set(actions) == {0, 1, 2} and 'ADD 0 lost=2 restore=1' in text
    env.limit_budget(0)
    for build in (prepare, pages):
        with pytest.raises(ValueError, match='no legal'):
            build(env, 1)


def test_exact_rank_mask_and_reverse():
    problem = get_problem('equiangular_lines', dimension=2, alpha='1/3')
    env = RepairEnv(Pool(problem, [[1, 1, 1], [1, 1, -1], [1, -1, 1]]))
    env.reset(options={'selected': [0, 1]})
    assert set(prepare(env, 1)[1]) == {3, 4, 6}
    assert pages(env, 1) == [prepare(env, 1)]
    env.step(3)
    assert set(prepare(env, 1)[1]) == {0, 2, 4}
    env.step(2)
    assert set(prepare(env, 1)[1]) == {4, 5, 6}


def axes(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


@pytest.mark.parametrize('held', [1, 24, 48])
def test_every_legal_id_including_stop_restore_and_last_turn(held):
    env = kissing(axes(48), range(held), early=True)
    env.step(48)
    env.limit_budget(1)
    legal = set(env.candidate_actions())
    assert 0 in legal and 96 in legal
    seen = set()
    for seed in range(160):
        text, actions = prepare(env, seed)
        assert len(actions) == len(set(actions)) == 12
        assert set(actions) <= legal
        assert ('STOP' in text) == (96 in actions)
        assert ('ADD 0 lost=0 restore=1' in text) == (0 in actions)
        if held == 24:
            assert sum(a < 48 for a in actions) >= 4
            assert sum(48 <= a < 96 for a in actions) >= 4
        seen.update(actions)
    assert seen == legal
    assert prepare(env, 7) == prepare(env, 7)
    assert prepare(env, 7)[1] != prepare(env, 8)[1]


def test_high_loss_newcomer_is_sampled_even_with_many_better_adds():
    rows = axes(24) + [[1, 1] + [0] * 22]
    env = kissing(rows, [])
    menus = [prepare(env, seed) for seed in range(48)]
    assert any(24 in actions and 'ADD 24 lost=2 restore=0' in text for text, actions in menus)
    assert all(len(actions) == 12 and set(actions) <= set(range(25)) for _, actions in menus)


def test_joint_blockers_and_low_priority_drops_survive_opening():
    rows = axes(20) + [[1, 1] + [0] * 18, [1, 0, 1] + [0] * 17]
    env = kissing(rows, range(20))
    seen = set()
    for seed in range(80):
        text, actions = prepare(env, seed)
        assert len(set(actions)) == 12 and set(actions) <= set(env.candidate_actions())
        assert {22, 23, 24} <= set(actions)
        assert 'REMOVE 1 unlock=0 shared=1' in text
        seen.update(actions)
    assert seen == set(env.candidate_actions())
    env.step(22)
    assert any(0 in prepare(env, s)[1] for s in range(40))
    env.step(0)
    assert any(22 in prepare(env, s)[1] for s in range(40))


@pytest.mark.parametrize('held,early,edit', [
    (0, False, None), (24, False, None), (12, True, 24), (12, False, 18),
])
def test_pages_cover_exact_mask_once_without_changing_branch(held, early, edit):
    env = kissing(axes(24), range(held), early=early)
    if edit is not None:
        env.step(edit)
    env.limit_budget(1)
    key, legal = env.key(), env.candidate_actions()
    first = prepare(env, 17)
    menus = pages(env, 17)
    assert menus[0] == first and menus == pages(env, 17)
    assert sorted(a for _, moves in menus for a in moves) == legal
    assert env.key() == key and env.candidate_actions() == legal
    for index, (text, moves) in enumerate(menus):
        assert len(moves) == min(12, len(legal) - 12 * index)
        lines = text.splitlines()
        assert lines[0] == first[0].splitlines()[0] and lines[-1] == 'Answer:'
        for letter, action, line in zip('ABCDEFGHIJKL'[:len(moves)], moves, lines[1:-1], strict=True):
            if action < 24:
                row = f'ADD {action} lost=0 restore={int(action in env.state.best)}'
            elif action < 48:
                row = f'REMOVE {action - 24} unlock=0 shared=0'
            else:
                row = 'STOP'
            assert line == f'{letter} {row}'


def test_large_blocker_group_stays_visible_after_first_removal():
    # Sixteen unit directions scaled as e0 + ei meet at the exact kissing boundary.
    rows = axes(65)
    for row in rows[1:17]:
        row[0] = 1
    env = kissing(rows, range(1, 65))
    for paid in (0, 1):
        assert env.blocker_counts([0]).tolist() == [16 - paid]
        blockers = {env.size + i for i in range(1 + paid, 17)}
        seen = set()
        for seed in range(128):
            text, moves = prepare(env, seed)
            assert len(blockers.intersection(moves)) >= 6
            assert 'unlock=0 shared=0' in text
            seen.update(moves)
        assert seen == set(env.candidate_actions())
        assert sorted(a for _, moves in pages(env, 7) for a in moves) == sorted(seen)
        if not paid:
            env.step(env.size + 1)


def test_sometimes_targets_more_expensive_group():
    rows = axes(66)
    for row in rows[2:6]:
        row[0] = 1
    for row in rows[6:22]:
        row[1] = 1
    env = kissing(rows, range(2, 66))
    assert env.blocker_counts([0, 1]).tolist() == [4, 16]
    cheap = {env.size + i for i in range(2, 6)}
    costly = {env.size + i for i in range(6, 22)}
    menus = [set(prepare(env, seed)[1]) for seed in range(64)]
    assert any(cheap <= moves for moves in menus)
    assert any(len(costly & moves) >= 7 and not cheap & moves for moves in menus)
    assert all(cheap <= moves or len(costly & moves) >= 7 for moves in menus)


def test_batched_raw_letter_evidence_and_failures():
    torch = pytest.importorskip('torch')

    class Scorer:
        letters = torch.arange(10, 22)
        scores = torch.full((2, 12), -torch.inf)
        calls = 0

        def encode_text(self, text):
            return list(map(ord, text))

        def logits(self, ids, counts):
            assert torch.is_inference_mode_enabled()
            assert ids == [[97], [98, 99]] and counts == [2, 1]
            self.calls += 1
            return self.scores

    scorer = Scorer()
    scorer.scores[0, :2] = torch.tensor([-3.5, 7.25])
    scorer.scores[1, 0] = 2
    batch = (scorer, ['a', 'bc'], [[10, 5], [8]])
    with pytest.raises(ContextBudgetExceeded):
        score_batch(*batch, 2)
    assert scorer.calls == 0
    rows = score_batch(*batch, 3)
    assert scorer.calls == 1
    assert json.loads(json.dumps(rows, allow_nan=False)) == [
        dict(prompt='a', actions=[10, 5], prompt_ids=[97], letter_ids=[10, 11], logits=[-3.5, 7.25]),
        dict(prompt='bc', actions=[8], prompt_ids=[98, 99], letter_ids=[10], logits=[2.0]),
    ]
    for invalid in ([], [[]], [[0, 0]], [list(range(13))], [[True]]):
        with pytest.raises(ValueError):
            score_batch(scorer, ['a'], invalid, 3)
    scorer.scores[0, 0] = torch.nan
    with pytest.raises(ValueError, match='nonfinite'):
        score_batch(*batch, 3)
    scorer.scores = scorer.scores[:1]
    with pytest.raises(ValueError, match='shape'):
        score_batch(*batch, 3)
