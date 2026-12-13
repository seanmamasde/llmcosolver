"""Release workflows use the native action spaces and independent result checks."""
import json
from pathlib import Path

import pytest


def test_geometry_checkpoint_results(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'examples'))
    from geometry_policy import protocol, verify_results

    factory = protocol('gram')[1]
    root = dict(parameters={'dimension': 1}, points=[[1, 1]], remaining=4, capacity=48, salt=17)
    case = dict(root=root, id='case', initial_size=1, seed=17, cohort='validation', target_size=2)
    env = factory(root)
    add = next(a for a in env.candidate_actions() if json.loads(a)['action'] == 'ADD')
    env.step(add)
    row = dict(case, complete=True, best_size=2, solution=env.best_solution())
    manifest = {'cases': [case]}
    assert verify_results(manifest, [row], factory)['validation']['target_hits'] == 1
    for changes in (dict(best_size=1), dict(seed=99), dict(solution={'gram': [[1, 1], [1, 1]]})):
        with pytest.raises(ValueError):
            verify_results(manifest, [{**row, **changes}], factory)
    assert verify_results(manifest, [dict(row, complete=False)], factory)['validation']['incomplete'] == 1


def test_exchange_scoring_counts_fixed_exterior(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'examples'))
    from geometry_policy import check_result, protocol

    env = protocol('exchange')[1](dict(dimension=3, points=[[1, 0, 0], [-1, 0, 0]],
                                      selected=[0], fixed=3, remaining=4, salt=17))
    solution = env.best_solution()
    check_result(env, solution, 4)
    with pytest.raises(ValueError):
        check_result(env, dict(solution, fixed=4), 5)


def test_transfer_rejects_wrong_stock(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'examples'))
    from geometry_policy import check_exterior

    (tmp_path / 'codes').mkdir()
    (tmp_path / 'codes/d32.npz').write_bytes(b'wrong stock')
    cases = [dict(id='stock', dimension=32, stock_sha256='0' * 64)]
    (tmp_path / 'cases_v1.json').write_text(json.dumps(dict(cases=cases)))
    with pytest.raises(ValueError, match='transfer stock'):
        check_exterior(tmp_path, 'stock', {}, 0)
