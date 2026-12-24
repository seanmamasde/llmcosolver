import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from extremal import get_problem
from extremal.constructions import kissing

from llmcosolver import export_witness
from llmcosolver.cli import main
from llmcosolver.witness import export_result, repack_witness

EXAMPLES = Path(__file__).parents[1] / 'examples'


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, 'argv', ['llmcosolver', *map(str, args)])
    main()


@pytest.mark.parametrize('name,mode,check', [
    ('kissing_number', 'gram', 'verify_points'),
    ('equiangular_lines', 'seidel', 'verify_witness'),
])
def test_search_and_offline_export_match(monkeypatch, tmp_path, name, mode, check):
    monkeypatch.syspath_prepend(str(EXAMPLES / ('gemma4_kissing' if mode == 'gram' else 'gemma4_equiangular')))
    report = tmp_path / 'result.json'
    witness = tmp_path / 'math' / 'result.npz'
    run(monkeypatch, 'search', '--problem', name, '--mode', mode, '--dimension', 3, '--policy', 'greedy',
        '--expansions', 4, '--children', 2, '--horizon', 8, '--trace-dir', tmp_path / 'trees',
        '--output', report, '--witness', witness)
    saved = json.loads(report.read_text())
    assert saved['nodes'] and saved['trace']['index']
    assert importlib.import_module(check).verify(witness)[:2] == (3, saved['summary']['best_objective'])
    with np.load(witness, allow_pickle=False) as z:
        fields = {'dimension', 'metric', 'points'}
        if mode == 'seidel':
            fields.update(('cosine_denominator', 'equations'))
        assert set(z.files) == fields and all(z[k].dtype.kind == 'i' for k in fields)
    again = tmp_path / 'again.npz'
    run(monkeypatch, 'export-witness', '--input', report, '--output', again, '--dimension', 3)
    assert witness.read_bytes() == again.read_bytes()
    assert witness.stat().st_mode & 0o777 == 0o600


def test_export_single_evaluation_record_checks_angle_and_size(tmp_path):
    row = {'dimension': 2, 'best_size': 2, 'angle': '1/3',
           'solution': {'seidel': [[0, 1], [1, 0]], 'alpha': '1/3'}}
    path = tmp_path / 'eval.npz'
    for change in ({'angle': '1/5'}, {'best_size': 3}, {'best_size': True}, {'dimension': 1}):
        with pytest.raises(ValueError):
            export_result({**row, **change}, path)
    export_result(row, path)
    with np.load(path, allow_pickle=False) as z:
        assert len(z['points']) == 2 and z['cosine_denominator'] == 3


def test_pool_metric_and_quadratic_directions(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXAMPLES / 'gemma4_kissing'))
    from verify_points import verify

    p, rows = kissing(2)
    doc = {'summary': {'solution': rows, 'best_objective': len(rows)}, 'nodes': ['private']}
    path = tmp_path / 'points.npz'
    with pytest.raises(ValueError, match='pool'):
        export_result(doc, path, problem='kissing_number', dimension=2)
    export_result(doc, path, pool={'problem': p.name, 'parameters': p.parameters()})
    assert verify(path) == (2, 6, 15)
    f = tmp_path / 'quadratic.npz'
    problem = get_problem('kissing_number', dimension=2, radicand=2)
    export_witness(f, problem, [[1, 0, 0, 1], [-1, 0, 0, -1]])
    assert verify(f) == (2, 2, 1)


def test_wide_export_check_and_repack(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXAMPLES / 'gemma4_kissing'))
    from extremal.certificates import unpack_points
    from verify_points import verify

    m = 2**196 + 1
    rows = [[1, 1, 0], [m, 0, m + 1], [-m, 1, -m]]
    report = {'problem': 'kissing_number', 'parameters': {'dimension': 3},
              'solution': rows, 'best_objective': 3}
    src, file = tmp_path / 'result.json', tmp_path / 'out.npz'
    src.write_text(json.dumps(report))
    run(monkeypatch, 'export-witness', '--input', src, '--output', file)
    assert verify(file) == (3, 3, 3)
    again = tmp_path / 'again.npz'
    repack_witness(file, again)
    assert file.read_bytes() == again.read_bytes()
    with np.load(file, allow_pickle=False) as z:
        arrays = dict(z)
    x = arrays['points']
    assert x.shape == (3, 3, 4) and unpack_points(x).tolist() == rows
    x[1, 2, 0] -= 2  # Change m+1 to m-1, just across the 60-degree boundary.
    bad = tmp_path / 'bad.npz'
    np.savez(bad, **arrays)
    with pytest.raises(ValueError, match='wide'):
        verify(bad)
    x[1, 2, 0] = 2**62
    np.savez(bad, **arrays)
    with pytest.raises(ValueError, match='digits'):
        verify(bad)
    with pytest.raises(ValueError, match='digits'):
        repack_witness(bad, tmp_path / 'invalid.npz')


def test_exact_circle_exchange_keeps_the_fixed_exterior(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from extremal import load_witnesses
    from gemma4_kissing.exchange_cases import coordinate_case
    from gemma4_kissing.verify_points import verify
    from geometry_policy import export_exchange, restore_exchange

    from llmcosolver.kissing_exchange import action, environment
    from llmcosolver.pools import circle_candidates

    m = 2**95
    u, v, fixed = [1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, m]
    base, out = tmp_path / 'start.npz', tmp_path / 'final.npz'
    export_witness(base, get_problem('kissing_number', dimension=4), [u, v, fixed])
    slopes = [f'{m+1}/{m}', f'-{m+1}/{m}']
    candidates = list(circle_candidates(u, v, 2, slopes))
    case = coordinate_case(base, [0, 1], [*candidates, [0, 0, 0, 1]])
    env = environment(case['root'])
    assert len(env.patch.points) == 4 and env.offset == 1
    for i in (2, 3):
        assert not env.step(action('PLACE', i))[-1]['invalid_action']
    solution = env.best_solution()
    assert env.info()['best_objective'] == 4
    result = restore_exchange(base, case, solution, 4)
    export_exchange(out, case['root'], solution, 4, result)
    assert verify(out) == (4, 4, 6)
    record, = load_witnesses('kissing_number', out, verify=True)
    assert record['solution']['vectors'] == [fixed, v, *map(list, candidates)]
    assert record['objective'] == 4
    export_result(record, tmp_path / 'copy.npz')
    with pytest.raises(ValueError, match='stock'):
        restore_exchange(out, case, solution, 4)
    with pytest.raises(ValueError, match='row IDs'):
        coordinate_case(base, [-1, 0], candidates)
    with pytest.raises(ValueError):
        list(circle_candidates(u, v, 0, slopes))


def test_coordinate_export_preserves_angles_and_omits_metadata(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXAMPLES / 'gemma4_equiangular'))
    from verify_witness import verify

    doc = {'dimension': 2, 'best': 2, 'seed': 98, 'checkpoint': 'private', 'witness': [[1, 0], [0, 1]],
           'parameters': {'dimension': 2, 'alpha': '1/2', 'metric': [[1, 1], [1, 4]]}}
    file = tmp_path / 'lines.npz'
    export_result(doc, file)
    assert verify(file) == (2, 2, 2)
    with np.load(file, allow_pickle=False) as z:
        assert set(z.files) == {'dimension', 'points', 'metric', 'cosine_denominator', 'equations'}
        assert z['points'].tolist() == [[2, 0], [0, 1]]
    with pytest.raises(ValueError, match='dimension'):
        export_result(doc, tmp_path / 'wrong.npz', dimension=3)


@pytest.mark.parametrize('weight', [1, 1001])
def test_single_line_has_no_pairwise_divisibility_constraint(weight, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES / 'gemma4_equiangular'))
    from verify_witness import verify

    problem = get_problem('equiangular_lines', dimension=2, alpha='1/3', metric=[[weight, 0], [0, 1]])
    file = tmp_path / 'one.npz'
    export_witness(file, problem, [[1, 0]], expected_size=1)
    assert verify(file) == (2, 1, 3)


def test_bad_or_conflicting_outputs_are_not_published(tmp_path, monkeypatch):
    path = tmp_path / 'a.npz'
    p, rows = kissing(2)
    with pytest.raises(ValueError):
        export_witness(path, p, [[1.0, 0]])
    with pytest.raises(SystemExit):
        run(monkeypatch, 'search', '--problem', 'kissing_number', '--output', path, '--witness', path)
    with pytest.raises(SystemExit):
        run(monkeypatch, 'search', '--witness', path)
    assert not path.exists()
    path.write_bytes(b'keep')
    with pytest.raises(FileExistsError):
        export_witness(path, p, rows)
    assert path.read_bytes() == b'keep' and not list(tmp_path.glob('.pending-*'))


def test_repack_rejects_extra_fields_and_noninteger_arrays(tmp_path):
    source, target = tmp_path / 'source.npz', tmp_path / 'target.npz'
    np.savez(source, dimension=1, points=[[1]], metric=[[1]], seed=999)
    with pytest.raises(ValueError, match='fields'):
        repack_witness(source, target)
    np.savez(source, dimension=1, points=[[1.0]], metric=[[1]])
    with pytest.raises(ValueError, match='integers'):
        repack_witness(source, target)
    assert not target.exists()


def test_repack_factored_lines_and_minimal_shell(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES / 'gemma4_equiangular'))
    from verify_witness import verify

    line = EXAMPLES / 'gemma4_equiangular/witnesses/d1057.npz'
    target = tmp_path / 'lines.npz'
    repack_witness(line, target)
    assert verify(target) == (1057, 34831, 33)
    for d in range(54, 60):
        source = EXAMPLES / f'gemma4_kissing/witnesses/d{d}.npz'
        path = tmp_path / source.name
        repack_witness(source, path)
        with np.load(path, allow_pickle=False) as z, np.load(source, allow_pickle=False) as original:
            assert set(z.files) == set(original.files)
            assert all(np.array_equal(z[k], original[k]) for k in z.files)
            used = np.unpackbits(z['selected'], axis=1, bitorder='little').any(axis=0)
            assert used[:len(z['local'])].all() and not used[len(z['local']):].any()
            assert np.array_equal(z['lines'], np.arange(len(z['a'])))


def test_exchange_needs_full_exterior(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from geometry_policy import export_exchange

    path = tmp_path / 'patch.npz'
    root = {'dimension': 2, 'fixed': 1, 'points': [[1, 0], [-1, 0]]}
    solution = {'fixed': 1, 'selected': [0]}
    with pytest.raises(ValueError, match='exterior'):
        export_exchange(path, root, solution, 2, None)
    assert not path.exists()
    export_exchange(path, root, solution, 2, {'points': root['points'], 'metric': [[1, 0], [0, 1]]})
    with np.load(path, allow_pickle=False) as z:
        assert z['points'].tolist() == root['points']
