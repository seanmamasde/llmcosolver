"""Exercise the coordinate examples with no download or model dependency."""
import importlib
from pathlib import Path

import numpy as np
import pytest

from extremal.exact import matrix_rank


@pytest.fixture
def example(monkeypatch):
    root = Path(__file__).resolve().parents[1] / 'examples/gemma4_equiangular'
    monkeypatch.syspath_prepend(str(root))
    return importlib.import_module('coordinate_search')


def test_extension_from_parent_only(example, tmp_path):
    import shutil
    name = 'd68-parent.npz'
    shutil.copyfile(example.WITNESSES/name, tmp_path/name)
    env, info = example.build(tmp_path, 68, True, 681414, 128)
    assert info['initial'] == 344 and info['free'] == 64
    assert info['candidates'] == {'cover': 64, 'sign': 86}
    result = example.greedy(env)
    assert len(result['witness']) == result['best'] == 348
    assert env.domain.problem.verify(result['witness'])
    assert len(env.state.selected) == 344
    with pytest.raises(ValueError):
        example.build(tmp_path, 67, True, 681414, 128)


@pytest.mark.parametrize('d', range(55, 69))
def test_all_coordinate_starts(example, d):
    env, info = example.build(example.WITNESSES, d, False, 681414, 128)
    n, rank, alpha = {67: (364, 67, '1/9'), 68: (378, 68, '1/9')}.get(d, (344, 43, '1/7'))
    assert info['initial'] == n and info['alpha'] == alpha
    assert matrix_rank(env.best_solution()) == rank
    assert {'sign', 'kernel', 'quartet', 'lift'} <= info['candidates'].keys()
    assert env.domain.feasible(env.state.selected)


def test_coordinate_cli_writes_standalone_witness(example, tmp_path, monkeypatch):
    import json
    import sys

    out = tmp_path / 'run'
    monkeypatch.setattr(sys, 'argv', ['coordinate_search.py', '--dimension', '68', '--extension',
                                      '--mode', 'greedy', '--out', str(out)])
    example.main()
    assert example.verify(out / 'witness.npz') == (68, 348, 9)
    assert json.loads((out / 'result.json').read_text())['best'] == 348
    with np.load(out / 'witness.npz', allow_pickle=False) as z:
        assert set(z.files) == {'dimension', 'cosine_denominator', 'points', 'metric', 'equations'}


def test_modular_kernel(example):
    from coordinate_candidates import kernel_flip
    rng = np.random.default_rng(11)
    for _ in range(8):
        a = rng.integers(0, 9, (6, 19))
        assert not ((a @ kernel_flip(a, rng)) % 2).any()
