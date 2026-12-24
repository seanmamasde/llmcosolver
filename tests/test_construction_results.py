"""Small offline checks for the tables, the encodings and rejection of bad witnesses."""
import importlib
import json
import re
from pathlib import Path

import numpy as np
import pytest
from extremal.problems.salem_spencer.verifier import verify

EXAMPLES = Path(__file__).parents[1] / 'examples'


@pytest.mark.parametrize('problem,total', [('ssset', 672), ('kissing', 22), ('equiangular', 293)])
def test_links_and_objectives(problem, total):
    folder = EXAMPLES / ('gemma4_' + problem)
    text = (folder / 'README.md').read_text()
    rows = re.findall(r'^\| (\d+) \| ([\d,]+) \| (?:\*\*)?\[([\d,]+)\]\((witnesses/[^)]+)\)(?:\*\*)? \| ([+-]?[\d,]+) \|', text, re.MULTILINE)
    assert len(rows) == total == len({r[0] for r in rows})
    assert len({r[3] for r in rows}) == total
    if problem == 'kissing':
        assert {p.name for p in (folder / 'witnesses').glob('d*.npz')} == {Path(r[3]).name for r in rows}
        intro, table = text.split('| Dimension | Cohn lower bound | Points and witness | Delta |', 1)
        date = re.search(r'\(last compared: \d{1,2} [A-Z][a-z]{2} \d{4}\)\.$', intro.rstrip())
        homepage = (EXAMPLES.parent / 'README.md').read_text()
        assert date and text.count('(last compared:') == 1 and homepage.count(date.group()) == 1
        counts = {int(d): int(n.replace(',', '')) for d, _, n, _, _ in rows}
        for line in table.splitlines():
            if line.startswith('| ') and '(witnesses/d' in line:
                fields = line.split('|')
                d = int(fields[1])
                if d >= 49:
                    assert int(fields[6].replace(',', '')) == counts[d] - int(fields[5].replace(',', ''))
                else:
                    assert len(fields) == 6
    for key, previous, current, link, gain in rows:
        i, old, n, delta = (int(v.replace(',', '')) for v in (key, previous, current, gain))
        assert delta == (old - n if problem == 'ssset' else n - old)
        if problem != 'kissing':
            assert delta > 0
        path = folder / link
        assert path.is_file()
        if problem == 'ssset':
            row = json.loads(path.read_bytes())
            assert row['k'] == i == len(row['A']) and row['n'] == n
            assert min(row['A']) == 1 and max(row['A']) == n
        else:
            with np.load(path, allow_pickle=False) as z:
                assert int(z['dimension']) == i
                if 'count' in z:
                    assert int(z['count']) == n
                elif problem == 'kissing':
                    key = 'a' if 'a' in z else 'points'
                    assert z[key].shape == ((n, i, 4) if i == 25 else (n, i))
                    if i == 33:
                        assert key == 'a' and z['b'].shape == (n, i) and int(z['r']) == 2
    if problem == 'ssset':
        assert verify(row['A'], n)[:2] == (True, i)


def test_geometry_examples(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXAMPLES / 'gemma4_equiangular'))
    monkeypatch.syspath_prepend(str(EXAMPLES / 'gemma4_kissing'))
    lines = importlib.import_module('verify_witness')
    points = importlib.import_module('verify_points')
    p48 = importlib.import_module('p48')
    folder = EXAMPLES / 'gemma4_equiangular/witnesses'
    assert lines.verify(folder / 'd67.npz') == (67, 364, 9)
    assert lines.verify(folder / 'd68.npz') == (68, 378, 9)
    assert lines.verify(folder / 'd68-extension.npz') == (68, 348, 9)
    assert lines.verify(folder / 'd1057.npz') == (1057, 34831, 33)
    with np.load(folder / 'd1057.npz', allow_pickle=False) as z:
        invalid = dict(z)
    invalid['phase_bits'][1] = invalid['phase_bits'][0]
    path = tmp_path / 'bad.npz'
    np.savez(path, **invalid)
    with pytest.raises(AssertionError):
        lines.verify(path)
    np.savez(path, dimension=2, points=[[1, 0], [2, 1]], metric=np.eye(2, dtype=int))
    with pytest.raises(ValueError, match='Excess'):
        points.verify(path)
    np.savez(path, dimension=2, points=[[1, 0], [-1, 0], [0, 1]], metric=np.eye(2, dtype=int))
    assert points.verify(path) == (2, 3, 3)
    shell = np.eye(48, dtype='i1')[::-1].copy()
    assert p48.signed_ids(shell, np.stack((shell[1], -shell[0]))).tolist() == [2, 1]
