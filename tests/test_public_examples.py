"""Exercise the public walkthroughs without downloading weights."""
import importlib
import json
from pathlib import Path

import pytest
from extremal import get_problem, load_witnesses

EXAMPLES = Path(__file__).parents[1] / 'examples'


def test_sidon_walkthrough(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    train = importlib.import_module('train_sidon')
    problem = get_problem('sidon_demo', n=8)
    assert problem.verify([1, 2, 5, 7])
    for invalid in ([1, 2, 3], [1, 1], [True], [9], [0], ['2']):
        assert not problem.verify(invalid)
    source = tmp_path / 'tiny.jsonl'
    source.write_text(json.dumps(dict(problem='sidon_demo', parameters={'n': 8}, solution=[1, 2, 5, 7])))
    row, = load_witnesses('sidon_demo', path=source, verify=True)
    moves = list(train.demonstration(row, 17))
    assert [json.loads(action)['id'] for _, action in moves] == [0, 1, 4, 6]
    with pytest.raises(ValueError):
        list(train.demonstration(dict(row, parameters={'n': 20}), 17))


def test_ssset_menu_inference(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES / 'gemma4_ssset'))
    infer = importlib.import_module('infer')
    def generate(messages, count):
        assert 'ADD_CANDIDATES' in messages[1]['content']
        return ['{"action":"ADD","id":0}'] * count
    result = infer.solve(9, [1], 2, generate)
    assert result['calls'] == 2 and result['best_size'] > 1
    assert get_problem('salem_spencer', n=9).verify(result['solution'])
    assert result['metrics']['forced_children_fraction'] == 0
    with pytest.raises(ValueError):
        infer.solve(9, [1, 2, 3], 2, generate)
