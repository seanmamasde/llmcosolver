import pytest
from extremal.constructions import salem_spencer
from llmcosolver.ssset.domain.prompt import build_messages, full_remove_menu
from llmcosolver.ssset.domain.solver import Solver


def test_training_and_eval_menus_restore_context():
    problem, witness = salem_spencer(365)
    assert len(witness) == 64 and problem.verify(witness)
    solver = Solver(365, witness)
    training = build_messages(solver, turns_remaining=192)
    assert "REMOVE_CANDIDATES (showing 32/64;" in training[1]["content"]
    with pytest.raises(RuntimeError), full_remove_menu():
        text = build_messages(solver, turns_remaining=192)[1]["content"]
        assert "REMOVE_CANDIDATES (showing 64/64;" in text
        rows = text.split("REMOVE_CANDIDATES", 1)[1].split("DONE allowed:", 1)[0]
        seen = {
            int(line.split("|")[0])
            for line in rows.splitlines()
            if line.split("|")[0].strip().isdigit()
        }
        assert seen == set(range(64))
        raise RuntimeError("restore prompt mode on error")
    assert build_messages(solver, turns_remaining=192) == training
