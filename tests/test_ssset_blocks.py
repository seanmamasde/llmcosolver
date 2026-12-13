import pytest

from llmcosolver.ssset.block_data import physical_states
from llmcosolver.ssset.block_search import Budget, candidate_menu, solve
from llmcosolver.ssset.width_search import checked, width


def test_every_charged_layout_replays_and_underfill_cannot_win():
    root = (1, 2, 5, 11, 12)
    b = Budget(windows=3, offsets=24, credits=16, expansions=7, depth=3)
    ms, counts, _ = candidate_menu(root, root, b)
    assert counts["placements_screened"] and any(m.token[0] == "seat" for m in ms)
    for m in ms:
        states = list(physical_states(root, m.state))
        assert len(states) - 1 == m.cost and all(checked(s) == s for s in states)
    r = solve([{"id": "test", "family": "fixture", "root": root}], b)[0]
    credit = 0
    best = width(root)
    seen = {root}
    for e in r["trace"]:
        assert e["state"] in seen and e["credit_before"] == credit
        for c in e["edges"]:
            q = e["menu"][c["i"]]
            s = c["state"]
            credit += len(set(s) ^ set(e["state"]))
            assert q["cost"] == len(set(e["state"]) ^ set(s))
            assert credit == c["end_credit"]
            seen.add(s)
            if len(s) == len(root):
                best = min(best, width(s))
    assert (
        r["width"] == best
        and r["primitive_credits"] == credit <= 16
        and len(r["best"]) == len(root)
    )


def test_singleton_preserves_coordinates():
    r = solve([{"id": "one", "family": "fixture", "root": [-7]}], Budget())[0]
    assert r["best"] == (-7,) and r["width"] == 1 and not r["path"]


@pytest.mark.parametrize("root", [(-17, 8), (10**15, 10**15 + 10**12)])
def test_exact_pair_uses_two_edits_and_tape_without_enumerating_interval(root, monkeypatch):
    from llmcosolver.ssset import block_search
    from llmcosolver.ssset.full_tree import full_tree, geometry_tape

    def unexpected_mask(*args):
        raise AssertionError("an exact pair needs no dense insertion mask")

    monkeypatch.setattr(block_search, "legal_insertions", unexpected_mask)
    case = dict(root=root, family="fixture", id="pair")
    budget = Budget(credits=2)
    expected = (root[0], root[0]+1)
    for primitive_only in (False, True):
        row, = solve([case], budget, primitive_only=primitive_only)
        taped = full_tree(row, primitive_only=primitive_only)
        assert row["best"] == expected and row["width"] == 2 and row["primitive_credits"] == 2
        assert [step["edits"] for step in row["path"]] == [[("remove", root[1])], [("add", root[0]+1)]]
        first, second = taped["expansions"]
        assert first["full_screen"]["removal_probes"] == [root[1]]
        assert second["full_screen"]["all_ranked_insertions"] == [root[0]+1]
        assert second["geometry"]["legal_adds"] == width(root)-1
    short, = solve([case], Budget(credits=1))
    assert short["best"] == root and short["primitive_credits"] == 1 and short["gain"] == 0
    assert geometry_tape(root, expected, budget)["removal_probes"] == []


def test_underfilled_three_point_root_keeps_its_historical_removal_floor():
    from llmcosolver.ssset.full_tree import geometry_tape

    root = (-3, -2, 3)
    assert geometry_tape(root, root[:2], Budget())["removal_probes"] == []
    assert all(move.token[0] != "remove" for move in candidate_menu(root, root[:2], Budget())[0])
