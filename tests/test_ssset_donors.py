from dataclasses import asdict

from llmcosolver.ssset.block_search import Budget, candidate_menu
from llmcosolver.ssset.donor_search import choose, follow
from llmcosolver.ssset.width_search import checked


def test_donor_decisions_do_not_use_placement_results_and_switches_are_charged():
    root = (0, 1, 7, 8)
    case = {
        "id": "fixture",
        "family": "toy",
        "wave": "toy",
        "k": 4,
        "root": root,
        "options": [
            {
                "coordinates": (0, 1, 6, 8),
                "initial_cut": 2,
                "left_rank": 0,
                "right_rank": 0,
                "right_reflect": False,
                "root_shape": "first",
            },
            {
                "coordinates": (0, 1, 3, 8),
                "initial_cut": 2,
                "left_rank": 0,
                "right_rank": 1,
                "right_reflect": False,
                "root_shape": "second",
            },
        ],
    }
    decisions = choose(case, [3.0, -2.0])
    assert sorted(decisions["picks"]) == [0, 1]
    conf = asdict(Budget(windows=1, offsets=4, depth=2, expansions=3))
    conf["floor"] = 2
    result = follow(case, decisions, conf)
    credits = 0
    for b in result["branches"]:
        assert b["switch_cost"] == len(set(root) ^ set(b["tree"]["root"]))
        assert b["credit_before"] == credits and b["minimum_switch_cardinality"] >= 2
        for e in b["tree"]["trace"]:
            for edge in e["edges"]:
                assert checked(edge["state"]) == edge["state"]
                assert len(set(e["state"]) & set(edge["state"])) >= 2
        credits += b["switch_cost"] + b["tree"]["primitive_credits"]
    assert result["credits"] == credits <= result["credit_cap"] and len(
        result["best"]
    ) == len(root)


def test_minimum_retained_covers_all_internal_physical_edits():
    root = (0, 1, 7, 8)
    full, _, _ = candidate_menu(root, root, Budget(windows=2))
    guarded, stats, _ = candidate_menu(
        root, root, Budget(windows=2), minimum_retained=len(root)
    )
    assert full and not guarded and stats["below_replay_floor"] > 0
