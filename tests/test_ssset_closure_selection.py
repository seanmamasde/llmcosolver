from extremal.problems.salem_spencer.blocks import physical_path
from llmcosolver.ssset.block_search import Budget, candidate_menu, solve
from llmcosolver.ssset.closure_selection import closure_priorities
from llmcosolver.ssset.full_tree import full_tree
from llmcosolver.ssset.refill_actions import refill_menu, refill_tape
from llmcosolver.ssset.width_search import checked, width


def test_closure_priority_preserves_logits_and_uses_only_real_one_fill():
    root = (-8, -7, -5, 2)
    menu, _, _ = candidate_menu(root, root, Budget())
    raw = [0.1 * i for i in range(len(menu))]
    ranks, origins = closure_priorities(root, root, root, menu, raw, 2.0)
    assert raw == [0.1 * i for i in range(len(menu))]
    qualifying = [
        i
        for i, m in enumerate(menu)
        if len(m.state) >= len(root) - 1 and m.fit < width(root)
    ]
    assert qualifying
    for i, m in enumerate(menu):
        if i in qualifying:
            assert origins[i] in ("one_legal_refill", "exact_k_improvement") and ranks[
                i
            ] > max(raw)
        else:
            assert origins[i] == "policy" and ranks[i] == raw[i]


def test_compound_edits_are_fully_charged_and_replay_both_legs():
    root = (-8, -7, -5, 2)
    budget = Budget(depth=3, expansions=8, credits=12)
    menu, counts, _ = refill_menu(root, root, budget)
    by_token = {m.token: m for m in menu}
    extra = refill_tape(root, root, budget)
    assert counts["refill_extra_ap_screens"] == 0 and any(
        t[0] == "restore" for t in by_token
    )
    for row in extra["all_compounds"]:
        if not row["offered"]:
            continue
        choice = by_token[row["token"]]
        cur = set(root)
        for op, x in [*row["first_edits"], row["second_edit"]]:
            (cur.add if op == "add" else cur.remove)(x)
            checked(cur)
        assert sorted(cur) == list(choice.state) and choice.cost == row[
            "total_physical_cost"
        ] == len(physical_path(root, choice.state))
        assert width(choice.state) < width(root) and len(choice.state) == len(root)
    result = solve(
        [{"id": "fixture", "family": "tiny", "root": root}],
        budget,
        lambda rr: [[0.5] * len(q[2]) for q in rr],
        closure_guided="reconstruct",
    )[0]
    assert result["menu_protocol"] == "exact-refill-v1" and result["width"] < width(
        root
    )
    dump = full_tree(result)
    assert dump["best"] == result["best"]
    for exp in dump["expansions"]:
        assert (
            exp["full_screen"]["extension"]["extra_ap_screens"] == 0
            and exp["policy_logits"]
        )
        assert all("score_origin" in m for m in exp["candidates"])


def test_edge_rebuild_checks_both_adds_and_charges_unsuccessful_probes():
    from llmcosolver.ssset.edge_reconstruction import edge_menu, edge_tape

    root = (-5, -4, -1, 5, 6)
    budget = Budget(windows=2, credits=10)
    menu, stats, _ = edge_menu(root, root, budget)
    tape = edge_tape(root, root, budget)
    assert stats["edge_pairs"] == len(tape["edge_pairs"]) > 0
    assert stats["edge_refill_probes"] == sum(
        len(p["second_probes"]) for p in tape["edge_pairs"]
    )
    assert tape["edge_candidates"]
    for candidate in tape["edge_candidates"]:
        op, x, y, a, b = candidate["token"]
        assert op == "edge_rebuild"
        state = set(root)
        for action, value in [("remove", x), ("remove", y), ("add", a), ("add", b)]:
            (state.add if action == "add" else state.remove)(value)
            checked(state)
        assert (
            tuple(sorted(state)) == candidate["endpoint"]
            and len(candidate["edits"]) == 4
        )
    assert all(m.cost == 4 for m in menu if m.token[0] == "edge_rebuild")


def test_walk_respects_path_cap_on_every_charged_branch():
    from llmcosolver.ssset.repair_control import displacement_walk

    root = (-8, -7, -5, 2)
    walk = displacement_walk(
        {"id": "path", "root": root},
        Budget(credits=15, expansions=7),
        refill_menu,
        path_edits=1,
    )
    assert walk["best"] == root and walk["width"] == width(root)
    assert walk["primitive_credits"] > 1
    for event in walk["trace"]:
        assert all(
            event["menu"][edge["i"]]["cost"] <= event["path_remaining"]
            for edge in event["edges"]
        )


def test_small_primitive_budget_cannot_claim_an_uncharged_compound():
    root = (-8, -7, -5, 2)
    b = Budget(credits=1, expansions=1)
    r = solve(
        [{"id": "small", "family": "tiny", "root": root}],
        b,
        closure_guided="reconstruct",
    )[0]
    assert r["best"] == root and r["primitive_credits"] <= 1
