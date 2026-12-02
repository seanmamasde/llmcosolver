import json
import random

from extremal import make_env
from extremal.constructions import equiangular
from extremal.problems.equiangular_lines.extension import clique_number, compatibility, extensions
from llmcosolver import RandomPolicy, SearchConfig, search
from llmcosolver.equiangular_sign import Unavailable, action_row, environment
from llmcosolver.search_probes import probe_due


# A 12-line alpha=1/5 system in dimension 9; unlike the rigid E7 lines it admits
# legal lines that block every add-only route back to 12.
D9 = """0+++++++++++ +0-++----++- +-0-++---++- ++-0---++-+- +++-0-+-+--- +-+--0-++-+-
+---+-0+++++ +--+-++0-+-- +--++++-0--- +++---++-0-- ++++-++---0+ +-----+---+0"""


def record(dimension):
    if dimension == 9:
        seidel = [[{"0": 0, "+": 1, "-": -1}[x] for x in row] for row in D9.split()]
        return dict(solution={"seidel": seidel, "alpha": "1/5"}, parameters={"dimension": 9}, objective=12,
                    geometry_class="fixture9", global_status="verified_lower_bound")
    problem, certificate = equiangular(dimension)
    return dict(solution={"seidel": certificate["seidel"], "alpha": "1/3"}, parameters={"dimension": dimension},
                objective=len(certificate["seidel"]), geometry_class=f"fixture{dimension}",
                global_status="globally_optimal")


def test_demonstrations_replay_exactly_and_removals_are_certified_repairs():
    rng, seen = random.Random(11), set()
    for category, dimension in (("ADD", 7), ("SIGN", 9), ("SIGN", 7), ("REMOVE", 9), ("STOP", 7)):
        made = 0
        for _ in range(80):
            if made == 4:
                break
            try:
                row = action_row(record(dimension), category, rng, max_state_lines=48)
            except Unavailable:
                continue
            made += 1
            env = environment(row)
            assert env.messages() == row["messages"][:-1]
            action = env.parse_action(row["messages"][-1]["content"])
            assert env.is_legal(action) and row["kind"] == env.action_dict(action)["action"]
            seen.add(row["kind"])
            if category == "SIGN":
                assert env.mask()[1] and env.mask()[2] and env.state.pending == tuple(row["pending"])
            if category == "REMOVE":
                alpha, before = env.problem.alpha, env.state.matrix
                assert extensions(before, alpha, 9).rank == 9
                assert len(before) + clique_number(compatibility(before, alpha, 9)) < 12
                env.step(action)
                after = env.state.matrix
                assert len(after) + clique_number(compatibility(after, alpha, 9)) >= 12
        assert made == 4, category
    assert seen >= {"ADD", "REMOVE", "STOP"} and seen & {"PLUS", "MINUS"}


def test_sign_decisions_are_free_inside_the_line_level_horizon():
    env = make_env("equiangular_lines", mode="sign", dimension=7, alpha="1/3", horizon=50)
    env.reset(seed=3)
    config = SearchConfig(horizon=10, lookahead=10, children=2, expansions=300, max_nodes=4000)
    result = search(env, RandomPolicy(), config, seed=5)
    assert env.problem.verify(result.solution) and len(result.solution["seidel"]) <= 10
    assert max(n.depth for n in result.nodes) > 10
    assert all(len(n.env.state.matrix) <= 10 for n in result.nodes)
    assert json.loads(env.messages()[1]["content"])["size"] == 0


def test_probe_schedule_by_wall_time_fraction():
    options = dict(time_fraction=0.2, max_seconds=60)
    assert probe_due(5, options, initial=True)
    assert not probe_due(5, options, spent=1000.0, last=None)
    assert not probe_due(5, options, spent=399.0, last=100.0)
    assert probe_due(5, options, spent=400.0, last=100.0)
    assert probe_due(20, dict(interval=10)) and not probe_due(21, dict(interval=10))
