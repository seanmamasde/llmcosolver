import random

from extremal.constructions import equiangular
from llmcosolver.equiangular_repair import trajectory
from llmcosolver.equiangular_sign import Unavailable, environment
from test_equiangular_sign import record


def replay(rows, target):
    env = environment(rows[0])
    initial = env.info()["best_objective"]
    for row in rows:
        assert row["on_policy"] is False
        assert env.messages() == row["messages"][:-1]
        assert environment(row).messages() == row["messages"][:-1]
        assert env.state.remaining == row["remaining"]
        assert not env.step(env.parse_action(row["action"]))[-1]["invalid_action"]
    assert env.info()["best_objective"] == target > initial
    assert env.problem.verify(env.best_solution())


def test_jammed_multiremoval_teacher_replays_to_a_larger_witness():
    found = None
    for seed in range(30):
        try:
            rows = trajectory(record(9), random.Random(seed))
        except Unavailable:
            continue
        if rows[0]["repair_removals"] >= 2:
            found = rows
            break
    assert found is not None
    env = environment(found[0])
    assert not env.mask()[0]
    assert found[0]["remaining"] >= 2*found[0]["repair_removals"] + 12-len(env.state.matrix)
    replay(found, 12)


def test_algebraic_construction_teacher_reaches_six_lines():
    _, solution = equiangular(3)
    witness = dict(parameters={"dimension": 3}, solution=solution, objective=6,
                   geometry_class="icosahedron", global_status="globally_optimal")
    replay(trajectory(witness, random.Random(1), repair=False), 6)


def test_explicit_near_target_prefix_and_validation():
    import pytest

    witness=record(9)
    n=witness['objective']
    rows=trajectory(witness,random.Random(2),repair=False,retained_count=n-2)
    assert len(rows[0]['solution']['seidel'])==n-2
    replay(rows,n)
    for count in (-1,n,True):
        with pytest.raises(ValueError,match='retained count'):
            trajectory(witness,random.Random(2),repair=False,retained_count=count)


def test_same_geometry_embedded_in_different_dimensions_has_distinct_trajectory_id():
    witness=record(9)
    embedded={**witness,'parameters':{'dimension':10}}
    a=trajectory(witness,random.Random(3),repair=False,retained_count=9)
    b=trajectory(embedded,random.Random(3),repair=False,retained_count=9)
    assert a[0]['source_geometry']==b[0]['source_geometry']
    assert a[0]['trajectory_id']!=b[0]['trajectory_id']
