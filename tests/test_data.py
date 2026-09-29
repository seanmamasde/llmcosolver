import pytest
from extremal import Pool, get_problem
from llmcosolver.data import repair_record, replay


def test_generic_teacher_builder_and_strict_replay():
    pool = Pool(
        get_problem("salem_spencer", n=9),
        range(1, 10),
        target=[0, 1, 3, 7, 8],
        family="test",
    )
    row = repair_record(pool, [0, 2], [0, 1, 3, 7, 8], horizon=12)
    states = list(replay(pool, row))
    assert len(states) == len(set(row["initial"]) ^ set(row["target"]))
    assert row["target_status"] == "matches_pool_upper_bound" and not row["on_policy"]
    row["target_size"] = 999
    with pytest.raises(ValueError, match="cardinality"):
        list(replay(pool, row))


def test_worsening_trajectory_is_not_expert_data():
    pool = Pool(get_problem("salem_spencer", n=9), range(1, 10), family="test")
    row = {
        "schema": "extremal.repair.v1",
        "pool_id": pool.identifier,
        "family_id": "test",
        "split": "train",
        "initial": [0, 1],
        "target": [0],
        "target_size": 1,
        "horizon": 12,
        "target_status": "verified_feasible",
        "on_policy": False,
        "moves": [
            {
                "selected": [0, 1],
                "remaining": 12,
                "action": {"action": "REMOVE", "id": 1},
                "encoded_action": 10,
            }
        ],
    }
    with pytest.raises(ValueError, match="strictly improve"):
        list(replay(pool, row))


def test_cycling_cursor_restores_order(tmp_path):
    import gzip, json
    from llmcosolver.data import cycling_records

    (tmp_path / "shards").mkdir()
    with gzip.open(tmp_path / "shards/00000.jsonl.gz", "wt") as f:
        for i in range(5):
            f.write(json.dumps({"split": "train", "id": i}) + "\n")
    stream = cycling_records(tmp_path)
    for _ in range(7):
        next(stream)
    restored = cycling_records(tmp_path, 7)
    assert [next(stream) for _ in range(8)] == [next(restored) for _ in range(8)]
