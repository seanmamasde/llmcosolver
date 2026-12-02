from dataclasses import replace
import json
import random

import pytest

from llmcosolver.equiangular_jammed import environment, failed_teacher_ids, require_jammed, teacher_rows, Curriculum
from llmcosolver.equiangular_repair import trajectory
from llmcosolver.equiangular_sign import Unavailable
from test_equiangular_sign import record


def jammed_fixture():
    for seed in range(30):
        try:
            rows = trajectory(record(9), random.Random(seed), max_points=96)
        except Unavailable:
            continue
        return rows[0], [r["action"] for r in rows], 12
    raise AssertionError("expected a small jammed repair")


def test_compact_prompt_lossless_and_jammed_teacher_replay():
    root, actions, target = jammed_fixture()
    env = environment(root)
    require_jammed(env)
    body = json.loads(env.messages()[1]["content"])
    lower = [[1 if c == "+" else -1 for c in r] for r in body["seidel_lower_signs"]]
    assert lower == [list(r[:i]) for i,r in enumerate(env.state.matrix)]
    rows = teacher_rows(root, actions, target)
    assert rows[0]["kind"] == "REMOVE" and all(r["on_policy"] is False for r in rows)
    for row in rows:
        assert env.messages() == row["messages"][:-1]
        env.step(env.parse_action(row["action"]))
    assert env.info()["best_objective"] == target
    with pytest.raises(ValueError, match="own incumbent"):
        changed = environment(root)
        changed.state = replace(changed.state, matrix=changed.state.matrix[:-1])
        require_jammed(changed)


def test_teacher_only_follows_completed_same_root_failure():
    roots = [{"trajectory_id": str(i)} for i in range(4)]
    groups = [dict(complete=True, initial_size=10, best_sizes=[10,10]),
              dict(complete=True, initial_size=10, best_sizes=[10,11]),
              dict(complete=False, initial_size=10, best_sizes=[10,10]),
              dict(complete=True, initial_size=10, best_sizes=[12,12])]
    assert failed_teacher_ids(groups, roots) == ["0"]
    with pytest.raises(ValueError): failed_teacher_ids(groups, roots[:-1])


def test_fixed_probes_use_jammed_root_and_improvement_target():
    root, actions, target = jammed_fixture()
    c = Curriculum.__new__(Curriculum)
    c.cfg = {"search": {"horizon":192}}
    c.identity = {"test":True}
    t = {"id":"root", "root":root,"actions":actions,"target_size":target,"source_geometry":"test"}
    c.trajectories = {"train":[t],"validation":[t],"ood":[t]}
    options = {"interval":20,"seed":47,"roots_per_split":{"train":1,"validation":1,"ood":1},"repeats":2}
    manifest = c.fixed_probes(options)
    assert len(manifest["cases"]) == 6
    assert all(case["target_size"] == len(root["solution"]["seidel"])+1 for case in manifest["cases"])
    assert all(case["root_bucket"] == "strict_jammed" for case in manifest["cases"])
    with pytest.raises(ValueError): c.fixed_probes({**options,"time_fraction":.1})


def test_teacher_cache_eviction_does_not_drop_current_failed_root():
    root,actions,target=jammed_fixture()
    c=Curriculum.__new__(Curriculum)
    c.cfg={"expert_actions_per_rank":32}
    c.by_id={"old":{"root":root,"actions":actions,"target_size":target},
             "new":{"root":root,"actions":actions,"target_size":target}}
    path=teacher_rows(root,actions,target)
    c.teacher_cache={"old":path,**{str(i):path for i in range(15)}}
    group={"complete":True,"initial_size":len(root["solution"]["seidel"]),
           "best_sizes":[len(root["solution"]["seidel"])]*2}
    rows,stats=c.teachers([group,group],[{"trajectory_id":"old"},{"trajectory_id":"new"}],seed=1)
    assert stats["failed_roots"]==2 and rows[0]["kind"]==rows[1]["kind"]=="REMOVE"
