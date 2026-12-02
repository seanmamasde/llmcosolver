import gzip
import hashlib
import json
from pathlib import Path
import random

from extremal.constructions import equiangular
from llmcosolver.equiangular_repair import Curriculum, trajectory


def dataset(tmp_path):
    manifest = dict(grammar="exact_sign_v2", splits={})
    for split, d in (("train", 2), ("validation", 3), ("ood", 6)):
        _, solution = equiangular(d)
        record = dict(parameters={"dimension": d}, solution=solution, objective=len(solution["seidel"]),
                      geometry_class=split, global_status="globally_optimal")
        rows = trajectory(record, random.Random(2), repair=False)
        for row in rows:
            row["split"] = split
        bank = [dict(id=rows[0]["trajectory_id"], root=rows[0], actions=[r["action"] for r in rows],
                     target_size=record["objective"], removals=0)]
        for suffix, values in ((split, rows), (split+"_trajectories", bank)):
            with gzip.open(tmp_path/f"{suffix}.jsonl.gz", "wt") as handle:
                for row in values:
                    handle.write(json.dumps(row)+"\n")
        manifest["splits"][split] = dict(
            sha256=hashlib.sha256((tmp_path/f"{split}.jsonl.gz").read_bytes()).hexdigest(),
            trajectories_sha256=hashlib.sha256((tmp_path/f"{split}_trajectories.jsonl.gz").read_bytes()).hexdigest())
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))


def test_curriculum_uses_only_training_trajectories_and_real_budget(tmp_path):
    dataset(tmp_path)
    cfg = dict(data=str(tmp_path), repair_probability=.75, global_scope_weight=.2,
               roots_per_rank=2, expert_actions_per_rank=8, search={"horizon": 20})
    curriculum = Curriculum(cfg)
    envs, experts, roots = curriculum.sample(17)
    assert len(envs) == 2 and len(experts) == 8
    assert all(e.state.remaining == 20 and e.problem.dimension == 2 for e in envs)
    assert all(r["source_geometry"] == "train" for r in roots+experts)
    assert all(not r["on_policy"] for r in experts)
    assert curriculum.sample(17)[1:] == (experts, roots)


def test_group_roots_preserve_best_pending_and_exclude_solved_and_heldout(tmp_path):
    dataset(tmp_path)
    cfg = dict(data=str(tmp_path),repair_probability=.75,global_scope_weight=.2,
               roots_per_rank=2,expert_actions_per_rank=8,search={"horizon":20})
    curriculum=Curriculum(cfg)
    envs,metadata=curriculum.sample_group_roots(7,8)
    rows={r['example_id']:r for r in curriculum.rows['train']}
    for env,meta in zip(envs,metadata,strict=True):
        assert meta['source_geometry']=='train'
        assert env.state.remaining==20
        assert env.info()['best_objective']<env.problem.reference.upper
        assert env.state.pending==tuple(rows[meta['example_id']]['pending'])
        assert env.best_solution()==rows[meta['example_id']]['best_solution']
    assert curriculum.sample_group_roots(7,8)[1]==metadata
