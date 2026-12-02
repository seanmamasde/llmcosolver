import itertools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import pytest

from llmcosolver.ssset.eval.root_queue import RootQueue, fork_remaining


def test_coverage_budget_only_changes_inference_limits():
    from llmcosolver.ssset.eval.coverage import coverage_tree
    from llmcosolver.ssset.preset import tree_config
    base = tree_config()
    assert coverage_tree({}) == base
    deep = coverage_tree({'tree_budget':{'expansions':16384,'lookahead_depth':384,'max_depth_H':768}})
    assert deep.max_depth_H == 768 and deep.lookahead_depth == 384 and deep.expansions == 16384
    assert deep.backup_rule == base.backup_rule and tree_config() == base
    with pytest.raises(ValueError):
        coverage_tree({'tree_budget':{'force_add_synthetic':True}})


def roots():
    return [list(x) for x in itertools.combinations(range(1, 10), 2)]


def claim_one(args):
    path, shard = args
    queue = RootQueue(path)
    try:
        return queue.claim(9, shard, 1)
    finally:
        queue.close()


def test_pass_uniqueness_barrier_and_fresh_seeds(tmp_path):
    queue = RootQueue(tmp_path / "queue.sqlite")
    assert queue.prepare(9, roots()+[[2, 1]], 5, 123, True) == 36
    tasks = queue.claim(9, 0, 4)+queue.claim(9, 1, 4)+queue.claim(9, 2, 100)
    assert len(tasks) == len({t["root_id"] for t in tasks}) == 36
    assert queue.claim(9, 3) == []
    assert queue.stats(9)["pass_id"] == 1
    for task in tasks:
        queue.finish(task)
    again = queue.claim(9, 4)
    assert {t["pass_id"] for t in again} == {2}
    previous = {t["root_id"]: t["seed"] for t in tasks}
    assert all(t["seed"] == previous[t["root_id"]]+36 for t in again)
    assert queue.stats(9)["total_completed"] == 36
    with pytest.raises(ValueError):
        queue.finish(tasks[0])
    with pytest.raises(ValueError):
        queue.claim(9, 0, 0)
    queue.close()


def test_concurrent_claims_across_eight_workers_are_disjoint(tmp_path):
    path = tmp_path / "queue.sqlite"
    queue = RootQueue(path)
    queue.prepare(9, roots(), 5, 7, True)
    queue.close()
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(claim_one, [(path, i % 8) for i in range(36)]))
    tasks = [t for batch in results for t in batch]
    assert len(tasks) == 36
    assert {t["pass_id"] for t in tasks} == {1}
    assert sorted(t["root_id"] for t in tasks) == list(range(36))


def test_hits_stop_only_the_first_target_and_recovery_never_reissues_claims(tmp_path):
    queue = RootQueue(tmp_path / "queue.sqlite")
    queue.prepare(9, roots(), 5, 7, True)
    interrupted = queue.claim(9, 0)
    queue.recover_interrupted()
    following = queue.claim(9, 1)
    assert not {t["root_id"] for t in interrupted} & {t["root_id"] for t in following}
    assert queue.stats(9)["total_interrupted"] == 4
    assert queue.record_hit(9, [1, 2, 4, 8, 9], {"kind": "test"})
    assert not queue.record_hit(9, [1, 2, 6, 8, 9], {"kind": "later"})
    assert queue.hit(9)["solution"] == [1, 2, 4, 8, 9]
    assert queue.claim(9, 2) == []
    with pytest.raises(ValueError):
        queue.prepare(9, roots()[:-1], 5, 7, True)
    queue.close()
    queue = RootQueue(tmp_path / "continue.sqlite")
    queue.prepare(9, roots(), 5, 7, False)
    queue.record_hit(9, [1, 2, 4, 8, 9], {"kind": "test"})
    assert queue.claim(9, 0)  # Continuing phases collect after reaching optimum.
    queue.close()


def test_fork_after_hit_keeps_completed_work_retries_partials_and_leaves_other_phase_running(tmp_path):
    source = RootQueue(tmp_path / "source.sqlite")
    source.prepare(9, roots(), 5, 7, True)
    previous = source.claim(9, 0, 4)
    for i, task in enumerate(previous):
        source.finish(task, interrupted=i >= 2, reason="optimal_hit" if i >= 2 else "budget")
    source.record_hit(9, [1, 2, 4, 8, 9], {"kind": "test"})
    source.prepare(10, roots(), 5, 7, False)
    source.claim(10, 1, 4)
    before = list(source.db.iterdump())
    info = fork_remaining(source.path, tmp_path / "fork.sqlite", 9)
    assert list(source.db.iterdump()) == before
    assert source.stats(10)["counts"]["running"] == 4
    continued = RootQueue(tmp_path / "fork.sqlite")
    assert continued.stats(10) is None
    stats = continued.stats(9)
    assert stats["counts"] == dict(pending=34, running=0, done=2, interrupted=0)
    assert stats["unique_roots_ever"] == stats["total_claimed"] == 4
    assert stats["total_interrupted"] == stats["prior_attempts"] == 2
    assert set(info["requeued_roots"]) == {t["root_id"] for t in previous[2:]}
    assert continued.hit(9) == source.hit(9)
    claims = continued.claim(9, 3, 40)
    assert len(claims) == 34
    assert not {t["root_id"] for t in previous[:2]} & {t["root_id"] for t in claims}
    retried = {t["root_id"]: t for t in claims if t["retry"]}
    for old in previous[2:]:
        assert retried[old["root_id"]]["seed"] != old["seed"]
        assert retried[old["root_id"]]["retry"] == 1
    for task in claims:
        continued.finish(task)
    assert continued.stats(9)["counts"]["done"] == 36
    again = continued.claim(9, 0)
    assert all(t["pass_id"] == 2 and t["retry"] == 0 for t in again)
    continued.close()
    source.close()


def test_fork_refuses_unfinished_handoff_and_existing_destination(tmp_path):
    source = RootQueue(tmp_path / "source.sqlite")
    source.prepare(9, roots(), 5, 7, True)
    task = source.claim(9, 0, 1)[0]
    source.record_hit(9, [1, 2, 4, 8, 9], {"kind": "test"})
    destination = tmp_path / "fork.sqlite"
    with pytest.raises(ValueError, match="running roots"):
        fork_remaining(source.path, destination, 9)
    assert not destination.exists()
    source.finish(task, interrupted=True)
    fork_remaining(source.path, destination, 9)
    with pytest.raises(ValueError, match="already exists"):
        fork_remaining(source.path, destination, 9)
    source.close()


def test_hit_policy_supports_single_target_collection_and_legacy_handoff():
    from llmcosolver.ssset.eval.coverage import stops_on_hit

    assert stops_on_hit({"targets": [194, 204]}, 194)
    assert not stops_on_hit({"targets": [194, 204]}, 204)
    assert not stops_on_hit({"targets": [194]}, 194)
    assert not stops_on_hit({"targets": [194], "stop_after_first_hit": False}, 194)


def test_launcher_uses_four_allocated_gpus_without_changing_model_protocol(tmp_path, monkeypatch):
    import json
    from llmcosolver.ssset.eval.refine import launch_stage

    config = dict(workflow="root_coverage", shards=4, out=str(tmp_path), cache_root=str(tmp_path / "node-local"),
                  project_root="/project", math_root="/math",
                  gpu_python="/env/bin/python", binds=["/project"], container="/cuda.sif")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    commands = []
    monkeypatch.setattr("os.execvp", lambda command, args: commands.append(args))
    launch_stage(SimpleNamespace(config=path))
    assert len(commands) == 1 and "--nproc_per_node=4" in commands[0]
    assert "CUDA_VISIBLE_DEVICES=0,1,2,3" in commands[0]
    assert commands[0][-1] == "--worker"
    assert f"TMPDIR={tmp_path}/node-local/launcher/tmp" in commands[0]
    assert f"XDG_CACHE_HOME={tmp_path}/node-local/launcher/xdg" in commands[0]
    assert not (tmp_path / "cache").exists()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(RuntimeError, match="4 visible GPUs"):
        launch_stage(SimpleNamespace(config=path))


def test_extern_requires_full_adoption_and_exact_device_assignment(monkeypatch):
    from pathlib import Path
    from llmcosolver.ssset.eval import extern

    prefix = '/slurm_test/uid_1/job_7/step_extern'
    groups = f'1:devices:{prefix}\n2:cpuset:{prefix}\n3:freezer:{prefix}\n4:memory:{prefix}/task_0\n5:cpu,cpuacct:{prefix}/task_0'
    assert extern.extern_memory_path(groups, '7') == Path('/sys/fs/cgroup/memory'+prefix+'/task_0')
    with pytest.raises(RuntimeError, match='memory'):
        extern.extern_memory_path(groups.replace('4:memory:'+prefix,'4:memory:/user.slice'), '7')
    with pytest.raises(RuntimeError):
        extern.extern_memory_path(groups, '70')
    monkeypatch.setattr('llmcosolver.ssset.eval.refine.require_owner',lambda cfg:None)
    job = 'JobId=7 UserId=science(1) JobState=RUNNING NumNodes=1 Nodes=test CPU_IDs=2-3,6-7 Mem=8192 GRES=gpu:H200:2(IDX:1,3) '
    xml = '<gpus><gpu><uuid>uuid3</uuid><minor_number>3</minor_number></gpu><gpu><uuid>uuid1</uuid><minor_number>1</minor_number></gpu></gpus>'
    monkeypatch.setattr(extern.subprocess, 'check_output', lambda cmd, **kw: job if cmd[0]=='scontrol' else xml)
    monkeypatch.setattr(extern.os, 'getuid', lambda:1)
    monkeypatch.setattr(extern.os, 'sched_getaffinity', lambda _:set(range(16)))
    pinned = []
    monkeypatch.setattr(extern.os, 'sched_setaffinity', lambda _, cpus:pinned.extend(cpus))
    monkeypatch.setattr(extern, 'verify_memory', lambda j,m:m*2**20)
    cfg = dict(jobid='7', compute_host='test', cpus=4, shards=2)
    assert extern.allocate(cfg)['gpu_uuids'] == ['uuid1','uuid3']
    assert pinned == [2,3,6,7]
    xml = xml.replace('<minor_number>3', '<minor_number>2')
    with pytest.raises(RuntimeError, match='GRES'):
        extern.allocate(cfg)


def test_batch_reports_an_optimum_and_stops_before_another_model_request(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    import json
    import sys
    from llmcosolver.ssset.config import TreeConfig
    from llmcosolver.ssset.eval.batch import run_batch

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kwargs: SimpleNamespace(**kwargs)))
    tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: json.dumps(messages))
    calls, hits = [], []

    def generate(prompts, parameters, **kwargs):
        calls.append(prompts)
        return [SimpleNamespace(outputs=[SimpleNamespace(text='{"action":"ADD","id":0}', token_ids=[1, 2])
                                         for _ in range(param.n)]) for param in parameters]

    engine = SimpleNamespace(reset_prefix_cache=lambda: True, generate=generate)
    task = dict(cohort="test", index=0, n=5, state=[1, 2, 4], optimal=4, steps_remaining=16)
    config = TreeConfig(expansions=10, k_children=1, lookahead_depth=4, max_depth_H=16,
                        max_nodes_per_tree=64, max_expansions_per_node=1,
                        force_action_diversity=False, force_add_synthetic=False, force_remove_synthetic=False)
    result = run_batch(engine, tokenizer, None, [(task, 7)], config, capture=True, snapshot_dir=tmp_path,
                        on_target=lambda i, values: hits.append(tuple(values)), stop_requested=lambda: bool(hits))
    assert hits and hits[0] == (1, 2, 4, 5)
    assert len(calls) == 1
    assert result["roots"][0]["best_size"] == 4
    assert result["roots"][0]["interrupted"]
    import gzip
    with gzip.open(tmp_path / "live.jsonl.gz", "rt") as handle:
        live = [json.loads(line) for line in handle]
    assert live[0]["finished"] and live[0]["expansion_count"] == 1
    assert live[0]["full_tree"]["nodes"]  # Live recovery works without a generation trace.


def test_compact_results_keep_all_witnesses_and_budget_provenance():
    import copy
    from llmcosolver.ssset.eval.coverage import stored_result

    row = dict(seed=17, n=5, root_index=2, best_sets=[[1, 2, 4, 5]], best_size=4,
               interrupted=True, tree={"total_nodes": 2},
               full_tree={"nodes": [{"id": 0}, {"id": 1}], "creation_to_dump_id": [0, 1],
                          "stop_reason": "walltime_budget", "runtime_node_count": 2})
    before = copy.deepcopy(row)
    compact = stored_result(row, compact=True)
    assert row == before and stored_result(row) is row
    assert compact["best_sets"] == row["best_sets"] and compact["seed"] == 17
    assert compact["interrupted"] and compact["root_index"] == 2
    assert "full_tree" not in compact and "nodes" not in compact["tree_summary"]
    assert compact["tree_summary"]["stop_reason"] == "walltime_budget"
