"""Private production archives, including simultaneous CLI runs and interrupted searches."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

import pytest
from extremal import make_env
from llmcosolver import Proposal, RandomPolicy, SearchConfig, search
from llmcosolver.cli import environment_from_root
from llmcosolver.inspect_search_trace import inspect
from llmcosolver.search_trace import SearchTrace, capture_search


def cli(*args):
    result = subprocess.run([sys.executable, "-m", "llmcosolver", "search", *map(str, args)],
                            text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


def test_overlapping_cli_outputs_bind_each_early_best_to_its_complete_tree(tmp_path):
    output = tmp_path / "result.json"
    args = ("--n", 5, "--horizon", 5, "--lookahead", 2, "--children", 8, "--expansions", 10, "--seed", 7, "--output", output)
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(lambda _: cli(*args), range(2))
    assert a["trace"]["path"] != b["trace"]["path"]
    env = make_env(n=5, horizon=5)
    env.reset(seed=7)
    plain = search(env, RandomPolicy(), SearchConfig(horizon=5, lookahead=2, children=8, expansions=10), seed=7)
    legacy = json.loads(output.read_text())
    assert legacy["nodes"] == json.loads(json.dumps(plain.trace()))
    assert legacy["summary"] == plain.summary() and legacy["trace"] in [a["trace"], b["trace"]]
    for result in (a, b):
        pointer = result.pop("trace")
        assert result == plain.summary() and result["best_objective"] == 4
        path = Path(pointer["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == pointer["sha256"]
        assert stat.S_IMODE(path.stat().st_mode) == stat.S_IMODE(Path(pointer["index"]).stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        replay = inspect(pointer["index"], environment_from_root)
        assert replay["complete_trace"] and replay["summary"] == result and replay["replayed_nodes"] == len(plain.nodes)
        assert [hit["objective"] for hit in pointer["breakthroughs"]] == [1, 2, 3, 4]
        with gzip.open(path, "rt") as handle:
            events = [json.loads(line) for line in handle]
        assert events[0]["baseline"] == "random" and events[0]["model"] is None
        assert events[1]["seed"] == 7 and events[1]["config"]["expansions"] == 10
        assert events[0]["case"]["root"]["pool_spec"]["items"] == list(range(1, 6))
        assert sum(len(e["proposals"]) for e in events if e["event"] == "proposals") == 240
        assert any(n.get("canonical") is not None for e in events if e["event"] == "tree" for n in e["nodes"])
        assert events[-1]["summary"]["calls"] > pointer["breakthroughs"][-1]["call"] + 1
    assert not list(output.parent.rglob("*.partial.jsonl")) and not list(output.parent.rglob(".pending-*"))


def test_cli_private_default_and_no_hit_preserve_pool_input(tmp_path, monkeypatch):
    state = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    source = tmp_path / "empty.json"
    spec = dict(schema="extremal.pool.v1", problem="salem_spencer", parameters={"n": 5}, items=[],
                target=[], family="empty", source_metadata={"revision": 7})
    source.write_text(json.dumps(spec))
    plain = cli("--pool", source, "--expansions", 2)
    assert "trace" not in plain and not state.exists()
    output = tmp_path / "no-hit.json"
    assert cli("--pool", source, "--expansions", 2, "--output", output) == plain
    saved = json.loads(output.read_text())
    assert set(saved) == {"summary", "nodes"} and saved["summary"] == plain and not (tmp_path / "search-trees").exists()
    explicit = cli("--pool", source, "--expansions", 2, "--trace-dir", tmp_path / "all")
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    source.unlink()
    pointer = explicit.pop("trace")
    with gzip.open(pointer["path"], "rt") as handle:
        root = json.loads(next(handle))["case"]["root"]
        assert root["pool_spec"] == spec and root["pool_sha256"] == checksum
    assert not pointer["breakthroughs"] and inspect(pointer["index"], environment_from_root)["summary"] == explicit == plain
    hit = cli("--n", 3, "--expansions", 1)
    assert Path(hit["trace"]["path"]).is_relative_to(state / "llmcosolver/search-trees")


def test_archive_retains_raw_rejections_and_node_budget_cutoff(tmp_path):
    env = make_env(n=5, horizon=3)
    env.reset(seed=7)
    class Policy:
        def propose(self, env, count, seed):
            def valid(action):
                return Proposal(action, json.dumps(env.action_dict(action)), "baseline")
            return [valid(0), valid(0), Proposal(1, "bad-json"), valid(2), valid(3)]
    policy = Policy()
    with capture_search(tmp_path, policy, case=dict(id="rejections", root={})) as trace:
        search(env, policy, SearchConfig(children=3, expansions=2, max_nodes=3, force_kinds=()), trace=trace)
    with gzip.open(trace.archive["path"], "rt") as handle:
        events = [json.loads(line) for line in handle]
    raw = next(e["proposals"] for e in events if e["event"] == "proposals")
    filtered = next(e for e in events if e["event"] == "filter")
    assert [p["action"] for p in raw] == [0, 0, 1, 2, 3] and raw[2]["text"] == "bad-json"
    assert [p["action"] for p in filtered["fresh"]] == [0, None, 2, 3]
    assert [p["action"] for p in filtered["selected"]] == [0, None, 2]
    assert [e["info"]["invalid_action"] for e in events if e["event"] == "transition"] == [False, True]
    assert inspect(trace.archive["index"], lambda _: env.clone())["summary"]["stop_reason"] == "node_budget"


def test_failed_later_call_preserves_error_and_improved_prefix(tmp_path):
    class Interrupted(RandomPolicy):
        calls = 0
        def propose(self, env, count, seed):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("interrupted generation")
            return super().propose(env, count, seed)

    env = make_env(n=5, horizon=5)
    env.reset(seed=7)
    policy = Interrupted()
    policy.trace = SearchTrace()
    previous = policy.trace
    with pytest.raises(RuntimeError, match="interrupted generation") as error:
        with capture_search(tmp_path, policy, case=dict(id="fixture", root={})) as trace:
            search(env, policy, SearchConfig(expansions=3), seed=7, trace=trace)
    assert policy.trace is previous and trace.archive["index"] in error.value.__notes__[0]
    replay = inspect(trace.archive["index"], lambda _: env.clone())
    assert not replay["complete_trace"] and replay["error"]["type"] == "RuntimeError"
    assert replay["breakthroughs"] == [dict(call=0, node=1, objective=1)]
    assert replay["replayed_nodes"] > 1 and not list(tmp_path.glob("*.partial.jsonl"))


def test_hard_exit_leaves_replayable_journal_at_first_gain(tmp_path):
    factory = tmp_path / "interrupted.py"
    factory.write_text('''from extremal import make_env
from llmcosolver import RandomPolicy
import os

def build(seed, horizon):
    env = make_env(n=5, horizon=horizon)
    env.reset(seed=seed)
    original = RandomPolicy.propose
    def propose(policy, current, count, proposal_seed):
        if current.state.best:
            os._exit(31)
        return original(policy, current, count, proposal_seed)
    RandomPolicy.propose = propose
    return env
''')
    trace_dir = tmp_path / "trees"
    command = [sys.executable, "-m", "llmcosolver", "search", "--factory", "interrupted:build", "--trace-dir", trace_dir]
    process = subprocess.run(command, env={**os.environ, "PYTHONPATH": str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", "")})
    assert process.returncode == 31
    journal, = trace_dir.iterdir()
    assert journal.name.endswith(".partial.jsonl") and stat.S_IMODE(journal.stat().st_mode) == 0o600
    with journal.open("ab") as handle:
        handle.write(b'{"event":')
    def original_env(*, seed, horizon):
        env = make_env(n=5, horizon=horizon)
        env.reset(seed=seed)
        return env
    replay = inspect(journal, original_env)
    assert not replay["complete_trace"] and replay["breakthroughs"] == [dict(call=0, node=1, objective=1)]


def test_custom_curriculum_replays_its_sample_and_original_root_metadata(tmp_path):
    from llmcosolver.online_rl import rollout_trace

    class Curriculum:
        identity = {"domain": "five"}
        def __init__(self, cfg):
            self.n = cfg["n"]
        def sample(self, seed):
            env = make_env(n=self.n, horizon=4)
            env.reset(seed=seed, options={"selected": [seed % self.n]})
            return [env], [], [{"origin": seed, "initial_size": 1}]

    cfg = dict(n=5, curriculum_factory="fixture:Curriculum")
    envs, _, roots = Curriculum(cfg).sample(7)
    policy, archives = RandomPolicy(), []
    with rollout_trace(tmp_path, policy, envs[0], cfg=cfg, identity=Curriculum.identity, metadata=roots[0],
                       sample_seed=7, index=0, step=3, rank=0, world=1, archives=archives) as trace:
        result = search(envs[0], policy, SearchConfig(horizon=4, expansions=2), seed=11, trace=trace)
    assert inspect(archives[0]["index"], Curriculum)["summary"] == result.summary()
    Curriculum.identity = {"domain": "changed"}
    with pytest.raises(AssertionError, match="curriculum identity differs"):
        inspect(archives[0]["index"], Curriculum)


def test_repeated_explicit_save_never_overwrites_first_capture(tmp_path):
    path = tmp_path / "fixture.jsonl.gz"
    first = SearchTrace(source="old").save(path)
    second = SearchTrace(source="retry").save(path)
    assert first["path"] == str(path) and second["path"] != str(path)
    for source, pointer in (("old", first), ("retry", second)):
        with gzip.open(pointer["path"], "rt") as handle:
            assert json.loads(next(handle))["source"] == source
