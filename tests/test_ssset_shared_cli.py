"""Fixed-k width in the normal CLI, with exact physical accounting and local model replay."""

import gzip
import hashlib
import json
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import pytest
from test_breakthrough_logging import cli

from llmcosolver import SearchConfig, TreeSearch
from llmcosolver.cli import environment_from_root
from llmcosolver.inspect_search_trace import inspect
from llmcosolver.ssset.shared_width import WidthEnv, WidthPolicy

BUDGET = (
    "--horizon",
    12,
    "--credits",
    24,
    "--expansions",
    8,
    "--children",
    3,
    "--lookahead",
    3,
    "--seed",
    11,
)


def ap_free(points):
    return len(points) == len(set(points)) and all(
        a + c != 2 * b for a, b, c in combinations(sorted(points), 3)
    )


def events(pointer):
    with gzip.open(pointer["path"], "rt") as f:
        return [json.loads(line) for line in f]


@pytest.mark.parametrize("offset", [0, 1000003])
def test_normal_supplied_width_reaches_exact_optimum_and_replays_every_edit(tmp_path, offset):
    root = [x + offset for x in (-6, -5, 2, 3)]
    document = {"root": list(reversed(root)), "source": "literal fixture"}
    source, output = tmp_path / "set.json", tmp_path / "result.json"
    source.write_text(json.dumps(document))
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    got = cli("--problem", "salem_spencer", "--input", source, "--output", output, *BUDGET)
    pointer = got.pop("trace")
    assert hashlib.sha256(Path(pointer["path"]).read_bytes()).hexdigest() == pointer["sha256"]
    records = events(pointer)
    assert (
        records[0]["case"]["root"]["input"] == document
        and records[0]["case"]["root"]["input_sha256"] == checksum
    )
    assert records[1]["config"]["force_kinds"] == [] and records[1]["config"]["overgenerate"] == 1
    source.unlink()
    replay = inspect(pointer["index"], environment_from_root)
    assert replay["summary"] == got and replay["complete_trace"]
    assert [b["objective"] for b in pointer["breakthroughs"]][-1] == got["width_gain"]
    all_widths = [
        max(s) - min(s) + 1 for s in combinations(range(root[0], root[-1] + 1), 4) if ap_free(s)
    ]
    assert got["initial_width"] == 10 and got["best_width"] == min(all_widths) == 5
    assert got["best_objective"] == got["width_gain"] == 5 and got["initial_objective"] == 0
    assert got["k"] == len(got["solution"]) == 4 and ap_free(got["solution"])
    assert got["input_coordinates"] == root and got["model_forwards"] == 0
    saved = json.loads(output.read_text())
    assert saved["summary"] == got and saved["trace"] == pointer and saved["nodes"][0]["parent"] is None
    by_id, path_costs, total, macro, underfilled = {0: root}, {0: 0}, 0, False, False
    for event in records:
        if event["event"] == "transition":
            p, i, info = event["parent"], event["child"], event["info"]
            state = set(by_id[p])
            for op, x in info["edits"]:
                if op == "remove":
                    state.remove(x)
                else:
                    assert op == "add" and x not in state
                    state.add(x)
                assert ap_free(state) and all(root[0] <= v <= root[-1] for v in state)
            cost = len(set(by_id[p]) ^ state)
            assert cost == info["edit_cost"] == len(info["edits"])
            assert len(state) == info["current_size"] and info["exact_k"] == (len(state) == 4)
            assert info["objective"] == (10 - (max(state) - min(state) + 1) if len(state) == 4 else 0)
            total += cost
            assert event["aggregate_edits_after"] == total <= 24
            path_costs[i] = path_costs[p] + cost
            assert path_costs[i] <= 12 and saved["nodes"][i]["remaining"] == 12 - path_costs[i]
            by_id[i] = sorted(state)
            macro |= cost > 1
            underfilled |= len(state) < 4
    best = records[-1]["best"]
    assert macro and underfilled and by_id[best] == got["solution"]
    assert (
        total == got["primitive_edits"] == replay["primitive_edits"]
        and total > got["best_path_edits"] == path_costs[best]
    )


def test_same_tree_entry_cached_decoder_and_aggregate_limit_without_archive(monkeypatch):
    import llmcosolver.ssset.shared_width as adapter

    actual_menu, actual_run = adapter.candidate_menu, TreeSearch.run
    generated, invocations = [], []

    def menu(root, points, budget):
        generated.append(points)
        return actual_menu(root, points, budget)

    def run(tree, env, policy, **kwargs):
        invocations.append(tree.config)
        return actual_run(tree, env, policy, **kwargs)

    monkeypatch.setattr(adapter, "candidate_menu", menu)
    monkeypatch.setattr(TreeSearch, "run", run)
    env = WidthEnv([-6, -5, 2, 3], horizon=4, credits=1)
    result, report = WidthPolicy("greedy").search(
        env, SearchConfig(children=8, expansions=12, horizon=4)
    )
    assert len(invocations) == 1 and generated == [env.root]
    assert report["primitive_edits"] == 1 and report["best_width"] == report["initial_width"]
    assert report["best_path_edits"] == 0 and env.state.points == tuple(result.solution)
    assert result.root.env.candidate_actions() == env.candidate_actions() != []
    assert all(n.env.state.remaining >= 0 for n in result.nodes)


def test_sibling_path_budgets_and_actual_node_cap_charges():
    from llmcosolver.search_trace import SearchTrace

    env = WidthEnv([-6, -5, 2, 3], horizon=1, credits=12)
    policy = WidthPolicy()
    cfg = SearchConfig(horizon=1, expansions=8, children=8)
    result, summary = policy.search(env, cfg)
    traced, again = policy.search(env, cfg, trace=SearchTrace())
    assert again == summary and traced.trace() == result.trace()
    assert 1 < summary["primitive_edits"] < 12 and all(
        n.env.state.remaining == 0 for n in result.nodes[1:]
    )
    assert summary["width_gain"] == 0
    limited, report = policy.search(env, SearchConfig(horizon=1, expansions=8, children=8, max_nodes=2))
    assert (
        report["stop_reason"] == "node_budget"
        and report["primitive_edits"] == len(limited.nodes) - 1 == 1
    )


def test_underfilled_descendant_keeps_complete_incumbent_and_aliases_cost_edits():
    env = WidthEnv([-6, -5, 2, 3], horizon=12, credits=60)
    result, report = WidthPolicy("greedy").search(
        env, SearchConfig(horizon=12, lookahead=3, children=3, expansions=32), seed=11
    )
    aliases = [n for n in result.nodes if n.canonical is not None]
    assert aliases and any(
        n.env.state.points != n.env.state.best
        and n.env.info()["best_width"] == 5
        and n.env.info()["objective"] == 0
        for n in result.nodes
    )
    costs = {
        n: len(set(n.parent.env.state.points) ^ set(n.env.state.points))
        for n in result.nodes
        if n.parent
    }
    assert sum(costs.values()) == report["primitive_edits"] == 60
    assert sum(costs[n] for n in aliases) > 0
    assert report["expansion_budget"] == report["calls"] == 32 and report["children_per_call"] == 3


def test_no_hit_singleton_and_historical_n(tmp_path, monkeypatch):
    state = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    root = tmp_path / "one.json"
    root.write_text("[-17]")
    one = cli("--input", root)
    assert "trace" not in one and not state.exists()
    assert one["solution"] == [-17] and one["initial_width"] == one["best_width"] == 1
    assert one["primitive_edits"] == one["model_forwards"] == one["calls"] == one["width_gain"] == 0
    saved = cli("--input", root, "--trace-dir", tmp_path / "singleton")
    assert inspect(saved["trace"]["index"], environment_from_root)["summary"] == one
    root.write_text("[-6,-5,2,3]")
    hit = cli("--input", root, *BUDGET)
    assert Path(hit["trace"]["path"]).is_relative_to(state / "llmcosolver/search-trees")
    assert inspect(hit["trace"]["index"], environment_from_root)["summary"]["best_width"] == 5
    old = cli(
        "--problem",
        "salem_spencer",
        "--n",
        5,
        "--horizon",
        5,
        "--lookahead",
        2,
        "--expansions",
        10,
        "--children",
        8,
        "--seed",
        7,
    )
    assert (
        old["best_objective"] == 4 and "best_width" not in old and old["search_scope"] == "finite_pool"
    )


@pytest.mark.parametrize(
    "document", [[], [1, 1], [-3, 0, 3], [True, 4], [1, 1.25], {"root": "1,2"}, {"coordinates": [1, 2]}]
)
def test_rejects_bad_literal_input_without_writing_results(tmp_path, document):
    source = tmp_path / "input.json"
    source.write_text(json.dumps(document))
    output = tmp_path / "result.json"
    proc = subprocess.run(
        [sys.executable, "-m", "llmcosolver", "search", "--input", source, "--output", output],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2 and "error:" in proc.stderr and not output.exists()


@pytest.mark.parametrize("credits,expected_width", [(1, 10**12+1), (2, 2)])
def test_normal_and_historical_pair_cli(tmp_path, credits, expected_width):
    pair = [-4, 10**12-4]
    source = tmp_path / "pair.json"
    source.write_text(json.dumps(pair))
    output = tmp_path / "shared.json"
    result = cli("--input", source, "--output", output, "--credits", credits, "--windows", 1, "--offsets", 256)
    assert result["best_width"] == expected_width and result["primitive_edits"] == credits
    assert result["solution"] == ([-4, -3] if credits == 2 else pair)
    if credits == 2:
        tape = events(result["trace"])
        old_root = dict(tape[0]["case"]["root"])
        assert old_root.pop("pair_repair")
        assert environment_from_root(old_root).candidate_actions() == []
        assert tape[0]["case"]["root"]["menu_limits"]["windows"] == 1
        assert tape[0]["case"]["root"]["menu_limits"]["offsets"] == 256
        assert inspect(result["trace"]["index"], environment_from_root)["summary"]["best_width"] == 2
    else:
        assert "trace" not in result
    historical = tmp_path / "block.json"
    subprocess.run([sys.executable, "-m", "llmcosolver.ssset.block_cli", "--input", source, "--output", historical,
                    "--geometry-only", "--credits", str(credits)], capture_output=True, check=True)
    row = json.loads(historical.read_text())
    assert row["width"] == expected_width and row["best"] == result["solution"]
    assert row["full_tree"]["accepted_primitive_credits"] == credits


def test_input_conflicts_and_existing_profile_commands(tmp_path):
    root = tmp_path / "root.json"
    root.write_text("[-6,-5,2,3]")
    for args in (
        ("--n", "10"),
        ("--problem", "kissing_number"),
        ("--output", str(root)),
        ("--credits", "0"),
        ("--adapter", "no-base"),
    ):
        p = subprocess.run(
            [sys.executable, "-m", "llmcosolver", "search", "--input", root, *args],
            check=False,
            text=True,
            capture_output=True,
        )
        assert p.returncode == 2 and root.read_text() == "[-6,-5,2,3]"
    for command, option in (("width_cli", "--heuristic"), ("block_cli", "--geometry-only")):
        output = tmp_path / (command + ".json")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "llmcosolver.ssset." + command,
                option,
                "--input",
                root,
                "--output",
                output,
                "--expansions",
                "2",
            ],
            check=True,
            capture_output=True,
        )
        data = json.loads(output.read_text())
        assert data["k"] == len(data["best"]) == 4 and ap_free(data["best"]) and data["width"] <= 10


def test_model_cli_uses_exact_forward_letter_logits_and_same_physical_budget(tmp_path):
    pytest.importorskip("torch")
    from test_online_rl import tiny_adapter
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from llmcosolver.models import load_lora
    from llmcosolver.ssset.block_lm import BlockPolicy
    from llmcosolver.ssset.width_search import LETTERS

    _, base, adapter = tiny_adapter(tmp_path)
    vocab = {x: i for i, x in enumerate(["<unk>", "<s>", "</s>", *LETTERS])}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", eos_token="</s>", pad_token="</s>", bos_token="<s>"
    )
    tokenizer.chat_template = "{{ messages[0]['content'] }}\nAnswer: "
    tokenizer.save_pretrained(base)
    root = tmp_path / "root.json"
    root.write_text("[-6,-5,2,3]")
    got = cli(
        "--input",
        root,
        "--trace-dir",
        tmp_path / "model-trees",
        "--model",
        base,
        "--adapter",
        adapter,
        *BUDGET,
    )
    pointer = got.pop("trace")
    control = cli("--input", root, "--trace-dir", tmp_path / "control-trees", *BUDGET)
    assert got["aggregate_edit_budget"] == control["aggregate_edit_budget"] == 24
    assert got["path_edit_budget"] == control["path_edit_budget"] == 12
    assert got["primitive_edits"] <= 24 and got["best_path_edits"] <= 12
    replay = inspect(pointer["index"], environment_from_root)
    assert (
        replay["summary"] == got
        and 0 < replay["verified_scored_menus"] == got["model_forwards"] <= got["calls"]
    )
    records = events(pointer)
    assert (
        records[0]["decoder"] == "block-menu-v1"
        and records[0]["adapter_sha256"]
        == hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    )
    assert not any(e["event"] == "generation" for e in records)
    env = environment_from_root(records[0]["case"]["root"])
    model, tok = load_lora(str(base), adapter_path=str(adapter), device="cpu")
    model.eval()
    scorer = BlockPolicy(model, tok)
    prompt = next(e for e in records if e["event"] == "prompt")
    first = next(e for e in records if e["event"] == "menu_scores")
    request = (
        env.root,
        env.state.points,
        env.menu()[0],
        min(first["path_remaining"], first["aggregate_remaining"]),
    )
    assert scorer.encode(*request) == prompt["prompt_ids"]
    assert scorer.scores([request])[0] == pytest.approx(first["logits"], abs=1e-6)
    assert first["letter_ids"] == [tok.encode(c, add_special_tokens=False)[0] for c in first["letters"]]
    assert all(
        not p["old_logprobs"] and p["origin"] == "policy"
        for e in records
        if e["event"] == "proposals"
        for p in e["proposals"]
    )
