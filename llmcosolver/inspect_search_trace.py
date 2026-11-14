"""Replay every recorded tree edge and verify the actual prompts against its state."""

import argparse
from collections import Counter
import gzip
import importlib
import json
from pathlib import Path

from .search_trace import json_value
from .search import SEARCH_SEMANTICS
from .repair_planning import observe


def normalized(value):
    return json.loads(json.dumps(value, default=json_value))


def inspect(path, make_env):
    with gzip.open(path, "rt") as handle:
        events = [json.loads(line) for line in handle]
    header = events[0]
    assert header["format"] == "search-trace.v1"
    start = next(e for e in events if e["event"] == "search_start")
    env = make_env(header["case"]["root"])
    env.limit_budget(start["config"]["horizon"])
    envs, nodes, proposals = {0: env}, {}, {}
    planning, histories = {}, {}
    if start["config"].get("repair_planning"):
        planning[0], histories[0], _ = observe(env,{})
    kinds, sign_coverage = Counter(), Counter()
    prompts = generations = 0
    for event in events:
        kind = event["event"]
        if kind == "selection":
            active = event["node"]
            generation = None
        elif kind == "planning_context":
            envs[event["node"]].set_planning_context(event["context"])
        elif kind == "prompt":
            assert event["messages"] == envs[active].messages(event["candidate_limit"])
            prompt = event
            prompts += 1
        elif kind == "generation":
            generation = event
            assert event["adapter_sha256"] == header["adapter_sha256"]
            assert event["prompt_ids"] == prompt["prompt_ids"]
            for output in event["response"]["outputs"]:
                assert len(output["tokens"]) == len(output["logprobs"])
            generations += 1
        elif kind == "proposals":
            proposals[event["call"]] = event["proposals"]
            if generation is not None:
                outputs = generation["response"]["outputs"]
                assert len(outputs) == len(event["proposals"])
                for proposal, output in zip(event["proposals"], outputs, strict=True):
                    end = next((i for i, t in enumerate(output["tokens"]) if t in generation["stop_ids"]), len(output["tokens"]))
                    assert proposal["prompt_ids"] == generation["prompt_ids"]
                    assert proposal["token_ids"] == output["tokens"][:end]
                    assert proposal["old_logprobs"] == output["logprobs"][:end]
            for proposal in event["proposals"]:
                action = envs[active].parse_action(proposal["text"])
                kinds[envs[active].action_dict(action)["action"] if action is not None else "INVALID"] += 1
        elif kind == "filter":
            options = {envs[active].action_dict(a)["action"] for a in event["candidate_actions"]}
            if options == {"PLUS", "MINUS"}:
                sampled = {envs[active].action_dict(p["action"])["action"] for p in proposals[event["call"]]
                           if p["action"] is not None}
                sign_coverage["both" if {"PLUS", "MINUS"} <= sampled else "one_or_none"] += 1
        elif kind == "tree":
            for delta in event["nodes"]:
                i = delta["id"]
                if i not in nodes and i != 0:
                    child = envs[delta["parent"]].clone()
                    action = delta["proposal"]["action"]
                    info = child.step(action if action is not None else -1)[-1]
                    assert bool(info["invalid_action"]) == delta["invalid"]
                    envs[i] = child
                    if start["config"].get("repair_planning"):
                        planning[i], histories[i], _ = observe(child,histories[delta["parent"]])
                nodes.setdefault(i, {}).update(delta)
                if start["config"].get("repair_planning") and "planning" in delta:
                    assert delta["planning"] == planning[i], (i,"planning state")
                if "state" in delta:
                    assert normalized(envs[i].state) == delta["state"], (i, "state")
                    assert normalized(envs[i].key()) == delta["environment_key"], (i, "key")
                    assert envs[i].info() == delta["info"], (i, "info")
                canonical = nodes[i]["canonical"]
                if canonical is not None:
                    assert envs[i].key() == envs[canonical].key(), (i, "transposition")
        elif kind == "search_end":
            assert envs[event["best"]].best_solution() == event["summary"]["solution"]
    end = next((e for e in reversed(events) if e["event"] == "search_end"), None)
    if end is not None:
        assert len(proposals) == end["summary"]["calls"]
        assert sum(map(len, proposals.values())) == end["summary"]["raw_proposals"]
    for i, node in nodes.items():
        continuation = (nodes[node["canonical"]]["continuation"] if node["canonical"] is not None else
                        max([node["own"], *[nodes[c]["continuation"] for c in node["children"]]]))
        assert node["continuation"] == continuation, (i, "backup")
    if start.get("search_semantics") == SEARCH_SEMANTICS:
        completed_calls = {e["call"]: e for e in events if e["event"] == "expansion_end"}
        selections = [e for e in events if e["event"] == "selection" and e["call"] in completed_calls]
        counts = Counter()
        local_histories = {i: [[0, node["own"]]] for i, node in nodes.items()}
        for event in selections:
            assert event["call"] < event["focus_call_limit"]
            current = event["node"]
            new = completed_calls[event["call"]]["new_nodes"]
            value = max((nodes[i]["own"] for i in new), default=nodes[current]["own"])
            while current is not None:
                counts[current] += 1
                if value > local_histories[current][-1][1]:
                    local_histories[current].append([counts[current], value])
                current = nodes[current]["parent"]
        for i, node in nodes.items():
            assert node["local_calls"] == counts[i], (i, "local effort")
            history = node["return_history"]
            assert history == local_histories[i], (i, "local return history")
            assert history[0] == [0, node["own"]]
            assert all(a[0] < b[0] and a[1] < b[1] for a, b in zip(history, history[1:]))
            assert history[-1][0] <= counts[i]
            if node["advantage_ready"]:
                siblings = [nodes[c] for c in nodes[node["parent"]]["children"]
                            if nodes[c]["proposal"]["origin"] == "policy"]
                assert len(siblings) >= 2
                budget = min((c["local_calls"] for c in siblings if not c["terminal"]), default=0)
                assert node["comparison_calls"] == budget
                assert budget > 0 or all(c["terminal"] for c in siblings)
                value = next(v for calls, v in reversed(history) if calls <= budget)
                assert node["training_credit"] == (value if node["invalid"] else max(node["prefix"], value))
            else:
                assert node["advantage"] == 0, (i, "unknown advantage")
    return dict(path=str(path), case_id=header["case"]["id"], round=header["completed_round"],
                replayed_nodes=len(nodes), verified_prompts=prompts, verified_generations=generations,
                raw_action_kinds=dict(kinds), sign_expansion_coverage=dict(sign_coverage),
                complete_trace=end is not None, summary=end["summary"] if end else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--environment-factory", required=True)
    args = parser.parse_args()
    module, name = args.environment_factory.split(":")
    print(json.dumps(inspect(args.trace, getattr(importlib.import_module(module), name)), indent=2))


if __name__ == "__main__":
    main()
