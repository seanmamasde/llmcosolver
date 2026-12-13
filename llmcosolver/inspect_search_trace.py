"""Replay every recorded tree edge and verify the actual prompts against its state."""

import argparse
from collections import Counter
import gzip
import hashlib
import importlib
import json
from pathlib import Path

from .search_trace import digest, json_value
from .search import SEARCH_SEMANTICS


def normalized(value):
    return json.loads(json.dumps(value, default=json_value))


def records(path):
    partial = str(path).endswith(".partial.jsonl")
    with (open if partial else gzip.open)(path, "rb") as handle:
        for line in handle:
            if partial and not line.endswith(b"\n"):
                break  # A hard stop may interrupt the final append.
            yield json.loads(line)


def replay_root(header, make_env):
    root = header["case"]["root"]
    loader = header.get("root_loader", "row")
    if loader == "row":
        return make_env(root)
    if loader == "seed_horizon":
        return make_env(seed=root["seed"], horizon=root["horizon"])
    if loader == "curriculum_sample":
        curriculum = make_env(root["config"])
        envs, _, metadata = curriculum.sample(root["sample_seed"])
        i = root["index"]
        assert digest(curriculum.identity) == digest(root["curriculum_identity"]), "curriculum identity differs"
        assert digest(metadata[i]) == digest(root["metadata"]), "sampled root metadata differs"
        return envs[i]
    raise ValueError(f"Unknown trace root loader {loader!r}")


def inspect(path, make_env):
    path = Path(path)
    index = None
    if path.name.endswith(".index.json"):
        index = json.loads(path.read_text())
        # The index and tree travel together even when their archive directory moves.
        path = path.with_name(Path(index["trace"]["path"]).name)
        with path.open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == index["trace"]["sha256"], "tree checksum differs"
    events = records(path)
    header = next(events)
    assert header["format"] == "search-trace.v1"
    root = header["case"]["root"]
    if "root_sha256" in header:
        assert digest(root) == header["root_sha256"], "root checksum differs"
    if index is not None:
        assert (header["run_id"], header["case"]["id"], header["root_sha256"]) == (
            index["run_id"], index["case_id"], index["root_sha256"])
    envs, nodes, local_histories, pending_edges = {}, {}, {}, {}
    planning, histories = {}, {}
    geometry_proposals = {0: digest(None)} if header.get("decoder") == "geometry-menu-v1" else None
    in_expansion = awaiting_end = False
    kinds, sign_coverage, counts = Counter(), Counter(), Counter()
    prompts = generations = calls = raw_count = edit_count = menu_count = scored_menus = 0
    end = start = error = None
    breakthroughs = []
    for event in events:
        kind = event["event"]
        if kind == "search_start":
            start = event
            env = replay_root(header, make_env)
            env.limit_budget(start["config"]["horizon"])
            envs[0] = env
            best = env.info()["best_objective"]
        elif kind == "selection":
            in_expansion = True
            active = event["node"]
            selection = event
            generation = menu = prompt = geometry = None
        elif kind == "geometry_menu":
            from .geometry_repair import proposal_order, scored_menu

            assert geometry is None and header["decoder"] == "geometry-menu-v1"
            geometry = event
            text, actions, reserved = scored_menu(envs[active], selection["seed"])
            assert text == event["prompt"] and actions == event["actions"]
            assert event["adapter_sha256"] == header["adapter_sha256"]
            assert len(event["prompt_ids"]) + 1 <= header["context"]
            logits = event["logits"]
            assert len(logits) == len(actions) == len(set(event["letter_ids"]))
            assert event["order"] == proposal_order(envs[active], actions, logits, start["config"]["children"], reserved)
            scored_menus += 1
            prompts += 1
        elif kind == "planning_context":
            envs[event['node']].set_planning_context(event['context'])
        elif kind == "prompt":
            assert event["messages"] == envs[active].messages(event["candidate_limit"], **event.get("message_options", {}))
            prompt = event
            prompts += 1
        elif kind == "menu_scores":
            assert menu is None
            menu = event
            menu_count += 1
            admitted = menu["offered"][:start["config"]["max_nodes"]-len(envs)]
            arrivals = []
            envs[active].verify_menu(menu, edit_count, selection["seed"], start["config"]["children"])
            assert menu["adapter_sha256"] == header.get("adapter_sha256")
            assert menu["strategy"] == (header.get("decoder") or header.get("baseline") or menu["strategy"])
            if menu["logits"] is not None:
                assert prompt is not None and prompt["fits_context"] and len(menu["letter_ids"]) == len(menu["logits"])
                assert len(set(menu["letter_ids"])) == len(menu["letter_ids"])
                assert prompt["message_options"]["primitive_credits"] == min(menu["aggregate_remaining"], menu["path_remaining"])
                scored_menus += 1
        elif kind == "generation":
            generation = event
            assert event["adapter_sha256"] == header["adapter_sha256"]
            assert event["prompt_ids"] == prompt["prompt_ids"]
            for output in event["response"]["outputs"]:
                assert len(output["tokens"]) == len(output["logprobs"])
            generations += 1
        elif kind == "proposals":
            proposals = event["proposals"]
            assert event["call"] == calls
            calls += 1
            raw_count += len(proposals)
            if header.get("decoder") == "geometry-menu-v1":
                assert geometry is not None and start["config"]["force_kinds"] == []
                for p, i in zip(proposals, geometry["order"], strict=True):
                    assert p["origin"] == "policy" and not p["old_logprobs"]
                    assert p["prompt_ids"] == geometry["prompt_ids"]
                    assert p["token_ids"] == [geometry["letter_ids"][i]]
                    assert p["action"] == geometry["actions"][i] == envs[active].parse_action(p["text"])
                seen = {nodes[i]['proposal']['action'] for i in nodes[active]['children']}
                fresh = [p for p in proposals if p['action'] not in seen]
                admitted = [p['action'] for p in fresh[:start['config']['max_nodes']-len(envs)]]
                arrivals = []
            if menu is not None:
                assert [p["action"] for p in proposals] == [p["text"] for p in proposals] == menu["offered"]
                for proposal in proposals:
                    assert not proposal["old_logprobs"]
                    if menu["logits"] is not None:
                        i = menu["letters"].index(proposal["action"])
                        assert proposal["origin"] == "policy" and proposal["prompt_ids"] == prompt["prompt_ids"]
                        assert proposal["token_ids"] == [menu["letter_ids"][i]]
                    else:
                        assert proposal["origin"] == "baseline"
            if generation is not None:
                outputs = generation["response"]["outputs"]
                assert len(outputs) == len(event["proposals"])
                for proposal, output in zip(event["proposals"], outputs, strict=True):
                    stop = next((i for i, t in enumerate(output["tokens"]) if t in generation["stop_ids"]), len(output["tokens"]))
                    assert proposal["prompt_ids"] == generation["prompt_ids"]
                    assert proposal["token_ids"] == output["tokens"][:stop]
                    assert proposal["old_logprobs"] == output["logprobs"][:stop]
            for proposal in event["proposals"]:
                action = envs[active].parse_action(proposal["text"])
                kinds[envs[active].action_dict(action)["action"] if action is not None else "INVALID"] += 1
        elif kind == "filter":
            if geometry is not None:
                assert event['fresh'] == event['selected'] == fresh, 'geometry filter proposal mismatch'
            if menu is not None:
                remaining = menu["aggregate_remaining"] if menu["solver"].get("skipped_aggregate_edit_cap") else None
                assert event["candidate_actions"] == envs[active].candidate_actions(aggregate_remaining=remaining)
                assert [p["action"] for p in event["selected"]] == menu["offered"]
            options = {envs[active].action_dict(a)["action"] for a in event["candidate_actions"]}
            if options == {"PLUS", "MINUS"}:
                sampled = {envs[active].action_dict(p["action"])["action"] for p in proposals
                           if p["action"] is not None}
                sign_coverage["both" if {"PLUS", "MINUS"} <= sampled else "one_or_none"] += 1
        elif kind == "transition":
            i, parent = event["child"], event["parent"]
            child = envs[parent].clone()
            action = event["action"]
            if geometry_proposals is not None:
                assert geometry is not None
                geometry_proposals[i] = digest(fresh[len(arrivals)])
            if menu is not None or geometry is not None:
                assert parent == active and action == admitted[len(arrivals)]
                arrivals.append(action)
            _, reward, terminated, truncated, info = child.step(action if action is not None else -1)
            assert (reward, terminated, truncated) == (event["reward"], event["terminated"], event["truncated"])
            assert normalized(info) == event["info"], (i, "transition")
            if "aggregate_edits_after" in event:
                edit_count += len(info["edits"])
                assert edit_count == event["aggregate_edits_after"] <= envs[0].credits
                assert envs[parent].state.remaining - child.state.remaining == info["edit_cost"] == len(info["edits"])
            assert i not in envs
            envs[i] = child
            pending_edges[i] = (parent, action, bool(info["invalid_action"]))
            if not info["invalid_action"] and info["best_objective"] > best:
                best = info["best_objective"]
                breakthroughs.append(dict(call=event["call"], node=i, objective=best))
        elif kind == "tree":
            awaiting_end = in_expansion
            for delta in event["nodes"]:
                i = delta["id"]
                if geometry_proposals is not None:
                    if i not in nodes or "proposal" in delta:
                        assert i in geometry_proposals and "proposal" in delta
                        assert digest(delta["proposal"]) == geometry_proposals[i], (i, "geometry proposal mismatch")
                    if i in nodes and "parent" in delta:
                        assert delta["parent"] == nodes[i]["parent"], (i, "geometry parent mismatch")
                if i in pending_edges:
                    assert pending_edges.pop(i) == (delta["parent"], delta["proposal"]["action"], delta["invalid"])
                elif i not in envs:
                    child = envs[delta["parent"]].clone()
                    action = delta["proposal"]["action"]
                    info = child.step(action if action is not None else -1)[-1]
                    assert bool(info["invalid_action"]) == delta["invalid"]
                    envs[i] = child
                nodes.setdefault(i, {}).update(delta)
                if start['config'].get('repair_planning') and 'planning' in delta:
                    from .repair_planning import observe
                    if i not in planning:
                        previous = histories[nodes[i]['parent']] if i else {}
                        planning[i], histories[i], _ = observe(envs[i], previous)
                    assert delta['planning'] == planning[i], (i, 'planning state')
                if "state" in delta:
                    assert normalized(envs[i].state) == delta["state"], (i, "state")
                    assert normalized(envs[i].key()) == delta["environment_key"], (i, "key")
                    assert normalized(envs[i].info()) == delta["info"], (i, "info")
                    local_histories[i] = [[0, nodes[i]["own"]]]
                canonical = nodes[i]["canonical"]
                if canonical is not None:
                    assert envs[i].key() == envs[canonical].key(), (i, "transposition")
        elif kind == "expansion_end" and start.get("search_semantics") == SEARCH_SEMANTICS:
            if menu is not None or geometry is not None:
                assert arrivals == admitted and len(arrivals) == len(event["new_nodes"])
            in_expansion = awaiting_end = False
            assert event["call"] == selection["call"] < selection["focus_call_limit"]
            current = selection["node"]
            value = max((nodes[i]["own"] for i in event["new_nodes"]), default=nodes[current]["own"])
            while current is not None:
                counts[current] += 1
                if value > local_histories[current][-1][1]:
                    local_histories[current].append([counts[current], value])
                current = nodes[current]["parent"]
        elif kind == "search_end":
            end = event
            winner = envs[event["best"]]
            assert normalized(winner.best_solution()) == event["summary"]["solution"]
            if "aggregate_edit_budget" in event["summary"]:
                assert menu_count == calls
                assert winner.info()["best_objective"] == event["summary"]["best_objective"] == best
                for key, value in winner.report(envs[0], edit_count, scored_menus, start["config"]).items():
                    if key.endswith("sha256") and key not in event["summary"]:
                        continue
                    assert event["summary"][key] == value, (key, "edit accounting")
        elif kind == "error":
            error = event
    if index is not None:
        assert (end is not None) == index["trace"]["complete"] and breakthroughs == index["trace"]["breakthroughs"]
    if end is not None:
        assert len(envs) == len(nodes) == end["summary"]["nodes"]
        assert calls == end["summary"]["calls"] and raw_count == end["summary"]["raw_proposals"]
        if header.get("decoder") == "geometry-menu-v1":
            assert scored_menus == calls and end["summary"]["best_objective"] == best
    for i, node in nodes.items():
        continuation = (nodes[node["canonical"]]["continuation"] if node["canonical"] is not None else
                        max([node["own"], *[nodes[c]["continuation"] for c in node["children"]]]))
        assert node["continuation"] == continuation, (i, "backup")
    if start and start.get("search_semantics") == SEARCH_SEMANTICS and not awaiting_end:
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
                replayed_nodes=len(envs), verified_prompts=prompts, verified_generations=generations,
                raw_action_kinds=dict(kinds), sign_expansion_coverage=dict(sign_coverage), breakthroughs=breakthroughs,
                **({"verified_scored_menus": scored_menus} if header.get("decoder") == "geometry-menu-v1" else {}),
                **({"verified_scored_menus": scored_menus, "primitive_edits": edit_count} if hasattr(envs.get(0), "verify_menu") else {}),
                complete_trace=end is not None, summary=end["summary"] if end else None, error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--environment-factory", required=True)
    args = parser.parse_args()
    module, name = args.environment_factory.split(":")
    print(json.dumps(inspect(args.trace, getattr(importlib.import_module(module), name)), indent=2))


if __name__ == "__main__":
    main()
