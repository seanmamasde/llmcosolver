"""Batched frozen-policy search with request seeds, full trees and generation traces."""

import gzip
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

from llmcosolver.ssset.domain.chat import render_chat
from llmcosolver.ssset.domain.env import TreeEnvState
from llmcosolver.ssset.domain.prompt import full_remove_menu
from llmcosolver.ssset.domain.solver import Solver

from ..config import RewardConfig
from ..data.sft import _visible_ids
from ..train.logging import tree_full_dump
from ..train.tree.search import collect_tree_nodes
from ..train.tree.session import TreeSearchSession
from .tree.runtime import parse_move_sample


def request_seed(root, repeat, request):
    payload = [
        root["cohort"],
        root["index"],
        repeat,
        request.node.state.solver.current,
        request.node.state.steps_remaining,
        request.node.expansion_attempts,
    ]
    return int.from_bytes(
        hashlib.sha256(json.dumps(payload).encode()).digest()[:4], "little"
    ) % (2**31 - 1)


@full_remove_menu()
def run_batch(
    engine,
    tokenizer,
    lora,
    tasks,
    config,
    *,
    deadline_epoch=None,
    capture=False,
    trace=None,
    snapshot_dir=None,
    snapshot_interval=120,
    startup_snapshot=False,
    max_model_len=None,
    require_all_remove_candidates=False,
    on_target=None,
    stop_requested=None,
):
    from vllm import SamplingParams

    if not engine.reset_prefix_cache():
        raise RuntimeError("Could not reset prefix cache between benchmark batches")
    started = time.monotonic()
    sessions = [
        TreeSearchSession(
            TreeEnvState(
                Solver(row["n"], row["state"]),
                row["n"],
                row["optimal"],
                seed_size=len(row["state"]),
                steps_remaining=row["steps_remaining"],
            ),
            config,
            RewardConfig(),
        )
        for row, seed in tasks
    ]
    generated_tokens = wave = 0
    last_snapshot = time.monotonic()
    creation_ids = [{} for _ in sessions]
    registered = [0 for _ in sessions]
    observed = [0 for _ in sessions]
    interrupted = set()

    def report_targets():
        if on_target is None:
            return
        for i, session in enumerate(sessions):
            nodes = session.runtime.all_nodes
            for node in nodes[observed[i]:]:
                if not (node.invalid or node.noop):
                    values = node.state.solver.current
                    if len(values) >= tasks[i][0]["optimal"]:
                        on_target(i, values)
            observed[i] = len(nodes)

    def interrupt(reason):
        for i, session in enumerate(sessions):
            if not session.finished:
                interrupted.add(i)
                session.runtime.stop_reason = reason
                session._finish()

    def register_nodes(i):
        nodes = sessions[i].runtime.all_nodes
        for index in range(registered[i], len(nodes)):
            assert id(nodes[index]) not in creation_ids[i]
            creation_ids[i][id(nodes[index])] = index
        registered[i] = len(nodes)

    def record(payload):
        if trace is not None:
            trace.write(json.dumps(payload, allow_nan=False) + "\n")
            trace.flush()

    def dump_session(i):
        session = sessions[i]
        register_nodes(i)
        nodes = collect_tree_nodes(session.root)
        assert len(nodes) == len(session.runtime.all_nodes)
        ids = {id(node): index for index, node in enumerate(nodes)}
        tree = tree_full_dump(session.root)
        tree["creation_to_dump_id"] = [
            ids[id(node)] for node in session.runtime.all_nodes
        ]
        tree["runtime_node_count"] = len(session.runtime.all_nodes)
        return tree

    def snapshot():
        if snapshot_dir is None:
            return
        directory = Path(snapshot_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "live.jsonl.gz"
        temporary = path.with_suffix(".tmp")
        with gzip.open(temporary, "wt") as handle:
            for i, session in enumerate(sessions):
                handle.write(
                    json.dumps(
                        {
                            "tree_slot": i,
                            "task": tasks[i],
                            "wave": wave,
                            "time": time.time(),
                            "finished": session.finished,
                            "expansion_count": session.expansion_count,
                            "full_tree": dump_session(i),
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
        temporary.replace(path)

    if trace is not None:
        record(
            {
                "event": "batch_start",
                "time": time.time(),
                "tasks": tasks,
                "tree_config": asdict(config),
                "lora_id": getattr(lora, "lora_int_id", None),
                "all_remove_candidates_required": require_all_remove_candidates,
            }
        )
    snapshot()
    while True:
        report_targets()
        if stop_requested is not None and stop_requested():
            interrupt("shared_stop")
            break
        if deadline_epoch is not None and time.time() >= deadline_epoch:
            interrupt("walltime_budget")
            break
        pending = [
            (i, request)
            for i, session in enumerate(sessions)
            if (request := session.next_request()) is not None
        ]
        report_targets()
        if stop_requested is not None and stop_requested():
            interrupt("shared_stop")
            break
        if not pending:
            break
        prompts = [
            render_chat(tokenizer, request.messages, add_generation_prompt=True)
            for i, request in pending
        ]
        if require_all_remove_candidates:
            for _, request in pending:
                actual = _visible_ids(
                    request.messages[1]["content"], "REMOVE_CANDIDATES", "DONE allowed:"
                )
                expected = set(range(len(request.node.state.solver.remove_options())))
                if actual != expected:
                    raise RuntimeError(
                        "REMOVE prompt omitted or remapped a legal menu candidate"
                    )
        prompt_counts = None
        if max_model_len is not None:
            prompt_counts = [
                len(tokenizer.encode(prompt, add_special_tokens=True))
                for prompt in prompts
            ]
            if any(count + 24 > max_model_len for count in prompt_counts):
                raise ValueError(
                    f"Prompt plus output exceeds context window: {prompt_counts}"
                )
        params = [
            SamplingParams(
                n=request.request_k,
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                max_tokens=24,
                seed=request_seed(tasks[i][0], tasks[i][1], request),
            )
            for i, request in pending
        ]
        if trace is not None:
            requests = []
            for position, (i, request) in enumerate(pending):
                register_nodes(i)
                requests.append(
                    {
                        "tree_slot": i,
                        "creation_node_id": creation_ids[i][id(request.node)],
                        "state": request.node.state.solver.current,
                        "steps_remaining": request.node.state.steps_remaining,
                        "expansion_attempts_before": request.node.expansion_attempts,
                        "messages": request.messages,
                        "prompt": prompts[position],
                        "prompt_tokens_precheck": prompt_counts[position]
                        if prompt_counts
                        else None,
                        "sampling": {
                            "n": request.request_k,
                            "temperature": 1.0,
                            "top_p": 1.0,
                            "top_k": -1,
                            "max_tokens": 24,
                            "seed": request_seed(tasks[i][0], tasks[i][1], request),
                        },
                    }
                )
            record(
                {
                    "event": "request",
                    "wave": wave,
                    "time": time.time(),
                    "requests": requests,
                }
            )
        generation_start = time.perf_counter()
        outputs = engine.generate(prompts, params, lora_request=lora, use_tqdm=False)
        if trace is not None:
            record(
                {
                    "event": "response",
                    "wave": wave,
                    "time": time.time(),
                    "generation_seconds": time.perf_counter() - generation_start,
                    "outputs": [
                        {
                            "tree_slot": i,
                            "prompt_token_ids": [
                                int(v) for v in output.prompt_token_ids
                            ]
                            if getattr(output, "prompt_token_ids", None) is not None
                            else None,
                            "samples": [
                                {
                                    "text": sample.text,
                                    "token_ids": [int(v) for v in sample.token_ids],
                                    "finish_reason": getattr(
                                        sample, "finish_reason", None
                                    ),
                                    "stop_reason": getattr(sample, "stop_reason", None),
                                }
                                for sample in output.outputs
                            ],
                        }
                        for (i, _), output in zip(pending, outputs, strict=True)
                    ],
                }
            )
        for (i, request), output in zip(pending, outputs, strict=True):
            if len(output.outputs) != request.request_k:
                raise RuntimeError("Wrong generation cardinality")
            generated_tokens += sum(
                len(completion.token_ids) for completion in output.outputs
            )
            sessions[i].consume(
                request,
                [parse_move_sample(completion.text) for completion in output.outputs],
            )
        wave += 1
        if (
            snapshot_dir is not None
            and ((startup_snapshot and wave in (4, 32)) or time.monotonic() - last_snapshot >= snapshot_interval)
        ):
            snapshot()
            last_snapshot = time.monotonic()
    elapsed = time.monotonic() - started
    rows = []
    for i, ((task, seed), session) in enumerate(zip(tasks, sessions, strict=True)):
        metric = session.root.last_metrics
        best = int(metric["best_seen_size"])
        rows.append(
            {
                "cohort": task["cohort"],
                "root_index": task["index"],
                "n": task["n"],
                "seed": seed,
                "best_size": best,
                "gap": (task["optimal"] - best) / task["optimal"],
                "target_reached": best >= task["optimal"],
                "initial_action_horizon": session.root.state.steps_remaining,
                "tree": metric,
            }
        )
        if on_target is not None or stop_requested is not None:
            rows[-1]["interrupted"] = i in interrupted
        if capture:
            rows[-1]["best_sets"] = [
                list(values)
                for values in sorted(
                    {
                        tuple(node.state.solver.current)
                        for node in collect_tree_nodes(session.root)
                        if not (node.invalid or node.noop)
                        and len(node.state.solver.current) == best
                    }
                )
            ]
            rows[-1]["full_tree"] = (
                dump_session(i) if trace is not None else tree_full_dump(session.root)
            )
            assert len(rows[-1]["full_tree"]["nodes"]) == metric["total_nodes"]
    snapshot()
    if trace is not None:
        record(
            {
                "event": "batch_end",
                "time": time.time(),
                "waves": wave,
                "generated_tokens": generated_tokens,
                "stop_reasons": [s.runtime.stop_reason for s in sessions],
                "node_counts": [len(s.runtime.all_nodes) for s in sessions],
            }
        )
    return {"seconds": elapsed, "generated_tokens": generated_tokens, "roots": rows}
