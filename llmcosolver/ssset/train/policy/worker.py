# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false, reportAttributeAccessIssue=false
"""Isolated vLLM worker with synchronized generation, reload, and sleep."""

from __future__ import annotations

import argparse
import os
import pickle
import socket
import struct
import sys
import traceback
from typing import Any


def _send(conn: socket.socket, obj: object) -> None:
    data = pickle.dumps(obj)
    conn.sendall(struct.pack(">I", len(data)) + data)


def _recv_exactly(conn: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _recv(conn: socket.socket) -> Any:
    header = _recv_exactly(conn, 4)
    if header is None:
        return None
    (length,) = struct.unpack(">I", header)
    body = _recv_exactly(conn, length)
    if body is None:
        return None
    return pickle.loads(body)


def _sum_sampled_logprobs(completion: Any) -> float:
    token_ids = getattr(completion, "token_ids", None)
    logprobs = getattr(completion, "logprobs", None)
    if not token_ids or not logprobs:
        return 0.0
    total = 0.0
    for token_id, step in zip(token_ids, logprobs):
        if not step:
            continue
        entry = step.get(int(token_id))
        if entry is not None:
            total += float(entry.logprob)
    return total


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="per-rank vLLM rollout worker")
    p.add_argument("--model", required=True)
    p.add_argument("--socket-path", required=True)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--kv-cache-gib", type=float, default=2.0)
    p.add_argument("--gpu-mem-util", type=float, default=0.55)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--return-logprobs", type=int, default=1)
    p.add_argument("--enforce-eager", action="store_true")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "True")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    print(
        f"[vllm-worker] loading {args.model} on CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        flush=True,
    )
    llm_kwargs: dict[str, Any] = {}
    if float(args.kv_cache_gib) > 0.0:
        llm_kwargs["kv_cache_memory_bytes"] = int(args.kv_cache_gib * 1024**3)
    try:
        llm = LLM(
            model=args.model,
            tensor_parallel_size=1,
            dtype="bfloat16",
            trust_remote_code=True,
            enable_lora=True,
            max_lora_rank=int(args.lora_rank),
            max_loras=1,
            enable_sleep_mode=True,
            enable_prefix_caching=True,
            enforce_eager=bool(args.enforce_eager),
            max_model_len=int(args.max_model_len),
            max_num_seqs=int(args.max_num_seqs),
            gpu_memory_utilization=float(args.gpu_mem_util),
            limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0},
            **llm_kwargs,
        )
    except (TypeError, ValueError) as exc:
        print(f"[vllm-worker] retrying without multimodal limits: {exc}", flush=True)
        llm = LLM(
            model=args.model,
            tensor_parallel_size=1,
            dtype="bfloat16",
            trust_remote_code=True,
            enable_lora=True,
            max_lora_rank=int(args.lora_rank),
            max_loras=1,
            enable_sleep_mode=True,
            enable_prefix_caching=True,
            enforce_eager=bool(args.enforce_eager),
            max_model_len=int(args.max_model_len),
            max_num_seqs=int(args.max_num_seqs),
            gpu_memory_utilization=float(args.gpu_mem_util),
            **llm_kwargs,
        )
    lora_req: Any = None
    lora_int_id = 0
    import threading

    if os.path.exists(args.socket_path):
        os.unlink(args.socket_path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(args.socket_path)
    server.listen(16)
    print(f"[vllm-worker] READY, listening on {args.socket_path}", flush=True)
    engine_lock = threading.Lock()
    queue_cond = threading.Condition()
    gen_queue: list[dict[str, Any]] = []
    stop = threading.Event()

    def run_batcher() -> None:
        while not stop.is_set():
            with queue_cond:
                while not gen_queue and not stop.is_set():
                    queue_cond.wait(timeout=0.5)
                jobs = list(gen_queue)
                gen_queue.clear()
            by_k: dict[int, list[dict[str, Any]]] = {}
            for job in jobs:
                by_k.setdefault(int(job["k"]), []).append(job)
            for k, group in by_k.items():
                merged: list[str] = []
                for job in group:
                    merged.extend(job["prompts"])
                try:
                    sampling = SamplingParams(
                        n=k,
                        temperature=float(args.temperature),
                        top_p=float(args.top_p),
                        top_k=-1,
                        max_tokens=int(args.max_new_tokens),
                        logprobs=1 if int(args.return_logprobs) else None,
                    )
                    with engine_lock:
                        outputs = llm.generate(
                            merged, sampling, lora_request=lora_req, use_tqdm=False
                        )
                    cursor = 0
                    for job in group:
                        span = outputs[cursor : cursor + len(job["prompts"])]
                        cursor += len(job["prompts"])
                        job["result"] = [
                            [(c.text, _sum_sampled_logprobs(c)) for c in output.outputs]
                            for output in span
                        ]
                        job["event"].set()
                except Exception as exc:  # noqa: BLE001
                    err = f"{exc}\n{traceback.format_exc()}"
                    for job in group:
                        job["error"] = err
                        job["event"].set()

    def handle_client(conn: socket.socket) -> None:
        nonlocal lora_req, lora_int_id
        try:
            while not stop.is_set():
                req = _recv(conn)
                if req is None:
                    break
                cmd = req.get("cmd")
                try:
                    if cmd == "GEN":
                        prompts = req.get("prompts")
                        single = prompts is None
                        if single:
                            prompts = [req["prompt"]]
                        job: dict[str, Any] = {
                            "prompts": prompts,
                            "k": int(req["k"]),
                            "event": threading.Event(),
                        }
                        with queue_cond:
                            gen_queue.append(job)
                            queue_cond.notify()
                        job["event"].wait()
                        if "error" in job:
                            _send(conn, {"ok": False, "error": job["error"]})
                        elif single:
                            _send(conn, {"ok": True, "samples": job["result"][0]})
                        else:
                            _send(conn, {"ok": True, "batch_samples": job["result"]})
                    elif cmd == "PING":
                        _send(conn, {"ok": True})
                    elif cmd == "SLEEP":
                        with engine_lock:
                            llm.sleep(level=int(req.get("level", 1)))
                        _send(conn, {"ok": True})
                    elif cmd == "WAKE":
                        with engine_lock:
                            llm.wake_up()
                        _send(conn, {"ok": True})
                    elif cmd == "RELOAD_LORA":
                        with engine_lock:
                            lora_int_id += 1
                            lora_req = LoRARequest(
                                "policy", lora_int_id, str(req["dir"])
                            )
                        _send(conn, {"ok": True})
                    elif cmd == "SHUTDOWN":
                        _send(conn, {"ok": True})
                        stop.set()
                        with queue_cond:
                            queue_cond.notify_all()
                        break
                    else:
                        _send(conn, {"ok": False, "error": f"unknown cmd {cmd!r}"})
                except Exception as exc:  # noqa: BLE001
                    _send(
                        conn, {"ok": False, "error": f"{exc}\n{traceback.format_exc()}"}
                    )
        finally:
            conn.close()

    threading.Thread(target=run_batcher, daemon=True).start()
    try:
        server.settimeout(1.0)
        while not stop.is_set():
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            print("[vllm-worker] client connected", flush=True)
            threading.Thread(target=handle_client, args=(conn,), daemon=True).start()
    finally:
        server.close()
        try:
            os.unlink(args.socket_path)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
