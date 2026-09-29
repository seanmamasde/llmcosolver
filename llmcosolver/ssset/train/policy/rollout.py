# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false, reportAttributeAccessIssue=false
"""Unix-socket client for isolated, optionally pooled vLLM workers."""

from __future__ import annotations

import os
import pickle
import socket
import struct
import subprocess
import sys
import time
from collections.abc import Sequence
from typing import Any

from llmcosolver.ssset.config import RolloutConfig, TrainConfig
from llmcosolver.ssset.train.policy.model import GenSample, _prompt_text, _to_gen_sample

__all__ = ["VllmRollout"]


_CONNECT_TIMEOUT_S = float(os.environ.get("VLLM_CONNECT_TIMEOUT_S", "1800"))


def node_pool_ranks(rank: int, world: int, local_world: int) -> tuple[int, ...]:
    """AF_UNIX engines may only be shared by ranks on the same torchrun node."""
    if (
        local_world < 1
        or world < local_world
        or world % local_world
        or not 0 <= rank < world
    ):
        raise ValueError("Invalid homogeneous torchrun rank topology")
    first = (rank // local_world) * local_world
    return tuple(range(first, first + local_world))


class VllmRollout:
    """Launches and drives a separate-process per-rank vLLM engine over a Unix socket."""

    def __init__(
        self,
        train_cfg: TrainConfig,
        rollout_cfg: RolloutConfig,
        tokenizer: Any,
        max_model_len: int,
        kv_cache_gib: float = 2.0,
        gpu_memory_utilization: float = 0.55,
    ) -> None:
        self._tokenizer = tokenizer
        self._rollout_cfg = rollout_cfg
        self._sleep_level = int(os.environ.get("VLLM_SLEEP_LEVEL", "1"))
        enforce_eager = os.environ.get("VLLM_ENFORCE_EAGER", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self._pool = os.environ.get("TG_VLLM_POOL", "0").strip() == "1"
        self._rank = int(os.environ.get("RANK", "0"))
        self._world = int(os.environ.get("WORLD_SIZE", "1"))
        self._pool_ranks = node_pool_ranks(
            self._rank,
            self._world,
            int(os.environ.get("LOCAL_WORLD_SIZE", str(self._world))),
        )
        if self._pool:
            pool_dir = os.environ.get(
                "TG_VLLM_POOL_DIR",
                f"/tmp/tg_vllm_pool_{os.environ.get('MASTER_PORT', '0')}",
            )
            os.makedirs(pool_dir, exist_ok=True)
            self._pool_dir = pool_dir
            self._socket_path = f"{pool_dir}/rank{self._rank}.sock"
        else:
            self._pool_dir = ""
            self._socket_path = f"/tmp/tg_vllm_{os.getpid()}.sock"
        self._log_path = f"/tmp/tg_vllm_worker_{os.getpid()}.log"
        self._peers: dict[int, tuple[socket.socket, Any]] = {}
        self._pool_executor = None
        cmd = [
            sys.executable,
            "-m",
            "llmcosolver.ssset.train.policy.worker",
            "--model",
            str(train_cfg.model_path),
            "--socket-path",
            self._socket_path,
            "--lora-rank",
            str(int(train_cfg.lora_r)),
            "--max-model-len",
            str(int(max_model_len)),
            "--kv-cache-gib",
            str(float(kv_cache_gib)),
            "--gpu-mem-util",
            str(float(gpu_memory_utilization)),
            "--temperature",
            str(float(rollout_cfg.temperature)),
            "--top-p",
            str(float(rollout_cfg.top_p)),
            "--max-new-tokens",
            str(int(rollout_cfg.max_new_tokens)),
            "--max-num-seqs",
            os.environ.get("VLLM_MAX_NUM_SEQS", "256"),
            "--return-logprobs",
            os.environ.get("VLLM_RETURN_LOGPROBS", "1"),
        ]
        if enforce_eager:
            cmd.append("--enforce-eager")
        worker_env = dict(os.environ)
        worker_env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        for _var in (
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "GROUP_RANK",
            "GROUP_WORLD_SIZE",
            "ROLE_RANK",
            "ROLE_WORLD_SIZE",
            "ROLE_NAME",
            "TORCHELASTIC_RUN_ID",
            "TORCHELASTIC_RESTART_COUNT",
            "TORCHELASTIC_MAX_RESTARTS",
            "TORCHELASTIC_USE_AGENT_STORE",
            "TORCHELASTIC_ERROR_FILE",
        ):
            worker_env.pop(_var, None)
        if os.path.exists(self._socket_path):
            os.unlink(self._socket_path)
        self._log_file = open(self._log_path, "w", encoding="utf-8")  # noqa: SIM115
        self._proc = subprocess.Popen(
            cmd, env=worker_env, stdout=self._log_file, stderr=subprocess.STDOUT
        )
        self._conn = self._connect()

    def _connect(self) -> socket.socket:
        deadline = time.monotonic() + _CONNECT_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"vLLM worker exited (code {self._proc.returncode}) during startup; see {self._log_path}"
                )
            try:
                conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                conn.connect(self._socket_path)
                return conn
            except (FileNotFoundError, ConnectionRefusedError, OSError):
                time.sleep(1.0)
        raise TimeoutError(
            f"vLLM worker did not become ready within {_CONNECT_TIMEOUT_S}s; see {self._log_path}"
        )

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request_on(self._conn, payload)

    def _request_on(
        self, conn: socket.socket, payload: dict[str, Any]
    ) -> dict[str, Any]:
        data = pickle.dumps(payload)
        conn.sendall(struct.pack(">I", len(data)) + data)
        header = self._recv_exactly(conn, 4)
        if header is None:
            raise RuntimeError(
                f"vLLM worker closed the connection; see {self._log_path}"
            )
        (length,) = struct.unpack(">I", header)
        body = self._recv_exactly(conn, length)
        if body is None:
            raise RuntimeError(f"vLLM worker closed mid-response; see {self._log_path}")
        resp = pickle.loads(body)
        if not resp.get("ok"):
            raise RuntimeError(f"vLLM worker error: {resp.get('error')}")
        return resp

    def _recv_exactly(self, conn: socket.socket, n: int) -> bytes | None:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _ensure_peers(self) -> None:
        if (
            not self._pool
            or len(self._pool_ranks) <= 1
            or len(self._peers) == len(self._pool_ranks) - 1
        ):
            return
        deadline = time.monotonic() + 300.0
        for peer in self._pool_ranks:
            if peer == self._rank or peer in self._peers:
                continue
            path = f"{self._pool_dir}/rank{peer}.sock"
            while True:
                try:
                    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    conn.connect(path)
                    self._peers[peer] = (conn, None)
                    break
                except (FileNotFoundError, ConnectionRefusedError, OSError):
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"peer engine socket {path} never became ready"
                        )
                    time.sleep(1.0)
        if self._pool_executor is None:
            from concurrent.futures import ThreadPoolExecutor

            self._pool_executor = ThreadPoolExecutor(max_workers=len(self._pool_ranks))

    def sleep(self) -> None:
        """Sleep the worker (offload weights to CPU, drop KV) to free the GPU for the update."""
        if self._sleep_level <= 0:
            return
        self._request({"cmd": "SLEEP", "level": self._sleep_level})

    def wake(self) -> None:
        """Restore the worker engine before the next rollout (no-op when sleep disabled)."""
        if self._sleep_level <= 0:
            return
        self._request({"cmd": "WAKE"})

    def reload_lora(self, adapter_dir: Any) -> None:
        """Point the worker at the freshly-exported policy LoRA (base stays resident)."""
        self._request({"cmd": "RELOAD_LORA", "dir": str(adapter_dir)})

    def generate_actions(
        self, messages: list[dict[str, str]], k: int
    ) -> Sequence[GenSample]:
        """Sample ``k`` one-move completions for one chat via the worker; parse client-side."""
        prompt = _prompt_text(self._tokenizer, messages, self._rollout_cfg)
        resp = self._request({"cmd": "GEN", "prompt": prompt, "k": int(k)})
        return [
            _to_gen_sample(str(text), float(logp_old))
            for text, logp_old in resp["samples"]
        ]

    def generate_actions_batch(
        self, message_lists: list[list[dict[str, str]]], k: int
    ) -> list[list[GenSample]]:
        """Sample ``k`` completions for MANY chats in ONE engine call (cross-tree batching)."""
        if not message_lists:
            return []
        prompts = [
            _prompt_text(self._tokenizer, messages, self._rollout_cfg)
            for messages in message_lists
        ]
        if self._pool and len(self._pool_ranks) > 1 and len(prompts) > 1:
            self._ensure_peers()
            conns = {
                r: self._conn if r == self._rank else self._peers[r][0]
                for r in self._pool_ranks
            }
            pool_size = len(self._pool_ranks)
            share = (len(prompts) + pool_size - 1) // pool_size
            chunks: list[tuple[int, list[str]]] = []
            for j in range(pool_size):
                lo, hi = j * share, min((j + 1) * share, len(prompts))
                if lo < hi:
                    engine = self._pool_ranks[
                        (self._pool_ranks.index(self._rank) + j) % pool_size
                    ]
                    chunks.append((engine, prompts[lo:hi]))
            futures = [
                self._pool_executor.submit(
                    self._request_on,
                    conns[engine],
                    {"cmd": "GEN", "prompts": chunk, "k": int(k)},
                )
                for engine, chunk in chunks
            ]
            batch_samples: list[list[tuple[str, float]]] = []
            for future in futures:
                batch_samples.extend(future.result()["batch_samples"])
        else:
            batch_samples = self._request(
                {"cmd": "GEN", "prompts": prompts, "k": int(k)}
            )["batch_samples"]
        return [
            [_to_gen_sample(str(text), float(logp_old)) for text, logp_old in samples]
            for samples in batch_samples
        ]

    def close(self) -> None:
        """Shut the worker down and reap the subprocess."""
        try:
            for peer_conn, _lock in getattr(self, "_peers", {}).values():
                try:
                    peer_conn.close()
                except Exception as exc:  # noqa: BLE001
                    print(f"[vllm] peer close failed: {exc}", flush=True)
            if getattr(self, "_conn", None) is not None:
                try:
                    self._request({"cmd": "SHUTDOWN"})
                except Exception as exc:  # noqa: BLE001
                    print(f"[vllm] graceful shutdown failed: {exc}", flush=True)
                self._conn.close()
        finally:
            proc = getattr(self, "_proc", None)
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
            log_file = getattr(self, "_log_file", None)
            if log_file is not None:
                log_file.close()
            try:
                if os.path.exists(self._socket_path):
                    os.unlink(self._socket_path)
            except OSError:
                pass
