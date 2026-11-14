"""One isolated vLLM process per learner GPU, with explicit versioned LoRA sync."""

import gc
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time
import traceback

from .api import Proposal
from .backends import prompt_ids


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8*2**20), b""):
            result.update(block)
    return result.hexdigest()


def _worker(connection, cfg, model_path, directory, device, parent, port):
    import ctypes

    ctypes.CDLL(None).prctl(1, signal.SIGTERM)
    if os.getppid() != parent:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    for key in list(os.environ):
        if key.startswith("TORCHELASTIC_") or key in {
            "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
            "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK", "ROLE_WORLD_SIZE", "ROLE_NAME"}:
            os.environ.pop(key, None)
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_PORT=str(port),
                      VLLM_LOGGING_LEVEL="WARNING")
    directory = Path(directory)
    for key, name in (("TRITON_CACHE_DIR", "triton"), ("VLLM_CACHE_ROOT", "vllm"),
                      ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("CUDA_CACHE_PATH", "cuda")):
        path = directory / name
        path.mkdir(exist_ok=True)
        os.environ[key] = str(path)
    with (directory / "engine.log").open("a", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            import torch
            from vllm import LLM, SamplingParams
            from vllm.lora.request import LoRARequest

            options = cfg["vllm"]
            engine = LLM(model=model_path, dtype="bfloat16", tensor_parallel_size=1,
                enable_lora=True, max_lora_rank=32, max_loras=1, max_cpu_loras=1,
                max_model_len=cfg["context"], max_num_seqs=options["max_num_seqs"],
                max_num_batched_tokens=options["max_num_batched_tokens"],
                gpu_memory_utilization=options["gpu_memory_utilization"],
                kv_cache_memory_bytes=int(options["kv_cache_gib"]*2**30), enable_prefix_caching=True,
                enforce_eager=options["enforce_eager"], enable_sleep_mode=True,
                limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0})
            engine.sleep(level=1)
            lora = None
            connection.send({"ready": True, "pid": os.getpid(), "device": device})
            while True:
                command = connection.recv()
                operation = command["op"]
                if operation == "close":
                    connection.send({"closed": True})
                    break
                if operation == "begin":
                    if log.tell() > 8*2**20:
                        log.seek(0)
                        log.truncate()
                    engine.wake_up()
                    if lora is not None:
                        engine.llm_engine.remove_lora(lora.lora_int_id)
                    if file_digest(Path(command["path"]) / "adapter_model.safetensors") != command["sha256"]:
                        raise ValueError("adapter export changed before inference loaded it")
                    lora = LoRARequest(f"online_{command['version']}", command["version"], command["path"])
                    if not engine.reset_prefix_cache():
                        raise RuntimeError("could not reset inference prefix cache between policy versions")
                    engine.llm_engine.add_lora(lora)
                    connection.send({"version": command["version"], "sha256": command["sha256"]})
                elif operation == "sleep":
                    engine.sleep(level=1)
                    gc.collect()
                    torch.cuda.empty_cache()
                    connection.send({"sleeping": True})
                elif operation in {"generate", "generate_batch"}:
                    requests = command["requests"] if operation == "generate_batch" else [command]
                    params = [SamplingParams(n=r["count"], max_tokens=cfg["new_tokens"],
                        temperature=1.0, top_p=1.0, top_k=-1, logprobs=0, seed=r["seed"],
                        stop_token_ids=r["stop_ids"]) for r in requests]
                    results = engine.generate([{"prompt_token_ids": r["ids"]} for r in requests], params,
                                              lora_request=lora, use_tqdm=False)
                    responses = []
                    for request, result in zip(requests, results, strict=True):
                        if list(result.prompt_token_ids) != request["ids"]:
                            raise ValueError("inference changed tokenized prompt")
                        responses.append({"outputs": [dict(tokens=list(o.token_ids),
                            logprobs=[float(o.logprobs[i][t].logprob) for i, t in enumerate(o.token_ids)],
                            finish_reason=o.finish_reason, stop_reason=o.stop_reason)
                            for o in result.outputs], "version": lora.lora_int_id})
                    connection.send({"responses": responses} if operation == "generate_batch" else responses[0])
                else:
                    raise ValueError(f"unknown rollout operation: {operation}")
        except EOFError:
            pass
        except BaseException:
            error = traceback.format_exc()
            print(error, flush=True)
            try:
                connection.send({"error": error})
            except (BrokenPipeError, EOFError):
                pass
            raise
        finally:
            connection.close()


class SubprocessVllmPolicy:
    external = True

    def __init__(self, cfg, model_path, tokenizer, directory, local_rank, stop_ids):
        self.cfg, self.tokenizer, self.directory = cfg, tokenizer, Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.stop_ids = sorted(set(stop_ids) | {int(tokenizer.eos_token_id)})
        self.version, self.awake, self.model = 0, False, None
        device = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[local_rank]
        context = mp.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_worker,
            args=(child, cfg, str(model_path), str(self.directory), device, os.getpid(), cfg["master_port"]+100+local_rank))
        self.process.start()
        child.close()
        self.placement = self._receive(timeout=1800)
        self.stats = {}

    def _receive(self, timeout=300):
        until = time.monotonic()+timeout
        while time.monotonic() < until:
            if self.connection.poll(.5):
                result = self.connection.recv()
                if "error" in result:
                    raise RuntimeError(result["error"])
                return result
            if not self.process.is_alive():
                raise RuntimeError(f"inference process exited {self.process.exitcode}; see {self.directory}/engine.log")
        raise TimeoutError("isolated inference RPC timed out")

    def rpc(self, operation, **kwargs):
        self.connection.send({"op": operation, **kwargs})
        return self._receive()

    def sync(self, model):
        self.version += 1
        path = self.directory / f"adapter_{self.version % 2}"
        model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
        self.adapter_sha256 = file_digest(path / "adapter_model.safetensors")
        self.export_path = path
        return path

    def begin_rollout(self, model):
        import torch

        self.model = model
        path = self.sync(model)
        gc.collect()
        torch.cuda.empty_cache()
        ack = self.rpc("begin", path=str(path), version=self.version, sha256=self.adapter_sha256)
        if ack != {"version": self.version, "sha256": self.adapter_sha256}:
            raise ValueError("inference acknowledged the wrong policy version")
        self.awake = True
        self.stats = dict(raw_actions=0, generated_tokens=0, legal_actions=0, add_actions=0,
                          legal_add=0, remove_actions=0, stop_actions=0, plus_actions=0,
                          minus_actions=0, generation_seconds=0.0)
        self.checks = []

    def propose(self, env, count, seed):
        if not self.awake:
            raise RuntimeError("rollout requested before weight synchronization")
        trace = getattr(self, "trace", None)
        ids = prompt_ids(self.tokenizer, env, self.cfg["context"], self.cfg["new_tokens"],
                         self.cfg.get("candidate_limit", 64), trace=trace)
        tick = time.monotonic()
        response = self.rpc("generate", ids=list(ids), count=count, seed=seed, stop_ids=self.stop_ids)
        self.stats["generation_seconds"] += time.monotonic()-tick
        if response["version"] != self.version:
            raise ValueError("stale inference policy version")
        if trace is not None:
            trace("generation", seed=seed, count=count, prompt_ids=ids,
                  prompt_text=self.tokenizer.decode(ids, skip_special_tokens=False),
                  response=response, response_texts=[self.tokenizer.decode(o["tokens"], skip_special_tokens=False)
                                                    for o in response["outputs"]],
                  stop_ids=self.stop_ids, version=self.version, adapter_sha256=self.adapter_sha256,
                  sampling=dict(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=self.cfg["new_tokens"]),
                  generation_seconds=time.monotonic()-tick)
        return self._decode_response(env, ids, response)

    def propose_batch(self, envs, seeds):
        """One sampled action per independent trajectory, with true behavior logprobs."""
        if not self.awake:
            raise RuntimeError("rollout requested before weight synchronization")
        if len(envs) != len(seeds):
            raise ValueError("one sampling seed is required per environment")
        trace = getattr(self, "trace", None)
        ids = [prompt_ids(self.tokenizer, env, self.cfg["context"], self.cfg["new_tokens"],
                          self.cfg.get("candidate_limit", 64), trace=trace) for env in envs]
        tick = time.monotonic()
        response = self.rpc("generate_batch", requests=[dict(ids=list(tokens), count=1, seed=seed,
                            stop_ids=self.stop_ids) for tokens, seed in zip(ids, seeds, strict=True)])
        self.stats["generation_seconds"] += time.monotonic()-tick
        if trace is not None:
            for index, (tokens, seed, value) in enumerate(zip(ids, seeds, response["responses"], strict=True)):
                trace("generation", batch_index=index, seed=seed, count=1, prompt_ids=tokens,
                      prompt_text=self.tokenizer.decode(tokens, skip_special_tokens=False), response=value,
                      response_texts=[self.tokenizer.decode(o["tokens"], skip_special_tokens=False) for o in value["outputs"]],
                      stop_ids=self.stop_ids, version=self.version, adapter_sha256=self.adapter_sha256,
                      sampling=dict(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=self.cfg["new_tokens"]))
        return [self._decode_response(env, tokens, value)[0]
                for env, tokens, value in zip(envs, ids, response["responses"], strict=True)]

    def _decode_response(self, env, ids, response):
        if response["version"] != self.version:
            raise ValueError("stale inference policy version")
        proposals, legal_cache = [], {}
        for output in response["outputs"]:
            tokens, logps = output["tokens"], output["logprobs"]
            end = next((i for i, t in enumerate(tokens) if t in self.stop_ids), len(tokens))
            text = self.tokenizer.decode(tokens[:end], skip_special_tokens=True)
            action = env.parse_action(text)
            proposal = Proposal(action, text, "policy", ids, tuple(tokens[:end]), tuple(logps[:end]))
            proposals.append(proposal)
            if action not in legal_cache:
                legal_cache[action] = action is not None and env.is_legal(action)
            legal = legal_cache[action]
            kind = env.action_dict(action)["action"] if action is not None else None
            self.stats["raw_actions"] += 1
            self.stats["generated_tokens"] += len(tokens)
            self.stats["legal_actions"] += int(legal)
            self.stats["add_actions"] += int(kind == "ADD")
            self.stats["legal_add"] += int(kind == "ADD" and legal)
            self.stats["remove_actions"] += int(kind == "REMOVE")
            self.stats["stop_actions"] += int(kind == "STOP")
            self.stats["plus_actions"] += int(kind == "PLUS")
            self.stats["minus_actions"] += int(kind == "MINUS")
            # Check typical behavior: the longest malformed outputs are off-distribution
            # tails whose HF/vLLM numeric differences say nothing about weight sync.
            if proposal.token_ids and legal:
                self.checks.append(proposal)
                self.checks.sort(key=lambda x: len(x.token_ids), reverse=True)
                self.checks = self.checks[:self.cfg.get("logprob_check_examples", 4)]
        return proposals

    def end_rollout(self):
        if not self.awake:
            return
        import torch
        from .learning import Example, action_logprobs

        self.rpc("sleep")
        self.awake = False
        gc.collect()
        torch.cuda.empty_cache()
        errors = []
        self.model.eval()
        with torch.no_grad():
            for proposal in self.checks:
                item = Example(proposal.prompt_ids, proposal.token_ids, proposal.old_logprobs)
                actual = action_logprobs(self.model, [item], self.tokenizer.pad_token_id)
                old = torch.tensor(item.old_logprobs, device=actual.device)
                errors.extend((actual-old).abs().tolist())
        self.stats["logprob_mean_abs_error"] = sum(errors)/max(1, len(errors))
        self.stats["logprob_max_abs_error"] = max(errors, default=0.0)
        self.stats["logprob_checked_tokens"] = len(errors)
        if errors and self.stats["logprob_mean_abs_error"] > self.cfg["logprob_mean_tolerance"]:
            raise ValueError(f"HF/vLLM behavior logprob mismatch: {self.stats}")
        self.model = None

    def close(self):
        if self.process.is_alive():
            try:
                self.rpc("close")
            except (BrokenPipeError, EOFError, RuntimeError, TimeoutError):
                pass
            self.process.join(timeout=20)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=20)
        self.connection.close()
