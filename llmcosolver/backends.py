"""Optional local LLM adapters. Heavy libraries are imported only when used."""

from collections.abc import Mapping
from math import isfinite

from .api import Proposal

BASE_CHAT_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{{ message['role'] | capitalize }}:\n{{ message['content'] }}"
    "{% if message['role'] == 'assistant' %}{{ eos_token }}{% endif %}\n\n"
    "{% endfor %}{% if add_generation_prompt %}Assistant:\n{% endif %}"
)


def ensure_chat_template(tokenizer):
    if hasattr(tokenizer, "chat_template") and not tokenizer.chat_template:
        tokenizer.chat_template = BASE_CHAT_TEMPLATE
    return tokenizer


def stop_ids(model, tokenizer):
    """Model termination tokens can include end-of-turn IDs beyond tokenizer EOS."""
    configured = getattr(
        getattr(model, "generation_config", None), "eos_token_id", None
    )
    if configured is None:
        configured = tokenizer.eos_token_id
    values = configured if isinstance(configured, (list, tuple)) else [configured]
    return {int(x) for x in values if x is not None}


class ContextBudgetExceeded(ValueError):
    """The exact environment state cannot fit without truncating its representation."""


def prompt_ids(tokenizer, env, context=8192, new_tokens=24, candidate_limit=64, *, trace=None):
    limit = candidate_limit
    while True:
        messages = env.messages(candidate_limit=limit)
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if isinstance(ids, Mapping):
            ids = ids["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        if trace is not None:
            trace("prompt", messages=messages, prompt_ids=ids, candidate_limit=limit,
                  context=context, new_tokens=new_tokens, fits_context=len(ids)+new_tokens <= context)
        if len(ids) + new_tokens <= context:
            return tuple(map(int, ids))
        if limit == 0:
            raise ContextBudgetExceeded(
                "State itself exceeds context; supply a compact environment renderer or a larger context"
            )
        limit //= 2


class TransformersPolicy:
    """Full-support temperature1 sampling with exact generated-token logprobs."""

    external = False

    def __init__(
        self, model, tokenizer, *, context=8192, new_tokens=24, candidate_limit=64
    ):
        self.model, self.tokenizer = model, tokenizer
        self.context, self.new_tokens, self.candidate_limit = (
            context,
            new_tokens,
            candidate_limit,
        )

    def propose(self, env, count, seed):
        import torch
        from transformers import GenerationConfig

        trace = getattr(self, "trace", None)
        ids = prompt_ids(
            self.tokenizer, env, self.context, self.new_tokens, self.candidate_limit, trace=trace
        )
        model = self.model
        device = next(model.parameters()).device
        eos_set = stop_ids(model, self.tokenizer)
        eos = sorted(eos_set) or None
        pad = self.tokenizer.pad_token_id
        config = GenerationConfig(
            max_new_tokens=self.new_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            num_return_sequences=count,
            eos_token_id=eos,
            pad_token_id=pad if pad is not None else min(eos_set) if eos_set else None,
            stop_strings=getattr(
                getattr(model, "generation_config", None), "stop_strings", None
            ),
            return_dict_in_generate=True,
            output_scores=True,
        )
        cuda_devices = [device.index] if device.type == "cuda" else []
        model.eval()
        with torch.no_grad(), torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed(seed)
            inputs = torch.tensor([ids], device=device)
            extra = {"tokenizer": self.tokenizer} if config.stop_strings else {}
            output = model.generate(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                generation_config=config,
                **extra,
            )
            scores = model.compute_transition_scores(
                output.sequences, output.scores, normalize_logits=True
            )
        proposals = []
        outputs = [] if trace is not None else None
        for sequence, logps in zip(output.sequences, scores, strict=True):
            tokens = sequence[len(ids) :].tolist()
            logps = logps.tolist()
            if outputs is not None:
                outputs.append(dict(tokens=tokens, logprobs=[p if isfinite(p) else str(p) for p in logps]))
            end = next((i for i, t in enumerate(tokens) if t in eos_set), len(tokens))
            tokens = tokens[:end]
            logps = logps[:end]
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
            proposals.append(
                Proposal(
                    env.parse_action(text),
                    text,
                    "policy",
                    ids,
                    tuple(tokens),
                    tuple(logps),
                )
            )
        if trace is not None:
            trace("generation", seed=seed, count=count, prompt_ids=ids, response=dict(outputs=outputs),
                  stop_ids=sorted(eos_set), adapter_sha256=getattr(self, "adapter_sha256", None),
                  sampling=config.to_dict())
        return proposals


class VllmPolicy:
    """Wrap a caller-owned engine; training requires an explicit weight-sync hook."""

    external = True

    def __init__(
        self,
        engine,
        tokenizer,
        *,
        lora_request=None,
        sync=None,
        context=8192,
        new_tokens=24,
        candidate_limit=64,
        stop_token_ids=None,
        manage_sleep=False,
    ):
        self.engine, self.tokenizer, self.lora_request = engine, tokenizer, lora_request
        self.sync = sync
        self.context, self.new_tokens, self.candidate_limit = (
            context,
            new_tokens,
            candidate_limit,
        )
        self.stop_token_ids = stop_token_ids
        self.manage_sleep = manage_sleep
        if manage_sleep:
            self.engine.sleep(level=1)

    def begin_rollout(self, model):
        if self.sync is None:
            raise ValueError(
                "Training needs an adapter export/synchronization callback"
            )
        self.sync(model)
        if self.manage_sleep:
            import gc, torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.engine.wake_up()

    def end_rollout(self):
        if self.manage_sleep:
            import torch

            self.engine.sleep(level=1)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def propose(self, env, count, seed):
        from vllm import SamplingParams

        ids = prompt_ids(
            self.tokenizer, env, self.context, self.new_tokens, self.candidate_limit
        )
        params = SamplingParams(
            n=count,
            max_tokens=self.new_tokens,
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            logprobs=0,
            seed=seed,
            stop_token_ids=self.stop_token_ids,
        )
        result = self.engine.generate(
            [{"prompt_token_ids": list(ids)}],
            params,
            lora_request=self.lora_request,
            use_tqdm=False,
        )[0]
        assert tuple(result.prompt_token_ids) == ids
        proposals = []
        eos = self.tokenizer.eos_token_id
        eos_set = set(eos if isinstance(eos, list) else [eos])
        eos_set.update(self.stop_token_ids or ())
        for output in result.outputs:
            tokens = list(output.token_ids)
            end = next((i for i, t in enumerate(tokens) if t in eos_set), len(tokens))
            tokens = tokens[:end]
            logps = tuple(
                float(output.logprobs[i][token].logprob)
                for i, token in enumerate(tokens)
            )
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
            proposals.append(
                Proposal(
                    env.parse_action(text), text, "policy", ids, tuple(tokens), logps
                )
            )
        return proposals
