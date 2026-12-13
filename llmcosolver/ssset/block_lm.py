"""Gemma supervised proposal probabilities for block placement and primitive repairs."""

import json
import os
import random
import time
from pathlib import Path

import torch

from .block_search import LETTERS, Budget, prompt, solve
from .domain.chat import render_chat
from .width_lm import MenuPolicy, _backward_menu, atomic, read_rows, sha, switch


class BlockPolicy(MenuPolicy):
    def encode(self, root, state, moves, left):
        return self.encode_text(prompt(root, state, moves, left))

    def encode_text(self, text):
        chat = render_chat(
            self.tok, [{"role": "user", "content": text}], add_generation_prompt=True
        )
        ids = self.tok.encode(chat)
        if self.tok.encode(chat + LETTERS[0]) != ids + [int(self.letters[0])]:
            raise ValueError("letter prompt encoding mismatch")
        return ids


def command(model, tok, q):
    op = q["operation"]
    adapter = q.get("resume") or q["adapter"]
    expected = q["adapter_sha256"]
    if q.get("resume"):
        expected = json.loads((Path(adapter) / "checkpoint.json").read_text())[
            "adapter_sha256"
        ]
    if sha(Path(adapter) / "adapter_model.safetensors") != expected:
        raise ValueError("recorded adapter hash differs from the weights")
    switch(model, adapter)
    policy = BlockPolicy(model, tok)
    if op == "train":
        return train(policy, q)
    if op != "eval":
        raise ValueError("unknown block operation")
    model.eval()
    out = Path(q["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = read_rows(q["cases"])[q.get("offset", 0) :: q.get("stride", 1)]
    b = Budget(**q["budget"])
    hits = total = credits = 0
    start = time.time()
    tmp = out.with_suffix(".partial")
    if out.exists():
        raise FileExistsError(out)
    with tmp.open("x") as f:
        for i in range(0, len(rows), q.get("chunk", 2)):
            for r in solve(
                rows[i : i + q.get("chunk", 2)],
                b,
                policy.scores,
                primitive_only=q.get("primitive_only", False),
            ):
                r.update(arm=q["arm"], adapter_sha256=expected)
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
                f.flush()
                hits += r["gain"] > 0
                total += r["gain"]
                credits += r["primitive_credits"]
    os.rename(tmp, out)
    return {
        "cases": len(rows),
        "gain": total,
        "hits": hits,
        "credits": credits,
        "seconds": time.time() - start,
        "sha256": sha(out),
        "out": str(out),
    }


def train(policy, q):
    model = policy.model
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in params)
    opt = torch.optim.AdamW(params, lr=q["lr"])
    rng = random.Random(q["seed"])
    torch.manual_seed(q["seed"])
    start = 0
    out = Path(q["out"])
    out.mkdir(parents=True, exist_ok=True)
    ad = Path(q["admission"])
    audit = json.loads(ad.read_text())
    data = Path(q["data"])
    if audit["training_sha256"] != sha(data) or audit["intersections"] != 0:
        raise ValueError("training bank or split admission does not match the receipt")
    cases = read_rows(data)
    examples = []
    for case in cases:
        for turn in case["turns"]:
            examples.append(
                (policy.encode_text(turn["prompt"]), turn["count"], turn["label"])
            )
    cfg = {
        "objective": "block-menu-v1: supervised next-letter conditional likelihood of exact block/primitive trajectory",
        "data_sha256": sha(data),
        "admission_sha256": sha(ad),
        "base": q["base"],
        "parent_sha256": q["adapter_sha256"],
        "batch": q["batch"],
        "seed": q["seed"],
        "lr": q["lr"],
    }
    if q.get("resume"):
        p = Path(q["resume"])
        info = json.loads((p / "checkpoint.json").read_text())
        assert (
            info["contract"] == cfg
            and sha(p / "optimizer.pt") == info["optimizer_sha256"]
            and sha(p / "adapter_model.safetensors") == info["adapter_sha256"]
        )
        ss = torch.load(p / "optimizer.pt", weights_only=False, map_location="cpu")
        opt.load_state_dict(ss["adam"])
        rng.setstate(ss["sampler"])
        torch.set_rng_state(ss["torch_rng"])
        torch.cuda.set_rng_state(ss["cuda_rng"])
        start = ss["step"]
    try:
        for step in range(start + 1, q["until"] + 1):
            batch = [examples[rng.randrange(len(examples))] for _ in range(q["batch"])]
            ids, counts, labels = zip(*batch, strict=True)
            labels = torch.tensor(labels, device=model.device)
            opt.zero_grad(set_to_none=True)
            logits, loss, norm, retry = _backward_menu(
                policy, ids, counts, labels, params, opt
            )
            opt.step()
            row = {
                "step": step,
                "loss": float(loss),
                "accuracy": float((logits.argmax(-1) == labels).float().mean()),
                "norm": float(norm),
                "retried": retry,
                "pid": os.getpid(),
                "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "timestamp": time.time(),
            }
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            if step in q["save"] or step == q["until"]:
                dest = out / f"step-{step:06}"
                tmp = dest.with_suffix(".partial")
                tmp.mkdir()
                model.save_pretrained(tmp, safe_serialization=True)
                torch.save(
                    {
                        "step": step,
                        "adam": opt.state_dict(),
                        "sampler": rng.getstate(),
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(),
                    },
                    tmp / "optimizer.pt",
                )
                info = {
                    "step": step,
                    "contract": cfg,
                    "adapter_sha256": sha(tmp / "adapter_model.safetensors"),
                    "optimizer_sha256": sha(tmp / "optimizer.pt"),
                    "trainable": sum(p.numel() for p in params),
                    "adam_parameters": len(opt.state),
                    "examples": len(examples),
                    "resume": q.get("resume"),
                    "metrics": row,
                }
                atomic(tmp / "checkpoint.json", info)
                os.rename(tmp, dest)
                atomic(
                    out / "progress.json",
                    {"step": step, "path": str(dest), "contract": cfg},
                )
    finally:
        model.zero_grad(set_to_none=True)
        model.gradient_checkpointing_disable()
        model.eval()
    return {"checkpoint": str(dest), "step": step}
