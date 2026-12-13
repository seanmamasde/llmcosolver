"""Gemma next-token policy over exact width-repair menus; inference, SFT and restart."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch

from .domain.chat import render_chat
from .width_data import admit_teacher, orbit
from .width_search import LETTERS, menu, observation, solve


def load(base, adapter, train=False):
    from peft import PeftModel
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    from .train.policy.moe import patch_gemma4_experts

    patch_gemma4_experts()
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        base,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(
        model,
        adapter,
        is_trainable=train,
        autocast_adapter_dtype=True,
        local_files_only=True,
    )
    return model, tok


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    p = Path(path)
    temp = p.with_name(p.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temp, p)


def switch(model, adapter):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    saved = load_file(str(Path(adapter) / "adapter_model.safetensors"))
    if set(saved) != set(get_peft_model_state_dict(model)):
        raise ValueError("adapter tensor names do not match the live model")
    set_peft_model_state_dict(model, saved, adapter_name="default")


class MenuPolicy:
    def __init__(self, model, tok):
        self.model, self.tok = model, tok
        letter_ids = [tok.encode(x, add_special_tokens=False) for x in LETTERS]
        if any(len(x) != 1 for x in letter_ids) or len(
            {x[0] for x in letter_ids}
        ) != len(LETTERS):
            raise ValueError("menu labels must have distinct single-token encodings")
        self.letters = torch.tensor([x[0] for x in letter_ids], device=model.device)

    def encode(self, root, state, moves, remaining):
        content = observation(root, state, moves, remaining)
        chat = render_chat(
            self.tok, [{"role": "user", "content": content}], add_generation_prompt=True
        )
        ids = self.tok.encode(chat)
        if self.tok.encode(chat + LETTERS[0]) != ids + [int(self.letters[0])]:
            raise ValueError("action letter changes the prompt token boundary")
        return ids

    def logits(self, ids, counts):
        length = max(map(len, ids))
        device = self.model.device
        pad = self.tok.pad_token_id
        padded = torch.tensor(
            [[pad] * (length - len(s)) + s for s in ids], device=device
        )
        mask = torch.tensor(
            [[0] * (length - len(s)) + [1] * len(s) for s in ids], device=device
        )
        positions = (mask.cumsum(1) - 1).clamp_min(0)
        out = self.model(
            input_ids=padded,
            attention_mask=mask,
            position_ids=positions,
            use_cache=False,
            logits_to_keep=1,
        )
        logits = out.logits[:, -1].index_select(1, self.letters).float()
        invalid = (
            torch.arange(len(LETTERS), device=device)[None, :]
            >= torch.tensor(counts, device=device)[:, None]
        )
        return logits.masked_fill(invalid, -torch.inf)

    @torch.inference_mode()
    def scores(self, requests):
        sizes = [len(r[2]) for r in requests]
        rows = self.logits([self.encode(*r) for r in requests], sizes).tolist()
        return [row[:n] for row, n in zip(rows, sizes, strict=True)]


def read_rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def run_suite(model, tok, rows, dest, *, chunk=4, heuristic=False, **budget):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    score = None
    if not heuristic:
        model.eval()
        score = MenuPolicy(model, tok).scores
    tmp = dest.with_name(dest.name + ".partial")
    started = time.time()
    total = 0
    hits = 0
    with tmp.open("x") as f:
        for idx in range(0, len(rows), chunk):
            for r in solve(rows[idx : idx + chunk], score, **budget):
                total += r["gain"]
                hits += r["gain"] > 0
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
            f.flush()
    os.replace(tmp, dest)
    return {
        "cases": len(rows),
        "gain_sum": total,
        "strict_improvements": hits,
        "seconds": time.time() - started,
        "sha256": sha(dest),
        "output": str(dest),
    }


def examples(policy, path, heldout_paths):
    if not heldout_paths:
        raise ValueError("SFT admission requires reserved held-out input files")
    reserved = [row for p in heldout_paths for row in read_rows(p)]
    if not reserved:
        raise ValueError("reserved held-out inputs are empty")
    heldout = {orbit(row["root"]) for row in reserved}
    heldout_families = {row["family"] for row in reserved}
    heldout_seeds = {row["seed"] for row in reserved if row.get("seed") is not None}
    out = []
    for row in read_rows(path):
        if row["family"] not in {
            "shuffled_saturation",
            "residue_order",
            "hard_shuffled_saturation",
            "hard_residue_order",
        }:
            raise ValueError("nontraining source in SFT")
        if row["family"] in heldout_families or row["seed"] in heldout_seeds:
            raise ValueError("teacher shares a reserved source family or seed")
        root = tuple(row["root"])
        states = admit_teacher(row, heldout)
        for depth, (s, a) in enumerate(zip(states[:-1], row["actions"], strict=True)):
            left = 10 - depth
            move = menu(root, s, left)
            label = [m.action() for m in move].index(a)
            out.append((policy.encode(root, s, move, left), len(move), label))
    if not out:
        raise ValueError("empty training data")
    return out


def _backward_menu(policy, ids, counts, labels, params, opt):
    from torch.nn.functional import cross_entropy

    logits = policy.logits(ids, counts)
    loss = cross_entropy(logits, labels)
    loss.backward()
    try:
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        return logits.detach(), loss.detach(), norm, False
    except RuntimeError as exc:
        if "non-finite" not in str(exc):
            raise
    # Retry exactly the same action labels without padding or batch dispatch.
    opt.zero_grad(set_to_none=True)
    parts, losses = [], []
    for j, (tokens, count) in enumerate(zip(ids, counts, strict=True)):
        part = policy.logits([tokens], [count])
        term = cross_entropy(part, labels[j : j + 1])
        (term / len(labels)).backward()
        parts.append(part.detach())
        losses.append(term.detach())
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    return torch.cat(parts), torch.stack(losses).mean(), norm, True


def train(model, tok, config):
    cfg = dict(config)
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    resume = cfg.get("resume")
    data_sha = sha(cfg["data"])
    rng = random.Random(cfg["seed"])
    folder = Path(cfg["data"]).parent
    heldout = cfg.get("heldout_files")
    if heldout is None:
        reserved = [
            folder / "selection.jsonl",
            folder
            / ("sealed.jsonl" if (folder / "sealed.jsonl").is_file() else "test.jsonl"),
        ]
        heldout = reserved + [
            p for p in (folder / "supplied.jsonl", folder / "large.jsonl") if p.exists()
        ]
    policy = MenuPolicy(model, tok)
    data = examples(policy, cfg["data"], heldout)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any(p.dtype != torch.float32 for p in params):
        raise ValueError("trainable LoRA tensors must be FP32")
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    start = 0
    run_contract = {k: cfg[k] for k in ("seed", "lr", "batch", "base", "parent_sha256")}
    run_contract.update(
        data_sha256=data_sha,
        examples=len(data),
        policy="width-menu-v1",
        objective="masked causal next-token SFT",
    )
    if resume:
        prev = Path(resume)
        info = json.loads((prev / "checkpoint.json").read_text())
        original = info["contract"]
        if "curriculum" in cfg:
            change = cfg["curriculum"]
            if (
                not change.get("version")
                or change.get("from_data_sha256") != original["data_sha256"]
                or change.get("to_data_sha256") != data_sha
                or change.get("from_adapter_sha256") != info["adapter_sha256"]
                or data_sha == original["data_sha256"]
                or "curriculum" in original
            ):
                raise ValueError("invalid explicit curriculum transition")
            run_contract["curriculum"] = change
            expected = dict(
                original, data_sha256=data_sha, examples=len(data), curriculum=change
            )
        else:
            if "curriculum" in original:
                run_contract["curriculum"] = original["curriculum"]
            expected = original
        if (
            expected != run_contract
            or sha(prev / "optimizer.pt") != info["optimizer_sha256"]
            or sha(prev / "adapter_model.safetensors") != info["adapter_sha256"]
        ):
            raise ValueError(
                "resume checkpoint, data, base or optimizer contract mismatch"
            )
        state = torch.load(
            prev / "optimizer.pt", map_location="cpu", weights_only=False
        )
        opt.load_state_dict(state["optimizer"])
        rng.setstate(state["sampler"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start = state["step"]
        if start != info["step"]:
            raise ValueError("optimizer step differs from checkpoint metadata")
    else:
        torch.manual_seed(cfg["seed"])
    if cfg["until"] <= start:
        raise ValueError("target step must advance the optimizer")
    last = None
    model.zero_grad(set_to_none=True)
    try:
        for step in range(start + 1, cfg["until"] + 1):
            batch = [data[rng.randrange(len(data))] for _ in range(cfg["batch"])]
            ids, counts, labels = zip(*batch, strict=True)
            labels = torch.tensor(labels, device=model.device)
            logits, loss, norm, retried = _backward_menu(
                policy, ids, counts, labels, params, opt
            )
            opt.step()
            opt.zero_grad(set_to_none=True)
            metrics = {
                "step": step,
                "loss": float(loss.detach()),
                "top1": float((logits.detach().argmax(-1) == labels).float().mean()),
                "grad_norm": float(norm),
                "retried_unpadded": retried,
                "examples": len(data),
                "batch": len(labels),
                "utc_epoch": time.time(),
                "pid": os.getpid(),
                "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            }
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(metrics) + "\n")
            if step in cfg["save"] or step == cfg["until"]:
                last = out / f"step-{step:06d}"
                tmp = last.with_suffix(".partial")
                if last.exists() or tmp.exists():
                    raise FileExistsError(last)
                tmp.mkdir()
                model.save_pretrained(tmp, safe_serialization=True)
                torch.save(
                    {
                        "step": step,
                        "optimizer": opt.state_dict(),
                        "sampler": rng.getstate(),
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(),
                    },
                    tmp / "optimizer.pt",
                )
                info = {
                    "step": step,
                    "contract": run_contract,
                    "adapter_sha256": sha(tmp / "adapter_model.safetensors"),
                    "optimizer_sha256": sha(tmp / "optimizer.pt"),
                    "resume_from": resume,
                    "trainable_parameters": sum(p.numel() for p in params),
                    "optimizer_tensors": len(opt.state),
                    "metrics": metrics,
                }
                atomic(tmp / "checkpoint.json", info)
                os.rename(tmp, last)
                atomic(
                    out / "progress.json",
                    {
                        "step": step,
                        "checkpoint": str(last),
                        "until": cfg["until"],
                        "contract": run_contract,
                    },
                )
    finally:
        model.gradient_checkpointing_disable()
        model.eval()
        model.zero_grad(set_to_none=True)
    return {"step": cfg["until"], "checkpoint": str(last), "data_sha256": data_sha}


def worker_command(model, tok, q, hist, out):
    adapter = q.get("resume") or q.get("adapter") or hist["adapter"]
    switch(model, adapter)
    if q["operation"] == "train":
        q = dict(
            q,
            base=hist["model"],
            parent_sha256=sha(Path(hist["adapter"]) / "adapter_model.safetensors"),
        )
        return train(model, tok, q)
    if q["operation"] != "eval":
        raise ValueError("unknown worker operation")
    rows = read_rows(q["cases"])[q.get("offset", 0) :: q.get("stride", 1)]
    return run_suite(model, tok, rows, q["out"], chunk=q.get("chunk", 4), **q["budget"])


def main():
    """Start or continue width SFT from a local JSON run configuration."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--base", required=True, help="Frozen local Gemma model")
    parser.add_argument(
        "--adapter", required=True, help="Original parent LoRA for the run contract"
    )
    parser.add_argument("--config", type=Path, required=True, help="Width SFT run JSON")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if not cfg.get("heldout_files"):
        parser.error("list all reserved root files in config.heldout_files")
    if Path(cfg["out"]).exists():
        parser.error("write each continuation to a new output directory")
    model, tok = load(args.base, cfg.get("resume") or args.adapter, train=True)
    cfg.update(
        base=args.base,
        parent_sha256=sha(Path(args.adapter) / "adapter_model.safetensors"),
    )
    print(json.dumps(train(model, tok, cfg)))


if __name__ == "__main__":
    main()
