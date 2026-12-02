"""Download, validate and evaluate the published strict-jammed EQL adapters."""
import argparse
from collections import Counter
from datetime import timedelta
import json
import os
from pathlib import Path

from .rollout_process import file_digest
from .search_probes import digest


def verify_files(root):
    root = Path(root)
    release = json.loads((root / "release.json").read_text())
    for name, expected in release["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("artifact path escapes its release directory")
        if path.stat().st_size != expected["bytes"] or file_digest(path) != expected["sha256"]:
            raise ValueError(f"artifact checksum mismatch: {name}")
    return release


def select_manifest(manifest, cohorts, slot):
    from .api import SearchConfig

    available = {c["cohort"] for c in manifest["cases"]}
    if not set(cohorts) <= available:
        raise ValueError("requested cohort is absent from this manifest")
    cases = [c for c in manifest["cases"] if c["cohort"] in cohorts
             and c.get("rotation_slot") in (None, slot)]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("empty or duplicate probe cases")
    for case in cases:
        SearchConfig(**manifest.get("search_by_cohort", {}).get(case["cohort"], manifest["search"]))
    return {**manifest, "cases": cases, "parent_manifest_sha256": digest(manifest),
            "rotation_slot": slot,
            "unique_roots_per_cohort": {cohort: len({c.get("root_id", c["id"]) for c in cases
                                                    if c["cohort"] == cohort}) for cohort in cohorts}}


def inference_config(release):
    config = release["inference"]
    required = {"context", "new_tokens", "candidate_limit", "vllm",
                "logprob_check_examples", "logprob_mean_tolerance"}
    if required - config.keys():
        raise ValueError(f"incomplete inference configuration: {sorted(required - config.keys())}")
    return dict(config)


def preflight(manifest):
    from extremal import get_problem
    from .equiangular_jammed import environment, require_jammed

    checked = set()
    for case in manifest["cases"]:
        root = case["root"]
        key = digest(root)
        if key in checked:
            continue
        problem = get_problem("equiangular_lines", **root["parameters"])
        if not problem.verify(root["solution"]) or problem.objective(root["solution"]) != case["initial_size"]:
            raise ValueError(f"invalid probe root: {case['id']}")
        env = environment(root)
        require_jammed(env)
        if case["cohort"].startswith("ood"):
            if case["global_lower"] != problem.global_reference.lower:
                raise ValueError("published-bound reference changed")
        checked.add(key)
    return dict(manifest_sha256=digest(manifest), exact_roots=len(checked),
                cases=len(manifest["cases"]), cohorts=dict(Counter(c["cohort"] for c in manifest["cases"])))


def prepare(base, artifacts, local_root):
    from .online_rl import stage_sft_base

    release = verify_files(artifacts)
    return stage_sft_base(dict(model=str(Path(base).resolve()), model_revision=release["base"]["revision"],
        sft_adapter=str(Path(artifacts).resolve() / "sft"), local_root=str(Path(local_root).resolve())))


def evaluate(args, manifest):
    import torch
    import torch.distributed as dist
    from .backends import stop_ids
    from .equiangular_jammed import environment
    from .models import load_lora
    from .rollout_process import SubprocessVllmPolicy
    from .search_probes import evaluate_fixed_probes
    from .supervised_sft import atomic_json

    release = json.loads((args.models / "release.json").read_text())
    cfg = inference_config(release)
    checkpoint = release["checkpoints"][str(args.checkpoint)]
    adapter = args.models / checkpoint["path"]
    if file_digest(adapter / "adapter_model.safetensors") != checkpoint["adapter_sha256"]:
        raise ValueError("selected checkpoint weights differ from the release")
    staged = json.loads((args.model / "stage_manifest.json").read_text())
    if staged["identity"]["adapter_sha256"] != release["sft_adapter_sha256"]:
        raise ValueError("merged model uses a different SFT adapter")
    if staged["identity"]["base_revision"] != release["base"]["revision"]:
        raise ValueError("merged model uses a different base revision")
    rank, world, local = (int(os.environ.get(k, default)) for k, default in
                          (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")))
    if not torch.cuda.is_available():
        raise RuntimeError("evaluation requires a CUDA GPU; use verify for CPU preflight")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", ",".join(str(i) for i in range(torch.cuda.device_count())))
    torch.set_num_threads(2)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(days=3), device_id=device)
    policy = None
    try:
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=False)
            atomic_json(args.out / "manifest.json", manifest)
        if world > 1:
            dist.barrier()
        cfg = {**cfg, "master_port": int(os.environ.get("MASTER_PORT", "29500")),
               "model": str(args.model), "out": str(args.out)}
        model, tokenizer = load_lora(str(args.model), adapter_path=str(adapter), device=str(device))
        model.eval()
        policy = SubprocessVllmPolicy(cfg, str(args.model), tokenizer,
            args.cache / f"rank{rank}", local, stop_ids(model, tokenizer))
        policy.sync(model)
        if policy.adapter_sha256 != checkpoint["adapter_sha256"]:
            raise ValueError("inference export differs from the published checkpoint")
        options = dict(max_seconds=None, per_root_seconds=None, retain_traces=True, save_slots=1)
        metrics = evaluate_fixed_probes(model, policy, manifest, environment, options,
                                       args.out, args.checkpoint, rank, world, None)
        if policy.adapter_sha256 != checkpoint["adapter_sha256"]:
            raise ValueError("inference export differs from the published checkpoint")
        if rank == 0:
            atomic_json(args.out / "finished.json", dict(completed=True, policy_round=args.checkpoint,
                adapter_sha256=policy.adapter_sha256, manifest_sha256=digest(manifest),
                evaluation_only=True, world_size=world, metrics=metrics))
    finally:
        if policy is not None:
            policy.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="download the pinned data and model releases")
    download.add_argument("--release", type=Path, required=True, help="small release pin file from the example")
    download.add_argument("--out", type=Path, required=True)
    merge = commands.add_parser("prepare", help="rebuild the frozen SFT reference on CPU")
    merge.add_argument("--base", type=Path, required=True)
    merge.add_argument("--models", type=Path, required=True)
    merge.add_argument("--local-root", type=Path, required=True, help="node-local path under /tmp")
    for name in ("verify", "run"):
        command = commands.add_parser(name)
        command.add_argument("--models", type=Path, required=True)
        command.add_argument("--data", type=Path, required=True, help="downloaded gemma4_equiangular directory")
        command.add_argument("--cohorts", nargs="+", default=["ood"], choices=["train", "validation", "ood", "ood_frontier"])
        command.add_argument("--frontier-slot", type=int, choices=range(4), default=0)
        if name == "run":
            command.add_argument("--model", type=Path, required=True, help="prepared merged_sft directory")
            command.add_argument("--checkpoint", type=int, default=632)
            command.add_argument("--out", type=Path, required=True, help="new output directory for this evaluation")
            command.add_argument("--cache", type=Path, required=True, help="node-local inference cache directory")
    args = parser.parse_args()
    if args.command == "download":
        from huggingface_hub import snapshot_download

        pins = json.loads(args.release.read_text())
        for kind in ("data", "models"):
            item = pins[kind]
            snapshot_download(item["repo"], repo_type=item["repo_type"], revision=item["revision"],
                              allow_patterns=item["patterns"], local_dir=args.out / kind)
        print(json.dumps({"artifacts": str(args.out.resolve()), "release": pins}, indent=2))
    elif args.command == "prepare":
        path, stage = prepare(args.base, args.models, args.local_root)
        print(json.dumps({"merged_model": str(path), "reference_id": digest(stage)}, indent=2))
    else:
        data_release = json.loads((args.data / "release.json").read_text())
        master_path = args.data / "probes/master.json"
        if file_digest(master_path) != data_release["probe_master_sha256"]:
            raise ValueError("probe manifest differs from the published release")
        master = json.loads(master_path.read_text())
        manifest = select_manifest(master, args.cohorts, args.frontier_slot)
        if args.command == "verify":
            inference_config(verify_files(args.models))
            verify_files(args.data)
            if file_digest(args.data.parent / "equiangular_lines.parquet") != data_release["corpus_parquet_sha256"]:
                raise ValueError("primary witness corpus differs from the published release")
            print(json.dumps(preflight(manifest), indent=2))
        else:
            evaluate(args, manifest)


if __name__ == "__main__":
    main()
