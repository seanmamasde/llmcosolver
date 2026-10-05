"""Small CPU-first commands; model loading and cluster allocation are explicit."""

import argparse
import gzip
import json
from pathlib import Path

from extremal import ConstructionEnv, Pool, make_env
from extremal.constructions import equiangular, kissing

from .api import SearchConfig
from .policies import GreedyPolicy, RandomPolicy
from .search import search


def environment(args):
    if args.factory:
        import importlib

        module, name = args.factory.split(":", 1)
        env = getattr(importlib.import_module(module), name)(
            seed=args.seed, horizon=args.horizon
        )
        return env
    if args.pool:
        opener = gzip.open if args.pool.suffix == ".gz" else open
        with opener(args.pool, "rt") as f:
            domain = Pool.from_spec(json.load(f))
        env = ConstructionEnv(domain, horizon=args.horizon)
    elif args.problem == "salem_spencer":
        if args.mode != "pool":
            raise ValueError("Salem-Spencer uses the integer-set/pool grammar")
        env = make_env(n=args.n, horizon=args.horizon)
    elif args.mode == "gram":
        parameters = {"dimension": args.dimension, "max_points": args.max_points}
        if args.problem == "equiangular_lines":
            parameters["alpha"] = (
                json.loads(args.alpha) if args.alpha.startswith("{") else args.alpha
            )
        env = make_env(args.problem, mode="gram", horizon=args.horizon, **parameters)
    elif args.problem == "equiangular_lines" and args.mode == "seidel":
        env = make_env(
            args.problem,
            mode="seidel",
            dimension=args.dimension,
            alpha=json.loads(args.alpha) if args.alpha.startswith("{") else args.alpha,
            max_lines=args.max_lines,
            horizon=args.horizon,
        )
    else:
        p, w = (
            kissing(args.dimension)
            if args.problem == "kissing_number"
            else equiangular(args.dimension, coordinates=True)
        )
        env = ConstructionEnv(
            Pool(p, w, target=range(len(w)), family="golden_demo"), horizon=args.horizon
        )
    env.reset(seed=args.seed)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("search")
    s.add_argument(
        "--problem",
        choices=["salem_spencer", "kissing_number", "equiangular_lines"],
        default="salem_spencer",
    )
    s.add_argument("--n", type=int, default=25)
    s.add_argument("--dimension", type=int, default=4)
    s.add_argument("--pool", type=Path)
    s.add_argument("--mode", choices=["pool", "seidel", "gram"], default="pool")
    s.add_argument(
        "--factory",
        help="Custom module:function(seed=..., horizon=...) returning an environment",
    )
    s.add_argument("--alpha", default="1/3")
    s.add_argument("--max-lines", type=int, default=16)
    s.add_argument("--max-points", type=int, default=256)
    s.add_argument("--horizon", type=int, default=192)
    s.add_argument("--lookahead", type=int, default=80)
    s.add_argument("--expansions", type=int, default=64)
    s.add_argument("--children", type=int, default=8)
    s.add_argument("--seed", type=int, default=17)
    s.add_argument("--policy", choices=["random", "greedy"], default="random")
    s.add_argument(
        "--model",
        help="Optional local Transformers model; otherwise use the CPU policy",
    )
    s.add_argument("--adapter")
    s.add_argument("--context", type=int, default=8192)
    s.add_argument("--new-tokens", type=int)
    s.add_argument("--output", type=Path)
    v = sub.add_parser("validate-data")
    v.add_argument("directory", type=Path)
    v.add_argument("--limit", type=int)
    v.add_argument("--report", type=Path)
    t = sub.add_parser(
        "train", help="Train from primary witnesses with explicit problem/config"
    )
    t.add_argument(
        "--problem",
        required=True,
        choices=["salem_spencer", "kissing_number", "equiangular_lines"],
    )
    t.add_argument("--data", type=Path)
    t.add_argument("--config", type=Path, required=True)
    t.add_argument("--model")
    t.add_argument("--adapter")
    t.add_argument("--output", type=Path)
    t.add_argument("--rounds", type=int, default=100)
    t.add_argument("--resume", type=Path)
    t.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        from .experiment import inspect_training, train

        if args.inspect:
            result = inspect_training(args.problem, args.data, args.config)
        else:
            if not args.model or not args.output:
                parser.error("training requires --model and --output")
            result = train(
                args.problem,
                args.data,
                args.config,
                model=args.model,
                output=args.output,
                rounds=args.rounds,
                resume=args.resume,
                adapter=args.adapter,
            )
        print(json.dumps(result, indent=2))
        return
    if args.command == "validate-data":
        from .data import validate

        result = validate(args.directory, args.limit)
        if args.report:
            args.report.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return
    env = environment(args)
    config = SearchConfig(
        horizon=args.horizon,
        lookahead=args.lookahead,
        expansions=args.expansions,
        children=args.children,
    )
    if args.model:
        from .models import load_lora
        from .backends import TransformersPolicy

        model, tokenizer = load_lora(args.model, adapter_path=args.adapter)
        policy = TransformersPolicy(
            model,
            tokenizer,
            context=args.context,
            new_tokens=args.new_tokens or (1024 if args.mode == "gram" else 24),
        )
    else:
        policy = RandomPolicy() if args.policy == "random" else GreedyPolicy()
    result = search(env, policy, config, seed=args.seed)
    payload = result.summary()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"summary": payload, "nodes": result.trace()}, indent=2)
        )
    print(json.dumps(payload, indent=2))
