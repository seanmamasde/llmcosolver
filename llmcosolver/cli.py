"""Small CPU-first commands; model loading and cluster allocation are explicit."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from extremal import ConstructionEnv, Pool, make_env
from extremal.constructions import equiangular, kissing

from .api import SearchConfig
from .policies import GreedyPolicy, RandomPolicy
from .search import search
from .search_trace import capture_search, default_trace_directory, digest, private_json


def read_json_input(path):
    with path.open("rb") as raw:
        checksum = hashlib.file_digest(raw, "sha256").hexdigest()
        raw.seek(0)
        with (gzip.open(raw, "rt") if path.suffix == ".gz" else raw) as handle:
            return json.load(handle), checksum


def search_root(args):
    if getattr(args, "input", None):
        from .ssset.shared_width import Budget, MENU_LIMITS

        document, checksum = read_json_input(args.input)
        overrides = {key: getattr(args, key) for key in ("windows", "offsets") if getattr(args, key, None) is not None}
        budget = Budget(**overrides)
        return dict(problem="salem_spencer", mode="fixed_k_width", input=document, input_path=str(args.input.resolve()),
                    input_sha256=checksum, seed=args.seed, horizon=args.horizon, pair_repair=True,
                    credits=budget.credits if args.credits is None else args.credits,
                    menu_limits={key: getattr(budget, key) for key in MENU_LIMITS})
    root = {name: getattr(args, name) for name in (
        "factory", "seed", "horizon", "problem", "mode", "n", "dimension", "alpha", "max_lines", "max_points")}
    if args.pool and not args.factory:
        spec, checksum = read_json_input(args.pool)
        exchange = getattr(args, 'exchange_repair', False)
        if getattr(args, 'jitter', None) is not None:
            from .pools import jitter_kissing

            if exchange and ('frontier' in spec or 'frontier_min' in spec):
                raise ValueError('exchange repair does not accept a frontier')
            spec = jitter_kissing(spec, seed=args.seed, scale=args.jitter)
            if exchange:
                del spec['frontier']  # Only the generated priority, never user input.
        root.update(pool_path=str(args.pool.resolve()), pool_sha256=checksum, pool_spec=spec)
        if args.mode == "repair":
            version = 5 if getattr(args, 'coordinated_repair', False) else 2
            if exchange:
                version = 6
            root.update(problem=spec['problem'], dimension=spec['parameters'].get('dimension'),
                        alpha=spec['parameters'].get('alpha'), repair_version=version)
    return root


def environment(args):
    if args.factory:
        import importlib

        module, name = args.factory.split(":", 1)
        return getattr(importlib.import_module(module), name)(seed=args.seed, horizon=args.horizon)
    return environment_from_root(search_root(args))


def environment_from_root(root):
    args = argparse.Namespace(**root)
    if args.mode == "fixed_k_width":
        from .ssset.shared_width import WidthEnv

        return WidthEnv(args.input, args.horizon, args.credits, args.menu_limits, input_sha256=args.input_sha256,
                        pair_repair=root.get("pair_repair", False))
    if "pool_spec" in root:
        spec = root["pool_spec"]
        env_class = ConstructionEnv
        version = root.get('repair_version', 1)
        if args.mode == 'repair':
            if type(version) is not int or version not in (1, 2, 3, 4, 5, 6):
                raise ValueError('unsupported repair_version')
            if version == 6 and ('frontier' in spec or 'frontier_min' in spec):
                raise ValueError('exchange repair does not accept a frontier')
        if args.mode == 'repair' and version != 1:
            from .geometry_repair import RepairEnv

            env_class = RepairEnv
        env = env_class(Pool.from_spec(spec), horizon=args.horizon)
        if args.mode == "repair":
            if not env.domain.geometric or "selected" not in spec:
                raise ValueError("repair needs a coordinate pool and explicit selected IDs")
            env.repair_version = version
            env.reset(seed=args.seed, options={"selected": spec["selected"]})
            if 'frontier' in spec:
                ids = spec['frontier']
                minimum = spec.get('frontier_min', 1)
                if (not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < env.size for i in ids)
                        or len(set(ids)) != len(ids) or set(ids).intersection(env.state.selected)
                        or type(minimum) is not int or not 1 <= minimum <= len(ids)):
                    raise ValueError('frontier requires distinct unselected pool IDs and a valid frontier_min')
                env.repair_frontier = tuple(ids)
                env.frontier_min = minimum
            return env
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


def checkpoint_identity(source, revision=None):
    from .rollout_process import file_digest

    path = Path(source)
    if not path.is_dir():
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(source, revision=revision, local_files_only=True))
    files = {file.name: file_digest(file) for file in sorted(path.iterdir()) if file.is_file() and
             file.suffix in {".bin", ".safetensors", ".json", ".model", ".txt", ".jinja", ".tiktoken"}}
    return dict(source=str(source), path=str(path.resolve()), revision=revision, files_sha256=files, sha256=digest(files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("search")
    s.add_argument(
        "--problem",
        choices=["salem_spencer", "kissing_number", "equiangular_lines"],
        default="salem_spencer",
    )
    s.add_argument("--n", type=int, help="Salem-Spencer cardinality search interval (default 25)")
    s.add_argument("--input", type=Path, help="Shrink the inclusive width of this literal AP-free integer set at fixed k")
    s.add_argument("--credits", type=int, help="Total primitive edits across all branches for --input (default 144)")
    s.add_argument("--windows", type=int, help="Maximum block cut windows per --input menu (default 4)")
    s.add_argument("--offsets", type=int, help="Maximum inward offsets per cut variant for --input (default 12)")
    s.add_argument("--dimension", type=int, default=4)
    s.add_argument("--pool", type=Path)
    repair = s.add_mutually_exclusive_group()
    repair.add_argument("--coordinated-repair", action="store_true",
                        help="Reserve one scored sibling for an exchange in model repair search")
    repair.add_argument("--exchange-repair", action="store_true",
                        help="Screen the whole pool by blocker count, including optional kissing --jitter rows")
    s.add_argument("--jitter", type=int, help="Kissing repair: perturb every selected ray by 1/K of its peak coordinate")
    s.add_argument("--mode", choices=["pool", "seidel", "gram", "repair"], default="pool")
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
    s.add_argument("--policy", choices=["random", "greedy"], help="CPU proposal policy (greedy for --input, random otherwise)")
    s.add_argument(
        "--model",
        help="Optional local Transformers model; otherwise use the CPU policy",
    )
    s.add_argument("--adapter")
    s.add_argument("--context", type=int, default=8192)
    s.add_argument("--new-tokens", type=int)
    s.add_argument("--output", type=Path, help="Write the summary, nodes, and any full-tree pointer to this JSON file")
    s.add_argument("--witness", type=Path, help="Export a complete geometric solution to a new .npz file")
    s.add_argument("--trace-dir", type=Path, help="Keep every full tree here, including no-hit runs. By default, "
                   "improved and interrupted runs use search-trees beside --output or in the user's llmcosolver state directory.")
    export = sub.add_parser('export-witness', help='Export an existing exact geometry result without inference')
    export.add_argument('--input', type=Path, required=True, help='Result JSON or previously checked NPZ')
    export.add_argument('--output', type=Path, required=True, help='New NPZ certificate')
    export.add_argument('--problem', choices=['kissing_number', 'equiangular_lines'])
    export.add_argument('--dimension', type=int, help='Ambient dimension if absent from the result')
    export.add_argument('--pool', type=Path, help='Original pool JSON for a coordinate search')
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
    if args.command == 'export-witness':
        from .witness import check_destination, export_result, repack_witness

        check_destination(parser, args.output, args.input)
        try:
            if args.input.suffix == '.npz':
                if args.pool or args.problem or args.dimension is not None:
                    parser.error('NPZ repacking takes only --input and --output')
                repack_witness(args.input, args.output)
            else:
                pool = read_json_input(args.pool)[0] if args.pool else None
                export_result(read_json_input(args.input)[0], args.output, problem=args.problem,
                              dimension=args.dimension, pool=pool)
        except (KeyError, ValueError, TypeError, OSError, OverflowError) as error:
            parser.error(str(error))
        return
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
    if args.input:
        if args.problem != "salem_spencer" or args.mode != "pool" or args.n is not None or args.pool or args.factory:
            parser.error("--input requires Salem-Spencer search without --n, --pool, --factory, or a geometric mode")
        if args.output and args.output.resolve() == args.input.resolve():
            parser.error("--output must differ from the supplied input file")
        if args.model and args.policy:
            parser.error("choose --model for next-letter scoring or --policy for a CPU control")
        if args.adapter and not args.model:
            parser.error("--adapter requires a local --model for block-menu scoring")
        if args.new_tokens not in (None, 1) or args.context < 1:
            parser.error("the block decoder scores one next token and requires a positive --context")
    elif any(value is not None for value in (args.credits, args.windows, args.offsets)):
        parser.error("--credits, --windows and --offsets apply to fixed-cardinality --input search")
    if args.coordinated_repair and (args.mode != 'repair' or not args.model or args.children < 2):
        parser.error('--coordinated-repair requires --mode repair, --model and at least two children')
    if args.exchange_repair and (args.mode != 'repair' or not args.model):
        parser.error('--exchange-repair requires --mode repair and --model')
    if args.jitter is not None and (args.mode != 'repair' or args.jitter < 2):
        parser.error('--jitter K requires --mode repair and K >= 2')
    if args.mode == "repair":
        if not args.pool or args.factory or args.policy and args.model or args.adapter and not args.model:
            parser.error("repair requires --pool and either --model [--adapter] or a CPU policy")
        if args.output and args.output.resolve() == args.pool.resolve():
            parser.error("--output must differ from --pool")
        if args.model and (args.new_tokens not in (None, 1) or args.context < 1):
            parser.error("repair scores one next token and requires a positive context")
    args.n = 25 if args.n is None else args.n
    args.policy = args.policy or ("greedy" if args.input else "random")
    try:
        root = search_root(args)
        env = environment(args) if args.factory else environment_from_root(root)
    except (ValueError, OSError) as error:
        if args.input:
            parser.error(str(error))
        raise
    if args.witness:
        from .witness import check_destination, export_witness

        problem = env.domain.problem if isinstance(env, ConstructionEnv) else getattr(env, 'problem', None)
        if getattr(problem, 'name', None) not in ('kissing_number', 'equiangular_lines'):
            parser.error('--witness requires a geometric problem')
        check_destination(parser, args.witness, args.output)
    pool_spec = getattr(getattr(env, "domain", None), "to_spec", None)
    if callable(pool_spec) and "pool_spec" not in root:
        root["pool_spec"] = pool_spec()
    config = SearchConfig(
        horizon=args.horizon,
        lookahead=args.lookahead,
        expansions=args.expansions,
        children=args.children,
    )
    if args.input:
        from .ssset.shared_width import WidthPolicy
    if args.model:
        from .models import load_lora
        from .backends import TransformersPolicy

        model, tokenizer = load_lora(args.model, adapter_path=args.adapter, dtype="auto" if args.input else None)
        if args.input or args.mode == "repair":
            from .ssset.block_lm import BlockPolicy

            model.eval()
            scorer = BlockPolicy(model, tokenizer)
            if args.mode == "repair":
                from dataclasses import replace
                from .geometry_repair import GeometryPolicy

                policy = GeometryPolicy(scorer, args.context)
                config = replace(config, force_kinds=(), overgenerate=1, follow_proposal_order=True)
                decoder = "geometry-menu-v1"
            else:
                policy = WidthPolicy("block-menu-v1", scorer=scorer, context=args.context)
                decoder = "block-menu-v1"
            decoding = dict(decoder=decoder, context=args.context, new_tokens=1,
                            model_dtype=str(model.dtype), device=str(model.device))
        else:
            policy = TransformersPolicy(model, tokenizer, context=args.context,
                                        new_tokens=args.new_tokens or (1024 if args.mode == "gram" else 24))
            decoding = dict(context=policy.context, new_tokens=policy.new_tokens, candidate_limit=policy.candidate_limit)
        adapter = checkpoint_identity(args.adapter) if args.adapter else None
        if adapter:
            policy.adapter_sha256 = adapter["files_sha256"].get("adapter_model.safetensors", adapter["sha256"])
        identity = dict(model=checkpoint_identity(args.model, getattr(model.config, "_commit_hash", None)),
                        adapter=adapter, **decoding)
    else:
        policy = WidthPolicy(args.policy) if args.input else (RandomPolicy() if args.policy == "random" else GreedyPolicy())
        identity = dict(model=None, adapter=None, baseline=args.policy)
    directory = args.trace_dir or (args.output.parent / "search-trees" if args.output else default_trace_directory())
    with capture_search(directory, policy, case=dict(id=digest(root), root=root), retain_all=args.trace_dir is not None,
                        environment_factory=args.factory or "llmcosolver.cli:environment_from_root",
                        root_loader="seed_horizon" if args.factory else "row", **identity) as trace:
        if args.input:
            result, payload = policy.search(env, config, seed=args.seed, trace=trace)
        else:
            result = search(env, policy, config, seed=args.seed, trace=trace)
            payload = result.summary()
    pointer = {"trace": trace.archive} if trace.archive is not None else {}
    if args.output:
        private_json(args.output, {"summary": payload, "nodes": result.trace(), **pointer})
    if args.witness:
        export_witness(args.witness, problem, result.solution, expected_size=payload['best_objective'])
    print(json.dumps({**payload, **pointer}, indent=2))
