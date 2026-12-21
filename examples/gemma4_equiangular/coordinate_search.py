"""Run an exact coordinate check, greedy ADD control, or Gemma-ranked tree."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from extremal import Pool, get_problem
from extremal.exact import matrix_rank
from llmcosolver import long_search
from llmcosolver.geometry_repair import RepairEnv
from coordinate_candidates import candidates, plane_extensions
from verify_witness import verify

WITNESSES = Path(__file__).resolve().parent / 'witnesses'
WEIGHTS = 'f02e0658431c5bfd8cfedbcfb8be43517c76cc229167279b53a3d361f9a63d76'
CONFIG = 'f4bf75f7f75260bf98bcae48cfcc2a174409a6a6ffb31d136f9518cebda960d5'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def build(folder, dimension, extension, seed, horizon):
    if extension and dimension != 68:
        raise ValueError('the plane extension requires dimension 68')
    path = folder / ('d68-parent.npz' if extension else f'd{dimension}.npz')
    d, n, q = verify(path)
    expected = (344, 9) if extension else {67: (364, 9), 68: (378, 9)}.get(dimension, (344, 7))
    if d != dimension or (n, q) != expected:
        raise ValueError('unexpected starting system')
    with np.load(path, allow_pickle=False) as z:
        x, metric = (z[key].astype(np.int64) for key in ('points', 'metric'))
    problem = get_problem('equiangular_lines', dimension=d, alpha=f'1/{q}', metric=metric.tolist())
    rows = list(problem.directions(x.tolist()))
    seen = set(rows)
    labels = []
    draws = plane_extensions(x, seed) if extension else candidates(x, metric, d, seed)
    for method, row in draws:
        if not any(row):
            continue
        direction = problem.direction(row)
        if direction not in seen:
            seen.add(direction)
            rows.append(direction)
            labels.append(method)
    pool = Pool(problem, rows)
    env = RepairEnv(pool, horizon=horizon)
    env.repair_version = 6
    env.reset(seed=seed, options={'selected': range(n)})
    return env, dict(input=path.name, input_sha256=sha(path), initial=n, alpha=f'1/{q}',
                     dimension=d, candidates=dict(Counter(labels)), free=int(env.mask()[:env.size].sum()))


def greedy(env):
    work = env.clone()
    while work.state.remaining:
        ids = np.flatnonzero(work.mask()[:work.size])
        if not len(ids):
            break
        chosen = min(ids.tolist(), key=lambda i: (work.domain.conflicts(i).bit_count(), i))
        if work.step(chosen)[-1]['invalid_action']:
            raise ValueError('invalid addition')
    return dict(witness=work.best_solution(), best=len(work.state.best))


def model_tree(env, args):
    import torch
    from llmcosolver.models import load_lora
    from llmcosolver.ssset.block_lm import BlockPolicy

    if sha(args.adapter/'adapter_model.safetensors') != WEIGHTS or sha(args.adapter/'adapter_config.json') != CONFIG:
        raise ValueError('expected the coordinate/tune72 adapter and configuration')
    if not torch.cuda.is_available():
        raise RuntimeError('model mode requires an allocated CUDA device')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tokenizer = load_lora(str(args.base), adapter_path=str(args.adapter))
    policy = BlockPolicy(model.eval().requires_grad_(False), tokenizer)
    with gzip.open(args.out/'events.jsonl.gz', 'xt') as stream, torch.inference_mode():
        def emit(event):
            stream.write(json.dumps(event, separators=(',', ':'), allow_nan=False)+'\n')
        result = long_search.run(env, policy, lambda e, drops, seed: (e, {}), emit,
                                 seed=args.seed, seconds=args.seconds, horizon=args.horizon,
                                 expansions=args.expansions, max_nodes=None, k_children=12,
                                 batch_size=args.batch_size, context=4096, full_root=True)
    return dict(result, adapter_sha256=WEIGHTS, config_sha256=CONFIG)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dimension', type=int, choices=range(55, 69), required=True)
    parser.add_argument('--extension', action='store_true', help='use the separate 344-line plane parent')
    parser.add_argument('--inputs', type=Path, default=WITNESSES)
    parser.add_argument('--mode', choices=['check', 'greedy', 'model'], default='check')
    parser.add_argument('--base', type=Path)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--seed', type=int, default=681414)
    parser.add_argument('--expansions', type=int, default=4096)
    parser.add_argument('--seconds', type=int, default=1200)
    parser.add_argument('--horizon', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if min(args.expansions, args.seconds, args.horizon, args.batch_size) < 1 or args.seed < 0:
        parser.error('expected positive budgets and a nonnegative seed')
    if args.mode == 'model' and (not args.base or not args.adapter):
        parser.error('model mode requires --base and --adapter')
    env, info = build(args.inputs, args.dimension, args.extension, args.seed, args.horizon)
    info.update(mode=args.mode, seed=args.seed, horizon=args.horizon)
    if args.mode == 'model':
        info.update(expansions=args.expansions, seconds=args.seconds, batch_size=args.batch_size,
                    children=12, full_root=True, context=4096)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with gzip.open(args.out/'pool.json.gz', 'xt') as f:
        json.dump(dict(env.domain.to_spec(), selected=env.state.selected), f)
    if args.mode == 'model':
        result = model_tree(env, args)
    elif args.mode == 'greedy':
        result = greedy(env)
    else:
        result = dict(best=info['initial'], witness=env.best_solution())
    rows = result.pop('witness')
    if len(rows) != result['best'] or not env.domain.problem.verify(rows):
        raise ValueError('invalid endpoint')
    summary = dict(info, **result, rank=matrix_rank(rows), pairs=len(rows)*(len(rows)-1)//2)
    with (args.out/'result.json').open('x') as f:
        json.dump(dict(summary, witness=rows, parameters=env.domain.problem.parameters()), f, indent=2)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
