"""Inspect the published Gram, exchange and sign policies or run a fresh experiment."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import extremal

from llmcosolver import SearchConfig, TransformersPolicy, export_witness, search
from llmcosolver.models import load_lora
from llmcosolver.online_rl import stage_sft_base
from llmcosolver.rollout_process import file_digest
from llmcosolver.search_trace import capture_search, private_json
from llmcosolver.supervised_sft import rows_for, train, validate_rows

EXAMPLES = Path(__file__).resolve().parent
sys.path.insert(0, str(EXAMPLES / 'gemma4_equiangular'))
import train_jammed
from gemma4_kissing import curriculum, exchange_train


def read(path):
    return json.loads(path.read_bytes())


def protocol(name):
    if name == 'exchange':
        return exchange_train.Curriculum, exchange_train.ProbeEnv, exchange_train.identity
    if name == 'gram':
        return curriculum.Curriculum, curriculum.environment, curriculum.identity
    return train_jammed.Curriculum, train_jammed.environment, train_jammed.training_identity


def check_result(env, solution, size):
    if not env.problem.verify(solution) or env.problem.objective(solution) != size:
        raise ValueError('invalid solution or objective')


def check_exterior(directory, case_id, solution, size):
    cases = read(directory / 'cases_v1.json')['cases']
    case, = (c for c in cases if c['id'] == case_id)
    path = directory / 'codes' / f"d{case['dimension']}.npz"
    return restore_exchange(path, case, solution, size)


def restore_exchange(path, case, solution, size):
    from extremal.problems.kissing_number.layers import load_layers
    from gemma4_kissing.exchange_cases import materialize

    from llmcosolver.kissing_exchange import environment

    if file_digest(path) != case['stock_sha256']:
        raise ValueError('transfer stock differs from the case definition')
    env = environment({**case['root'], 'selected': solution['selected']})
    if env.best_solution() != solution or env.info()['best_objective'] != size:
        raise ValueError('patch result differs from the transfer case')
    return materialize(load_layers(path), case, env)


def export_exchange(path, root, solution, size, exterior):
    if exterior is not None:
        if 'explicit' in exterior:
            problem = extremal.get_problem('kissing_number', dimension=root['dimension'])
            return export_witness(path, problem, {'signed_layers': exterior}, expected_size=size)
        points, metric = exterior['points'], exterior['metric']
    else:
        if solution['fixed'] or root['fixed']:
            raise ValueError('cannot export a patch without its fixed exterior')
        points = [root['points'][i] for i in solution['selected']]
        metric = root.get('metric')
    problem = extremal.get_problem('kissing_number', dimension=root['dimension'], metric=metric)
    export_witness(path, problem, points, expected_size=size)


def verify_results(manifest, results, factory, *, exterior=None):
    cases = {c['id']: c for c in manifest['cases']}
    if not cases or len(cases) != len(manifest['cases']) or len(results) != len(cases):
        raise ValueError('missing or duplicate cases')
    counts = {}
    for row in results:
        case = cases.pop(row['id'])
        if any(case[key] != row[key] for key in ('initial_size', 'seed', 'cohort', 'target_size')):
            raise ValueError('result differs from probe definition')
        cohort = counts.setdefault(row['cohort'], dict(verified=0, incomplete=0, target_hits=0))
        if not row['complete']:
            cohort['incomplete'] += 1
            continue
        env = factory(case['root'])
        if env.info()['objective'] != case['initial_size'] or row['best_size'] < case['initial_size']:
            raise ValueError('incorrect starting size or lost incumbent')
        check_result(env, row['solution'], row['best_size'])
        if exterior is not None and case['cohort'] == 'ood':
            check_exterior(exterior, case['id'], row['solution'], row['best_size'])
        cohort['verified'] += 1
        cohort['target_hits'] += row['best_size'] >= case['target_size']
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('gram', 'exchange', 'lines'))
    parser.add_argument('mode', choices=('verify', 'infer', 'sft', 'rl'))
    for name in ('models', 'data', 'base', 'out', 'scratch', 'sft'):
        parser.add_argument('--' + name, type=Path, required=name in ('models', 'data'))
    parser.add_argument('--checkpoint', type=int)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--case', type=int, default=0)
    inputs.add_argument('--exchange-case', type=Path, nargs=2, metavar=('STOCK.npz', 'PATCH.json'),
                        help='infer on released rows and proposed directions in an integer witness')
    parser.add_argument('--expansions', type=int)
    parser.add_argument('--steps', type=int, help='absolute SFT step or RL round limit')
    parser.add_argument('--seconds', type=int, help='time remaining in the allocation')
    parser.add_argument('--witness', type=Path, help='write the complete inference solution as a new NPZ')
    args = parser.parse_args()
    if args.exchange_case and (args.task, args.mode) != ('exchange', 'infer'):
        parser.error('--exchange-case requires exchange infer')
    if args.witness:
        from llmcosolver.witness import check_destination

        if args.mode != 'infer':
            parser.error('--witness requires infer mode')
        check_destination(parser, args.witness, args.out)
    lines = args.task == 'lines'
    cls, factory, identity = protocol(args.task)
    data, models = args.data.resolve(), args.models.resolve()
    release = read(models / 'release.json')
    number = args.checkpoint if args.checkpoint is not None else {'gram': 700, 'exchange': 48, 'lines': 800}[args.task]
    sft_data = data / 'sft' if lines else data
    rl_data = data / 'repair_cycles' if lines else data
    for label, directory in [('sft', sft_data), ('rl', rl_data)]:
        if file_digest(directory / 'manifest.json') != release['training_data'][label + '_manifest_sha256']:
            raise ValueError(f'{label} data differs from model release')
    cfg = read(models / 'recipes/rl.json')
    cfg['data'] = str(rl_data)
    if args.task == 'exchange':
        cfg['case_file'] = str(data / 'cases_v1.json')
        cfg['cases_sha256'] = read(data / 'probes/master.json')['data_identity']['eval_bank']
    if args.mode in ('verify', 'infer'):
        checkpoint = release['checkpoints'][str(number)]
        adapter = models / 'rl' / f'checkpoint-{number}'
        if file_digest(adapter / 'adapter_model.safetensors') != checkpoint['adapter_sha256']:
            raise ValueError('RL adapter checksum differs')
        probe = data / 'probes' / (f'round-{number}.json' if lines else 'master.json')
        if lines and not probe.exists():
            probe = data / 'probes' / ('d18.json' if number >= 766 else 'master.json')
        manifest = read(probe)
    if args.mode == 'verify':
        if file_digest(models / 'sft/adapter_model.safetensors') != release['sft_adapter_sha256']:
            raise ValueError('SFT adapter checksum differs')
        for split in ('train', 'validation'):
            rows = rows_for(sft_data, split)
            validate_rows(rows[:8], factory)
            print(split, len(rows), 'SFT actions')
            del rows
        bank = cls(cfg)
        if not lines and bank.fixed_probes(cfg['probe'])['cases'] != manifest['cases']:
            raise ValueError('regenerated probe bank differs')
        print('sampled training roots', len(bank.sample(cfg['seed'])[0]))
        saved = models / 'eval_results' / f'round-{number}.json'
        if saved.exists():
            result = read(saved)
            if result['adapter_sha256'] != checkpoint['adapter_sha256'] or result['policy_completed_round'] != number:
                raise ValueError('results belong to another checkpoint')
            exterior = data if args.task == 'exchange' else None
            print(json.dumps(verify_results(manifest, result['results'], factory, exterior=exterior)))
        else:
            print('No archived evaluation for this checkpoint')
        return
    if not args.base or not args.out or (args.mode != 'sft' and not args.scratch):
        parser.error('supply --base and --out, plus --scratch for RL or inference')
    cfg.update(model=str(args.base.resolve()), out=str(args.out.resolve()), track_online=False)
    if args.mode != 'sft':
        sft = args.sft.resolve() if args.sft else models / 'sft'
        cfg.update(sft_adapter=str(sft), local_root=str(args.scratch.resolve()))
        actual = file_digest(sft / 'adapter_model.safetensors')
        if args.sft and args.mode == 'rl':
            cfg['sft_adapter_sha256'] = actual
        elif actual != release['sft_adapter_sha256']:
            raise ValueError('SFT adapter checksum differs')
    if args.mode == 'infer':
        if args.out.exists() or (not args.exchange_case and not 0 <= args.case < len(manifest['cases'])):
            parser.error('use a new output path and a valid zero-based case index')
        if args.exchange_case:
            from gemma4_kissing.exchange_cases import coordinate_case

            stock, spec = args.exchange_case
            patch = read(spec)
            if not isinstance(patch, dict) or set(patch) != {'released', 'candidates'}:
                parser.error('an exchange patch needs released and candidates')
            case = coordinate_case(stock, **patch, horizon=manifest['search']['horizon'])
        else:
            case = manifest['cases'][args.case]
        env = factory(case['root'])
        options = dict(manifest.get('search_by_cohort', {}).get(case['cohort'], manifest['search']))
        if args.expansions is not None:
            options['expansions'] = args.expansions
        config = SearchConfig(**options)
        merged, _ = stage_sft_base(cfg)
        model, tokenizer = load_lora(str(merged), adapter_path=str(adapter))
        model.eval()
        policy = TransformersPolicy(model, tokenizer, **{k: cfg[k] for k in ('context', 'new_tokens', 'candidate_limit')})
        policy.adapter_sha256 = checkpoint['adapter_sha256']
        with capture_search(args.out.parent / 'trees', policy, case=case, retain_all=True,
                            environment_factory=f'{factory.__module__}:{factory.__name__}', completed_round=number) as trace:
            result = search(env, policy, config, seed=case['seed'], trace=trace)
        summary = result.summary()
        check_result(env, result.solution, summary['best_objective'])
        exterior = None
        if args.exchange_case:
            exterior = restore_exchange(stock, case, result.solution, summary['best_objective'])
        elif args.task == 'exchange' and case['cohort'] == 'ood':
            exterior = check_exterior(data, case['id'], result.solution, summary['best_objective'])
        private_json(args.out, dict(summary=summary, case=case, checkpoint=number, trace=trace.archive), replace=False)
        if args.witness:
            if args.task == 'exchange':
                export_exchange(args.witness, case['root'], result.solution, summary['best_objective'], exterior)
            else:
                export_witness(args.witness, env.problem, result.solution, expected_size=summary['best_objective'])
        print(args.out, summary['initial_objective'], summary['best_objective'], summary['stop_reason'])
        return
    if not args.seconds or args.seconds <= 600 or not args.steps or args.steps < 1:
        parser.error('supply positive --steps and --seconds above the 600-second shutdown reserve')
    if int(os.environ.get('WORLD_SIZE', 1)) != cfg['world_size']:
        parser.error('launch training with eight ranks')
    cfg['deadline'] = time.time() + args.seconds
    if args.mode == 'sft':
        if args.out.exists():
            parser.error('SFT requires a new output directory')
        cfg = {**read(models / 'recipes/sft.json'), 'model': cfg['model'], 'data': str(sft_data),
               'out': cfg['out'], 'deadline': cfg['deadline'], 'max_steps': args.steps, 'track_online': False}
        train(cfg)
        return
    if lines:
        cfg.update(initial_data=str(sft_data), initial_rounds=559, fixed_manifest=str(data / 'probes/d18.json'))
    cfg.update(nodes=[dict(jobid=int(os.environ['SLURM_JOB_ID']))], master_port=int(os.environ['MASTER_PORT']),
               max_rounds=args.steps, project_root=str(EXAMPLES.parent), math_root=str(Path(extremal.__file__).resolve().parents[1]))
    train_jammed.main(cfg=cfg, curriculum_type=cls, make_env=factory, identity_fn=identity)


if __name__ == '__main__':
    main()
