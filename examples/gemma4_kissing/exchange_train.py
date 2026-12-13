"""Bounded group RL on small-dimension Gram patches, with independent held-out probes."""
import gzip
import json
from pathlib import Path
from random import Random

from llmcosolver.kissing_exchange import ExchangeEnv
from llmcosolver.rollout_process import file_digest
from llmcosolver.search_probes import digest


class ProbeEnv(ExchangeEnv):
    @property
    def problem(self):return self

    def verify(self,solution):
        from llmcosolver.kissing_exchange import selection
        try:
            return solution['patch']==self.patch.id and solution['fixed']==self.offset and self.patch.feasible(selection(solution['selected'],self.patch))
        except (ValueError,KeyError,TypeError):return False

    def objective(self,solution):return self.offset+len(solution['selected'])


class Curriculum:
    strict_jammed_roots=False

    def __init__(self,cfg):
        self.cfg=cfg;directory=Path(cfg['data']);manifest=json.loads((directory/'manifest.json').read_text());self.index={}
        for split in ('train','validation'):
            path=directory/f'{split}_trajectories.jsonl.gz';assert file_digest(path)==manifest['splits'][split]['sha256']
            with gzip.open(path,'rt') as f:self.index[split]=[json.loads(s) for s in f]
        self.train={r['id']:r for r in self.index['train']};self.transfer=json.loads(Path(cfg['case_file']).read_text());assert file_digest(Path(cfg['case_file']))==cfg['cases_sha256']
        train_dims={e['root']['dimension'] for e in self.train.values()};held={e['dimension'] for e in self.transfer['cases']}
        assert not train_dims&held
        self.identity=dict(dataset=file_digest(directory/'manifest.json'),eval_bank=cfg['cases_sha256'],train_dimensions=sorted(train_dims),transfer_dimensions=sorted(held))

    def sample(self,seed):
        rng=Random(seed);envs=[];roots=[]
        for _ in range(self.cfg['roots_per_rank']):
            e=rng.choice(self.index['train']);salt=rng.randrange(2**31);env=ProbeEnv({**e['root'],'salt':salt});envs.append(env)
            roots.append(dict(episode=e['id'],dimension=env.patch.dimension,salt=salt,initial_size=env.info()['objective'],teacher_target=e['target_size']))
        return envs,roots

    def teachers(self,groups,roots,seed):
        rows=[];fails=0
        for g,r in zip(groups,roots,strict=True):
            if not g['complete'] or max(g['best_sizes'])>=r['teacher_target']:continue
            fails+=1;e=self.train[r['episode']];env=ProbeEnv({**e['root'],'salt':r['salt']})
            for a in e['actions']:
                rows.append(dict(messages=[*env.messages(),{'role':'assistant','content':a}]))
                assert env.is_legal(a) and not env.step(a)[-1]['invalid_action']
            assert env.info()['best_objective']==r['teacher_target']
        picked=Random(seed).sample(rows,min(len(rows),self.cfg['expert_actions_per_rank']))
        return picked,dict(failed_roots=fails,teacher_actions_selected=len(picked))

    def fixed_probes(self,options):
        cases=[]
        for e in self.transfer['cases']:
            if any(r['dimension']==e['dimension'] and r['root_bucket']==e['mode'] for r in cases):continue
            cases.append(dict(id=e['id'],root_id=e['source_graph'],root=e['root'],cohort='ood',dimension=e['dimension'],angle='dot<=1/2',
                root_bucket=e['mode'],initial_size=e['initial'],target_size=e['target'],target_kind=e['mode'],global_lower=e['known'],
                global_upper=None,global_optimum=None,seed=e['seed']))
        for d in (5,8,16):
            for e in sorted((x for x in self.index['validation'] if x['root']['dimension']==d),key=lambda x:digest([x['id'],options['seed']]))[:2]:
                cases.append(dict(id=e['id'],root_id=e['geometry'],root=e['root'],cohort='validation',dimension=d,angle='dot<=1/2',root_bucket=e['mode'],
                    initial_size=e['initial_size'],target_size=e['target_size'],target_kind='verified_local_teacher',seed=e['root']['salt']))
        return dict(format='exchange.fixed-probes.v1',cases=cases,data_identity=self.identity,evaluation_only=True,
            search=self.cfg['search'],unique_roots_per_cohort={name:len({v['root_id'] for v in cases if v['cohort']==name}) for name in ('validation','ood')},verify_results=True)


def identity(cfg,curriculum,reference,world,stopping_ids):
    project=Path(cfg['project_root']);math=Path(cfg['math_root']);sources=[project/f'llmcosolver/{k}.py' for k in ('kissing_exchange','api','search','group_rollouts','rollout_process','learning','training','search_probes','online_rl')]
    sources.extend([Path(__file__),project/'examples/gemma4_equiangular/train_jammed.py',math/'extremal/problems/kissing_number/patch.py',math/'extremal/exact.py'])
    return dict(data=curriculum.identity,reference_id=reference,world_size=world,stop_ids=sorted(stopping_ids),
                contract={str(x.relative_to(project) if x.is_relative_to(project) else x.relative_to(math)):file_digest(x) for x in sources},
                **{k:cfg[k] for k in ('seed','group','loss','training','sft_adapter_sha256','search','roots_per_rank','probe','context','new_tokens')})
