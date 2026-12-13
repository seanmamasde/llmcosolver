"""Training-only same-root teachers and fixed independent mathematical probes."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random

from llmcosolver.kissing_gram import environment
from llmcosolver.rollout_process import file_digest
from llmcosolver.search_probes import digest


class Curriculum:
    strict_jammed_roots = False

    def __init__(self,cfg):
        self.cfg=cfg
        directory=Path(cfg['data']);manifest=json.loads((directory/'manifest.json').read_text())
        self.identity=dict(dataset_sha256=file_digest(directory/'manifest.json'),
                           teacher='completed_group_missed_verified_target',sampler='training_trajectory_uniform_new_presentation')
        self.episodes={}
        for name,allowed in [('train',{1,2,3}),('validation',{4}),('ood',{5})]:
            path=directory/f'{name}_trajectories.jsonl.gz'
            if file_digest(path)!=manifest['splits'][name]['sha256']:raise ValueError('trajectory identity differs')
            with gzip.open(path,'rt') as f: rows=[json.loads(line) for line in f]
            if {r['root']['parameters']['dimension'] for r in rows} != allowed:raise ValueError('dimension split differs')
            if name=='ood' and any('actions' in r for r in rows):raise ValueError('OOD has teacher labels')
            self.episodes[name]=rows
        self.training={r['id']:r for r in self.episodes['train']}

    def sample(self,seed):
        rng=random.Random(seed);envs=[];metadata=[]
        for _ in range(self.cfg['roots_per_rank']):
            episode=rng.choice(self.episodes['train']);salt=rng.randrange(2**31)
            root={**episode['root'],'salt':salt};env=environment(root);envs.append(env)
            metadata.append(dict(trajectory_id=episode['id'],dimension=env.frame.dimension,salt=salt,
                                 initial_size=len(env.state.points),teacher_target=episode['target_size']))
        return envs,metadata

    def teachers(self,groups,roots,seed):
        rows=[];failures=0
        for group,root in zip(groups,roots,strict=True):
            if not group['complete'] or max(group['best_sizes'])>=root['teacher_target']:continue
            failures+=1;episode=self.training[root['trajectory_id']];env=environment({**episode['root'],'salt':root['salt']})
            for action in episode['actions']:
                rows.append(dict(messages=[*env.messages(),{'role':'assistant','content':action}]))
                if not env.is_legal(action) or env.step(action)[-1]['invalid_action']:raise ValueError('teacher failed replay')
            if env.info()['best_objective']!=root['teacher_target']:raise ValueError('teacher missed its target')
        chosen=random.Random(seed).sample(rows,min(len(rows),self.cfg['expert_actions_per_rank']))
        return chosen,dict(failed_roots=failures,teacher_actions_selected=len(chosen))

    def fixed_probes(self,options):
        cases=[];counts={}
        for name in ('validation','ood'):
            groups=defaultdict(list)
            for episode in self.episodes[name]:groups[episode['mode']].append(episode)
            picked=[]
            for mode,number in self.cfg['probe_modes'][name].items():
                rows=sorted(groups[mode],key=lambda r:digest([r['id'],options['seed']]))
                if len(rows)<number:raise ValueError('too few distinct evaluation roots')
                picked+=rows[:number]
            counts[name]=len(picked)
            for episode in picked:
                root=episode['root']; env=environment(root);ref=env.problem.reference
                for repeat in range(options['repeats']):
                    key=digest([name,episode['id'],repeat,options['seed']]);n=len(env.state.points)
                    cases.append(dict(id=key,root_id=episode['id'],root=root,cohort=name,dimension=env.frame.dimension,
                        angle='dot<=1/2',root_bucket=episode['mode'],initial_size=n,target_size=episode['target_size'],
                        target_kind='known_global_optimum' if ref.optimal else 'exceed_published_lower_bound',
                        global_lower=ref.lower,global_upper=ref.upper,global_optimum=ref.optimal,seed=int(key[:8],16)%(2**31-1)))
        return dict(format='kissing.gram-probes.v1',cases=cases,data_identity=self.identity,evaluation_only=True,
                    unique_roots_per_cohort=counts,search=self.cfg['search'],search_by_cohort=self.cfg['probe_search'],
                    persist_breakthroughs=True,verify_results=True)


def identity(cfg,curriculum,reference,world,stopping_ids):
    from llmcosolver.group_rollouts import COLLECTOR_SEMANTICS
    project=Path(cfg['project_root']);math=Path(cfg['math_root'])
    sources=[project/f'llmcosolver/{name}.py' for name in ('kissing_gram','rollout_process','search','search_probes','training','learning','group_rollouts')]
    sources += [project/'examples/gemma4_equiangular/train_jammed.py',Path(__file__),project/'examples/geometry_policy.py']
    sources += [math/f'extremal/problems/kissing_number/{name}.py' for name in ('frame','reference','verifier')]
    sources += [math/f'extremal/{name}.py' for name in ('exact','geometry')]
    return dict(curriculum=curriculum.identity,reference_id=reference,world_size=world,stop_ids=sorted(stopping_ids),
        collector=COLLECTOR_SEMANTICS,sampling='temperature=1,top_p=1,all tokens',
        runtime={str(p.relative_to(project) if p.is_relative_to(project) else p.relative_to(math)):file_digest(p) for p in sources},
        **{k:cfg[k] for k in ('group','roots_per_rank','expert_actions_per_rank','context','new_tokens','lr','seed','probe','probe_search','probe_modes','candidate_limit')})
