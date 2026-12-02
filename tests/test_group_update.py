"""Real tiny-model update from sampled delayed-reward trajectories."""
import json

import pytest

torch=pytest.importorskip('torch')

from llmcosolver.api import Proposal
from llmcosolver.group_rollouts import collect_group
from llmcosolver.learning import Example,LossConfig,action_logprobs,update
from test_group_rollouts import Env
from test_learning import TinyLM


def test_group_return_update_moves_sampled_better_actions_in_the_right_direction():
    torch.manual_seed(3)
    model=TinyLM(vocab=8)
    class Policy:
        def propose_batch(self,envs,seeds):
            proposals=[]
            for i,env in enumerate(envs):
                action=i%2 if env.state.depth==0 else 0
                action_ids = ((3,), (4,))[action]
                item=Example((1,),action_ids,(-1.,))
                with torch.no_grad():old=tuple(action_logprobs(model,[item]).tolist())
                proposals.append(Proposal(action,json.dumps({'action':action}),'policy',(1,),action_ids,old))
            return proposals
    group=collect_group(Env(),Policy(),group_size=4,decisions=3)
    plus=Example((1,),(4,),(-1.,));minus=Example((1,),(3,),(-1.,))
    with torch.no_grad():before=float(action_logprobs(model,[plus])-action_logprobs(model,[minus]))
    optimizer=torch.optim.SGD(model.parameters(),lr=.01)
    result=update(model,optimizer,group['examples'],LossConfig(kl=0,max_grad_norm=100,microbatch=4))
    with torch.no_grad():after=float(action_logprobs(model,[plus])-action_logprobs(model,[minus]))
    assert result['optimizer_steps']==1 and result['policy_tokens']==12
    assert after>before
