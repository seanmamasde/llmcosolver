from llmcosolver.kissing_exchange import environment,action


def test_exchange_evicts_exact_blockers_preserves_best_and_charges_a_turn():
    row=dict(dimension=2,points=[[1,0],[-1,0],[2,1],[0,1]],selected=[0,1],fixed=10,salt=7,remaining=5)
    env=environment(row);copy=env.clone();assert env.is_legal(action('PLACE',2))
    assert env.step(action('PLACE',2))[1]==0 and env.state.selected==6 and env.state.best==3
    assert env.step(action('PLACE',3))[1]==1 and env.info()['best_objective']==13
    assert env.step(action('PLACE',3))[-1]['invalid_action'] and env.state.remaining==2
    assert copy.state.selected==3 and copy.state.remaining==5
    assert copy.parse_action('{"action":"PLACE","id":true}') is None


def test_placement_menu_is_proposal_only_and_stops_at_exhaustion():
    row=dict(dimension=2,points=[[1,0],[0,1]],selected=[0],fixed=0,salt=2,remaining=4)
    a=environment(row);b=environment({**row,'proposal_menu':'place_while_available'})
    assert b.key()!=a.key() and action('STOP') in a.candidate_actions() and b.is_legal(action('STOP'))
    assert b.candidate_actions()==[action('PLACE',1)] and b.clone().key()==b.key()
    b.step(action('PLACE',1));assert b.candidate_actions()==[action('STOP')]
    b.step(action('STOP'));assert not b.candidate_actions() and b.state.remaining==2
