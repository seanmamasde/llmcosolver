"""One policy action chooses one direction in a finite Gram exchange neighborhood."""
from dataclasses import dataclass,replace
from functools import lru_cache
import json
from random import Random

from extremal.problems.kissing_number.patch import cached_patch,indices


SYSTEM=('Build a largest compatible set of unit directions. Two points conflict when their signed inner product exceeds 1/2. '
        'The other points of the configuration are fixed. PLACE takes one unused direction and removes exactly its present blockers. '
        'DROP removes one present direction. Return one JSON object: {"action":"PLACE","id":i}, {"action":"DROP","id":i}, or {"action":"STOP"}. '
        'Each option lists [id, present blockers, other free choices after placement, total conflicts]. Aim to grow beyond best. '
        'IDs are stable for this tree. Each decision costs one turn.')


@dataclass(frozen=True)
class State:
    selected:int
    best:int
    remaining:int
    terminated:bool=False


def action(kind,i=None):
    return json.dumps({'action':kind,**({'id':i} if i is not None else {})},separators=(',',':'))


def selection(values,patch):
    if not isinstance(values,(tuple,list)) or len(values)!=len(set(values)) or any(type(v) is not int or not 0<=v<len(patch.points) for v in values):
        raise ValueError('invalid patch indices')
    mask=sum(1<<i for i in values)
    if not patch.feasible(mask):raise ValueError('incoming state contains a Gram conflict')
    return mask


@lru_cache(maxsize=8192)
def options(patch,mask,salt,limit):
    order=list(indices(patch.all&~mask));Random(salt).shuffle(order)
    free=sum(1<<j for j in order if not patch.conflicts[j]&mask)
    ranked=[]
    for j in order:
        blocked=patch.conflicts[j]&mask
        # Multi-blocked candidates can reopen too. Count them for the displayed choices.
        ranked.append((j,blocked))
    ranked.sort(key=lambda v:(v[1].bit_count(),(patch.conflicts[v[0]]&free).bit_count(),patch.conflicts[v[0]].bit_count()))
    # Show both immediate gains and a few exchanges, even when many additions are free.
    first=ranked[:limit]
    if limit>=4 and len(ranked)>limit:
        exchanges=[v for v in ranked if v[1] and v not in first[:limit-2]]
        if exchanges:first=first[:limit-2]+exchanges[:2]+[v for v in first[limit-2:] if v not in exchanges[:2]];first=first[:limit]
    result=[]
    for j,blocked in first:
        new=patch.place(mask,j);available=sum(not(patch.conflicts[k]&new) for k in indices(patch.all&~new))
        result.append([j,list(indices(blocked)),available,patch.conflicts[j].bit_count()])
    return result


class ExchangeEnv:
    action_exhaustive=False

    def __init__(self,row):
        d=row['dimension'];metric=row.get('metric')
        if metric is None:metric=tuple(tuple(int(i==j) for j in range(d)) for i in range(d))
        self.patch=cached_patch(d,tuple(map(tuple,row['points'])),tuple(map(tuple,metric)))
        self.offset=row['fixed'];self.salt=row['salt'];turns=row['remaining'];self.menu=row.get('proposal_menu','native')
        if self.menu not in ('native','place_while_available'):raise ValueError('unknown proposal menu')
        if any(type(v) is not int or v<0 for v in (self.offset,self.salt,turns)):raise ValueError('invalid count, seed or budget')
        current=selection(row['selected'],self.patch);best=selection(row.get('best',row['selected']),self.patch)
        if best.bit_count()<current.bit_count():raise ValueError('incumbent smaller than current state')
        self.state=State(current,best,turns)

    def clone(self):
        child=object.__new__(type(self));child.__dict__=self.__dict__.copy();return child

    def limit_budget(self,turns):
        if type(turns) is not int or turns<0:raise ValueError('invalid turn budget')
        self.state=replace(self.state,remaining=min(turns,self.state.remaining))

    def parse_action(self,text):
        try:
            a=json.loads(text) if isinstance(text,str) else text
            if a=={'action':'STOP'}:return action('STOP')
            if isinstance(a,dict) and set(a)=={'action','id'} and a['action'] in ('PLACE','DROP') and type(a['id']) is int and 0<=a['id']<len(self.patch.points):
                return action(a['action'],a['id'])
        except (TypeError,ValueError):pass
        return None

    def action_dict(self,text):return json.loads(text)

    def is_legal(self,text):
        a=self.parse_action(text)
        if a is None or self.state.terminated or not self.state.remaining:return False
        v=json.loads(a)
        return v['action']=='STOP' or bool(self.state.selected>>v['id']&1)==(v['action']=='DROP')

    def step(self,text):
        s=self.state
        if s.terminated or not s.remaining:raise RuntimeError('episode already ended')
        ok=self.is_legal(text);mask=s.selected;done=False
        if ok:
            a=json.loads(self.parse_action(text))
            if a['action']=='PLACE':mask=self.patch.place(mask,a['id'])
            elif a['action']=='DROP':mask&=~(1<<a['id'])
            else:done=True
        best=mask if mask.bit_count()>s.best.bit_count() else s.best
        self.state=State(mask,best,s.remaining-1,done)
        return mask,best.bit_count()-s.best.bit_count(),done,not done and self.state.remaining==0,self.info(invalid_action=not ok)

    def info(self,**kwargs):
        return dict(objective=self.offset+self.state.selected.bit_count(),best_objective=self.offset+self.state.best.bit_count(),
            reference={'scope':'finite_patch','upper':self.offset+len(self.patch.points)},search_scope='finite_gram_patch',**kwargs)

    def key(self):
        key=self.patch.id,self.offset,self.salt,self.state
        return key if self.menu=='native' else (*key,self.menu)

    def best_solution(self):return dict(patch=self.patch.id,selected=list(indices(self.state.best)),fixed=self.offset)

    def messages(self,candidate_limit=16):
        s=self.state
        payload=dict(selected=list(indices(s.selected)),options=options(self.patch,s.selected,self.salt,min(16,candidate_limit)),
                     size=s.selected.bit_count(),best=s.best.bit_count(),remaining=s.remaining)
        note=' For this search, choose a displayed PLACE even when no immediate gain is possible. The decoder offers STOP only when there is no placement.' if self.menu!='native' else ''
        return [{'role':'system','content':SYSTEM+note},{'role':'user','content':json.dumps(payload,separators=(',',':'))}]

    def candidate_actions(self):
        if self.state.terminated or not self.state.remaining:return []
        places=[action('PLACE',v[0]) for v in options(self.patch,self.state.selected,self.salt,16)]
        if self.menu=='place_while_available':return places or [action('STOP')]
        return places+[action('DROP',i) for i in indices(self.state.selected)]+[action('STOP')]


def environment(row):return ExchangeEnv(row)
