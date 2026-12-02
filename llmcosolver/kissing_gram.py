"""Kissing-number construction and repair with exact basis-Gram-column actions."""
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
from random import Random

from extremal import get_problem
from extremal.problems.kissing_number.frame import frame, point


SYSTEM = ('Build a kissing configuration. Its Gram matrix has diagonal 1, rank at most d, is positive '
          'semidefinite and each off-diagonal dot product is at most 1/2. A point [q,p1,...,pd] '
          'lists its inner products p_i/q against the basis B. twice_basis_gram is 2*Gram(B). '
          'The basis is a coordinate chart. ADD one unit point or REMOVE one present point by its '
          'Gram column: {"action":"ADD","p":[...]} or {"action":"REMOVE","p":[...]}. '
          'Any exact rational unit column with q<=65536 is accepted when compatible. '
          'The finite add menu is a hint. In add entries the number counts menu directions still '
          'available after the addition. In present entries it counts other directions reopened '
          'by that removal. STOP ends a branch. Each action costs one turn. Reply with one JSON object.')


@dataclass(frozen=True)
class State:
    points: tuple
    best: tuple
    remaining: int
    terminated: bool = False


def packed(kind, v=None):
    return json.dumps({'action':kind,**({'p':v} if v is not None else {})},separators=(',',':'))


@lru_cache(maxsize=4096)
def ordering(d, salt):
    f=frame(d)
    order=list(range(len(f.shell)));Random(salt).shuffle(order)
    return order


class KissingGramEnv:
    action_exhaustive=False

    def __init__(self,row):
        self.problem=get_problem('kissing_number',**row['parameters'])
        self.global_reference=self.problem.reference
        self.frame=frame(self.problem.dimension)
        self.salt=row['salt']; self.capacity=row['capacity']
        if type(self.salt) is not int or type(self.capacity) is not int or not 1<=self.capacity<=96:
            raise ValueError('invalid capacity or presentation seed')
        turns=row['remaining']
        if type(turns) is not int or not 0<=turns<=1024: raise ValueError('invalid charged budget')
        self.state=State(self.checked(row['points']),self.checked(row.get('best',row['points'])),turns)
        if len(self.state.best)<len(self.state.points): raise ValueError('incumbent smaller than start')

    def checked(self,values):
        if not isinstance(values,(list,tuple)) or len(values)>self.capacity: raise ValueError('invalid point list')
        points=tuple(sorted(point(x,self.frame.dimension) for x in values))
        if any(not self.frame.unit(v) or any(not self.frame.compatible(v,w) for w in points[:i]) for i,v in enumerate(points)):
            raise ValueError('infeasible Gram configuration')
        return points

    def parse_action(self,text):
        try:
            a=json.loads(text) if isinstance(text,str) else text
            if not isinstance(a,dict): return None
            if a=={'action':'STOP'}: return packed('STOP')
            if set(a)=={'action','p'} and a['action'] in ('ADD','REMOVE'):
                return packed(a['action'],point(a['p'],self.frame.dimension))
        except (TypeError,ValueError,OverflowError): pass
        return None

    def action_dict(self,action):
        return json.loads(action)

    def is_legal(self,action):
        s=self.state; a=self.parse_action(action)
        if a is None or s.terminated or not s.remaining: return False
        a=json.loads(a);kind=a['action']
        if kind=='STOP':return True
        v=tuple(a['p'])
        if kind=='REMOVE':return v in s.points
        return len(s.points)<self.capacity and self.frame.unit(v) and all(self.frame.compatible(v,w) for w in s.points)

    def step(self,action):
        s=self.state
        if s.terminated or not s.remaining: raise RuntimeError('episode ended')
        valid=self.is_legal(action);points=s.points;done=False
        if valid:
            a=json.loads(self.parse_action(action));kind=a['action']
            if kind=='STOP':done=True
            elif kind=='ADD':points=tuple(sorted((*points,tuple(a['p']))))
            else:points=tuple(p for p in points if p!=tuple(a['p']))
        best=points if len(points)>len(s.best) else s.best
        self.state=State(points,best,s.remaining-1,done)
        return self.observation(),len(best)-len(s.best),done,not done and not self.state.remaining,self.info(invalid_action=not valid)

    def clone(self):
        clone=object.__new__(type(self));clone.__dict__=self.__dict__.copy();return clone

    def limit_budget(self,turns):
        if type(turns) is not int or turns<0:raise ValueError('invalid turn limit')
        self.state=replace(self.state,remaining=min(turns,self.state.remaining))

    def key(self):
        return self.frame.dimension,self.capacity,self.salt,self.state

    def best_solution(self):
        return {'gram':self.frame.gram(self.state.best)}

    def info(self,**extra):
        ref=self.global_reference.as_dict()
        return dict(objective=len(self.state.points),best_objective=len(self.state.best),reference=ref,
                    problem_reference=ref,search_scope='rational_basis_gram',**extra)

    def menu(self,limit):
        return menu(self.frame.dimension,self.salt,self.state.points,self.capacity,limit)

    def candidate_actions(self):
        if self.state.terminated or not self.state.remaining:return []
        adds,present=self.menu(16)
        return [packed('ADD',v) for v,_ in adds]+[packed('REMOVE',v) for v,_ in present]+[packed('STOP')]

    def observation(self):
        return self.state.points

    def messages(self,candidate_limit=16):
        adds,present=self.menu(min(16,candidate_limit))
        ref=self.global_reference
        return [{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(dict(d=self.frame.dimension,
            twice_basis_gram=self.frame.twice_basis_gram,present=present,add=adds,remaining=self.state.remaining,
            size=len(present),best=len(self.state.best),goal=ref.optimal or ref.lower+1,capacity=self.capacity),separators=(',',':'))}]


@lru_cache(maxsize=8192)
def menu(d,salt,points,capacity,limit):
    f=frame(d);available,unique=f.choices(points)
    # Stable per-episode order prevents insertion order from exposing the teacher's last point.
    present=sorted(points,key=lambda v:hashlib.blake2s(str((salt,v)).encode(),digest_size=8).digest())
    removes=[(v,(unique&f.conflicts(v)).bit_count()-int(v in f.index)) for v in present]
    adds=[]
    if len(points)<capacity and limit:
        for i in ordering(d,salt):
            if available>>i & 1:
                v=f.shell[i];adds.append((v,(available & ~f.conflicts(v)).bit_count()))
        extra = {(v[0],*(-x for x in v[1:])) for v in present}
        for i,v in enumerate(present):
            extra.add(f.reflect(v,present[(i+1)%len(present)]))
        for v in sorted(extra-{None}):
            if v not in f.index and all(f.compatible(v,w) for w in points):
                adds.append((v,(available & ~f.conflicts(v)).bit_count()))
        adds.sort(key=lambda item:-item[1])
    return adds[:limit],removes


def environment(row):
    return KissingGramEnv(row)
