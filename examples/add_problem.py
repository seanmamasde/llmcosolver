"""A new hereditary problem needs no changes to search or training code."""

import json
from extremal import Problem, Reference, Pool, ConstructionEnv, register
from llmcosolver import RandomPolicy, SearchConfig, search


@register("sidon_demo")
class Sidon(Problem):
    hereditary = True

    def __init__(self, n):
        if type(n) is not int or n < 1:
            raise ValueError("n must be a positive integer")
        self.n = n

    def parameters(self):
        return {"n": self.n}

    def parse(self, text):
        try:
            return json.loads(text)
        except (TypeError, ValueError):
            return None

    def verify(self, values):
        if not isinstance(values, (list, tuple)) or any(
            type(x) is not int or not 1 <= x <= self.n for x in values
        ):
            return False
        if len(set(values)) != len(values):
            return False
        seen = set()
        for i, a in enumerate(values):
            for b in values[i:]:
                if a + b in seen:
                    return False
                seen.add(a + b)
        return True

    def objective(self, values):
        return len(values)

    @property
    def reference(self):
        return Reference(1, self.n, "elementary_upper_bound", "subset of 1..n")


def make_environment(*, seed, horizon, n=20):
    pool = Pool(Sidon(n), range(1, n + 1), family="sidon_demo")
    env = ConstructionEnv(pool, horizon=horizon)
    env.reset(seed=seed)
    return env


if __name__ == "__main__":
    env = make_environment(seed=17, horizon=32)
    problem = env.domain.problem
    result = search(
        env, RandomPolicy(), SearchConfig(horizon=32, lookahead=8, expansions=32)
    )
    assert problem.verify(result.solution)
    print(result.summary())
