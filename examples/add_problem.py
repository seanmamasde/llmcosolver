"""A new hereditary problem needs no changes to search or training code."""

import json
from extremal import Problem, Reference, Pool, ConstructionEnv, register
from llmcosolver import RandomPolicy, SearchConfig, search


@register("sidon_demo")
class Sidon(Problem):
    hereditary = True

    def __init__(self, n):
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
        sums = [a + b for i, a in enumerate(values) for b in values[i:]]
        return len(set(sums)) == len(sums)

    def objective(self, values):
        return len(values)

    @property
    def reference(self):
        return Reference(1, self.n, "elementary_upper_bound", "subset of1..n")


if __name__ == "__main__":
    problem = Sidon(20)
    env = ConstructionEnv(Pool(problem, range(1, 21), family="sidon_demo"), horizon=32)
    env.reset(seed=17)
    result = search(
        env, RandomPolicy(), SearchConfig(horizon=32, lookahead=8, expansions=32)
    )
    assert problem.verify(result.solution)
    print(result.summary())
