"""Replay the training-only Gram archive and compare every serialized SFT row."""

from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path

from llmcosolver.kissing_gram import environment
from llmcosolver.search_probes import digest


def records(path):
    with gzip.open(path, "rt") as stream:
        yield from map(json.loads, stream)


def verify(directory):
    classes = {}
    counts = {}
    for split, dimensions in (("train", {1, 2, 3}), ("validation", {4})):
        expected = Counter()
        classes[split] = set()
        episodes = 0
        for episode in records(directory / f"{split}_trajectories.jsonl.gz"):
            root = episode["root"]
            if set(root) != {"parameters", "points", "remaining", "salt", "capacity"} or (
                set(root["parameters"]) != {"dimension"} or root["parameters"]["dimension"] not in dimensions
            ):
                raise ValueError(f"unexpected {split} root")
            env = environment(root)
            if root["points"]:
                classes[split].add(episode["root_geometry"])
            if episode["id"] != digest([root, episode["actions"]]) or not env.problem.verify(env.best_solution()):
                raise ValueError("invalid episode identity or initial state")
            for action in episode["actions"]:
                if env.parse_action(action) != action or not env.is_legal(action):
                    raise ValueError("invalid teacher action")
                messages = [*env.messages(), {"role": "assistant", "content": action}]
                row = {**root, "points": env.state.points, "best": env.state.best, "remaining": env.state.remaining,
                       "messages": messages, "example_id": digest([messages]), "action": json.loads(action)}
                expected[digest({**row, "kind": row["action"]["action"]})] += 1
                env.step(action)
            if not (env.state.terminated and env.problem.verify(env.best_solution()) and
                    len(env.state.points) == episode["target_size"] == env.problem.reference.optimal):
                raise ValueError("teacher did not reach the published optimum")
            episodes += 1
        if not expected or expected != Counter(digest(row) for row in records(directory / f"{split}.jsonl.gz")):
            raise ValueError(f"{split} SFT rows differ from exact replay")
        counts[split] = {"trajectories": episodes, "actions": expected.total()}
    if classes["train"] & classes["validation"]:
        raise ValueError("nonempty root geometry shared across splits")
    return counts


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(verify(parser.parse_args().directory)))
