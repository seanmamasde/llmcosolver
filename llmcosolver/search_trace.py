"""Lossless per-case search evidence, compressed after the timed search finishes."""

from dataclasses import asdict, is_dataclass
import gzip
import json
from pathlib import Path
import time


def json_value(value):
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"cannot archive {type(value).__name__}")


class SearchTrace:
    def __init__(self, **metadata):
        self.events = []
        self.previous = {}
        self.started = time.monotonic()
        self.snapshot_seconds = 0.0
        self("header", format="search-trace.v1", **metadata)

    def __call__(self, event, **data):
        self.events.append(dict(event=event, elapsed=time.monotonic()-self.started, **data))

    def snapshot(self, nodes):
        """New states and changed tree fields reconstruct every post-backup tree."""
        start = time.monotonic()
        index = {n: i for i, n in enumerate(nodes)}
        changes = []
        for i, node in enumerate(nodes):
            values = {key: getattr(node, key) for key in (
                "depth", "visits", "attempts", "own", "prefix", "continuation", "credit",
                "invalid", "terminal", "exhausted", "advantage", "imitation_weight", "sample_count", "proposal",
                "local_calls", "training_credit", "comparison_calls", "advantage_ready", "planning")}
            values.update(parent=index.get(node.parent), canonical=index.get(node.canonical),
                          children=[index[c] for c in node.children], return_history=list(node.return_history))
            previous = self.previous.get(i, {})
            delta = {key: value for key, value in values.items() if key not in previous or previous[key] != value}
            if i not in self.previous:
                delta.update(state=node.env.state, info=node.env.info(), environment_key=node.env.key())
            if delta:
                changes.append(dict(id=i, **delta))
            self.previous[i] = values
        self("tree", nodes=changes)
        self.snapshot_seconds += time.monotonic()-start

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix+".pending")
        with gzip.open(temporary, "xt", compresslevel=1, encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(event, default=json_value, allow_nan=False, separators=(",", ":"))+"\n")
        temporary.replace(path)
        return dict(path=str(path), events=len(self.events), bytes=path.stat().st_size,
                    snapshot_seconds=self.snapshot_seconds)
