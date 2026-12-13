"""Lossless per-case search evidence, compressed after the timed search finishes."""

from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from fractions import Fraction
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from uuid import uuid4


def json_value(value):
    if is_dataclass(value):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, Fraction):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"cannot archive {type(value).__name__}")


def digest(value):
    return hashlib.sha256(json.dumps(value, default=json_value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def default_trace_directory():
    state = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state"
    return Path(state) / "llmcosolver" / "search-trees"


def private_directory(path):
    path = Path(path)
    if not path.is_dir():
        private_directory(path.parent)
        path.mkdir(mode=0o700, exist_ok=True)
        sync_directory(path.parent)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def private_file(path, *, replace):
    """Publish a complete owner-only file on the destination filesystem."""
    path = Path(path)
    private_directory(path.parent)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
            if replace:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
                temporary.unlink()
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def private_json(path, value, *, replace=True):
    with private_file(path, replace=replace) as handle:
        handle.write((json.dumps(value, indent=2, allow_nan=False, default=json_value) + "\n").encode())


def event_line(record):
    return (json.dumps(record, default=json_value, allow_nan=False, separators=(",", ":")) + "\n").encode()


class SearchTrace:
    def __init__(self, *, archive_path=None, **metadata):
        self.path = Path(archive_path) if archive_path is not None else None
        self.run_id = metadata.get("run_id")
        self.stream = tempfile.SpooledTemporaryFile(max_size=1024 * 1024) if archive_path is not None else None
        self.events = [] if self.stream is None else None
        self.journal = self.archive = None
        self.event_count = 0
        self.best = None
        self.breakthroughs = []
        self.complete = False
        self.previous = {}
        self.started = time.monotonic()
        self.snapshot_seconds = 0.0
        self("header", format="search-trace.v1", **metadata)

    def __call__(self, event, **data):
        record = dict(event=event, elapsed=time.monotonic()-self.started, **data)
        if self.stream is None:
            self.events.append(record)
        else:
            self.stream.write(event_line(record))
        self.event_count += 1
        if event == "tree" and self.best is None:
            self.best = data["nodes"][0]["info"]["best_objective"]
        elif (event == "transition" and self.best is not None and not data["info"]["invalid_action"]
              and data["info"]["best_objective"] > self.best):
            self.best = data["info"]["best_objective"]
            self.breakthroughs.append(dict(call=data["call"], node=data["child"], objective=self.best))
            if self.stream is not None:
                self.checkpoint()
        elif event == "search_end":
            self.complete = True
        if self.journal is not None and event in ("expansion_end", "search_end"):
            self.stream.flush()

    def checkpoint(self):
        """Once a new incumbent exists, leave its enclosing stream recoverable on a hard kill."""
        if self.journal is None:
            journal = self.path.with_name(f"{self.run_id or uuid4().hex}.partial.jsonl")
            self.stream.seek(0)
            with private_file(journal, replace=False) as handle:
                shutil.copyfileobj(self.stream, handle)
            self.journal = journal
            writer = journal.open("a+b")
            self.stream.close()
            self.stream = writer
        else:
            self.stream.flush()
            os.fsync(self.stream.fileno())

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
        while True:
            try:
                with private_file(path, replace=False) as raw:
                    with gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=1, mtime=0) as handle:
                        if self.stream is None:
                            for event in self.events:
                                handle.write(event_line(event))
                        else:
                            self.stream.seek(0)
                            shutil.copyfileobj(self.stream, handle)
                    size = raw.tell()
                    raw.seek(0)
                    checksum = hashlib.file_digest(raw, "sha256").hexdigest()
                break
            except FileExistsError as error:
                if error.filename2 != str(path):
                    raise
                path = path.with_name(f"{uuid4().hex}.jsonl.gz")
        return dict(path=str(path), sha256=checksum, events=self.event_count, bytes=size,
                    snapshot_seconds=self.snapshot_seconds, complete=self.complete, breakthroughs=self.breakthroughs)


@contextmanager
def capture_search(directory, policy, *, case, completed_round=None, retain_all=False, filename=None, **metadata):
    """Capture one actual search, including backend events and interrupted improvements."""
    run_id = uuid4().hex
    if not filename or Path(filename).name != filename:
        filename = f"{run_id}.jsonl.gz"
    path = Path(directory).absolute() / filename
    cfg = getattr(policy, "cfg", {})
    root_hash = digest(case["root"])
    trace = SearchTrace(archive_path=path, run_id=run_id, started_at=time.time(), case=case, root_sha256=root_hash,
                        policy=f"{type(policy).__module__}.{type(policy).__qualname__}",
                        rollout={k: cfg[k] for k in ("model", "model_revision", "context", "new_tokens", "candidate_limit") if k in cfg},
                        policy_version=getattr(policy, "version", None), base_model_sha256=getattr(policy, "base_model_sha256", None),
                        adapter_sha256=getattr(policy, "adapter_sha256", None), completed_round=completed_round, **metadata)
    missing = object()
    previous = getattr(policy, "trace", missing)
    attach = previous is not missing or hasattr(policy, "__dict__")
    if attach:
        if callable(previous):
            def backend_trace(event, **data):
                previous(event, **data)
                trace(event, **data)
            policy.trace = backend_trace
        else:
            policy.trace = trace
    failure = None
    try:
        yield trace
    except BaseException as error:
        failure = error
        try:
            trace("error", type=type(error).__name__, message=str(error))
        except Exception as write_error:
            error.add_note(f"Could not append the trace error event: {write_error}")
        raise
    finally:
        if attach:
            if previous is missing:
                del policy.trace
            else:
                policy.trace = previous
        try:
            if retain_all or trace.breakthroughs or failure is not None:
                archive = trace.save(path)
                index = path.with_name(f"{run_id}.index.json")
                private_json(index, dict(run_id=run_id, case_id=case["id"], root_sha256=root_hash, trace=archive), replace=False)
                trace.archive = dict(**archive, index=str(index))
                if failure is not None:
                    failure.add_note(f"Partial search evidence: {index}")
                if trace.journal is not None:
                    trace.journal.unlink()
                    sync_directory(path.parent)
        except Exception as save_error:
            if failure is None:
                raise
            failure.add_note(f"Could not finalize search evidence: {save_error}; journal: {trace.journal}")
        finally:
            trace.stream.close()
            trace.previous.clear()
