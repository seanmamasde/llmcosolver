"""Streaming exact repair records; replay data is imitation-only."""

import gzip
import json
import re
from pathlib import Path

from extremal import ConstructionEnv, Pool


def repair_record(pool, initial, target, *, horizon=192, split="train"):
    """Build exact IL for any hereditary Pool from a verified improving witness."""
    initial, target = tuple(sorted(initial)), tuple(sorted(target))
    if (
        not pool.feasible(initial)
        or not pool.feasible(target)
        or len(target) <= len(initial)
    ):
        raise ValueError("a strictly improving feasible witness is required")
    if len(set(initial) ^ set(target)) > horizon:
        raise ValueError("repair exceeds horizon")
    env = ConstructionEnv(pool, horizon=horizon)
    env.reset(options={"selected": initial})
    actions = [env.size + i for i in sorted(set(initial) - set(target))] + sorted(
        set(target) - set(initial)
    )
    moves = []
    for action in actions:
        before = env.state
        *_, info = env.step(action)
        if info["invalid_action"]:
            raise AssertionError("verified repair became invalid")
        moves.append(
            {
                "selected": list(before.selected),
                "remaining": before.remaining,
                "action": env.action_dict(action),
                "encoded_action": action,
            }
        )
    return {
        "schema": "extremal.repair.v1",
        "pool_id": pool.identifier,
        "family_id": pool.family,
        "split": split,
        "initial": list(initial),
        "target": list(target),
        "target_size": len(target),
        "horizon": horizon,
        "moves": moves,
        "target_status": "matches_pool_upper_bound"
        if len(target) == pool.reference.upper
        else "verified_feasible",
        "reference": pool.reference.as_dict(),
        "on_policy": False,
    }


def records(directory, split=None):
    for path in sorted((Path(directory) / "shards").glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as handle:
            for line in handle:
                row = json.loads(line)
                if split is None or row["split"] == split:
                    yield row


def load_pool(directory, identifier):
    if not re.fullmatch("[0-9a-f]{64}", identifier):
        raise ValueError("invalid pool identifier")
    with gzip.open(Path(directory) / "pools" / f"{identifier}.json.gz", "rt") as handle:
        pool = Pool.from_spec(json.load(handle))
    return pool


def replay(pool, row):
    if row.get("schema") != "extremal.repair.v1" or row.get("on_policy") is not False:
        raise ValueError("expected an off-policy repair record")
    if len(row["target"]) <= len(row["initial"]):
        raise ValueError("expert repair must strictly improve cardinality")
    if not pool.feasible(row["target"]):
        raise ValueError("infeasible or malformed target IDs")
    if row["target_status"] not in {"verified_feasible", "matches_pool_upper_bound"}:
        raise ValueError("unsupported target status")
    if row["pool_id"] != pool.identifier or row["family_id"] != pool.family:
        raise ValueError("pool/family identity mismatch")
    if row["target_size"] != len(row["target"]):
        raise ValueError("target cardinality mismatch")
    if (
        row["target_status"] == "matches_pool_upper_bound"
        and row["target_size"] != pool.reference.upper
    ):
        raise ValueError("unjustified optimum label")
    env = ConstructionEnv(pool, horizon=row["horizon"])
    env.reset(options={"selected": row["initial"]})
    for move in row["moves"]:
        if (
            list(env.state.selected) != move["selected"]
            or env.state.remaining != move["remaining"]
        ):
            raise ValueError("trajectory state/budget mismatch")
        action = env.parse_action(json.dumps(move["action"]))
        if type(move["encoded_action"]) is not int or action != move["encoded_action"]:
            raise ValueError("action encoding mismatch")
        before = env.clone()
        _, reward, _, _, info = env.step(action)
        if info["invalid_action"]:
            raise ValueError("invalid expert action")
        if "reward" in move and move["reward"] != reward:
            raise ValueError("trajectory reward mismatch")
        yield before, move["action"]
    if list(env.state.selected) != row["target"] or not pool.problem.verify(
        pool.decode(row["target"])
    ):
        raise ValueError("final witness mismatch")


def expert_examples(tokenizer, pool, row):
    from .learning import encode_teacher

    # Materialize/replay first so malformed final records cannot yield partial training data.
    states = list(replay(pool, row))
    return [
        encode_teacher(
            tokenizer, env.messages(), json.dumps(action, separators=(",", ":"))
        )
        for env, action in states
    ]


def validate(directory, limit=None):
    directory = Path(directory)
    if not (directory / "shards").is_dir():
        from extremal import load_witnesses

        paths = sorted(
            p
            for p in directory.glob("*.jsonl*")
            if p.name.endswith((".jsonl", ".jsonl.gz"))
        )
        if not paths:
            raise ValueError("expected repair shards or primary witness streams")
        opener = gzip.open if paths[0].name.endswith(".gz") else open
        with opener(paths[0], "rt") as handle:
            header = json.loads(next(line for line in handle if line.strip()))
        name = header.get("problem")
        if not name:
            raise ValueError("primary stream lacks its problem name")
        count = 0
        for row in load_witnesses(name, directory, verify=True):
            count += 1
            if limit is not None and count >= limit:
                break
        return {
            "records_verified": count,
            "schema": "extremal.witness.v1",
            "exact": True,
        }
    pools = {}
    count = actions = 0
    families = {}
    manifest = Path(directory) / "manifest.json"
    expected = (
        json.loads(manifest.read_text()).get("split_families", {})
        if manifest.exists()
        else {}
    )
    for row in records(directory):
        ident = row["pool_id"]
        if ident not in pools:
            if len(pools) >= 4:
                pools.clear()
            pools[ident] = load_pool(directory, ident)
        family = row["family_id"]
        split = row["split"]
        if expected and expected.get(family) != split:
            raise ValueError("split differs from dataset lineage manifest")
        if families.setdefault(family, split) != split:
            raise ValueError("construction family crosses splits")
        actions += len(list(replay(pools[ident], row)))
        count += 1
        if limit is not None and count >= limit:
            break
    if not count:
        raise ValueError("no repair records found")
    return {
        "records_verified": count,
        "actions_replayed": actions,
        "family_splits": families,
        "exact": True,
    }


def cycling_records(directory, position=0):
    """Deterministic cursor over an immutable training split, without caching rows."""
    total = sum(1 for _ in records(directory, "train"))
    if not total:
        raise ValueError("dataset has no training records")
    skip = position % total
    while True:
        for index, row in enumerate(records(directory, "train")):
            if skip:
                skip -= 1
                continue
            yield position, row
            position += 1
