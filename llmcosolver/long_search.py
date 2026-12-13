"""Streaming single-root geometry search. Only pending branches retain environments."""

import random
import time
from bisect import insort
from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np

from .long_menu import pages, prepare, score_batch


@dataclass(slots=True)
class _Branch:
    node: int
    parent: int | None
    depth: int
    env: object
    drops: tuple
    priority: int
    recent: tuple = ()


def run(env, scorer, supply, emit, *, seed, seconds, horizon, expansions, max_nodes,
        k_children, batch_size, context=4096, clock=None, full_root=False):
    """None disables a global limit. The reset root's real turn budget is finite.

    Complete a started scoring batch atomically with respect to deadline checks so
    all scored menus and all their real siblings are present in the stream.
    """
    if horizon < 1 or env.state.remaining != horizon:
        raise ValueError('horizon must equal the fresh root budget')
    if not 1 <= k_children <= 12 or batch_size < 1:
        raise ValueError('invalid branching or batch size')
    if max_nodes is not None and max_nodes < 1:
        raise ValueError('max_nodes must include the root')
    clock = time.monotonic if clock is None else clock
    start = clock()
    deadline = float('inf') if seconds is None else start + seconds
    rng = random.Random(seed)
    calls = batch = max_depth = best_node = 0
    nodes = 1
    witness = [list(row) for row in env.best_solution()]
    best = len(witness)
    active, reserve, shallow, roots = [], [], [], []
    root_pages = []
    root = _Branch(0, None, 0, env, (), 0)
    if not env.state.terminated:
        active.append((0, 0, root))

    while True:
        if clock() >= deadline:
            reason = 'deadline'
            break
        if expansions is not None and calls >= expansions:
            reason = 'expansions'
            break
        if max_nodes is not None and nodes >= max_nodes:
            reason = 'max_nodes'
            break
        if not (root_pages or roots or active or reserve or shallow):
            reason = 'exhausted'
            break

        pending, prompts, menus = [], [], []
        room = float('inf') if max_nodes is None else max_nodes - nodes
        while len(pending) < batch_size and room > 0:
            position = calls + len(pending)
            if expansions is not None and position >= expansions:
                break
            if clock() >= deadline:
                break
            if root_pages:
                branch, base = root, root_base
                metadata, appended = {}, []
            else:
                # Keep a deep lane, explore siblings every eighth slot and
                # occasionally reopen a shallow branch even in a full batch.
                if roots and (not active or position % 8 == 7):
                    source = 'root'
                    _, _, _, branch, action = heappop(roots)
                    branch.env = root_base.clone()
                    branch.env.step(action)
                elif shallow and (position % 128 == 127 or not (active or reserve)):
                    source, branch = 'shallow', shallow.pop()[-1]
                elif reserve and (not active or position % 8 == 7):
                    source, branch = 'reserve', reserve.pop()[-1]
                elif active:
                    source, branch = 'active', active.pop()[-1]
                else:
                    break
                generator_seed, menu_seed = rng.getrandbits(63), rng.getrandbits(63)
                old_size = branch.env.size
                base, metadata = supply(branch.env, branch.drops, generator_seed)
                if base.state != branch.env.state or base.size < old_size:
                    raise ValueError('inventory supply changed the branch state')
                appended = [list(row) for row in base.domain.items[old_size:]]
                page, total = 0, 1
                if full_root and branch is root:
                    root_base = base
                    root_pages = pages(base, menu_seed)
                    total = len(root_pages)
                    if sorted(a for _, moves in root_pages for a in moves) != base.candidate_actions():
                        raise ValueError('root pages must partition the legal mask')
            if root_pages:
                prompt, actions = root_pages[page]
            else:
                prompt, actions = prepare(base, menu_seed)
            count = min(room, k_children, len(actions))
            room -= count
            event = dict(type='expand', node=branch.node, parent=branch.parent,
                         depth=branch.depth, batch=batch, priority=branch.priority,
                         source=source, old_size=old_size, size=base.size, page=page, pages=total,
                         mask=np.packbits(base.mask(), bitorder='little').tobytes().hex(),
                         generator_seed=generator_seed, menu_seed=menu_seed,
                         appended=appended, metadata=metadata, children=[], evicted=[])
            pending.append((event, branch, base, count))
            prompts.append(prompt)
            menus.append(actions)
            if root_pages:
                page += 1
                if page == total:
                    root_pages = []
                    break
        if not pending or clock() >= deadline:
            reason = 'deadline'
            break

        scores = score_batch(scorer, prompts, menus, context)
        for (event, branch, base, count), evidence in zip(pending, scores, strict=True):
            event.update(evidence)
            logits = event['logits']
            order = sorted(range(len(logits)), key=logits.__getitem__, reverse=True)
            depth = branch.depth + 1
            max_depth = max(max_depth, depth)
            previous = best
            continuing = []
            for rank, index in enumerate(order[:count]):
                action = event['actions'][index]
                child = base.clone()
                _, reward, terminal, cut, info = child.step(action)
                if info['invalid_action']:
                    raise ValueError('illegal model menu action')
                if len(child.state.best) > best:
                    best, best_node = len(child.state.best), nodes
                    witness = [list(row) for row in child.best_solution()]
                edge = dict(node=nodes, parent=branch.node, depth=depth, index=index,
                            action=action, reward=reward, terminal=terminal, cut=cut,
                            priority=None, frontier=None)
                event['children'].append(edge)
                if not terminal and not cut:
                    drops = branch.drops
                    if action >= base.size:
                        drops = (*drops, action - base.size)
                    elif action in drops:
                        drops = tuple(i for i in drops if i != action)
                    # Prefer forward edits, then model rank. Depth rewards follow-through
                    # across parents even during a sequence of costly removals.
                    item = child.last_edit
                    penalty = 32 * (item == base.last_edit) + 12 * (item in branch.recent)
                    priority = (4 * depth + 4 * len(child.state.best)
                                + len(child.state.selected) - 2 * rank - penalty)
                    edge['priority'] = priority
                    recent = (*branch.recent[-7:], item)
                    successor = _Branch(nodes, branch.node, depth, child, drops, priority, recent)
                    continuing.append((successor, edge))
                nodes += 1

            # One continuation per parent competes for depth. Retain shallow
            # alternatives separately so reaching the horizon cannot erase them.
            leader = max((b for b, _ in continuing), key=lambda b: b.priority, default=None)
            for b, edge in continuing:
                if full_root and branch is root:
                    # Replay this one edge on demand. A large root then needs only
                    # one inventory and no per-child conflict arrays in memory.
                    b.env = None
                    edge['frontier'] = 'root'
                    heappush(roots, (-b.priority, -logits[edge['index']], b.node, b, edge['action']))
                    continue
                if b is leader:
                    edge['frontier'] = 'active'
                    queue, limit = active, 512
                    insort(queue, (b.priority, -b.node, b))
                elif b.node % 3 == 0:
                    edge['frontier'] = 'shallow'
                    queue, limit = shallow, 256
                    insort(queue, (-b.depth, b.priority, -b.node, b))
                else:
                    edge['frontier'] = 'reserve'
                    queue, limit = reserve, 256
                    insort(queue, (b.priority, -b.node, b))
                if len(queue) > limit:
                    event['evicted'].append(queue.pop(0)[-1].node)
            event.update(order=order, best=best, best_node=best_node,
                         witness=witness if not calls or best > previous else None)
            emit(event)
            calls += 1
        batch += 1

    return dict(calls=calls, nodes=nodes, best=best, best_node=best_node, witness=witness,
                stop_reason=reason, max_depth=max_depth, elapsed_seconds=clock() - start)
