"""Path-local repair status shared by honest policy rollouts and tree evaluation."""

import hashlib


def observe(env, history):
    """History uses exact canonical keys; hashes are display identifiers only."""
    hook = getattr(env, "planning_info", None)
    value = hook() if hook is not None else None
    if value is None:
        return {}, history, None
    value = dict(value)
    key = value.pop("geometry_key")
    previous = history.get(key) if key is not None else None
    value.update(geometry_id=hashlib.sha256(key).hexdigest() if key is not None else None,
                 geometry_seen=previous is not None if key is not None else None,
                 no_progress_return=bool(previous is not None and
                     value["best_size"] <= previous[0] and env.state.remaining < previous[1]))
    if key is not None and (previous is None or value["best_size"] > previous[0]):
        history = {**history, key: (value["best_size"], env.state.remaining)}
    return value, history, key


def set_context(env, status, *, remaining, budget_kind, attempt=0, incumbent=None):
    if not status:
        return None
    context = {**status, "inference_budget_kind":budget_kind,
               "inference_calls_remaining":remaining, "continuation_attempt":attempt}
    if incumbent is not None:
        context["search_best_size"] = incumbent
        upper = status["certified_upper_bound"]
        context["proven_optimum"] = upper is not None and incumbent >= upper
        context["next_goal"] = (None if context["proven_optimum"] else
                                max(status["next_goal"] or incumbent+1, incumbent+1))
        if context["next_goal"] is not None and upper is not None:
            context["next_goal"] = min(context["next_goal"], upper)
    env.set_planning_context(context)
    return context
