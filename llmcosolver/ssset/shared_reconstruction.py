"""Run fixed-k reconstruction through the common TreeSearch engine and its native event journal."""

from functools import lru_cache
from pathlib import Path

from ..api import SearchConfig
from ..search_trace import capture_search, digest
from .block_search import Budget, candidate_menu
from .closure_selection import closure_priorities
from .edge_reconstruction import edge_menu, edge_tape
from .full_tree import geometry_tape
from .refill_actions import refill_menu, refill_tape
from .shared_width import MENU_LIMITS, WidthEnv, WidthPolicy, affordable_letters
from .width_search import width


class ReconstructionEnv(WidthEnv):
    def __init__(self, root):
        super().__init__(
            root["input"],
            root["horizon"],
            root["credits"],
            root["menu_limits"],
            input_sha256=root.get("input_sha256"),
        )
        mode = root["decoder_mode"]
        if mode not in (
            "ordinary",
            "closure",
            "reconstruct",
            "reconstruct_model",
            "edge_rebuild",
        ):
            raise ValueError(f"unknown reconstruction mode {mode}")
        self.mode = mode
        self.screen_budget = Budget(**root["menu_limits"])
        decoder = (
            edge_menu
            if mode == "edge_rebuild"
            else refill_menu
            if mode.startswith("reconstruct")
            else candidate_menu
        )
        start, limits = self.root, self.screen_budget

        @lru_cache(maxsize=128)
        def menu(points):
            return decoder(start, points, limits)

        self._menu = menu

    def score_menu(self, moves, strategy, logits, seed, count, path_left, total_left):
        scores, offered, extra = super().score_menu(
            moves, strategy, logits, seed, count, path_left, total_left
        )
        if not scores or self.mode in ("ordinary", "reconstruct_model"):
            return scores, offered, extra
        enhanced, origins = closure_priorities(
            self.root, self.state.points, self.state.best, moves, scores
        )
        offered = affordable_letters(moves, enhanced, count, path_left, total_left)
        return (
            enhanced,
            offered,
            {
                "original_scores": scores,
                "score_origins": origins,
                "physical_incumbent_width": width(self.state.best),
            },
        )


def environment_from_root(root):
    return ReconstructionEnv(root)


def shared_from_set(
    case,
    budget,
    *,
    scorer=None,
    adapter_sha256=None,
    adapter_path=None,
    base_path=None,
    mode="reconstruct_model",
    seed=0,
    trace_dir,
    input_sha256=None,
    lookahead=None,
    path_edits=None,
):
    """The generic engine owns visits, transpositions and backups. This domain supplies only state and choices."""
    horizon = budget.credits if path_edits is None else path_edits
    if lookahead is None:
        lookahead = 16 if mode in ('reconstruct', 'reconstruct_model', 'edge_rebuild') else 5
    spec = {
        "input": {"root": list(case["root"])},
        "input_sha256": input_sha256,
        "horizon": horizon,
        "credits": budget.credits,
        "menu_limits": {k: getattr(budget, k) for k in MENU_LIMITS},
        "decoder_mode": mode,
    }
    env = environment_from_root(spec)
    strategy = "block-menu-v1" if scorer is not None else "greedy"
    policy = WidthPolicy(strategy, scorer=scorer)
    if scorer is not None:
        policy.adapter_sha256 = adapter_sha256
    cfg = SearchConfig(
        horizon=horizon,
        lookahead=lookahead,
        expansions=budget.expansions,
        children=budget.branch,
        max_nodes=1 + budget.expansions * budget.branch,
        resamples=1,
        overgenerate=1,
        force_kinds=(),
    )
    metadata = (
        {
            "decoder": strategy,
            "adapter_path": str(adapter_path),
            "model": str(base_path),
        }
        if scorer is not None
        else {"baseline": strategy}
    )
    with capture_search(
        Path(trace_dir),
        policy,
        case={"id": case.get("id", digest(spec)), "root": spec},
        retain_all=True,
        environment_factory="llmcosolver.ssset.shared_reconstruction:environment_from_root",
        root_loader="row",
        action_protocol=mode,
        **metadata,
    ) as journal:
        result, report = policy.search(env, cfg, seed=seed, trace=journal)
    # Lossless integer-screen tapes supplement the native token, transition and rejection evidence.
    screens = []
    seen = set()
    for n in result.nodes:
        s = n.env.state.points
        if not n.attempts or s in seen:
            continue
        seen.add(s)
        details = geometry_tape(env.root, s, env.screen_budget)
        if mode == "edge_rebuild":
            details["extension"] = edge_tape(env.root, s, env.screen_budget)
        elif mode.startswith("reconstruct"):
            details["extension"] = refill_tape(env.root, s, env.screen_budget)
        screens.append({"state": s, "full_screen": details})
    return {
        **report,
        "best": result.solution,
        "width": report["best_width"],
        "gain": report["width_gain"],
        "initial": env.initial_width,
        "root": list(env.root),
        "sha256": report["coordinate_sha256"],
        "trace_archive": journal.archive,
        "screen_tapes": screens,
        "arm": strategy,
        "seed": seed,
        "model": None if scorer is None else str(base_path),
        "adapter": None if scorer is None else str(adapter_path),
        "adapter_sha256": adapter_sha256,
        "action_protocol": mode,
        "shared_engine": "llmcosolver.search.TreeSearch",
        "primitive_credits": report["primitive_edits"],
    }
