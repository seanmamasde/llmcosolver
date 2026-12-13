"""Compress one supplied AP-free integer set with a joint block/primitive repair tree."""

import argparse
import json
from dataclasses import fields, replace
from pathlib import Path

from .block_search import Budget, solve
from .supplied import supplied_case


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSON list or an object with a root list",
    )
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New exact witness, charged edits and tree trace",
    )
    p.add_argument("--base", type=Path)
    p.add_argument("--adapter", type=Path)
    control = p.add_mutually_exclusive_group()
    control.add_argument(
        "--geometry-only",
        action="store_true",
        help="Deterministic geometry scoring in the tree",
    )
    control.add_argument(
        "--control-walk",
        action="store_true",
        help="Run the non-tree displacement-and-closure walk with the same legal menu and budgets",
    )
    p.add_argument("--primitive-only", action="store_true")
    engine = p.add_mutually_exclusive_group()
    engine.add_argument(
        "--shared-search",
        action="store_true",
        help="Use the common TreeSearch engine and save every event, including unsuccessful searches",
    )
    engine.add_argument(
        "--profile-tree",
        action="store_true",
        help="Run the historical block-menu search profile even for a reconstruction mode",
    )
    p.add_argument(
        "--trace-dir",
        type=Path,
        help="Directory for native shared-engine traces; defaults to search-trees beside the result",
    )
    p.add_argument(
        "--lookahead",
        type=int,
        help="Shared engine focus span in primitive edits (16 for reconstruction, 5 for the original menu)",
    )
    p.add_argument(
        "--path-edits",
        type=int,
        help="Shared engine path-local physical-edit cap (defaults to the aggregate edit cap)",
    )
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--closure-guided",
        action="store_true",
        help="Prioritize an improving exact-k child or legal one-step refill, logging the source of priority",
    )
    modes.add_argument(
        "--reconstruct",
        action="store_true",
        help="Offer an improving remove/seat followed by the already verified insertion, charging both legs",
    )
    for field in fields(Budget):
        p.add_argument(
            "--" + field.name.replace("_", "-"), type=int, default=field.default
        )
    modes.add_argument(
        "--edge-rebuild",
        action="store_true",
        help="Also try fully charged removals of two boundary/blocking points followed by two checked inserts",
    )
    modes.add_argument(
        "--reconstruct-policy",
        action="store_true",
        help="Use identical refill actions with ordinary LM/geometry scores, without closure priority",
    )
    args = p.parse_args()
    if args.output.exists():
        p.error("output exists")
    mode = next(
        (
            name
            for enabled, name in (
                (args.edge_rebuild, "edge_rebuild"),
                (args.reconstruct, "reconstruct"),
                (args.reconstruct_policy, "reconstruct_model"),
                (args.closure_guided, "closure"),
            )
            if enabled
        ),
        "ordinary",
    )
    shared = args.shared_search or (
        mode != "ordinary" and not args.profile_tree and not args.control_walk
    )
    if shared and (args.primitive_only or args.control_walk):
        p.error("the shared supplied-set tree requires its block/primitive menu")
    if not shared and args.trace_dir is not None:
        p.error("--trace-dir requires the shared engine")
    if args.path_edits is not None and not (shared or args.control_walk):
        p.error("--path-edits requires the shared tree or the non-tree walk")
    if args.control_walk and (args.profile_tree or args.primitive_only):
        p.error(
            "the control walk requires its block/primitive menu and its own traversal"
        )
    case = supplied_case(args.input)
    if args.geometry_only or args.control_walk:
        if args.base or args.adapter:
            p.error("a deterministic control cannot take model paths")
        scorer = None
        adapter_sha = None
    else:
        if not (args.base and args.adapter):
            p.error("provide local base and adapter paths")
        from .block_lm import BlockPolicy
        from .width_lm import load, sha

        model, tok = load(str(args.base), str(args.adapter))
        model.eval()
        scorer = BlockPolicy(model, tok)
        adapter_sha = sha(args.adapter / "adapter_model.safetensors")
    b = Budget(**{f.name: getattr(args, f.name) for f in fields(Budget)})
    if shared:
        import hashlib

        from .shared_reconstruction import shared_from_set

        r = shared_from_set(
            case,
            b,
            scorer=scorer,
            adapter_sha256=adapter_sha,
            adapter_path=args.adapter,
            base_path=args.base,
            mode=mode,
            trace_dir=args.trace_dir or args.output.parent / "search-trees",
            input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
            lookahead=args.lookahead,
            path_edits=args.path_edits,
        )
    else:
        from .full_tree import full_tree

        if args.control_walk:
            from .block_search import candidate_menu
            from .edge_reconstruction import edge_menu
            from .refill_actions import refill_menu
            from .repair_control import displacement_walk

            menu = {
                "edge_rebuild": edge_menu,
                "reconstruct": refill_menu,
                "reconstruct_model": refill_menu,
            }.get(mode, candidate_menu)
            # The shared engine bounds a path by physical edits and calls. Give its walk comparator both budgets.
            r = displacement_walk(
                case, replace(b, depth=b.expansions), menu, path_edits=args.path_edits
            )
            if menu is not candidate_menu:
                r["menu_protocol"] = (
                    "edge-rebuild-v1" if menu is edge_menu else "exact-refill-v1"
                )
            arm = "non-tree"
        else:
            guided = (mode == "closure") if mode in ("closure", "ordinary") else mode
            r = solve(
                [case],
                b,
                scorer=scorer.scores if scorer is not None else None,
                primitive_only=args.primitive_only,
                closure_guided=guided,
            )[0]
            arm = "geometry-tree" if args.geometry_only else "model-tree"
        r["full_tree"] = full_tree(
            r,
            adapter=None if args.adapter is None else str(args.adapter),
            adapter_sha256=adapter_sha,
            primitive_only=args.primitive_only,
            arm=arm,
        )
    r["adapter_sha256"] = adapter_sha
    with args.output.open("x") as f:
        json.dump(r, f)
        f.write("\n")
    print(
        json.dumps(
            {
                k: r[k]
                for k in (
                    "k",
                    "initial",
                    "width",
                    "gain",
                    "primitive_credits",
                    "sha256",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
