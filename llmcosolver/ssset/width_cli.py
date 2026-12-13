"""Shrink one supplied AP-free integer set while preserving its cardinality."""

import argparse
import json
from pathlib import Path

from .supplied import supplied_case
from .width_control import closure_scores
from .width_search import solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSON list of integer coordinates or object with a root list",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New JSON result including coordinates, checksum and tree",
    )
    parser.add_argument("--base", help="Local Gemma model directory")
    parser.add_argument("--adapter", help="Local width LoRA checkpoint directory")
    parser.add_argument(
        "--heuristic",
        action="store_true",
        help="Use closure-first control instead of language model",
    )
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--expansions", type=int, default=25)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    case = supplied_case(args.input)
    if args.heuristic:
        if args.base or args.adapter:
            parser.error("--heuristic cannot take a model or adapter")
        policy = closure_scores
    else:
        if not args.base or not args.adapter:
            parser.error("provide both --base and --adapter")
        from .width_lm import MenuPolicy, load

        model, tok = load(args.base, args.adapter)
        model.eval()
        policy = MenuPolicy(model, tok).scores
    result = solve(
        [case],
        policy,
        horizon=args.horizon,
        expansions=args.expansions,
        retain_tree=True,
    )[0]
    if args.heuristic:
        for event in result["trace"]:
            event["closure_scores"] = event["lm_logits"]
            event["lm_logits"] = None
    result["method"] = "closure-first" if args.heuristic else "gemma-width-menu-v1"
    result["adapter"] = args.adapter
    if args.adapter:
        from .width_lm import sha

        result["adapter_sha256"] = sha(Path(args.adapter) / "adapter_model.safetensors")
    with args.output.open("x") as f:
        json.dump(result, f)
        f.write("\n")
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("k", "initial_width", "width", "gain", "coordinate_sha256")
            }
        )
    )


if __name__ == "__main__":
    main()
