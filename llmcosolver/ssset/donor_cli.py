"""Choose donor pairs and repair one supplied fixed-cardinality case with the joint policy or its control."""

import argparse
import json
from pathlib import Path

from .donor_search import choose, donor_table, follow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSON object with a starting set and its donor options",
    )
    parser.add_argument(
        "--budget",
        type=Path,
        required=True,
        help="Decoder budget JSON, including minimum retained cardinality as floor",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    case = json.loads(args.input.read_text())
    budget = json.loads(args.budget.read_text())
    logits = scorer = adapter_hash = None
    if args.geometry_only:
        if args.base or args.adapter:
            parser.error("geometry-only does not take model paths")
    else:
        if not (args.base and args.adapter):
            parser.error("provide local --base and --adapter paths")
        import torch

        from .block_lm import BlockPolicy
        from .width_lm import load, sha

        model, tokenizer = load(str(args.base), str(args.adapter))
        model.eval()
        policy = BlockPolicy(model, tokenizer)
        menu, _, prompt = donor_table(case)
        with torch.inference_mode():
            logits = policy.logits([policy.encode_text(prompt)], [len(menu)])[
                0, : len(menu)
            ].tolist()
        scorer = policy.scores
        adapter_hash = sha(args.adapter / "adapter_model.safetensors")
    result = follow(case, choose(case, logits), budget, scorer)
    result["adapter_sha256"] = adapter_hash
    with args.output.open("x") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")
    print(
        json.dumps(
            {k: result[k] for k in ("id", "k", "initial", "width", "credits", "sha256")}
        )
    )


if __name__ == "__main__":
    main()
