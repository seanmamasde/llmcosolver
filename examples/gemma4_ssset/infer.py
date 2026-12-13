"""One Salem-Spencer tree with the published rule and RL adapters."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from extremal import get_problem, load_witnesses
from llmcosolver.ssset.config import SEARCH_PROTOCOL
from llmcosolver.ssset.domain.chat import render_chat
from llmcosolver.ssset.domain.env import TreeEnvState
from llmcosolver.ssset.domain.prompt import full_remove_menu
from llmcosolver.ssset.domain.solver import Solver
from llmcosolver.ssset.eval.tree.runtime import parse_move_sample
from llmcosolver.ssset.preset import tree_config
from llmcosolver.ssset.train.tree.search import best_seen_node
from llmcosolver.ssset.train.tree.session import TreeSearchSession


@full_remove_menu()
def solve(n, initial, expansions, generate):
    problem = get_problem('salem_spencer', n=n)
    if problem.optimal is None or not problem.verify(initial):
        raise ValueError('need a valid root and a known target size')
    config = replace(tree_config(), expansions=expansions, force_add_synthetic=False,
                     force_remove_synthetic=False)
    state = TreeEnvState(Solver(n, initial), n, problem.optimal, steps_remaining=config.max_depth_H)
    session = TreeSearchSession(state, config)
    while request := session.next_request():
        samples = generate(request.messages, request.request_k)
        if len(samples) != request.request_k:
            raise ValueError('missing model samples')
        session.consume(request, [parse_move_sample(text) for text in samples])
    solution = list(best_seen_node(session.root).state.solver.current)
    if not problem.verify(solution):
        raise ValueError('invalid result')
    return dict(problem=problem.name, n=n, initial=initial, solution=solution,
                best_size=len(solution), calls=session.expansion_count,
                stop_reason=session.runtime.stop_reason, protocol=SEARCH_PROTOCOL,
                search=asdict(config), metrics=session.root.last_metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--adapters', required=True, type=Path)
    parser.add_argument('--checkpoint', type=int, choices=(200, 449, 910, 1060), default=910)
    parser.add_argument('--n', type=int, choices=range(2, 117), metavar='2..116', default=116)
    parser.add_argument('--expansions', type=int, default=8)
    parser.add_argument('--seed', type=int, default=17)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument('--out', type=Path)
    output.add_argument('--merge-out', type=Path, help='save the frozen SFT reference and exit')
    args = parser.parse_args()
    if args.expansions < 1 or (args.out or args.merge_out).exists():
        parser.error('use a positive expansion budget and a new output path')
    if args.out:
        previous = args.n - 1
        initial = next(load_witnesses('salem_spencer', n_range=(previous, previous), verify=True))['solution']

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    torch.manual_seed(args.seed)
    sft = args.adapters / 'sft'
    tokenizer = AutoTokenizer.from_pretrained(sft, local_files_only=True)
    base = Gemma4ForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True)
    reference = PeftModel.from_pretrained(base, str(sft), autocast_adapter_dtype=False)
    merged = reference.merge_and_unload(safe_merge=True)
    if args.merge_out:
        args.merge_out.mkdir(parents=True, exist_ok=False)
        merged.save_pretrained(args.merge_out, safe_serialization=True, max_shard_size='5GB')
        tokenizer.save_pretrained(args.merge_out)
        return
    adapter = args.adapters / 'rl' / f'checkpoint-{args.checkpoint}'
    model = PeftModel.from_pretrained(merged, str(adapter), is_trainable=False).to('cuda').eval()

    @torch.inference_mode()
    def generate(messages, count):
        text = render_chat(tokenizer, messages, add_generation_prompt=True)
        ids = tokenizer(text, return_tensors='pt')['input_ids'].to(model.device)
        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                max_new_tokens=24, do_sample=True, temperature=1.0,
                                top_p=1.0, top_k=0, num_return_sequences=count)
        return tokenizer.batch_decode(output[:, ids.shape[1]:], skip_special_tokens=True)

    result = solve(args.n, initial, args.expansions, generate)
    result.update(seed=args.seed, checkpoint=args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as file:
        json.dump(result, file, indent=2)
    print(args.out, result['best_size'], result['stop_reason'])


if __name__ == '__main__':
    main()
