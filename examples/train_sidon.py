"""Minimal single-process training for the separate Sidon example."""
import argparse
import hashlib
import json
from pathlib import Path

from extremal import load_witnesses
from llmcosolver import LossConfig, SearchConfig, TrainConfig, Trainer, TransformersPolicy
from llmcosolver.learning import encode_teacher
from llmcosolver.models import load_lora

from add_problem import make_environment


def demonstration(row, seed):
    n = row['parameters']['n']
    if not 1 <= n < 20 or not row['solution']:
        raise ValueError('need a nonempty training witness below the held-out n=20')
    env = make_environment(seed=seed, horizon=24, n=n)
    for value in row['solution']:
        action = value - 1  # The pool is [1, ..., n], with zero-based IDs.
        if not env.is_legal(action):
            raise ValueError('invalid teacher prefix')
        yield env.messages(), json.dumps(env.action_dict(action), separators=(',', ':'))
        env.step(action)
    if set(env.best_solution()) != set(row['solution']):
        raise ValueError('teacher replay differs from the source witness')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--inspect', action='store_true')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--rounds', type=int, default=1)
    args = parser.parse_args()
    if args.rounds < 1 or not args.inspect and (not args.model or not args.out):
        parser.error('use positive rounds and supply --model and --out for training')
    rows = list(load_witnesses('sidon_demo', path=args.data, verify=True))
    pairs = [list(demonstration(row, 17)) for row in rows]
    data = dict(sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(), rows=len(rows),
                actions=sum(map(len, pairs)), problem='sidon_demo', held_out=20)
    print(json.dumps(data), flush=True)
    if args.inspect:
        return

    import torch

    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(17)
    model, tokenizer = load_lora(str(args.model))
    policy = TransformersPolicy(model, tokenizer, context=2048, new_tokens=32)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-6)
    trainer = Trainer(model, optimizer, policy, tokenizer=tokenizer,
                      search_config=SearchConfig(expansions=8, children=2, horizon=24,
                                                 overgenerate=1, force_kinds=()),
                      loss_config=LossConfig(microbatch=1),
                      train_config=TrainConfig(rl_updates=1, expert_updates=1))
    trainer.data_state = data
    with (args.out / 'metrics.jsonl').open('x') as log:
        for step in range(args.rounds):
            i = step % len(rows)
            env = make_environment(seed=17 + step, horizon=24, n=rows[i]['parameters']['n'])
            experts = [encode_teacher(tokenizer, messages, text) for messages, text in pairs[i]]
            metrics = trainer.step([env], experts=experts)
            print(json.dumps(metrics), file=log, flush=True)
            trainer.save(args.out / 'latest.pt')
    model.save_pretrained(args.out / 'adapter', safe_serialization=True)
    tokenizer.save_pretrained(args.out / 'adapter')


if __name__ == '__main__':
    main()
