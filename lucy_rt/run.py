"""Opt-in CPU regeneration of the four primary experiments.

Run from the repository root with python -m lucy_rt.run --out runs/example.
Every trained checkpoint and intermediate tensor stays under the output root.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import torch
from . import challenge, evaluate, horizon, intervene, lifetime, transfer
from .export import export
from .world import SEEDS
from .writers import V14


def train_and_score(root, seeds=SEEDS):
    v13, v14, v15, v15b = (root/d for d in ("v13","v14","v15","v15b"))
    args = SimpleNamespace(out=str(v13), batch=16, train_queries=8, eval_queries=128,
                           worlds=512, steps=2200, lr=0.001, log_every=100)
    torch.use_deterministic_algorithms(True)
    torch.set_num_interop_threads(1)
    torch.set_num_threads(2)
    rows = []
    for s in seeds:
        for arm in ("phi","fixed","memory"):
            transfer.train_one(s, arm, args)
        batch, _ = transfer.eval_seed(s, args)
        rows.extend(batch)
    with (v13/"eval_worlds.csv").open("x",newline="",encoding="utf-8") as f:
        output = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        output.writeheader()
        output.writerows(rows)

    torch.set_num_threads(1)
    args.out = str(v14)
    for s in seeds:
        for a in "BCDE":
            transfer.train_one(s, a, args, cls=V14)
    torch.set_num_threads(2)
    for phase in (horizon.write, horizon.evaluate):
        for s in seeds:
            for a in "ABCDE":
                print("V14", phase.__name__, s, a, flush=True)
                phase(root, s, a)

    for s in seeds:
        evaluate.run_gate1(v15, s)
    torch.set_num_threads(1)
    for s in seeds:
        lifetime.train_life(v15, s)
    torch.set_num_threads(2)
    for phase in (evaluate.run_source, evaluate.run_score):
        for s in seeds:
            phase(v15, s)
    for s in seeds:
        intervene.run_seed(v15b, s, old_dir=v15)
    for s in seeds:
        challenge.run_eval(v15b, s, old_dir=v15)
    export(v13,v14,v15,v15b,root/"seed_counts.csv",seeds)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path,help="Fresh output directory")
    parser.add_argument("--seed",type=int,choices=SEEDS,help="Regenerate a single start")
    opts=parser.parse_args()
    if not __debug__:
        parser.error("Assertions are required for the integrity checks")
    opts.out.mkdir(parents=True,exist_ok=False)
    train_and_score(opts.out, (opts.seed,) if opts.seed else SEEDS)
