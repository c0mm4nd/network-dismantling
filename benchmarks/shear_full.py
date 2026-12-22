"""Full update budget for the cost-minimizing SHEAR model, one seed per run."""

import argparse
from pathlib import Path
import random
from statistics import mean
import sys

import numpy as np
import torch

from .shear import SHEARSelector, run, validate

STEPS = 250_000
INTERVAL = 5_000


def train(seed, directory):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = SHEARSelector(paper=True)
    directory.mkdir(parents=True, exist_ok=True)
    best = float("inf")

    with (directory / "validation.csv").open("w") as log:
        print("seed,step,mean,values", file=log)

        def observe(step, model):
            nonlocal best
            if step % INTERVAL:
                return
            values = list(validate(model))
            score = mean(values)
            print(
                seed,
                step,
                score,
                " ".join(map(str, values)),
                sep=",",
                file=log,
                flush=True,
            )
            print(seed, step, score, file=sys.stderr, flush=True)
            if not np.isfinite(score) or not all(
                torch.isfinite(p).all()
                for module in (model.encoder, model.q_network)
                for p in module.parameters()
            ):
                raise ValueError("Nonfinite SHEAR checkpoint")
            model.save_model(directory / "latest.pt")
            if score < best:
                best = score
                model.save_model(directory / "best.pt")

        model.train_steps(STEPS, callback=observe)
    return model


def evaluate(cache, seed, directory, model):
    with (directory / "results.csv").open("w") as out:
        print("graph,seed,checkpoint,anc,cuts", file=out)
        for checkpoint in ("latest", "best"):
            model.load_model(directory / (checkpoint + ".pt"))
            for name, _, score, cuts in run(cache, model, seed):
                print(
                    name, seed, checkpoint, score, cuts, sep=",", file=out, flush=True
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    directory = args.out / str(args.seed)
    model = train(args.seed, directory)
    evaluate(args.cache, args.seed, directory, model)
