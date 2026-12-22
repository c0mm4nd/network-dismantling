"""A reduced training run with the step-based SHEAR cost network."""

from copy import deepcopy
from pathlib import Path
import random
from statistics import mean
import sys

import numpy as np
import torch
from .shear import SHEARSelector, run, validate

CHECKS = (1000, 2000, 3000, 4000, 5000)


def fit(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = SHEARSelector(paper=True)
    history = {}
    params = None

    def observe(step, model):
        nonlocal params
        if step not in CHECKS:
            return
        history[step] = list(validate(model))
        if step == min(history, key=lambda i: mean(history[i])):
            params = deepcopy(model.encoder.state_dict()), deepcopy(
                model.q_network.state_dict()
            )

    model.train_steps(CHECKS[-1], callback=observe)
    model.encoder.load_state_dict(params[0])
    model.q_network.load_state_dict(params[1])
    return model, history


if __name__ == "__main__":
    print("graph,seed,step,anc,validation,cuts", flush=True)
    for seed in range(3):
        model, history = fit(seed)
        chosen = min(history, key=lambda i: mean(history[i]))
        values = " ".join(str(x) for row in history.values() for x in row)
        for name, _, score, cuts in run(Path(sys.argv[1]), model, seed):
            print(name, seed, chosen, score, values, cuts, sep=",", flush=True)
