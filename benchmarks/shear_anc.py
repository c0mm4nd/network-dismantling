"""Supplementary SHEAR experiment with per-edge ANC rewards and short training blocks."""

from contextlib import redirect_stdout
from copy import deepcopy
from statistics import mean
from pathlib import Path
import random
import sys

import networkx as nx
import numpy as np
import torch

from .shear import SHEARSelector, run


def train(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = SHEARSelector()
    validation = [
        nx.barabasi_albert_graph(n, 2, seed=100 + i)
        for i, n in enumerate((30, 35, 40, 45, 50))
    ]
    scores = []
    for epoch in range(5):
        with redirect_stdout(sys.stderr):
            model.train(num_episodes=10, anc_reward=True)
        scores.append(
            mean(
                model.evaluate_attack_sequence(h, model.select(h, h.size()))
                for h in validation
            )
        )
        if scores.index(min(scores)) == epoch:
            best = deepcopy(model.encoder.state_dict()), deepcopy(
                model.q_network.state_dict()
            )
    model.encoder.load_state_dict(best[0])
    model.q_network.load_state_dict(best[1])
    return model, scores


if __name__ == "__main__":
    print("graph,seed,anc,validation,cuts", flush=True)
    for seed in range(3):
        model, scores = train(seed)
        for name, _, score, cuts in run(Path(sys.argv[1]), model, seed):
            print(
                name, seed, score, " ".join(map(str, scores)), cuts, sep=",", flush=True
            )
