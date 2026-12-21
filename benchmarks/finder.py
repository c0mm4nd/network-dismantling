"""Evaluate a reduced-training FINDER run on the loop-free Table 5 graphs under 400 nodes."""

from contextlib import redirect_stdout
import random
import sys
import numpy as np
import torch

from network_dismantling.node_selectors import FINDER
from .baselines import auc
from .review import graph

TARGETS = {
    "foodweb-baydry": 107.7,
    "foodweb-baywet": 106.4,
    "dimacs10-celegansneural": 115.5,
    "london_transport_multiplex_aggr": 129.0,
}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("graph,seed,auc", flush=True)
    for seed in range(3):
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = FINDER(training_episodes=20, batch_size=8)
        for name in TARGETS:
            with redirect_stdout(sys.stderr):
                result = auc(graph(name), model)
            print(name, seed, result, sep=",", flush=True)
