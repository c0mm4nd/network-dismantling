"""Reproduce the short GraphSAGE training run for the small-graph tests."""

import random
from pathlib import Path

import numpy as np
import torch

from network_dismantling.edge_selectors import SHEARSelector


FIXTURE = Path(__file__).parent / "results" / "shear-10-episodes.npz"


def train():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    model = SHEARSelector()
    model.train(num_episodes=10)
    return model


def load():
    model = SHEARSelector()
    with np.load(FIXTURE, allow_pickle=False) as weights:
        for name in ("encoder", "q_network"):
            module = getattr(model, name)
            module.load_state_dict(
                {
                    key: torch.from_numpy(weights[f"{name}.{key}"])
                    for key in module.state_dict()
                }
            )
            module.eval()
    model.update_target_network()
    return model


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    target = Path(sys.argv[1])
    model = train()
    with target.open("xb") as stream:
        np.savez_compressed(
            stream,
            **{
                f"{name}.{key}": value.numpy()
                for name in ("encoder", "q_network")
                for key, value in getattr(model, name).state_dict().items()
            },
        )
