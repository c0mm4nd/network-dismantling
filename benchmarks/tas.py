"""TAS at a 1% LCC, Zhou et al. Table 1 and Zhang et al. Table 2."""

from network_dismantling.selector import selector_id
import argparse
from pathlib import Path
import hashlib
import statistics
import random

import numpy as np
import torch
from network_dismantling.node_selectors import (
    Degree,
    Betweenness,
    DomiRank,
    NIRM,
    DCRSSelector,
    SPR,
    GND,
)
from network_dismantling.utils.removal_curve import reinsert, target_count
from .review import graph
from .quality import meets

REFERENCES = {
    "librec-filmtrust-trust": (22.77, 33.75, 22.08, 44.39, 19.11, 14.30, 13.42),
    "maayan-figeys": (18.89, 18.89, 10.50, 39.53, 8.93, 8.71, 11.30),
}
CONFIG = {
    "librec-filmtrust-trust": dict(
        roles=5,
        role_hidden=16,
        simplex_hidden=12,
        epochs=500,
        role_filter=(13, 0.7432573685773806, "NPPR"),
        simplex_filter=(16, 0.1814378980923047, "NPPR"),
        gamma=1.0,
        lr=0.01,
        role_dropout=0.3859906536064329,
        simplex_dropout=0.15417608598569635,
        weight_decay=1.4702271242591487e-05,
    ),
    "maayan-figeys": dict(
        roles=12,
        role_hidden=12,
        simplex_hidden=12,
        epochs=500,
        role_filter=(10, 0.46527933723706144, "Random"),
        simplex_filter=(15, 0.299285976689246, "PPR"),
        gamma=1.0,
        lr=0.01,
        role_dropout=0.15966099817578913,
        simplex_dropout=0.17890032912838352,
        weight_decay=2.170771377578267e-05,
    ),
}


def measure(g, method):
    order = method.select(g, len(g))
    if isinstance(method, GND):
        # GND can stop at isolated vertices. No further cuts are needed.
        rest = set(g).difference(order)
        assert not g.subgraph(rest).number_of_edges()
        order += list(rest)
    count = target_count(g, order)
    return count * 100 / len(g), 100 * len(reinsert(g, order)) / len(g)


METHODS = (Degree, Betweenness, DomiRank, NIRM, DCRSSelector, SPR, GND)
NIRM_HASH = "7e51454bd1bd7cece898186065b7c280480a687384054ded66e07198c1502b37"


def run(checkpoint=None):
    if (
        checkpoint is not None
        and hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() != NIRM_HASH
    ):
        raise ValueError("Expected the authors' NIRM one-pass checkpoint")

    print("graph,method,reference,median,values,meets_target,reinserted_median")
    for name, values in REFERENCES.items():
        g = graph(name)
        for cls, ref in zip(METHODS, values):
            if cls is NIRM and checkpoint is None:
                print(
                    name, "NIRM", ref, "missing checkpoint", "", "untested", "", sep=","
                )
                continue
            runs = []
            refined = []
            for seed in range(3) if cls in (DCRSSelector, SPR) else [0]:
                random.seed(seed)
                torch.manual_seed(seed)
                np.random.seed(seed)
                if cls is SPR:
                    model = cls(seed=seed, **CONFIG[name])
                elif cls is NIRM:
                    model = cls(checkpoint)
                elif cls is DCRSSelector:
                    model = cls(device="cpu")
                else:
                    model = cls()
                original, after = measure(g, model)
                runs.append(original)
                refined.append(after)
            median = statistics.median(runs)
            print(
                name,
                selector_id(cls),
                ref,
                round(median, 4),
                " ".join(f"{v:.4f}" for v in runs),
                meets(selector_id(cls), median, ref),
                round(statistics.median(refined), 4),
                sep=",",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nirm")
    torch.set_num_threads(1)
    run(parser.parse_args().nirm)
