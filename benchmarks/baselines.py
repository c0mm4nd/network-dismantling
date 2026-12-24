"""Tian et al. Table 5 on all loop-free graphs in our MIND evaluation."""

import sys
from pathlib import Path

import networkx as nx
import torch
from scipy.integrate import simpson

from network_dismantling.node_selectors import (
    GDM,
    MIND,
    AdaptiveDegree,
    ExplosiveImmunization,
)
from network_dismantling.node_selectors.grassia import DIGEST, WEIGHTS
from network_dismantling.selector import selector_id

from .cache import load
from .mind import REFERENCE
from .review import graph

# Table 5 columns EI and GDM. The first column is the adaptive degree selector.
TARGETS = {
    "foodweb-baydry": (113.8, 110.6),
    "foodweb-baywet": (112.0, 107.8),
    "dimacs10-celegansneural": (120.3, 113.8),
    "london_transport_multiplex_aggr": (112.0, 105.4),
    "librec-filmtrust-trust": (117.8, 109.8),
    "maayan-figeys": (160.5, 103.0),
    "dimacs10-polblogs": (126.2, 109.3),
    "opsahl-ucsocial": (127.8, 107.8),
}
METHODS = (AdaptiveDegree, ExplosiveImmunization, GDM)


def auc(g, method):
    return order_auc(g, method.select(g, len(g)))


def order_auc(g, order):
    h = g.copy()
    sizes = []
    for v in order:
        h.remove_node(v)
        sizes.append(max(map(len, nx.connected_components(h)), default=0) / len(g))
        if sizes[-1] < 0.1:
            return float(simpson(sizes, dx=1))
    raise ValueError("Incomplete removal sequence")


def checkpoint(cache):
    path = cache / "gdm.h5"
    load(
        cache,
        path.name,
        WEIGHTS,
        DIGEST,
        timeout=60,
        error="GDM checkpoint checksum mismatch",
    )
    return path


if __name__ == "__main__":
    torch.set_num_threads(1)
    path = checkpoint(Path(sys.argv[1]))
    print("graph,method,auc,mind_auc,reference")
    for name, targets in TARGETS.items():
        g = graph(name)
        policy = auc(g, MIND(target_fraction=0.1))
        models = (
            AdaptiveDegree(),
            ExplosiveImmunization(strategy="reverse"),
            GDM(checkpoint=path),
        )
        for model, ref in zip(models, (REFERENCE[name], *targets), strict=True):
            print(
                name,
                selector_id(type(model)),
                auc(g, model),
                policy,
                ref,
                sep=",",
                flush=True,
            )
