"""SHEAR, CN115169555A Table 4. Full normalized pair-connectivity curves."""

import random
import sys
from contextlib import redirect_stdout
from hashlib import sha256
from math import comb, isclose
from pathlib import Path
from statistics import mean, median

import networkx as nx
import numpy as np
import torch

from network_dismantling.edge_selectors import SHEAR

from .review import graph
from .schneider import graphs

SHEARSelector = SHEAR  # v0.1.0 benchmark import

TARGETS = {
    "Jazz": (198, 2742, 0.575),
    "FWFB": (128, 2075, 0.551),
    "C.elegans": (297, 2148, 0.454),
}


def networks(cache):
    source = graphs(cache)
    _, worm = next(source)
    _, jazz = next(source)
    for name, g in [
        ("Jazz", jazz),
        ("FWFB", graph("foodweb-baywet")),
        ("C.elegans", worm),
    ]:
        if (len(g), g.size()) != TARGETS[name][:2]:
            raise ValueError("Unexpected SHEAR input")
        yield name, nx.convert_node_labels_to_integers(g)


def trained(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = SHEAR()
    with redirect_stdout(sys.stderr):
        model.train(num_episodes=50)
    return model


def validate(model):
    for n in (30, 40, 50, 80, 120):
        for k in range(3):
            h = nx.barabasi_albert_graph(n, 2, seed=100 * n + k)
            yield model.evaluate_attack_sequence(h, model.select(h, h.size()))


def run(cache, model, seed):
    for name, g in networks(cache):
        order = model.select(g, g.size())
        score = model.evaluate_attack_sequence(g, order)
        yield name, seed, score, " ".join(f"{u}-{v}" for u, v in order)


if __name__ == "__main__":
    validation = sys.argv[1] == "--validate"
    print("seed,mean,values" if validation else "graph,seed,anc,cuts", flush=True)
    for seed in range(3):
        model = trained(seed)
        if validation:
            values = list(validate(model))
            print(seed, mean(values), " ".join(map(str, values)), sep=",", flush=True)
        else:
            for row in run(Path(sys.argv[1]), model, seed):
                print(*row, sep=",", flush=True)


# Digest of sorted canonical edges after relabeling the input graph.
DIGESTS = {
    "Jazz": "19002f80d7b571dce005804fa086f9a8818cc51ae3eae597730b1919877e811d",
    "FWFB": "228571bff4bdcdacbafd0458009fa24ecb003f752ec3166f707311a395bda572",
    "C.elegans": "6c94fc99d5e20aadaf6ca3a58416f1611057401c1f2aa8f7f47fda8fa8587a91",
}


def area(name, row):
    """Sum pair counts before each reverse insertion, independently of the model."""
    n, m, _ = TARGETS[name]
    cuts = [tuple(sorted(map(int, pair.split("-")))) for pair in row["cuts"].split()]
    if (
        len(cuts) != m
        or sha256(str(sorted(cuts)).encode()).hexdigest() != DIGESTS[name]
    ):
        raise ValueError("Invalid SHEAR edge sequence")
    uf = nx.utils.UnionFind(range(n))
    current = total = 0
    for u, v in reversed(cuts):
        total += current
        a, b = uf[u], uf[v]
        if a != b:
            current += uf.weights[a] * uf.weights[b]
            uf.union(a, b)
    anc = total / (current * m)
    if current != comb(n, 2) or not isclose(anc, float(row["anc"]), abs_tol=1e-10):
        raise ValueError("Invalid SHEAR ANC")
    return anc


def comparisons(root, read, expect):
    scores = read(root / "shear_validation.csv", ["seed"])
    expect(scores, ((str(i),) for i in range(3)))
    by_seed = {}
    for (seed,), row in scores.items():
        values = list(map(float, row["values"].split()))
        if (
            len(values) != 15
            or not all(0 <= v <= 1 for v in values)
            or not isclose(mean(values), float(row["mean"]))
        ):
            raise ValueError("Invalid SHEAR validation")
        by_seed[seed] = mean(values)
    # Apply one checkpoint selected on independent synthetic graphs to all networks.
    best = min(by_seed, key=lambda seed: (by_seed[seed], seed))
    rows = read(root / "shear.csv", ["graph", "seed"])
    expect(rows, ((name, str(seed)) for name in TARGETS for seed in range(3)))
    for name, (_, _, target) in TARGETS.items():
        results = {seed: area(name, rows[name, seed]) for seed in by_seed}
        yield name + "-median", "SHEARSelector-ANC", median(results.values()), target
        yield name + "-validation", "SHEARSelector-ANC", results[best], target
