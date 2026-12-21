"""Hong et al., Fig. 3(e,f). Digitized ANC targets at inferred short prefixes."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import random
import sys
from urllib.request import urlopen
from zipfile import ZipFile
import networkx as nx
import numpy as np
import torch
from network_dismantling.node_selectors import (
    Degree,
    Betweenness,
    AdaptiveDegree,
    AdaptiveBetweenness,
    GASC_BA,
    GASC_CM,
)

METHODS = (Degree, Betweenness, AdaptiveDegree, AdaptiveBetweenness, GASC_BA, GASC_CM)
# Inferred from the ticks and cross-checked with four deterministic baselines.
TARGETS = {
    "Eastern-Massachusetts": (
        2,
        (0.02505, 0.02616, 0.02505, 0.02616, 0.02505, 0.02505),
    ),
    "Contiguous-USA": (3, (0.05934, 0.05934, 0.05934, 0.05934, 0.05830, 0.05811)),
}


def load(cache, name, url, digest):
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / name
    if not path.exists():
        with urlopen(url, timeout=90) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Invalid file {name}")
    if not path.exists():
        path.write_bytes(data)
    return data


def graphs(cache):
    data = load(
        cache,
        "ema.txt",
        "https://raw.githubusercontent.com/bstabler/TransportationNetworks/master/Eastern-Massachusetts/EMA_net.tntp",
        "c806a95307029e8f1a4415e5ac24bff392a3fb720e17ac56b960f0c2028c28ae",
    )
    g = nx.Graph(
        tuple(map(int, line.split()[:2]))
        for line in data.decode().splitlines()
        if line.strip() and line.strip()[0].isdigit()
    )
    if (len(g), g.size(), max(dict(g.degree()).values())) != (74, 129, 12):
        raise ValueError("Unexpected EMA graph")
    yield "Eastern-Massachusetts", g
    data = load(
        cache,
        "usa.zip",
        "https://networks.skewed.de/net/contiguous_usa/files/contiguous_usa.csv.zip",
        "e4120c951f7cc21ffd190fa0e89894d8ebae6b9075d90feb5a776d6e4d1fe417",
    )
    with ZipFile(BytesIO(data)) as z:
        g = nx.parse_edgelist(
            z.read("edges.csv").decode().splitlines(), delimiter=",", nodetype=int
        )
    if (len(g), g.size(), max(dict(g.degree()).values())) != (49, 107, 8):
        raise ValueError("Unexpected USA graph")
    yield "Contiguous-USA", g


def curve(g, model, k):
    order = model.select(g, k)
    if len(order) != k:
        raise ValueError("Incomplete ranking")
    h = g.copy()
    sizes = [len(h)]
    for v in order:
        h.remove_node(v)
        sizes.append(max(map(len, nx.connected_components(h))))
    return sizes


def evaluate(cache):
    for name, g in graphs(cache):
        for cls in METHODS:
            learning = cls in (GASC_BA, GASC_CM)
            for seed in range(3 if learning else 1):
                torch.manual_seed(seed)
                np.random.seed(seed)
                random.seed(seed)
                args = (g,) if cls is GASC_CM else ()
                config = (
                    dict(
                        num_training_networks=64,
                        training_epochs=60,
                        batch_size=16,
                        learning_rate=0.001,
                    )
                    if learning
                    else {}
                )
                with redirect_stdout(sys.stderr):
                    model = cls(*args, **config)
                    sizes = curve(g, model, TARGETS[name][0])
                yield name, cls.__name__, seed, " ".join(map(str, sizes))


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("graph,method,seed,sizes", flush=True)
    for row in evaluate(Path(sys.argv[1])):
        print(*row, sep=",", flush=True)


def anc(name, sizes):
    n = {"Eastern-Massachusetts": 74, "Contiguous-USA": 49}[name]
    if (
        len(sizes) != TARGETS[name][0] + 1
        or sizes[0] != n
        or sizes != sorted(sizes, reverse=True)
        or not all(0 < x <= n - i for i, x in enumerate(sizes))
    ):
        raise ValueError("Invalid transport curve")
    return sum(x + y for x, y in zip(sizes, sizes[1:])) / (2 * n * n)
