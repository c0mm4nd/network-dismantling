"""Wu et al. (2025), Table 3. Static DNE ranking at tau=0.001 on BG."""

import argparse
from math import isfinite
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import networkx as nx

from network_dismantling.directed import DNE, DNE_MF
from .tad import BASE

HASH = "e8e023d2047290391b54ade7faf5f7cc4c18789c31a84feaeb5a65a010441830"


def blogs(cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "blogs.graphml"
    if not path.exists():
        with urlopen(
            BASE + "Real/out.moreno_blogs_blogs.graphml", timeout=90
        ) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != HASH:
        raise ValueError("Unexpected blog network")
    if not path.exists():
        path.write_bytes(data)
    g = nx.read_graphml(path)
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    if (len(g), g.size()) != (1224, 19022):
        raise ValueError("Wrong BG dimensions")
    return g


def batch(args):
    cache, nodes, mf, entropy = args
    g = blogs(cache)
    model = DNE_MF() if mf else DNE(use_mean_field=False)
    return [(v, model._compute_dne_score(g, v, entropy)) for v in nodes]


def scores(cache, workers, g):
    nodes = list(g)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for mf in [True, False]:
            model = DNE_MF() if mf else DNE(use_mean_field=False)
            baseline = model._compute_directed_entropy(g)
            tasks = (
                (cache, nodes[i : i + 16], mf, baseline) for i in range(0, len(g), 16)
            )
            for result in executor.map(batch, tasks):
                for v, score in result:
                    yield type(model).__name__, v, score


METHODS = ("DNE_MF", "DNE")
TARGET = 0.228


def traces(g, records):
    groups = {name: {} for name in METHODS}
    for name, v, score in records:
        if v in groups[name] or not isfinite(float(score)):
            raise ValueError("Invalid DNE scores")
        groups[name][v] = float(score)
    for name, values in groups.items():
        if set(g) != set(values):
            raise ValueError("Incomplete ranking")
        h = g.copy()
        for rank, v in enumerate(sorted(g, key=values.get, reverse=True), 1):
            h.remove_node(v)
            size = max(map(len, nx.weakly_connected_components(h)), default=0)
            yield name, rank, v, values[v], size


def robustness(rows, n=1224):
    if len(rows) != n or {int(row["node"]) for row in rows} != set(range(1, n + 1)):
        raise ValueError("Incomplete blog ranking")
    area = 0
    last = n
    previous = float("inf")
    for rank, row in enumerate(rows, 1):
        size = int(row["largest"])
        score = float(row["score"])
        if (
            not isfinite(score)
            or score > previous
            or not int(rank < n) <= size <= min(last, n - rank)
        ):
            raise ValueError("Invalid blog trace")
        previous = score
        last = size
        area += size
    return area / n**2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    g = blogs(args.cache)
    print("method,rank,node,score,largest")
    for row in traces(g, scores(args.cache, args.workers, g)):
        print(*row, sep=",")
