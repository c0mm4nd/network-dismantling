"""One adjacent-swap sweep over the same TAD prefix for all four budgets."""

from pathlib import Path
import sys
import networkx as nx
from .tad import TAD, NETWORKS, REVISION, BUDGETS, fetch
from typing import Any
import numpy as np


def refine_order(G: nx.DiGraph, order: list[Any]) -> list[Any]:
    """Local extension: move a critical vertex earlier by adjacent exchanges.

    One backward pass compares both choices at every adjacent pair.
    Swapping i and i+1 only changes the residual graph after cut i.
    Strictly smaller largest SCCs win, so no prefix can deteriorate.
    The input may also be just the prefix to optimize. This costs two
    SCC computations per pair, in addition to the static ranking.
    """
    from scipy.sparse.csgraph import connected_components

    if not G.is_directed():
        raise nx.NetworkXNotImplemented("Expected a directed graph")
    nodes = list(order)
    front = set(nodes)
    if len(front) != len(nodes) or not front.issubset(G):
        raise ValueError("Expected distinct graph vertices")
    if len(nodes) < 2:
        return nodes
    labels = nodes + [v for v in G if v not in front]
    matrix = nx.to_scipy_sparse_array(G, nodelist=labels, weight=None, format="csr")
    permutation = np.arange(len(G))

    def size(start):
        active = permutation[start:]
        subgraph = matrix[active][:, active]
        _, components = connected_components(
            subgraph, directed=True, connection="strong"
        )
        return np.bincount(components).max()

    for i in range(len(nodes) - 2, -1, -1):
        before = size(i + 1)
        if before <= 1:
            continue
        pair = permutation[i : i + 2]
        pair[:] = pair[::-1]
        if size(i + 1) >= before:
            pair[:] = pair[::-1]
    return [labels[i] for i in permutation[: len(nodes)]]


def run(cache, name):
    root = cache / REVISION
    root.mkdir(parents=True, exist_ok=True)
    fetch(name, root)
    g = nx.read_graphml(root / (name + ".graphml"))
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    n = len(g)
    assert n == NETWORKS[name]
    stop = round(n * max(BUDGETS) / 100)
    order = TAD(reference_solver=True).select(g, stop)
    refined = refine_order(g, order)
    sizes = []
    for fraction in BUDGETS:
        count = round(n * fraction / 100)
        g.remove_nodes_from(refined[:count])
        sizes.append(max(map(len, nx.strongly_connected_components(g))))
    return name, " ".join(map(str, sizes)), " ".join(order), " ".join(refined)


if __name__ == "__main__":
    import csv

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["graph", "sizes", "static", "refined"])
    for name in NETWORKS:
        writer.writerow(run(Path(sys.argv[1]), name))
        sys.stdout.flush()


def comparisons(root, read, expect):
    rows = read(root / "tad_refined.csv", ["graph"])
    expect(rows, ((name,) for name in NETWORKS))
    baseline = read(root / "tad.csv", ["graph", "budget_percent"])
    for name, n in NETWORKS.items():
        row = rows[name,]
        a = row["static"].split()
        b = row["refined"].split()
        stop = round(n * max(BUDGETS) / 100)
        if (
            len(a) != len(b)
            or len(set(a)) != stop
            or len(a) != stop
            or set(a) != set(b)
        ):
            raise ValueError("Invalid TAD prefix permutation")
        for percent, sz in zip(BUDGETS, map(int, row["sizes"].split()), strict=True):
            previous = round(float(baseline[name, str(percent)]["gscc"]) * n)
            if not 1 <= sz <= previous or (percent == max(BUDGETS) and sz != previous):
                raise ValueError("Invalid TAD prefix size")
            yield name, f"TAD@{percent}%", "one adjacent-swap sweep", sz / n
