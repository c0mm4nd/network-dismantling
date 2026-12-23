"""Refine each frozen Girvan-Newman partition without using the planted labels."""

from pathlib import Path
import sys
from .girvan import correct, graph
from .check import read
import networkx as nx
from network_dismantling.utils.common import require_simple_undirected


def refine_partition(G, groups):
    """Optional local search increasing modularity at fixed group count.

    Use the original, unweighted graph. Never move a singleton. Only
    accept strictly positive changes, using integer arithmetic for ties.
    """
    require_simple_undirected(G)
    parts = [set(c) for c in groups]
    if any(not c for c in parts) or not nx.community.is_partition(G, parts):
        raise ValueError("Expected nonempty disjoint groups covering the graph")
    membership = {v: i for i, c in enumerate(parts) for v in c}
    volumes = [sum(G.degree[v] for v in c) for c in parts]
    twice_m = 2 * G.size()
    moved = True
    while moved:
        moved = False
        for v in G:
            src = membership[v]
            if len(parts[src]) <= 1:
                continue
            links = [0] * len(parts)
            for u in G[v]:
                links[membership[u]] += 1
            d = G.degree[v]

            # 2 m^2 times the change in Newman-Girvan modularity.
            def gain(dst):
                return twice_m * (links[dst] - links[src]) - d * (
                    volumes[dst] - volumes[src] + d
                )

            dst = max(range(len(parts)), key=gain)
            if gain(dst) > 0:
                parts[src].remove(v)
                parts[dst].add(v)
                volumes[src] -= d
                volumes[dst] += d
                membership[v] = dst
                moved = True
    return parts


def refine(z, seed, labels):
    g = graph(z, seed)
    parts = [{v for v in g if labels[v] == str(i)} for i in range(4)]
    final = refine_partition(g, parts)
    membership = {v: str(i) for i, c in enumerate(final) for v in c}
    return "".join(membership[v] for v in range(len(g)))


if __name__ == "__main__":
    rows = read(Path(sys.argv[1]) / "girvan.csv", ["zout", "seed"])
    print("zout,seed,correct,labels")
    for (z, seed), row in rows.items():
        labels = refine(float(z), int(seed), row["labels"])
        print(z, seed, correct(labels), labels, sep=",", flush=True)
