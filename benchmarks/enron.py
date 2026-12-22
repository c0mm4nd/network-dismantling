"""Medya et al., Fig. 5(c). Greedy cut on the Enron 5-core."""

import gzip
from pathlib import Path
import sys

import networkx as nx

from network_dismantling.edge_selectors import GreedyCoreCut
from .transport import load


def graph(cache):
    data = load(
        cache,
        "email-Enron.txt.gz",
        "https://snap.stanford.edu/data/email-Enron.txt.gz",
        "55cfead79b1f0161786179a48796c2a119bd7026a246238b257b6be9d8b69b68",
    )
    g = nx.parse_edgelist(
        gzip.decompress(data).decode().splitlines(), nodetype=int, data=False
    )
    if (len(g), g.size()) != (36692, 183831):
        raise ValueError("Unexpected Enron snapshot")
    return g


def run(g):
    order = GreedyCoreCut(5).select(g, 400)
    before = len(nx.k_core(g, 5))
    for i, (u, v) in enumerate(order, 1):
        g.remove_edge(u, v)
        if i % 100 == 0:
            yield i, before, len(nx.k_core(g, 5)), " ".join(
                f"{a}-{b}" for a, b in order[:i]
            )


if __name__ == "__main__":
    print("budget,before,after,cuts", flush=True)
    for values in run(graph(Path(sys.argv[1]))):
        print(*values, sep=",", flush=True)


# Figure 5(c), red diamonds. DN is a percentage of initial core vertices.
TARGETS = {100: 1.3, 200: 2.8, 300: 4.3, 400: 6.4}


def comparisons(root, read, expect):
    rows = read(root / "enron.csv", ["budget"])
    expect(rows, ((str(b),) for b in TARGETS))
    prefix = []
    previous = 11648
    for budget, target in TARGETS.items():
        row = rows[str(budget),]
        cuts = [tuple(map(int, e.split("-"))) for e in row["cuts"].split()]
        after = int(row["after"])
        if (
            int(row["before"]) != 11648
            or not 0 <= after <= previous
            or cuts[: len(prefix)] != prefix
            or len(cuts) != budget
            or len(set(map(frozenset, cuts))) != budget
            or not all(0 <= u < 36692 and 0 <= v < 36692 and u != v for u, v in cuts)
        ):
            raise ValueError("Invalid Enron trace")
        yield f"Enron-b{budget}", "GreedyCoreCut-DN", 100 * (
            11648 - after
        ) / 11648, target
        previous, prefix = after, cuts
