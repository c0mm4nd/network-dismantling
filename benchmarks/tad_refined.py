"""One adjacent-swap sweep over the same TAD prefix for all four budgets."""

from pathlib import Path
import sys
import networkx as nx
from .tad import TAD, NETWORKS, REVISION, BUDGETS, fetch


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
    refined = TAD.refine_order(g, order)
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
