"""Shen et al., Fig. 12(c), Minnesota at radius 0.005, alpha 0.2 and p=2."""

from pathlib import Path
import sys

import networkx as nx
from network_dismantling.spatial import GA_SNDHC
from .roads import graph


def run(g, seed):
    model = GA_SNDHC(
        grid_size=100, radius=0.005, cost_constraint_alpha=0.2, cost_parameter_p=2
    )
    ids, cuts = model.optimize_regions(g, seed=seed)
    cost = sum(g.degree[v] ** 2 for v in cuts)
    h = g.copy()
    h.remove_nodes_from(cuts)
    return (
        seed,
        cost,
        max(map(len, nx.connected_components(g))),
        max(map(len, nx.connected_components(h))),
        " ".join(map(str, ids)),
        " ".join(map(str, cuts)),
    )


if __name__ == "__main__":
    g = graph(Path(sys.argv[1]))
    print("seed,cost,initial,largest,cells,cuts", flush=True)
    for i in range(3):
        print(*run(g, i), sep=",", flush=True)


def comparisons(root, read, expect):
    from statistics import median

    rows = read(root / "sndhc.csv", ["seed"])
    expect(rows, ((str(i),) for i in range(3)))
    losses = []
    for row in rows.values():
        cells = list(map(int, row["cells"].split()))
        cuts = list(map(int, row["cuts"].split()))
        largest = int(row["largest"])
        if (
            int(row["initial"]) != 2640
            or not 0 < int(row["cost"]) <= 17998 * 0.2
            or not 0 < largest <= min(2640, 2642 - len(cuts))
            or cells != sorted(set(cells))
            or not cells
            or not 0 <= cells[0] <= cells[-1] < 10000
            or cuts != sorted(set(cuts))
            or not cuts
            or not 0 <= cuts[0] <= cuts[-1] < 2642
        ):
            raise ValueError("Invalid SNDHC trace")
        losses.append((2640 - largest) / 2640)
    yield "Minnesota-R0.005", "GA_SNDHC-loss", median(losses), 0.74
