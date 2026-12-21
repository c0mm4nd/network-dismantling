"""Shen et al., Fig. 1c. Compare a cost-constrained GA run with illustrated OS6."""

from contextlib import redirect_stdout
from pathlib import Path
import random
import sys
import networkx as nx
import numpy as np
from network_dismantling.spatial import GA_SNDHC
from .transport import load

BASE = "https://raw.githubusercontent.com/bstabler/TransportationNetworks/master/SiouxFalls/SiouxFalls_"


def graph(cache):
    edges = load(
        cache,
        "sfnet",
        BASE + "net.tntp",
        "ace99b24cec69c273ff0cf3d6d074110177f0cc0ae24b0c7a9f4f4cb5e27635c",
    )
    pos = load(
        cache,
        "sfnode",
        BASE + "node.tntp",
        "91c0b954dcfc6f6f08f48de1ce9d245261f5188a33aef76acf3ce1fff0809969",
    )
    g = nx.Graph(
        tuple(map(int, l.split()[:2]))
        for l in edges.decode().splitlines()
        if l.strip() and l.strip()[0].isdigit()
    )
    xy = np.loadtxt(pos.decode().splitlines(), skiprows=1, usecols=(0, 1, 2))
    coords = xy[:, 1:]
    nx.set_node_attributes(
        g,
        dict(
            zip(
                xy[:, 0].astype(int),
                (coords - coords.min(axis=0)) / np.ptp(coords, axis=0),
            )
        ),
        "pos",
    )
    if (len(g), g.size()) != (24, 38):
        raise ValueError("Unexpected Sioux Falls graph")
    return g


if __name__ == "__main__":
    print("seed,nodes,cost,largest", flush=True)
    for seed in range(3):
        g = graph(Path(sys.argv[1]))
        random.seed(seed)
        np.random.seed(seed)
        with redirect_stdout(sys.stderr):
            cuts = GA_SNDHC(
                grid_size=10,
                radius=0.1,
                num_circles=10,
                cost_constraint_alpha=0.5,
                cost_parameter_p=1,
            ).select(g, 24)
        cost = sum(g.degree[v] for v in cuts)
        g.remove_nodes_from(cuts)
        print(
            seed,
            " ".join(map(str, cuts)),
            cost,
            max(map(len, nx.connected_components(g))),
            sep=",",
            flush=True,
        )

# Edges for offline verification of the residual graphs.
EDGES = [
    (1, 2),
    (1, 3),
    (2, 6),
    (3, 4),
    (3, 12),
    (4, 5),
    (4, 11),
    (5, 6),
    (5, 9),
    (6, 8),
    (7, 8),
    (7, 18),
    (8, 9),
    (8, 16),
    (9, 10),
    (10, 11),
    (10, 15),
    (10, 16),
    (10, 17),
    (11, 12),
    (11, 14),
    (12, 13),
    (13, 24),
    (14, 15),
    (14, 23),
    (15, 19),
    (15, 22),
    (16, 17),
    (16, 18),
    (17, 19),
    (18, 20),
    (19, 20),
    (20, 21),
    (20, 22),
    (21, 22),
    (21, 24),
    (22, 23),
    (23, 24),
]


def comparisons(root, read, expect):
    from statistics import median

    rows = read(root / "sioux.csv", ["seed"])
    expect(rows, ((str(i),) for i in range(3)))
    results = []
    for row in rows.values():
        g = nx.Graph(EDGES)
        cuts = list(map(int, row["nodes"].split()))
        cost = sum(g.degree[v] for v in cuts)
        g.remove_nodes_from(cuts)
        size = max(map(len, nx.connected_components(g)))
        if (
            cost != int(row["cost"])
            or cost > 38
            or len(set(cuts)) != len(cuts)
            or size != int(row["largest"])
        ):
            raise ValueError("Invalid Sioux Falls cut")
        results.append(size)
    # OS6 illustrates a reduction by 20 vertices. It is not a published GA mean.
    yield "Sioux-Falls-OS6", "GA_SNDHC-vertices", median(results), 24 - 20
