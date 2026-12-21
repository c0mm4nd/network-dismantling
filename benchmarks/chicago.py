"""Deng et al., Fig. 5(d). Chicago Sketch projection at four circle radii."""

from pathlib import Path
import sys
import networkx as nx
import numpy as np
from network_dismantling.spatial import DisintegrationCircleModel
from .transport import load

BASE = "https://raw.githubusercontent.com/bstabler/TransportationNetworks/master/Chicago-Sketch/ChicagoSketch_"
TARGETS = {0.005: 0.042, 0.01: 0.068, 0.015: 0.098, 0.02: 0.153}


def graph(cache):
    edges = load(
        cache,
        "chinet",
        BASE + "net.tntp",
        "4396bff6101cb5ad3edaf0eb5b9aec051055cb7f0d85be907d24b43f98bf0027",
    )
    pos = load(
        cache,
        "chinode",
        BASE + "node.tntp",
        "21e7f3a0f033ad731ba9e7424607fcddea105c0fb3571410307839d3972393f1",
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
    if len(g) != 933 or not nx.is_connected(g):
        raise ValueError("Unexpected Chicago graph")
    return g


if __name__ == "__main__":
    print("radius,seed,removed,largest", flush=True)
    for r in TARGETS:
        for seed in range(3):
            g = graph(Path(sys.argv[1]))
            model = DisintegrationCircleModel(
                grid_size=1000,
                radius=r,
                num_circles=10,
                max_iterations=150,
                num_candidates=100,
            )
            cuts = model.select_lcc(g, seed=seed)
            g.remove_nodes_from(cuts)
            print(
                r,
                seed,
                len(cuts),
                max(map(len, nx.connected_components(g))),
                sep=",",
                flush=True,
            )


def comparisons(root, read, expect):
    from statistics import median

    rows = read(root / "chicago.csv", ["radius", "seed"])
    expect(rows, ((str(r), str(i)) for r in TARGETS for i in range(3)))
    for row in rows.values():
        if not 0 < int(row["largest"]) <= 933 - int(row["removed"]) < 933:
            raise ValueError("Invalid Chicago deletion")
    for r, reduction in TARGETS.items():
        size = median(int(rows[str(r), str(i)]["largest"]) for i in range(3))
        yield f"Chicago-r{r}", "DisintegrationCircleModel-LCC", size / 933, 1 - reduction
