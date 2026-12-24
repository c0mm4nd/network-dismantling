"""Wang et al., Table II. Ten circles on the Minnesota road network."""

import sys
from io import BytesIO
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.io import loadmat

from network_dismantling.selector import selector_id
from network_dismantling.spatial import RegionCentralityRSD, RegionCentralityRSE

from .cache import load

TARGETS = {RegionCentralityRSD: 1469, RegionCentralityRSE: 1620}


def graph(cache):
    payload = load(
        cache,
        "minnesota.mat",
        "https://raw.githubusercontent.com/epfl-lts2/pygsp/master/pygsp/data/pointclouds/minnesota.mat",
        "a3cbf534020de2e4cf10fe0d5ba57e903466f5712e757f74e28e0bb91027de08",
    )
    data = loadmat(BytesIO(payload))
    g = nx.from_scipy_sparse_array(data["A"])
    xy = data["xy"]
    nx.set_node_attributes(
        g, dict(enumerate((xy - xy.min(axis=0)) / np.ptp(xy, axis=0))), "pos"
    )
    if (len(g), g.size()) != (2642, 3303):
        raise ValueError("Unexpected Minnesota projection")
    return g


if __name__ == "__main__":
    print("method,radius,seed,removed,components,largest")
    for cls in TARGETS:
        for radius in (0.005, 0.01, 0.02, 0.04):
            for seed in range(3):
                g = graph(Path(sys.argv[1]))
                model = cls(num_circles=10, grid_size=1000, radius=radius)
                if cls is RegionCentralityRSE:
                    cuts = model.select_edges(g, seed=seed)
                    g.remove_edges_from(cuts)
                else:
                    cuts = model.select_circles(g, seed=seed)
                    g.remove_nodes_from(cuts)
                sizes = list(map(len, nx.connected_components(g)))
                print(
                    selector_id(cls),
                    radius,
                    seed,
                    len(cuts),
                    len(sizes),
                    max(sizes),
                    sep=",",
                    flush=True,
                )


def comparisons(root, read, expect):
    from statistics import median

    rows = read(root / "roads.csv", ["method", "radius", "seed"])
    expect(
        rows,
        (
            (selector_id(cls), str(r), str(i))
            for cls in TARGETS
            for r in (0.005, 0.01, 0.02, 0.04)
            for i in range(3)
        ),
    )
    for (name, _, _), row in rows.items():
        removed = int(row["removed"])
        n = 2642 - (removed if name == "RegionCentralityRSD" else 0)
        if not (
            0 < removed < 3303
            and 0 < int(row["largest"]) <= n - int(row["components"]) + 1 <= n
        ):
            raise ValueError("Invalid road network result")
    # The reductions in Table II match the radius 0.04 endpoints in Fig. 6(b).
    for cls, ref in TARGETS.items():
        observed = median(
            int(rows[selector_id(cls), "0.04", str(i)]["largest"]) for i in range(3)
        )
        yield "Minnesota-r0.04", selector_id(cls) + "-LCC", observed / 2642, ref / 2642
