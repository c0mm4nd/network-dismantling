"""Fixed Force Path Cut cases replayed with Miller et al.'s PATHATTACK release."""

from network_dismantling.selector import selector_id
from contextlib import redirect_stdout
from itertools import islice
from pathlib import Path
import sys
import random
import networkx as nx
import numpy as np

from network_dismantling.edge_selectors import (
    PathAttackLPSelector,
    PathAttackGreedySelector,
    NaiveEdgeCutSelector,
    EigenScoreCutSelector,
)

METHODS = (
    PathAttackLPSelector,
    PathAttackGreedySelector,
    NaiveEdgeCutSelector,
    EigenScoreCutSelector,
)


def cases():
    # Miller et al., TKDD Fig. 2. Route lengths differ, all removals cost one.
    g = nx.Graph()
    g.add_nodes_from(range(9))
    g.add_weighted_edges_from(
        [
            (0, 1, 1),
            (1, 5, 1),
            (5, 8, 5),
            (0, 2, 2),
            (2, 7, 1),
            (0, 3, 1),
            (3, 7, 2),
            (0, 4, 1),
            (4, 7, 1),
            (7, 8, 1),
            (5, 6, 1),
            (6, 7, 1),
        ]
    )
    nx.set_edge_attributes(g, 1, "cost")
    yield "Miller-Fig2", g, [0, 1, 5, 8]
    for s, t in [(0, 33), (1, 32), (4, 25)]:
        g = nx.karate_club_graph()
        nx.set_edge_attributes(g, 1, "weight")
        nx.set_edge_attributes(g, 1, "cost")
        paths = list(islice(nx.shortest_simple_paths(g, s, t, weight="weight"), 20))
        for index in (5, 10, 20):
            yield f"Karate-{s}-{t}-{index}", g, paths[index - 1]


def cost(g, path, cuts):
    h = g.copy()
    for u, v in cuts:
        h.remove_edge(u, v)
    if list(
        islice(nx.all_shortest_paths(h, path[0], path[-1], weight="weight"), 2)
    ) != [path]:
        raise ValueError("Desired path is not uniquely shortest")
    return sum(g.edges[e]["cost"] for e in cuts)


def reference(directory):
    sys.path.insert(0, str(directory.resolve()))
    # The 2021 eigen baseline still calls ndarray.astype(np.float).
    np.float = float
    import algorithms as upstream

    for name, g, p in cases():
        for cls, call in zip(
            METHODS,
            (
                lambda: upstream.PATHATTACK_LP(g.copy(), p[0], p[-1], p),
                lambda: upstream.PATHATTACK_Greedy(g.copy(), p[0], p[-1], p),
                lambda: upstream.naive_edge_cut(g.copy(), p, False, False),
                lambda: upstream.eigen_score_cut(g.copy(), p, False, False, False),
            ),
            strict=True,
        ):
            np.random.seed(0)
            random.seed(0)
            with redirect_stdout(sys.stderr):
                cuts = call()["edges_removed"]
            cost(g, p, cuts)
            yield name, selector_id(cls), " ".join(map(str, p)), " ".join(
                f"{u}-{v}" for u, v in cuts
            )


if __name__ == "__main__":
    print("graph,method,path,cuts")
    for row in reference(Path(sys.argv[1])):
        print(*row, sep=",", flush=True)


def comparisons(root, read, expect):
    rows = read(root / "routes.csv", ["graph", "method"])
    expect(rows, ((name, selector_id(cls)) for name, _, _ in cases() for cls in METHODS))
    for name, g, p in cases():
        for cls in METHODS:
            row = rows[name, selector_id(cls)]
            if list(map(int, row["path"].split())) != p:
                raise ValueError("Different protected path")
            cuts = [tuple(map(int, e.split("-"))) for e in row["cuts"].split()]
            ref = cost(g, p, cuts)
            with redirect_stdout(sys.stderr):
                local = cls(p[0], p[-1], p).select(g.copy(), g.size())
            yield name, selector_id(cls) + "-cost", cost(g, p, local), ref
