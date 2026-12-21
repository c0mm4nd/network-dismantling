"""Zdeborová et al. Table 1. Compare counts on the bundled Grid graph."""

import networkx as nx
from network_dismantling.node_selectors import CollectiveInfluence, CoreHD
from .review import graph


def evaluate(g):
    for seed in range(3):
        model = CoreHD(seed)
        cuts = model.decycle(g)
        residual = g.copy()
        residual.remove_nodes_from(cuts)
        assert nx.is_forest(residual)
        selected = model.dismantling_set(g)
        residual = g.copy()
        residual.remove_nodes_from(selected)
        assert max(map(len, nx.connected_components(residual))) <= 0.01 * len(g)
        yield seed, len(cuts), len(selected)
    residual = g.copy()
    for j, v in enumerate(CollectiveInfluence(l=4).select(g, 650), 1):
        residual.remove_node(v)
        if max(map(len, nx.connected_components(residual))) <= 0.01 * len(g):
            yield "CI4", "", j
            return
    raise ValueError("The first 650 removals missed the 1% target")


if __name__ == "__main__":
    print("seed,decycling,dismantling")
    for row in evaluate(graph("opsahl-powergrid")):
        print(*row, sep=",", flush=True)
