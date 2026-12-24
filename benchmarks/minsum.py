"""Huang et al. (2024), Table 1, 1% largest-component target on Grid."""

import networkx as nx

from network_dismantling.node_selectors import MinSum

from .review import graph


def evaluate(g, seed):
    limit = len(g) // 100
    model = MinSum(
        max_iterations=500, tree_break_size=limit, reinsertion_size=limit, seed=seed
    )
    order = model.dismantling_set(g)
    h = g.copy()
    h.remove_nodes_from(order)
    return seed, len(order), max(map(len, nx.connected_components(h)))


if __name__ == "__main__":
    g = graph("opsahl-powergrid")
    print("seed,removed,largest")
    for seed in range(3):
        print(*evaluate(g, seed), sep=",", flush=True)
