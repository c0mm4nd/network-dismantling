"""Wu et al., Tables 2 and 3. One row per independent Louvain seed."""

import networkx as nx

from .review import graph
from network_dismantling.edge_selectors import CEP


def evaluate(g, cuts, threshold=0.01):
    """Recover all post-deletion component sizes with one reverse traversal."""
    residual = g.copy()
    residual.remove_edges_from(cuts)
    groups = nx.utils.UnionFind(g)
    for u, v in residual.edges:
        groups.union(u, v)
    largest = max(groups.weights.values())
    sizes = []
    for u, v in reversed(cuts):
        sizes.append(largest)
        groups.union(u, v)
        largest = max(largest, groups.weights[groups[u]])
    area = 0
    for i, size in enumerate(reversed(sizes), 1):
        area += size
        if size <= threshold * len(g):
            return i / g.size(), area / (len(g) * g.size())
    raise ValueError("No qualifying prefix")


if __name__ == "__main__":
    g = graph("opsahl-powergrid")
    print("seed,fraction,robustness")
    for seed in range(300):
        method = CEP(random_state=seed)
        print(seed, *evaluate(g, method.select(g, g.size())), sep=",", flush=True)
