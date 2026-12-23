"""Supplementary forest diagnostic, excluded from BPDH selection."""

from typing import List, Tuple
import networkx as nx
from network_dismantling.utils.common import require_simple_undirected


def refine_forest_cut(G: nx.Graph, cuts, max_component: int) -> List[Tuple]:
    """Restore redundant edges in reverse order after either forest heuristic.

    Require a feasible forest first. A restored edge must join two trees
    whose combined size fits the bound. Further merges can only reduce
    feasibility, so every retained cut is necessary in the final forest.
    """
    require_simple_undirected(G)
    if max_component < 1:
        raise ValueError("Expected a positive component bound")
    residual = G.copy()
    order = list(cuts)
    for u, v in order:
        if not residual.has_edge(u, v):
            raise ValueError("Missing or repeated cut edge")
        residual.remove_edge(u, v)

    trees = nx.utils.UnionFind(G)

    def join(u, v):
        a, b = trees[u], trees[v]
        if a == b or trees.weights[a] + trees.weights[b] > max_component:
            return False
        trees.union(a, b)
        return True

    for u, v in residual.edges:
        if not join(u, v):
            raise ValueError("Cuts must leave a forest within the component bound")
    remaining = [(u, v) for u, v in reversed(order) if not join(u, v)]
    return remaining[::-1]
