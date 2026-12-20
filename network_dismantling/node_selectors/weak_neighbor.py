"""Weak-neighbor heuristic, Schmidt et al., doi:10.1103/PhysRevE.99.022310."""

from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class WeakNeighbor(NodeSelector):
    """Remove nodes whose neighbors have relatively low degree in the k-core."""

    def __init__(self, k: int = 2):
        if k < 2:
            raise ValueError("k must be at least 2")
        self.k = k

    def select(self, G: nx.Graph, num_nodes: int) -> list[Any]:
        require_simple_undirected(G)
        graph = G.copy()
        selected = []
        for _ in range(num_nodes):
            if not graph:
                break
            graph = nx.k_core(graph, k=self.k)
            if not graph:
                break
            means = nx.average_neighbor_degree(graph)
            node = max(graph, key=lambda v: graph.degree[v] - means[v])
            graph.remove_node(node)
            selected.append(node)
        return selected
