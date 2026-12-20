"""Nonlinear fitness map of Servedio et al. (2025), equation 9."""

from typing import Any

import networkx as nx
import numpy as np

from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class FitnessCentrality(NodeSelector):
    """Rank nodes by the sum of reciprocal neighbor fitness plus intrinsic fitness."""

    def __init__(self, adaptive: bool = False, max_iter: int = 10000):
        self.adaptive = adaptive
        self.max_iter = max_iter

    def scores(self, G: nx.Graph) -> dict[Any, float]:
        require_simple_undirected(G)
        if not G:
            return {}
        adjacency = nx.to_scipy_sparse_array(G, weight=None, dtype=float, format="csr")
        previous = np.ones(len(G))
        for _ in range(self.max_iter):
            updated = 0.01 + adjacency @ (1 / previous)
            if np.max(np.abs(updated - previous) / previous) < 0.01:
                return dict(zip(G, updated.tolist()))
            previous = updated
        raise nx.PowerIterationFailedConvergence(self.max_iter)

    def select(self, G: nx.Graph, num_nodes: int) -> list[Any]:
        if num_nodes <= 0:
            return []
        if not self.adaptive:
            scores = self.scores(G)
            return sorted(G, key=scores.get, reverse=True)[:num_nodes]
        graph = G.copy()
        selected = []
        for _ in range(min(len(graph), num_nodes)):
            scores = self.scores(graph)
            node = max(graph, key=scores.get)
            graph.remove_node(node)
            selected.append(node)
        return selected
