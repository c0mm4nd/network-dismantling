"""Nonlinear fitness map of Servedio et al. (2025), equation 9."""

from collections.abc import Hashable

import networkx as nx
import numpy as np

from .._api import legacy_attribute, renamed_keywords, selection
from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class FitnessCentrality(NodeSelector):
    """Rank nodes by the sum of reciprocal neighbor fitness plus intrinsic fitness."""

    max_iter = legacy_attribute("max_iterations")

    @renamed_keywords(max_iter="max_iterations")
    def __init__(self, adaptive: bool = False, max_iterations: int = 10000):
        self.adaptive = adaptive
        self.max_iterations = max_iterations

    def scores(self, G: nx.Graph) -> dict[Hashable, float]:
        require_simple_undirected(G)
        if not G:
            return {}
        adjacency = nx.to_scipy_sparse_array(G, weight=None, dtype=float, format="csr")
        previous = np.ones(len(G))
        for _ in range(self.max_iterations):
            updated = 0.01 + adjacency @ (1 / previous)
            if np.max(np.abs(updated - previous) / previous) < 0.01:
                return dict(zip(G, updated.tolist()))
            previous = updated
        raise nx.PowerIterationFailedConvergence(self.max_iterations)

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Rank simple undirected vertices by fitness, recomputing only in adaptive mode.
        """
        if not self.adaptive:
            scores = self.scores(G)
            return sorted(G, key=scores.get, reverse=True)[:budget]
        graph = G.copy()
        selected = []
        for _ in range(min(len(graph), budget)):
            scores = self.scores(graph)
            node = max(graph, key=scores.get)
            graph.remove_node(node)
            selected.append(node)
        return selected
