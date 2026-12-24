"""Recalculated centralities from Holme et al. (2002), doi:10.1103/PhysRevE.65.056109."""

from collections.abc import Hashable

import networkx as nx

from .._api import selection
from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class AdaptiveDegree(NodeSelector):
    """Remove the current highest-degree node (RD), breaking ties in node order."""

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Repeatedly choose the highest degree in the remaining simple undirected graph.
        """
        require_simple_undirected(G)
        graph = G.copy()
        selected = []
        for _ in range(min(budget, len(graph))):
            node, _ = max(graph.degree, key=lambda pair: pair[1])
            selected.append(node)
            graph.remove_node(node)
        return selected


class AdaptiveBetweenness(NodeSelector):
    """Recompute unweighted shortest-path betweenness after every removal (RB)."""

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Recompute betweenness after each removal from a simple undirected graph.
        """
        require_simple_undirected(G)
        graph = G.copy()
        selected = []
        for _ in range(min(budget, len(graph))):
            scores = nx.betweenness_centrality(graph, normalized=False)
            node = max(scores, key=scores.__getitem__)
            selected.append(node)
            graph.remove_node(node)
        return selected
