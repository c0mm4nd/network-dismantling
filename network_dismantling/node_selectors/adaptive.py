"""Recalculated centralities from Holme et al. (2002), doi:10.1103/PhysRevE.65.056109."""

from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class AdaptiveDegree(NodeSelector):
    """Remove the current highest-degree node (RD), breaking ties in node order."""

    def select(self, G: nx.Graph, num_nodes: int) -> list[Any]:
        require_simple_undirected(G)
        graph = G.copy()
        selected = []
        for _ in range(min(num_nodes, len(graph))):
            node, _ = max(graph.degree, key=lambda pair: pair[1])
            selected.append(node)
            graph.remove_node(node)
        return selected


class AdaptiveBetweenness(NodeSelector):
    """Recompute unweighted shortest-path betweenness after every removal (RB)."""

    def select(self, G: nx.Graph, num_nodes: int) -> list[Any]:
        require_simple_undirected(G)
        graph = G.copy()
        selected = []
        for _ in range(min(num_nodes, len(graph))):
            scores = nx.betweenness_centrality(graph, normalized=False)
            node = max(scores, key=scores.__getitem__)
            selected.append(node)
            graph.remove_node(node)
        return selected
