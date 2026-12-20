"""Girvan & Newman (2002), doi:10.1073/pnas.122653799."""

from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from .edge_selector import EdgeSelector


class GirvanNewman(EdgeSelector):
    """Return the first k edge cuts, including cuts that do not split a component.

    Each step counts shortest paths again on the residual unweighted graph.
    Ties follow NetworkX edge order.
    """

    def select(self, G: nx.Graph, num_edges: int) -> list[tuple[Any, Any]]:
        require_simple_undirected(G)
        graph = G.copy()
        selected = []
        for _ in range(min(num_edges, graph.number_of_edges())):
            scores = nx.edge_betweenness_centrality(graph, normalized=False)
            edge = max(scores, key=scores.__getitem__)
            selected.append(edge)
            graph.remove_edge(*edge)
        return selected
