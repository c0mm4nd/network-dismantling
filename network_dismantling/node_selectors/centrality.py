from collections.abc import Hashable

import networkx as nx

from .._api import selection
from .node_selector import NodeSelector


class Betweenness(NodeSelector):
    """Static shortest-path betweenness ranking, ignoring edge weights."""

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Rank vertices once by decreasing unweighted betweenness.
        """
        betweenness = nx.betweenness_centrality(G)
        return sorted(betweenness.keys(), key=lambda x: betweenness[x], reverse=True)[:budget]


class Degree(NodeSelector):
    """Static degree ranking with NetworkX node order as the tie breaker."""

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Rank vertices once by decreasing degree, breaking ties in graph order.
        """
        # Sort by degree and return only node IDs
        degree_sorted = sorted(G.degree(), key=lambda x: x[1], reverse=True)  # type: ignore
        return [node for node, degree in degree_sorted[:budget]]
