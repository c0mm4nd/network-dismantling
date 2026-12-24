from collections.abc import Hashable
from typing import Any, List
import networkx as nx

from .._api import selection
from .node_selector import NodeSelector


class Betweenness(NodeSelector):
    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Rank vertices once by decreasing unweighted betweenness.
        """
        betweenness = nx.betweenness_centrality(G)
        return sorted(betweenness.keys(), key=lambda x: betweenness[x], reverse=True)[:budget]


class Degree(NodeSelector):
    def select(self, G: nx.Graph, num_nodes: int) -> List[Any]:
        # Sort by degree and return only node IDs
        degree_sorted = sorted(G.degree(), key=lambda x: x[1], reverse=True)  # type: ignore
        return [node for node, degree in degree_sorted[:num_nodes]]
