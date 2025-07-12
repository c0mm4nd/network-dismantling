from typing import Any, List
import networkx as nx

from .node_selector import NodeSelector


class Betweenness(NodeSelector):
    def select(self, G: nx.Graph, num_nodes: int) -> List[Any]:
        betweenness = nx.betweenness_centrality(G)
        return sorted(betweenness.keys(), key=lambda x: betweenness[x], reverse=True)[:num_nodes]


class Degree(NodeSelector):
    def select(self, G: nx.Graph, num_nodes: int) -> List[Any]:
        # Sort by degree and return only node IDs
        degree_sorted = sorted(G.degree(), key=lambda x: x[1], reverse=True)  # type: ignore
        return [node for node, degree in degree_sorted[:num_nodes]]
