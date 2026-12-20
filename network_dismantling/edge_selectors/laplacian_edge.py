"""Embedding-aided network dismantling (2023), Laplacian bond variant."""

import random
from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from .edge_selector import EdgeSelector


class LaplacianEdgeDismantling(EdgeSelector):
    """Recursively bisect a largest component using the combinatorial Laplacian."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def select(self, G: nx.Graph, num_edges: int) -> list[tuple[Any, Any]]:
        require_simple_undirected(G)
        graph = G.copy()
        rng = random.Random(self.seed)
        result = []
        while len(result) < num_edges and graph.number_of_edges():
            largest = max(nx.connected_components(graph), key=len)
            component = graph.subgraph(largest)
            vector = nx.fiedler_vector(
                component, weight=None, method="tracemin_lu", seed=self.seed
            )
            positive = {node for node, x in zip(component, vector) if x > 0}
            cuts = [
                (u, v) for u, v in component.edges if (u in positive) != (v in positive)
            ]
            if not cuts:
                raise nx.NetworkXError("Fiedler vector failed to bisect the component")
            rng.shuffle(cuts)
            result.extend(cuts[: num_edges - len(result)])
            graph.remove_edges_from(cuts)
        return result
