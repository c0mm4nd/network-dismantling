"""Embedding-aided network dismantling (2023), Laplacian bond variant."""

import random
from collections.abc import Hashable

import networkx as nx

from .._api import selection
from ..utils.common import require_simple_undirected
from .edge_selector import EdgeSelector


class LaplacianEdgeDismantling(EdgeSelector):
    """Recursively bisect a largest component using the combinatorial Laplacian."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    @selection("num_edges", edges=True)
    def select(self, G: nx.Graph, budget: int) -> list[tuple[Hashable, Hashable]]:
        """Return up to budget edge pairs in removal order.

        Split the largest component with Laplacian edge cuts. Requires a simple
        undirected graph.
        """
        require_simple_undirected(G)
        graph = G.copy()
        rng = random.Random(self.seed)
        result = []
        while len(result) < budget and graph.number_of_edges():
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
            result.extend(cuts[: budget - len(result)])
            graph.remove_edges_from(cuts)
        return result
