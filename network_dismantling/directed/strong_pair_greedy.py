"""Directed critical nodes via pairwise strong connectivity (ACM JEA, 2018)."""

from math import comb
from typing import Any

import networkx as nx

from ..node_selectors.node_selector import NodeSelector


class StrongPairGreedy(NodeSelector):
    """Minimize surviving strong pairs, breaking ties by degree within each SCC."""

    def select(self, G: nx.DiGraph, num_nodes: int) -> list[Any]:
        if not G.is_directed():
            raise nx.NetworkXNotImplemented("Expected a directed graph")
        graph = G.copy()
        selected = []

        def pairs_without(v):
            trial = nx.restricted_view(graph, [v], [])
            return sum(comb(len(c), 2) for c in nx.strongly_connected_components(trial))

        for _ in range(num_nodes):
            # Edges leaving an SCC cannot contribute to a mutual path.
            degrees = {}
            for component in nx.strongly_connected_components(graph):
                if len(component) > 1:
                    degrees.update(graph.subgraph(component).degree())
            if not degrees:
                break
            best = min(
                (v for v in graph if v in degrees),
                key=lambda v: (pairs_without(v), -degrees[v]),
            )
            graph.remove_node(best)
            selected.append(best)
        return selected
