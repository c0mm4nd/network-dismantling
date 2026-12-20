"""Directed critical nodes via pairwise strong connectivity (ACM JEA, 2018)."""

from math import comb
from typing import Any

import networkx as nx

from ..node_selectors.node_selector import NodeSelector


class StrongPairGreedy(NodeSelector):
    """Greedily minimize pairs in the same strongly connected component."""

    def select(self, G: nx.DiGraph, num_nodes: int) -> list[Any]:
        if not G.is_directed():
            raise nx.NetworkXNotImplemented("Expected a directed graph")
        graph = G.copy()
        selected = []

        def pairs_without(v):
            trial = nx.restricted_view(graph, [v], [])
            return sum(comb(len(c), 2) for c in nx.strongly_connected_components(trial))

        for _ in range(num_nodes):
            candidates = set().union(
                *(c for c in nx.strongly_connected_components(graph) if len(c) > 1)
            )
            if not candidates:
                break
            best = min((v for v in graph if v in candidates), key=pairs_without)
            graph.remove_node(best)
            selected.append(best)
        return selected
