"""Greedy k-core minimization by edge removal, Zhu et al., CIKM 2018."""

from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from .edge_selector import EdgeSelector


class GreedyCoreCut(EdgeSelector):
    """Choose an edge that minimizes the size of the residual k-core."""

    def __init__(self, k: int = 2):
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k

    def select(self, G: nx.Graph, num_edges: int) -> list[tuple[Any, Any]]:
        require_simple_undirected(G)
        core = nx.k_core(G, k=self.k) if G else G
        selected = []
        for _ in range(num_edges):
            if not core:
                break
            best_size = len(core) + 1
            for edge in core.edges:
                trial = nx.restricted_view(core, [], [edge])
                size = len(nx.k_core(trial, k=self.k))
                if size < best_size:
                    best_size = size
                    best = edge
            selected.append(best)
            core.remove_edge(*best)
            core = nx.k_core(core, k=self.k)
        return selected
