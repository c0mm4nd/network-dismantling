"""Greedy collapsed k-truss, Zhang et al., doi:10.1109/TKDE.2018.2880976."""

from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class CollapsedTruss(NodeSelector):
    """Choose a vertex whose removal expels the most other vertices from a k-truss.

    Enumerate all candidates at each step. Edge support must be at least k - 2.
    The truss is used only for scoring. Followers remain in the operator output.
    """

    def __init__(self, k: int = 3):
        if k < 3:
            raise ValueError("k must be at least 3")
        self.k = k

    def select(self, G: nx.Graph, num_nodes: int) -> list[Any]:
        require_simple_undirected(G)
        truss = nx.k_truss(G, self.k)
        selected = []
        for _ in range(num_nodes):
            if not truss:
                break
            best_size = len(truss)
            for node in truss:
                trial = truss.copy()
                trial.remove_node(node)
                residual = nx.k_truss(trial, self.k)
                if len(residual) < best_size:
                    choice, next_truss = node, residual
                    best_size = len(residual)
                    if not best_size:
                        break
            selected.append(choice)
            truss = next_truss
        return selected
