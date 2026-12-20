"""GreedyCKC, Algorithm 1 of Zhang et al. (AAAI 2017)."""

from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class CollapsedCore(NodeSelector):
    """Maximize the number of other vertices peeled from the current k-core.

    This reference implementation recomputes each candidate's residual core.
    Only explicitly chosen vertices spend the budget. Stop at an empty core.
    """

    def __init__(self, k: int = 2):
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k

    def select(self, G: nx.Graph, num_nodes: int) -> list[Any]:
        require_simple_undirected(G)
        core = nx.k_core(G, self.k) if G else G
        selected = []
        for _ in range(num_nodes):
            if not core:
                break
            best_size = len(core)
            for node in core:
                trial = core.copy()
                trial.remove_node(node)
                residual = nx.k_core(trial, self.k) if trial else trial
                if len(residual) < best_size:
                    choice, next_core = node, residual
                    best_size = len(residual)
                    if not best_size:
                        break
            selected.append(choice)
            core = next_core
        return selected
