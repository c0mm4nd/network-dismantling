"""Greedy k-core minimization by edge removal, Zhu et al., CIKM 2018."""

from collections.abc import Hashable

import networkx as nx

from .._api import selection
from ..utils.common import require_simple_undirected
from ..utils.core import lost_vertices
from .edge_selector import EdgeSelector


class GreedyCoreCut(EdgeSelector):
    """Choose an edge that minimizes the size of the residual k-core."""

    def __init__(self, k: int = 2):
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k

    @selection("num_edges", edges=True)
    def select(self, G: nx.Graph, budget: int) -> list[tuple[Hashable, Hashable]]:
        """Return up to budget edge pairs in removal order.

        Greedily collapse the k-core, stopping when it disappears. Requires a simple
        undirected graph.
        """
        require_simple_undirected(G)
        core = nx.k_core(G, k=self.k) if G else G
        selected = []
        for _ in range(budget):
            if not core:
                break
            # Cutting an edge can only trigger peeling at a degree-k
            # endpoint. Once that endpoint falls, its whole cascade is
            # independent of which incident edge was cut.
            best = next(iter(core.edges))
            removed = set()
            seen = set()
            degree = dict(core.degree)
            for u, v in core.edges:
                if degree[u] == self.k:
                    start = u
                elif degree[v] == self.k:
                    start = v
                else:
                    continue
                if start in seen:
                    continue
                cascade = lost_vertices(core.adj, start, self.k)
                seen.update(cascade)
                if len(cascade) > len(removed):
                    removed, best = cascade, (u, v)
            selected.append(best)
            if removed:
                core.remove_nodes_from(removed)
            else:
                core.remove_edge(*best)
        return selected
