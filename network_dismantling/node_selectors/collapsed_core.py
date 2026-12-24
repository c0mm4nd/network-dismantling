"""GreedyCKC, Algorithm 1 of Zhang et al. (AAAI 2017)."""

from collections import Counter
from collections.abc import Hashable

import networkx as nx

from .._api import selection
from ..utils.common import require_simple_undirected
from ..utils.core import lost_vertices
from .node_selector import NodeSelector


class CollapsedCore(NodeSelector):
    """Choose a vertex with the most followers in the current k-core.

    Only a neighbor of a degree-k vertex can start a cascade. Count losses
    locally, and commit only the winning cascade. Set paper_order=True
    to prioritize neighbors of more degree-k vertices. The default breaks
    ties in initial core order.
    """

    def __init__(self, k: int = 2, *, paper_order=False):
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k
        self.paper_order = paper_order

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Reduce the k-core until no eligible vertex remains. Requires a simple
        undirected graph.
        """
        require_simple_undirected(G)
        core = nx.k_core(G, self.k) if G else G
        adj = {v: set(core[v]) for v in core}
        selected = []
        for _ in range(budget):
            if not adj:
                break
            candidates = Counter(
                v
                for neighbors in adj.values()
                if len(neighbors) == self.k
                for v in neighbors
            )
            choice = next(iter(adj))
            best = {choice}
            skipped = set()
            order = (
                sorted(adj, key=candidates.__getitem__, reverse=True)
                if self.paper_order
                else adj
            )
            for v in order:
                if v not in candidates or v in skipped:
                    continue
                removed = lost_vertices(adj, v, self.k)
                # The followers of a follower cannot escape this cascade.
                skipped.update(removed)
                if len(removed) > len(best):
                    choice, best = v, removed
            selected.append(choice)
            for v in best:
                for u in adj.pop(v):
                    if u in adj:
                        adj[u].remove(v)
        return selected
