"""Weak-neighbor heuristic, Schmidt et al., doi:10.1103/PhysRevE.99.022310."""

from collections.abc import Hashable
from heapq import heappop, heappush

import networkx as nx

from .._api import selection
from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class WeakNeighbor(NodeSelector):
    """Remove nodes whose neighbors have relatively low degree in the k-core."""

    def __init__(self, k: int = 2):
        if k < 2:
            raise ValueError("k must be at least 2")
        self.k = k

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Remove weak neighbors until the target core disappears. Requires a simple
        undirected graph.
        """
        require_simple_undirected(G)
        if not G:
            return []
        core = nx.k_core(G, k=self.k)
        adj = {v: set(core[v]) for v in core}
        rank = {v: i for i, v in enumerate(core)}
        version = dict.fromkeys(core, 0)
        heap = []

        def update(v):
            d = len(adj[v])
            penalty = sum(len(adj[u]) for u in adj[v]) / d - d
            version[v] += 1
            heappush(heap, (penalty, rank[v], version[v], v))

        for v in core:
            update(v)
        selected = []
        while heap and len(selected) < budget:
            _, _, rev, cut = heappop(heap)
            if cut not in adj or version[cut] != rev:
                continue
            selected.append(cut)
            # Peel the entire cascade before scoring the residual core.
            pending = [cut]
            changed = set()
            while pending:
                v = pending.pop()
                for u in adj.pop(v):
                    adj[u].remove(v)
                    if len(adj[u]) == self.k - 1:
                        pending.append(u)
                    changed.add(u)
            # A score depends only on the vertex and its neighbors' degrees.
            changed = {v for v in changed if v in adj}
            affected = changed.copy()
            for v in changed:
                affected.update(adj[v])
            for v in affected:
                update(v)
        return selected
