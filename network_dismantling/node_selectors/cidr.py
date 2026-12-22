"""Collective influence with disjoint-set reinsertion, doi:10.1038/s41598-018-32874-5."""

from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from ._cidr import _candidates, _reinsert
from .influence import CollectiveInfluence
from .node_selector import NodeSelector


class CIDR(NodeSelector):
    """Reorder a CI removal set by minimizing the number of rejoined nodes.

    By default the candidate set uses the supplied budget. A larger pool_size
    allows reinsertion to change which nodes appear in the returned prefix.
    """

    def __init__(
        self, radius: int = 2, pool_size: int | None = None, *, paper: bool = False
    ):
        if radius < 0 or (pool_size is not None and pool_size < 1):
            raise ValueError("Expected nonnegative radius and positive pool_size")
        if paper and pool_size is not None:
            raise ValueError("The paper protocol determines its own pool size")
        self.paper = paper
        self.ci = CollectiveInfluence(l=radius)
        self.pool_size = pool_size

    def paper_order(self, G: nx.Graph) -> tuple[list[Any], int]:
        """Return the full ranking and CI pool size using Zhu's ER protocol.

        Check LCC every 1% of N removals and reinsert 0.1% of the initial
        pool per batch. Append vertices outside the pool in input order.
        """
        require_simple_undirected(G)
        labels = list(G)
        index = {v: i for i, v in enumerate(labels)}
        adj = [{index[u] for u in G[v]} for v in labels]
        removed = _candidates(adj, self.ci.l)
        ranking = _reinsert(adj, removed)
        excluded = set(removed)
        ranking.extend(i for i in range(len(G)) if i not in excluded)
        return [labels[i] for i in ranking], len(removed)

    def select(self, G: nx.Graph, num_nodes: int) -> list[Any]:
        require_simple_undirected(G)
        if num_nodes <= 0:
            return []
        if self.paper:
            return self.paper_order(G)[0][:num_nodes]
        budget = min(len(G), max(num_nodes, self.pool_size or 0))
        pending = dict.fromkeys(self.ci.select(G, budget))
        active = set(G).difference(pending)
        parts = nx.utils.UnionFind(active)
        for u, v in G.edges:
            if u in active and v in active:
                parts.union(u, v)

        def rejoined(v: Any) -> int:
            roots = {parts[u] for u in G[v] if u in active}
            return sum(parts.weights[root] for root in roots)

        restored = []
        while pending:
            node = min(pending, key=rejoined)
            del pending[node]
            parts.union(node, *(u for u in G[node] if u in active))
            active.add(node)
            restored.append(node)
        return restored[::-1][:num_nodes]
