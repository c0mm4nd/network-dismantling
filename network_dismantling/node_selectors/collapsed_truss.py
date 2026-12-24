"""Greedy collapsed k-truss, Zhang et al., doi:10.1109/TKDE.2018.2880976."""

from collections import Counter, defaultdict
from collections.abc import Hashable

import networkx as nx

from .._api import selection
from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


def _cascade(adj, support, start, weak, minimum):
    """Peel deficient edges after removing start without copying the graph."""
    pending = list(weak)
    queued = set(pending)
    peeled = set()
    degree_loss = Counter()
    support_loss = Counter()
    while pending:
        x, y = pending.pop()
        peeled.add((x, y))
        degree_loss[x] += 1
        degree_loss[y] += 1
        for z in adj[x] & adj[y]:
            if z == start:
                continue
            left = (min(x, z), max(x, z))
            right = (min(y, z), max(y, z))
            if left in peeled or right in peeled:
                continue
            for e in (left, right):
                if e in queued:
                    continue
                u, v = e
                support_loss[e] += 1
                # Each remaining edge loses at most one triangle directly
                # through start. Account for it lazily, once per edge.
                direct = u in adj[start] and v in adj[start]
                if support[e] - direct - support_loss[e] < minimum:
                    pending.append(e)
                    queued.add(e)
    followers = {
        u for u, lost in degree_loss.items() if lost + (u in adj[start]) == len(adj[u])
    }
    return followers, peeled


class CollapsedTruss(NodeSelector):
    """Choose a vertex whose removal expels the most other vertices from a k-truss.

    Use the third vertices of triangles on minimum-support edges as candidates
    (Theorem 9). Only explicit selections spend budget. Set
    paper_order=True to prioritize vertices opposite more weak edges.
    The default breaks ties in initial truss order.
    """

    def __init__(self, k: int = 3, *, paper_order=False):
        if k < 3:
            raise ValueError("k must be at least 3")
        self.k = k
        self.paper_order = paper_order

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Reduce the k-truss until no eligible vertex remains. Requires a simple
        undirected graph.
        """
        require_simple_undirected(G)
        truss = nx.k_truss(G, self.k)
        ids = {v: i for i, v in enumerate(truss)}
        labels = list(truss)
        adj = {ids[v]: {ids[u] for u in truss[v]} for v in truss}
        minimum = self.k - 2
        selected = []
        for _ in range(budget):
            if not adj:
                break
            weak = defaultdict(list)
            support = {}
            for u in adj:
                for v in adj[u]:
                    if u < v:
                        common = adj[u] & adj[v]
                        support[u, v] = len(common)
                        if len(common) == minimum:
                            for w in common:
                                weak[w].append((u, v))
            choice = next(iter(adj))
            most = -1
            dropped = set()
            skipped = set()
            order = (
                sorted(adj, key=lambda v: len(weak.get(v, ())), reverse=True)
                if self.paper_order
                else adj
            )
            for v in order:
                if v in skipped or v not in weak:
                    continue
                followers, edges = _cascade(adj, support, v, weak[v], minimum)
                skipped.update(followers)
                if len(followers) > most:
                    most = len(followers)
                    choice, dropped = v, edges
            # When every score is zero, still commit all edges lost through
            # the first vertex, even if none of their endpoints disappears.
            if not self.paper_order and most == 0 and choice != next(iter(adj)):
                choice = next(iter(adj))
                _, dropped = _cascade(adj, support, choice, weak[choice], minimum)
            selected.append(labels[choice])
            for u in adj.pop(choice):
                adj[u].remove(choice)
            for u, v in dropped:
                adj[u].remove(v)
                adj[v].remove(u)
            adj = {v: nbrs for v, nbrs in adj.items() if nbrs}
        return selected
