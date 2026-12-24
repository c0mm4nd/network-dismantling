"""Girvan & Newman (2002), doi:10.1073/pnas.122653799."""

from collections.abc import Hashable, Iterator
from itertools import islice

import networkx as nx

from .._api import selection
from ..utils.common import require_simple_undirected
from .edge_selector import EdgeSelector


class GirvanNewman(EdgeSelector):
    """Cut a maximum edge-betweenness edge and recompute shortest paths.

    The NetworkX default and optional igraph backend both start in graph
    edge order. Floating point roundoff may resolve near ties differently.
    """

    def __init__(self, *, backend="networkx"):
        if backend not in ("networkx", "igraph"):
            raise ValueError("Expected networkx or igraph")
        self.backend = backend

    def iter_cuts(self, G: nx.Graph) -> Iterator[tuple[Hashable, Hashable]]:
        """Yield individual cuts so callers can stop at a target partition."""
        require_simple_undirected(G)
        if self.backend == "igraph":
            import igraph as ig

            ids = {v: i for i, v in enumerate(G)}
            edges = list(G.edges)
            z = ig.Graph(len(ids), [(ids[u], ids[v]) for u, v in edges])
            while edges:
                scores = z.edge_betweenness(directed=False)
                i = max(range(len(edges)), key=scores.__getitem__)
                z.delete_edges(i)
                yield edges.pop(i)
            return
        graph = G.copy()
        while graph.size():
            scores = nx.edge_betweenness_centrality(graph, normalized=False)
            edge = max(scores, key=scores.__getitem__)
            graph.remove_edge(*edge)
            yield edge

    @selection("num_edges", edges=True)
    def select(self, G: nx.Graph, budget: int) -> list[tuple[Hashable, Hashable]]:
        """Return up to budget edge pairs in removal order.

        Recompute unweighted edge betweenness after every cut on a simple undirected
        graph.
        """
        require_simple_undirected(G)
        return list(islice(self.iter_cuts(G), max(0, min(budget, G.size()))))
