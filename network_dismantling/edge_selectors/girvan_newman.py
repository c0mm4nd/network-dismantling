"""Girvan & Newman (2002), doi:10.1073/pnas.122653799."""

from itertools import islice
from typing import Any, Iterator

import networkx as nx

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

    def iter_cuts(self, G: nx.Graph) -> Iterator[tuple[Any, Any]]:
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

    def select(self, G: nx.Graph, num_edges: int) -> list[tuple[Any, Any]]:
        require_simple_undirected(G)
        return list(islice(self.iter_cuts(G), max(0, min(num_edges, G.size()))))

    @staticmethod
    def refine_partition(G, groups):
        """Optional local search increasing modularity at fixed group count.

        Use the original, unweighted graph. Never move a singleton. Only
        accept strictly positive changes, using integer arithmetic for ties.
        """
        require_simple_undirected(G)
        parts = [set(c) for c in groups]
        if any(not c for c in parts) or not nx.community.is_partition(G, parts):
            raise ValueError("Expected nonempty disjoint groups covering the graph")
        membership = {v: i for i, c in enumerate(parts) for v in c}
        volumes = [sum(G.degree[v] for v in c) for c in parts]
        twice_m = 2 * G.size()
        moved = True
        while moved:
            moved = False
            for v in G:
                src = membership[v]
                if len(parts[src]) <= 1:
                    continue
                links = [0] * len(parts)
                for u in G[v]:
                    links[membership[u]] += 1
                d = G.degree[v]

                # 2 m^2 times the change in Newman-Girvan modularity.
                def gain(dst):
                    return twice_m * (links[dst] - links[src]) - d * (
                        volumes[dst] - volumes[src] + d
                    )

                dst = max(range(len(parts)), key=gain)
                if gain(dst) > 0:
                    parts[src].remove(v)
                    parts[dst].add(v)
                    volumes[src] -= d
                    volumes[dst] += d
                    membership[v] = dst
                    moved = True
        return parts
