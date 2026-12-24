"""Latent geometry-driven network automata (Adler et al., ICLR 2026).

https://proceedings.iclr.cc/paper_files/paper/2026/hash/ab9f9cfe97da3665e08f50ade9f8c4d6-Abstract-Conference.html
"""

from collections.abc import Hashable
from math import fsum

import networkx as nx

from .._api import selection
from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class LGD_NA(NodeSelector):
    """Dynamic LGD-NA with a fixed removal budget and no reinsertion.

    RA2 combines external degrees with common-neighbor dissimilarity.
    CND and RA2num retain only the reciprocal denominator and numerator,
    respectively. All three rules ignore edge attributes.
    """

    _selector_id = "LGDNA"

    def __init__(self, rule: str = "RA2"):
        if rule not in ("RA2", "CND", "RA2num"):
            raise ValueError("rule must be RA2, CND or RA2num")
        self.rule = rule

    def _weight(self, neighbors, u, v):
        common = len(neighbors[u] & neighbors[v])
        if self.rule == "CND":
            return 1 / (1 + common)
        numerator = (len(neighbors[u]) - common) * (len(neighbors[v]) - common)
        return float(numerator) if self.rule == "RA2num" else numerator / (1 + common)

    def _strengths(self, graph):
        neighbors = {v: set(graph[v]) for v in graph}
        return {
            v: fsum(self._weight(neighbors, v, w) for w in neighbors[v]) for v in graph
        }

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Update local edge distances after each removal on a simple undirected graph.
        """
        require_simple_undirected(G)
        neighbors = {v: set(G[v]) for v in G}
        weights = {v: {} for v in G}
        for u, v in G.edges:
            weights[u][v] = weights[v][u] = self._weight(neighbors, u, v)
        scores = {v: fsum(weights[v].values()) for v in G}
        order = []
        for _ in range(min(budget, len(G))):
            cut = max(scores, key=scores.get)
            order.append(cut)
            del scores[cut], weights[cut]
            adjacent = neighbors.pop(cut)
            for u in adjacent:
                neighbors[u].remove(cut)
                del weights[u][cut]
            # Only these endpoints lost a neighbor, so every changed edge
            # touches one of them. Re-sum incident weights to avoid drift.
            affected = adjacent.copy()
            for u in adjacent:
                for v in neighbors[u]:
                    weights[u][v] = weights[v][u] = self._weight(neighbors, u, v)
                    affected.add(v)
            for v in affected:
                scores[v] = fsum(weights[v].values())
        return order


LGDNA = LGD_NA
