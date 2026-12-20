"""Latent geometry-driven network automata (Adler et al., ICLR 2026).

https://proceedings.iclr.cc/paper_files/paper/2026/hash/ab9f9cfe97da3665e08f50ade9f8c4d6-Abstract-Conference.html
"""

from math import fsum
from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


class LGDNA(NodeSelector):
    """Dynamic LGD-NA with a fixed removal budget and no reinsertion.

    RA2 combines external degrees with common-neighbor dissimilarity.
    CND and RA2num retain only the reciprocal denominator and numerator,
    respectively. All three rules ignore edge attributes.
    """

    def __init__(self, rule: str = "RA2"):
        if rule not in ("RA2", "CND", "RA2num"):
            raise ValueError("rule must be RA2, CND or RA2num")
        self.rule = rule

    def _strengths(self, graph: nx.Graph) -> dict[Any, float]:
        neighbors = {v: set(graph[v]) for v in graph}
        weights: dict[Any, list[float]] = {v: [] for v in graph}
        for u, v in graph.edges:
            common = len(neighbors[u] & neighbors[v])
            # One plus the external degree is degree minus the shared neighbors.
            numerator = (len(neighbors[u]) - common) * (len(neighbors[v]) - common)
            if self.rule == "CND":
                weight = 1 / (1 + common)
            elif self.rule == "RA2num":
                weight = float(numerator)
            else:
                weight = numerator / (1 + common)
            weights[u].append(weight)
            weights[v].append(weight)
        return {v: fsum(weights[v]) for v in graph}

    def select(self, G: nx.Graph, num_nodes: int) -> list[Any]:
        require_simple_undirected(G)
        graph = G.copy()
        selected = []
        for _ in range(min(num_nodes, len(graph))):
            scores = self._strengths(graph)
            node = max(scores, key=scores.__getitem__)
            graph.remove_node(node)
            selected.append(node)
        return selected
