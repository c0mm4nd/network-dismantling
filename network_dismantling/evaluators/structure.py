"""Structural objectives for residual graphs."""

from heapq import nlargest
from math import comb
from operator import index

import networkx as nx

from .evaluator import EvaluationMetric


class SLCCSizeMetric(EvaluationMetric):
    """Second-largest component size. Tied components count separately."""

    name = "SLCC Size"

    def compute(self, G: nx.Graph) -> int:
        sizes = nlargest(2, map(len, nx.connected_components(G)))
        return sizes[1] if len(sizes) == 2 else 0


class GSCCSizeMetric(EvaluationMetric):
    """Number of vertices in the largest strongly connected component."""

    name = "GSCC Size"

    def compute(self, G: nx.DiGraph) -> int:
        return max(map(len, nx.strongly_connected_components(G)), default=0)


class GWCCSizeMetric(EvaluationMetric):
    """Number of vertices in the largest weakly connected component."""

    name = "GWCC Size"

    def compute(self, G: nx.DiGraph) -> int:
        return max(map(len, nx.weakly_connected_components(G)), default=0)


class StronglyConnectedPairsMetric(EvaluationMetric):
    """Count unordered pairs of distinct vertices with paths both ways."""

    name = "Strongly Connected Pairs"

    def compute(self, G: nx.DiGraph) -> int:
        return sum(comb(len(c), 2) for c in nx.strongly_connected_components(G))


class CycleRankMetric(EvaluationMetric):
    """Dimension of the undirected cycle space, m - n + components."""

    name = "Cycle Rank"

    def compute(self, G: nx.Graph) -> int:
        return int(G.number_of_edges() - len(G) + nx.number_connected_components(G))


class KCoreSizeMetric(EvaluationMetric):
    """Count vertices in the k-core of a simple undirected graph."""

    def __init__(self, k: int):
        self.k = index(k)
        if self.k < 0:
            raise ValueError("k must be nonnegative")

    @property
    def name(self) -> str:
        return f"{self.k}-Core Size"

    def compute(self, G: nx.Graph) -> int:
        if G.is_directed():
            raise nx.NetworkXNotImplemented("Expected an undirected graph")
        return len(nx.k_core(G, self.k))


class KTrussSizeMetric(EvaluationMetric):
    """Count vertices in the k-truss, requiring k - 2 triangles per edge."""

    def __init__(self, k: int):
        self.k = index(k)
        if self.k < 2:
            raise ValueError("k must be at least 2")

    @property
    def name(self) -> str:
        return f"{self.k}-Truss Size"

    def compute(self, G: nx.Graph) -> int:
        return len(nx.k_truss(G, self.k))
