"""Residual objectives for node, edge and directed dismantling."""

from math import comb, fsum
from operator import index

import networkx as nx

from .evaluator import EvaluationMetric


class NodeCountMetric(EvaluationMetric):
    """Number of remaining vertices, including isolates."""

    name = "Node Count"

    def compute(self, G: nx.Graph) -> int:
        return len(G)


class EdgeCountMetric(EvaluationMetric):
    """Number of remaining edges or arcs."""

    name = "Edge Count"

    def compute(self, G: nx.Graph) -> int:
        return int(G.number_of_edges())


class NonisolatedNodesMetric(EvaluationMetric):
    """Number of vertices incident to at least one edge or arc."""

    name = "Nonisolated Nodes"

    def compute(self, G: nx.Graph) -> int:
        return len(G) - sum(1 for _ in nx.isolates(G))


class ConnectedPairsMetric(EvaluationMetric):
    """Count unordered pairs of distinct connected vertices."""

    name = "Connected Pairs"

    def compute(self, G: nx.Graph) -> int:
        return sum(comb(len(c), 2) for c in nx.connected_components(G))


class PairConnectivityMetric(EvaluationMetric):
    """Fraction of remaining unordered pairs joined by a path, zero for fewer than two nodes."""

    name = "Pair Connectivity"

    def compute(self, G: nx.Graph) -> float:
        pairs = ConnectedPairsMetric().compute(G)
        return pairs / comb(len(G), 2) if len(G) >= 2 else 0.0


class DistancePairsMetric(EvaluationMetric):
    """Count unordered pairs within an inclusive unweighted hop limit."""

    def __init__(self, cutoff: int):
        if isinstance(cutoff, bool):
            raise TypeError("cutoff must be an integer")
        self.cutoff = index(cutoff)
        if self.cutoff < 0:
            raise ValueError("cutoff must be nonnegative")

    @property
    def name(self) -> str:
        return f"Pairs Within {self.cutoff} Hops"

    def compute(self, G: nx.Graph) -> int:
        if G.is_directed():
            raise nx.NetworkXNotImplemented("Expected an undirected graph")
        paths = nx.all_pairs_shortest_path_length(G, cutoff=self.cutoff)
        return sum(len(distances) - 1 for _, distances in paths) // 2


class SpectralRadiusMetric(EvaluationMetric):
    """Maximum absolute adjacency eigenvalue of an undirected graph.

    Edges have unit weight by default. Supply an attribute name to use edge
    weights, with missing values treated as one following NetworkX conventions.
    """

    def __init__(self, weight: str | None = None):
        self.weight = weight

    @property
    def name(self) -> str:
        if self.weight is None:
            return "Spectral Radius"
        return f"Spectral Radius ({self.weight})"

    def compute(self, G: nx.Graph) -> float:
        if G.is_directed():
            raise nx.NetworkXNotImplemented("Expected an undirected graph")
        if not G.number_of_edges():
            return 0.0
        import numpy as np

        if len(G) <= 64:
            matrix = nx.to_numpy_array(G, weight=self.weight, dtype=float)
            return float(np.max(np.abs(np.linalg.eigvalsh(matrix))))

        from scipy.sparse.linalg import eigsh

        sparse = nx.to_scipy_sparse_array(G, weight=self.weight, dtype=float)
        if not sparse.count_nonzero():
            return 0.0
        # A local starting vector keeps evaluation independent of experiment RNGs.
        start = np.random.default_rng(0).standard_normal(len(G))
        values = eigsh(sparse, k=1, which="LM", return_eigenvectors=False, v0=start)
        return float(abs(values[0]))


class NumSCCMetric(EvaluationMetric):
    """Number of strongly connected components."""

    name = "Strong Components"

    def compute(self, G: nx.DiGraph) -> int:
        return sum(1 for _ in nx.strongly_connected_components(G))


class NumWCCMetric(EvaluationMetric):
    """Number of weakly connected components."""

    name = "Weak Components"

    def compute(self, G: nx.DiGraph) -> int:
        return sum(1 for _ in nx.weakly_connected_components(G))


class ReachablePairsMetric(EvaluationMetric):
    """Count ordered pairs of distinct vertices joined by a directed path."""

    name = "Reachable Pairs"

    def compute(self, G: nx.DiGraph) -> int:
        if not G.is_directed():
            raise nx.NetworkXNotImplemented("Expected a directed graph")
        return sum(len(d) - 1 for _, d in nx.all_pairs_shortest_path_length(G))


class DirectedEfficiencyMetric(EvaluationMetric):
    """Mean inverse hop distance over ordered distinct pairs, zero if unreachable."""

    name = "Directed Efficiency"

    def compute(self, G: nx.DiGraph) -> float:
        if not G.is_directed():
            raise nx.NetworkXNotImplemented("Expected a directed graph")
        n = len(G)
        if n < 2:
            return 0.0
        total = fsum(
            1 / distance
            for _, paths in nx.all_pairs_shortest_path_length(G)
            for distance in paths.values()
            if distance
        )
        return total / (n * (n - 1))
