"""
BPDH (Belief Propagation-guided High-order Dismantling)

Implementation based on:
Peng, P., Fan, T., & Lü, L. (2024).
Network higher-order structure dismantling.
arXiv:2401.10028v1 [physics.soc-ph].

This algorithm targets higher-order structures (k-cliques, k-cavities, k-plex, etc.)
by removing edges, transforming the network into a forest.
"""

from collections.abc import Hashable
from heapq import heapify, heappop, heappush

import networkx as nx
import numpy as np
from scipy.special import expit

from .._api import renamed_keywords, selection
from ..utils.common import require_simple_undirected
from .edge_selector import EdgeSelector


class BPDH(EdgeSelector):
    """Edge belief propagation (Peng et al., Eqs. 4–7).

    Stop at the requested empty k-core unless a connectivity limit is also
    given. The optional max_component is an absolute node count.
    """

    def __init__(
        self, target_k=2, max_iterations=1000, epsilon=1e-6, x=1.0, max_component=None
    ):
        if target_k < 2 or max_iterations < 1 or epsilon <= 0:
            raise ValueError("Invalid core or convergence parameters")
        if max_component is not None and max_component < 1:
            raise ValueError("max_component must be positive")
        self.target_k = target_k
        self.max_iterations = max_iterations
        self.epsilon = epsilon
        self.x = x
        self.max_component = max_component

    @selection("num_edges", edges=True)
    def select(self, G: nx.Graph, budget: int) -> list[tuple[Hashable, Hashable]]:
        """Return up to budget edge pairs in removal order.

        Cut edges by belief propagation until the target core disappears or the budget
        runs out. Requires a simple undirected graph.
        """
        require_simple_undirected(G)
        graph = G.copy()
        removed = []
        for _ in range(min(budget, graph.number_of_edges())):
            cores = nx.core_number(graph)
            if max(cores.values(), default=0) < self.target_k:
                largest = max(nx.connected_components(graph), key=len)
                if self.max_component is None or len(largest) <= self.max_component:
                    break
                if max(cores.values(), default=0) < 2:
                    # In a tree, maximizing the split product minimizes the larger part.
                    scores = nx.edge_betweenness_centrality(graph.subgraph(largest))
                else:
                    scores = self._compute_edge_probabilities(graph)
            else:
                scores = self._compute_edge_probabilities(graph)
            edge = max(scores, key=scores.get)
            graph.remove_edge(*edge)
            removed.append(edge)
        return removed

    def _compute_edge_probabilities(self, G):
        """Cavity messages on directed arcs of the line graph, with damping."""
        edges = list(G.edges)
        n = len(edges)
        incident = {v: [] for v in G}
        for index, (u, v) in enumerate(edges):
            incident[u].append(index)
            incident[v].append(index)
        pairs = [
            (i, j) for group in incident.values() for i in group for j in group if i < j
        ]
        if not pairs:
            return dict.fromkeys(edges, float(expit(-self.x)))
        a, b = np.asarray(pairs).T
        src, dst = np.r_[a, b], np.r_[b, a]
        reverse = np.roll(np.arange(len(src)), len(a))
        empty = np.full(len(src), 0.5)
        root = np.full(len(src), 0.5)

        def incoming():
            norm = np.maximum(empty + root, 1e-100)
            factors = np.log(norm)
            ratios = (1 - empty) / norm
            return (
                np.bincount(dst, factors, minlength=n),
                np.bincount(dst, ratios, minlength=n),
                factors,
                ratios,
            )

        for _ in range(self.max_iterations):
            logprod, total, factors, ratios = incoming()
            # Remove the reverse message for the cavity i -> j.
            other = np.maximum(total[src] - ratios[reverse], 0)
            logits = self.x + logprod[src] - factors[reverse] + np.log1p(other)
            new_empty = expit(-logits)
            new_root = expit(logits) / (1 + other)
            delta = max(abs(new_empty - empty).max(), abs(new_root - root).max())
            empty = (empty + new_empty) / 2
            root = (root + new_root) / 2
            if delta < self.epsilon:
                break
        logprod, total, _, _ = incoming()
        scores = expit(-self.x - logprod - np.log1p(total))
        return dict(zip(edges, scores.tolist()))


class BPDHAccurate(EdgeSelector):
    """
    More accurate BPDH implementation with actual k-core size testing.

    Uses greedy approach: for each edge, temporarily remove it and measure
    the actual reduction in k-core size. For a zero 2-core target it cuts
    only non-bridges, achieving the minimum number of forest cuts.
    """

    _selector_id = "BPDH_Accurate"

    def __init__(
        self,
        target_k=2,
        dismantling_targets=None,
    ):
        """
        Initialize accurate BPDH selector.

        Args:
            target_k: Maximum k-core level to consider (default: 2)
            dismantling_targets: Dict mapping k to target proportion Hk
                                (default: None = eliminate all structures)
        """
        super().__init__()
        self.target_k = target_k
        self.dismantling_targets = dismantling_targets or {
            k: 0.0 for k in range(2, target_k + 1)
        }

    @selection("num_edges", edges=True)
    def select(self, G: nx.Graph, budget: int) -> list[tuple[Hashable, Hashable]]:
        """Return up to budget edge pairs in removal order.

        Reduce the target cores, using the local forest variant for complete 2-core
        removal. Requires a simple undirected graph.
        """
        require_simple_undirected(G)
        graph = G.copy()
        if self.target_k == 2 and self.dismantling_targets == {2: 0.0}:
            return self._forest_cuts(graph, budget)
        removed = []
        for _ in range(min(budget, graph.number_of_edges())):
            if self._check_targets_met(graph):
                break

            def gain(edge):
                trial = nx.restricted_view(graph, [], [edge])
                return self._compute_kcore_reduction(graph, trial)

            edge = max(graph.edges, key=gain)
            removed.append(edge)
            graph.remove_edge(*edge)
        return removed

    @staticmethod
    def _forest_cuts(graph, budget):
        """Cut non-bridges by increasing endpoint degree sum, then edge order."""
        goal = min(
            budget, graph.size() - len(graph) + nx.number_connected_components(graph)
        )
        if goal <= 0:
            return []
        edges = list(graph.edges)
        rank = {frozenset(edge): i for i, edge in enumerate(edges)}
        degree = dict(graph.degree)
        queue = [(degree[u] + degree[v], i) for i, (u, v) in enumerate(edges)]
        heapify(queue)
        removed = []
        bridges = set()
        while len(removed) < goal:
            score, i = heappop(queue)
            u, v = edges[i]
            if (
                i in bridges
                or score != degree[u] + degree[v]
                or not graph.has_edge(u, v)
            ):
                continue
            graph.remove_edge(u, v)
            if not nx.has_path(graph, u, v):
                # Once an edge is a bridge, later deletions cannot put it
                # back on a cycle. It is never a candidate again.
                graph.add_edge(u, v)
                bridges.add(i)
                continue
            removed.append((u, v))
            for x in (u, v):
                degree[x] -= 1
                for y in graph[x]:
                    j = rank[frozenset((x, y))]
                    if j not in bridges:
                        heappush(queue, (degree[x] + degree[y], j))
        return removed

    def _check_targets_met(self, G: nx.Graph) -> bool:
        """
        Check if all dismantling targets are met.

        Args:
            G: Current graph

        Returns:
            True if all targets met, False otherwise
        """
        node_count = G.number_of_nodes()
        if node_count == 0:
            return True

        for k, target_proportion in self.dismantling_targets.items():
            k_core = nx.k_core(G, k=k)
            proportion_in_kcore = k_core.number_of_nodes() / node_count

            if proportion_in_kcore > target_proportion:
                return False

        return True

    @renamed_keywords(G_before="original_graph", G_after="dismantled_graph")
    def _compute_kcore_reduction(self, original_graph: nx.Graph, dismantled_graph: nx.Graph) -> float:
        """
        Compute reduction in k-core sizes.

        Args:
            original_graph: Graph before edge removal
            dismantled_graph: Graph after edge removal

        Returns:
            Total reduction across all k-cores
        """
        total_reduction = 0.0

        for k in range(2, self.target_k + 1):
            kcore_before = nx.k_core(original_graph, k=k)
            kcore_after = nx.k_core(dismantled_graph, k=k)

            reduction = kcore_before.number_of_nodes() - kcore_after.number_of_nodes()
            total_reduction += reduction

        return total_reduction


class HigherOrderMetrics:
    """
    Utility class for computing higher-order structure metrics.

    Provides methods to evaluate the effectiveness of higher-order dismantling.
    """

    @staticmethod
    def compute_kcore_distribution(G: nx.Graph, max_k=10) -> dict:
        """
        Compute distribution of nodes across k-cores.

        Args:
            G: Graph to analyze
            max_k: Maximum k to compute (default: 10)

        Returns:
            Dict mapping k to proportion of nodes in k-core
        """
        node_count = G.number_of_nodes()
        if node_count == 0:
            return {}

        distribution = {}
        for k in range(2, max_k + 1):
            k_core = nx.k_core(G, k=k)
            proportion = k_core.number_of_nodes() / node_count
            distribution[k] = proportion

        return distribution

    @staticmethod
    def is_forest(G: nx.Graph) -> bool:
        """
        Check if graph is a forest (no cycles).

        Args:
            G: Graph to check

        Returns:
            True if forest, False otherwise
        """
        return nx.is_forest(G)

    @staticmethod
    def count_triangles(G: nx.Graph) -> int:
        """
        Count number of triangles (3-cliques) in graph.

        Args:
            G: Graph to analyze

        Returns:
            Number of triangles
        """
        return sum(nx.triangles(G).values()) // 3


BPDH_Accurate = BPDHAccurate
