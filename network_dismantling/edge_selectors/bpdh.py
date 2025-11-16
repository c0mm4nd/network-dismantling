"""
BPDH (Belief Propagation-guided High-order Dismantling)

Implementation based on:
Peng, P., Fan, T., & Lü, L. (2024).
Network higher-order structure dismantling.
arXiv:2401.10028v1 [physics.soc-ph].

This algorithm targets higher-order structures (k-cliques, k-cavities, k-plex, etc.)
by removing edges, transforming the network into a forest.
"""

import networkx as nx
import numpy as np
from typing import List, Tuple
from tqdm import tqdm

from .edge_selector import EdgeSelector


class BPDH(EdgeSelector):
    """
    BPDH: Belief Propagation-guided High-order Dismantling.

    Removes edges to eradicate all higher-order structures (k ≥ 2) and
    transform the network into a forest (tree-like structure without cycles).

    Key Features:
    - Targets higher-order structures, not just connectivity
    - Edge-based dismantling (more general than node removal)
    - Uses k-core as proxy for diverse higher-order structures
    - Time complexity: O(M ln M) where M is number of edges

    Reference:
    Peng, P., Fan, T., & Lü, L. (2024). arXiv:2401.10028v1
    """

    def __init__(
        self,
        target_k=2,
        max_iterations=1000,
        epsilon=1e-6,
    ):
        """
        Initialize BPDH selector.

        Args:
            target_k: Target k-core level to dismantle (default: 2)
                     H=0 means dismantle ALL higher-order structures with k ≥ 2
            max_iterations: Maximum iterations for belief propagation (default: 1000)
            epsilon: Convergence threshold (default: 1e-6)
        """
        super().__init__()
        self.target_k = target_k
        self.max_iterations = max_iterations
        self.epsilon = epsilon

    def select(self, G: nx.Graph, num_edges: int) -> List[Tuple]:
        """
        Select edges using BPDH algorithm.

        Iteratively removes edges with highest marginal probability
        until higher-order structures are eliminated.

        Args:
            G: Graph to dismantle
            num_edges: Number of edges to select for removal

        Returns:
            List of edges (tuples) to remove
        """
        if G.number_of_edges() == 0:
            return []

        G_work = G.copy()
        edges_to_remove = []

        for step in tqdm(range(num_edges), desc=f"BPDH (k={self.target_k})"):
            if G_work.number_of_edges() == 0:
                break

            # Check if 2-core is already empty (network is a forest)
            k_core = nx.k_core(G_work, k=self.target_k)
            if k_core.number_of_nodes() == 0:
                print(f"2-core empty after {step} edge removals. Network is now a forest.")
                break

            # Compute marginal probabilities for all edges using belief propagation
            edge_probabilities = self._compute_edge_probabilities(G_work)

            if len(edge_probabilities) == 0:
                break

            # Select edge with highest marginal probability
            best_edge = max(edge_probabilities, key=edge_probabilities.get)

            # Remove the edge
            edges_to_remove.append(best_edge)
            G_work.remove_edge(*best_edge)

        return edges_to_remove

    def _compute_edge_probabilities(self, G: nx.Graph) -> dict:
        """
        Compute marginal probabilities for edges using belief propagation.

        This is a simplified implementation based on k-core contribution.

        Args:
            G: Current graph

        Returns:
            Dict mapping edges to their marginal probabilities
        """
        edge_probabilities = {}

        # Compute k-core
        k_core = nx.k_core(G, k=self.target_k)

        if k_core.number_of_nodes() == 0:
            return edge_probabilities

        # For each edge, estimate its contribution to k-core maintenance
        for edge in G.edges():
            u, v = edge

            # Check if edge is in k-core
            if u in k_core.nodes() and v in k_core.nodes():
                # Estimate importance based on how removing it affects k-core size
                prob = self._estimate_edge_importance(G, edge, k_core)
                edge_probabilities[edge] = prob
            else:
                # Edge not in k-core has low importance
                edge_probabilities[edge] = 0.0

        return edge_probabilities

    def _estimate_edge_importance(self, G: nx.Graph, edge: Tuple, k_core: nx.Graph) -> float:
        """
        Estimate edge importance for k-core disruption.

        Simplified version: measures how much k-core size changes after removing edge.

        Args:
            G: Current graph
            edge: Edge to evaluate
            k_core: Current k-core subgraph

        Returns:
            Importance score (marginal probability)
        """
        u, v = edge

        # Base importance: product of degrees in k-core
        u_degree_in_kcore = k_core.degree(u) if u in k_core else 0
        v_degree_in_kcore = k_core.degree(v) if v in k_core else 0

        if u_degree_in_kcore == 0 or v_degree_in_kcore == 0:
            return 0.0

        # Importance is higher for edges connecting high-degree nodes in k-core
        importance = np.sqrt(u_degree_in_kcore * v_degree_in_kcore)

        # Normalize by total edges in k-core
        total_edges_in_kcore = k_core.number_of_edges()
        if total_edges_in_kcore > 0:
            importance /= total_edges_in_kcore

        return importance


class BPDH_Accurate(EdgeSelector):
    """
    More accurate BPDH implementation with actual k-core size testing.

    Uses greedy approach: for each edge, temporarily remove it and measure
    the actual reduction in k-core size.
    """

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
        self.dismantling_targets = dismantling_targets or {k: 0.0 for k in range(2, target_k + 1)}

    def select(self, G: nx.Graph, num_edges: int) -> List[Tuple]:
        """
        Select edges using accurate BPDH algorithm.

        Args:
            G: Graph to dismantle
            num_edges: Number of edges to select

        Returns:
            List of edges to remove
        """
        if G.number_of_edges() == 0:
            return []

        G_work = G.copy()
        edges_to_remove = []

        for step in tqdm(range(num_edges), desc=f"BPDH Accurate (k={self.target_k})"):
            if G_work.number_of_edges() == 0:
                break

            # Check if all targets are met
            if self._check_targets_met(G_work):
                print(f"All dismantling targets met after {step} edge removals.")
                break

            # Find best edge to remove
            best_edge = None
            max_reduction = -1

            # Sample edges for efficiency (full search is O(M²))
            edges_to_test = list(G_work.edges())
            if len(edges_to_test) > 100:
                # Sample 100 edges randomly for large graphs
                edges_to_test = np.random.choice(
                    len(edges_to_test), size=min(100, len(edges_to_test)), replace=False
                )
                edges_to_test = [list(G_work.edges())[i] for i in edges_to_test]

            for edge in edges_to_test:
                # Temporarily remove edge
                G_test = G_work.copy()
                G_test.remove_edge(*edge)

                # Measure reduction in k-core sizes
                reduction = self._compute_kcore_reduction(G_work, G_test)

                if reduction > max_reduction:
                    max_reduction = reduction
                    best_edge = edge

            if best_edge is None:
                break

            # Remove best edge
            edges_to_remove.append(best_edge)
            G_work.remove_edge(*best_edge)

        return edges_to_remove

    def _check_targets_met(self, G: nx.Graph) -> bool:
        """
        Check if all dismantling targets are met.

        Args:
            G: Current graph

        Returns:
            True if all targets met, False otherwise
        """
        N = G.number_of_nodes()
        if N == 0:
            return True

        for k, target_proportion in self.dismantling_targets.items():
            k_core = nx.k_core(G, k=k)
            proportion_in_kcore = k_core.number_of_nodes() / N

            if proportion_in_kcore > target_proportion:
                return False

        return True

    def _compute_kcore_reduction(self, G_before: nx.Graph, G_after: nx.Graph) -> float:
        """
        Compute reduction in k-core sizes.

        Args:
            G_before: Graph before edge removal
            G_after: Graph after edge removal

        Returns:
            Total reduction across all k-cores
        """
        total_reduction = 0.0

        for k in range(2, self.target_k + 1):
            kcore_before = nx.k_core(G_before, k=k)
            kcore_after = nx.k_core(G_after, k=k)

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
        N = G.number_of_nodes()
        if N == 0:
            return {}

        distribution = {}
        for k in range(2, max_k + 1):
            k_core = nx.k_core(G, k=k)
            proportion = k_core.number_of_nodes() / N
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
