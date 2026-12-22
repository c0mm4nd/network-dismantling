"""
Entanglement Centrality for Network Dismantling

Implementation based on:
Ghavasieh, A., Bertagnolli, G., & De Domenico, M. (2023).
Dismantling the information flow in complex interconnected systems.
Physical Review Research, 5(1), 013084.
DOI: 10.1103/PhysRevResearch.5.013084

This algorithm uses statistical physics and information theory to identify nodes
whose removal maximally impacts the diversity of flow pathways in the network.
"""

import networkx as nx
import numpy as np
from scipy import linalg
from typing import List


from .node_selector import NodeSelector


class EntanglementCentrality(NodeSelector):
    """
    Entanglement Centrality node selector.

    Uses von Neumann entropy of diffusion dynamics to measure node importance.
    Identifies nodes whose removal maximally impacts information flow diversity.

    Key Features:
    - Physics-based approach using diffusion dynamics
    - Multi-scale analysis via time parameter tau
    - Functional dismantling (not just structural)
    - Outperforms structural centrality measures at mid-to-long range scales

    Reference:
    Ghavasieh, A., Bertagnolli, G., & De Domenico, M. (2023).
    Physical Review Research, 5(1), 013084.
    """

    def __init__(self, tau=3.0):
        """
        Initialize Entanglement Centrality selector.

        Args:
            tau: Diffusion time parameter (default: 3.0)
                 - tau ~ 1: Short-range local interactions
                 - tau ~ 3-10: Medium-range interactions (recommended)
                 - tau ~ 30+: Long-range global interactions
        """
        super().__init__()
        self.tau = tau

    def select(self, G: nx.Graph, num_nodes: int) -> List[int]:
        """
        Select nodes based on entanglement centrality.

        Iteratively removes nodes with maximum entanglement (maximum entropy increase).

        Args:
            G: Graph to dismantle
            num_nodes: Number of nodes to select

        Returns:
            List of node indices to remove
        """
        return self._adaptive_order(G, num_nodes, self.gains)

    @staticmethod
    def _adaptive_order(G, num_nodes, gains):
        # The paper keeps detached vertices in the state space.
        h=G.copy()
        order=[]
        while len(order)<num_nodes and h.number_of_edges():
            scores = gains(h)
            best = max(scores, key=scores.get)
            h.remove_edges_from(list(h.edges(best)))
            order.append(best)
        return order

    def gains(self, graph):
        """Signed entropy increase after detaching a non-isolated vertex."""
        return self._sum_gains(graph, [self])

    @staticmethod
    def _sum_gains(graph, scales):
        """Diagonalize each detached graph once across all diffusion times."""
        if not graph:
            return {}
        nodes = list(graph)
        lap = nx.laplacian_matrix(graph, nodelist=nodes).toarray()
        initial = np.linalg.eigvalsh(lap)
        before = [model._entropy(initial) for model in scales]
        diagonal = np.diag_indices(len(nodes))
        scores = {}
        for i, v in enumerate(nodes):
            if not graph.degree[v]:
                continue
            # Remove the star's Laplacian. Its off-diagonal entries are
            # negative edge weights, even for graphs with parallel edges.
            trial = lap.copy()
            trial[diagonal] += lap[i]
            trial[i, :] = trial[:, i] = 0
            spectrum = np.linalg.eigvalsh(trial)
            scores[v] = sum(
                model._entropy(spectrum) - base
                for model, base in zip(scales, before)
            )
        return scores

    def _compute_von_neumann_entropy(self, G: nx.Graph) -> float:
        if not G:
            return 0.0
        return self._entropy(np.linalg.eigvalsh(nx.laplacian_matrix(G).toarray()))

    def _entropy(self, values):
        # The eigenvalues of exp(-tau L) are exp(-tau lambda_i).
        probabilities=np.exp(-self.tau*values.clip(min=0))
        probabilities=probabilities[probabilities>0]
        probabilities /= probabilities.sum()
        # Normalization can underflow a positive subnormal to zero.
        probabilities = probabilities[probabilities > 0]
        return float(-probabilities @ np.log2(probabilities))

    def compute_ari(self, G: nx.Graph) -> float:
        """
        Compute Average Received Information (ARI).

        A(τ, W) = (1/N) Σᵢⱼ ⟨xⱼ|exp(-τĤ(W))|xᵢ⟩(1 - δᵢⱼ)

        Measures average information flow received per node.

        Args:
            G: NetworkX graph

        Returns:
            Average received information value
        """
        if G.number_of_nodes() == 0:
            return 0.0

        N = G.number_of_nodes()

        # Get Laplacian matrix
        L = nx.laplacian_matrix(G).toarray()

        # Compute propagator: U = exp(-tau * L)
        try:
            U = linalg.expm(-self.tau * L)
        except:
            eigenvalues, eigenvectors = np.linalg.eigh(L)
            U = eigenvectors @ np.diag(np.exp(-self.tau * eigenvalues)) @ eigenvectors.T

        # Compute ARI: average of off-diagonal elements of U
        ari = 0.0
        for i in range(N):
            for j in range(N):
                if i != j:
                    ari += U[i, j]

        ari /= N

        return ari

    def compute_asdd(self, G: nx.Graph) -> float:
        """
        Compute Average-Squared Diffusion Distance (ASDD).

        D²(τ, W) = (1/2N²) Σᵢⱼ Dτ(i,j)²

        where Dτ(i,j) = ||exp(-τĤ)|xᵢ⟩ - exp(-τĤ)|xⱼ⟩||₂

        Measures dispersion of nodes in diffusion space.
        Increases when functional pathways are disrupted.

        Args:
            G: NetworkX graph

        Returns:
            Average-squared diffusion distance value
        """
        if G.number_of_nodes() == 0:
            return 0.0

        N = G.number_of_nodes()

        # Get Laplacian matrix
        L = nx.laplacian_matrix(G).toarray()

        # Compute propagator: U = exp(-tau * L)
        try:
            U = linalg.expm(-self.tau * L)
        except:
            eigenvalues, eigenvectors = np.linalg.eigh(L)
            U = eigenvectors @ np.diag(np.exp(-self.tau * eigenvalues)) @ eigenvectors.T

        # Compute ASDD
        asdd = 0.0
        for i in range(N):
            for j in range(N):
                # Diffusion distance: ||U[i,:] - U[j,:]||_2
                diff = U[i, :] - U[j, :]
                distance_sq = np.dot(diff, diff)
                asdd += distance_sq

        asdd /= (2 * N * N)

        return asdd


class MultiscaleEntanglementCentrality(NodeSelector):
    """
    Multi-scale Entanglement Centrality.

    Analyzes network vulnerability across multiple diffusion timescales.
    Demonstrates that node importance is scale-dependent.

    Reference:
    Ghavasieh, A., Bertagnolli, G., & De Domenico, M. (2023).
    Physical Review Research, 5(1), 013084.
    """

    def __init__(self, tau_values=(1, 3, 10, 30), *, adaptive=False):
        """
        Initialize multi-scale entanglement selector.

        Args:
            adaptive: Recompute the combined scores after each detachment.
            tau_values: List of diffusion times to analyze
                        (default: [1, 3, 10, 30] for multi-scale analysis)
        """
        super().__init__()
        self.adaptive = adaptive
        self.tau_values = tuple(tau_values)
        if not self.tau_values:
            raise ValueError("At least one diffusion time is required")
        self.selectors = [EntanglementCentrality(tau=tau) for tau in self.tau_values]

    def gains(self, graph):
        """Sum signed entropy gains across times for each non-isolated vertex."""
        return EntanglementCentrality._sum_gains(graph, self.selectors)

    def select(self, G: nx.Graph, num_nodes: int) -> List[int]:
        """
        Select nodes using aggregated multi-scale entanglement.

        Combines entanglement scores across all timescales.

        Args:
            G: Graph to dismantle
            num_nodes: Number of nodes to select

        Returns:
            List of node indices to remove
        """
        if self.adaptive:
            return EntanglementCentrality._adaptive_order(G, num_nodes, self.gains)
        scores = self.gains(G)
        return sorted(scores, key=scores.get, reverse=True)[:max(0, num_nodes)]
