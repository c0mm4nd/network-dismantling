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
from tqdm import tqdm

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
        G_work = G.copy()
        nodes_to_remove = []

        # Initial entropy
        S_current = self._compute_von_neumann_entropy(G_work)

        for step in tqdm(range(num_nodes), desc=f"Entanglement (tau={self.tau})"):
            if G_work.number_of_nodes() == 0:
                break

            # Compute entanglement for all remaining nodes
            max_entanglement = -np.inf
            best_node = None

            remaining_nodes = list(G_work.nodes())

            for node in remaining_nodes:
                # Temporarily detach node (isolate it)
                G_temp = G_work.copy()
                G_temp.remove_node(node)

                if G_temp.number_of_nodes() == 0:
                    entanglement = 0
                else:
                    # Compute entropy after removing node
                    S_after = self._compute_von_neumann_entropy(G_temp)

                    # Entanglement = change in entropy
                    entanglement = abs(S_after - S_current)

                if entanglement > max_entanglement:
                    max_entanglement = entanglement
                    best_node = node

            if best_node is None:
                break

            # Remove the node with maximum entanglement
            nodes_to_remove.append(best_node)
            G_work.remove_node(best_node)

            # Update current entropy
            if G_work.number_of_nodes() > 0:
                S_current = self._compute_von_neumann_entropy(G_work)

        return nodes_to_remove

    def _compute_von_neumann_entropy(self, G: nx.Graph) -> float:
        """
        Compute von Neumann entropy of the network.

        S(τ, W) = -Tr(ρ̂(τ, W) log₂ ρ̂(τ, W))

        where ρ̂(τ, W) = Û(τ, W) / Tr(Û(τ, W))
        and Û(τ, W) = exp(-τ Ĥ(W))
        and Ĥ(W) = K̂(W) - W (Laplacian matrix)

        Args:
            G: NetworkX graph

        Returns:
            Von Neumann entropy value
        """
        if G.number_of_nodes() == 0:
            return 0.0

        # Get Laplacian matrix
        L = nx.laplacian_matrix(G).toarray()

        # Compute propagator: U = exp(-tau * L)
        try:
            U = linalg.expm(-self.tau * L)
        except Exception as e:
            # Fallback: use eigenvalue decomposition
            eigenvalues, eigenvectors = np.linalg.eigh(L)
            U = eigenvectors @ np.diag(np.exp(-self.tau * eigenvalues)) @ eigenvectors.T

        # Compute density matrix: rho = U / Tr(U)
        trace_U = np.trace(U)

        if trace_U == 0 or np.isnan(trace_U):
            return 0.0

        rho = U / trace_U

        # Ensure rho is Hermitian and positive semidefinite
        rho = (rho + rho.T) / 2
        rho = np.maximum(rho, 0)  # Clip negative values

        # Compute eigenvalues of density matrix
        try:
            eigenvalues = np.linalg.eigvalsh(rho)
        except:
            eigenvalues = np.linalg.eigvals(rho).real

        # Filter out zero and negative eigenvalues
        eigenvalues = eigenvalues[eigenvalues > 1e-12]

        if len(eigenvalues) == 0:
            return 0.0

        # Normalize eigenvalues
        eigenvalues = eigenvalues / np.sum(eigenvalues)

        # Compute von Neumann entropy: S = -sum(λ * log2(λ))
        entropy = -np.sum(eigenvalues * np.log2(eigenvalues + 1e-15))

        return entropy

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

    def __init__(self, tau_values=[1, 3, 10, 30]):
        """
        Initialize multi-scale entanglement selector.

        Args:
            tau_values: List of diffusion times to analyze
                        (default: [1, 3, 10, 30] for multi-scale analysis)
        """
        super().__init__()
        self.tau_values = tau_values
        self.selectors = [EntanglementCentrality(tau=tau) for tau in tau_values]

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
        print(f"Multi-scale entanglement analysis (tau = {self.tau_values})")

        # Compute entanglement scores for each scale
        all_scores = {}

        for node in G.nodes():
            all_scores[node] = 0.0

        # Aggregate scores across all timescales
        for tau, selector in zip(self.tau_values, self.selectors):
            print(f"Analyzing scale tau={tau}...")

            G_temp = G.copy()
            S_current = selector._compute_von_neumann_entropy(G_temp)

            for node in G.nodes():
                # Temporarily remove node
                G_test = G.copy()
                G_test.remove_node(node)

                if G_test.number_of_nodes() > 0:
                    S_after = selector._compute_von_neumann_entropy(G_test)
                    entanglement = abs(S_after - S_current)
                else:
                    entanglement = 0.0

                all_scores[node] += entanglement

        # Sort nodes by aggregated score
        sorted_nodes = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)

        # Select top num_nodes
        selected_nodes = [node for node, score in sorted_nodes[:num_nodes]]

        return selected_nodes
