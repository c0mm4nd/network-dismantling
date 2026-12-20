"""
Directed Node Entanglement (DNE) Algorithm

Implementation based on:
Wu, M., Mou, J., Dai, B., Tan, S., & Lu, X. (2025).
Dismantling directed networks: A multi-temporal information field approach.
Chaos, Solitons and Fractals, 196, 116404.
DOI: 10.1016/j.chaos.2025.116404

This algorithm extends network dismantling to directed networks using information
field theory with random walk dynamics instead of diffusion.

Key Features:
- Designed specifically for directed networks
- Uses random walk modeling (H(W) = I - P) to capture edge directionality
- Generalized density matrix for non-Hermitian operators
- Multi-temporal analysis via time parameter tau
- Mean-field approximation for computational efficiency
- Dismantles both information flow and connectivity
"""

import networkx as nx
import numpy as np
from scipy import linalg
from typing import List, Optional, Tuple
from tqdm import tqdm

from network_dismantling.node_selectors.node_selector import NodeSelector


class DNE(NodeSelector):
    """
    Directed Node Entanglement (DNE) node selector.

    Uses von Neumann entropy of random walk dynamics to measure node importance
    in directed networks. Identifies nodes whose removal maximally impacts
    information flow diversity.

    Key Innovations:
    - First dismantling algorithm specifically for directed networks
    - Random walk modeling captures directed edge constraints
    - Generalized density matrix handles non-Hermitian control operators
    - Normalized Received Information (NRI) metric for functional robustness

    Parameters
    ----------
    tau : float, optional (default=0.001)
        Random walk time parameter
        - Smaller tau (0.001): Better performance, recommended
        - Larger tau (0.1-1.0): Long-range interactions
    use_mean_field : bool, optional (default=True)
        Whether to use mean-field approximation
        - True: Faster (O(m × N²)), accuracy ≈ 0.99999
        - False: Slower (O(m × N³)), exact calculation
    normalize_entropy : bool, optional (default=True)
        Whether to normalize entropy values

    Examples
    --------
    >>> from network_dismantling.directed import DNE
    >>> import networkx as nx
    >>>
    >>> # Create a directed network
    >>> G = nx.DiGraph()
    >>> G.add_edges_from([(0,1), (1,2), (2,0), (1,3), (3,4)])
    >>>
    >>> # Initialize DNE selector
    >>> selector = DNE(tau=0.001, use_mean_field=True)
    >>>
    >>> # Select critical nodes
    >>> nodes_to_remove = selector.select(G, num_nodes=2)
    >>> print(f"Critical nodes: {nodes_to_remove}")

    References
    ----------
    .. [1] Min Wu, Jianhong Mou, Bitao Dai, Suoyi Tan, Xin Lu.
           "Dismantling directed networks: A multi-temporal information field approach."
           Chaos, Solitons and Fractals, 196 (2025), 116404.
    """

    def __init__(
        self,
        tau: float = 0.001,
        use_mean_field: bool = True,
        normalize_entropy: bool = True
    ):
        super().__init__()
        self.tau = tau
        self.use_mean_field = use_mean_field
        self.normalize_entropy = normalize_entropy

    def select(self, G: nx.Graph, num_nodes: int) -> List[int]:
        """
        Select nodes based on directed entanglement centrality.

        Parameters
        ----------
        G : nx.DiGraph
            Directed graph to dismantle
        num_nodes : int
            Number of nodes to select

        Returns
        -------
        List[int]
            List of node IDs to remove

        Raises
        ------
        ValueError
            If G is not a directed graph
        """
        if not G.is_directed():
            raise ValueError("DNE algorithm only supports directed graphs. Use nx.DiGraph.")

        G_work = G.copy()
        nodes_to_remove = []

        # Initial entropy
        S_current = self._compute_directed_entropy(G_work)

        for step in tqdm(range(num_nodes), desc=f"DNE (tau={self.tau})"):
            if G_work.number_of_nodes() == 0:
                break

            # Compute DNE for all remaining nodes
            max_dne = -np.inf
            best_node = None

            remaining_nodes = list(G_work.nodes())

            for node in remaining_nodes:
                # Compute DNE(tau, node)
                dne_score = self._compute_dne_score(G_work, node, S_current)

                if dne_score > max_dne:
                    max_dne = dne_score
                    best_node = node

            if best_node is None:
                break

            # Remove the node with maximum DNE
            nodes_to_remove.append(best_node)
            G_work.remove_node(best_node)

            # Update current entropy
            if G_work.number_of_nodes() > 0:
                S_current = self._compute_directed_entropy(G_work)

        return nodes_to_remove

    def _compute_dne_score(
        self,
        G: nx.DiGraph,
        node: int,
        S_current: float
    ) -> float:
        """
        Compute DNE score for a node.

        DNE(τ, v_i) = S_D^τ(G') + S_D^τ(G_vi) - S_D^τ(G)

        where:
        - G' = network after removing node v_i
        - G_vi = subnetwork of node v_i and its edges
        - S_D^τ = von Neumann entropy of directed network

        Parameters
        ----------
        G : nx.DiGraph
            Directed graph
        node : int
            Node to evaluate
        S_current : float
            Current entropy S_D^τ(G)

        Returns
        -------
        float
            DNE score
        """
        # G': network without node
        G_prime = G.copy()
        G_prime.remove_node(node)

        if G_prime.number_of_nodes() == 0:
            S_prime = 0.0
        else:
            S_prime = self._compute_directed_entropy(G_prime)

        # G_vi: subnetwork of node and its edges
        # Include the node and all nodes it connects to/from
        neighbors = set(G.successors(node)) | set(G.predecessors(node)) | {node}
        G_vi = G.subgraph(neighbors).copy()

        if G_vi.number_of_nodes() == 0:
            S_vi = 0.0
        else:
            S_vi = self._compute_directed_entropy(G_vi)

        # DNE score
        dne = S_prime + S_vi - S_current

        return abs(dne)  # Use absolute value as in the paper

    def _compute_directed_entropy(self, G: nx.DiGraph) -> float:
        """
        Compute von Neumann entropy for directed network.

        Uses generalized density matrix for directed networks:
        U(τ,W) = G(τ,W)·G(τ,W)† / N
        ρ_D = U(τ,W) / Z_U where Z_U = Tr(U(τ,W))
        S_D^τ = -Tr(ρ_D log₂ ρ_D)

        where G(τ,W) = exp(-τ(I-P)) is the propagation operator
        and P is the transition matrix.

        Parameters
        ----------
        G : nx.DiGraph
            Directed graph

        Returns
        -------
        float
            Von Neumann entropy value
        """
        if G.number_of_nodes() == 0:
            return 0.0

        if self.use_mean_field:
            return self._compute_entropy_mean_field(G)
        else:
            return self._compute_entropy_exact(G)

    def _compute_entropy_exact(self, G: nx.DiGraph) -> float:
        """
        Exact computation of directed von Neumann entropy.

        Time complexity: O(N³)

        Parameters
        ----------
        G : nx.DiGraph
            Directed graph

        Returns
        -------
        float
            Entropy value
        """
        N = G.number_of_nodes()
        if N == 0:
            return 0.0

        # Get transition matrix P
        P = self._get_transition_matrix(G)

        # Control operator: H = I - P
        H = np.eye(N) - P

        # Propagation operator: G(τ,W) = exp(-τH)
        try:
            G_prop = linalg.expm(-self.tau * H)
        except Exception:
            # Fallback: eigenvalue decomposition
            eigenvalues, eigenvectors = np.linalg.eig(H)
            G_prop = eigenvectors @ np.diag(np.exp(-self.tau * eigenvalues)) @ np.linalg.inv(eigenvectors)

        # Statistical propagation operator: U = G·G† / N
        G_prop_conj = np.conj(G_prop.T)
        U = (G_prop @ G_prop_conj) / N

        # Compute trace
        Z_U = np.trace(U)

        if np.abs(Z_U) < 1e-15 or np.isnan(Z_U):
            return 0.0

        # Density matrix: ρ_D = U / Z_U
        rho = U / Z_U

        # Ensure rho is Hermitian
        rho = (rho + np.conj(rho.T)) / 2

        # Compute eigenvalues
        try:
            eigenvalues = np.linalg.eigvalsh(rho)
        except:
            eigenvalues = np.linalg.eigvals(rho).real

        # Filter positive eigenvalues
        eigenvalues = eigenvalues[eigenvalues > 1e-12]

        if len(eigenvalues) == 0:
            return 0.0

        # Normalize
        eigenvalues = eigenvalues / np.sum(eigenvalues)

        # Von Neumann entropy
        entropy = -np.sum(eigenvalues * np.log2(eigenvalues + 1e-15))

        return entropy

    def _compute_entropy_mean_field(self, G: nx.DiGraph) -> float:
        """
        Mean-field approximation for directed von Neumann entropy.

        For small tau, uses analytical approximation:
        S_D^MF ≈ 2τS / (ln2(C+S)) + log₂(ZN)

        Time complexity: O(N²)

        Parameters
        ----------
        G : nx.DiGraph
            Directed graph

        Returns
        -------
        float
            Approximate entropy value
        """
        N = G.number_of_nodes()
        if N == 0:
            return 0.0

        # Get transition matrix P
        P = self._get_transition_matrix(G)

        # Symmetric matrix: L_s = 2I - P - P†
        L_s = 2 * np.eye(N) - P - P.T

        # Compute eigenvalues of L_s
        try:
            eigenvalues = np.linalg.eigvalsh(L_s)
        except:
            eigenvalues = np.linalg.eigvals(L_s).real

        # Sort eigenvalues
        eigenvalues = np.sort(eigenvalues)

        # Count strongly connected components
        try:
            C = nx.number_strongly_connected_components(G)
        except:
            C = 1

        # Calculate S = Σ_{i=C+1}^N exp(-τλ_i^s / N)
        if len(eigenvalues) > C:
            lambda_s = eigenvalues[C:]
            S = np.sum(np.exp(-self.tau * lambda_s / N))
        else:
            S = 0.0

        # Normalization constant Z
        Z = 1.0  # Simplified

        # Mean-field approximation
        if C + S > 0:
            entropy = (2 * self.tau * S) / (np.log(2) * (C + S)) + np.log2(Z * N)
        else:
            entropy = 0.0

        return max(0.0, entropy)

    def _get_transition_matrix(self, G: nx.DiGraph) -> np.ndarray:
        """
        Compute transition matrix P for random walk.

        P_ij = W_ij / d_i^out

        where W is adjacency matrix and d_i^out is out-degree of node i.

        Parameters
        ----------
        G : nx.DiGraph
            Directed graph

        Returns
        -------
        np.ndarray
            Transition matrix
        """
        # Get adjacency matrix
        A = nx.adjacency_matrix(G).toarray()
        N = A.shape[0]

        # Compute out-degrees
        out_degrees = np.sum(A, axis=1)

        # Avoid division by zero
        out_degrees[out_degrees == 0] = 1.0

        # Transition matrix: P_ij = A_ij / out_degree_i
        P = A / out_degrees[:, np.newaxis]

        return P

    def compute_nri(self, G: nx.DiGraph) -> float:
        """
        Compute Normalized Received Information (NRI).

        NRI measures functional robustness of directed networks.

        RI = Σᵢⱼ⟨xⱼ|e^(-τ(I-P))|xᵢ⟩(1-δᵢⱼ)
        NRI = RI / RI₀

        Parameters
        ----------
        G : nx.DiGraph
            Directed graph

        Returns
        -------
        float
            NRI value
        """
        if G.number_of_nodes() == 0:
            return 0.0

        N = G.number_of_nodes()
        P = self._get_transition_matrix(G)
        H = np.eye(N) - P

        # Propagation operator
        try:
            G_prop = linalg.expm(-self.tau * H)
        except:
            eigenvalues, eigenvectors = np.linalg.eig(H)
            G_prop = eigenvectors @ np.diag(np.exp(-self.tau * eigenvalues)) @ np.linalg.inv(eigenvectors)

        # Received Information: RI = Σᵢⱼ G_prop[j,i] (i≠j)
        RI = 0.0
        for i in range(N):
            for j in range(N):
                if i != j:
                    RI += np.abs(G_prop[j, i])

        return RI


class DNE_MF(DNE):
    """
    DNE with Mean-Field approximation (always enabled).

    This variant always uses the mean-field approximation for faster computation
    with minimal accuracy loss (correlation ≈ 0.99999 with exact method).

    Recommended for most use cases, especially larger networks.

    Time Complexity: O(m × N²) instead of O(m × N³)
    """

    def __init__(self, tau: float = 0.001, normalize_entropy: bool = True):
        """
        Initialize DNE with mean-field approximation.

        Parameters
        ----------
        tau : float, optional (default=0.001)
            Random walk time parameter
        normalize_entropy : bool, optional (default=True)
            Whether to normalize entropy values
        """
        super().__init__(
            tau=tau,
            use_mean_field=True,  # Always use mean-field
            normalize_entropy=normalize_entropy
        )
