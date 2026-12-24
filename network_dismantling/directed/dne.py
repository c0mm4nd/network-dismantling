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

from collections.abc import Hashable

import networkx as nx
import numpy as np
from scipy import linalg
from tqdm import tqdm

from network_dismantling.node_selectors.node_selector import NodeSelector

from .._api import renamed_keywords, selection


class DNE(NodeSelector):
    """
    Directed Node Entanglement (DNE) node selector.

    Uses von Neumann entropy of random walk dynamics to measure node importance
    in directed networks [1]_. Identifies nodes whose removal maximally impacts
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
    adaptive : bool, optional (default=False)
        Rank once as in the BG benchmark. True requests legacy recomputation.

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
    >>> nodes_to_remove = selector.select(G, budget=2)
    >>> assert len(nodes_to_remove) == 2 and set(nodes_to_remove) <= set(G)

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
        normalize_entropy: bool = True,
        *,
        adaptive: bool = False,
    ):
        super().__init__()
        self.tau = tau
        self.use_mean_field = use_mean_field
        self.normalize_entropy = normalize_entropy
        self.adaptive = adaptive

    @selection("num_nodes", directed=True)
    def select(self, G: nx.DiGraph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Rank directed vertices by entropy change, recomputing after each cut in
        adaptive mode.
        """
        if not G.is_directed():
            raise ValueError("DNE algorithm only supports directed graphs. Use nx.DiGraph.")

        if not G:
            return []
        if not self.adaptive:
            initial = self._compute_directed_entropy(G)
            scores = {v: self._compute_dne_score(G, v, initial) for v in G}
            return sorted(scores, key=scores.get, reverse=True)[:budget]

        working_graph = G.copy()
        nodes_to_remove = []

        # Initial entropy
        current_entropy = self._compute_directed_entropy(working_graph)

        for step in tqdm(range(budget), desc=f"DNE (tau={self.tau})"):
            if working_graph.number_of_nodes() == 0:
                break

            # Compute DNE for all remaining nodes
            max_dne = -np.inf
            best_node = None

            remaining_nodes = list(working_graph.nodes())

            for node in remaining_nodes:
                # Compute DNE(tau, node)
                dne_score = self._compute_dne_score(working_graph, node, current_entropy)

                if dne_score > max_dne:
                    max_dne = dne_score
                    best_node = node

            if best_node is None:
                break

            # Remove the node with maximum DNE
            nodes_to_remove.append(best_node)
            working_graph.remove_node(best_node)

            # Update current entropy
            if working_graph.number_of_nodes() > 0:
                current_entropy = self._compute_directed_entropy(working_graph)

        return nodes_to_remove

    @renamed_keywords(S_current="current_entropy")
    def _compute_dne_score(
        self,
        G: nx.DiGraph,
        node: int,
        current_entropy: float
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
        current_entropy : float
            Current entropy S_D^τ(G)

        Returns
        -------
        float
            DNE score
        """
        # G': network without node
        residual = G.copy()
        residual.remove_node(node)

        if residual.number_of_nodes() == 0:
            residual_entropy = 0.0
        else:
            residual_entropy = self._compute_directed_entropy(residual)

        # Eq. 8 retains only the edges incident to v, including both directions.
        star=nx.DiGraph()
        star.add_node(node)
        star.add_edges_from(G.in_edges(node,data=True))
        star.add_edges_from(G.out_edges(node,data=True))
        return residual_entropy + self._compute_directed_entropy(star) - current_entropy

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
        node_count = G.number_of_nodes()
        if node_count == 0:
            return 0.0

        # Get transition matrix P
        transition = self._get_transition_matrix(G)

        # Control operator: H = I - P
        operator = np.eye(node_count) - transition

        # Propagation operator: G(τ,W) = exp(-τH)
        try:
            propagator = linalg.expm(-self.tau * operator)
        except (np.linalg.LinAlgError, FloatingPointError, OverflowError):
            # Fallback: eigenvalue decomposition
            eigenvalues, eigenvectors = np.linalg.eig(operator)
            propagator = eigenvectors @ np.diag(np.exp(-self.tau * eigenvalues)) @ np.linalg.inv(eigenvectors)

        # Statistical propagation operator: U = G·G† / N
        adjoint = np.conj(propagator.T)
        statistical_operator = (propagator @ adjoint) / node_count

        # Compute trace
        normalizer = np.trace(statistical_operator)

        if np.abs(normalizer) < 1e-15 or np.isnan(normalizer):
            return 0.0

        # Density matrix: ρ_D = U / Z_U
        rho = statistical_operator / normalizer

        # Ensure rho is Hermitian
        rho = (rho + np.conj(rho.T)) / 2

        # Compute eigenvalues
        try:
            eigenvalues = np.linalg.eigvalsh(rho)
        except np.linalg.LinAlgError:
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

        Dense eigensolver cost: O(N³)

        Parameters
        ----------
        G : nx.DiGraph
            Directed graph

        Returns
        -------
        float
            Approximate entropy value
        """
        node_count = G.number_of_nodes()
        if node_count == 0:
            return 0.0

        # Get transition matrix P
        transition = self._get_transition_matrix(G)

        # Symmetric matrix: L_s = 2I - P - P†
        symmetric_laplacian = 2 * np.eye(node_count) - transition - transition.T

        # Eqs. 18–21. The 1/N factor is outside the exponential in U.
        # Use the measured partition function rather than assuming Z = 1.
        from scipy.special import logsumexp
        values=-self.tau*np.linalg.eigvalsh(symmetric_laplacian)
        components=nx.number_strongly_connected_components(G)
        log_s=logsumexp(values[components:])
        fraction=np.exp(log_s-np.logaddexp(np.log(components),log_s))
        return float((2*self.tau*fraction+logsumexp(values))/np.log(2))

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
        adjacency = nx.adjacency_matrix(G).toarray()

        # Compute out-degrees
        out_degrees = np.sum(adjacency, axis=1)

        # Avoid division by zero
        out_degrees[out_degrees == 0] = 1.0

        # Transition matrix: P_ij = A_ij / out_degree_i
        transition = adjacency / out_degrees[:, np.newaxis]

        return transition

    def received_information(self, G: nx.DiGraph, *, absorbing_sinks=False) -> float:
        """Eq. 3. Exclude the diagonal of the propagation matrix.

        By default a sink has a zero transition row. With absorbing_sinks
        a walker at a sink stays there, preserving total probability.
        """
        if not G:
            return 0.0
        transition = self._get_transition_matrix(G)
        if absorbing_sinks:
            sinks = np.flatnonzero(~transition.any(axis=1))
            transition[sinks, sinks] = 1
        propagation = linalg.expm(self.tau * (transition - np.eye(len(G))))
        return float(propagation.sum()-np.trace(propagation))

    def compute_nri(self, G: nx.DiGraph, reference=None, *, absorbing_sinks=False) -> float:
        """Eq. 4. Pass the intact graph when evaluating a residual graph."""
        value = self.received_information(G, absorbing_sinks=absorbing_sinks)
        baseline = value if reference is None else self.received_information(
            reference, absorbing_sinks=absorbing_sinks
        )
        return value / baseline if baseline else 0.0


class DNE_MF(DNE):
    """
    DNE with Mean-Field approximation (always enabled).

    Wu et al. use this approximation for the static ranking at tau=0.001.
    The symmetric eigensolver still has cubic cost per entropy evaluation.
    """

    def __init__(self, tau: float = 0.001, normalize_entropy: bool = True, *, adaptive=False):
        """
        Initialize DNE with mean-field approximation.

        Parameters
        ----------
        tau : float, optional (default=0.001)
            Random walk time parameter
        normalize_entropy : bool, optional (default=True)
            Whether to normalize entropy values
    adaptive : bool, optional (default=False)
        Rank once as in the BG benchmark. True requests legacy recomputation.
        adaptive : bool
            Use the static BG ranking by default. True requests legacy recomputation.
        """
        super().__init__(
            tau=tau,
            use_mean_field=True,  # Always use mean-field
            normalize_entropy=normalize_entropy,
            adaptive=adaptive,
        )
