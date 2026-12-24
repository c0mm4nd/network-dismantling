import time
from collections.abc import Hashable

import networkx as nx
import numpy as np
import scipy.sparse.linalg

from network_dismantling.utils.common import (
    get_edges,
    get_path_length,
    prepare_path_graph,
    shortest_alternative,
    sort_dict,
    validate_desired_path,
)

from .._api import selection
from .edge_selector import EdgeSelector


class EigenScoreCut(EdgeSelector):
    """
    Eigen score based edge cutting selector.

    This selector iteratively cuts the edge with the highest eigen score
    (scaled by cost) that does not align with the desired path.
    """

    _selector_id = "EigenScoreCutSelector"

    def __init__(
        self,
        source: Hashable,
        target: Hashable,
        desired_path: list[Hashable],
        use_abs: bool = True,
        verbose: bool = False,
    ):
        """
        Initialize the Eigen Score Cut selector.

        Args:
            source: Source node of the path
            target: Target node of the path
            desired_path: List of nodes representing the desired path
            use_abs: Whether to use absolute values of eigenvectors
            verbose: Whether to print debug information
        """
        self.source = source
        self.target = target
        self.desired_path = desired_path
        self.use_abs = use_abs
        self.verbose = verbose

        validate_desired_path(source, target, desired_path)

    @selection("num_edges", edges=True)
    def select(self, G: nx.Graph, budget: int) -> list[tuple[Hashable, Hashable]]:
        """Return up to budget edge pairs in removal order.

        Cut competing routes by eigenvector score, leaving the desired path intact.
        """
        G = prepare_path_graph(G, self.desired_path)
        return self._eigen_score_cut(G)[:budget]

    def _eigen_score_cut(self, G: nx.Graph) -> list[tuple[Hashable, Hashable]]:
        """
        Run the eigen score cutting algorithm.

        Args:
            G: NetworkX graph with weights and costs on each edge

        Returns:
            List of edges to cut
        """
        start_time = time.time()
        graph = G.copy()

        if self.verbose:
            print("Computing SVD...")

        # Compute SVD
        adj_matrix = nx.adjacency_matrix(graph).astype(float)
        try:
            u, s, v = scipy.sparse.linalg.svds(adj_matrix, k=1, v0=np.ones(len(graph)))
            if u is None or v is None:
                if self.verbose:
                    print("SVD computation returned None values")
                return []
        except Exception as e:
            if self.verbose:
                print(f"SVD computation failed: {e}")
            return []

        # Process eigenvectors
        left_vector = u[:, 0]  # First column of u
        right_vector = v[0, :]  # First row of v

        if self.use_abs:
            left_vector = np.abs(left_vector)
            right_vector = np.abs(right_vector)

        # Create node index mapping
        node_list = list(graph.nodes())
        node_to_idx = {node: i for i, node in enumerate(node_list)}

        # Get desired path edges
        desired_edges = get_edges(self.desired_path, directed=False)
        desired_path_length = get_path_length(graph, [self.desired_path])[0]

        edges_removed = []

        if self.verbose:
            print("SVD complete, removing edges...")

        while True:
            try:
                next_path = shortest_alternative(
                    graph, self.source, self.target, self.desired_path
                )
            except nx.NetworkXNoPath:
                if self.verbose:
                    print(
                        "No path exists after edge removal"
                        if edges_removed
                        else "No path exists in graph"
                    )
                break
            if (
                next_path is None
                or get_path_length(graph, [next_path])[0] > desired_path_length
            ):
                break

            # Get edges along current path
            current_edges = get_edges(next_path, directed=False)
            allowed_edges = [e for e in current_edges if e not in desired_edges]

            if not allowed_edges:
                if self.verbose:
                    print("No more edges to cut (only desired path edges remain)")
                break

            # Compute eigen scores for each edge
            eigen_scores = {}
            for edge in current_edges:
                u_idx = node_to_idx.get(edge[0])
                v_idx = node_to_idx.get(edge[1])

                if u_idx is not None and v_idx is not None:
                    eigen_score = (
                        left_vector[u_idx]
                        * right_vector[v_idx]
                        / graph.edges[edge]["cost"]
                    )
                    eigen_scores[edge] = eigen_score

            # Filter to allowed edges and sort by eigen score
            allowed_scores = {
                edge: score
                for edge, score in eigen_scores.items()
                if edge in allowed_edges
            }

            if not allowed_scores:
                if self.verbose:
                    print("No allowed edges with valid eigen scores")
                break

            sorted_scores = sort_dict(allowed_scores, reverse=True)
            best_edge = sorted_scores[0][0]

            if self.verbose:
                print(f"Removing edge: {best_edge}")

            # Remove the top edge
            graph.remove_edge(*best_edge)
            edges_removed.append(best_edge)

        if self.verbose:
            algorithm_time = time.time() - start_time
            print(f"Algorithm completed in {algorithm_time:.2f} seconds")
            print(f"Edges removed: {len(edges_removed)}")

        return edges_removed


EigenScoreCutSelector = EigenScoreCut
