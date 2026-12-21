import time
import numpy as np
import networkx as nx
from typing import List, Tuple, Any, cast

from network_dismantling.edge_selectors.edge_selector import EdgeSelector
from network_dismantling.utils.common import ensure_graph_attributes, get_edges, get_path_length


class NaiveEdgeCutSelector(EdgeSelector):
    """
    Naive edge cutting selector.

    This selector iteratively cuts the edge with the lowest cost that
    does not align with the desired path, until the desired path becomes
    the shortest path.
    """

    def __init__(
        self, source: Any, target: Any, desired_path: List[Any], verbose: bool = False
    ):
        """
        Initialize the Naive Edge Cut selector.

        Args:
            source: Source node of the path
            target: Target node of the path
            desired_path: List of nodes representing the desired path
            verbose: Whether to print debug information
        """
        self.source = source
        self.target = target
        self.desired_path = desired_path
        self.verbose = verbose

        # Validate desired path
        if not (desired_path[0] == source and desired_path[-1] == target):
            raise ValueError("Desired path must start at source and end at target")

        if len(desired_path) != len(np.unique(desired_path)):
            raise ValueError("Desired path cannot contain cycles")

    def select(self, G: nx.Graph, num_edges: int) -> List[Tuple[Any, Any]]:
        """
        Select edges to cut using the naive edge cutting algorithm.

        Args:
            G: Input graph
            num_edges: Maximum cut prefix to return

        Returns:
            List of selected edges to cut
        """
        # Ensure graph has required attributes
        G = ensure_graph_attributes(G)

        # Validate that desired path exists in graph
        path_edges = get_edges(self.desired_path, directed=False)
        for edge in path_edges:
            if not (G.has_edge(*edge) or G.has_edge(edge[1], edge[0])):
                raise ValueError(f"Edge {edge} from desired path not found in graph")

        return self._naive_edge_cut(G)[:num_edges] if num_edges > 0 else []

    def _normalize_edge(self, edge: Tuple[Any, Any]) -> Tuple[Any, Any]:
        """Normalize edge representation for undirected graphs."""
        u, v = edge
        return (u, v) if u < v else (v, u)

    def _naive_edge_cut(self, G: nx.Graph) -> List[Tuple[Any, Any]]:
        """
        Run the naive edge cutting algorithm.

        Args:
            G: NetworkX graph with weights and costs on each edge

        Returns:
            List of edges to cut
        """
        start_time = time.time()
        graph = G.copy()
        edges_removed = []

        # Get normalized edges along desired path
        desired_edges = set()
        for i in range(len(self.desired_path) - 1):
            edge = self._normalize_edge(
                (self.desired_path[i], self.desired_path[i + 1])
            )
            desired_edges.add(edge)

        # Calculate desired path length
        desired_path_length = get_path_length(graph, [self.desired_path])[0]

        iteration = 0
        max_iterations = len(graph.edges)  # Prevent infinite loops

        while iteration < max_iterations:
            iteration += 1

            # Find shortest path
            try:
                path = cast(
                    List[Any],
                    nx.shortest_path(graph, self.source, self.target, weight="weight"),
                )
            except nx.NetworkXNoPath:
                if self.verbose:
                    print("No path exists in graph")
                break

            # Check if desired path is shortest
            if path == self.desired_path:
                if self.verbose:
                    print("Desired path is now the shortest path")
                break

            # Calculate current path length
            path_length = get_path_length(graph, [path])[0]

            # If current path is longer than desired path, we're done
            if path_length > desired_path_length:
                if self.verbose:
                    print("All alternative paths are longer than desired path")
                break

            # Find edge with minimum cost that's not in desired path
            min_cost_edge = None
            min_cost = np.inf

            for i in range(len(path) - 1):
                edge = self._normalize_edge((path[i], path[i + 1]))

                if edge not in desired_edges:
                    # Get edge cost
                    if graph.has_edge(edge[0], edge[1]):
                        edge_cost = graph.edges[edge]["cost"]
                    else:
                        edge_cost = graph.edges[(edge[1], edge[0])]["cost"]

                    if edge_cost < min_cost:
                        min_cost = edge_cost
                        min_cost_edge = edge

            if min_cost_edge is None:
                if self.verbose:
                    print("No more edges to cut (only desired path edges remain)")
                break

            if self.verbose:
                print(f"Removing edge: {min_cost_edge} (cost: {min_cost})")

            # Remove edge
            graph.remove_edge(*min_cost_edge)
            edges_removed.append(min_cost_edge)

        if self.verbose:
            algorithm_time = time.time() - start_time
            print(f"Algorithm completed in {algorithm_time:.2f} seconds")
            print(f"Edges removed: {len(edges_removed)}")

        return edges_removed
