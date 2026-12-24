import time
from collections.abc import Hashable

import networkx as nx
import numpy as np

from network_dismantling.edge_selectors.edge_selector import EdgeSelector
from network_dismantling.utils.common import (
    get_edges,
    get_path_length,
    prepare_path_graph,
    shortest_alternative,
    validate_desired_path,
)

from .._api import selection


class NaiveEdgeCut(EdgeSelector):
    """
    Naive edge cutting selector.

    This selector iteratively cuts the edge with the lowest cost that
    does not align with the desired path, until the desired path becomes
    the shortest path.
    """

    _selector_id = "NaiveEdgeCutSelector"

    def __init__(
        self, source: Hashable, target: Hashable, desired_path: list[Hashable], verbose: bool = False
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

        validate_desired_path(source, target, desired_path)

    @selection("num_edges", edges=True)
    def select(self, G: nx.Graph, budget: int) -> list[tuple[Hashable, Hashable]]:
        """Return up to budget edge pairs in removal order.

        Cut competing routes in greedy order while protecting the desired path.
        """
        G = prepare_path_graph(G, self.desired_path)
        return self._naive_edge_cut(G)[:budget]

    def _naive_edge_cut(self, G: nx.Graph) -> list[tuple[Hashable, Hashable]]:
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

        desired_edges = set(get_edges(self.desired_path))

        # Calculate desired path length
        desired_path_length = get_path_length(graph, [self.desired_path])[0]

        iteration = 0
        max_iterations = len(graph.edges)  # Prevent infinite loops

        while iteration < max_iterations:
            iteration += 1

            path = shortest_alternative(
                graph, self.source, self.target, self.desired_path
            )
            if path is None:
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

            for edge in get_edges(path):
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


NaiveEdgeCutSelector = NaiveEdgeCut
