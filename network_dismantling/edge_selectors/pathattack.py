"""
PATHATTACK Linear Programming Edge Selector Implementation.

This module implements the Linear Programming-based PATHATTACK algorithm 
for edge selection in network dismantling tasks. The algorithm identifies 
edges to cut to make a desired path the shortest path between two nodes.

Reference:
Miller, Benjamin A., et al. "Attacking shortest paths by cutting edges." 
ACM Transactions on Knowledge Discovery from Data 18.2 (2023): 1-42.
"""

import time
from collections.abc import Hashable

import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from network_dismantling.utils.common import (
    prepare_path_graph,
    randomized_rounding,
    validate_desired_path,
)

from .._api import selection
from .edge_selector import EdgeSelector


class PathAttackLP(EdgeSelector):
    """
    Linear Programming-based PATHATTACK edge selector.

    This selector uses linear programming to find the optimal set of edges
    to cut such that a desired path becomes the shortest path between
    source and target nodes.
    """

    _selector_id = "PathAttackLPSelector"

    def __init__(
        self,
        source: Hashable,
        target: Hashable,
        desired_path: list[Hashable],
        batch_size: int = 1,
        verbose: bool = False,
    ):
        """
        Initialize the PathAttack LP selector.

        Args:
            source: Source node of the path
            target: Target node of the path
            desired_path: List of nodes representing the desired path
            batch_size: Number of shortest paths to add before retrying optimization
            verbose: Whether to print debug information
        """
        self.source = source
        self.target = target
        self.desired_path = desired_path
        self.batch_size = batch_size
        self.verbose = verbose

        validate_desired_path(source, target, desired_path)

    @selection("num_edges", edges=True)
    def select(self, G: nx.Graph, budget: int) -> list[tuple[Hashable, Hashable]]:
        """Return up to budget edge pairs in removal order.

        Round the LP solution to cut competing routes while protecting the desired
        path.
        """
        G = prepare_path_graph(G, self.desired_path)
        return self._pathattack_lp(G)[:budget]

    def _pathattack_lp(self, G: nx.Graph) -> list[tuple[Hashable, Hashable]]:
        """
        Run the linear-programming-based PATHATTACK algorithm.

        Args:
            G: NetworkX graph with weights and costs on each edge

        Returns:
            List of edges to cut
        """
        start_time = time.time()

        edges = list(G.edges())
        num_edges = len(edges)
        # Both orientations refer to the same variable in the LP.
        edge_index = {}
        for i, (u, v) in enumerate(edges):
            edge_index[u, v] = edge_index[v, u] = i

        protected = np.zeros(num_edges)
        for edge in nx.utils.pairwise(self.desired_path):
            protected[edge_index[edge]] = 1

        # Get weights and costs
        weight_map = nx.get_edge_attributes(G, "weight")
        weights = np.array([weight_map.get(e, 1.0) for e in edges])

        cost_map = nx.get_edge_attributes(G, "cost")
        costs = np.array([cost_map.get(e, 1.0) for e in edges])

        max_length = np.dot(weights, protected)
        bounds = list(zip(np.zeros(num_edges), 1 - protected))
        constraints = []
        while True:
            num_constraints = len(constraints)
            result = linprog(
                costs,
                A_ub=csr_matrix(constraints) if constraints else None,
                b_ub=-np.ones(num_constraints) if num_constraints else None,
                bounds=bounds,
                method="highs",
            )
            if not result.success:
                raise RuntimeError(result.message)
            delta = result.x
            residual = G.copy()

            # Remove edges where delta = 1
            for i in np.where(delta >= 0.999999)[0]:
                residual.remove_edge(edges[i][0], edges[i][1])

            # Find shortest paths
            try:
                paths = nx.shortest_simple_paths(
                    residual, self.source, self.target, weight="weight"
                )
            except nx.NetworkXNoPath:
                if self.verbose:
                    print("No path exists after cutting edges")
                break

            added = 0
            while added < self.batch_size:
                try:
                    path = next(paths)
                except StopIteration:
                    if self.verbose:
                        print("No more paths")
                    break

                cut = 0  # Accumulated cut vector values along path
                length = 0  # Path length

                indices = [edge_index[edge] for edge in nx.utils.pairwise(path)]
                for ind in indices:
                    cut += delta[ind]
                    length += weights[ind]

                # If path is too long, stop
                if length > max_length:
                    break
                elif path == self.desired_path:
                    if self.verbose:
                        print("Found desired path, continuing...")
                    continue
                elif cut <= 0.999999:  # Allow for rounding error
                    # linprog expects an upper bound, so negate the cover constraint.
                    row = np.zeros(num_edges)
                    row[indices] = -1
                    constraints.append(row)
                    added += 1

                if self.verbose:
                    print(f"Path {path}: cut={cut:.6f}, length={length:.3f}")

            if not added:
                break

        # Randomized rounding
        if not num_constraints:
            return []
        cut_edges, _, tries = randomized_rounding(
            G,
            self.source,
            self.target,
            edges,
            delta,
            num_constraints,
            self.desired_path,
            max_length,
        )

        if self.verbose:
            algorithm_time = time.time() - start_time
            print(f"Algorithm completed in {algorithm_time:.2f} seconds")
            print(f"Constraints added: {num_constraints}")
            print(f"Edges cut: {len(cut_edges)}")
            print(f"Randomized rounding tries: {tries}")

        return cut_edges


class PathAttackGreedy(EdgeSelector):
    """
    Greedy-based PATHATTACK edge selector.

    This selector uses a greedy approach to iteratively select edges
    that cut the most alternative paths per unit cost, making the
    desired path the shortest path between source and target.
    """

    _selector_id = "PathAttackGreedySelector"

    def __init__(
        self,
        source: Hashable,
        target: Hashable,
        desired_path: list[Hashable],
        batch_size: int = 1,
        verbose: bool = False,
    ):
        """
        Initialize the PathAttack Greedy selector.

        Args:
            source: Source node of the path
            target: Target node of the path
            desired_path: List of nodes representing the desired path
            batch_size: Number of shortest paths to consider in each iteration
            verbose: Whether to print debug information
        """
        self.source = source
        self.target = target
        self.desired_path = desired_path
        self.batch_size = batch_size
        self.verbose = verbose

        validate_desired_path(source, target, desired_path)

    @selection("num_edges", edges=True)
    def select(self, G: nx.Graph, budget: int) -> list[tuple[Hashable, Hashable]]:
        """Return up to budget edge pairs in removal order.

        Greedily cover competing paths without cutting the protected path.
        """
        G = prepare_path_graph(G, self.desired_path)
        return self._pathattack_greedy(G)[:budget]

    def _normalize_edge(self, edge: tuple[Hashable, Hashable]) -> tuple[Hashable, Hashable]:
        """Normalize edge representation for undirected graphs."""
        u, v = edge
        return (u, v) if u < v else (v, u)

    def _pathattack_greedy(self, G: nx.Graph) -> list[tuple[Hashable, Hashable]]:
        """Grow the constraint set and recompute its weighted greedy cover."""
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        protected = {
            self._normalize_edge(e) for e in nx.utils.pairwise(self.desired_path)
        }
        bound = nx.path_weight(G, self.desired_path, weight="weight")
        incidence = {}
        paths = set()
        cuts = []
        while True:
            residual = G.copy()
            residual.remove_edges_from(cuts)
            added = 0
            for route in nx.shortest_simple_paths(
                residual, self.source, self.target, weight="weight"
            ):
                if nx.path_weight(G, route, weight="weight") > bound:
                    break
                if route == self.desired_path:
                    continue
                key = tuple(route)
                paths.add(key)
                for pair in nx.utils.pairwise(route):
                    edge = self._normalize_edge(pair)
                    if edge not in protected:
                        incidence.setdefault(edge, set()).add(key)
                added += 1
                if added == self.batch_size:
                    break
            if added == 0:
                return cuts

            # A newly discovered route can make a shared edge preferable to
            # several earlier cuts. Only the constraints persist across rounds.
            uncovered = paths.copy()
            cuts = []
            while uncovered:

                def gain(edge):
                    count = len(incidence[edge] & uncovered)
                    if not count:
                        return 0
                    cost = G.edges[edge]["cost"]
                    return count / cost if cost else float("inf")

                best = max(incidence, key=gain)
                if gain(best) <= 0:
                    raise ValueError("No feasible cut for competing paths")
                cuts.append(best)
                uncovered.difference_update(incidence[best])
            if self.verbose:
                print(f"Covering {len(paths)} routes with {len(cuts)} cuts")


PathAttackLPSelector = PathAttackLP


PathAttackGreedySelector = PathAttackGreedy
