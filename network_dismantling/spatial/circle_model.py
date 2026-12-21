"""
Disintegration Circle Model with Tabu Search

Implementation based on:
Deng, Y., Wu, J., Qi, M., & Tan, Y. (2019).
Optimal disintegration strategy in spatial networks with disintegration circle model.
Chaos, 29(6), 063106. DOI: 10.1063/1.5093201
"""

import networkx as nx
import numpy as np
from typing import List, Tuple
from tqdm import tqdm

from network_dismantling.selector import ElementSelector
from .utils import SpatialUtils, Circle


class NodeSelector(ElementSelector):
    """Base class for node selectors - compatibility wrapper."""
    pass


class DisintegrationCircleModel(NodeSelector):
    """
    Disintegration Circle Model using Tabu Search optimization.

    Places disintegration circles at optimal locations to maximize
    network fragmentation in spatial networks.

    Key Features:
    - Uses circular regions for spatial dismantling
    - Tabu Search for optimizing circle placement
    - Considers both nodes and edges within circles
    - Optimizes network performance reduction (LCC or NC)

    Reference:
    Deng, Y., Wu, J., Qi, M., & Tan, Y. (2019).
    Chaos, 29(6), 063106.
    """

    def __init__(
        self,
        num_circles: int = 10,
        radius: float = 0.02,
        grid_size: int = 100,
        tabu_list_length: int = 10,
        max_iterations: int = 20000,
        num_candidates: int = 100,
        performance_metric: str = 'lcc',
        pos_attr: str = 'pos',
    ):
        """
        Initialize Disintegration Circle Model.

        Args:
            num_circles: Number of disintegration circles (K) (default: 10)
            radius: Circle radius (r) (default: 0.02)
            grid_size: Grid partition size (default: 100)
            tabu_list_length: Tabu list length (L) (default: 10)
            max_iterations: Max iterations without improvement (default: 20000)
            num_candidates: Number of candidate solutions per iteration (default: 100)
            performance_metric: 'lcc' or 'nc' (default: 'lcc')
            pos_attr: Node attribute for coordinates (default: 'pos')
        """
        super().__init__()
        self.num_circles = num_circles
        self.radius = radius
        self.grid_size = grid_size
        self.tabu_list_length = tabu_list_length
        self.max_iterations = max_iterations
        self.num_candidates = num_candidates
        self.performance_metric = performance_metric
        self.pos_attr = pos_attr

    def select(self, G: nx.Graph, num_nodes: int) -> List:
        """
        Select nodes using Tabu Search for optimal circle placement.

        Args:
            G: Spatial graph with node coordinates in 'pos' attribute
            num_nodes: Target number of nodes to remove (approximation)

        Returns:
            List of nodes to remove
        """
        if G.number_of_nodes() == 0:
            return []

        # Create grid of potential circle locations
        grid_centers = SpatialUtils.create_grid_partition(1.0, 1.0, self.grid_size)

        # Tabu Search
        print(f"Running Tabu Search for {self.num_circles} circles...")
        best_circles = self._tabu_search(G, grid_centers)

        # Extract nodes from best circles
        selected_nodes = set()
        for circle in best_circles:
            nodes_in_circle = SpatialUtils.get_nodes_in_circle(
                G, circle.center, circle.radius, self.pos_attr
            )
            selected_nodes.update(nodes_in_circle)

        return list(selected_nodes)[:num_nodes]

    def select_lcc(self, G: nx.Graph, *, seed=0) -> List:
        """Tabu search on the intersection grid, with the full circle budget.

        Score sampled centers lazily, so the grid need not be materialized.
        The tabu list records complete placements. A new global best overrides it.
        """
        from collections import deque
        from functools import lru_cache
        from scipy.spatial import cKDTree

        if self.performance_metric != "lcc":
            raise ValueError("select_lcc requires the lcc objective")
        if not G or self.num_circles == 0:
            return []
        n = self.grid_size
        rng = np.random.default_rng(seed)
        vertices = list(G)
        tree = cKDTree([G.nodes[v][self.pos_attr] for v in vertices])
        adj = {v: set(G[v]) for v in vertices}

        @lru_cache(maxsize=16384)
        def cover(i):
            pos = np.array(divmod(i, n)) / n
            return frozenset(vertices[j] for j in tree.query_ball_point(pos, self.radius))

        def union(centers):
            return frozenset().union(*(cover(i) for i in centers))

        @lru_cache(maxsize=4096)
        def largest(removed):
            unseen = set(adj).difference(removed)
            biggest = 0
            while len(unseen) > biggest:
                start = len(unseen)
                stack = [unseen.pop()]
                while stack:
                    fresh = adj[stack.pop()] & unseen
                    unseen.difference_update(fresh)
                    stack.extend(fresh)
                biggest = max(biggest, start - len(unseen))
            return biggest

        current = rng.choice(n * n, self.num_circles, replace=False).tolist()
        best = union(current)
        score = largest(best)
        history = deque(maxlen=self.tabu_list_length)
        stale = 0
        while stale < self.max_iterations and score:
            candidate = None
            minimum = len(G) + 1
            slots = rng.integers(self.num_circles, size=self.num_candidates)
            locations = rng.integers(n * n, size=self.num_candidates)
            for slot, new in zip(slots, locations):
                if new in current:
                    continue
                trial = current.copy()
                trial[slot] = int(new)
                val = largest(union(trial))
                if val < minimum and (val < score or frozenset(trial) not in history):
                    candidate = trial
                    minimum = val
            stale += 1
            if candidate is not None:
                history.append(frozenset(current))
                current = candidate
                if minimum < score:
                    best = union(current)
                    score = minimum
                    stale = 0
        return [v for v in vertices if v in best]

    def _tabu_search(self, G: nx.Graph, grid_centers: List[Tuple[float, float]]) -> List[Circle]:
        """
        Tabu Search for optimal circle placement.

        Args:
            G: Spatial graph
            grid_centers: List of candidate circle centers

        Returns:
            List of optimal circles
        """
        # Initialize: random circle placement
        initial_indices = np.random.choice(len(grid_centers), self.num_circles, replace=False)
        current_solution = [Circle(grid_centers[i], self.radius, i) for i in initial_indices]

        # Evaluate initial solution
        current_fitness = self._evaluate_fitness(G, current_solution)
        best_solution = current_solution.copy()
        best_fitness = current_fitness

        # Tabu list (stores recently used circle locations)
        tabu_list = []

        # Iterations without improvement
        no_improvement_count = 0

        pbar = tqdm(total=self.max_iterations, desc="Tabu Search")

        while no_improvement_count < self.max_iterations:
            # Generate candidate solutions (modify one circle at a time)
            candidates = []

            for _ in range(self.num_candidates):
                # Copy current solution
                candidate = [Circle(c.center, c.radius, c.id) for c in current_solution]

                # Randomly select one circle to replace
                circle_to_replace = np.random.randint(self.num_circles)

                # Select new location (not in tabu list)
                valid_centers = [c for c in grid_centers if c not in tabu_list]
                if not valid_centers:
                    # Tabu list full, allow any location
                    valid_centers = grid_centers

                new_center = valid_centers[np.random.randint(len(valid_centers))]
                candidate[circle_to_replace] = Circle(new_center, self.radius, circle_to_replace)

                candidates.append((candidate, new_center))

            # Evaluate all candidates
            best_candidate = None
            best_candidate_fitness = -np.inf
            best_candidate_center = None

            for candidate, center in candidates:
                fitness = self._evaluate_fitness(G, candidate)

                if fitness > best_candidate_fitness:
                    best_candidate_fitness = fitness
                    best_candidate = candidate
                    best_candidate_center = center

            # Update current solution
            current_solution = best_candidate
            current_fitness = best_candidate_fitness

            # Add to tabu list
            tabu_list.append(best_candidate_center)
            if len(tabu_list) > self.tabu_list_length:
                tabu_list.pop(0)

            # Update best solution if improved
            if current_fitness > best_fitness:
                best_fitness = current_fitness
                best_solution = current_solution.copy()
                no_improvement_count = 0
            else:
                no_improvement_count += 1

            pbar.update(1)
            pbar.set_postfix({'best_fitness': f'{best_fitness:.4f}', 'no_improve': no_improvement_count})

        pbar.close()
        print(f"Tabu Search completed. Best fitness: {best_fitness:.4f}")

        return best_solution

    def _evaluate_fitness(self, G: nx.Graph, circles: List[Circle]) -> float:
        """
        Evaluate fitness of circle placement.

        Fitness = Φ(X) = Γ(G) - Γ(Ĝ)

        Args:
            G: Original graph
            circles: List of circles

        Returns:
            Fitness value (higher is better)
        """
        # Create dismantled graph
        G_dismantled = G.copy()

        # Remove nodes in circles
        nodes_to_remove = set()
        for circle in circles:
            nodes_in_circle = SpatialUtils.get_nodes_in_circle(
                G_dismantled, circle.center, circle.radius, self.pos_attr
            )
            nodes_to_remove.update(nodes_in_circle)

        G_dismantled.remove_nodes_from(nodes_to_remove)

        # Compute performance reduction
        original_performance = SpatialUtils.compute_network_performance(G, self.performance_metric)
        dismantled_performance = SpatialUtils.compute_network_performance(G_dismantled, self.performance_metric)

        fitness = original_performance - dismantled_performance

        return fitness
