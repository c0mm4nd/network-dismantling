"""
Genetic Algorithm for Spatial Network Disintegration with Heterogeneous Cost

Implementation based on:
Shen, X., Tan, D., Wang, Z., Deng, Y., & Wu, J. (2026).
Spatial network disintegration with heterogeneous cost: Revealing the marginal
yet critical regions through genetic algorithms.
Reliability Engineering and System Safety, 266, 111612.
DOI: 10.1016/j.ress.2025.111612
"""

import networkx as nx
import numpy as np
from typing import List, Callable, Optional
from tqdm import tqdm

from network_dismantling.selector import ElementSelector
from .utils import SpatialUtils, Circle


class NodeSelector(ElementSelector):
    """Base class for node selectors - compatibility wrapper."""
    pass


class GA_SNDHC(NodeSelector):
    """
    Genetic Algorithm for Spatial Network Disintegration with Heterogeneous Cost.

    Uses genetic algorithm to optimize circle placement considering
    heterogeneous node removal costs.

    Key Features:
    - Genetic algorithm for global optimization
    - Supports heterogeneous node costs: c_i = r_i^p
    - Cost-constrained optimization
    - Reveals importance of marginal (peripheral) regions

    Reference:
    Shen, X., et al. (2026). Reliability Engineering and System Safety, 266, 111612.
    """

    def __init__(
        self,
        num_circles: int = 10,
        radius: float = 0.02,
        grid_size: int = 100,
        cost_parameter_p: float = 1.0,
        cost_constraint_alpha: float = 0.5,
        population_size: int = 10,
        num_generations: int = 1000,
        crossover_prob: float = 0.4,
        mutation_prob: float = 0.1,
        performance_metric: str = 'lcc',
        pos_attr: str = 'pos',
        node_cost_function: Optional[Callable] = None,
    ):
        """
        Initialize GA-SNDHC.

        Args:
            num_circles: Number of circles (K)
            radius: Circle radius (r) (default: 0.02)
            grid_size: Grid partition size (default: 100)
            cost_parameter_p: Cost sensitivity parameter (default: 1.0)
                             c_i = degree_i^p
            cost_constraint_alpha: Cost constraint parameter (default: 0.5)
                                  Max cost = α × Σc_i
            population_size: GA population size (default: 10)
            num_generations: Max generations (default: 1000)
            crossover_prob: Crossover probability (default: 0.4)
            mutation_prob: Mutation probability (default: 0.1)
            performance_metric: 'lcc' or 'nc' (default: 'lcc')
            pos_attr: Node attribute for coordinates
            node_cost_function: Custom cost function (default: degree^p)
        """
        super().__init__()
        self.num_circles = num_circles
        self.radius = radius
        self.grid_size = grid_size
        self.cost_parameter_p = cost_parameter_p
        self.cost_constraint_alpha = cost_constraint_alpha
        self.population_size = population_size
        self.num_generations = num_generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.performance_metric = performance_metric
        self.pos_attr = pos_attr
        self.node_cost_function = node_cost_function

    def optimize_regions(self, G, *, seed=None, draws=20):
        """Return grid indices and covered vertices under the cost budget.

        Algorithms 1–5 use a variable number of circles. This explicit mode
        therefore ignores num_circles and charges each circle separately.
        """
        from ._sndhc import optimize

        return optimize(self, G, seed, draws)

    def select(self, G: nx.Graph, num_nodes: int) -> List:
        """
        Select nodes using genetic algorithm.

        Args:
            G: Spatial graph
            num_nodes: Target number of nodes (approximation)

        Returns:
            List of nodes to remove
        """
        if not G or num_nodes <= 0 or self.num_circles == 0:
            return []

        # Compute node costs
        node_costs = self._compute_node_costs(G)
        total_cost = sum(node_costs.values())
        max_cost = self.cost_constraint_alpha * total_cost

        # Create grid of potential circle locations
        grid_centers = SpatialUtils.create_grid_partition(1.0, 1.0, self.grid_size)

        # Run genetic algorithm
        print(f"Running Genetic Algorithm for {self.num_circles} circles...")
        best_solution = self._genetic_algorithm(G, grid_centers, node_costs, max_cost)

        selected = self._covered_nodes(G, grid_centers, best_solution)
        return [v for v in G if v in selected][:num_nodes]

    def _covered_nodes(self, G, centers, individual):
        """Decode every active locus and count overlapping circles only once."""
        covered = set()
        for index in np.flatnonzero(individual):
            covered.update(SpatialUtils.get_nodes_in_circle(
                G, centers[index], self.radius, self.pos_attr
            ))
        return covered

    def _compute_node_costs(self, G: nx.Graph) -> dict:
        """
        Compute node removal costs: c_i = degree_i^p

        Args:
            G: Graph

        Returns:
            Dict mapping nodes to costs
        """
        if self.node_cost_function is not None:
            # Custom cost function
            return {node: self.node_cost_function(G, node) for node in G.nodes()}
        else:
            # Default: c_i = degree_i^p
            return {node: G.degree(node) ** self.cost_parameter_p for node in G.nodes()}

    def _genetic_algorithm(
        self,
        G: nx.Graph,
        grid_centers: List,
        node_costs: dict,
        max_cost: float
    ) -> np.ndarray:
        """
        Genetic algorithm optimization.

        Args:
            G: Spatial graph
            grid_centers: Grid cell centers
            node_costs: Node removal costs
            max_cost: Maximum allowed cost

        Returns:
            Best solution (binary vector)
        """
        # Initialize population (random binary strings)
        population = []
        for _ in range(self.population_size):
            individual = np.random.choice([0, 1], size=len(grid_centers))
            # Ensure exactly num_circles are selected
            selected_indices = np.where(individual == 1)[0]
            if len(selected_indices) != self.num_circles:
                individual = np.zeros(len(grid_centers), dtype=int)
                selected = np.random.choice(len(grid_centers), min(self.num_circles, len(grid_centers)), replace=False)
                individual[selected] = 1
            population.append(individual)

        # Evolution
        best_fitness = 0.0
        best_solution = np.zeros(len(grid_centers), dtype=int)

        for generation in tqdm(range(self.num_generations), desc="GA Evolution"):
            # Evaluate fitness
            fitnesses = []
            for individual in population:
                fitness = self._evaluate_fitness(
                    G, grid_centers, individual, node_costs, max_cost
                )
                fitnesses.append(fitness)

            # Track best
            max_fitness_idx = np.argmax(fitnesses)
            if fitnesses[max_fitness_idx] > best_fitness:
                best_fitness = fitnesses[max_fitness_idx]
                best_solution = population[max_fitness_idx].copy()

            # Selection (roulette wheel)
            fitness_sum = sum(max(0, f) for f in fitnesses)
            if fitness_sum == 0:
                # All fitnesses are negative or zero
                probabilities = [1.0 / len(fitnesses)] * len(fitnesses)
            else:
                probabilities = [max(0, f) / fitness_sum for f in fitnesses]

            new_population = []

            for _ in range(self.population_size):
                # Select parents
                parent1 = population[np.random.choice(len(population), p=probabilities)]
                parent2 = population[np.random.choice(len(population), p=probabilities)]

                # Crossover (single-point)
                if len(grid_centers) > 1 and np.random.random() < self.crossover_prob:
                    crossover_point = np.random.randint(1, len(grid_centers))
                    child = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
                else:
                    child = parent1.copy()

                # Mutation (single-point)
                if np.random.random() < self.mutation_prob:
                    mutation_point = np.random.randint(len(grid_centers))
                    child[mutation_point] = 1 - child[mutation_point]

                active = np.flatnonzero(child)
                if len(active) > self.num_circles:
                    excess = np.random.choice(active, len(active) - self.num_circles, replace=False)
                    child[excess] = 0
                new_population.append(child)

            population = new_population

        print(f"GA completed. Best fitness: {best_fitness:.4f}")
        return best_solution

    def _evaluate_fitness(
        self,
        G: nx.Graph,
        grid_centers: List,
        individual: np.ndarray,
        node_costs: dict,
        max_cost: float
    ) -> float:
        """
        Evaluate fitness of individual.

        Fitness = Φ(X) = [Γ(G) - Γ(Ĝ)] / Γ(G)

        Args:
            G: Original graph
            grid_centers: Grid centers
            individual: Binary vector indicating selected circles
            node_costs: Node costs
            max_cost: Maximum allowed cost

        Returns:
            Fitness value (penalized if cost constraint violated)
        """
        nodes_to_remove = self._covered_nodes(G, grid_centers, individual)
        total_cost = sum(node_costs[v] for v in nodes_to_remove)
        G_dismantled = G.copy()

        # Check cost constraint
        if total_cost > max_cost:
            # Penalize solutions that violate cost constraint
            return -1.0 * total_cost

        # Remove nodes
        G_dismantled.remove_nodes_from(nodes_to_remove)

        # Compute performance reduction
        original_performance = SpatialUtils.compute_network_performance(G, self.performance_metric)
        dismantled_performance = SpatialUtils.compute_network_performance(
            G_dismantled, self.performance_metric
        )

        if original_performance == 0:
            return 0.0

        # Normalized performance reduction
        fitness = (original_performance - dismantled_performance) / original_performance

        return fitness
