"""
Spatial network utilities and helper classes.
"""

from collections.abc import Hashable
from dataclasses import dataclass

import networkx as nx
import numpy as np


class SpatialUtils:
    """
    Utility functions for spatial network analysis.
    """

    @staticmethod
    def normalize_coordinates(G: nx.Graph, pos_attr='pos') -> nx.Graph:
        """
        Normalize node coordinates to [0, 1] × [0, 1] range.

        Args:
            G: Graph with node coordinates
            pos_attr: Attribute name for coordinates (default: 'pos')

        Returns:
            Graph with normalized coordinates
        """
        normalized_graph = G.copy()

        # Extract all coordinates
        coords = []
        for node in normalized_graph.nodes():
            if pos_attr in normalized_graph.nodes[node]:
                coords.append(normalized_graph.nodes[node][pos_attr])

        if not coords:
            raise ValueError("No coordinates found in graph nodes")

        coords = np.array(coords)

        # Find min and max for each dimension
        min_coords = coords.min(axis=0)
        max_coords = coords.max(axis=0)

        # Normalize
        range_coords = max_coords - min_coords
        # Avoid division by zero
        range_coords = np.where(range_coords == 0, 1, range_coords)

        # Apply normalization
        for node in normalized_graph.nodes():
            if pos_attr in normalized_graph.nodes[node]:
                pos = np.array(normalized_graph.nodes[node][pos_attr])
                normalized_pos = (pos - min_coords) / range_coords
                normalized_graph.nodes[node][pos_attr] = tuple(normalized_pos)

        return normalized_graph

    @staticmethod
    def euclidean_distance(pos1: tuple[float, float], pos2: tuple[float, float]) -> float:
        """
        Compute Euclidean distance between two positions.

        Args:
            pos1: First position (x, y)
            pos2: Second position (x, y)

        Returns:
            Euclidean distance
        """
        return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

    @staticmethod
    def get_nodes_in_circle(G: nx.Graph, center: tuple[float, float], radius: float, pos_attr='pos') -> list[Hashable]:
        """
        Get nodes within a circular region.

        Args:
            G: Spatial graph
            center: Circle center (x, y)
            radius: Circle radius
            pos_attr: Attribute name for coordinates

        Returns:
            List of nodes within the circle
        """
        nodes_in_circle = []

        for node in G.nodes():
            if pos_attr not in G.nodes[node]:
                continue

            pos = G.nodes[node][pos_attr]
            distance = SpatialUtils.euclidean_distance(center, pos)

            if distance <= radius:
                nodes_in_circle.append(node)

        return nodes_in_circle

    @staticmethod
    def get_edges_in_circle(G: nx.Graph, center: tuple[float, float], radius: float, pos_attr='pos') -> list[tuple[Hashable, Hashable]]:
        """
        Get edges passing through a circular region.

        An edge is considered to pass through if:
        1. Both endpoints are in the circle, OR
        2. The edge intersects the circle boundary

        Args:
            G: Spatial graph
            center: Circle center (x, y)
            radius: Circle radius
            pos_attr: Attribute name for coordinates

        Returns:
            List of edges in/through the circle
        """
        edges_in_circle = []
        nodes_in_circle = set(SpatialUtils.get_nodes_in_circle(G, center, radius, pos_attr))

        for u, v in G.edges():
            if u in nodes_in_circle or v in nodes_in_circle:
                edges_in_circle.append((u, v))

        return edges_in_circle

    @staticmethod
    def create_grid_partition(width: int, height: int, grid_size: int = 100) -> list[tuple[float, float]]:
        """
        Create grid partition centers for spatial network.

        Args:
            width: Grid width (normalized to 1)
            height: Grid height (normalized to 1)
            grid_size: Number of grid cells per dimension

        Returns:
            List of grid cell centers
        """
        cell_width = width / grid_size
        cell_height = height / grid_size

        centers = []
        for i in range(grid_size):
            for j in range(grid_size):
                center_x = (i + 0.5) * cell_width
                center_y = (j + 0.5) * cell_height
                centers.append((center_x, center_y))

        return centers

    @staticmethod
    def get_nodes_in_square(G: nx.Graph, center: tuple[float, float], side_length: float, pos_attr='pos') -> list[Hashable]:
        """
        Get nodes within a square region.

        Args:
            G: Spatial graph
            center: Square center (x, y)
            side_length: Side length of square
            pos_attr: Attribute name for coordinates

        Returns:
            List of nodes within the square
        """
        nodes_in_square = []
        half_side = side_length / 2

        for node in G.nodes():
            if pos_attr not in G.nodes[node]:
                continue

            pos = G.nodes[node][pos_attr]
            dx = abs(pos[0] - center[0])
            dy = abs(pos[1] - center[1])

            if dx <= half_side and dy <= half_side:
                nodes_in_square.append(node)

        return nodes_in_square

    @staticmethod
    def compute_network_performance(G: nx.Graph, metric='lcc') -> float:
        """
        Compute network performance metric.

        Args:
            G: Graph to evaluate
            metric: Use ``lcc`` for largest component size or ``nc`` for natural connectivity.

        Returns:
            Performance value
        """
        if G.number_of_nodes() == 0:
            return 0.0

        if metric == 'lcc':
            # Largest connected component size
            if nx.is_connected(G):
                return G.number_of_nodes()
            else:
                largest_cc = max(nx.connected_components(G), key=len)
                return len(largest_cc)

        elif metric == 'nc':
            # Natural connectivity (sum of eigenvalues of adjacency matrix)
            adj_matrix = nx.adjacency_matrix(G).toarray()
            eigenvalues = np.linalg.eigvalsh(adj_matrix)
            nc = np.log(np.mean(np.exp(eigenvalues)))
            return nc

        else:
            raise ValueError(f"Unknown metric: {metric}")


@dataclass
class Circle:
    """
    Represents a disintegration circle in spatial network.
    """
    center: tuple[float, float]
    radius: float
    id: int = 0

    def contains_node(self, pos: tuple[float, float]) -> bool:
        """Check if position is within circle."""
        distance = SpatialUtils.euclidean_distance(self.center, pos)
        return distance <= self.radius

    def get_cost(self, G: nx.Graph, cost_function=None, pos_attr='pos') -> float:
        """
        Compute cost of removing this circle.

        Args:
            G: Spatial graph
            cost_function: Function to compute node cost (default: uniform cost)
            pos_attr: Attribute name for coordinates

        Returns:
            Total cost
        """
        nodes_in_circle = SpatialUtils.get_nodes_in_circle(G, self.center, self.radius, pos_attr)

        if cost_function is None:
            # Uniform cost
            return len(nodes_in_circle)
        else:
            # Custom cost function
            total_cost = 0.0
            for node in nodes_in_circle:
                total_cost += cost_function(G, node)
            return total_cost


@dataclass
class Region:
    """
    Represents a square region in spatial network.

    Used for region-based dismantling algorithms (KRIG, etc.)
    """
    center: tuple[float, float]
    side_length: float
    id: int = 0

    def contains_node(self, pos: tuple[float, float]) -> bool:
        """Check if position is within region."""
        half_side = self.side_length / 2
        dx = abs(pos[0] - self.center[0])
        dy = abs(pos[1] - self.center[1])
        return dx <= half_side and dy <= half_side

    def get_nodes(self, G: nx.Graph, pos_attr='pos') -> list[Hashable]:
        """Get all nodes within this region."""
        return SpatialUtils.get_nodes_in_square(G, self.center, self.side_length, pos_attr)

    def get_neighbors(self, all_regions: list['Region']) -> list['Region']:
        """
        Get neighboring regions (regions that share edges/nodes).

        Args:
            all_regions: List of all regions

        Returns:
            List of neighboring regions
        """
        neighbors = []
        threshold = self.side_length * 1.5  # Regions within 1.5 side lengths are neighbors

        for region in all_regions:
            if region.id == self.id:
                continue

            distance = SpatialUtils.euclidean_distance(self.center, region.center)
            if distance <= threshold:
                neighbors.append(region)

        return neighbors
