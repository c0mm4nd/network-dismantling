"""
Region Centrality-based Disintegration Strategy

Implementation based on:
Wang, Z.-G., Deng, Y., Wang, Z., & Wu, J. (2021).
Disintegrating spatial networks based on region centrality.
Chaos, 31(6), 061101. DOI: 10.1063/5.0046731
"""

import networkx as nx
import numpy as np
from typing import List
from tqdm import tqdm

from network_dismantling.selector import ElementSelector
from ._grid import circles
from .utils import SpatialUtils, Circle


class NodeSelector(ElementSelector):
    """Base class for node selectors - compatibility wrapper."""
    pass


class RegionCentralityRSD(NodeSelector):
    """
    Region-based disintegration using RSD (Recalculated Sum of Degrees).

    Iteratively removes circles with highest sum of node degrees.
    Recalculates region centrality after each removal (adaptive/greedy).

    Reference:
    Wang, Z.-G., Deng, Y., Wang, Z., & Wu, J. (2021).
    Chaos, 31(6), 061101.
    """

    def __init__(
        self,
        num_circles: int = 10,
        radius: float = 0.02,
        grid_size: int = 100,
        pos_attr: str = 'pos',
    ):
        """
        Initialize RSD selector.

        Args:
            num_circles: Number of circles to place (K)
            radius: Circle radius (r)
            grid_size: Grid partition size (default: 100)
            pos_attr: Node attribute for coordinates
        """
        super().__init__()
        self.num_circles = num_circles
        self.radius = radius
        self.grid_size = grid_size
        self.pos_attr = pos_attr

    def select_circles(self, G: nx.Graph, *, seed=0) -> List:
        """All RSD vertices under the circle budget on the intersection grid."""
        return circles(G, self, edges=False, seed=seed)

    def select(self, G: nx.Graph, num_nodes: int) -> List:
        """
        Select nodes using RSD (Recalculated Sum of Degrees).

        Args:
            G: Spatial graph
            num_nodes: Target number of nodes (approximation)

        Returns:
            List of nodes to remove
        """
        if G.number_of_nodes() == 0:
            return []

        # Create grid of potential circle locations
        grid_centers = SpatialUtils.create_grid_partition(1.0, 1.0, self.grid_size)

        # Greedy selection with recalculation
        G_work = G.copy()
        selected_circles = []
        selected_nodes = set()

        for step in tqdm(range(self.num_circles), desc="RSD Circle Selection"):
            if G_work.number_of_nodes() == 0:
                break

            # Compute RSD for each potential circle location
            best_center = None
            best_rsd = -1

            for center in grid_centers:
                # Get nodes in this circle
                nodes_in_circle = SpatialUtils.get_nodes_in_circle(
                    G_work, center, self.radius, self.pos_attr
                )

                if not nodes_in_circle:
                    continue

                # Compute SD_r (Sum of Degrees)
                sd_r = sum(G_work.degree(node) for node in nodes_in_circle)

                if sd_r > best_rsd:
                    best_rsd = sd_r
                    best_center = center

            if best_center is None:
                break

            # Remove nodes in best circle
            circle = Circle(best_center, self.radius, step)
            nodes_in_circle = SpatialUtils.get_nodes_in_circle(
                G_work, best_center, self.radius, self.pos_attr
            )

            selected_circles.append(circle)
            selected_nodes.update(nodes_in_circle)

            # Remove from working graph (recalculate for next iteration)
            G_work.remove_nodes_from(nodes_in_circle)

        return list(selected_nodes)[:num_nodes]


class RegionCentralityRSE(NodeSelector):
    """
    Region-based disintegration using RSE (Recalculated Sum of Edges).

    Iteratively removes circles with highest number of edges.
    Recalculates region centrality after each removal (adaptive/greedy).

    Reference:
    Wang, Z.-G., Deng, Y., Wang, Z., & Wu, J. (2021).
    Chaos, 31(6), 061101.
    """

    def __init__(
        self,
        num_circles: int = 10,
        radius: float = 0.02,
        grid_size: int = 100,
        pos_attr: str = 'pos',
    ):
        """
        Initialize RSE selector.

        Args:
            num_circles: Number of circles to place (K)
            radius: Circle radius (r)
            grid_size: Grid partition size (default: 100)
            pos_attr: Node attribute for coordinates
        """
        super().__init__()
        self.num_circles = num_circles
        self.radius = radius
        self.grid_size = grid_size
        self.pos_attr = pos_attr

    def select_edges(self, G: nx.Graph, *, seed=0) -> List:
        """RSE link removals, including tangencies. Legacy select returns vertices."""
        return circles(G, self, edges=True, seed=seed)

    def select(self, G: nx.Graph, num_nodes: int) -> List:
        """
        Select nodes using RSE (Recalculated Sum of Edges).

        Args:
            G: Spatial graph
            num_nodes: Target number of nodes (approximation)

        Returns:
            List of nodes to remove
        """
        if G.number_of_nodes() == 0:
            return []

        # Create grid of potential circle locations
        grid_centers = SpatialUtils.create_grid_partition(1.0, 1.0, self.grid_size)

        # Greedy selection with recalculation
        G_work = G.copy()
        selected_circles = []
        selected_nodes = set()

        for step in tqdm(range(self.num_circles), desc="RSE Circle Selection"):
            if G_work.number_of_nodes() == 0:
                break

            # Compute RSE for each potential circle location
            best_center = None
            best_rse = -1

            for center in grid_centers:
                # Get edges in this circle
                edges_in_circle = SpatialUtils.get_edges_in_circle(
                    G_work, center, self.radius, self.pos_attr
                )

                if not edges_in_circle:
                    continue

                # Compute SE_r (Sum of Edges)
                se_r = len(edges_in_circle)

                if se_r > best_rse:
                    best_rse = se_r
                    best_center = center

            if best_center is None:
                break

            # Remove nodes in best circle
            circle = Circle(best_center, self.radius, step)
            nodes_in_circle = SpatialUtils.get_nodes_in_circle(
                G_work, best_center, self.radius, self.pos_attr
            )

            selected_circles.append(circle)
            selected_nodes.update(nodes_in_circle)

            # Remove from working graph (recalculate for next iteration)
            G_work.remove_nodes_from(nodes_in_circle)

        return list(selected_nodes)[:num_nodes]
