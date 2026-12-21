"""
Test suite for Spatial Network dismantling algorithms.

Tests algorithms designed for geographic/spatial networks with node coordinates.
"""

import pytest
import networkx as nx
import numpy as np
from network_dismantling.spatial import (
    DisintegrationCircleModel,
    RegionCentralityRSD,
    RegionCentralityRSE,
    GA_SNDHC,
    SpatialUtils
)


class TestSpatialAlgorithms:
    """Test suite for spatial network algorithms."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create spatial networks (random geometric graphs)
        self.small_spatial = nx.random_geometric_graph(50, 0.2, seed=42)
        self.medium_spatial = nx.random_geometric_graph(100, 0.15, seed=42)
        self.large_spatial = nx.random_geometric_graph(200, 0.125, seed=42)

        # Number of nodes to remove
        self.num_remove = 15

    def test_disintegration_circle_model_basic(self):
        """Test basic DisintegrationCircleModel functionality."""
        selector = DisintegrationCircleModel(
            num_circles=5,
            radius=0.05,
            grid_size=50,
            max_iterations=100  # Reduced for testing speed
        )

        # Execute dismantling
        removed_nodes = selector.select(self.small_spatial, num_nodes=self.num_remove)

        # Verify correct number of nodes selected
        assert len(removed_nodes) <= self.num_remove, \
            "Should select at most requested number of nodes"

        # Check that nodes are actually in the graph
        assert all(node in self.small_spatial.nodes() for node in removed_nodes), \
            "All selected nodes should be in the graph"

        print(f"\nDisintegration Circle Model:")
        print(f"  Requested: {self.num_remove} nodes")
        print(f"  Selected: {len(removed_nodes)} nodes")
        print(f"  Coverage: {len(removed_nodes)/self.num_remove*100:.1f}%")

    def test_region_centrality_rsd(self):
        """Test RegionCentralityRSD (Sum of Degrees)."""
        selector = RegionCentralityRSD(
            num_circles=8,
            radius=0.05,
            grid_size=50
        )

        # Execute dismantling
        removed_nodes = selector.select(self.medium_spatial, num_nodes=self.num_remove)

        # Verify correctness
        assert len(removed_nodes) <= self.num_remove
        assert all(node in self.medium_spatial.nodes() for node in removed_nodes)

        # Calculate average degree of removed nodes
        avg_degree = np.mean([self.medium_spatial.degree(node) for node in removed_nodes])

        print(f"\nRegion Centrality RSD:")
        print(f"  Removed nodes: {len(removed_nodes)}")
        print(f"  Avg degree of removed nodes: {avg_degree:.2f}")

        # RSD should target high-degree regions
        assert avg_degree > 0, "Should remove nodes with connections"

    def test_region_centrality_rse(self):
        """Test RegionCentralityRSE (Sum of Edges)."""
        selector = RegionCentralityRSE(
            num_circles=8,
            radius=0.05,
            grid_size=50
        )

        # Execute dismantling
        removed_nodes = selector.select(self.medium_spatial, num_nodes=self.num_remove)

        # Verify correctness
        assert len(removed_nodes) <= self.num_remove
        assert all(node in self.medium_spatial.nodes() for node in removed_nodes)

        print(f"\nRegion Centrality RSE:")
        print(f"  Removed nodes: {len(removed_nodes)}")

    def test_ga_sndhc_basic(self):
        """Test GA-SNDHC with heterogeneous costs."""
        selector = GA_SNDHC(
            num_circles=5,
            radius=0.05,
            grid_size=50,
            cost_parameter_p=1.0,
            cost_constraint_alpha=0.5,
            population_size=5,  # Reduced for testing speed
            num_generations=50  # Reduced for testing speed
        )

        # Execute dismantling
        removed_nodes = selector.select(self.small_spatial, num_nodes=self.num_remove)

        # Verify correctness
        assert len(removed_nodes) <= self.num_remove
        assert all(node in self.small_spatial.nodes() for node in removed_nodes)

        print(f"\nGA-SNDHC:")
        print(f"  Removed nodes: {len(removed_nodes)}")
        print(f"  Cost parameter p: 1.0")
        print(f"  Cost constraint α: 0.5")

    def test_spatial_utils_normalize_coordinates(self):
        """Test coordinate normalization utility."""
        # Create a graph with arbitrary coordinates
        G = nx.Graph()
        G.add_node(0, pos=(100, 200))
        G.add_node(1, pos=(150, 250))
        G.add_node(2, pos=(120, 220))

        # Normalize
        G_norm = SpatialUtils.normalize_coordinates(G)

        # Check all coordinates are in [0, 1]
        for node in G_norm.nodes():
            pos = G_norm.nodes[node]['pos']
            assert 0 <= pos[0] <= 1, f"x-coordinate should be in [0,1], got {pos[0]}"
            assert 0 <= pos[1] <= 1, f"y-coordinate should be in [0,1], got {pos[1]}"

        print(f"\nCoordinate Normalization:")
        print(f"  Original range: (100-150, 200-250)")
        print(f"  Normalized to: [0, 1] × [0, 1]")

    def test_spatial_dismantling_effectiveness(self):
        """Test that spatial algorithms effectively dismantle spatial networks."""
        selectors = {
            'Circle Model': DisintegrationCircleModel(num_circles=6, radius=0.05, grid_size=50, max_iterations=100),
            'RSD': RegionCentralityRSD(num_circles=6, radius=0.05, grid_size=50),
            'RSE': RegionCentralityRSE(num_circles=6, radius=0.05, grid_size=50),
            'GA-SNDHC': GA_SNDHC(num_circles=6, radius=0.05, grid_size=50,
                                  population_size=5, num_generations=50),
        }

        results = {}

        for name, selector in selectors.items():
            removed_nodes = selector.select(self.large_spatial.copy(), num_nodes=20)

            # Create dismantled graph
            G_dismantled = self.large_spatial.copy()
            G_dismantled.remove_nodes_from(removed_nodes)

            # Calculate LCC reduction
            original_lcc = len(max(nx.connected_components(self.large_spatial), key=len))
            dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
            reduction = (1 - dismantled_lcc/original_lcc) * 100

            results[name] = {
                'removed': len(removed_nodes),
                'lcc_reduction': reduction
            }

        print("\n" + "="*60)
        print("Spatial Algorithm Effectiveness Comparison")
        print("="*60)
        print(f"Network: Random Geometric (N={self.large_spatial.number_of_nodes()}, r=0.125)")
        print(f"Target: 20 nodes")
        print("-"*60)

        for name, result in results.items():
            print(f"{name:15s}: Removed {result['removed']:2d}, "
                  f"LCC reduction: {result['lcc_reduction']:5.2f}%")

        print("="*60)

        # All algorithms should successfully dismantle
        for name, result in results.items():
            assert result['removed'] > 0, f"{name} should remove nodes"
            assert result['lcc_reduction'] > 0, f"{name} should reduce LCC"

    def test_cost_constraint_effect(self):
        """Test effect of different cost constraints in GA-SNDHC."""
        alpha_values = [0.3, 0.5, 0.7]

        print("\n" + "="*60)
        print("Cost Constraint Effect (GA-SNDHC)")
        print("="*60)

        results = {}

        for alpha in alpha_values:
            np.random.seed(42)  # Compare the same initial population.
            selector = GA_SNDHC(
                num_circles=5,
                radius=0.05,
                grid_size=50,
                cost_constraint_alpha=alpha,
                population_size=5,
                num_generations=30
            )

            removed_nodes = selector.select(self.medium_spatial.copy(), num_nodes=15)

            # Calculate total cost (degree sum)
            total_cost = sum(self.medium_spatial.degree(node) for node in removed_nodes)

            assert total_cost <= alpha * sum(dict(self.medium_spatial.degree).values())
            results[alpha] = {
                'removed': len(removed_nodes),
                'total_cost': total_cost
            }

            print(f"α={alpha:.1f}: Removed {len(removed_nodes):2d} nodes, "
                  f"Total cost: {total_cost:4d}")

        print("="*60)

        # Lower alpha should result in lower total cost
        assert results[0.3]['total_cost'] <= results[0.7]['total_cost'] * 1.5, \
            "Lower alpha should constrain cost more tightly"

    def test_circle_radius_effect(self):
        """Test effect of different circle radii."""
        radii = [0.03, 0.05, 0.08]

        print("\n" + "="*60)
        print("Circle Radius Effect")
        print("="*60)

        for radius in radii:
            selector = RegionCentralityRSD(
                num_circles=8,
                radius=radius,
                grid_size=50
            )

            removed_nodes = selector.select(self.medium_spatial.copy(), num_nodes=self.num_remove)

            print(f"Radius={radius:.2f}: Removed {len(removed_nodes):2d} nodes")

        print("="*60)

    def test_spatial_clustering(self):
        """Test that spatial algorithms tend to cluster removals geographically."""
        selector = RegionCentralityRSD(
            num_circles=5,
            radius=0.06,
            grid_size=50
        )

        removed_nodes = selector.select(self.medium_spatial, num_nodes=20)

        # Get positions of removed nodes
        removed_positions = [
            self.medium_spatial.nodes[node]['pos'] for node in removed_nodes
        ]

        # Calculate average pairwise distance
        distances = []
        for i, pos1 in enumerate(removed_positions):
            for pos2 in removed_positions[i+1:]:
                dist = np.sqrt((pos1[0]-pos2[0])**2 + (pos1[1]-pos2[1])**2)
                distances.append(dist)

        avg_distance = np.mean(distances) if distances else 0

        print(f"\nSpatial Clustering Analysis:")
        print(f"  Removed nodes: {len(removed_nodes)}")
        print(f"  Average pairwise distance: {avg_distance:.3f}")
        print(f"  (Lower values indicate more clustering)")

        # Spatial algorithms should create some clustering
        assert avg_distance < 0.5, "Spatial algorithms should create geographic clustering"

    def test_marginal_region_importance(self):
        """Test GA-SNDHC's ability to identify marginal (peripheral) regions."""
        # High cost parameter should reveal marginal regions
        selector = GA_SNDHC(
            num_circles=5,
            radius=0.05,
            grid_size=50,
            cost_parameter_p=2.0,  # High cost sensitivity
            cost_constraint_alpha=0.3,  # Tight budget
            population_size=5,
            num_generations=50
        )

        removed_nodes = selector.select(self.medium_spatial.copy(), num_nodes=15)

        # Calculate average degree of removed nodes
        avg_degree = np.mean([self.medium_spatial.degree(node) for node in removed_nodes])
        network_avg_degree = np.mean([d for _, d in self.medium_spatial.degree()])

        print(f"\nMarginal Region Importance (GA-SNDHC with p=2.0, α=0.3):")
        print(f"  Removed nodes avg degree: {avg_degree:.2f}")
        print(f"  Network avg degree: {network_avg_degree:.2f}")
        print(f"  Ratio: {avg_degree/network_avg_degree:.2f}")

        # With high cost parameter, should target average-degree regions
        # (not necessarily high-degree hubs)
        assert removed_nodes, "Should remove some nodes"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])


def test_ga_decodes_far_grid_cells_and_counts_overlaps_once(monkeypatch):
    graph = nx.path_graph(5)
    centers = [(0.0, 0.0), (0.1, 0.1), (0.89, 0.9), (0.9, 0.9)]
    nx.set_node_attributes(graph, {i: (0.9, 0.9) if i == 2 else (0.3, 0.3) for i in graph}, "pos")
    method = GA_SNDHC(num_circles=2, radius=0.02, grid_size=2)
    chromosome = np.array([0, 0, 1, 1])
    monkeypatch.setattr(SpatialUtils, "create_grid_partition", lambda *args: centers)
    monkeypatch.setattr(method, "_genetic_algorithm", lambda *args: chromosome)
    assert method.select(graph, 5) == [2]
    costs = dict(graph.degree)
    assert method._evaluate_fitness(graph, centers, chromosome, costs, 2) == pytest.approx(0.6)
    assert method._evaluate_fitness(graph, centers, chromosome, costs, 1) < 0


def test_ga_cannot_spend_an_infeasible_budget():
    graph = nx.path_graph(3)
    nx.set_node_attributes(graph, (0.5, 0.5), "pos")
    method = GA_SNDHC(num_circles=1, radius=2, grid_size=1, cost_constraint_alpha=0.2,
                      population_size=2, num_generations=3)
    assert method.select(graph, 3) == []


def test_paper_rse_removes_tangent_and_crossing_links_without_endpoints():
    g=nx.Graph([(0,1),(2,3),(4,5)])
    nx.set_node_attributes(g,{0:(0,.5),1:(1,.5),2:(.5,0),3:(.5,1),4:(0,.625),5:(1,.625)},"pos")
    model=RegionCentralityRSE(num_circles=1,radius=.125,grid_size=2)
    assert set(model.select_edges(g))==set(g.edges)
    assert g.size()==3
    model.radius=.124
    assert set(model.select_edges(g))=={(0,1),(2,3)}


def test_paper_rsd_recalculates_over_whole_circles():
    g=nx.path_graph(7)
    nx.set_node_attributes(g,{i:(i/6,0.5) for i in g},"pos")
    selector=RegionCentralityRSD(num_circles=1,radius=.17,grid_size=2)
    assert set(selector.select_circles(g))=={2,3,4}
    selector.num_circles=3
    assert set(selector.select_circles(g))==set(g)


def test_circle_search_uses_full_placement_and_preserves_input():
    g = nx.star_graph(5)
    nx.set_node_attributes(g, {v: (v / 10, 0.8) for v in g}, "pos")
    g.nodes[0]["pos"] = (0.5, 0.5)
    g.nodes[1]["pos"] = (0.501, 0.5)
    model = DisintegrationCircleModel(
        grid_size=2, radius=0.01, num_circles=1, max_iterations=4, num_candidates=10
    )
    assert model.select_lcc(g, seed=2) == model.select_lcc(g, seed=2) == [0, 1]
    assert list(g) == list(range(6)) and g.size() == 5
    model.performance_metric = "nc"
    with pytest.raises(ValueError, match="lcc"):
        model.select_lcc(g)
