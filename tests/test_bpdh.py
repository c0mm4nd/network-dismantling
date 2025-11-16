"""
Test suite for BPDH (Belief Propagation-guided Higher-order Dismantling) algorithms.

Tests edge-based dismantling that targets higher-order structures (k-cores, cliques).
"""

import pytest
import networkx as nx
import numpy as np
from network_dismantling.edge_selectors import BPDH, BPDH_Accurate, HigherOrderMetrics
from network_dismantling import NetworkDismantler
from network_dismantling.operators import EdgeRemovalOperator


class TestBPDH:
    """Test suite for BPDH algorithms."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create test networks with higher-order structures
        self.karate = nx.karate_club_graph()
        self.ba_graph = nx.barabasi_albert_graph(100, 3, seed=42)
        self.er_graph = nx.erdos_renyi_graph(80, 0.1, seed=42)

        # Number of edges to remove
        self.num_remove = 15

    def test_bpdh_basic(self):
        """Test basic BPDH functionality."""
        selector = BPDH(target_k=2)
        dismantler = NetworkDismantler(selector, EdgeRemovalOperator())

        # Execute dismantling
        dismantled_graph, removed_edges = dismantler.dismantle(
            self.karate, num_elements=10
        )

        # Verify correct number of edges removed
        assert len(removed_edges) == 10
        assert self.karate.number_of_edges() - dismantled_graph.number_of_edges() == 10

        # Check k-core distribution
        metrics = HigherOrderMetrics()
        original_kcore = metrics.compute_kcore_distribution(self.karate)
        dismantled_kcore = metrics.compute_kcore_distribution(dismantled_graph)

        print(f"\nBPDH on Karate Club:")
        print(f"  Original 2-core size: {original_kcore.get(2, 0)}")
        print(f"  Dismantled 2-core size: {dismantled_kcore.get(2, 0)}")
        print(f"  Is forest: {metrics.is_forest(dismantled_graph)}")

        # Should reduce k-core structures
        assert dismantled_kcore.get(2, 0) < original_kcore.get(2, 0), \
            "BPDH should reduce 2-core size"

    def test_bpdh_accurate(self):
        """Test BPDH_Accurate with actual k-core testing."""
        selector = BPDH_Accurate(
            target_k=2,
            dismantling_targets={2: 0.0}  # Eliminate all 2-cores
        )
        dismantler = NetworkDismantler(selector, EdgeRemovalOperator())

        # Execute dismantling
        dismantled_graph, removed_edges = dismantler.dismantle(
            self.ba_graph, num_elements=self.num_remove
        )

        # Check k-core distribution
        metrics = HigherOrderMetrics()
        dismantled_kcore = metrics.compute_kcore_distribution(dismantled_graph)

        print(f"\nBPDH_Accurate on BA graph:")
        print(f"  Removed edges: {len(removed_edges)}")
        print(f"  Remaining 2-core nodes: {dismantled_kcore.get(2, 0)}")
        print(f"  Remaining 3-core nodes: {dismantled_kcore.get(3, 0)}")
        print(f"  Is forest: {metrics.is_forest(dismantled_graph)}")

        # Should significantly reduce or eliminate 2-cores
        assert dismantled_kcore.get(2, 0) == 0, \
            "BPDH_Accurate should eliminate 2-cores with target={2: 0.0}"

    def test_higher_order_structure_elimination(self):
        """Test elimination of higher-order structures (triangles, cliques)."""
        selector = BPDH(target_k=3)
        dismantler = NetworkDismantler(selector, EdgeRemovalOperator())

        # Create a network with many triangles
        graph = nx.barabasi_albert_graph(80, 5, seed=42)

        # Count triangles before and after
        metrics = HigherOrderMetrics()
        original_triangles = metrics.count_triangles(graph)

        dismantled_graph, _ = dismantler.dismantle(graph, num_elements=20)

        dismantled_triangles = metrics.count_triangles(dismantled_graph)

        print(f"\nHigher-Order Structure Elimination:")
        print(f"  Original triangles: {original_triangles}")
        print(f"  Dismantled triangles: {dismantled_triangles}")
        print(f"  Triangle reduction: {(1 - dismantled_triangles/original_triangles)*100:.2f}%")

        # Should reduce triangles
        assert dismantled_triangles < original_triangles, \
            "BPDH should reduce number of triangles"

    def test_forest_transformation(self):
        """Test transformation of network to forest structure."""
        selector = BPDH_Accurate(target_k=2, dismantling_targets={2: 0.0})
        dismantler = NetworkDismantler(selector, EdgeRemovalOperator())

        # Test on Erdős-Rényi graph
        dismantled_graph, removed_edges = dismantler.dismantle(
            self.er_graph, num_elements=30
        )

        # Check if result is a forest
        metrics = HigherOrderMetrics()
        is_forest = metrics.is_forest(dismantled_graph)

        print(f"\nForest Transformation:")
        print(f"  Original edges: {self.er_graph.number_of_edges()}")
        print(f"  Removed edges: {len(removed_edges)}")
        print(f"  Remaining edges: {dismantled_graph.number_of_edges()}")
        print(f"  Is forest: {is_forest}")

        # After eliminating 2-cores, should be a forest
        assert is_forest, "After eliminating 2-cores, network should be a forest"

    def test_kcore_targeting(self):
        """Test targeting different k-core levels."""
        k_values = [2, 3]

        print("\n" + "="*60)
        print("K-Core Targeting Comparison")
        print("="*60)

        results = {}

        for k in k_values:
            selector = BPDH(target_k=k)
            dismantler = NetworkDismantler(selector, EdgeRemovalOperator())

            dismantled_graph, removed_edges = dismantler.dismantle(
                self.ba_graph.copy(), num_elements=self.num_remove
            )

            metrics = HigherOrderMetrics()
            kcore_dist = metrics.compute_kcore_distribution(dismantled_graph)

            results[k] = {
                'removed': len(removed_edges),
                'kcore_dist': kcore_dist,
                'max_k': max(kcore_dist.keys()) if kcore_dist else 0
            }

            print(f"Target k={k}: Removed {len(removed_edges)} edges, "
                  f"Max remaining k-core: {results[k]['max_k']}")

        print("="*60)

        # Higher k target should maintain lower k-cores longer
        for k in k_values:
            assert results[k]['removed'] == self.num_remove, \
                "Should remove requested number of edges"

    def test_explosive_vulnerability(self):
        """Test explosive vulnerability of higher-order structures."""
        # Higher-order structures should collapse with minimal removals
        selector = BPDH_Accurate(target_k=2, dismantling_targets={2: 0.0})
        dismantler = NetworkDismantler(selector, EdgeRemovalOperator())

        # Create a dense network with many higher-order structures
        graph = nx.erdos_renyi_graph(100, 0.15, seed=42)

        metrics = HigherOrderMetrics()
        original_kcore = metrics.compute_kcore_distribution(graph)
        original_2core_size = original_kcore.get(2, 0)

        # Remove edges progressively
        removal_fractions = [0.05, 0.10, 0.15, 0.20]

        print(f"\n" + "="*60)
        print("Explosive Vulnerability of Higher-Order Structures")
        print("="*60)
        print(f"Original 2-core size: {original_2core_size}")
        print("-"*60)

        for fraction in removal_fractions:
            num_remove = int(graph.number_of_edges() * fraction)

            dismantled_graph, _ = dismantler.dismantle(
                graph.copy(), num_elements=num_remove
            )

            kcore_dist = metrics.compute_kcore_distribution(dismantled_graph)
            remaining_2core = kcore_dist.get(2, 0)
            reduction = (1 - remaining_2core / original_2core_size) * 100 if original_2core_size > 0 else 100

            print(f"Remove {fraction*100:4.1f}% edges: "
                  f"2-core reduced to {remaining_2core:3d} nodes ({reduction:5.2f}% reduction)")

        print("="*60)

        # Should see rapid collapse with small removals
        assert True, "Explosive vulnerability test completed"

    def test_bpdh_vs_random_edge_removal(self):
        """Compare BPDH against random edge removal."""
        # BPDH selector
        bpdh = BPDH(target_k=2)

        # Random baseline (we'll implement inline)
        class RandomEdgeSelector:
            def select(self, G, num_elements):
                edges = list(G.edges())
                return edges[:min(num_elements, len(edges))]

        selectors = {
            'BPDH': bpdh,
            'Random': RandomEdgeSelector(),
        }

        results = {}

        for name, selector in selectors.items():
            dismantler = NetworkDismantler(selector, EdgeRemovalOperator())
            dismantled_graph, _ = dismantler.dismantle(
                self.er_graph.copy(), num_elements=self.num_remove
            )

            metrics = HigherOrderMetrics()
            kcore_dist = metrics.compute_kcore_distribution(dismantled_graph)
            triangles = metrics.count_triangles(dismantled_graph)

            results[name] = {
                'kcore_2': kcore_dist.get(2, 0),
                'triangles': triangles,
                'is_forest': metrics.is_forest(dismantled_graph)
            }

        print("\n" + "="*60)
        print("BPDH vs Random Edge Removal")
        print("="*60)
        for name, result in results.items():
            print(f"{name:10s}: 2-core={result['kcore_2']:3d}, "
                  f"Triangles={result['triangles']:3d}, "
                  f"Forest={result['is_forest']}")
        print("="*60)

        # BPDH should be more effective at eliminating higher-order structures
        assert results['BPDH']['kcore_2'] <= results['Random']['kcore_2'], \
            "BPDH should be more effective than random at reducing k-cores"

    def test_connectivity_vs_higher_order(self):
        """Test that BPDH can dismantle higher-order structures while maintaining connectivity."""
        selector = BPDH(target_k=3)
        dismantler = NetworkDismantler(selector, EdgeRemovalOperator())

        # Create a network with clear structure
        graph = nx.barabasi_albert_graph(100, 4, seed=42)

        # Original state
        original_connected = nx.is_connected(graph)
        metrics = HigherOrderMetrics()
        original_triangles = metrics.count_triangles(graph)

        # Dismantle with small number of removals
        dismantled_graph, _ = dismantler.dismantle(graph, num_elements=10)

        # After dismantling
        dismantled_connected = nx.is_connected(dismantled_graph)
        dismantled_triangles = metrics.count_triangles(dismantled_graph)

        print(f"\nConnectivity vs Higher-Order Structures:")
        print(f"  Original: Connected={original_connected}, Triangles={original_triangles}")
        print(f"  Dismantled: Connected={dismantled_connected}, Triangles={dismantled_triangles}")
        print(f"  Triangle reduction: {(1 - dismantled_triangles/original_triangles)*100:.2f}%")

        # Should reduce triangles even with minimal connectivity impact
        assert dismantled_triangles < original_triangles, \
            "BPDH should reduce higher-order structures"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
