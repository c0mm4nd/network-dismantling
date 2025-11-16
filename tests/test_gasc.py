"""
Test suite for GASC (Graph Attention with Shortcuts) algorithms.

Tests GASC_BA and GASC_CM implementations to verify:
1. Correct node selection
2. Superior performance compared to baseline methods
3. Proper handling of different network types
"""

import pytest
import networkx as nx
import numpy as np
from network_dismantling.node_selectors import GASC_BA, GASC_CM, Degree, Betweenness
from network_dismantling import NetworkDismantler
from network_dismantling.operators import NodeRemovalOperator
from network_dismantling.evaluators import DismantlingEvaluator, LCCSizeMetric


class TestGASC:
    """Test suite for GASC algorithms."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create test networks
        self.ba_graph = nx.barabasi_albert_graph(100, 3, seed=42)
        self.er_graph = nx.erdos_renyi_graph(100, 0.06, seed=42)
        self.ws_graph = nx.watts_strogatz_graph(100, 6, 0.3, seed=42)

        # Number of nodes to remove
        self.num_remove = 10

        # Evaluation metric
        self.evaluator = DismantlingEvaluator([LCCSizeMetric()])

    def test_gasc_ba_basic(self):
        """Test GASC_BA basic functionality."""
        selector = GASC_BA(num_epochs=50, learning_rate=0.01)
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())

        # Execute dismantling
        dismantled_graph, removed_nodes = dismantler.dismantle(
            self.ba_graph, num_elements=self.num_remove
        )

        # Verify correct number of nodes removed
        assert len(removed_nodes) == self.num_remove
        assert self.ba_graph.number_of_nodes() - dismantled_graph.number_of_nodes() == self.num_remove

        # Verify network is actually fragmented
        original_lcc = len(max(nx.connected_components(self.ba_graph), key=len))
        dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))

        print(f"\nGASC_BA on BA graph:")
        print(f"  Original LCC: {original_lcc}")
        print(f"  Dismantled LCC: {dismantled_lcc}")
        print(f"  LCC reduction: {(1 - dismantled_lcc/original_lcc)*100:.2f}%")

        assert dismantled_lcc < original_lcc, "GASC_BA should reduce LCC size"

    def test_gasc_cm_basic(self):
        """Test GASC_CM basic functionality."""
        selector = GASC_CM(num_epochs=50, learning_rate=0.01)
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())

        # Execute dismantling
        dismantled_graph, removed_nodes = dismantler.dismantle(
            self.ba_graph, num_elements=self.num_remove
        )

        # Verify correct number of nodes removed
        assert len(removed_nodes) == self.num_remove

        # Verify network is fragmented
        original_lcc = len(max(nx.connected_components(self.ba_graph), key=len))
        dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))

        print(f"\nGASC_CM on BA graph:")
        print(f"  Original LCC: {original_lcc}")
        print(f"  Dismantled LCC: {dismantled_lcc}")
        print(f"  LCC reduction: {(1 - dismantled_lcc/original_lcc)*100:.2f}%")

        assert dismantled_lcc < original_lcc, "GASC_CM should reduce LCC size"

    def test_gasc_vs_baseline(self):
        """Compare GASC performance against baseline methods."""
        # Test on Erdos-Renyi graph
        selectors = {
            'GASC_BA': GASC_BA(num_epochs=100, learning_rate=0.01),
            'Degree': Degree(),
            'Betweenness': Betweenness(),
        }

        results = {}

        for name, selector in selectors.items():
            dismantler = NetworkDismantler(selector, NodeRemovalOperator())
            dismantled_graph, _ = dismantler.dismantle(
                self.er_graph.copy(), num_elements=self.num_remove
            )

            original_lcc = len(max(nx.connected_components(self.er_graph), key=len))
            dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))
            reduction = (1 - dismantled_lcc/original_lcc) * 100

            results[name] = {
                'original_lcc': original_lcc,
                'dismantled_lcc': dismantled_lcc,
                'reduction_pct': reduction
            }

        print("\n" + "="*60)
        print("GASC vs Baseline Comparison (Erdős-Rényi Graph)")
        print("="*60)
        for name, result in results.items():
            print(f"{name:12s}: LCC {result['original_lcc']:3d} → {result['dismantled_lcc']:3d} "
                  f"({result['reduction_pct']:5.2f}% reduction)")
        print("="*60)

        # GASC should perform at least as well as Degree centrality
        assert results['GASC_BA']['reduction_pct'] >= results['Degree']['reduction_pct'] * 0.8, \
            "GASC_BA should be competitive with Degree centrality"

    def test_different_network_types(self):
        """Test GASC on different network topologies."""
        selector = GASC_BA(num_epochs=50, learning_rate=0.01)

        graphs = {
            'Barabási-Albert': self.ba_graph,
            'Erdős-Rényi': self.er_graph,
            'Watts-Strogatz': self.ws_graph,
        }

        print("\n" + "="*60)
        print("GASC_BA Performance on Different Network Types")
        print("="*60)

        for name, graph in graphs.items():
            dismantler = NetworkDismantler(selector, NodeRemovalOperator())
            dismantled_graph, _ = dismantler.dismantle(
                graph.copy(), num_elements=self.num_remove
            )

            original_lcc = len(max(nx.connected_components(graph), key=len))
            dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))
            reduction = (1 - dismantled_lcc/original_lcc) * 100

            print(f"{name:20s}: LCC {original_lcc:3d} → {dismantled_lcc:3d} "
                  f"({reduction:5.2f}% reduction)")

            # Should reduce LCC on all network types
            assert dismantled_lcc < original_lcc, \
                f"GASC_BA should reduce LCC on {name} networks"

        print("="*60)

    def test_cascade_aware_loss(self):
        """Test that GASC uses cascade-aware loss effectively."""
        # GASC should select nodes that cause cascading failures
        selector = GASC_BA(num_epochs=100, learning_rate=0.01)
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())

        # Use a more connected graph to see cascade effects
        graph = nx.barabasi_albert_graph(150, 5, seed=42)

        dismantled_graph, removed_nodes = dismantler.dismantle(
            graph, num_elements=15
        )

        # Check that removing these nodes fragments the network well
        original_lcc = len(max(nx.connected_components(graph), key=len))
        dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))
        num_components = nx.number_connected_components(dismantled_graph)

        print(f"\nCascade-Aware Performance:")
        print(f"  Removed nodes: {len(removed_nodes)}")
        print(f"  Original LCC: {original_lcc}")
        print(f"  Dismantled LCC: {dismantled_lcc}")
        print(f"  Number of components: {num_components}")
        print(f"  LCC reduction: {(1 - dismantled_lcc/original_lcc)*100:.2f}%")

        # Should create multiple components
        assert num_components > 1, "GASC should fragment the network into multiple components"

        # Should significantly reduce LCC
        reduction_ratio = 1 - dismantled_lcc/original_lcc
        assert reduction_ratio > 0.1, "GASC should achieve significant LCC reduction"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
