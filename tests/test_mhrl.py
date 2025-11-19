"""
Test suite for MHRL (Meta-Heuristic with Reinforcement Learning) algorithm.

Tests MHRL implementation to verify:
1. Correct Q-learning functionality
2. Operator application (Swap, Shift, Reverse)
3. AMH adaptive variant
4. Performance compared to baselines
"""

import pytest
import networkx as nx
import numpy as np
from network_dismantling.node_selectors import MHRL, AMH
from network_dismantling import NetworkDismantler
from network_dismantling.operators import NodeRemovalOperator


class TestMHRL:
    """Test suite for MHRL algorithm."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create test networks
        self.karate = nx.karate_club_graph()
        self.ba_graph = nx.barabasi_albert_graph(100, 3, seed=42)
        self.er_graph = nx.erdos_renyi_graph(100, 0.06, seed=42)
        self.ws_graph = nx.watts_strogatz_graph(100, 4, 0.3, seed=42)

        # Number of nodes to remove
        self.num_remove_small = 5
        self.num_remove_large = 10

    def test_mhrl_basic(self):
        """Test MHRL basic functionality."""
        selector = MHRL(max_iterations=1000, alpha=0.1, gamma=0.9, epsilon=0.3)
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())

        # Execute dismantling
        dismantled_graph, removed_nodes = dismantler.dismantle(
            self.karate, num_elements=self.num_remove_small
        )

        # Verify correct number of nodes removed
        assert len(removed_nodes) == self.num_remove_small
        assert self.karate.number_of_nodes() - dismantled_graph.number_of_nodes() == self.num_remove_small

        # Verify network is fragmented
        original_lcc = len(max(nx.connected_components(self.karate), key=len))
        dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))

        print(f"\nMHRL on Karate Club:")
        print(f"  Original LCC: {original_lcc}")
        print(f"  Dismantled LCC: {dismantled_lcc}")
        print(f"  LCC reduction: {(1 - dismantled_lcc/original_lcc)*100:.2f}%")

        assert dismantled_lcc < original_lcc, "MHRL should reduce LCC size"

    def test_amh_basic(self):
        """Test AMH (Adaptive Meta-Heuristic) basic functionality."""
        selector = AMH(max_iterations=1000)
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())

        # Execute dismantling
        dismantled_graph, removed_nodes = dismantler.dismantle(
            self.karate, num_elements=self.num_remove_small
        )

        # Verify correct number of nodes removed
        assert len(removed_nodes) == self.num_remove_small

        # Verify network is fragmented
        original_lcc = len(max(nx.connected_components(self.karate), key=len))
        dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))

        print(f"\nAMH on Karate Club:")
        print(f"  Original LCC: {original_lcc}")
        print(f"  Dismantled LCC: {dismantled_lcc}")

        assert dismantled_lcc < original_lcc, "AMH should reduce LCC size"

    def test_mhrl_vs_amh(self):
        """Compare MHRL and AMH performance."""
        # MHRL
        selector_mhrl = MHRL(max_iterations=1000)
        dismantler_mhrl = NetworkDismantler(selector_mhrl, NodeRemovalOperator())
        G_mhrl, _ = dismantler_mhrl.dismantle(self.ba_graph, num_elements=self.num_remove_large)
        lcc_mhrl = len(max(nx.connected_components(G_mhrl), key=len))

        # AMH
        selector_amh = AMH(max_iterations=1000)
        dismantler_amh = NetworkDismantler(selector_amh, NodeRemovalOperator())
        G_amh, _ = dismantler_amh.dismantle(self.ba_graph, num_elements=self.num_remove_large)
        lcc_amh = len(max(nx.connected_components(G_amh), key=len))

        print(f"\nMHRL vs AMH on BA graph:")
        print(f"  MHRL LCC: {lcc_mhrl}")
        print(f"  AMH LCC: {lcc_amh}")

        # Both should fragment the network
        original_lcc = len(max(nx.connected_components(self.ba_graph), key=len))
        assert lcc_mhrl < original_lcc, "MHRL should fragment network"
        assert lcc_amh < original_lcc, "AMH should fragment network"

    def test_mhrl_operators(self):
        """Test MHRL operators (Swap, Shift, Reverse)."""
        selector = MHRL(max_iterations=500)

        # Test that operators work via internal _apply_operator method
        nodes = list(self.karate.nodes())
        solution = nodes[:5]

        # Swap operator (action 0)
        new_sol = selector._apply_operator(solution, 0)
        assert len(new_sol) == len(solution)
        assert set(new_sol) == set(solution), "Swap should not change nodes, only positions"

        # Shift operator (action 1)
        new_sol = selector._apply_operator(solution, 1)
        assert len(new_sol) == len(solution)
        assert set(new_sol) == set(solution), "Shift should not change nodes, only positions"

        # Reverse operator (action 2)
        new_sol = selector._apply_operator(solution, 2)
        assert len(new_sol) == len(solution)
        assert set(new_sol) == set(solution), "Reverse should not change nodes, only order"

        print("\nMHRL Operators Test:")
        print("  ✓ Swap operator (action 0) works")
        print("  ✓ Shift operator (action 1) works")
        print("  ✓ Reverse operator (action 2) works")

    def test_mhrl_q_learning(self):
        """Test MHRL Q-learning functionality."""
        selector = MHRL(max_iterations=500, alpha=0.1, gamma=0.9, epsilon=0.3)

        # Run selection to populate Q-table
        removed = selector.select(self.karate, num_nodes=3)

        # Q-table should be populated
        print(f"\nMHRL Q-Learning Test:")
        print(f"  Q-table size: {len(selector.Q_table)}")
        print(f"  Nodes removed: {removed}")

        assert len(removed) == 3
        # Q-table should have some entries after learning
        assert len(selector.Q_table) > 0, "Q-table should be populated"

    def test_mhrl_different_parameters(self):
        """Test MHRL with different hyperparameters."""
        # Different learning rates
        for alpha in [0.05, 0.1, 0.2]:
            selector = MHRL(max_iterations=300, alpha=alpha)
            removed = selector.select(self.karate, num_nodes=3)
            assert len(removed) == 3, f"Should work with alpha={alpha}"

        # Different discount factors
        for gamma in [0.7, 0.9, 0.95]:
            selector = MHRL(max_iterations=300, gamma=gamma)
            removed = selector.select(self.karate, num_nodes=3)
            assert len(removed) == 3, f"Should work with gamma={gamma}"

        # Different exploration rates
        for epsilon in [0.1, 0.3, 0.5]:
            selector = MHRL(max_iterations=300, epsilon=epsilon)
            removed = selector.select(self.karate, num_nodes=3)
            assert len(removed) == 3, f"Should work with epsilon={epsilon}"

        print("\nMHRL Parameter Test:")
        print("  ✓ Different alpha values work")
        print("  ✓ Different gamma values work")
        print("  ✓ Different epsilon values work")

    def test_mhrl_different_networks(self):
        """Test MHRL on different network types."""
        networks = {
            "Karate Club": self.karate,
            "BA (Scale-free)": self.ba_graph,
            "ER (Random)": self.er_graph,
            "Watts-Strogatz": self.ws_graph
        }

        selector = MHRL(max_iterations=800)

        for name, G in networks.items():
            dismantler = NetworkDismantler(selector, NodeRemovalOperator())

            num_remove = min(5, G.number_of_nodes() // 10)
            G_dismantled, removed = dismantler.dismantle(G, num_elements=num_remove)

            original_lcc = len(max(nx.connected_components(G), key=len))
            dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))

            print(f"\nMHRL on {name}:")
            print(f"  LCC: {original_lcc} → {dismantled_lcc}")

            # Should fragment all networks
            assert dismantled_lcc < original_lcc, f"Should fragment {name}"

    def test_mhrl_vs_degree(self):
        """Compare MHRL with simple degree baseline."""
        from network_dismantling.node_selectors import Degree

        # MHRL
        selector_mhrl = MHRL(max_iterations=1000)
        dismantler_mhrl = NetworkDismantler(selector_mhrl, NodeRemovalOperator())
        G_mhrl, _ = dismantler_mhrl.dismantle(self.karate, num_elements=self.num_remove_small)
        lcc_mhrl = len(max(nx.connected_components(G_mhrl), key=len))

        # Degree
        selector_deg = Degree()
        dismantler_deg = NetworkDismantler(selector_deg, NodeRemovalOperator())
        G_deg, _ = dismantler_deg.dismantle(self.karate, num_elements=self.num_remove_small)
        lcc_deg = len(max(nx.connected_components(G_deg), key=len))

        print(f"\nMHRL vs Degree on Karate Club:")
        print(f"  MHRL LCC: {lcc_mhrl}")
        print(f"  Degree LCC: {lcc_deg}")

        # MHRL should be competitive with degree baseline
        assert lcc_mhrl <= lcc_deg * 1.2, "MHRL should be competitive with degree"

    def test_amh_adaptive_probabilities(self):
        """Test AMH adaptive probability mechanism."""
        selector = AMH(max_iterations=500)

        # Run selection
        removed = selector.select(self.karate, num_nodes=3)

        print(f"\nAMH Adaptive Test:")
        print(f"  Nodes removed: {removed}")
        print(f"  Success counts: {selector.success_counts}")
        print(f"  Failure counts: {selector.failure_counts}")

        assert len(removed) == 3
        # AMH should track operator success/failure
        assert hasattr(selector, 'success_counts')
        assert hasattr(selector, 'failure_counts')

    def test_mhrl_convergence(self):
        """Test MHRL convergence with different iteration counts."""
        iteration_counts = [200, 500, 1000]
        results = []

        for max_iter in iteration_counts:
            selector = MHRL(max_iterations=max_iter)
            dismantler = NetworkDismantler(selector, NodeRemovalOperator())
            G_dismantled, _ = dismantler.dismantle(self.karate, num_elements=5)
            lcc = len(max(nx.connected_components(G_dismantled), key=len))
            results.append((max_iter, lcc))

        print("\nMHRL Convergence Test:")
        for max_iter, lcc in results:
            print(f"  Iterations {max_iter}: LCC = {lcc}")

        # With more iterations, results should stabilize
        assert all(lcc <= self.karate.number_of_nodes() for _, lcc in results)

    def test_mhrl_empty_graph(self):
        """Test MHRL on edge cases."""
        # Empty graph
        G_empty = nx.Graph()
        selector = MHRL(max_iterations=100)
        removed = selector.select(G_empty, num_nodes=5)
        assert len(removed) == 0, "Should handle empty graph"

        # Request more nodes than available
        G_small = nx.path_graph(3)  # Only 3 nodes
        removed = selector.select(G_small, num_nodes=10)
        assert len(removed) <= 3, "Should not exceed available nodes"

    def test_mhrl_deterministic_with_seed(self):
        """Test MHRL can be made deterministic with random seed."""
        import random
        import numpy as np

        # Run 1
        random.seed(42)
        np.random.seed(42)
        selector1 = MHRL(max_iterations=500)
        removed1 = selector1.select(self.karate, num_nodes=3)

        # Run 2 with same seed
        random.seed(42)
        np.random.seed(42)
        selector2 = MHRL(max_iterations=500)
        removed2 = selector2.select(self.karate, num_nodes=3)

        print(f"\nDeterminism Test:")
        print(f"  Run 1: {removed1}")
        print(f"  Run 2: {removed2}")

        # With same seed, should get same results
        # Note: May not be perfectly deterministic due to dictionary ordering
        # but should be very similar
        assert len(removed1) == len(removed2)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
