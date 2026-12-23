"""
Test suite for Entanglement Centrality algorithms.

Tests physics-based functional dismantling using von Neumann entropy.
"""

import pytest
import networkx as nx
import numpy as np
from network_dismantling.node_selectors import (
    EntanglementCentrality, MultiscaleEntanglementCentrality,
    Degree, Betweenness
)
from network_dismantling import NetworkDismantler
from network_dismantling.operators import NodeRemovalOperator


class TestEntanglementCentrality:
    """Test suite for Entanglement Centrality algorithms."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create test networks
        self.karate = nx.karate_club_graph()
        self.ba_graph = nx.barabasi_albert_graph(100, 3, seed=42)
        self.er_graph = nx.erdos_renyi_graph(80, 0.08, seed=42)

        # Number of nodes to remove
        self.num_remove = 10

    def test_entanglement_basic(self):
        """Test basic EntanglementCentrality functionality."""
        selector = EntanglementCentrality(tau=1.0)
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())

        # Execute dismantling
        dismantled_graph, removed_nodes = dismantler.dismantle(
            self.karate, num_elements=5
        )

        # Verify correct number of nodes removed
        assert len(removed_nodes) == 5
        assert self.karate.number_of_nodes() - dismantled_graph.number_of_nodes() == 5

        # Verify network is fragmented
        original_lcc = len(max(nx.connected_components(self.karate), key=len))
        dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))

        print("\nEntanglement Centrality on Karate Club:")
        print(f"  Original LCC: {original_lcc}")
        print(f"  Dismantled LCC: {dismantled_lcc}")
        print(f"  LCC reduction: {(1 - dismantled_lcc/original_lcc)*100:.2f}%")

        assert dismantled_lcc < original_lcc, "Should reduce LCC size"

    def test_multiscale_entanglement(self):
        """Test MultiscaleEntanglementCentrality with multiple tau values."""
        # Use multiple time scales
        selector = MultiscaleEntanglementCentrality(tau_values=[0.5, 1.0, 2.0])
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())

        # Execute dismantling
        dismantled_graph, removed_nodes = dismantler.dismantle(
            self.ba_graph, num_elements=self.num_remove
        )

        # Verify correct operation
        assert len(removed_nodes) == self.num_remove

        original_lcc = len(max(nx.connected_components(self.ba_graph), key=len))
        dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))

        print("\nMultiscale Entanglement on BA graph:")
        print("  Tau values: [0.5, 1.0, 2.0]")
        print(f"  Original LCC: {original_lcc}")
        print(f"  Dismantled LCC: {dismantled_lcc}")
        print(f"  LCC reduction: {(1 - dismantled_lcc/original_lcc)*100:.2f}%")

        assert dismantled_lcc < original_lcc, "Multiscale should reduce LCC"

    def test_tau_parameter_effect(self):
        """Test effect of different tau (diffusion time) parameters."""
        tau_values = [0.1, 0.5, 1.0, 2.0, 5.0]

        print("\n" + "="*60)
        print("Effect of Diffusion Time Parameter (tau)")
        print("="*60)

        results = {}

        for tau in tau_values:
            selector = EntanglementCentrality(tau=tau)
            dismantler = NetworkDismantler(selector, NodeRemovalOperator())

            dismantled_graph, removed_nodes = dismantler.dismantle(
                self.er_graph.copy(), num_elements=self.num_remove
            )

            original_lcc = len(max(nx.connected_components(self.er_graph), key=len))
            dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))
            reduction = (1 - dismantled_lcc/original_lcc) * 100

            results[tau] = {
                'lcc': dismantled_lcc,
                'reduction_pct': reduction,
                'removed': removed_nodes
            }

            print(f"tau={tau:4.1f}: LCC {original_lcc:3d} → {dismantled_lcc:3d} "
                  f"({reduction:5.2f}% reduction)")

        print("="*60)

        # All tau values should reduce LCC
        for tau, result in results.items():
            assert result['reduction_pct'] > 0, \
                f"tau={tau} should reduce LCC"

    def test_entanglement_vs_centrality(self):
        """Compare Entanglement Centrality against traditional centrality methods."""
        selectors = {
            'Entanglement (τ=1.0)': EntanglementCentrality(tau=1.0),
            'Multiscale Entanglement': MultiscaleEntanglementCentrality(
                tau_values=[0.5, 1.0, 2.0]
            ),
            'Degree': Degree(),
            'Betweenness': Betweenness(),
        }

        results = {}

        for name, selector in selectors.items():
            dismantler = NetworkDismantler(selector, NodeRemovalOperator())
            dismantled_graph, _ = dismantler.dismantle(
                self.ba_graph.copy(), num_elements=self.num_remove
            )

            original_lcc = len(max(nx.connected_components(self.ba_graph), key=len))
            dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))
            reduction = (1 - dismantled_lcc/original_lcc) * 100
            num_components = nx.number_connected_components(dismantled_graph)

            results[name] = {
                'dismantled_lcc': dismantled_lcc,
                'reduction_pct': reduction,
                'num_components': num_components
            }

        print("\n" + "="*60)
        print("Entanglement Centrality vs Traditional Methods")
        print("="*60)
        print(f"Network: Barabási-Albert (N={self.ba_graph.number_of_nodes()}, "
              f"m=3)")
        print(f"Removed: {self.num_remove} nodes")
        print("-"*60)

        for name, result in results.items():
            print(f"{name:25s}: LCC={result['dismantled_lcc']:3d} "
                  f"({result['reduction_pct']:5.2f}% reduction), "
                  f"Components={result['num_components']:3d}")

        print("="*60)

        # Entanglement should be competitive with traditional methods
        assert results['Entanglement (τ=1.0)']['reduction_pct'] > 0, \
            "Entanglement should reduce network"

    def test_information_flow_disruption(self):
        """Test that Entanglement Centrality disrupts information flow."""
        # Use tau=1.0 for moderate diffusion time
        selector = EntanglementCentrality(tau=1.0)
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())

        # Test on a more structured network
        graph = nx.watts_strogatz_graph(100, 6, 0.3, seed=42)

        dismantled_graph, removed_nodes = dismantler.dismantle(
            graph, num_elements=15
        )

        # Calculate average path length (proxy for information flow efficiency)
        def avg_path_length(G):
            """Calculate average shortest path length for connected components."""
            lengths = []
            for component in nx.connected_components(G):
                if len(component) > 1:
                    subgraph = G.subgraph(component)
                    lengths.extend(dict(nx.all_pairs_shortest_path_length(subgraph)).values())
            if not lengths:
                return float('inf')
            all_lengths = [length for d in lengths for length in d.values() if length > 0]
            return np.mean(all_lengths) if all_lengths else float('inf')

        original_avg_path = avg_path_length(graph)
        dismantled_avg_path = avg_path_length(dismantled_graph)

        print("\nInformation Flow Disruption:")
        print(f"  Original avg path length: {original_avg_path:.2f}")
        print(f"  Dismantled avg path length: {dismantled_avg_path:.2f}")
        print(f"  Path length increase: {dismantled_avg_path/original_avg_path:.2f}x")

        # Dismantling should increase path lengths (reduce information flow)
        assert dismantled_avg_path > original_avg_path, \
            "Entanglement dismantling should disrupt information flow"

    def test_functional_dismantling(self):
        """Test functional dismantling effectiveness."""
        selector = MultiscaleEntanglementCentrality(tau_values=[0.5, 1.0, 2.0])
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())

        # Create a network with clear functional structure
        # Combine two communities
        g1 = nx.complete_graph(20)
        g2 = nx.complete_graph(20)
        graph = nx.disjoint_union(g1, g2)

        # Add a few inter-community edges
        graph.add_edges_from([(0, 20), (5, 25), (10, 30)])

        dismantled_graph, removed_nodes = dismantler.dismantle(
            graph, num_elements=10
        )

        original_components = nx.number_connected_components(graph)
        dismantled_components = nx.number_connected_components(dismantled_graph)

        print("\nFunctional Dismantling (Two-Community Network):")
        print(f"  Original components: {original_components}")
        print(f"  Dismantled components: {dismantled_components}")
        print(f"  Created new components: {dismantled_components - original_components}")

        # Should create more components by breaking functional structures
        assert dismantled_components >= original_components, \
            "Should maintain or increase number of components"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])


def test_detachment_keeps_isolates_in_density_matrix():
    from scipy.linalg import expm
    graph=nx.path_graph(6)
    graph.add_node("isolated")
    mode=EntanglementCentrality(tau=1.2)
    def entropy(h):
        propagator=expm(-1.2*nx.laplacian_matrix(h).toarray())
        p=np.linalg.eigvalsh(propagator/np.trace(propagator))
        return -sum(p*np.log2(p))
    gains=mode.gains(graph)
    assert "isolated" not in gains
    for v in gains:
        h=graph.copy()
        h.remove_edges_from(list(h.edges(v)))
        assert gains[v]==pytest.approx(entropy(h)-entropy(graph))
    assert mode._compute_von_neumann_entropy(nx.empty_graph(7))==pytest.approx(np.log2(7))


@pytest.mark.parametrize("metric", ["compute_ari", "compute_asdd"])
def test_diffusion_eigendecomposition_fallback(monkeypatch, metric):
    from scipy import linalg

    graph = nx.path_graph(5)
    measure = getattr(EntanglementCentrality(tau=0.7), metric)
    expected = measure(graph)

    def fail_expm(matrix):
        raise np.linalg.LinAlgError("matrix exponential failed")

    monkeypatch.setattr(linalg, "expm", fail_expm)
    assert measure(graph) == pytest.approx(expected)
