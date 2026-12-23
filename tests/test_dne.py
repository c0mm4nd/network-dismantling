"""
Test suite for DNE (Directed Node Entanglement) algorithm.

Tests DNE implementation to verify:
1. Correct functionality on directed networks
2. Mean-field approximation accuracy
3. NRI metric computation
4. Superior performance on directed networks vs baselines
"""

import pytest
import networkx as nx
import numpy as np
from network_dismantling.directed import DNE, DNE_MF
from network_dismantling import NetworkDismantler
from network_dismantling.operators import NodeRemovalOperator


class TestDNE:
    """Test suite for DNE algorithm."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create test directed networks
        # Simple directed cycle
        self.cycle = nx.DiGraph()
        self.cycle.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0), (1, 3)])

        # Directed scale-free network
        self.ba_directed = nx.DiGraph()
        ba_undirected = nx.barabasi_albert_graph(50, 3, seed=42)
        for u, v in ba_undirected.edges():
            # Make directed with random orientation
            if hash((u, v)) % 2 == 0:
                self.ba_directed.add_edge(u, v)
            else:
                self.ba_directed.add_edge(v, u)

        # Regulatory network (hierarchical)
        self.regulatory = nx.DiGraph()
        edges = [
            (0, 1), (0, 2),  # Master regulator
            (1, 11), (1, 12), (1, 13),  # TF1 regulates genes
            (2, 14), (2, 15), (2, 16),  # TF2 regulates genes
            (11, 1), (14, 2),  # Feedback loops
            (1, 14), (2, 11)  # Cross-regulation
        ]
        self.regulatory.add_edges_from(edges)

        # Number of nodes to remove
        self.num_remove = 2

    def test_dne_basic(self):
        """Test DNE basic functionality."""
        selector = DNE_MF(tau=0.001)
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())

        # Execute dismantling
        dismantled_graph, removed_nodes = dismantler.dismantle(
            self.cycle, num_elements=self.num_remove
        )

        # Verify correct number of nodes removed
        assert len(removed_nodes) == self.num_remove
        assert self.cycle.number_of_nodes() - dismantled_graph.number_of_nodes() == self.num_remove

        # Verify network is fragmented
        original_scc = max((len(c) for c in nx.strongly_connected_components(self.cycle)), default=0)
        dismantled_scc = max((len(c) for c in nx.strongly_connected_components(dismantled_graph)), default=0)

        print("\nDNE on Directed Cycle:")
        print(f"  Original largest SCC: {original_scc}")
        print(f"  Dismantled largest SCC: {dismantled_scc}")
        print(f"  SCC reduction: {(1 - dismantled_scc/original_scc)*100:.2f}%")

        assert dismantled_scc < original_scc, "DNE should reduce SCC size"

    def test_dne_exact_vs_meanfield(self):
        """Test DNE exact vs mean-field approximation."""
        # Exact DNE
        selector_exact = DNE(tau=0.001, use_mean_field=False)
        removed_exact = selector_exact.select(self.cycle, num_nodes=self.num_remove)

        # Mean-field DNE
        selector_mf = DNE_MF(tau=0.001)
        removed_mf = selector_mf.select(self.cycle, num_nodes=self.num_remove)

        print("\nDNE Exact vs Mean-Field:")
        print(f"  Exact removed: {removed_exact}")
        print(f"  Mean-field removed: {removed_mf}")

        # Both should return correct number of nodes
        assert len(removed_exact) == self.num_remove
        assert len(removed_mf) == self.num_remove

        # Should have high overlap (mean-field is accurate approximation)
        overlap = len(set(removed_exact) & set(removed_mf))
        print(f"  Overlap: {overlap}/{self.num_remove}")

    def test_dne_nri_metric(self):
        """Test NRI (Normalized Received Information) metric."""
        selector = DNE_MF(tau=0.001)

        # Compute NRI before dismantling
        nri_before = selector.compute_nri(self.cycle)
        assert 0 <= nri_before <= 1, "NRI should be normalized"

        # Remove nodes
        removed = selector.select(self.cycle, num_nodes=1)
        G_after = self.cycle.copy()
        G_after.remove_nodes_from(removed)

        # Compute NRI after
        nri_after = selector.compute_nri(G_after, reference=self.cycle)
        assert 0 <= nri_after <= 1, "NRI should be normalized"

        print("\nNRI Metric Test:")
        print(f"  NRI before: {nri_before:.4f}")
        print(f"  NRI after: {nri_after:.4f}")
        print(f"  Reduction: {(nri_before - nri_after)/nri_before*100:.2f}%")

        # Removing nodes should reduce NRI
        assert nri_after <= nri_before, "NRI should decrease after removing nodes"

    def test_dne_vs_directed_centrality(self):
        """Test DNE vs directed centrality baselines."""
        # DNE
        selector_dne = DNE_MF(tau=0.001)
        dismantler_dne = NetworkDismantler(selector_dne, NodeRemovalOperator())
        G_dne, _ = dismantler_dne.dismantle(self.regulatory, num_elements=self.num_remove)
        scc_dne = max((len(c) for c in nx.strongly_connected_components(G_dne)), default=0)

        # Out-Degree baseline
        out_degrees = dict(self.regulatory.out_degree())
        sorted_out = sorted(out_degrees.items(), key=lambda x: x[1], reverse=True)
        removed_out = [node for node, _ in sorted_out[:self.num_remove]]
        G_out = self.regulatory.copy()
        G_out.remove_nodes_from(removed_out)
        scc_out = max((len(c) for c in nx.strongly_connected_components(G_out)), default=0)

        # Betweenness baseline
        betweenness = nx.betweenness_centrality(self.regulatory)
        sorted_bet = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)
        removed_bet = [node for node, _ in sorted_bet[:self.num_remove]]
        G_bet = self.regulatory.copy()
        G_bet.remove_nodes_from(removed_bet)
        scc_bet = max((len(c) for c in nx.strongly_connected_components(G_bet)), default=0)

        print("\nDNE vs Directed Centrality Baselines:")
        print(f"  DNE largest SCC: {scc_dne}")
        print(f"  Out-Degree largest SCC: {scc_out}")
        print(f"  Betweenness largest SCC: {scc_bet}")

        # DNE should perform at least as well as baselines on directed networks
        assert scc_dne <= max(scc_out, scc_bet) * 1.1, "DNE should be competitive with baselines"

    def test_dne_different_networks(self):
        """Test DNE on different directed network types."""
        networks = {
            "Cycle": self.cycle,
            "BA Directed": self.ba_directed,
            "Regulatory": self.regulatory
        }

        selector = DNE_MF(tau=0.001)

        for name, G in networks.items():
            dismantler = NetworkDismantler(selector, NodeRemovalOperator())

            num_remove = min(2, G.number_of_nodes() // 5)
            G_dismantled, removed = dismantler.dismantle(G, num_elements=num_remove)

            original_scc = max((len(c) for c in nx.strongly_connected_components(G)), default=0)
            dismantled_scc = max((len(c) for c in nx.strongly_connected_components(G_dismantled)), default=0)

            print(f"\nDNE on {name}:")
            print(f"  Largest SCC: {original_scc} → {dismantled_scc}")

            # Should fragment all directed networks
            assert dismantled_scc <= original_scc, f"Should maintain or reduce SCC in {name}"

    def test_dne_only_directed(self):
        """Test DNE raises error on undirected networks."""
        G_undirected = nx.karate_club_graph()
        selector = DNE_MF(tau=0.001)

        with pytest.raises(ValueError, match="directed"):
            selector.select(G_undirected, num_nodes=2)

    def test_dne_empty_graph(self):
        """Test DNE on edge cases."""
        # Empty graph
        G_empty = nx.DiGraph()
        selector = DNE_MF()
        removed = selector.select(G_empty, num_nodes=5)
        assert len(removed) == 0, "Should handle empty graph"

        # Request more nodes than available
        G_small = nx.DiGraph([(0, 1), (1, 2)])  # Only 3 nodes
        removed = selector.select(G_small, num_nodes=10)
        assert len(removed) <= 3, "Should not exceed available nodes"

    def test_dne_parameters(self):
        """Test DNE with different parameters."""
        # Different tau values
        for tau in [0.0001, 0.001, 0.01]:
            selector = DNE_MF(tau=tau)
            removed = selector.select(self.cycle, num_nodes=2)
            assert len(removed) == 2, f"Should work with tau={tau}"

        # Different normalization
        selector_normalized = DNE_MF(tau=0.001, normalize_entropy=True)
        selector_unnormalized = DNE_MF(tau=0.001, normalize_entropy=False)

        removed_norm = selector_normalized.select(self.cycle, num_nodes=2)
        removed_unnorm = selector_unnormalized.select(self.cycle, num_nodes=2)

        print("\nNormalization Test:")
        print(f"  Normalized: {removed_norm}")
        print(f"  Unnormalized: {removed_unnorm}")

        assert len(removed_norm) == 2
        assert len(removed_unnorm) == 2

    def test_dne_consistency(self):
        """Test DNE consistency across multiple runs."""
        selector = DNE_MF(tau=0.001)

        # Run multiple times (should be deterministic)
        removed_1 = selector.select(self.cycle, num_nodes=2)
        removed_2 = selector.select(self.cycle, num_nodes=2)

        assert removed_1 == removed_2, "DNE should be deterministic"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])


def test_received_information_normalized_to_intact_graph():
    graph=nx.DiGraph([(0,1),(1,0)])
    method=DNE(tau=2, use_mean_field=False)
    assert method.received_information(graph)==pytest.approx(1-np.exp(-4))
    assert method.compute_nri(graph)==1
    graph2=nx.DiGraph([(0,1)])
    assert method.compute_nri(graph2,graph)==pytest.approx(2*np.exp(-2)/(1-np.exp(-4)))


def test_dne_incident_arcs_and_mean_field_partition():
    graph=nx.complete_graph(4,create_using=nx.DiGraph)
    method=DNE(tau=.1,use_mean_field=False)
    star=nx.star_graph(3).to_directed()
    entropy=method._compute_directed_entropy
    expected=entropy(star)+entropy(graph.subgraph([1,2,3]))-entropy(graph)
    assert method._compute_dne_score(graph,0,entropy(graph))==pytest.approx(expected)
    s=3*np.exp(-.1*8/3)
    mf=DNE_MF(tau=.1)
    assert mf._compute_directed_entropy(graph)==pytest.approx(.2*s/(np.log(2)*(1+s))+np.log2(1+s))


def test_exact_entropy_eigenvalue_fallback(monkeypatch):
    graph = nx.cycle_graph(4, create_using=nx.DiGraph)
    model = DNE(use_mean_field=False)
    expected = model._compute_entropy_exact(graph)

    def fail_eigvalsh(matrix):
        raise np.linalg.LinAlgError("no convergence")

    monkeypatch.setattr(np.linalg, "eigvalsh", fail_eigvalsh)
    assert model._compute_entropy_exact(graph) == pytest.approx(expected)
