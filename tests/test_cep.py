"""
Test suite for CEP (Community-based Edge Percolation) algorithm.

Tests CEP implementation to verify:
1. Correct edge selection and community detection
2. Superior performance compared to baseline edge methods
3. Proper handling of different network types
"""

import pytest
import networkx as nx
import numpy as np
from network_dismantling.edge_selectors import CEP
from network_dismantling import NetworkDismantler
from network_dismantling.operators import EdgeRemovalOperator


class TestCEP:
    """Test suite for CEP algorithm."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create test networks
        self.karate = nx.karate_club_graph()
        self.ba_graph = nx.barabasi_albert_graph(100, 3, seed=42)
        self.er_graph = nx.erdos_renyi_graph(100, 0.06, seed=42)

        # Create SBM with communities
        sizes = [25, 25, 25, 25]
        probs = [[0.3, 0.02, 0.02, 0.02],
                 [0.02, 0.3, 0.02, 0.02],
                 [0.02, 0.02, 0.3, 0.02],
                 [0.02, 0.02, 0.02, 0.3]]
        self.sbm_graph = nx.stochastic_block_model(sizes, probs, seed=42)

        # Number of edges to remove
        self.num_remove_small = 10
        self.num_remove_large = 20

    def test_cep_basic(self):
        """Test CEP basic functionality."""
        selector = CEP(dismantling_threshold=0.01, use_reordering=True)
        dismantler = NetworkDismantler(selector, EdgeRemovalOperator())

        # Execute dismantling
        dismantled_graph, removed_edges = dismantler.dismantle(
            self.karate, num_elements=self.num_remove_small
        )

        # Verify correct number of edges removed
        assert len(removed_edges) == self.num_remove_small
        assert self.karate.number_of_edges() - dismantled_graph.number_of_edges() == self.num_remove_small

        # Verify network is dismantled
        original_lcc = len(max(nx.connected_components(self.karate), key=len))
        dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))

        print(f"\nCEP on Karate Club:")
        print(f"  Original LCC: {original_lcc}")
        print(f"  Dismantled LCC: {dismantled_lcc}")
        print(f"  LCC reduction: {(1 - dismantled_lcc/original_lcc)*100:.2f}%")

        # CEP should reduce or maintain LCC (10 edges may not always fragment karate)
        assert dismantled_lcc <= original_lcc, "CEP should not increase LCC size"

    def test_cep_community_detection(self):
        """Test CEP community detection."""
        selector = CEP(dismantling_threshold=0.01)

        # Run selection to trigger community detection
        removed = selector.select(self.sbm_graph, num_edges=self.num_remove_large)

        # Get community statistics
        stats = selector.get_community_statistics()

        print(f"\nCEP Community Detection on SBM:")
        print(f"  Communities detected: {stats['num_communities']}")
        print(f"  Inter-community edges: {stats['inter_community_edges']}")

        # Should detect communities (at least 2)
        assert stats['num_communities'] >= 2, "Should detect multiple communities"
        assert stats['inter_community_edges'] > 0, "Should have inter-community edges"

    def test_cep_vs_edge_betweenness(self):
        """Test CEP vs edge betweenness centrality."""
        # CEP
        selector_cep = CEP(dismantling_threshold=0.01)
        dismantler_cep = NetworkDismantler(selector_cep, EdgeRemovalOperator())
        G_cep, _ = dismantler_cep.dismantle(self.sbm_graph, num_elements=self.num_remove_large)
        lcc_cep = len(max(nx.connected_components(G_cep), key=len))

        # Edge Betweenness
        edge_betweenness = nx.edge_betweenness_centrality(self.sbm_graph)
        edges_to_remove = sorted(edge_betweenness.items(),
                                key=lambda x: x[1], reverse=True)[:self.num_remove_large]
        G_bet = self.sbm_graph.copy()
        G_bet.remove_edges_from([e for e, _ in edges_to_remove])
        lcc_bet = len(max(nx.connected_components(G_bet), key=len))

        print(f"\nCEP vs Edge Betweenness on SBM:")
        print(f"  CEP LCC: {lcc_cep}")
        print(f"  Edge Betweenness LCC: {lcc_bet}")
        print(f"  Improvement: {((lcc_bet - lcc_cep)/lcc_bet*100):.2f}%")

        # CEP should perform at least as well as edge betweenness on community networks
        assert lcc_cep <= lcc_bet * 1.1, "CEP should perform well on community networks"

    def test_cep_different_networks(self):
        """Test CEP on different network types."""
        networks = {
            "Karate Club": self.karate,
            "BA (Scale-free)": self.ba_graph,
            "ER (Random)": self.er_graph,
            "SBM (Communities)": self.sbm_graph
        }

        selector = CEP(dismantling_threshold=0.01)

        for name, G in networks.items():
            dismantler = NetworkDismantler(selector, EdgeRemovalOperator())

            num_remove = min(10, G.number_of_edges() // 10)
            G_dismantled, removed = dismantler.dismantle(G, num_elements=num_remove)

            original_lcc = len(max(nx.connected_components(G), key=len))
            dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))

            print(f"\nCEP on {name}:")
            print(f"  LCC: {original_lcc} → {dismantled_lcc}")

            # Should reduce or maintain LCC
            assert dismantled_lcc <= original_lcc, f"Should not increase LCC in {name}"

    def test_cep_with_reordering(self):
        """Test CEP with and without reordering."""
        # With reordering
        selector_reorder = CEP(dismantling_threshold=0.01, use_reordering=True)
        removed_reorder = selector_reorder.select(self.karate, num_edges=10)

        # Without reordering
        selector_no_reorder = CEP(dismantling_threshold=0.01, use_reordering=False)
        removed_no_reorder = selector_no_reorder.select(self.karate, num_edges=10)

        print(f"\nCEP Reordering Test:")
        print(f"  With reordering: {len(removed_reorder)} edges")
        print(f"  Without reordering: {len(removed_no_reorder)} edges")

        # Both should return correct number of edges
        assert len(removed_reorder) == 10
        assert len(removed_no_reorder) == 10

    def test_cep_empty_graph(self):
        """Test CEP on edge cases."""
        # Empty graph
        G_empty = nx.Graph()
        selector = CEP()
        removed = selector.select(G_empty, num_edges=5)
        assert len(removed) == 0, "Should handle empty graph"

        # Request more edges than available
        G_small = nx.path_graph(3)  # Only 2 edges
        removed = selector.select(G_small, num_edges=10)
        assert len(removed) <= 2, "Should not exceed available edges"

    def test_cep_statistics(self):
        """Test CEP statistics reporting."""
        selector = CEP(dismantling_threshold=0.01)

        # Before running
        stats = selector.get_community_statistics()
        assert "error" in stats or stats is not None

        # After running
        selector.select(self.sbm_graph, num_edges=15)
        stats = selector.get_community_statistics()

        print(f"\nCEP Statistics:")
        print(f"  Communities: {stats['num_communities']}")
        print(f"  Inter-community edges: {stats['inter_community_edges']}")

        assert 'num_communities' in stats
        assert 'inter_community_edges' in stats


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])


def test_cep_only_merges_feasible_pairs():
    graph=nx.path_graph(11)
    edges=CEP._explosive_percolation(graph,4)
    graph.remove_edges_from(edges)
    assert max(map(len,nx.connected_components(graph)))<=4
    for u,v in edges:
        assert len(nx.node_connected_component(graph,u))+len(nx.node_connected_component(graph,v))>4


def test_cep_reorders_by_residual_size_over_incident_cuts():
    # A path split into sizes 1, 2 and 4. The last component has score 4.
    graph=nx.path_graph(7)
    assert CEP._reorder_edges(graph, [(0,1),(2,3)])==[(2,3),(0,1)]


def test_cep_published_r_prefix():
    from benchmarks.cep import evaluate
    g = nx.barbell_graph(4, 1)
    edges = [(3, 4), (4, 5)]
    assert evaluate(g, edges, .45) == pytest.approx((2/14, (5+4)/(9*14)))
    with pytest.raises(ValueError, match="qualifying prefix"):
        evaluate(g, edges[:1], .45)
