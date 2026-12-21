"""
Test suite for GND (Generalized Network Dismantling) algorithms.

Tests spectral bisection with node costs and reinsertion.
"""

import pytest
import networkx as nx
import numpy as np
from network_dismantling.node_selectors import GND, Degree, Betweenness
from network_dismantling import NetworkDismantler
from network_dismantling.operators import NodeRemovalOperator


class TestGND:
    """Test suite for GND algorithms."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create test networks
        self.karate = nx.karate_club_graph()
        self.ba_graph = nx.barabasi_albert_graph(100, 3, seed=42)
        self.er_graph = nx.erdos_renyi_graph(100, 0.06, seed=42)

        # Number of nodes to remove
        self.num_remove = 10

    def test_gnd_basic(self):
        """Test basic GND functionality."""
        selector = GND(use_reinsertion=False)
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

        print(f"\nGND on Karate Club:")
        print(f"  Original LCC: {original_lcc}")
        print(f"  Dismantled LCC: {dismantled_lcc}")
        print(f"  LCC reduction: {(1 - dismantled_lcc/original_lcc)*100:.2f}%")

        assert dismantled_lcc < original_lcc, "GND should reduce LCC size"

    def test_gndr_with_reinsertion(self):
        """Test GND with reinsertion (GNDR)."""
        # Test both with and without reinsertion
        gnd = GND(use_reinsertion=False)
        gndr = GND(use_reinsertion=True)

        results = {}

        for name, selector in [('GND', gnd), ('GNDR', gndr)]:
            dismantler = NetworkDismantler(selector, NodeRemovalOperator())
            dismantled_graph, removed_nodes = dismantler.dismantle(
                self.ba_graph.copy(), num_elements=self.num_remove
            )

            original_lcc = len(max(nx.connected_components(self.ba_graph), key=len))
            dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))
            reduction = (1 - dismantled_lcc/original_lcc) * 100

            results[name] = {
                'lcc': dismantled_lcc,
                'reduction_pct': reduction,
                'num_removed': len(removed_nodes)
            }

        print(f"\n" + "="*60)
        print("GND vs GNDR (with reinsertion)")
        print("="*60)
        for name, result in results.items():
            print(f"{name:5s}: Removed {result['num_removed']:2d} nodes, "
                  f"LCC reduction: {result['reduction_pct']:5.2f}%")
        print("="*60)

        # GNDR should perform at least as well as GND (reinsertion optimizes)
        assert results['GNDR']['reduction_pct'] >= results['GND']['reduction_pct'] - 5.0, \
            "GNDR should perform similarly or better than GND"

    def test_node_cost_weighting(self):
        """Test GND with heterogeneous node costs."""
        # Create custom cost function: prefer removing low-degree nodes
        def low_degree_cost(G, node):
            """Lower cost for low-degree nodes."""
            max_degree = max(dict(G.degree()).values())
            return 1 + G.degree(node) ** 2 / max_degree

        # Compare uniform cost vs heterogeneous cost
        gnd_uniform = GND(use_reinsertion=False)
        gnd_weighted = GND(use_reinsertion=False, node_costs={v: low_degree_cost(self.ba_graph, v) for v in self.ba_graph})

        results = {}

        for name, selector in [('Uniform Cost', gnd_uniform), ('Low-Degree Cost', gnd_weighted)]:
            dismantler = NetworkDismantler(selector, NodeRemovalOperator())
            dismantled_graph, removed_nodes = dismantler.dismantle(
                self.ba_graph.copy(), num_elements=self.num_remove
            )

            # Calculate average degree of removed nodes
            avg_removed_degree = np.mean([self.ba_graph.degree(node) for node in removed_nodes])

            original_lcc = len(max(nx.connected_components(self.ba_graph), key=len))
            dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))
            reduction = (1 - dismantled_lcc/original_lcc) * 100

            results[name] = {
                'avg_degree': avg_removed_degree,
                'reduction_pct': reduction
            }

        print(f"\n" + "="*60)
        print("Node Cost Weighting Effect")
        print("="*60)
        for name, result in results.items():
            print(f"{name:20s}: Avg degree={result['avg_degree']:5.2f}, "
                  f"Reduction={result['reduction_pct']:5.2f}%")
        print("="*60)

        # Low-degree cost should remove nodes with lower average degree
        assert results['Low-Degree Cost']['avg_degree'] <= results['Uniform Cost']['avg_degree'], \
            "Low-degree cost should prefer removing lower-degree nodes"

    def test_spectral_bisection(self):
        """Test that GND uses spectral bisection effectively."""
        selector = GND(power=10, use_reinsertion=False)
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())

        # Use a network with clear community structure
        graph = nx.karate_club_graph()

        dismantled_graph, removed_nodes = dismantler.dismantle(
            graph, num_elements=5
        )

        # Check that removal creates multiple components
        num_components = nx.number_connected_components(dismantled_graph)

        print(f"\nSpectral Bisection on Karate Club:")
        print(f"  Removed nodes: {removed_nodes}")
        print(f"  Number of components: {num_components}")

        # Should create at least 2 components with only 5 removals
        assert num_components >= 2, \
            "Spectral bisection should efficiently split the network"

    def test_gnd_vs_centrality(self):
        """Compare GND against traditional centrality methods."""
        selectors = {
            'GND': GND(use_reinsertion=False),
            'GNDR': GND(use_reinsertion=True),
            'Degree': Degree(),
            'Betweenness': Betweenness(),
        }

        results = {}

        for name, selector in selectors.items():
            dismantler = NetworkDismantler(selector, NodeRemovalOperator())
            dismantled_graph, removed_nodes = dismantler.dismantle(
                self.er_graph.copy(), num_elements=self.num_remove
            )

            original_lcc = len(max(nx.connected_components(self.er_graph), key=len))
            dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))
            reduction = (1 - dismantled_lcc/original_lcc) * 100
            num_components = nx.number_connected_components(dismantled_graph)

            results[name] = {
                'lcc': dismantled_lcc,
                'reduction_pct': reduction,
                'components': num_components
            }

        print("\n" + "="*60)
        print("GND/GNDR vs Traditional Centrality Methods")
        print("="*60)
        print(f"Network: Erdős-Rényi (N={self.er_graph.number_of_nodes()}, p=0.06)")
        print(f"Removed: {self.num_remove} nodes")
        print("-"*60)

        for name, result in results.items():
            print(f"{name:12s}: LCC={result['lcc']:3d} "
                  f"({result['reduction_pct']:5.2f}% reduction), "
                  f"Components={result['components']:3d}")

        print("="*60)

        # GND should be competitive with or better than Degree centrality
        assert results['GND']['reduction_pct'] >= results['Degree']['reduction_pct'] * 0.7, \
            "GND should be competitive with Degree centrality"

    def test_weighted_vertex_cover(self):
        """Test weighted vertex cover fine-tuning in GND."""
        selector = GND(use_reinsertion=False)
        dismantler = NetworkDismantler(selector, NodeRemovalOperator())

        # Create a graph with clear cut structure
        # Two cliques connected by a bridge
        g1 = nx.complete_graph(10)
        g2 = nx.complete_graph(10)
        graph = nx.disjoint_union(g1, g2)
        graph.add_edge(0, 10)  # Bridge

        dismantled_graph, removed_nodes = dismantler.dismantle(
            graph, num_elements=3
        )

        # Should prefer removing the bridge node (node 0 or 10)
        bridge_nodes = {0, 10}
        removed_bridge = len(bridge_nodes.intersection(set(removed_nodes)))

        print(f"\nWeighted Vertex Cover (Bridge Graph):")
        print(f"  Removed nodes: {removed_nodes}")
        print(f"  Bridge nodes removed: {removed_bridge}")
        print(f"  Components: {nx.number_connected_components(dismantled_graph)}")

        # Should create at least 2 components by cutting the bridge
        assert nx.number_connected_components(dismantled_graph) >= 2, \
            "Should split the graph by cutting bridge"

    def test_different_power_iterations(self):
        """Test effect of different power iteration counts."""
        power_values = [1, 5, 10, 20]

        print("\n" + "="*60)
        print("Effect of Power Iteration Count")
        print("="*60)

        results = {}

        for power in power_values:
            selector = GND(power=power, use_reinsertion=False)
            dismantler = NetworkDismantler(selector, NodeRemovalOperator())

            dismantled_graph, _ = dismantler.dismantle(
                self.ba_graph.copy(), num_elements=self.num_remove
            )

            original_lcc = len(max(nx.connected_components(self.ba_graph), key=len))
            dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))
            reduction = (1 - dismantled_lcc/original_lcc) * 100

            results[power] = reduction

            print(f"Power={power:2d}: {reduction:5.2f}% LCC reduction")

        print("="*60)

        # Higher power iterations should converge better
        # (though results may vary due to randomness)
        assert all(r > 0 for r in results.values()), \
            "All power iteration counts should reduce LCC"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])


@pytest.mark.parametrize("size",[6,10,16])
def test_shifted_iteration_targets_fiedler_mode(size):
    laplacian = nx.laplacian_matrix(nx.path_graph(size)).astype(float)
    v=GND()._power_iteration(laplacian, 2, 1e-10, 2000)
    eigenvalues=np.linalg.eigvalsh(laplacian.toarray())
    assert abs(v.sum()) < 1e-10
    np.testing.assert_allclose(laplacian@v, eigenvalues[1]*v,atol=1e-7)
    assert set(GND(epsilon=1e-8,max_iterations=2000).select(nx.path_graph(size),1)) <= {size//2-1,size//2}


def test_cover_ignores_internal_edges_and_respects_cost():
    g = nx.barbell_graph(6,0)
    costs = dict.fromkeys(g,1)
    costs[5] = 4
    assert GND()._weighted_vertex_cover(g,set(range(6)),set(range(6,12)),costs,4)==[6]
    assert GND().select(g,1)[0] in (5,6)


def test_reinsert_preserves_largest_component_and_reduces_cost():
    g=nx.path_graph(9)
    assert GND()._reinsertion(g,[2,3,5],{2:10,3:1,5:1})==[3,5]


def test_gnd_consistent_with_string_labels():
    graph = nx.barabasi_albert_graph(70, 2, seed=31)
    mapping = {v: f"node-{v}" for v in graph}
    selector = GND()
    expected = [mapping[v] for v in selector.select(graph, 30)]
    assert selector.select(nx.relabel_nodes(graph, mapping), 30) == expected
