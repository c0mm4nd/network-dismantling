"""
Test suite for BPDH (Belief Propagation-guided Higher-order Dismantling) algorithms.

Tests edge-based dismantling that targets higher-order structures (k-cores, cliques).
"""

from benchmarks.forest_diagnostic import refine_forest_cut
import random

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

        # A dense core can persist after ten cuts. Check early structural
        # damage, then require full decycling within the complete edge budget.
        assert dismantled_kcore[3] < original_kcore[3]
        assert dismantled_kcore[4] == 0
        full, sequence = dismantler.dismantle(self.karate, self.karate.size())
        assert sequence[:10] == removed_edges
        assert nx.is_forest(full)
        assert len(nx.k_core(full, k=2)) == 0

    def test_bpdh_accurate(self):
        """Test BPDH_Accurate with actual k-core testing."""
        selector = BPDH_Accurate(
            target_k=2,
            dismantling_targets={2: 0.0}  # Eliminate all 2-cores
        )
        dismantler = NetworkDismantler(selector, EdgeRemovalOperator())

        # Execute dismantling
        dismantled_graph, removed_edges = dismantler.dismantle(
            self.ba_graph, num_elements=self.ba_graph.size()-len(self.ba_graph)+1
        )

        # Check k-core distribution
        metrics = HigherOrderMetrics()
        dismantled_kcore = metrics.compute_kcore_distribution(dismantled_graph)

        print(f"\nBPDH_Accurate on BA graph:")
        print(f"  Removed edges: {len(removed_edges)}")
        print(f"  Remaining 2-core fraction: {dismantled_kcore.get(2, 0)}")
        print(f"  Remaining 3-core fraction: {dismantled_kcore.get(3, 0)}")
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
            self.er_graph, num_elements=self.er_graph.size()-len(self.er_graph)+nx.number_connected_components(self.er_graph)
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

        previous = original_2core_size
        for fraction in removal_fractions:
            num_remove = int(graph.number_of_edges() * fraction)

            dismantled_graph, _ = dismantler.dismantle(
                graph.copy(), num_elements=num_remove
            )

            kcore_dist = metrics.compute_kcore_distribution(dismantled_graph)
            remaining_2core = kcore_dist.get(2, 0)
            assert 0 <= remaining_2core <= previous
            previous = remaining_2core
            reduction = (1 - remaining_2core / original_2core_size) * 100 if original_2core_size > 0 else 100

            print(f"Remove {fraction*100:4.1f}% edges: "
                  f"2-core reduced to {remaining_2core:.2%} ({reduction:5.2f}% reduction)")

        print("="*60)

        # Should see rapid collapse with small removals
        assert previous < original_2core_size

    def test_bpdh_vs_random_edge_removal(self):
        """Compare BPDH against random edge removal."""
        # BPDH selector
        bpdh = BPDH(target_k=2)

        # Random baseline (we'll implement inline)
        class RandomEdgeSelector:
            def select(self, G, num_elements):
                edges = list(G.edges())
                return random.Random(42).sample(edges, num_elements)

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
            print(f"{name:10s}: 2-core={result['kcore_2']:.2%}, "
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

@pytest.mark.parametrize("graph", [nx.barbell_graph(5, 2), nx.disjoint_union(nx.cycle_graph(6), nx.complete_graph(5)), nx.barabasi_albert_graph(100,3,seed=42)])
def test_forest_lower_bound(graph):
    minimum = graph.size() - len(graph) + nx.number_connected_components(graph)
    selector = BPDH_Accurate()
    edges = selector.select(graph, graph.size())
    assert len(edges) == minimum
    trial = graph.copy()
    trial.remove_edges_from(edges[:-1])
    assert not nx.is_forest(trial)
    trial.remove_edge(*edges[-1])
    assert nx.is_forest(trial)
    assert nx.number_connected_components(trial) == nx.number_connected_components(graph)


@pytest.mark.parametrize("x", [0.2, 1.0, 3.0])
def test_bp_matches_scalar_cavity_equations(x):
    graph = nx.barbell_graph(3,1)
    line = nx.line_graph(graph)
    messages={(i,j):(.5,.5) for i in line for j in line[i]}
    def update(i,exclude):
        product,ratio=1.,0.
        for k in line[i]:
            if k==exclude:
                continue
            a,b=messages[k,i]
            product*=a+b
            ratio+=(1-a)/(a+b)
        root=np.exp(x)*product
        normalizer=1+root*(1+ratio)
        return np.array([1/normalizer,root/normalizer])
    for _ in range(200):
        messages={(i,j):0.5*(np.asarray(old)+update(i,j)) for (i,j),old in messages.items()}
    scores=BPDH(x=x,epsilon=1e-11)._compute_edge_probabilities(graph)
    assert scores==pytest.approx({i:update(i,None)[0] for i in line},abs=1e-8)


def test_connectivity_stage_after_cycle_removal():
    graph=nx.path_graph(16)
    assert BPDH().select(graph,12)==[]
    edges=BPDH(max_component=4).select(graph,12)
    assert len(edges)==3
    graph.remove_edges_from(edges)
    assert max(map(len,nx.connected_components(graph)))==4


def test_refinement_keeps_only_necessary_cuts():
    g = nx.barbell_graph(5, 1)
    order = list(g.edges)
    cuts = refine_forest_cut(g, order, 4)
    assert 0 < len(cuts) < len(order)
    assert cuts == [e for e in order if e in cuts]
    assert cuts == refine_forest_cut(g, cuts, 4)
    h = g.copy()
    h.remove_edges_from(cuts)
    assert nx.is_forest(h)
    assert max(map(len, nx.connected_components(h))) <= 4
    for edge in cuts:
        trial = h.copy()
        trial.add_edge(*edge)
        assert not nx.is_forest(trial) or max(map(len, nx.connected_components(trial))) > 4


def test_refinement_rejects_infeasible_or_repeated_cuts():
    with pytest.raises(ValueError, match="forest"):
        refine_forest_cut(nx.cycle_graph(4), [], 4)
    with pytest.raises(ValueError, match="bound"):
        refine_forest_cut(nx.path_graph(4), [], 3)
    with pytest.raises(ValueError, match="repeated"):
        refine_forest_cut(nx.path_graph(4), [(0, 1), (1, 0)], 4)


@pytest.mark.parametrize("graph", [nx.barbell_graph(4, 2), nx.house_graph(), nx.wheel_graph(7)])
def test_bpdh_greedy_cuts_and_forest_transition(graph):
    """Check the joint 2-core and LCC stopping rule of Peng et al."""
    h = graph.copy()
    policy = BPDH(max_iterations=10, max_component=2)

    def largest_after(edge):
        trial = h.copy()
        trial.remove_edge(*edge)
        return max(map(len, nx.connected_components(trial)))

    for edge in policy.select(graph, graph.size()):
        if nx.is_forest(h):
            assert max(map(len, nx.connected_components(h))) > 2
            assert largest_after(edge) == min(map(largest_after, h.edges))
        else:
            # Scalar cavity updates are checked separately above.
            probabilities = policy._compute_edge_probabilities(h)
            assert probabilities[edge] == max(probabilities.values())
        h.remove_edge(*edge)
    assert nx.is_forest(h)
    assert max(map(len, nx.connected_components(h))) <= 2
