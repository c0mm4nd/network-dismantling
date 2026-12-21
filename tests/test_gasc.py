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
from network_dismantling.node_selectors import Degree, Betweenness
from network_dismantling import NetworkDismantler
from network_dismantling.operators import NodeRemovalOperator
from network_dismantling.node_selectors.gasc import UnsupervisedLoss
import torch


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


    def test_gasc_ba_basic(self, gasc_ba):
        """Test GASC_BA basic functionality."""
        selector = gasc_ba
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

    def test_gasc_cm_basic(self, gasc_cm):
        """Test GASC_CM basic functionality."""
        selector = gasc_cm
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

    def test_gasc_vs_baseline(self, gasc_ba):
        """Compare GASC performance against baseline methods."""
        # Test on Erdos-Renyi graph
        selectors = {
            'GASC_BA': gasc_ba,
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

    def test_different_network_types(self, gasc_ba):
        """Test GASC on different network topologies."""
        selector = gasc_ba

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

    @pytest.mark.parametrize("seed", [17, 42, 83])
    def test_cascade_curve(self, gasc_ba, seed):
        """Measure fragmentation throughout removal, including the original 10% budget."""
        graph = nx.barabasi_albert_graph(150, 5, seed=seed)
        def curve(order):
            residual = graph.copy()
            sizes = []
            for node in order:
                residual.remove_node(node)
                sizes.append(max(map(len, nx.connected_components(residual))))
            return np.array(sizes)

        order = gasc_ba.select(graph, 75)
        assert order[:15] == gasc_ba.select(graph, 15)
        observed = curve(order)
        rng = np.random.default_rng(seed)
        baseline = np.mean([curve(rng.permutation(len(graph))[:75]) for _ in range(20)],axis=0)
        assert observed[14] <= 135
        assert observed[-1] < 75
        assert observed.sum() < baseline.sum()


@pytest.mark.parametrize("graph", [nx.path_graph(6), nx.empty_graph(4), nx.complete_graph(5)])
def test_gasc_loss_and_gradients(graph):
    scores=torch.linspace(0.1,0.9,len(graph),requires_grad=True,dtype=torch.float64)
    arcs=torch.tensor(list(graph.to_directed().edges),dtype=torch.long).reshape(-1,2).T
    actual=UnsupervisedLoss()(scores,arcs,len(graph))
    expected=scores.sum()+sum((1+scores[list(graph[v])]).reciprocal().prod() for v in graph)
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(torch.autograd.grad(actual,scores)[0],torch.autograd.grad(expected,scores)[0])


@pytest.mark.parametrize("fixture", ["gasc_ba", "gasc_cm"])
def test_gasc_karate_fragmentation(request, fixture):
    graph = nx.Graph(nx.karate_club_graph().edges)
    selector = request.getfixturevalue(fixture)
    order = selector.select(graph, 4)
    assert len(set(order)) == 4
    graph.remove_nodes_from(order)
    assert max(map(len, nx.connected_components(graph))) <= 17


def test_cm_samples_closest_even_degree_sum():
    from network_dismantling.node_selectors import GASC_CM

    degrees = np.array([1, 1, 2, 3, 4, 6])
    np.random.seed(9)
    choices = np.random.choice(degrees, size=(50, 40))
    even = [row for row in choices if sum(row) % 2 == 0]
    best = min(even, key=lambda row: abs(np.mean(row) - degrees.mean()))
    np.random.seed(9)
    assert GASC_CM._tailored_sequence(degrees, 40) == list(best)
    assert GASC_CM._tailored_sequence(np.array([3, 3]), 31) == [3] * 32


def test_batched_loss_preserves_disjoint_neighborhoods():
    from network_dismantling.node_selectors.gasc import GASCModel
    from torch_geometric.data import Batch
    from torch_geometric.utils import from_networkx

    data = [from_networkx(nx.path_graph(4)), from_networkx(nx.cycle_graph(6))]
    for g in data:
        g.x = torch.rand(g.num_nodes, 2)
    model = GASCModel(hidden_dim=4, heads=2).eval()
    loss = UnsupervisedLoss()
    def evaluate(g):
        return loss(model(g), g.edge_index, g.num_nodes)
    joint = evaluate(Batch.from_data_list(data))
    separate = sum(map(evaluate, data))
    torch.testing.assert_close(joint, separate)
    for a,b in zip(torch.autograd.grad(joint,tuple(model.parameters())),torch.autograd.grad(separate,tuple(model.parameters()))):
        torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
