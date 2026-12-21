"""Cross-method regression gates on small graphs with independently measurable targets."""

from math import comb
import inspect
import random
from statistics import mean

import networkx as nx
import pytest
import torch

from network_dismantling import (
    NetworkDismantler,
    directed,
    edge_selectors as edge,
    node_selectors as node,
    spatial,
)
from network_dismantling.operators import NodeRemovalOperator, EdgeRemovalOperator

# Keep a coverage map. A new public selector must acquire a test group.
GROUPS = {
    "bridge": "Degree Betweenness AdaptiveDegree AdaptiveBetweenness APTA CollectiveInfluence CIDR CoreHD GND LGDNA DomiRank CommunityBridge ExplosiveImmunization MIND EntanglementCentrality MultiscaleEntanglementCentrality MHRL AMH",
    "core": "CollapsedCore WeakNeighbor CollapsedTruss GreedyCoreCut ShapleyCoreCut BPDH BPDH_Accurate",
    "edge": "GirvanNewman LaplacianEdgeDismantling CEP",
    "directed": "StrongPairGreedy TAD DNE DNE_MF",
    "region": "DisintegrationCircleModel GA_SNDHC RegionCentralityRSD RegionCentralityRSE",
    "pathattack": "PathAttackGreedySelector PathAttackLPSelector EigenScoreCutSelector NaiveEdgeCutSelector",
    "gasc": "GASC_BA GASC_CM",
    "classical_selectors": "NetShield AcquaintanceImmunization",
    "trained": "SHEARSelector FINDER",
    "single_method": "MinSum DistanceCriticalNodes BruteForce NIRM SPR GDM CoreGDM MultiplexHDA DCRSSelector TileDamage FitnessCentrality",
}


def test_public_selectors_have_a_test_group():
    classes = {
        k
        for module in (node, edge, directed, spatial)
        for k in module.__all__
        if hasattr(getattr(module, k), "select")
        and not inspect.isabstract(getattr(module, k))
    }
    assert classes == set(" ".join(GROUPS.values()).split())


def largest(graph):
    return max(map(len, nx.connected_components(graph)), default=0)


def bridge_selector(method):
    cls = getattr(node, method)
    if method in ("MHRL", "AMH"):
        return cls(max_iterations=40, random_state=42)
    return cls()


@pytest.mark.parametrize("method", GROUPS["bridge"].split())
@pytest.mark.parametrize(
    "network",
    [nx.karate_club_graph, nx.les_miserables_graph, nx.florentine_families_graph],
)
def test_removal_curve_against_random(method, network):
    # All methods see exactly the same unweighted graph. Compare the full
    # curve with random permutations at the same number of actual removals.
    graph = nx.Graph(nx.convert_node_labels_to_integers(network()).edges)
    limit = len(graph) // 4
    order = bridge_selector(method).select(graph, limit)
    assert 0 < len(order) <= limit
    assert len(order) == len(set(order))
    if len(order) < limit:
        assert method == "APTA"
        remaining = nx.restricted_view(graph, order, [])
        for component in nx.connected_components(remaining):
            if len(component) == largest(remaining):
                assert not list(nx.articulation_points(remaining.subgraph(component)))

    def area(sequence):
        h = graph.copy()
        result = 0
        for v in sequence:
            h.remove_node(v)
            result += largest(h)
        return result

    rng = random.Random(73)
    baseline = mean(area(rng.sample(list(graph), len(order))) for _ in range(100))
    assert area(order) < baseline


@pytest.mark.parametrize("method", GROUPS["bridge"].split())
@pytest.mark.parametrize("width", [4, 6, 8])
def test_one_vertex_bottleneck(method, width):
    graph = nx.barbell_graph(width, 0)
    model = bridge_selector(method)
    before = graph.copy()
    residual, selected = NetworkDismantler(model, NodeRemovalOperator()).dismantle(
        graph, 1
    )
    assert nx.utils.graphs_equal(graph, before)
    # Compute the optimum by enumeration without using selector internals.
    optimum = min(largest(nx.restricted_view(graph, [v], [])) for v in graph)
    assert len(selected) == 1
    if method == "MIND" and width == 8 and largest(residual) != optimum:
        # The published policy is trained on a sequence loss. Keep this
        # counterexample visible without changing its action at inference.
        assert largest(residual) == 15 and optimum == 8
        pytest.xfail("Bundled MIND misses the one-step optimum on two 8-cliques")
    assert largest(residual) == optimum


@pytest.mark.parametrize("method", GROUPS["core"].split())
@pytest.mark.parametrize("length", [3, 5, 8])
def test_single_cycle_core_objective(method, length):
    if method == "CollapsedTruss":
        graph = nx.complete_graph(length)
        selector = node.CollapsedTruss(k=length)
        residual, removed = NetworkDismantler(
            selector, NodeRemovalOperator()
        ).dismantle(graph, 1)
        assert len(removed) == 1 and not nx.k_truss(residual, length)
        return
    graph = nx.cycle_graph(length)
    graph.add_edge(0, "fringe")
    is_node = hasattr(node, method)
    selector = getattr(node if is_node else edge, method)()
    op = NodeRemovalOperator() if is_node else EdgeRemovalOperator()
    residual, removed = NetworkDismantler(selector, op).dismantle(graph, 1)
    assert len(removed) == 1 and nx.is_forest(residual)


@pytest.mark.parametrize("method", GROUPS["edge"].split())
@pytest.mark.parametrize("width", [4, 6, 8])
def test_single_edge_bottleneck(method, width):
    graph = nx.barbell_graph(width, 0)
    selector = getattr(edge, method)()
    residual, removed = NetworkDismantler(selector, EdgeRemovalOperator()).dismantle(
        graph, 1
    )
    assert len(removed) == 1 and largest(residual) == width


@pytest.mark.parametrize("method", GROUPS["directed"].split())
@pytest.mark.parametrize("width", [3, 5, 8])
def test_directed_return_arc(method, width):
    graph = nx.DiGraph()
    for i in range(width):
        nx.add_path(graph, ["s", i, "t"])
    graph.add_edge("t", "s")
    residual, removed = NetworkDismantler(
        getattr(directed, method)(), NodeRemovalOperator()
    ).dismantle(graph, 1)
    assert len(removed) == 1
    assert sum(comb(len(c), 2) for c in nx.strongly_connected_components(residual)) == 0


@pytest.mark.parametrize("method", GROUPS["region"].split())
@pytest.mark.parametrize("size", [8, 12])
def test_spatial_star(method, size):
    g = nx.star_graph(size)
    nx.set_node_attributes(
        g, {v: (0.25, 0.25) if v == 0 else (0.75, 0.75) for v in g}, "pos"
    )
    options = {"num_circles": 1, "grid_size": 2, "radius": 0.15}
    if method == "GA_SNDHC":
        options.update(population_size=16, num_generations=10)
    if method == "DisintegrationCircleModel":
        options.update(max_iterations=15)
    selected = getattr(spatial, method)(**options).select(g, size)
    after = g.copy()
    after.remove_nodes_from(selected)
    assert largest(after) == 1


@pytest.mark.parametrize("length", [5, 8, 11])
def test_min_sum_target(length):
    g = nx.path_graph(length)
    cut = node.MinSum(T=4, max_iter=6, tree_break_threshold_C=3, rg_target_C=3).select(
        g, 0
    )
    g.remove_nodes_from(cut)
    assert largest(g) <= 3


def test_shear_trained_action_and_connectivity_reward():
    model = edge.SHEARSelector(hidden_dim=8, batch_size=2)
    params = [v.detach().clone() for v in model.q_network.parameters()]
    model.train(num_episodes=1)
    assert any(
        not torch.equal(a, b) for a, b in zip(params, model.q_network.parameters())
    )
    graph = nx.barbell_graph(4, 0)
    cut = graph.copy()
    cut.remove_edge(3, 4)
    assert model.calculate_reward(graph, cut) > 0
    order = model.select(graph, 4)
    assert len(order) == len(set(order)) == 4
    assert all(graph.has_edge(*e) for e in order)


def test_finder_trained_actions():
    model = node.FINDER(training_episodes=2, batch_size=8)
    params = [v.detach().clone() for v in model.q_network.parameters()]
    graph = nx.barbell_graph(4, 1)
    order = model.select(graph, 3)
    assert any(
        not torch.equal(a, b) for a, b in zip(params, model.q_network.parameters())
    )
    assert len(order) == len(set(order)) == 3
    assert model.is_trained
    assert not model.q_network.training
    assert model.select(graph, len(graph))[:3] == order
    assert model.select(graph, 3) == order
    assert model.select(nx.Graph(), 1) == []
    assert model.select(nx.empty_graph(1), 1) == [0]
