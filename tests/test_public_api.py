"""Migration and boundary tests for the public API."""

import networkx as nx
import numpy as np
import pytest

from network_dismantling import NetworkDismantler
from network_dismantling.evaluators import AbsoluteValueStrategy, DismantlingEvaluator
from network_dismantling.node_selectors import Degree
from network_dismantling.operators import NodeRemovalOperator


def test_budget_and_legacy_comparison():
    graph = nx.path_graph(["a", "b", "c"])
    original = graph.copy()
    model = NetworkDismantler(Degree(), NodeRemovalOperator())
    evaluator = DismantlingEvaluator([], AbsoluteValueStrategy())
    compare = evaluator.compare_strategies
    assert model.dismantle(G=graph, budget=np.int64(1))[1] == ["b"]
    assert model.dismantle(graph, num_elements=1)[1] == ["b"]
    residual, cut = model.dismantle(graph, 0)
    assert (
        cut == [] and residual is not graph and nx.utils.graphs_equal(residual, graph)
    )
    models = [model, model]
    actual = compare(G=graph, dismantlers=models, budget=1, evaluator=evaluator)
    assert actual == compare(graph, models, 1, evaluator)
    assert actual == compare(
        original_graph=graph,
        dismantlers=models,
        num_nodes_to_remove=1,
        evaluator=evaluator,
    )
    assert list(actual) == ["NetworkDismantler/Degree", "NetworkDismantler/Degree #2"]
    assert nx.utils.graphs_equal(original, graph)
    with pytest.raises(ValueError):
        model.dismantle(graph, -1)
    with pytest.raises(ValueError):
        compare(graph, [], -1, evaluator)
    with pytest.raises(TypeError):
        model.dismantle(graph, budget=1, num_elements=1)
    with pytest.raises(TypeError):
        compare(graph, models, 1, evaluator, num_nodes_to_remove=1)
    with pytest.raises(TypeError):
        compare(graph, models, 1, evaluator, original_graph=graph)


def test_efficiency_module_compatibility():
    from network_dismantling.evaluators import GlobalEfficiencyMetric
    from network_dismantling.evaluators.global_efficiency import (
        GlobalEfficiencyMetric as new,
    )
    from network_dismantling.evaluators.global_effiency import (
        GlobalEfficiencyMetric as old,
    )

    assert old is new is GlobalEfficiencyMetric
    assert old().compute(nx.complete_graph(4)) == 1


def test_temporal_operator_spelling_and_binding():
    from network_dismantling.operators.basic import (
        TemporalEdgeRemovalOperator,
        TemporalNodeNeighborEdgesRemovalOperator,
        TemporalNodeNeighborEgdesRemovalOperator,
    )

    assert (
        TemporalNodeNeighborEgdesRemovalOperator
        is TemporalNodeNeighborEdgesRemovalOperator
    )
    graph = nx.MultiDiGraph()
    graph.add_edge("a", "b", time=0, message_type="data", message=1)
    original = graph.copy()
    residual = TemporalNodeNeighborEdgesRemovalOperator().operate(graph, ["a"])
    assert not residual.has_edge("a", "b")
    assert TemporalEdgeRemovalOperator().operate(graph, []) is not graph
    assert not TemporalEdgeRemovalOperator().operate(graph, [("a", "b")]).has_edge("a", "b")
    assert nx.utils.graphs_equal(graph, original)


def test_finder_environment_fraction():
    from network_dismantling.node_selectors.finder import NetworkEnvironment

    graph = nx.path_graph(4)
    graph.add_node(7)
    env = NetworkEnvironment(graph, target_fraction=0.4)
    assert (
        env.target_lcc_size
        == NetworkEnvironment(graph, target_lcc_ratio=0.4).target_lcc_size
        == 1
    )
    with pytest.raises(TypeError):
        NetworkEnvironment(graph, target_lcc_ratio=0.4, target_fraction=0.4)


def test_tile_budget_counts_tiles():
    from network_dismantling.edge_selectors import TileDamage

    model = TileDamage(1)
    graph = nx.path_graph(3)
    nx.set_node_attributes(graph, {i: (0.25 * i, 0.5) for i in graph}, "pos")
    assert (
        model.select_tiles(graph, budget=1)
        == model.select_tiles(graph, num_tiles=1)
        == list(graph.edges)
    )
    assert len(model.select(graph, budget=1)) == 1
    assert model.select_tiles(graph, budget=10**30) == list(graph.edges)
    with pytest.raises(ValueError):
        model.select_tiles(graph, -1)
    with pytest.raises(TypeError):
        model.select_tiles(graph, num_tiles=1, budget=1)


def test_component_fraction_aliases():
    from network_dismantling.utils.removal_curve import reinsert, target_count

    graph = nx.path_graph(5)
    for function in [target_count, reinsert]:
        assert function(graph, list(graph), target_fraction=0.4) == function(
            graph, list(graph), fraction=0.4
        )
        with pytest.raises(TypeError):
            function(graph, list(graph), target_fraction=0.4, fraction=0.4)


def test_finder_checkpoint_policy_arguments():
    from network_dismantling.node_selectors.finder_nd import ReleasedPolicy

    policy = object.__new__(ReleasedPolicy)
    graph = nx.empty_graph(["x", "y"])
    assert policy.select(G=graph, budget=1) == policy.select(g=graph, budget=1) == ["x"]
    with pytest.raises(ValueError):
        policy.select(graph, -1)
    with pytest.raises(ValueError):
        policy.select(graph, 1, step=0)
    with pytest.raises(TypeError):
        policy.select(graph, 1, g=graph)
