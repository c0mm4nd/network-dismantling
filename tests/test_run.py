import networkx as nx
import pytest

from network_dismantling import DismantlingResult, NetworkDismantler, registry
from network_dismantling.evaluators import KCoreSizeMetric
from network_dismantling.operators.basic import TemporalNodeNeighborEdgesRemovalOperator


def test_metrics_and_curve_use_the_same_single_run():
    class First:
        element_kind = "node"
        calls = 0

        def select(self, G, budget):
            self.calls += 1
            return [1]

    selector = First()
    graph = nx.path_graph(5)
    result = NetworkDismantler(selector).run(
        graph,
        7,
        metrics=["lcc", "components", "efficiency", KCoreSizeMetric(2)],
        record_curve=True,
    )
    assert isinstance(result, DismantlingResult)
    assert selector.calls == 1 and result.removed == [1]
    assert result.curve.sizes == (5, 3)
    assert result.metrics == {
        "lcc": 3,
        "components": 2,
        "efficiency": nx.global_efficiency(result.residual),
        "2-Core Size": 0,
    }
    assert result.removed_nodes == 1 and result.removed_edges == 2
    assert graph.size() == 4


def test_edge_and_zero_budgets():
    model = NetworkDismantler(registry.create("GirvanNewman"))
    graph = nx.path_graph(4)
    result = model.run(graph, 1, record_curve=True)
    assert result.curve.sizes == (4, 2)
    assert result.metrics == {"lcc": 2}
    assert result.removed_nodes == 0 and result.removed_edges == 1
    assert result.removed == [(1, 2)]
    empty = model.run(graph, 0, metrics=[])
    assert empty.metrics == {} and empty.removed == [] and empty.curve is None


def test_directed_default_and_early_stop():
    model = NetworkDismantler(registry.create("StrongPairGreedy"))
    graph = nx.DiGraph([(1, 2), (2, 3), (3, 1)])
    result = model.run(graph, 5, record_curve=True)
    assert result.curve.sizes == (3, 1)
    assert result.metrics == {"gscc": 1}
    assert model.run(graph, 0, metrics="strong_pairs").metrics == {"strong_pairs": 3}
    with pytest.raises(ValueError, match="lcc"):
        model.run(graph, 2, metrics=["lcc"])


def test_invalid_requests_fail_before_selection():
    class Never:
        element_kind = "node"

        def select(self, *args):
            pytest.fail("Unexpected selection")

    graph = nx.path_graph(3)
    model = NetworkDismantler(Never())
    for names in (["lcc", "lcc"], ["unknown"], ["gwcc"]):
        with pytest.raises(ValueError):
            model.run(graph, 1, metrics=names)
    with pytest.raises(TypeError):
        model.run(graph, 1, metrics=[123])
    with pytest.raises(nx.NetworkXNotImplemented):
        model.run(nx.MultiGraph(graph), 1, record_curve=True)
    with pytest.raises(TypeError):
        NetworkDismantler(Never(), TemporalNodeNeighborEdgesRemovalOperator()).run(
            graph, 1, record_curve=True
        )
