import networkx as nx
import pytest

from network_dismantling.evaluators import (
    AbsoluteValueStrategy,
    DismantlingEvaluator,
    CycleRankMetric,
    GSCCSizeMetric,
    GWCCSizeMetric,
    KCoreSizeMetric,
    KTrussSizeMetric,
    SLCCSizeMetric,
    StronglyConnectedPairsMetric,
)


def test_structural_metrics_in_evaluator():
    graph = nx.barbell_graph(3, 1)
    cut = graph.copy()
    cut.remove_node(3)
    metrics = [
        SLCCSizeMetric(),
        CycleRankMetric(),
        KCoreSizeMetric(2),
        KCoreSizeMetric(3),
        KTrussSizeMetric(3),
        KTrussSizeMetric(4),
    ]
    evaluator = DismantlingEvaluator(metrics, AbsoluteValueStrategy())
    assert evaluator.evaluate(graph, cut) == {
        "SLCC Size": 3,
        "Cycle Rank": 2,
        "2-Core Size": 6,
        "3-Core Size": 0,
        "3-Truss Size": 6,
        "4-Truss Size": 0,
        "Removed Nodes": 1,
    }
    assert [m.compute(graph) for m in metrics] == [0, 2, 7, 0, 6, 0]
    for m in metrics:
        assert m.compute(nx.Graph()) == 0
        with pytest.raises(nx.NetworkXNotImplemented):
            m.compute(nx.DiGraph())


def test_directed_component_metrics():
    graph = nx.DiGraph([(1, 2), (2, 3), (3, 1), (3, 4), (4, 5), (5, 4)])
    graph.add_node(0)
    metrics = [GSCCSizeMetric(), GWCCSizeMetric(), StronglyConnectedPairsMetric()]
    assert [m.compute(graph) for m in metrics] == [3, 5, 4]
    for m in metrics:
        assert m.compute(nx.DiGraph()) == 0
        with pytest.raises(nx.NetworkXNotImplemented):
            m.compute(nx.Graph())


def test_invalid_order():
    with pytest.raises(ValueError):
        KCoreSizeMetric(-1)
    with pytest.raises(ValueError):
        KTrussSizeMetric(1)
