import math

import networkx as nx
import pytest

from network_dismantling import NetworkDismantler
from network_dismantling.evaluators import (
    AbsoluteValueStrategy,
    AvgClusteringMetric,
    AvgPathLengthMetric,
    DismantlingEvaluator,
    GlobalEfficiencyMetric,
    LCCSizeMetric,
    NumComponentsMetric,
    RelativeChangeStrategy,
)
from network_dismantling.node_selectors import Betweenness, Degree
from network_dismantling.operators import NodeRemovalOperator


def test_comparison_preserves_distinct_and_repeated_selectors():
    graph = nx.barbell_graph(4, 3)
    strategies = [
        NetworkDismantler(selector(), NodeRemovalOperator())
        for selector in (Degree, Betweenness, Degree)
    ]
    evaluator = DismantlingEvaluator([LCCSizeMetric()], AbsoluteValueStrategy())
    results = evaluator.compare_strategies(graph, strategies, 1, evaluator)
    assert {k: v["LCC Size"] for k, v in results.items()} == {
        "NetworkDismantler/Degree": 7,
        "NetworkDismantler/Betweenness": 5,
        "NetworkDismantler/Degree #2": 7,
    }
    assert list(evaluator.compare_strategies(graph, strategies[:1], 1, evaluator)) == [
        "NetworkDismantler"
    ]
    assert len(graph) == 11


@pytest.mark.parametrize("strategy", [AbsoluteValueStrategy(), RelativeChangeStrategy()])
def test_empty_graphs(strategy):
    metrics = [
        LCCSizeMetric(), AvgClusteringMetric(), AvgPathLengthMetric(),
        GlobalEfficiencyMetric(), NumComponentsMetric(),
    ]
    evaluator = DismantlingEvaluator(metrics, strategy)
    empty = nx.Graph()
    assert set(evaluator.evaluate(empty, empty).values()) == {0}
    results = evaluator.evaluate(nx.complete_graph(4), empty)
    relative = isinstance(strategy, RelativeChangeStrategy)
    assert results.pop("Removed Nodes") == (1 if relative else 4)
    assert set(results.values()) == ({-1} if relative else {0})


def test_zero_baseline_does_not_hide_other_results():
    evaluator = DismantlingEvaluator(
        [AvgClusteringMetric(), LCCSizeMetric()], RelativeChangeStrategy()
    )
    assert evaluator.evaluate(nx.path_graph(4), nx.path_graph(3)) == {
        "Average Clustering": 0, "LCC Size": -0.25, "Removed Nodes": 0.25,
    }
    assert math.isnan(
        evaluator.evaluate(nx.path_graph(3), nx.complete_graph(3))["Average Clustering"]
    )
