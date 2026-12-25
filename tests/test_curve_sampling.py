import networkx as nx
import pytest

from network_dismantling import EvaluationMetric, NetworkDismantler, registry
from network_dismantling.evaluators import (
    KCoreSizeMetric,
    LCCSizeMetric,
    available_metrics,
    evaluate_metrics,
    removal_curve,
)


@pytest.mark.parametrize("element", ["node", "edge"])
@pytest.mark.parametrize("connectivity", ["connected", "strong", "weak"])
@pytest.mark.parametrize("stride", [1, 3, 100])
def test_samples_agree_with_individual_evaluations(element, connectivity, stride):
    directed = connectivity != "connected"
    graph = nx.gnp_random_graph(8, 0.4, seed=24, directed=directed)
    order = list(graph if element == "node" else graph.edges)[:7]
    nx.set_node_attributes(graph, 2, "cost")
    nx.set_edge_attributes(graph, 2, "cost")
    original = graph.copy()
    names = available_metrics(directed=directed)
    curve = removal_curve(
        graph,
        order,
        element=element,
        connectivity=connectivity,
        metrics=iter(names),
        sample_every=stride,
        cost_attr="cost",
    )
    assert curve.steps == tuple(sorted({*range(0, len(order), stride), len(order)}))
    assert len(curve.sizes) == len(order) + 1
    assert (
        curve.auc()
        == removal_curve(graph, order, element=element, connectivity=connectivity).auc()
    )
    rows = curve.records()
    for i, step in enumerate(curve.steps):
        h = graph.copy()
        remove = h.remove_nodes_from if element == "node" else h.remove_edges_from
        remove(order[:step])
        expected = evaluate_metrics(h, names)
        assert rows[i]["step"] == step and rows[i]["cost"] == 2 * step
        assert rows[i]["size"] == curve.sizes[step]
        assert rows[i]["pairs"] == curve.pairs[step]
        for name, value in expected.items():
            assert curve.metrics[name][i] == pytest.approx(value)
            assert rows[i]["metric." + name] == pytest.approx(value)
    assert nx.utils.graphs_equal(original, graph)


def test_one_selection_and_exact_number_of_custom_calls():
    class Order:
        calls = 0
        element_kind = "node"

        def select(self, graph, budget):
            self.calls += 1
            return [0, 1, 2]

    class Count(EvaluationMetric):
        name = "step"
        calls = 0

        def compute(self, G):
            self.calls += 1
            return len(G)

    metric = Count()
    selector = Order()
    graph = nx.cycle_graph(5)
    run = NetworkDismantler(selector).run(
        graph,
        10,
        metrics=["edges"],
        curve_metrics=[metric, KCoreSizeMetric(2)],
        sample_every=2,
    )
    assert selector.calls == 1 and metric.calls == 3
    assert run.metrics == {"edges": 1}
    assert run.curve.steps == (0, 2, 3)
    assert run.curve.metrics == {"step": (5, 3, 2), "2-Core Size": (5, 0, 0)}
    assert run.curve.records()[0]["metric.step"] == 5


def test_component_samples_use_union_find(monkeypatch):
    def fail(*args):
        pytest.fail("unexpected traversal")

    monkeypatch.setattr(LCCSizeMetric, "compute", fail)
    curve = removal_curve(
        nx.path_graph(3), [1, 0, 2], metrics=["lcc", "connected_pairs"]
    )
    assert curve.metrics == {"lcc": curve.sizes, "connected_pairs": curve.pairs}


def test_zero_cuts_and_invalid_sampling():
    model = NetworkDismantler(registry.create("Degree"))
    curve = model.run(nx.Graph(), 0, curve_metrics="nodes", sample_every=5).curve
    assert curve.steps == (0,) and curve.metrics == {"nodes": (0,)}
    for stride in (True, -1, 0, 1.0):
        with pytest.raises((ValueError, TypeError)):
            model.run(nx.Graph(), 0, sample_every=stride)
    with pytest.raises(ValueError):
        model.run(nx.Graph(), 0, curve_metrics=["gscc"])
