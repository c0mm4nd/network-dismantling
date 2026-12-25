import networkx as nx
import pytest

from network_dismantling import NetworkDismantler, registry
from network_dismantling.evaluators import removal_curve


def test_cost_areas_use_original_total_even_for_partial_orders():
    graph = nx.path_graph(4)
    nx.set_node_attributes(graph, dict(enumerate([2, 6, 1, 1])), "price")
    curve = removal_curve(graph, [1, 2], cost_attr="price")
    assert curve.sizes == (4, 2, 1)
    assert curve.cumulative_costs == (0, 6, 7)
    assert curve.total_cost == 10
    assert curve.target_cost(1) == 0
    assert curve.target_cost(0.5) == 6
    assert curve.target_cost(0.5, strict=True) == 7
    assert curve.target_cost(0) is None
    assert curve.auc() == 3 / 16
    for rule, area in (("right", 0.325), ("left", 0.65), ("trapezoid", 0.4875)):
        assert curve.auc(rule=rule, axis="cost") == pytest.approx(area)
        assert curve.aoc(rule=rule, axis="cost") == pytest.approx(0.7 - area)
    full = removal_curve(graph, [1, 2, 3, 0], cost_attr="price")
    assert full.schneider_r() == (2 + 1 + 1) / 16
    assert full.auc(axis="cost") == pytest.approx(0.35)


def test_edge_costs_and_reverse_orientation():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, {(0, 1): 0, (1, 2): 4, (2, 3): 1}, "price")
    curve = removal_curve(graph, [[2, 1], (0, 1)], element="edge", cost_attr="price")
    assert curve.cumulative_costs == (0, 4, 4)
    assert curve.total_cost == 5
    assert curve.auc(axis="cost") == pytest.approx(0.4)
    run = NetworkDismantler(registry.create("GirvanNewman")).run(
        graph, 1, cost_attr="price"
    )
    assert run.curve.target_cost(0.5) == 4
    assert graph.size() == 3


def test_directed_weak_cut_and_asymmetric_costs():
    g = nx.DiGraph([(0, 1, {"price": 1}), (1, 0, {"price": 4})])
    weak = removal_curve(
        g, [(1, 0)], element="edge", connectivity="weak", cost_attr="price"
    )
    assert weak.sizes == (2, 2)
    assert weak.auc(axis="cost") == 0.8
    strong = removal_curve(g, [(1, 0)], element="edge", cost_attr="price")
    assert strong.auc(axis="cost") == 0.4
    model = NetworkDismantler(registry.create("StrongPairGreedy"))
    g.remove_edge(1, 0)
    run = model.run(g, 0, connectivity="weak")
    assert run.metrics == {"gscc": 1}
    assert run.curve.sizes == (2,)


def test_reference_and_unit_costs():
    g = nx.disjoint_union(nx.path_graph(3), nx.empty_graph(3))
    curve = removal_curve(g, [1])
    assert curve.target_count(0.5) == 0
    assert curve.target_count(0.5, relative_to="initial") == 1
    assert curve.cumulative_costs == (0, 1)
    assert curve.total_cost == 6
    assert curve.auc(axis="cost") == curve.auc()
    with pytest.raises(ValueError):
        curve.target_count(0.5, relative_to="residual")
    with pytest.raises(ValueError):
        curve.auc(axis="other")
    empty = removal_curve(nx.Graph(), [], cost_attr="cost")
    assert empty.target_cost(0, relative_to="initial") == empty.aoc(axis="cost") == 0


@pytest.mark.parametrize("bad", [None, -1, True, float("inf"), float("nan"), "1"])
def test_invalid_unselected_costs_are_rejected_before_selection(bad):
    class Never:
        element_kind = "node"

        def select(self, *args):
            pytest.fail("Invalid cost passed through to selector")

    graph = nx.path_graph(2)
    graph.nodes[0]["cost"] = 1
    if bad is not None:
        graph.nodes[1]["cost"] = bad
    with pytest.raises(ValueError, match="cost"):
        NetworkDismantler(Never()).run(graph, 1, cost_attr="cost")
    nx.set_node_attributes(graph, 0, "cost")
    with pytest.raises(ValueError, match="positive"):
        removal_curve(graph, [], cost_attr="cost")
