"""Cross-check public curves with published values and independent author conventions."""

from math import isclose
from pathlib import Path
import os

import networkx as nx
import pytest

from benchmarks import geometry, tad, tad_curves
from benchmarks.check import read
from network_dismantling import NetworkDismantler, registry
from network_dismantling.evaluators import removal_curve
from network_dismantling.experiments import compare


@pytest.mark.parametrize("rule,reference", geometry.TARGETS.items())
def test_lgd_na_table_17_simpson_area(rule, reference):
    graph = geometry.graph("opsahl-ucsocial")
    order = geometry.LGD_NA(rule).select(graph, len(graph))
    curve = removal_curve(graph, order)
    end = curve.target_count(0.1, strict=True)
    assert end and end < len(order)
    assert curve.simpson_auc() == geometry.auc(list(curve.sizes[1 : end + 1]))
    assert round(curve.simpson_auc(), 4) == reference
    assert removal_curve(graph, order[: end - 1]).simpson_auc() is None


def test_simpson_strict_endpoint_and_partial_orders():
    g = nx.path_graph(5)
    curve = removal_curve(g, [0, 1, 2, 3, 4])
    # Ratio equals 0.6 after the second cut. Only the third cut crosses it.
    assert curve.simpson_auc(0.6) == pytest.approx(6 / 25)
    assert curve.simpson_auc(0.9) == 0
    assert curve.simpson_auc(0) is None
    assert curve.simpson_auc(0.6) != curve.auc()
    with pytest.raises(ValueError):
        removal_curve(g, [], element="edge").simpson_auc()


def test_tad_intact_graph_is_included_and_final_state_excluded():
    graph = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    curve = removal_curve(graph, [2, 1, 0])
    assert curve.tad_auc() == 5 / 9
    assert curve.auc() == 2 / 9
    for invalid in (
        removal_curve(graph, [2]),
        removal_curve(graph, [2, 1, 0], connectivity="weak"),
        removal_curve(graph, graph.edges, element="edge"),
        removal_curve(graph.to_undirected(), [2, 1, 0]),
    ):
        with pytest.raises(ValueError, match="TAD"):
            invalid.tad_auc()


@pytest.mark.parametrize(
    "name", [name for name, n in tad_curves.NETWORKS.items() if n <= 100]
)
def test_tad_pre_cut_areas_against_pinned_author_arrays(name):
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE for the TAD author arrays")
    root = Path(cache) / tad.REVISION
    root.mkdir(exist_ok=True, parents=True)
    graph, expected = tad_curves.load(root, name)
    # Hold the order fixed to separate numerical ranking differences from
    # differences in the area formula. Published arrays include the intact SCC.
    rows = read(Path(tad.__file__).parent / "results/tad_curves.csv", ["graph"])
    row = rows[name,]
    nodes = list(graph)
    order = [nodes[i] for i in map(int, row["order"].split())]
    result = removal_curve(graph, order)
    actual = tad_curves.trajectory(graph, order)
    assert result.sizes[:-1] == tuple(actual)
    assert tad_curves.encode(actual) == row["measured"]
    assert tad_curves.encode(expected) == row["reference"]
    assert result.tad_auc() == sum(actual) / len(graph) ** 2
    if name == "net_green_eggs":
        assert [
            (i, a, b)
            for i, (a, b) in enumerate(zip(actual, expected, strict=True))
            if a != b
        ] == [(3, 4, 7), (4, 4, 7), (5, 4, 2), (6, 4, 2), (7, 4, 1)]
        assert result.tad_auc() == 0.0464
        assert sum(expected) / len(graph) ** 2 == 0.046
    else:
        assert actual == expected
        assert result.tad_auc() == sum(expected) / len(graph) ** 2


def test_cep_strict_edge_fraction_and_post_cut_mean():
    graph = nx.path_graph(4)
    curve = removal_curve(graph, [(1, 2), (0, 1), (2, 3)], element="edge")
    assert curve.critical_fraction(0.5) == 1 / 3
    assert curve.critical_fraction(0.5, strict=True) == 1
    assert curve.critical_fraction(0.25, strict=True) is None
    assert curve.auc() == (2 + 2 + 1) / (3 * 4)

    def run(strict):
        return compare(
            {"path": graph},
            {"cut": lambda seed: NetworkDismantler(registry.create("GirvanNewman"))},
            budgets=[1, 3],
            target_fraction=0.5,
            strict=strict,
        ).records()

    assert run(False)[0]["critical_fraction"] == 1 / 3
    early, full = run(True)
    assert early["critical_fraction"] is None and early["target_rule"] == "<"
    assert full["critical_fraction"] == 1 and full["target_count"] == 3


def test_finder_nd_cost_reverse_insertion_indexing():
    graph = nx.path_graph(6)
    order = [2, 0, 5, 4, 3, 1]
    costs = [1, 3, 4, 5, 7, 11]
    nx.set_node_attributes(graph, dict(enumerate(costs)), "price")
    # FINDER_ND_cost restores nodes in reverse and charges the preceding node.
    restored = set()
    total = 0
    for i in range(len(order) - 1, 0, -1):
        restored.add(order[i])
        size = max(map(len, nx.connected_components(graph.subgraph(restored))))
        total += size * costs[order[i - 1]]
    curve = removal_curve(graph, order, cost_attr="price")
    assert isclose(curve.auc(axis="cost"), total / (len(graph) * sum(costs)))
