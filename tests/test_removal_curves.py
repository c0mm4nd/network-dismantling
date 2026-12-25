import csv
from math import comb
from pathlib import Path
from random import Random

import networkx as nx
import pytest

from benchmarks.schneider import robustness
from network_dismantling.evaluators import removal_curve


@pytest.mark.parametrize("element", ["node", "edge"])
@pytest.mark.parametrize("connectivity", ["connected", "strong", "weak"])
def test_against_direct_recomputation(element, connectivity):
    components = {
        "connected": nx.connected_components,
        "strong": nx.strongly_connected_components,
        "weak": nx.weakly_connected_components,
    }[connectivity]
    for seed in range(15):
        g = nx.gnp_random_graph(
            seed, 0.25, seed=seed, directed=connectivity != "connected"
        )
        if seed:
            g.add_edge(0, 0)
        g = nx.relabel_nodes(g, lambda v: (v, str(v)))
        order = list(g if element == "node" else g.edges)
        Random(seed).shuffle(order)
        h = g.copy()
        sizes, pairs = [], []
        for i in range(len(order) + 1):
            groups = [len(c) for c in components(h)]
            sizes.append(max(groups, default=0))
            pairs.append(sum(comb(s, 2) for s in groups))
            if i < len(order):
                if element == "node":
                    h.remove_node(order[i])
                else:
                    h.remove_edge(*order[i])
        for end in (0, len(order) // 2, len(order)):
            curve = removal_curve(
                g, iter(order[:end]), element=element, connectivity=connectivity
            )
            assert curve.sizes == tuple(sizes[: end + 1])
            assert curve.pairs == tuple(pairs[: end + 1])
            assert curve.auc() + curve.aoc() == pytest.approx(end / (len(order) or 1))
        if element == "node" and connectivity == "connected" and g:
            assert curve.schneider_r() == robustness(g, order)


def test_shear_recorded_orders():
    source = Path(__file__).resolve().parents[1] / "benchmarks/results/shear.csv"
    with source.open() as f:
        rows = list(csv.DictReader(f))
    assert rows
    for row in rows:
        cuts = [tuple(map(int, cut.split("-"))) for cut in row["cuts"].split()]
        curve = removal_curve(nx.Graph(cuts), cuts, element="edge")
        assert curve.anc() == pytest.approx(float(row["anc"]), abs=1e-10)


def test_areas_and_thresholds():
    curve = removal_curve(nx.path_graph(4), [1, 2])
    assert curve.lcc_ratio == (1, 0.5, 0.25)
    assert curve.auc() == 3 / 16
    assert curve.auc(rule="left") == 6 / 16
    assert curve.auc(rule="trapezoid") == 4.5 / 16
    assert curve.aoc() == 5 / 16
    assert curve.target_count(1) == 0
    assert curve.target_count(0.5) == 1
    assert curve.target_count(0.5, strict=True) == 2
    assert curve.target_count(0.1) is None
    with pytest.raises(ValueError):
        curve.schneider_r()
    with pytest.raises(ValueError):
        curve.target_count(float("nan"))
    with pytest.raises(ValueError):
        curve.auc(rule="other")
    assert removal_curve(nx.Graph(), []).schneider_r() == 0
    assert removal_curve(nx.Graph(), [], element="edge").anc() == 0


def test_bad_orders_and_arc_orientation():
    graph = nx.path_graph(3)
    for order in ([1, 1], [4]):
        with pytest.raises(ValueError):
            removal_curve(graph, order)
    for cuts in ([(0, 1), (1, 0)], [(0, 2)], [(0,)], [0]):
        with pytest.raises(ValueError):
            removal_curve(graph, cuts, element="edge")
    with pytest.raises(nx.NetworkXNotImplemented):
        removal_curve(nx.MultiGraph(), [])
    with pytest.raises(ValueError):
        removal_curve(graph, [], connectivity="weak")
    with pytest.raises(ValueError):
        removal_curve(graph, [], element="arc")
    directed = nx.DiGraph([(1, 2), (2, 1)])
    curve = removal_curve(directed, [(1, 2), (2, 1)], element="edge")
    assert curve.sizes == (2, 1, 1)
    with pytest.raises(ValueError):
        curve.anc()
