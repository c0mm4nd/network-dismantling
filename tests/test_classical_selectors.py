"""Regression tests for the fixed-budget node and edge selectors."""

import random

import networkx as nx
import numpy as np
import pytest

from network_dismantling import NetworkDismantler
from network_dismantling.edge_selectors import GirvanNewman
from network_dismantling.node_selectors import (
    APTA,
    AcquaintanceImmunization,
    AdaptiveBetweenness,
    AdaptiveDegree,
    Betweenness,
    Degree,
    NetShield,
)
from network_dismantling.operators import EdgeRemovalOperator, NodeRemovalOperator


@pytest.mark.parametrize(
    "selector",
    [
        AdaptiveDegree(),
        AdaptiveBetweenness(),
        APTA(),
        NetShield(),
        AcquaintanceImmunization(seed=42),
        GirvanNewman(),
    ],
)
def test_selector_contract(selector):
    graph = nx.path_graph(["a", (1, 2), 10, "b", -4, 0, "c"])
    original = graph.copy()
    assert selector.select(nx.Graph(), 3) == []
    assert selector.select(graph, 0) == []
    with pytest.raises(ValueError):
        selector.select(graph, -1)
    is_edge = isinstance(selector, GirvanNewman)
    operator = EdgeRemovalOperator() if is_edge else NodeRemovalOperator()
    after, selected = NetworkDismantler(selector, operator).dismantle(graph, 100)
    assert nx.utils.graphs_equal(original, graph)
    assert len(set(selected)) == len(selected)
    assert selector.select(graph, 2) == selected[:2]
    if is_edge:
        assert after.number_of_edges() == 0
        assert len(after) == len(graph)
    elif isinstance(selector, APTA):
        assert len(after) == 4
    else:
        assert len(after) == 0
    for invalid in (nx.DiGraph(graph), nx.MultiGraph(graph), nx.Graph([(0, 0)])):
        with pytest.raises(nx.NetworkXNotImplemented):
            selector.select(invalid, 1)


def test_recalculation_changes_node_ranking():
    graph = nx.path_graph(7)
    assert Degree().select(graph, 2) == [1, 2]
    assert AdaptiveDegree().select(graph, 2) == [1, 3]
    assert Betweenness().select(graph, 2) == [3, 2]
    assert AdaptiveBetweenness().select(graph, 2) == [3, 1]


def test_girvan_newman_counts_non_splitting_cuts():
    graph = nx.cycle_graph(6)
    first, second = GirvanNewman().select(graph, num_edges=2)
    assert set(first).isdisjoint(second)
    graph.remove_edge(*first)
    assert nx.is_connected(graph)
    graph.remove_edge(*second)
    assert sorted(map(len, nx.connected_components(graph))) == [3, 3]
    assert GirvanNewman().select(nx.barbell_graph(5, 0), 1) == [(4, 5)]


def test_apta_largest_component_and_stopping_rule():
    assert APTA().select(nx.path_graph(7), 10) == [3, 1, 5]
    assert APTA().select(nx.path_graph(2001), 1) == [1000]
    graph = nx.disjoint_union(nx.cycle_graph(5), nx.path_graph(5))
    assert APTA().select(graph, 10) == [7]


def test_apta_matches_brute_force_on_small_connected_graphs():
    for graph in nx.graph_atlas_g():
        if not graph or not nx.is_connected(graph):
            continue
        scores = {}
        for node in graph:
            after = graph.copy()
            after.remove_node(node)
            parts = list(nx.connected_components(after))
            if len(parts) > 1:
                scores[node] = max(map(len, parts))
        expected = [min(scores, key=scores.__getitem__)] if scores else []
        assert APTA().select(graph, 1) == expected


def test_netshield_matches_dense_shield_value():
    graph = nx.karate_club_graph()
    adjacency = nx.to_numpy_array(graph, weight=None)
    values, vectors = np.linalg.eigh(adjacency)
    u = vectors[:, -1]

    def shield(nodes):
        overlap = adjacency[np.ix_(nodes, nodes)]
        return 2 * values[-1] * (u[nodes] @ u[nodes]) - u[nodes] @ overlap @ u[nodes]

    selected = []
    for node in NetShield().select(graph, 8):
        best = max(shield(selected + [v]) for v in graph if v not in selected)
        selected.append(node)
        assert shield(selected) == pytest.approx(best)


def test_netshield_penalizes_adjacent_choices():
    assert NetShield().select(nx.cycle_graph(6), 3) == [0, 2, 4]
    assert NetShield().select(nx.empty_graph(4), 2) == [0, 1]
    assert NetShield().select(nx.star_graph(8), 1) == [0]


def test_acquaintance_skips_isolates_and_reproduces_nominations():
    graph = nx.star_graph(4)
    graph.add_node(5)
    selector = AcquaintanceImmunization(seed=0)
    state = random.getstate()
    selected = selector.select(graph, 10)
    assert set(selected) == set(range(5))
    assert selected == selector.select(graph, 10)
    assert random.getstate() == state
    assert selector.select(nx.empty_graph(4), 2) == []
    # Four of five possible respondents nominate the center with certainty.
    first = [AcquaintanceImmunization(seed=i).select(graph, 1)[0] for i in range(1000)]
    assert first.count(0) / len(first) == pytest.approx(0.8, abs=0.05)


def test_girvan_newman_published_factions_and_first_split():
    from benchmarks.figures import first_split, INSTRUCTOR

    # Compare all Fig. 4(b) leaves below the branch containing member 1.
    assert first_split() == {4, 14, 2, 1, 8, 22, 20, 18, 13, 12, 7, 17, 6, 5, 11}
    g = nx.karate_club_graph()
    networkx_team = {v + 1 for v in g if g.nodes[v]["club"] == "Mr. Hi"}
    assert INSTRUCTOR ^ networkx_team == {9}
    assert first_split() ^ networkx_team == {3, 9}
