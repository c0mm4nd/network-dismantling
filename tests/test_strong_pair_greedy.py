import networkx as nx
import pytest

from network_dismantling.directed import StrongPairGreedy


def test_strong_pairs_and_budget():
    graph = nx.DiGraph(
        [(1, "hub"), ("hub", 1), (2, "hub"), ("hub", 2), (3, 4), (4, 3), (4, 2)]
    )
    assert StrongPairGreedy().select(graph, 9) == ["hub", 3]
    assert len(graph) == 5


def test_acyclic_and_wrong_input():
    assert StrongPairGreedy().select(nx.DiGraph([(1, 2)]), 1) == []
    with pytest.raises(nx.NetworkXNotImplemented):
        StrongPairGreedy().select(nx.Graph(), 1)


def test_break_pair_ties_by_degree_before_input_order():
    g = nx.cycle_graph(5).to_directed()
    g.add_edges_from([(2, 4), (4, 2)])
    assert StrongPairGreedy().select(g, 1) == [2]


def test_bidirected_optima_have_matching_lower_and_upper_bounds():
    from benchmarks.strong_pairs import compare

    assert [(value, minimum) for _, _, value, minimum in compare()] == [
        (45, 45),
        (6, 6),
        (0, 0),
    ]
