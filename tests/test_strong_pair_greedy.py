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
